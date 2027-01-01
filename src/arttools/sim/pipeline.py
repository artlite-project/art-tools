"""A cycle-level simulator of one core: runs whole programs (machine code, as a compiler emits them) on the measured tables.

    from arttools.sim.pipeline import Core
    c = Core(program, dm)                 # program: bytes at address 0; dm: uint8 [n, 65536], n data sets run side by side
    c.run(until=address, limit=100000)    # until the bundle at ``address`` is issued
    c.dm, c.issued, c.stalls              # data memory, bundles issued, cycles waited for memory banks (per data set)

The registers start as a reset of the core leaves them (``isa.state.reset``), or from ``state``.

What it takes from where: bundles from ``isa.decode``, what an instruction computes from the functions of ``machine.OPS``, when it
reads and writes from ``instructions.json`` (llvm-aie's cycles where nothing was measured), the order of memory accesses
from ``memory_order.py``, which of two accesses of one cycle goes first from ``arbiter.py``, the program counter from
``control_flow.py``. The core has no interlocks, so nothing here waits: a value read too early is the old one, as on the hardware.
Stalls (bank conflicts, locks, streams, cascades) hold the core: they change the cycle count (``c.stalls`` and ``c.clock``, per data set) and, where a load and a
store of one cycle overlap, nothing else than what the arbiter's order says. ``run`` waits for the memory banks only. A program that uses streams or cascades runs in
``linked.py``, alone or with its neighbours, and so does one whose lock instructions have to count: a core that waits stops before a bundle. Where only the issue
times with the locks are wanted, ``c.issue_times`` has them after ``run``.

Timing model. An instruction issued at time t reads an operand of cycle u at time t + u - 1 and its result of cycle c is there
for reads from time t + c on; from t + c - 1 for a reader on the same bypass network. Each instruction in flight keeps
a private copy of the state, taken at t and refreshed operand by operand at their read times; its function runs on that copy
when a result is due. Loads read memory in cycle 5 of the instruction (the issue cycle is cycle 1), before or after a store of the same cycle as the bank's
arbiter decides; a store writes in cycle 5 (plain), 6 (push, flush), 7 (srs), 8 (push / flush with a conversion), 11 (8 and 16 bits: these rewrite the whole
32-bit word that they read in cycle 5). A part-word store's address waits in a register that all of them share, from cycle 8 on (``Core.part``). It gets
there through a stage that the late stores of the st slot (srs, push, flush) use in cycle 4: a part-word store that meets one there, 4 bundles in front of it,
writes to the late store's address. One write leaves the core a cycle, with one address, one width and one data: what becomes of stores that are there together, or
of a store and an ``st.tm`` (an ``st`` whose write goes to the tile) or a ``vmov mcd``, is in ``_memory`` and in the documentation, ``core/memory.md``.

An access leaves the core with a bundle and is at its bank 4 cycles later: these cycles go on while the core waits for a link or a lock (``Core.access``), all other
times stand still. A bank conflict stops both. ``lda.tm`` reads the timer in the cycle after the next bundle.

All data sets must take the same path (asserted at each jump).

``Core(..., model=tile.Tile(...))`` adds the tile around the core (``tile.py``): the address map for ``lda.tm`` / ``st.tm``, the neighbours' memories
for plain accesses (``dm`` then has 256 KB: own, south, west, north), and the record of what the program does wrong. Without it every plain access goes
to the own 64 KB, whatever its upper address bits."""

from __future__ import annotations

import functools
import itertools
import re
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import DTypeLike

from .. import isa
from ..isa.state import BLOCK, OFF, PER_CORE, get, pieces, put, reset
from . import integer_formats, tile_access
from .arbiter import UNIT, Banks, bank, touched
from .control_flow import ADDRESS, AGU_FILES, AGU_MOVES, AGU_STORES, CONDITIONAL, REGISTER_JUMPS, TAKEN_JUMPS, Sequencer, agu_bus, change_of, jump_taken
from .data_path import CONV, drive
from .linked import link_of
from .locks import LockUnit, issue_times
from .machine import OPS, Ins, Machine, load_all
from .streams import Ports, expand
from .write_ports import BANKS, Port, accumulator_read, from_lanes, meet, port, x_lanes

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .linked import Cascade, Loopback
    from .tile import ControlPort, Tile

DM, TIMER_LOW = 0x70000, 0x340F8
LOAD_AT, STORE_AT, PART_AT, LATE_AT = 5, 5, 8, 4
MEMORY = ("load", "store", "part")  # what of an instruction happens in the data memory
X_SOURCE, ACC_SOURCE = re.compile(r"(x|w[lh]|y|ex|ey|qx|qy|qex|qey)\d+"), re.compile(r"(bm..|cm.)\d")
# (unit, the instructions that use it late, those that use it early, by how many cycles)
SHARED_UNITS = (
    ("ups", re.compile("VLDA_.*UPS_"), re.compile("VUPS_"), 6),
    ("fixed", re.compile(".*_mOptConvDel"), re.compile("MOV_alu_mv_alu_flt2fx$"), 3),
)
OUTPUT = re.compile("ST_TM_|VMOV_st_mv_mcd_")  # (they and the stores share the way out of the st slot; the vst.srs, pushes and flushes are there later)
STICKY = re.compile(r"sr(SRS_of|UPS_of|Fifo_uf|Sparse_of|FPFlags|F2IFlags|F2FFlags|F2BFlags|FPNlf|FPCnvFx2Fl|FPCnvFl2Fx)$")
FIFO_HALF = re.compile(r"(lf[lh][01]|lfe|sf[lh])$")
Word = np.ndarray | tuple[np.ndarray, np.ndarray]  # what a link gives: 64 bytes of a cascade, a stream's word and TLAST
SEQUENCED = ("lc", "ls", "le", "lr")  # registers the sequencer keeps (one value for all data sets)


class Operand(str):
    """A register's name that knows which operand it is: one register may be two operands that are read in different cycles
    (``msc r1, r1, r1, r2`` reads its accumulator a cycle after its factors)."""

    role = ""


class Role:
    """One register an instruction reads or writes: its cycle, and the bypass network it is on: a result on "MV" (between
    mv-slot instructions) or "VEC" (accumulators inside the vec slot) is there one cycle earlier for a reader on the same one."""

    __slots__ = ("alone", "bypass", "cycle", "leaves", "name", "reg", "sticky")

    def __init__(self, name: str, reg: str, cycle: int, bypass: str, sticky: bool):
        self.name, self.reg, self.cycle, self.bypass, self.sticky = name, reg, cycle, bypass, sticky
        self.alone = True  # (no other operand reads a part of this register in another cycle)
        self.leaves = () if reg == "sp" else tuple(pieces(reg))


def roles(ins: isa.I | Ins) -> tuple[list[Role], list[Role]]:
    """(reads, writes) of an instruction, by its operands and implicit registers."""
    key = (ins.name, tuple(sorted(ins.ops.items())))
    if key in _ROLES:
        return _ROLES[key]
    d = isa.INS[ins.name]
    timing = isa.cycles(ins.name, ins.ops)
    rd, wr = [], []
    names = [(o["name"], o["dir"], ins.ops.get(o["name"])) for o in d["operands"]]
    names += [("def " + r, "out", r) for r in d["implicit_defs"]] + [("use " + r, "in", r) for r in d["implicit_uses"]]
    for role, direction, reg in names:
        if not isinstance(reg, str) or reg == "CORE_ID" or reg.lower() in ("lci",):
            continue
        reg = {"SP": "sp"}.get(reg, reg)
        cycle, net = timing[role]
        (wr if direction == "out" else rd).append(Role(role, reg, cycle or 1, net, direction == "out" and role.startswith("def ") and bool(STICKY.match(reg))))
    for r in rd:
        r.alone = not any(q.cycle != r.cycle and a[0] < b[0] + b[1] and b[0] < a[0] + a[1] for q in rd for a in r.leaves for b in q.leaves)
    _ROLES[key] = rd, wr
    return rd, wr


_ROLES: dict[tuple, tuple[list[Role], list[Role]]] = {}


class View(Machine):
    """The machine an instruction's function sees: its private registers and the core's data memory."""

    timed = True
    flight: Flight  # (set for a core with a model)

    def __init__(self, core: Core, s: np.ndarray, sp: np.ndarray):
        self.s, self.n, self.core = s, len(s), core
        self.place = core.place
        self.base = np.full(self.n, DM, np.int64)
        self.sp = sp
        self.tile_stores: list[tuple[np.ndarray, np.ndarray]] = []
        self.loads: list[np.ndarray] = []
        self.addresses: list[tuple[np.ndarray, int]] = []
        self.used: np.ndarray | None = None  # where a fill or pop really loads (one that does not makes no request)
        self.stores: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
        self.frozen: list[np.ndarray] | None = None
        self.late: dict[str, np.ndarray] = {}
        self.cycles: np.ndarray | int = 0
        self.registers: dict[int, np.ndarray] = {}
        self.bus: dict[str, np.ndarray] = {}

    def get(self, reg: str, dtype: DTypeLike = np.uint8) -> np.ndarray:
        if self.late and isinstance(reg, Operand) and reg.role in self.late:
            return get(self.late[reg.role], str(reg), dtype).copy()
        return super().get(reg, dtype)

    __getitem__ = get

    def _at(self, address: np.ndarray, nbytes: int) -> np.ndarray:
        a = np.asarray(address, np.int64) - DM
        return (a[:, None] + np.arange(nbytes)) & self.core.mask

    def load(self, address: np.ndarray, nbytes: int) -> np.ndarray:
        if self.frozen is not None and len(self.loads) < len(self.frozen):
            r = self.frozen[len(self.loads)]
        else:
            r = np.take_along_axis(self.core.dm, self._at(address, nbytes), 1)
        self.loads.append(r)
        self.addresses.append((np.asarray(address, np.int64), nbytes))
        return r.copy()

    def store(self, address: np.ndarray, data: np.ndarray, mask: np.ndarray | None = None) -> None:
        self.stores.append((np.asarray(address, np.int64), np.ascontiguousarray(data).reshape(self.n, -1).view(np.uint8).copy(), mask))


    def tile_load(self, offset: np.ndarray) -> np.ndarray:
        if self.core.model is not None and offset[0] != TIMER_LOW:
            if self.flight.value is None:  # (the access is made once, at the issue)
                self.flight.value = np.full(self.n, self.core.model.load(int(offset[0])), np.uint32)
            return self.flight.value
        self.tile = self.registers | {TIMER_LOW: np.asarray(self.cycles + np.uint64(2)).astype(np.uint32)}  # (the cycle after the next bundle's)
        return super().tile_load(offset)

    def tile_store(self, offset: np.ndarray, v: np.ndarray) -> None:
        self.tile_stores.append((offset, v))


def store_time(name: str) -> int:
    if re.match(r"ST_.*s(8|16)(_|$)", name):
        return STORE_AT + 6
    if re.match(r"VST.*(PUSH|FLUSH).*CONV", name):
        return STORE_AT + 3
    if re.match(r"VST.*_SRS", name):
        return STORE_AT + 2
    if re.match(r"VST.*(PUSH|FLUSH)", name):
        return STORE_AT + 1
    return STORE_AT


class Flight:
    """An instruction in the pipeline."""

    value: np.ndarray | None = None  # (what lda.tm got from core.model)
    own: np.ndarray | None = None  # (the pointer of a fill or pop beside a paddxm)

    def __init__(self, core: Core, ins: isa.I, t: int):
        self.ins, self.t, self.core = Ins(ins), t, core
        self.clock, self.registers = core.clock, core.tile
        self.rd, self.wr = roles(ins)
        # A load into its own pointer or counter: the step is there from cycle 1 to the loaded value's.
        self.stepped = {w.name for w in self.wr if any(q.cycle > w.cycle and q.leaves == w.leaves for q in self.wr if q.name == "dst")}
        self.late: dict[str, np.ndarray] = {}  # operand -> the state at its read time, where its register is read twice
        for r in self.rd:
            if not r.alone and r.name in self.ins.ops:
                x = Operand(r.reg)
                x.role = r.name
                setattr(self.ins, r.name, x)
        self.f = OPS[ins.name]
        self.slot = isa.INS[ins.name]["slot"]
        self.s = core.read_state(self.rd)
        for w in self.wr:  # (a sticky flag: the function sees 0, so its result is what this instruction raises)
            if w.sticky:
                for o, k in w.leaves:
                    self.s[:, o:o + k] = 0
        self.sp = core.sp.copy()
        self.res: View | None = None
        self.frozen: list[np.ndarray] | None = None
        self.taken: Flight | None = None  # a later instruction that uses this one's conversion unit in the same cycle
        self.over: Flight | None = None  # the earlier one of such a pair
        self.shares: Callable[[View], None] | None = None  # what a paddxm and an access of the lda slot do to each other's result (``_address_unit``)
        self.mv_bus, self.conv = core.mv_bus, core.conv if ins.name == "VCONV_bfp16ebs16_last" else None  # (what the readers of ``data_path.py`` see)
        flags = isa.INS[ins.name].get("flags", [])
        self.tile = "_TM_" in ins.name  # (the tile's registers, not the memory: done at the issue)
        self.loads = "mayLoad" in flags and not self.tile
        self.stores = "mayStore" in flags and not self.tile
        self.partial = self.stores and store_time(ins.name) == STORE_AT + 6
        self.lines: np.ndarray | None = None  # (an lda.tm and an st.tm of one bundle: the address that both use)
        self.word: np.ndarray | None = None  # (a part-word store: what it read)
        ev: dict[int, list[tuple]] = {}
        for r in self.rd:
            if r.cycle > 1:
                ev.setdefault(t + r.cycle - 1, []).append(("read", r))
        self.sequenced = [w for w in self.wr if w.reg in SEQUENCED]
        for w in self.sequenced:
            ev.setdefault(t + w.cycle - 1, []).append(("sequence", w))
        for w in self.wr:
            ev.setdefault(t + w.cycle, []).append(("write", w))
            if w.bypass:
                ev.setdefault(t + w.cycle - 1, []).append(("forward", w))
        if self.loads or self.partial:
            ev.setdefault(t + LOAD_AT, []).append(("load", None))
        if self.stores:
            ev.setdefault(t + store_time(ins.name), []).append(("store", None))
            if self.partial:
                ev.setdefault(t + PART_AT, []).append(("part", None))
        self.events = ev
        self.link = link_of(ins.name)  # (the end of a link that it uses: linked.py)
        if self.link == "mcd" and not core.links and not get(self.s, "crMCDEn").any():
            self.link = None  # (it sends nothing)
        if self.link:
            if not core.links:
                raise NotImplementedError(f"{isa.text(ins)}: a stream or cascade needs a link (linked.py)")
            self.blocks = "_nb" not in ins.name
            self.given: tuple[bool, Word | None] = (False, None)  # (whether its word was there, the word)
            self.head = core.head  # (what a stream read without a word gets)
            self.room = True
            self.unit: Flight | None = None  # (the vec slot's receive that has the unit in the same cycle as this vmov)
            if self.link in ("ms", "mcd"):
                ev.setdefault(t + 1, []).append(("give", None))
            else:
                ev.setdefault(t + (6 if self.link == "ss" else next(r.cycle for r in self.rd if r.reg == "crSCDEn")), []).append(("take", None))

    def wants(self) -> np.ndarray:
        """[n]: whether a receive takes a word (its operands are read)."""
        index = next((k for k in ("r", "c") if k in self.ins.ops), None)
        there = self.view().get(getattr(self.ins, index)) < 4 if index else np.ones(self.core.n, bool)
        return there & (get(self.s, "crSCDEn") == 1)

    def shared_word(self, v: View) -> None:
        """A receive whose word comes from the unit as the vec slot's one, due in the same cycle, has set it."""
        other = self.unit
        assert other is not None
        index = other.view().get(getattr(other.ins, "r" if "r" in other.ins.ops else "c"))
        there = other.given[1] if other.given[0] else np.zeros((self.core.n, 64), np.uint8)
        assert isinstance(there, np.ndarray)
        at = pieces(str(self.ins.ops["dst"]))
        word = expand(there, index, 256)[:, :sum(k for _, k in at)]
        for (o, k), a in zip(at, itertools.accumulate((k for _, k in at), initial=0), strict=False):
            v.s[:, o:o + k] = word[:, a:a + k]

    def sent(self) -> list:
        """What a stream write or a send puts into its link: (word, TLAST) or 64 bytes."""
        p = self.result().ports
        if self.link == "mcd":
            return [w for w, on in p.cascade_sent if on.any()]
        return [(w, tlast) for w, tlast, ok in p.stream_sent if ok.any()]

    def view(self) -> View:
        v = View(self.core, self.s.copy(), self.sp.copy())
        v.frozen, v.late, v.cycles, v.registers, v.tile_lines, v.own = self.frozen, self.late, self.clock, self.registers, self.lines, self.own
        if self.core.model is not None:
            v.flight = self
        v.bus = {"mv": self.mv_bus, "conv": self.conv.result().bus["conv"] if self.conv else self.core.conv0}
        if self.link:
            p = v.ports = Ports(v.n)
            p.last, p.last_tlast = self.head
            p.room = np.full(v.n, self.room, np.int64)
            if (word := self.given[1]) is not None:
                if isinstance(word, tuple):
                    p.feed_stream(*word)
                else:
                    p.feed_cascade(word)
        return v

    def result(self) -> View:
        if self.res is None:
            v = self.view()
            self.f(v, self.ins)
            if self.link and self.unit:
                self.shared_word(v)
            if self.taken:
                (_ups_together if self.ins.name.startswith("VLDA") else _fixed_together)(self, v)
                return v
            if self.over:
                _overflow(self, v)
            if self.shares:
                self.shares(v)
            self.res = v
        return self.res

    def landing(self, r: Role) -> np.ndarray:
        """The state [n, BLOCK] that holds the result ``r``."""
        if r.name not in self.stepped:
            return self.result().s
        v, ins = self.view(), Ins(isa.I(self.ins.name, **{**self.ins.ops, "dst": "r0"}))
        self.f(v, ins)
        return v.s

    def read_instead(self, operand: str, value: np.ndarray) -> None:
        """The operand's port gave ``value`` (uint8 [n, bytes]), not the register's."""
        if self.ins.ops[operand] == "sp":  # (it is not in the state's block)
            self.sp, self.res = value.copy().view(np.uint32)[:, 0].astype(np.int64), None
            return
        x = Operand(self.ins.ops[operand])
        x.role = operand
        setattr(self.ins, operand, x)
        self.late[operand] = self.s.copy()
        at = 0
        for o, k in pieces(str(x)):
            self.late[operand][:, o:o + k] = value[:, at:at + k]
            if self.slot == "st" and X_SOURCE.fullmatch(str(x)):  # (pushes read the parts of an ex, qx or qex register one by one)
                self.s[:, o:o + k] = value[:, at:at + k]
            at += k
        self.res = None

    def refresh(self, r: Role) -> None:
        if r.alone:
            self.core.read_into(self.s, r)
        else:
            self.late[r.name] = self.s.copy()
            self.core.read_into(self.late[r.name], r)
        self.res = None


def _ups_together(f: Flight, v: View) -> None:
    """vlda.ups and a vups 6 cycles later: one unit. Shift, sign and factor are the vups', and so are the input's lower half and, if it has
    64 bytes, the upper one. Each half gives two outputs (the second is 0 for a factor of 2); the load's register takes the same ones as always. The load raises no
    srUPS_of."""
    b = f.taken
    assert b is not None
    m, i = View(f.core, b.s, b.sp), b.ins
    x, y = m.get(i.src), v.loads[0]
    factor = 2 if "_2x_" in i.name else 4
    half = [x[:, :32], x[:, 32:] if x.shape[1] == 64 else y[:, 32:]]
    out = [np.zeros((v.n, 64), np.uint8)] * 4
    for k, h in enumerate(half):
        if h.shape[1]:
            r, _ = integer_formats.ups_vec(h, factor=factor, mode=m.get("crUPSMode"), shift=m.get(i.su), sat=m.get("crSat"), signed=m.get("upsSign" + i.name[-1]))
            out[2 * k:2 * k + r.shape[1] // 64] = [r[:, q:q + 64] for q in range(0, r.shape[1], 64)]
    o = OFF["srUPS_of"][0]
    v.s[:, o:o + 4] = 0
    lanes = (0, 2) if "_2x_" in f.ins.name else (0, 1, 2, 3)
    for lane, (p, k) in zip(lanes, pieces(str(f.ins.ops["dst"])), strict=False):
        v.s[:, p:p + k] = out[lane]


def _overflow(f: Flight, v: View) -> None:
    """The vups' srUPS_of in the case above is its own, but after a vlda.ups.4x of 32 bytes a vups.2x of 64 bytes sees only the lower half's."""
    assert f.over is not None
    first = f.over.ins
    if not (first.name.startswith("VLDA") and "_4x_" in first.name and len(pieces(str(first.ops["dst"]))) == 2 and "_2x_" in f.ins.name):
        return
    m = View(f.core, f.s, f.sp)
    x = m.get(f.ins.src)
    if x.shape[1] == 64:
        r = integer_formats.ups_vec(x[:, :32], factor=2, mode=m.get("crUPSMode"), shift=m.get(f.ins.su), sat=m.get("crSat"), signed=m.get("upsSign" + f.ins.name[-1]))
        v.s[:, OFF["srUPS_of"][0]] = r[1]


def _fixed_together(f: Flight, v: View) -> None:
    """A .flt2fx form of inv, sqrt or invsqrt and a mov .flt2fx 3 cycles later: one converter, which gives the later one's number to both."""
    b = f.taken
    assert b is not None
    v.s[:, OFF[str(f.ins.ops["d0"])][0]:][:, :4] = b.result().s[:, OFF[str(b.ins.ops["d0"])][0]:][:, :4]
    o = OFF["srFPCnvFl2Fx"][0]
    v.s[:, o:o + 4] = 0


def _address_unit(stack: Flight, access: Flight) -> None:
    """``paddxm`` steps sp in the address unit of the lda slot. Beside an access of that slot with a pointer (or a ``padda``), one pointer is there for both: the
    OR of the two. An access that steps its pointer by a modifier has one step too: the OR of two immediates, or of an immediate and m; of two m registers the
    ``paddxm``'s, but the access's in a 3D form. The steps by dj inside of a dimension stay. Both registers then get the one sum; a pop adds its bytes to
    its pointer before the OR, and a fill or pop that starts a stream takes its place in the line from its own pointer: the FIFO's logic reads the register, only
    the address unit sees the OR. Any other access (an offset, a fill, a plain pop) only uses the pointer, and both registers get their own."""
    i, ops = access.ins, access.ins.ops
    ptr, sp = str(ops["ptr"]), stack.sp.copy()
    own = access.own = get(access.s, ptr, np.uint32).astype(np.int64)
    put(access.s, ptr, (own | sp).astype(np.uint32))
    if "ptr_out" not in ops or not ("mod" in ops or "imm" in ops):
        def alone(v: View) -> None:
            if "ptr_out" in ops:
                put(v.s, ptr, (get(v.s, ptr, np.uint32).astype(np.int64) - (own | sp) + own & ADDRESS).astype(np.uint32))
        access.shares = alone
        return
    signed = lambda reg: get(access.s, reg, np.int32).astype(np.int64)
    m = "mod" in stack.ins.ops
    step = signed(str(stack.ins.ops["mod"])) if m else stack.ins.imm
    if "imm" in ops:
        i.imm = i.imm | step  # ty: ignore[invalid-assignment]
    elif not (m and "_3D" in i.name):
        k = f"m{str(ops['mod'])[1]}"
        put(access.s, k, np.asarray(step if m else signed(k) | step, np.int32))

    if "_POP_" in i.name:  # (its bytes are added before the OR)
        size = int(i.name.split("_")[2]) // 8
        late = (own + size | sp) - ((own | sp) + size)

        def popped(v: View) -> None:
            put(v.s, ptr, (get(v.s, ptr, np.uint32).astype(np.int64) + late & ADDRESS).astype(np.uint32))
        access.shares = popped

    def both(v: View) -> None:
        v.sp = get(access.result().s, ptr, np.uint32).astype(np.int64)
    stack.shares = both


class Core:
    def __init__(self, program: bytes, dm: np.ndarray, *, state: np.ndarray | None = None, banks: np.ndarray | int = 0, model: Tile | None = None):
        """state: the registers at the start (None: ``isa.state.reset``). banks: the states of the data memory's arbiters at the start ([n, 8] or one for all: 0, 1, 2). model: a ``tile.Tile``."""
        if "VADD_8" not in OPS:  # (``control_flow.py`` registers a few of its own)
            load_all()
        self.program = program
        self.dm = np.ascontiguousarray(dm).copy()
        self.n = len(self.dm)
        self.model, self.mask = model, 0xFFFF  # (the bits of a data address that dm is indexed by)
        if model is not None:
            own, self.dm, self.mask = self.dm, np.zeros((self.n, 0x40000), np.uint8), 0x3FFFF
            self.dm[:, :own.shape[1]] = own
        self.s = reset(self.n) if state is None else state.copy()
        self.sp = np.full(self.n, DM, np.int64)
        self.time = 0
        self.halt: int | None = None  # the time of the last bundle after a done
        self.agenda: dict[int, list[tuple[Flight, str, Role | None]]] = {}
        self.bypass: dict[tuple[str, int, int], tuple[int, np.ndarray]] = {}  # (network, leaf) -> (time its write lands, value)
        start = {r: self._reg(r) for r in SEQUENCED}
        same = all((v == v[0]).all() for v in start.values())
        self.seq = Sequencer(program, **({r: int(v[0]) for r, v in start.items()} if same and start["le"][0] else {"le": ADDRESS}))
        self.shown = dict(self.seq.regs)  # (what of the sequencer's registers the state holds)
        self.trace: list[tuple[int, int]] | None = None
        self.issued = 0
        self.unknown: set[str] = set()
        self.outputs: dict[int, Flight] = {}  # the last st.tm and vmov mcd by their time
        self.late: dict[int, Flight] = {}  # the last vst.srs, pushes and flushes by theirs
        self.tile: dict[int, np.ndarray] = {}  # the tile's registers that lda.tm and st.tm use: offset -> uint32 [n]
        self.banks = Banks(self.n, banks)
        self.part = np.zeros(self.n, np.int64)  # the address of the last part-word store
        self.mv_bus, self.conv0 = np.zeros((self.n, 64), np.uint8), np.zeros((self.n, 72), np.uint8)  # (``data_path.py``; unknown at the start)
        self.counters: list[Flight] = []  # the last bundles' reads of the cycle counter
        self.requests: list[dict[int, tuple[bool, int, int]]] = [{} for _ in range(self.n)]  # per data set: bundle -> its lock instruction
        self.conflicts: list[tuple[int, np.ndarray]] = []  # (the bundle whose accesses need them, stall cycles [n])
        self.conv: Flight | None = None  # the last instruction that used the block-float converter
        self.units: dict[tuple[str, int], Flight] = {}  # (conversion unit, time of issue) -> the instruction that uses it cycles later
        self.watch: list[tuple[int, str, np.ndarray, int]] | None = None  # (time of issue, def, addresses, bytes) of every access
        self.links: dict[str, Cascade | Loopback | ControlPort] = {}  # the ends of its links: "ss", "ms", "scd", "mcd" (linked.py)
        self.locks: LockUnit | None = None  # its lock unit, where linked.py runs it
        self.waited = np.zeros(self.n, np.int64)  # cycles it stood still for them
        self.stands = False  # whether the accesses of the next bundle's cycle are done and the bundle is not issued (``access``)
        self.busy = -1 << 60  # the last cycle that they need (linked.py)
        self.head: tuple[np.ndarray, np.ndarray] = np.zeros(self.n, np.uint32), np.zeros(self.n, np.uint32)  # the word last at the head of the stream input, its TLAST
        self.place = np.zeros(self.n, np.int64)  # 16 * the core's number (``rig.CORES``): CORE_ID and the headers hold the tile
        self.fetched: tuple[int, list[isa.I]] | None = None
        self.due: dict[str, list[Flight]] | None = None  # what has to give or take a word before the next bundle
        self.moves: list[tuple[int, str]] = []  # (time, link) of every word that it took or gave
        if model is not None:
            self.place[:] = PER_CORE * (4 * model.column + model.row - 2)
            model.attach(self)

    # --- registers -------------------------------------------------------------------------------------------------------
    def read_into(self, s: np.ndarray, r: Role) -> None:
        for o, k in r.leaves:
            s[:, o:o + k] = self.s[:, o:o + k]
            if r.bypass and (hit := self._forwarded(r.bypass, o, k)) is not None:
                for (bo, bk), v in hit:
                    lo, hi = max(o, bo), min(o + k, bo + bk)
                    s[:, lo:hi] = v[:, lo - bo:hi - bo]

    def _forwarded(self, net: str, o: int, k: int) -> list[tuple[tuple[int, int], np.ndarray]] | None:
        h = [((leaf[1], leaf[2]), v) for leaf, (_, v) in self.bypass.items() if leaf[0] == net and leaf[1] < o + k and o < leaf[1] + leaf[2]]
        return h or None

    def read_state(self, rd: list[Role]) -> np.ndarray:
        s = self.s.copy()
        if self.bypass:
            for r in rd:
                if r.bypass and r.cycle == 1:
                    self.read_into(s, r)
        return s

    # --- time ------------------------------------------------------------------------------------------------------------
    def upcoming(self) -> tuple[int, list[isa.I]]:
        """(address, instructions) of the bundle that ``step`` issues next."""
        if self.fetched is None:
            pc, code = self.seq.issue()
            self.fetched = pc, self.decode(pc, code)
        return self.fetched

    def step(self, *, arrived: bool = False) -> None:
        """One bundle: what is due at this time, then the bundle the sequencer issues, and the accesses that are at the memory in its cycle, if ``access``
        has not done them (arrived)."""
        t = self.time
        if arrived:
            self.waited, self.stands = self.waited - 1, False
        self._go_on()
        pc, ins = self.upcoming()
        self.fetched = None
        if self.model is not None:
            self.model.issue(t, pc, int(self.clock[0]))
        for r, v in self.seq.regs.items():
            if v != self.shown[r]:
                self.s[:, OFF[r][0]:OFF[r][0] + 4] = np.full((self.n, 1), v, np.uint32).view(np.uint8)
                self.shown[r] = v
        due = self.agenda.pop(t, [])
        self._land([(f, r) for f, what, r in due if what == "write" and r is not None and r.reg not in SEQUENCED])
        self.bypass = {k: x for k, x in self.bypass.items() if x[0] > t}
        for f, what, r in due:
            if what == "forward" and r is not None:
                v = f.result()
                for o, k in r.leaves:
                    self.bypass[r.bypass, o, k] = (f.t + r.cycle, v.s[:, o:o + k].copy())
        for f, what, r in due:
            if what == "read" and r is not None:
                f.refresh(r)
        if self.trace is not None:
            self.trace.append((t, pc))
        later = [f for f, what, _ in due if what == "sequence"]
        flights: list[Flight] = []
        for i in ins:
            if i.name.startswith(("NOP", "EVENT")) or i.name in TAKEN_JUMPS or i.name in ("JZ", "JNZ"):
                continue
            if i.name == "DONE":
                self.halt = t + 4
                continue
            if i.name.startswith(("ACQ", "REL")):
                self._lock(i, t)
                continue
            if i.name not in OPS:
                self.unknown.add(i.name)
                raise NotImplementedError(f"{isa.text(i)} ({i.name}) at {pc:#x} has no function")
            f = Flight(self, i, t)
            flights.append(f)
            for unit, first, second, apart in SHARED_UNITS:
                if second.match(i.name) and (g := self.units.get((unit, t - apart))) is not None:
                    g.taken, g.res, f.over = f, None, g
                elif first.match(i.name):
                    self.units = {k: x for k, x in self.units.items() if k[1] > t - 8} | {(unit, t): f}
            if CONV.match(i.name):
                self.conv = f
            if f.stores and not f.partial and store_time(i.name) != STORE_AT:
                self.late = {k: x for k, x in self.late.items() if k > t - 8} | {t: f}
            if OUTPUT.match(i.name):
                self.outputs = {k: x for k, x in self.outputs.items() if k > t - 8} | {t: f}
            if "cntr" in i.name or (f.tile and f.ins.name.startswith("LDA")):
                self.counters.append(f)
            for at, evs in f.events.items():
                if at == t:
                    later += [f for w, _ in evs if w == "sequence"]
                else:
                    self.agenda.setdefault(at, []).extend((f, w, r) for w, r in evs)
        stack = next((f for f in flights if f.ins.name.startswith("PADDXM")), None)
        access = next((f for f in flights if f.slot == "lda" and "ptr" in f.ins.ops), None)
        if stack and access:
            _address_unit(stack, access)
        self._shared_reads(ins, flights, [(f, r) for f, what, r in due if what == "read" and r is not None])
        for f in (f for f in flights if f.slot == "mv"):  # (the bus keeps what it carried: the OR of two registers, if the port gave that)
            new = drive(f.view(), f.ins)
            if any(x is not None for x in new):
                self.mv_bus = np.concatenate([self.mv_bus[:, 32 * k:32 * k + 32] if x is None else x for k, x in enumerate(new)], 1)
        tile = [f for f in flights if f.tile]
        if len(tile) == 2:
            lines = [tile_access.address(View(self, f.s, f.sp), f.ins) for f in tile]
            tile[0].lines = tile[1].lines = lines[0] | lines[1]
        for f in tile:
            f.result()
        for f in tile:  # (a load beside a store reads the old value; the next bundle's load the new one)
            for offset, v in f.result().tile_stores:
                if self.model is not None:
                    self.model.store(int(offset[0]), int(v[0]))
                    continue
                for a in np.unique(offset):
                    self.tile = self.tile | {int(a): np.where(offset == a, v, self.tile.get(int(a), np.zeros(self.n, np.uint32))).astype(np.uint32)}
        for f in later:
            for r in f.sequenced:
                self.seq.write(r.reg, self._one(get(f.result().s, r.reg, np.uint32), r.reg))
        self._jumps(ins)
        self.seq.retire()
        self.time += 1
        self.issued += 1
        if not arrived:
            self._arrive()
        for f in self.counters:  # (a bank conflict in its cycle holds back the bundle that reads the counter; lda.tm reads the timer a cycle after the next bundle)
            if f.t + f.tile == t:
                f.clock, f.res = self.clock - np.uint64(1 + f.tile), None
        self.counters = [f for f in self.counters if f.t + f.tile > t]
        if self.model is not None:
            self.model.check()

    def _arrive(self) -> None:
        """The accesses that are at the memory in this cycle: those of the bundle 4 cycles before."""
        at = self.time + self.stands
        due = self.agenda.get(at, [])
        here = [x for x in due if x[1] in MEMORY]
        if here:
            self.agenda[at] = [x for x in due if x[1] not in MEMORY]
        for f in (f for f, what, _ in here if what == "part"):
            self.part = f.result().raw
        if accesses := [x for x in here if x[1] != "part"]:
            self._memory(accesses)

    def access(self) -> int:
        """The accesses that are at the memory in the cycle in which the next bundle would be issued. ``step(arrived=True)`` issues it then; without it the core
        waits in this cycle and the line to the memory goes on by a place. An access that comes more than 4 cycles after the last bundle that was issued has
        not left the core yet and waits with it. Returns the cycles that a bank conflict adds, in which the line stands (the same for all data sets)."""
        self._go_on()
        self.stands = True
        self.waited = self.waited + 1
        before = self.banks.stalls.copy()
        self._arrive()
        if self.model is not None:
            self.model.check()  # (of a wait that never ends too)
        return self._one((self.banks.stalls - before).astype(np.int64), "bank conflicts")

    def _go_on(self) -> None:
        """After a cycle of a wait: the accesses in the line come one cycle earlier against the core's bundles."""
        if self.stands:
            self.stands = False
            for t in range(self.time + 2, self.time + LOAD_AT):
                due = self.agenda.get(t, [])
                if any(x[1] in MEMORY for x in due):
                    self.agenda.setdefault(t - 1, []).extend(x for x in due if x[1] in MEMORY)
                    self.agenda[t] = [x for x in due if x[1] not in MEMORY]

    def _shared_reads(self, ins: list[isa.I], flights: list[Flight], late: list[tuple[Flight, Role]]) -> None:
        """Readers that meet on one read port (``data_path.py``). late: what earlier instructions read in this cycle."""
        bus = agu_bus(ins)
        if bus:  # (a jump drives it too, and is no flight)
            v = functools.reduce(np.bitwise_or, [self.sp.astype(np.uint32) if r == "sp" else self._reg(r) for r in bus]).view(np.uint8).reshape(self.n, 4)
            for f in flights:
                if (f.ins.name in AGU_MOVES or f.ins.name.startswith(AGU_STORES)) and str(f.ins.ops["src"]).rstrip("0123456789") in AGU_FILES and (
                        f.ins.ops["src"] not in bus or len(bus) > 1):
                    f.read_instead("src", v)
        now = {f.slot: f for f in flights}
        self._fifo_reads(now, late)
        out = next((k for k in ("src", "id") if "st" in now and re.fullmatch(r"r\d+", str(now["st"].ins.ops.get(k, "")))), None)  # (id: a stream header's)
        second = {"st": str(now["st"].ins.ops[out])} if out else {}
        if "mv" in now and now["mv"].ins.name == "ADD_NC_mv_add_rr":
            second["mv"] = str(now["mv"].ins.ops["s1"])
        if second:  # (the r file's port: add.nc's second source, else the st slot's)
            r = second.get("mv") or second["st"]
            if len(second) == 2 and out:
                now["st"].read_instead(out, self._bytes(r))
            for f, x in late:
                if f.partial and x.name == "src":
                    f.read_instead("src", self._bytes(r))
        index = now["ldb"] if "ldb" in now and now["ldb"].ins.name.startswith("VLDB_4x") else None
        store = now["st"] if "st" in now and X_SOURCE.fullmatch(str(now["st"].ins.ops.get("src", ""))) else None
        if index or store:
            lanes = x_lanes(self.s, str(store.ins.ops["src"]) if store else "", str(index.ins.ops["src"]) if index else "")
            for f in (index, store) if index and store else ():
                self._read_port(f, next(x for x in roles(f.ins)[0] if x.name == "src"), from_lanes(self.s, str(f.ins.ops["src"]), lanes))
            for f, x in late:
                if f.ins.name.startswith("VUNPACK") and x.name == "src":
                    self._read_port(f, x, from_lanes(self.s, x.reg, lanes))
        r = str(now["mv"].ins.ops.get("src", "")) if "mv" in now else ""
        if ACC_SOURCE.fullmatch(r):
            for f, x in late:
                if f.slot == "vec" and x.name == "acc2":
                    self._read_port(f, x, accumulator_read(self.s, x.reg, r))

    def _read_port(self, f: Flight, x: Role, v: np.ndarray) -> None:
        """The operand gets ``v``, but a forwarded result does not come through the port."""
        at = 0
        for o, k in x.leaves:
            for (bo, bk), w in (self._forwarded(x.bypass, o, k) if x.bypass else None) or ():
                lo, hi = max(o, bo), min(o + k, bo + bk)
                v[:, at + lo - o:at + hi - o] = w[:, lo - bo:hi - bo]
            at += k
        f.read_instead(x.name, v)

    def _fifo_reads(self, now: dict[str, Flight], late: list[tuple[Flight, Role]]) -> None:
        half = {s: now[s] for s in ("st", "mv") if s in now and FIFO_HALF.match(str(now[s].ins.ops.get("src", "")))}
        banks = {}  # (of lfl0 and lfl1, and of lfh0 and lfh1, one is read: vmov's)
        for f in half.values():
            r = str(f.ins.ops["src"])
            banks[BANKS[OFF[r][0]]] = r
        if len(half) == 2:
            v = functools.reduce(np.bitwise_or, [self._bytes(r) for r in banks.values()])
            for f in half.values():
                f.read_instead("src", v)
        for f, x in late:
            if f.slot == "lda" and x.reg in ("lf0", "lf1"):
                for b, (o, k) in enumerate(x.leaves):
                    if b in banks:
                        f.s[:, o:o + k] = self._bytes(banks[b])
                        f.res = None

    def _land(self, results: list[tuple[Flight, Role]]) -> None:
        """The results of one cycle. A flag that is raised lands first: a move into its register wins."""
        plain = []
        for f, r in results:
            v = f.result()
            if r.reg == "sp":
                self.sp = v.sp.copy()
            for o, k in r.leaves:
                if r.sticky:
                    self.s[:, o:o + k] |= v.s[:, o:o + k]
            if not r.sticky:
                plain.append((f, r))
        shared: dict[tuple[int, Port], list[tuple[Flight, Role]]] = {}
        for f, r in plain:
            shared.setdefault(port(f.ins.name, f.slot, r.name, r.reg, r.cycle, (id(f), r.name)), []).append((f, r))
        layers = []  # (rank, what a port writes)
        for (rank, name), x in shared.items():
            if len(x) == 1:
                f, r = x[0]
                layers.append((rank, [(o, k, s[:, o:o + k]) for s in (f.landing(r),) for o, k in r.leaves]))
            else:
                assert isinstance(name, str)  # (a port of its own has one result)
                layers.append((rank, meet(name, [(f.t, f.slot, r.reg, f.landing(r)) for f, r in x])))
        if len(layers) == 1:
            for o, k, v in layers[0][1]:
                self.s[:, o:o + k] = v
            return
        best = np.full(BLOCK, 99)
        for rank, written in sorted(layers, key=lambda x: x[0]):
            for o, k, v in written:
                b = best[o:o + k]
                first, too = b > rank, b == rank
                if first.any():
                    self.s[:, o:o + k][:, first] = v[:, first]
                if too.any():
                    self.s[:, o:o + k][:, too] |= v[:, too]
                b[first] = rank

    def _memory(self, due: list[tuple[Flight, str, Role | None]]) -> None:
        """The accesses of one cycle: loads read what is there before the stores, except in the banks that serve the store first."""
        want = np.zeros((self.n, 3, 8), bool)
        loads, stores = [], []
        for f in (f for f, what, _ in due if what == "load"):
            f.frozen, f.res = None, None
            loads.append((f, f.result()))
        lines = None  # (what lanes 0 and 1 of a vldb.4x read: they have port A, and the lda slot's load beside it gets their halves of a line)
        for f, v in loads:
            if f.ins.name.startswith("VLDB_4x"):
                lines = np.stack([v.addresses[k][0] & -64 for k in (0, 1)], 1)
        reads: list[tuple[Flight, int | None, int, np.ndarray]] = []  # flight, which of its loads (None: a part-word store's word), unit, address of each byte
        for f, v in loads:
            u, lookup = UNIT.get(f.slot, 2), f.ins.name.startswith("VLDB_4x")
            f.frozen = v.loads
            for k, (a, size) in enumerate(v.addresses):
                reads.append((f, k, k // 2 if lookup else u, a[:, None] + np.arange(size)))
                if lookup:  # (a lane reads one half of its line: lanes 0, 1 through port A, 2, 3 through B)
                    want[:, k // 2] |= touched((a & -64) + 32 * (k % 2), 32)
                elif u or lines is None:
                    want[:, u] |= touched(a, size) if v.used is None else touched(a, size) & v.used[:, None]
                if self.watch is not None:
                    self.watch.append((f.t, f.ins.name, a, size))
            if f.partial:
                a = v.stores[0][0] & ~3
                reads.append((f, None, u, a[:, None] + np.arange(4)))
                if lines is None:
                    want[:, u] |= touched(a, 4)
                if self.watch is not None:
                    self.watch.append((f.t, f.ins.name, a, 4))
        for j, (f, k, u, at) in enumerate(reads):
            if lines is not None and (u == 0 or k is None) and not f.ins.name.startswith("VLDB_4x"):
                there = np.take_along_axis(lines, (at & 63) >> 5, 1) + (at & 63)
                used = f.result().used
                u, at = 0, there if used is None else np.where(used[:, None], there, at)
                reads[j] = f, k, u, at
            self._read(f, k, np.take_along_axis(self.dm, at - DM & self.mask, 1))
        part = next((f for f, what, _ in due if what == "store" and f.partial), None)
        full = sorted((f for f, what, _ in due if what == "store" and f is not part), key=lambda f: f.t)
        if self.watch is not None:
            self.watch += [(f.t, f.ins.name, a, data.shape[1]) for f in full[:-1] for a, data, _ in f.result().stores]
        last = full[-1] if full else part
        meets = self.outputs.get(last.t + store_time(last.ins.name) - STORE_AT) if last else None  # (what has the st slot's way out in this cycle)
        lines = meets is not None and meets.tile and tile_access.address(View(self, meets.s, meets.sp), meets.ins)  # (an st.tm's address and word are on the same lines)
        if full:  # (of two stores of the st slot in one cycle the one issued later is done)
            f = full[-1]
            a, data, mask = f.result().stores[0]
            if data.shape[1] == 64:  # (what the lost ones leave behind)
                lost = [g.result().stores[0] for g in full[:-1]]
                if any(x.shape[1] <= 32 for _, x, _ in lost):  # (their width; a write of 32 bytes has no byte enables)
                    a, data, mask = f.result().raw & -32, data[:, :32], None
                elif mask is None:  # (the byte enables of the last that has some, counted from the start of each)
                    mask = next((on for _, _, on in lost[::-1] if on is not None), None)
            if lines is not False:
                a = lines & -data.shape[1]
            elif meets is not None:  # (a vmov mcd: its data is where a vector store's is)
                data = get(meets.s, str(meets.ins.ops["src"]), np.uint8)[:, :data.shape[1]]
            if self.watch is not None:
                self.watch.append((f.t, f.ins.name, a, data.shape[1]))
            want[:, 2] |= touched(a & -64, 64) if max(g.result().stores[0][1].shape[1] for g in full) == 64 else touched(a, data.shape[1])
            if part is not None and data.shape[1] > 4:  # (the address of this one, the 4 bytes of the other)
                a, data, mask = (f.result().raw if lines is False else lines) & ~3, self._word(part, self.place_of(part), meets), None
            stores.append((a, data, mask))
        if part is not None:
            a = (self.place_of(part) if lines is False else lines) & ~3
            if self.watch is not None:
                self.watch.append((part.t, part.ins.name, a, 4))
            if not stores:
                want[:, 2] |= touched(a, 4)
                stores.append((a, self._word(part, self.place_of(part), meets), None))
        before = self.banks.stalls.copy()
        turn = self.banks.cycle(want)
        if (waits := self.banks.stalls - before).any():
            f, what, _ = due[0]
            self.conflicts.append((f.t + (0 if what == "load" else store_time(f.ins.name) - STORE_AT), waits))
        for a, data, mask in stores:
            self._store(a, data, mask)
        i = np.arange(self.n)[:, None]
        for f, k, u, at in reads if stores else ():
            late = turn[:, 2] < turn[:, u] if u != 2 else np.zeros((self.n, 8), bool)
            if late.any():  # (the bytes whose bank stored first)
                old = f.word if k is None else f.frozen[k]  # ty: ignore[not-subscriptable]
                assert old is not None
                self._read(f, k, np.where(late[i, bank(at)], self.dm[i, at - DM & self.mask], old))
        for f, _ in loads:
            f.res = None

    @staticmethod
    def _read(f: Flight, k: int | None, data: np.ndarray) -> None:
        if k is None:
            f.word = data
        else:
            f.frozen[k] = data  # ty: ignore[invalid-assignment]

    def place_of(self, f: Flight) -> np.ndarray:
        """The address a part-word store writes to: that of the late store of the st slot that it met on the way (by their bundles: a wait does not part
        them), else what the shared register holds."""
        met = self.late.get(f.t + PART_AT - LATE_AT)
        return self.part if met is None else met.result().raw

    def _word(self, f: Flight, a: np.ndarray, meets: Flight | None) -> np.ndarray:
        """The word a part-word store writes: the one it read, with its bytes at the place that the address ``a`` says. That of an st.tm in its cycle, which comes the
        same way, was issued later."""
        if meets is not None and meets.tile:
            return meets.result().tile_stores[0][1].view(np.uint8).reshape(-1, 4)
        w, data = f.word.copy(), f.result().stores[0][1]  # ty: ignore[missing-union-attribute]
        k = data.shape[1]
        np.put_along_axis(w, (a & 3 & -k)[:, None] + np.arange(k), data, 1)
        return w

    def _store(self, a: np.ndarray, data: np.ndarray, mask: np.ndarray | None) -> None:
        at = (np.asarray(a, np.int64) - DM & self.mask)[:, None] + np.arange(data.shape[1])
        if mask is not None:
            data = np.where(mask, data, np.take_along_axis(self.dm, at, 1))
        np.put_along_axis(self.dm, at, data, 1)

    def decode(self, pc: int, code: bytes) -> list[isa.I]:
        if code not in _DECODED:
            (_, fmt, ins), = isa.decode(code, count=1)
            assert fmt is not None and None not in ins, f"undefined code at {pc:#x}: {code.hex()}"
            _DECODED[code] = [i for i in ins if i is not None]
        return _DECODED[code]

    def _reg(self, r: str) -> np.ndarray:
        return self.s[:, OFF[r][0]:OFF[r][0] + 4].copy().view(np.uint32)[:, 0]

    def _bytes(self, r: str) -> np.ndarray:
        return np.concatenate([self.s[:, o:o + k] for o, k in pieces(r)], 1)

    def _one(self, v: np.ndarray, what: str) -> int:
        assert (v == v[0]).all(), f"the data sets part at {self.seq.pc:#x}: {what} {v[:8]}"
        return int(v[0])

    def _jumps(self, ins: list[isa.I]) -> None:
        for i in ins:
            if i.name not in TAKEN_JUMPS and i.name not in CONDITIONAL:
                continue
            if i.name in CONDITIONAL and not self._one(np.array([jump_taken(i.name, int(x)) for x in self._reg(str(i.ops["s0"]))]), "a jump's condition"):
                continue
            if "i" in i.ops:
                to = int(i.ops["i"])
            else:
                bus = agu_bus(ins) if i.name in REGISTER_JUMPS else ("lr",)
                to = self._one(functools.reduce(np.bitwise_or, [self.sp if r == "sp" else self._reg(r).astype(np.int64) for r in bus]), "a jump's target")
            self.seq.jump(to, link=i.name.startswith("JL_"))

    def run(self, until: int | None = None, limit: int = 1 << 20) -> Core:
        """Until the bundle at ``until`` would be issued (no jump under way), or to the end of a ``done``."""
        while not (self.seq.pc == until and not self.seq.jumps) and not (self.halt is not None and self.time > self.halt):
            if self.model is not None and self.model.stuck:  # (lda.tm / st.tm with the bus off)
                break
            assert self.issued < limit, f"no end after {limit} bundles (pc {self.seq.pc:#x})"
            self.step()
        return self.drain()

    def drain(self) -> Core:
        """What is in flight lands."""
        n = self.issued
        self.seq, self.fetched = _Idle(self.seq.regs), None
        for _ in range(24):
            self.step()
        self.issued = n
        return self

    def _lock(self, i: isa.I, t: int) -> None:
        """A lock instruction changes nothing in the core: it is noted for the lock unit (``linked.advance``, ``issue_times``)."""
        ident = i.ops["id"]
        lock = self._reg(ident) if isinstance(ident, str) else np.full(self.n, ident)
        change, runs = self._reg(str(i.ops["s1"])), self._reg("r26") & 1 if "COND" in i.name else np.ones(self.n, np.uint32)
        for k in np.flatnonzero(runs):
            self.requests[k][t] = i.name.startswith("ACQ"), int(lock[k]) & 63, change_of(int(change[k]))

    def issue_times(self, k: int, unit: LockUnit, *, others: Mapping[int, tuple[int, int]] | None = None, limit: int = 1000) -> list[int]:
        """After ``run``: the cycle in which each bundle of data set k is issued, the waits for the locks of ``unit`` and for memory banks
        included (``locks.issue_times``; shorter than ``issued`` if the core waits for ever). ``run`` does not know these waits: the registers and the memory do not
        depend on them, except for a core that never goes on and for what ``mov l, cntr`` reads. ``linked.run`` with ``core.locks`` counts them as the core runs."""
        waits = {b: int(w[k]) for b, w in self.conflicts if w[k]}
        return issue_times(self.issued, self.requests[k], waits, unit, others=others, limit=limit)

    @property
    def clock(self) -> np.ndarray:
        """uint64 [n]: the cycles since the start, what ``mov l, cntr`` reads."""
        return (self.time + self.banks.stalls + self.waited).astype(np.uint64)

    @property
    def stalls(self) -> np.ndarray:
        """Cycles each data set spent waiting for its memory banks."""
        return self.banks.stalls


class _Idle(Sequencer):
    """A sequencer that issues NOPs."""

    def __init__(self, regs: dict[str, int]):
        self.regs, self.pc, self.jumps, self.nop = regs, 0, [], isa.program([1], pad=False)

    def issue(self) -> tuple[int, bytes]:
        return 0, self.nop

    def write(self, reg: str, value: int) -> None:
        self.regs[reg] = value & (0xFFFFFFFF if reg == "lc" else ADDRESS)

    def retire(self) -> None:
        pass


_DECODED: dict[bytes, list[isa.I]] = {}
