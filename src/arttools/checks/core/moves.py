"""Scalar moves, pointer arithmetic, ``sp``, the loads and stores of the lda and st slots, and loads and stores that are in flight together: the
operands that random states do not reach, every register as source and destination, and two results for one register."""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Sequence

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import BLOCK, MEM, PER_CORE, blank, done, get, put, window
from ...npu.harness import run
from ...npu.rig import CORES, Rig
from ...sim import addressing, machine, memory_order
from ...sim import moves as family
from ..fuzz import fuzz
from ..report import Report, compare, describe_state, part
from ..sweep import Job, sweep
from ..work import spread

MOVE = "MOV_alu_mv_mv_mv_scl"
CNTR = "MOV_alu_mv_mv_mv_cntr2l"


def operand_class(name: str, operand: str) -> str:
    return next(o["class"] for o in isa.INS[name]["operands"] if o["name"] == operand)


def registers_of(name: str, operand: str) -> list[str]:
    return isa.CLASSES[operand_class(name, operand)]


def states(n: int, rng: np.random.Generator) -> np.ndarray:
    """Random states, the special registers at random canonical values too (``le`` odd, so that no loop triggers)."""
    s = fuzz(blank(n), rng)
    for r, (bits, _) in machine.STORAGE.items():
        if r.startswith(("cr", "sr")) or "Sign" in r or r in ("lr", "ls", "le"):
            put(s, r, rng.integers(0, 1 << bits, n).astype(np.uint32) | (r == "le"))
    put(s, "lc", rng.integers(0, 1 << 32, n, np.uint64).astype(np.uint32))
    return s


class Fresh:
    """Random states, handed out a few at a time and made 4096 at a time: 16 alone cost as much as a few hundred of them."""

    def __init__(self, rng: np.random.Generator):
        self.rng, self.left = rng, blank(0)

    def __call__(self, n: int = PER_CORE) -> np.ndarray:
        if n > len(self.left):
            self.left = states(max(n, 4096), self.rng)
        out, self.left = self.left[:n], self.left[n:]
        return out


def edges(n: int, rng: np.random.Generator, extra: tuple[int, ...] = ()) -> np.ndarray:
    """32-bit values, half of them from the edges of the register widths."""
    e = np.array([0, 1, 0xFFFFFFFF, 0x7FFFF, 0x80000, 0xFFFFF, 0x100000, 0x7FFFFFFF, 0x80000000, 0xFFF7FFFF, 0xFFF80000, 2, 3, 63, 64, *extra], np.uint32)
    return np.where(rng.random(n) < 0.5, e[rng.integers(0, len(e), n)], rng.integers(0, 1 << 32, n, np.uint64).astype(np.uint32))


def source_edges(s: np.ndarray, reg: str, rng: np.random.Generator) -> None:
    """The edges of 32 and 20 bits into a source register, as the register keeps them."""
    v = edges(len(s), rng)
    r = isa.ASM2REG.get(reg, reg)
    if r in machine.STORAGE:
        bits, sign = machine.STORAGE[r]
        w = v.astype(np.int64) & (1 << bits) - 1
        if sign:
            w = np.where(w >> bits - 1 & 1, w - (1 << bits), w)
        v = w.astype(np.uint32)
    put(s, r, v | (r == "le"))


def any_ops(name: str, rng: np.random.Generator, **fixed: object) -> dict:
    """Random operands without the registers that the test's code needs (``sp``, the loop registers)."""
    while True:
        ops = isa.random_ops(name, rng)
        ops.update(fixed)  # ty: ignore[no-matching-overload]
        if not {"sp", "lc", "ls", "le"} & {str(v) for v in ops.values()}:
            return ops


# --- tests with code of their own ---------------------------------------------------------------------------------------

@dataclasses.dataclass
class Test:
    """``code`` (one snippet per row of ``before``) has to leave ``want``; ``ins`` is named in a difference."""

    label: str
    ins: isa.I
    code: list[bytes]
    before: np.ndarray
    want: np.ndarray


BATCH = 1 << 14


def verify(r: Report, tests: Sequence[Test]) -> None:
    total: dict[str, list] = {}
    first = 0
    while first < len(tests):
        end, n = first, 0
        while end < len(tests) and (end == first or n + len(tests[end].before) <= BATCH):
            n += len(tests[end].before)
            end += 1
        batch = tests[first:end]
        with Rig() as rig:
            out = run(rig, [c for t in batch for c in t.code], np.concatenate([t.before for t in batch]))
        for t, got in zip(batch, np.split(out, np.cumsum([len(t.before) for t in batch])[:-1]), strict=True):
            wrong = np.flatnonzero(compare(got, t.want) | ~done(got))
            tally = total.setdefault(t.label, [0, 0, []])
            tally[0] += len(got)
            tally[1] += len(wrong)
            # (``describe_state`` cannot print an operand that is sp or CORE_ID: the instruction then goes as text)
            ins = str(t.ins) if {"sp", "CORE_ID"} & set(t.ins.ops.values()) else t.ins
            tally[2] += [f"{t.ins}: {describe_state(ins, t.before[i], got[i], t.want[i])}" for i in wrong[:1]]
        first = end
    for label, (n, bad, texts) in total.items():
        r.count(label, n, bad, texts)


def same(snippet: bytes, n: int) -> list[bytes]:
    return [snippet] * n


def union(s: np.ndarray, ins: Sequence[isa.I]) -> np.ndarray:
    """Every instruction from the old state, their results together."""
    out = s.copy()
    for i in ins:
        x = machine.run(i, s)
        out[x != s] = x[x != s]
    return out


# --- moves ------------------------------------------------------------------------------------------------------------

def pairs_of(name: str) -> list[tuple[str, str]]:
    """Every destination and source register but sp and CORE_ID, which have their own parts."""
    return [(d, s) for d in registers_of(name, "dst") for s in registers_of(name, "src") if d != "sp" and s not in ("sp", "CORE_ID")]


PAIRS = 512


def pair_jobs(item: tuple[str, int, int], rng: np.random.Generator) -> list[Job]:
    """item: (def, chunk of its register pairs, step through them)."""
    fresh = Fresh(rng)
    name, chunk, step = item
    jobs = []
    for d, s in pairs_of(name)[::step][chunk * PAIRS:(chunk + 1) * PAIRS]:
        x = fresh()
        source_edges(x, s, rng)
        if d == "le":
            put(x, s, get(x, s) | 1)
        jobs.append(Job(I(name, dst=d, src=s), x))
    return jobs


@part
def register_moves(r: Report) -> None:
    """Every move gives its source to its destination for every pair of registers of its classes, values at the edges of 20 and 32 bits."""
    step = r.pick(1, 11)
    sweep(r, pair_jobs, [(name, k, step) for name in family.MOVES for k in range(-(-len(pairs_of(name)[::step]) // PAIRS))])


KINDS = ("r5", "p3", "dc1", "dj2", "dn3", "m4", "s1", "lr", "lc", "ls", "crSat", "crRnd", "srFPFlags", "crFPNlfMask")


def destinations(name: str) -> list[str]:
    return [d for d in registers_of(name, "dst") if d != "sp"]


def short_imm_jobs(item: tuple[str, str, int], rng: np.random.Generator) -> list[Job]:
    """item: (def, destination or "" for every one, step through the immediates)."""
    fresh = Fresh(rng)
    name, d, step = item
    if d:
        return [Job(I(name, dst=d, i=v), fresh()) for v in range(-1024, 1024, step)]
    dsts = destinations(name)
    jobs = [Job(I(name, dst=x, i=int(v)), fresh()) for x in dsts[::step] for v in rng.integers(-1024, 1024, 24)
            if not (x == "le" and v % 2 == 0)]
    if "le" in dsts:
        jobs += [Job(I(name, dst="le", i=int(v) | 1), fresh()) for v in rng.integers(-1024, 1024, 32)]
    return jobs


@part
def short_immediates(r: Report) -> None:
    """``mova``, ``movx`` and ``mov`` sign-extend every 11-bit immediate into registers of every width, and write every destination."""
    step = r.pick(1, 37)
    items = []
    for name in ("MOVA", "MOVX_alu_cg", "MOV_alu_mv_mv_mv_cg"):
        items += [(name, d, step) for d in KINDS if d in destinations(name)] + [(name, "", r.pick(1, 5))]
    sweep(r, short_imm_jobs, items)


def wide_values(rng: np.random.Generator) -> list[int]:
    """Every bit, every run of low ones, the ends of 20 and 32 bits, random ones; as signed 32-bit numbers."""
    values = [1 << k for k in range(32)] + [(1 << k) - 1 for k in range(33)] + [-1, -(1 << 31), -(1 << 19), (1 << 19) - 1]
    values = [v - (1 << 32) if v >= 1 << 31 else v for v in values]
    return values + [int(v) for v in rng.integers(-(1 << 31), 1 << 31, 24)]


def movxm_jobs(item: tuple[int, int], rng: np.random.Generator) -> list[Job]:
    """item: (first destination, step through the values)."""
    fresh = Fresh(rng)
    first, step = item
    values = wide_values(np.random.default_rng(3))[::step]
    dsts = destinations("MOVXM")[first:first + 8]
    return [Job(I("MOVXM", dst=d, i=v | (d == "le")), fresh()) for d in dsts for v in values]


def control_imm_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    fresh = Fresh(rng)
    return [Job(I("MOVX_mvx_cr_imm", dst=item[0], src=v), fresh()) for v in range(0, 32, item[1])]


@part
def wide_immediates(r: Report) -> None:
    """``movxm`` writes every 32-bit value into every destination, which keeps its width of it; ``movx`` of a control register all 32 immediates."""
    step = r.pick(1, 7)
    sweep(r, movxm_jobs, [(k, step) for k in range(0, len(destinations("MOVXM")), 8)])
    sweep(r, control_imm_jobs, [(d, r.pick(1, 3)) for d in isa.CLASSES["OP_mCRm"]], group=11)


def add_nc_jobs(item: tuple[str, str, int, int], rng: np.random.Generator) -> list[Job]:
    """item: (def, destination, or "" for a chunk of all of them, the chunk, step)."""
    fresh = Fresh(rng)
    name, d, chunk, step = item
    jobs = []
    if d:
        for v in range(-128, 128, step):
            x = fresh()
            source_edges(x, "r9", rng)
            jobs.append(Job(I("ADD_NC_mv_add_ri", dst=d, s0="r9", imm=v), x))
        return jobs
    for x_dst in [x for x in registers_of(name, "dst") if x not in ("sp", "le")][chunk:chunk + 16:step]:
        for _ in range(4):
            x = fresh()
            source_edges(x, "r9", rng)
            source_edges(x, "r10", rng)
            ops = {"imm": int(rng.integers(-128, 128))} if name.endswith("ri") else {"s1": "r10"}
            jobs.append(Job(I(name, dst=x_dst, s0="r9", **ops), x))
    return jobs


@part
def add_nc(r: Report) -> None:
    """``add.nc`` writes the 32-bit sum to any register: all 256 immediates, every destination, sources at the edges of 20 and 32 bits."""
    step = r.pick(1, 5)
    items = [("ADD_NC_mv_add_ri", d, 0, step) for d in ("r5", "p3", "dj2", "m4", "dc1", "crSat")]
    for name in ("ADD_NC_mv_add_ri", "ADD_NC_mv_add_rr"):
        n = len([x for x in registers_of(name, "dst") if x not in ("sp", "le")])
        items += [(name, "", k, step) for k in range(0, n, 16)]
    sweep(r, add_nc_jobs, items, group=2)


# --- sp -------------------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def restore(k: int) -> bytes:
    """sp into r31 and the sp of the test at place k back."""
    return isa.program([6, I(MOVE, dst="r31", src="sp"), 1, I("MOVXM", dst="sp", i=int(window(k)) + BLOCK)], pad=False)


def read_back(k: int, i: bytes, sp: int | None = None) -> bytes:
    """sp set, the instruction, sp into r31 and the test's own sp again (in pieces: thousands of tests share all but one of them)."""
    pre = b"" if sp is None else isa.program([I("MOVXM", dst="sp", i=sp), 2], pad=False)
    return pre + i + restore(k % PER_CORE)


def writes_sp(label: str, i: isa.I, s: np.ndarray, sp: np.ndarray | None = None) -> Test:
    """A test of an instruction that writes sp (which was ``sp``, else the block's end): the state afterwards with r31 = sp."""
    n = len(s)
    m = machine.Machine(s, 0, sp)
    machine.OPS[i.name](m, machine.Ins(i))
    m["r31"] = m.sp
    one = isa.program([i], pad=False)
    return Test(label, i, [read_back(k, one, None if sp is None else int(sp[k])) for k in range(n)], s, m.s)


@part
def sp_writes(r: Report) -> None:
    """``mov``, ``movxm`` and ``add.nc`` write all 20 bits of ``sp``, from every source register and at any alignment."""
    rng = r.rng("sp writes")
    fresh = Fresh(rng)
    tests = []
    for src in isa.CLASSES["OP_mMvSclSrc"][::r.pick(1, 5)]:
        if src == "CORE_ID":
            continue
        x = fresh()
        if src != "sp":
            source_edges(x, src, rng)
        tests.append(writes_sp("sp as the destination of every source register", I(MOVE, dst="sp", src=src), x))
    values = [1 << k for k in range(31)] + [-1, -2, 3, 7, 15, 31, 0x70001]
    tests += [writes_sp("movxm and mov of an immediate into sp", I("MOVXM", dst="sp", i=v), fresh()) for v in values]
    tests += [writes_sp("movxm and mov of an immediate into sp", I("MOV_alu_mv_mv_mv_cg", dst="sp", i=v), fresh())
              for v in (-1024, -1, 0, 1, 2, 3, 1023)]
    for _ in range(r.pick(64, 4)):
        x = fresh()
        source_edges(x, "r9", rng)
        source_edges(x, "r10", rng)
        tests.append(writes_sp("add.nc into sp", I("ADD_NC_mv_add_rr", dst="sp", s0="r9", s1="r10"), x))
        tests.append(writes_sp("add.nc into sp", I("ADD_NC_mv_add_ri", dst="sp", s0="r9", imm=int(rng.integers(-128, 128))), x.copy()))
    verify(r, tests)
    s = blank(PER_CORE * len(values))
    code = [read_back(k, isa.program([I("MOVXM", dst="sp", i=values[k // PER_CORE])], pad=False)) for k in range(len(s))]
    with Rig() as rig:
        got = get(run(rig, code, s), "r31")
    r.arrays("sp keeps the low 20 bits, no alignment forced", got, np.repeat(np.array(values) & 0xFFFFF, PER_CORE).astype(np.uint32),
             lambda k: f"movxm sp, {values[k // PER_CORE]:#x}")


@part
def sp_modify(r: Report) -> None:
    """``paddxm [sp]`` adds an immediate (all 8192 multiples of 64) or a modifier to ``sp`` in 20 bits, also across the wrap."""
    rng = r.rng("sp modify")
    fresh = Fresh(rng)
    step = r.pick(1, 61)
    tests = [writes_sp("all 8192 immediates", I("PADDXM_pstm_sp_imm", imm=v), fresh()) for v in range(-(1 << 18), 1 << 18, 64 * step)]
    for v in [-4096, -4095, -1, 0, 1, 4095, *rng.integers(-4096, 4096, r.pick(122, 4))]:
        sp = edges(PER_CORE, rng) & 0xFFFFF
        tests.append(writes_sp("sp at the edges of 20 bits", I("PADDXM_pstm_sp_imm", imm=int(v) * 64), fresh(), sp.astype(np.int64)))
    for k in range(8):
        for _ in range(r.pick(16, 2)):
            x = fresh()
            source_edges(x, f"m{k}", rng)
            sp = edges(PER_CORE, rng) & 0xFFFFF
            tests.append(writes_sp("sp and the modifier at the edges of 20 bits", I("PADDXM_pstm_sp", mod=f"m{k}"), x, sp.astype(np.int64)))
    verify(r, tests)


@part
def sp_as_source(r: Report) -> None:
    """Every move that can read ``sp`` gives its 20 bits to every destination, whatever value it has."""
    rng = r.rng("sp source")
    fresh = Fresh(rng)
    tests = []
    for name in family.MOVES:
        if "sp" not in registers_of(name, "src"):
            continue
        for d in registers_of(name, "dst")[::r.pick(1, 7)]:
            if d == "sp":
                continue
            x = fresh()
            sp = (edges(PER_CORE, rng) & 0xFFFFF).astype(np.int64)
            i = I(name, dst=d, src="sp")
            code = [isa.program([I("MOVXM", dst="sp", i=int(sp[k])), 2, i, 6, I("MOVXM", dst="sp", i=int(window(k)) + BLOCK), 1], pad=False)
                    for k in range(PER_CORE)]
            tests.append(Test("sp as the source", i, code, x, machine.run(i, x, 0, sp)))
    verify(r, tests)


# --- CORE_ID and the cycle counter ------------------------------------------------------------------------------------

@part
def core_id(r: Report) -> None:
    """``CORE_ID`` reads as column << 16 | row on each of the 32 cores."""
    rng = r.rng("core id")
    s = states(PER_CORE * len(CORES), rng)
    value = np.repeat(np.array([c << 16 | row for c, row in CORES], np.uint32), PER_CORE)
    tests = []
    for name in family.MOVES:
        if "CORE_ID" not in registers_of(name, "src"):
            continue
        for d in ("r0", "r31", "p0", "m1", "dj2", "dn3", "dc4", "s0", "lr", "crSat", "srCarry", "lc", "ls"):
            if d not in registers_of(name, "dst"):
                continue
            i = I(name, dst=d, src="CORE_ID")
            tests.append(Test("CORE_ID into registers of every width", i, same(isa.program([i], pad=False), len(s)), s, machine.run(i, s)))
    verify(r, tests)
    i = I(MOVE, dst="r0", src="CORE_ID")
    with Rig() as rig:
        got = get(run(rig, isa.program([i], pad=False), s), "r0")
    r.arrays("column << 16 | row", got, value, lambda k: f"core {CORES[k // PER_CORE]}")


@part
def cycle_counter(r: Report) -> None:
    """``mov l, cntr`` reads a 64-bit count of cycles into any of the 16 pairs: a second read n + 1 cycles after the first is n + 1 larger."""
    rng = r.rng("counter")
    n = r.pick(512, 32)
    pairs = [(I(CNTR, dst=f"l{k}"), I(CNTR, dst=f"l{(k + 1) % 16}")) for k in range(16)]
    jobs = [(gap, states(n, rng)) for gap in r.pick((0, 1, 2, 3, 4, 5, 8, 13, 21, 50, 100, 200), (0, 1, 13, 200))]
    outs = []
    with Rig() as rig:
        for gap, s in jobs:
            code = [isa.program([a, *([gap] if gap else []), b], pad=False) for a, b in pairs]
            outs.append(run(rig, [c for c in code for _ in range(n)], np.concatenate([s] * 16)).reshape(16, n, -1))
    for (gap, s), out in zip(jobs, outs, strict=True):
        for k, ((a, b), got) in enumerate(zip(pairs, out, strict=True)):
            first = get(got, f"l{k}", np.uint64)
            m = machine.Machine(s)
            m.cycles = first
            machine.OPS[CNTR](m, machine.Ins(a))
            m.cycles = first + np.uint64(gap + 1)
            machine.OPS[CNTR](m, machine.Ins(b))
            r.states(f"two reads {gap + 1} apart", s, got, m.s)
            r.arrays(f"the second read is {gap + 1} larger", get(got, f"l{(k + 1) % 16}", np.uint64) - first, np.full(first.shape, gap + 1, np.uint64))


# --- pointer arithmetic -----------------------------------------------------------------------------------------------

def post_modify_jobs(item: tuple[str, str, int], rng: np.random.Generator) -> list[Job]:
    """item: (unit, "imm" or "reg", step)."""
    fresh = Fresh(rng)
    u, form, step = item
    jobs = []
    if form == "imm":
        for imm in range(-512, 512, 64):
            for p in isa.CLASSES["eP"][::step]:
                x = fresh()
                put(x, p, edges(PER_CORE, rng, (0xFFE00, 0x1FF, 0xFFFC0, 448, 512)) & 0xFFFFF)
                jobs.append(Job(I(f"PADD{u}_pstm_nrm_imm", ptr=p, imm=imm), x))
        return jobs
    for p in isa.CLASSES["eP"][::step]:
        for k in range(8):
            for _ in range(4):
                x = fresh()
                put(x, p, edges(PER_CORE, rng) & 0xFFFFF)
                source_edges(x, f"m{k}", rng)
                jobs.append(Job(I(f"PADD{u}_pstm_nrm", ptr=p, mod=f"m{k}"), x))
    return jobs


@part
def post_modify(r: Report) -> None:
    """``padda``, ``paddb`` and ``padds`` add an immediate or a modifier to a pointer in 20 bits, pointers and modifiers at the edges."""
    sweep(r, post_modify_jobs, [(u, form, r.pick(1, 3)) for u in "ABS" for form in ("imm", "reg")])


NEAR = [0, 1, 2, 3, 4, 7, 8, 0x3FFFF, 0x7FFFF, 0x80000, 0x80001, 0xFFFFE, 0xFFFFF]
SMALL = [0, 1, 2, 0x7FFFF, 0x80000, 0xFFFFF]


def product_states(k: int, values: list[list[int]], rng: np.random.Generator) -> np.ndarray:
    """States whose registers dn_k, dc_k (and dn_k+4, dc_k+4) run through the cartesian product of the values."""
    g = np.stack([a.ravel() for a in np.meshgrid(*values, indexing="ij")], 1)
    g = np.concatenate([g, g[rng.integers(0, len(g), -len(g) % PER_CORE)]])
    s = states(len(g), rng)
    for j, reg in enumerate([f"dn{k}", f"dc{k}", f"dn{k + 4}", f"dc{k + 4}"][:len(values)]):
        put(s, reg, g[:, j].astype(np.uint32))
    return s


def set_of(name: str, k: int) -> dict[str, str]:
    """The operands that name register set k of a 2D or 3D def."""
    return {"mod": f"d{k}_3d", "dcl": f"dc{k}", "dch": f"dc{k + 4}"} if "_3D" in name else {"mod": f"d{k}", "dc": f"dc{k}"}


def point(i: isa.I, s: np.ndarray, rng: np.random.Generator, off: np.ndarray | None = None) -> None:
    """The pointer (and index) of a load or store so that it accesses the window at byte ``off`` (random: any byte)."""
    n = len(s)
    a = window(np.arange(n)).astype(np.int64) + (rng.integers(0, MEM - 80, n) if off is None else off)
    ptr = str(i.ops.get("ptr"))
    if i.name.startswith("PADD"):
        put(s, ptr, (edges(n, rng) & 0xFFFFF).astype(np.uint32))
        return
    if i.name.endswith("_idx"):
        a = a - get(s, str(i.ops["dj"])).astype(np.int32).astype(np.int64)
    elif i.name.endswith("_idx_imm"):
        a = a - int(i.ops["imm"])
    put(s, ptr, (a & addressing.MASK).astype(np.uint32))


COUNTER_DEFS = [n for n in isa.INS if isa.INS[n]["mnemonic"].startswith(("padd", "lda", "st")) and ("_2D" in n or "_3D" in n) and "TM" not in n]


def counter_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    """item: (def, step through the values)."""
    name, step = item
    three, padd_only = "_3D" in name, name.startswith("PADD")
    jobs = []
    for k in range(4 if three else 8):
        if three:
            v = [SMALL] * 4 if padd_only else [[0, 1, 0x80000, 0xFFFFF]] * 4
        else:
            v = [NEAR] * 2 if padd_only else [[*NEAR[::2], 0x80000]] * 2
        s = product_states(k, v, rng)[::step]
        s = s[:len(s) // PER_CORE * PER_CORE] if len(s) >= PER_CORE else np.resize(s, (PER_CORE, BLOCK))
        i = I(name, **isa.random_ops(name, rng) | set_of(name, k))
        point(i, s, rng)
        jobs.append(Job(i, s))
    return jobs


@part
def addressing_counters(r: Report) -> None:
    """Every 2D and 3D pointer step, load and store, with sizes and counts in every relation over the 20-bit edges, on every register set."""
    sweep(r, counter_jobs, [(n, r.pick(1, 3)) for n in COUNTER_DEFS], group=4)


def word(s: np.ndarray, reg: str) -> np.ndarray:
    """A register's value as int64, read as signed."""
    return get(s, reg).astype(np.int32).astype(np.int64)


@part
def counter_rule(r: Report) -> None:
    """A 2D or 3D counter counts up from 0: below the size (unsigned 20 bits) it takes the inner jump and adds 1, else the outer step and 0.

    A 3D step takes the second set's jump while its counter is below its size and only then the first set's modifier; the second set's modifier is
    never used."""
    rng = r.rng("rule")
    every = r.pick(1, 7)
    jobs = []
    for three, k in [(False, k) for k in range(8)] + [(True, k) for k in range(4)]:
        s = product_states(k, [SMALL] * 4 if three else [NEAR] * 2, rng)[::every]
        s = s[:len(s) // PER_CORE * PER_CORE]
        i = I(f"PADDA_{'3D' if three else '2D'}", ptr="p3", **set_of("_3D" if three else "_2D", k))
        jobs.append((three, k, s, i))
    with Rig() as rig:
        outs = [run(rig, isa.program([i], pad=False), s) for _, _, s, i in jobs]
    for (three, k, s, _), got in zip(jobs, outs, strict=True):
        p, count, size = (word(s, reg) & 0xFFFFF for reg in ("p3", f"dc{k}", f"dn{k}"))
        stride, mod = word(s, f"dj{k}"), word(s, f"m{k}")
        inner = count < size
        if three:
            count2, size2 = (word(s, reg) & 0xFFFFF for reg in (f"dc{k + 4}", f"dn{k + 4}"))
            stride2 = word(s, f"dj{k + 4}")
            outer = ~inner & (count2 < size2)
            step = np.where(inner, stride, np.where(outer, stride2, mod))
            r.arrays("3D: the outer counter", get(got, f"dc{k + 4}").astype(np.int64) & 0xFFFFF,
                     np.where(inner, count2, np.where(outer, count2 + 1, 0)))
        else:
            step = np.where(inner, stride, mod)
        texts = [f"set {k}: count {int(x):#x}, size {int(y):#x}" for x, y in zip(count, size, strict=True)]
        d = "3D" if three else "2D"
        r.arrays(f"{d}: the pointer", get(got, "p3").astype(np.int64) & 0xFFFFF, (p + step) & 0xFFFFF, texts.__getitem__)
        r.arrays(f"{d}: the counter", get(got, f"dc{k}").astype(np.int64) & 0xFFFFF, np.where(inner, count + 1, 0), texts.__getitem__)


# --- loads and stores -------------------------------------------------------------------------------------------------

LOAD_DEFS = [n for n in family.LOADS if not n.endswith("_spill")]
STORE_DEFS = [n for n in family.STORES if not n.endswith("_spill")]


def immediates(name: str) -> list[int]:
    m = isa.IMMEDIATES[operand_class(name, "imm")]
    return list(range(m["min"], m["max"] + 1, m["step"]))


def access_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    """item: (load or store def, step): every byte offset, every immediate, index registers at the edges."""
    fresh = Fresh(rng)
    name, step = item
    jobs = []
    for _ in range(-(-24 // step)):
        i = I(name, **any_ops(name, rng))
        s = fresh(64)
        point(i, s, rng, 256 + np.arange(64))
        jobs.append(Job(i, s, "every byte offset 0..63 of the address"))
    if "imm" in {o["name"] for o in isa.INS[name]["operands"]}:
        for imm in immediates(name)[::step]:
            for _ in range(max(1, 4 // step)):
                i = I(name, **any_ops(name, rng, imm=imm))
                s = fresh()
                point(i, s, rng)
                jobs.append(Job(i, s, "every immediate"))
    if name.endswith("_idx"):
        e = np.array([0, 1, 2, 3, 15, 16, -1, -2, -16, 0x7FFFF, -0x80000, 0x7FFF0, -0x7FFFF, 0x40000, -0x40000, 511], np.int64)
        for _ in range(-(-64 // step)):
            i = I(name, **any_ops(name, rng))
            s = fresh()
            put(s, str(i.ops["dj"]), rng.permutation(e).astype(np.uint32))
            point(i, s, rng)
            jobs.append(Job(i, s, "index registers at the edges of 20 bits"))
    return jobs


@part
def load_forms(r: Report) -> None:
    """Every scalar, 128-bit and 2D / 3D load: every byte offset, every immediate, index registers at the edges, the address wrapping."""
    sweep(r, access_jobs, [(n, r.pick(1, 9)) for n in LOAD_DEFS])


@part
def store_forms(r: Report) -> None:
    """Every scalar, 128-bit and 2D / 3D store: every byte offset, every immediate, index registers at the edges, the address wrapping."""
    sweep(r, access_jobs, [(n, r.pick(1, 9)) for n in STORE_DEFS])


def spill_tests(label: str, i: isa.I, s: np.ndarray, off: np.ndarray) -> Test:
    """An sp-relative access whose address before alignment is at byte ``off`` of the window."""
    sp = (window(np.arange(len(s))).astype(np.int64) + off - int(i.ops["imm"])) & addressing.MASK
    code = [isa.program([I("MOVXM", dst="sp", i=int(sp[k])), 2, i, 20, I("MOVXM", dst="sp", i=int(window(k)) + BLOCK), 1], pad=False)
            for k in range(len(s))]
    return Test(label, i, code, s, machine.run(i, s, 0, sp))


@part
def sp_relative(r: Report) -> None:
    """The ``sp``-relative loads and stores reach every immediate and every byte offset of ``sp``."""
    rng = r.rng("spill")
    fresh = Fresh(rng)
    step = r.pick(1, 29)
    tests = []
    for name in [n for n in (*family.LOADS, *family.STORES) if n.endswith("_spill")]:
        imms = immediates(name)
        for imm in imms[::step]:
            tests.append(spill_tests("every immediate", I(name, **any_ops(name, rng, imm=imm)), fresh(), 256 + rng.integers(0, 64, PER_CORE)))
        for _ in range(r.pick(16, 2)):
            tests.append(spill_tests("every byte offset 0..63 of sp", I(name, **any_ops(name, rng, imm=imms[-1])), fresh(64), 256 + np.arange(64)))
    verify(r, tests)


def forms(kind: str, size: int, defs: list[str]) -> list[str]:
    """The defs of one extension whose values are all tried: every addressing form for a byte, two for a halfword (64 KB of them each)."""
    stem = "LDA" if defs is family.LOADS else "ST"
    if size == 2:
        return [f"{stem}_{kind}_idx_imm", f"{stem}_{kind}_pstm_nrm"]
    plain = [f"{stem}_{kind}_{f}" for f in ("idx", "idx_imm", "pstm_nrm", "pstm_nrm_imm")]
    return [n for n in (*plain, f"{stem}_2D_{kind}", f"{stem}_3D_{kind}") if n in defs]


def value_jobs(item: tuple[str, int, int], rng: np.random.Generator) -> list[Job]:
    """item: (def, size in bytes, step through the values): every byte or halfword, in memory for a load, in the register for a store."""
    name, size, step = item
    total = 1 << 8 * size
    values = np.arange(0, total, step, dtype=np.uint32)
    jobs = []
    if name.startswith("LDA"):
        i = I(name, **any_ops(name, rng))
        n = -(-len(values) // PER_CORE) * PER_CORE
        for first in range(0, n, 16384):
            v = np.resize(values, n)[first:first + 16384]
            s = states(len(v), rng)
            off = 256 + size * rng.integers(0, 64 // size, len(v))
            point(i, s, rng, off)
            data = v.astype(np.uint16).view(np.uint8).reshape(len(v), 2)[:, :size]
            np.put_along_axis(s, off[:, None] + np.arange(size), data, 1)
            jobs.append(Job(i, s, f"all {total} values loaded"))
        return jobs
    i = I(name, **any_ops(name, rng, src="r7"))
    n = -(-max(len(values), 4096 // step) // PER_CORE) * PER_CORE
    for first in range(0, n, 16384):
        v = np.resize(values, n)[first:first + 16384]
        s = states(len(v), rng)
        put(s, "r7", v | (rng.integers(0, 1 << 32 - 8 * size, len(v), np.uint64).astype(np.uint32) << np.uint32(8 * size)))
        point(i, s, rng, 256 + np.arange(len(v)) % 128)
        jobs.append(Job(i, s, f"all {total} values stored, the source's upper bits random"))
    return jobs


@part
def every_value(r: Report) -> None:
    """A byte or halfword load extends every value with its sign or with zeros, a byte or halfword store takes the register's low bits."""
    step = r.pick(1, 61)
    items = [(n, size, step) for kind, size in (("s8", 1), ("u8", 1), ("s16", 2), ("u16", 2)) for n in forms(kind, size, family.LOADS)]
    items += [(n, size, step) for kind, size in (("s8", 1), ("s16", 2)) for n in forms(kind, size, family.STORES)]
    sweep(r, value_jobs, items)


@part
def low_address_bits(r: Report) -> None:
    """A load or store ignores the address bits below its access size without a trap, and a post-modified pointer keeps them."""
    rng = r.rng("low bits")
    n = 64
    s = states(n, rng)
    off = np.arange(n)
    put(s, "p3", (window(off) + 256 + off).astype(np.uint32))
    memory = s[:, :MEM].copy()
    cases = [("LDA_u16_pstm_nrm_imm", 2, "dst", "r7"), ("LDA_dms_lda_pstm_nrm_imm", 4, "dst", "r7"), ("LDA_dmv_lda_q_pstm_nrm_imm", 16, "dst", "q1"),
             ("ST_s16_pstm_nrm_imm", 2, "src", "r7"), ("ST_dms_sts_pstm_nrm_imm", 4, "src", "r7"), ("ST_dmv_sts_q_pstm_nrm_imm", 16, "src", "q1")]
    with Rig() as rig:
        for name, size, key, reg in cases:
            step = 2 * size
            i = I(name, **{key: reg, "ptr": "p3", "imm": step})
            got = run(rig, isa.program([i], pad=False), s)
            base = 256 + (off & -size)
            at = base[:, None] + np.arange(size)
            if name.startswith("LDA"):
                r.arrays(f"{name}: reads the aligned address", get(got, reg).reshape(n, -1).view(np.uint8)[:, :size], np.take_along_axis(memory, at, 1),
                         lambda k: f"pointer at byte {256 + k}")
            else:
                want = memory.copy()
                np.put_along_axis(want, at, get(s, reg).reshape(n, -1).view(np.uint8)[:, :size], 1)
                r.arrays(f"{name}: writes the aligned address", got[:, :MEM], want, lambda k: f"pointer at byte {256 + k}")
            r.arrays(f"{name}: the pointer keeps the low bits", get(got, "p3"), get(s, "p3") + np.uint32(step))


def conflict_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    """item: (def, how often): the loaded or stored register is also the pointer, a modifier, a size, a jump or a counter."""
    fresh = Fresh(rng)
    name, times = item
    reg = "dst" if name.startswith("LDA") else "src"
    cls = operand_class(name, reg)
    jobs = []
    for _ in range(times):
        ops = any_ops(name, rng)
        used = [str(ops["ptr"])]
        if "_2D" in name:
            k = int(str(ops["mod"])[1])
            used += [f"m{k}", f"dn{k}", f"dj{k}", f"dc{k}"]
        elif "_3D" in name:
            k = int(str(ops["mod"])[1])
            used += [f"{x}{j}" for x in ("m", "dn", "dj", "dc") for j in (k, k + 4)]
        else:
            k = 0
            used += [str(ops[x]) for x in ("mod", "dj") if x in ops]
        for x in used:
            if x not in isa.CLASSES[cls]:
                continue
            i = I(name, **{**ops, reg: x})
            s = fresh()
            if "_2D" in name or "_3D" in name:
                for j in (k, k + 4)[:2 if "_3D" in name else 1]:
                    put(s, f"dn{j}", rng.integers(0, 3, PER_CORE).astype(np.uint32))
                    put(s, f"dc{j}", rng.integers(0, 3, PER_CORE).astype(np.uint32))
            point(i, s, rng)
            jobs.append(Job(i, s))
    return jobs


@part
def address_register_conflicts(r: Report) -> None:
    """A load's destination or a store's source may also be a register of the address: the address takes the old value."""
    names = [n for n in (*LOAD_DEFS, *STORE_DEFS) if operand_class(n, "dst" if n.startswith("LDA") else "src") in ("OP_mLdaScl", "OP_mSclSt")]
    sweep(r, conflict_jobs, [(n, r.pick(4, 1)) for n in names], group=4)


# --- two or more instructions -------------------------------------------------------------------------------------------

def together(label: str, program: list, s: np.ndarray, want: np.ndarray, ins: isa.I) -> Test:
    return Test(label, ins, same(isa.program(program, pad=False), len(s)), s, want)


@part
def shared_register_set(r: Report) -> None:
    """One 2D or 3D register set serves the three address units in one bundle: each advances its own pointer, the counters step once."""
    rng = r.rng("shared")
    fresh = Fresh(rng)
    tests = []
    sets = [("2D", k) for k in range(8)] + [("3D", k) for k in range(4)]
    for slots, (form, k) in itertools.product(("AB", "AS", "BS", "ABS"), sets):
        for _ in range(r.pick(8, 1)):
            s = fresh()
            for j in (k, k + 4)[:1 if form == "2D" else 2]:
                put(s, f"dn{j}", rng.integers(0, 3, PER_CORE).astype(np.uint32))
                put(s, f"dc{j}", rng.integers(0, 4, PER_CORE).astype(np.uint32))
            ptr = rng.permutation(8)
            b = [I(f"PADD{u}_{form}", ptr=f"p{ptr[j]}", **set_of(f"_{form}", k)) for j, u in enumerate(slots)]
            tests.append(together("2 or 3 pointers advanced in one bundle", [b], s, union(s, b), b[0]))
    chain = []
    for form, k in sets:
        ops = set_of(f"_{form}", k)
        for _ in range(r.pick(8, 1)):
            s = fresh()
            for j in (k, k + 4)[:1 if form == "2D" else 2]:
                put(s, f"dn{j}", rng.integers(0, 3, PER_CORE).astype(np.uint32))
                put(s, f"dc{j}", rng.integers(0, 4, PER_CORE).astype(np.uint32))
            ptr = rng.permutation(8)
            b = [I(f"LDA_{form}_dms_lda", dst="r5", ptr=f"p{ptr[0]}", **ops), I(f"PADDB_{form}", ptr=f"p{ptr[1]}", **ops),
                 I(f"ST_{form}_dms_sts", src="r6", ptr=f"p{ptr[2]}", **ops)]
            q = s.copy()
            for j, off in ((0, 256), (2, 512)):
                put(q, f"p{ptr[j]}", (window(np.arange(PER_CORE)) + off).astype(np.uint32))
            tests.append(together("a load, a pointer step and a store in one bundle", [b], q, union(q, b), b[0]))
            steps = [I(f"PADD{'ABS'[int(u)]}_{form}", ptr="p3", **ops) for u in rng.integers(0, 3, 9)]
            chain.append(together("9 steps of one pointer in 9 cycles, each in a random slot", steps, s, machine.run(steps, s), steps[0]))
    verify(r, tests + chain)


@part
def delayed_moves(r: Report) -> None:
    """``mov.dN`` loses its value when a later mv- or long-slot instruction, another ``mov.dM`` too, writes an r register in the same cycle."""
    rng = r.rng("delayed")
    fresh = Fresh(rng)
    second = {"mov": lambda d: I(MOVE, dst=d, src="r20"), "mov #": lambda d: I("MOV_alu_mv_mv_mv_cg", dst=d, i=77),
              "add.nc": lambda d: I("ADD_NC_mv_add_ri", dst=d, s0="r20", imm=3), "movxm": lambda d: I("MOVXM", dst=d, i=123456789),
              "movx": lambda d: I("MOVX_alu_cg", dst=d, i=5), "mova": lambda d: I("MOVA", dst=d, i=6)}
    second |= {f"mov.d{k}": (lambda d, k=k: I(f"MOV_d{k}", dst=d, src="r20")) for k in range(1, 7)}
    tests = []
    for n, (name, make) in itertools.product(range(1, 7), second.items()):
        late = int(name[5:]) if name.startswith("mov.d") else 0
        for gap, other in itertools.product(range(max(1, n - late - 1), n - late + 2), ("r", "p")):
            if other == "p" and name.startswith(("movx", "mov.d")) and name != "movxm":
                continue
            for _ in range(r.pick(2, 1)):
                a, b = (int(x) for x in rng.choice(np.setdiff1d(np.arange(32), [20]), 2, replace=False))
                s = fresh()
                i = I(f"MOV_d{n}", dst=f"r{a}", src="r21" if a != 21 and b != 21 else "r20")
                j = make(f"r{b}" if other == "r" else f"p{b % 8}")
                lost = other == "r" and gap + late == n and name not in ("movx", "mova")
                what = "lost: a second r result in the same cycle from the mv or long slot" if lost else "kept: the second result comes elsewhere"
                tests.append(together(what, [i, *([gap - 1] if gap > 1 else []), j], s, union(s, [j] if lost else [i, j]), i))
    verify(r, tests)


@part
def same_cycle_results(r: Report) -> None:
    """Two results for one register in one cycle are ORed, but not where one of them wins.

    In a p or dc register a load is lost to ``mov``, ``movxm`` and ``mova``. In an r register ``mova`` wins over ``mul``, which wins over a load; a
    one-cycle result of the alu slot and one of the mv slot are ORed."""
    rng = r.rng("twice")
    writers = {"mov": (0, lambda d: I(MOVE, dst=d, src="r20")), "movs": (0, lambda d: I("MOVS", dst=d, src="r21")),
               "mova": (0, lambda d: I("MOVA", dst=d, i=0x2A5)), "movxm": (0, lambda d: I("MOVXM", dst=d, i=0x5A5A5)),
               "padda": (0, lambda d: I("PADDA_pstm_nrm", ptr=d, mod="m1")), "paddb": (0, lambda d: I("PADDB_pstm_nrm", ptr=d, mod="m2")),
               "padds": (0, lambda d: I("PADDS_pstm_nrm", ptr=d, mod="m3")), "or": (0, lambda d: I("OR", d0=d, s0="r20", s1="r21")),
               "mul": (1, lambda d: I("MUL", d0=d, s0="r20", s1="r22")), "lda": (6, lambda d: I("LDA_dms_lda_idx_imm", dst=d, ptr="p7", imm=4))}
    fresh = Fresh(rng)
    n = r.pick(64, 16)
    tests = []
    for d in ("p5", "dc3", "r5"):
        for (a, (la, f)), (b, (lb, g)) in itertools.combinations(writers.items(), 2):
            both = {a, b}
            if (d[0] != "p" and "padd" in a + b) or (d[0] == "r" and "movs" in both) or (d[0] != "r" and both & {"or", "mul"}):
                continue
            i, j = f(d), g(d)
            bundles: list = [[] for _ in range(7)]
            bundles[6 - la].append(i)
            bundles[6 - lb].append(j)
            program = [x or 1 for x in bundles]
            try:
                isa.program(program, pad=False)
            except (ValueError, AssertionError):  # (both in one slot)
                continue
            s = fresh(n)
            put(s, "p7", window(np.arange(n)).astype(np.uint32))
            if d[0] != "r":  # (values as the register keeps them)
                s[:, 4:7] = rng.integers(0, 256, (n, 3), np.uint8)
            x, y = get(machine.run(i, s), d), get(machine.run(j, s), d)
            order = ("mova", "mul", "lda") if d[0] == "r" else ("mov", "movxm", "mova") if "lda" in both else ()
            wins = [k for k in order if k in both]
            want = s.copy()
            put(want, d, (x if wins[0] == a else y) if wins else x | y)
            what = f"{d[:-1] or d}: {'one of the two wins' if wins else 'ORed'}"
            tests.append(together(what, program, s, want, i))
    verify(r, tests)


@part
def sp_next_cycle(r: Report) -> None:
    """A new value of ``sp`` is seen from the next cycle on by moves and ``sp``-relative accesses, in the writer's own bundle the old one."""
    rng = r.rng("stack")
    fresh = Fresh(rng)
    first, step = 2048 + 512, -256  # (offsets in the test's block: the accesses go to 512 and 256)
    write = lambda k: [I("PADDXM_pstm_sp_imm", imm=step), I("PADDXM_pstm_sp", mod="m3"), I(MOVE, dst="sp", src="r9"),
                       I("ADD_NC_mv_add_ri", dst="sp", s0="r9", imm=0), I("MOVXM", dst="sp", i=k + first + step)]
    readers = [I(MOVE, dst="r5", src="sp"), I("MOV_d2", dst="r5", src="sp"), I("LDA_dms_lda_spill", dst="r5", imm=-2048),
               I("LDA_dmv_lda_q_spill", dst="q1", imm=-2048), I("ST_dms_sts_spill", src="r6", imm=-2048), I("ST_dmv_sts_q_spill", src="q2", imm=-2048)]
    tests = []
    for j, reader, gap in itertools.product(range(5), readers, (0, 1, 2)):
        s = fresh()
        put(s, "m3", np.full(PER_CORE, step & 0xFFFFFFFF, np.uint32))
        put(s, "r9", (window(np.arange(PER_CORE)) + first + step).astype(np.uint32))
        code = []
        try:
            for k in range(PER_CORE):
                at = int(window(k))
                w = write(at)[j]
                body = [[w, reader]] if gap == 0 else [w, *([1] if gap > 1 else []), reader]
                code.append(isa.program([I("MOVXM", dst="sp", i=at + first), 2, *body, 20, I("MOVXM", dst="sp", i=at + BLOCK), 1], pad=False))
        except (ValueError, AssertionError):  # (both in one slot)
            continue
        sp = window(np.arange(PER_CORE)).astype(np.int64) + first + (step if gap else 0)
        what = "the old sp in the writer's bundle" if gap == 0 else "the new sp from the next cycle"
        tests.append(Test(what, write(0)[j], code, s, machine.run(reader, s, 0, sp)))
    verify(r, tests)


# --- loads and stores in flight together --------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Kind:
    name: str  # the def
    port: int
    size: int
    imm: tuple[int, int, int]  # range and step of the immediate
    regs: tuple[str, ...]


def _regs(prefix: str, numbers: Sequence[int]) -> tuple[str, ...]:
    return tuple(f"{prefix}{k}" for k in numbers)


_LOADED = _regs("r", [*range(8, 16), *range(20, 32)])
_LDA, _LDB, _ST = memory_order.LDA, memory_order.LDB, memory_order.ST
ACCESSES = {
    "st.s8": Kind("ST_s8_idx_imm", _LDA, 1, (-8, 8, 1), _regs("r", range(8))),
    "st.s16": Kind("ST_s16_idx_imm", _LDA, 2, (-8, 8, 2), _regs("r", range(8))),
    "lda": Kind("LDA_dms_lda_idx_imm", _LDA, 4, (-8, 8, 4), _LOADED),
    "lda.s8": Kind("LDA_s8_idx_imm", _LDA, 1, (-8, 8, 1), _LOADED),
    "lda.u16": Kind("LDA_u16_idx_imm", _LDA, 2, (-8, 8, 2), _LOADED),
    "lda q": Kind("LDA_dmv_lda_q_idx_imm", _LDA, 16, (-2, 3, 16), ("q0", "q1")),
    "vlda.256": Kind("VLDA_dmw_lda_w_idx_imm", _LDA, 32, (-1, 2, 32), _regs("wl", range(4))),
    "vlda.512": Kind("VLDA_dmx_lda_x_idx_imm", _LDA, 64, (-1, 2, 64), _regs("x", range(4))),
    "vldb.128": Kind("VLDB_128_idx_imm", _LDB, 16, (-2, 3, 16), _regs("wl", range(8, 12))),
    "vldb.256": Kind("VLDB_dmw_ldb_idx_imm", _LDB, 32, (-1, 2, 32), _regs("wl", range(8, 12))),
    "vldb.512": Kind("VLDB_dmx_ldb_x_idx_imm", _LDB, 64, (-1, 2, 64), _regs("x", range(8, 12))),
    "st": Kind("ST_dms_sts_idx_imm", _ST, 4, (-8, 8, 4), _regs("r", range(8))),
    "st q": Kind("ST_dmv_sts_q_idx_imm", _ST, 16, (-2, 3, 16), ("q2", "q3")),
    "vst.128": Kind("VST_128_dmv_sts_w_idx_imm", _ST, 16, (-2, 3, 16), _regs("wl", range(4, 8))),
    "vst.256": Kind("VST_dmw_sts_w_idx_imm", _ST, 32, (-1, 2, 32), _regs("wl", range(4, 8))),
    "vst.512": Kind("VST_dmx_sts_x_idx_imm", _ST, 64, (-1, 2, 64), _regs("x", range(4, 8))),
    "vst.srs": Kind("VST_SRS_2x_dmw_sts_srs_bm_idx_imm_srsSign0", _ST, 32, (-1, 2, 32), _regs("bmll", range(5))),
}
FIRST, REGION, POINTERS = 256, 130, 8
Step = tuple[str, str, int, int]  # (kind, register, pointer, immediate)


def access(x: Step) -> isa.I:
    kind, reg, p, imm = x
    name = ACCESSES[kind].name
    ops: dict = {"ptr": f"p{p}", "imm": imm, "src" if name.startswith(("ST", "VST")) else "dst": reg}
    return I(name, **ops, **({"su": "s0"} if kind == "vst.srs" else {}))


def sequence(rng: np.random.Generator, length: int) -> list[list[Step]]:
    """``length`` bundles of up to three accesses. Each loaded register is loaded once; no two stores of the st slot write in one cycle."""
    left = {k: list(v.regs) for k, v in ACCESSES.items()}
    slots = [[k for k, v in ACCESSES.items() if v.port == port] for port in (_LDA, _LDB, _ST)]
    p = rng.uniform(0.1, 0.9, 3)
    out: list[list[Step]] = []
    for _ in range(length):
        b: list[Step] = []
        for s in range(3):
            if rng.random() > p[s]:
                continue
            kind = slots[s][int(rng.integers(len(slots[s])))]
            v = ACCESSES[kind]
            if "ST" not in v.name[:3]:
                if not left[kind]:
                    continue
                reg = str(rng.choice(left[kind]))
                n = "".join(c for c in reg if c.isdigit())
                left = {k: [x for x in regs if not (x[0] in "wx" and reg[0] in "wx" and x.lstrip("wlx") == n) and x != reg]
                        for k, regs in left.items()}  # (its parts and the registers that contain it too)
            else:
                reg = str(rng.choice(v.regs))
            if s == 2 and kind != "vst.srs" and len(out) > 1 and any(x[0] == "vst.srs" for x in out[-2]):
                continue
            lo, hi, step = v.imm
            b.append((kind, reg, int(rng.integers(POINTERS)), int(rng.integers(lo, hi)) * step))
        out.append(b)
    return out


def fits(seq: list[list[Step]], s: np.ndarray, got: np.ndarray, place: int) -> tuple[int, str]:
    """(how many of the 9 start states of the two banks' arbiters explain all of the NPU's result, a description)."""
    base = int(window(place))
    ptr = [int(get(s[None], f"p{k}")[0]) for k in range(POINTERS)]
    todo = []
    for t, bundle in enumerate(seq):
        for x in bundle:
            kind, reg, p, imm = x
            v = ACCESSES[kind]
            data = None
            if kind == "vst.srs":
                a = (ptr[p] + imm & -v.size) - base
                data = machine.run(access(x), s[None], place)[0, a:a + v.size].tobytes()
            elif "ST" in v.name[:3]:
                data = get(s[None], reg).reshape(-1).view(np.uint8)[:v.size].tobytes()
            todo.append((reg, kind, (t, v.port, ptr[p] + imm, v.size, data, kind == "vst.srs")))
    cycles = int((get(got[None], "r18")[0] - get(got[None], "r16")[0]) & 0xFFFFFFFF)
    n = 0
    for start in itertools.product(range(3), repeat=2):
        even = memory_order.bank(base) & ~1
        arbiters = [0] * 8
        arbiters[even:even + 2] = start
        acc = [memory_order.Access(t, port, address, size, data, srs) for _, _, (t, port, address, size, data, srs) in todo]
        memory = bytearray(s[:MEM].tobytes())
        stalls = memory_order.run(acc, memory, base, arbiters)
        ok = bytes(memory) == got[:MEM].tobytes() and cycles == len(seq) + 21 + stalls  # (21: the two reads of the counter and the 20 cycles behind)
        for (reg, kind, _), a in zip(todo, acc, strict=True):
            if ok and a.data is None:
                assert a.loaded is not None
                value = get(got[None], reg).reshape(-1).view(np.uint8)
                want = np.frombuffer(bytes(a.loaded), np.uint8)
                if a.size < 4:
                    t = np.frombuffer(bytes(a.loaded), {"lda.s8": np.int8, "lda.u16": np.uint16}[kind])
                    want = np.frombuffer(t.astype(np.int64).astype(np.uint32).tobytes(), np.uint8)
                ok = bool((value[:len(want)] == want).all())
        n += ok
    text = "; ".join("{" + " | ".join(f"{k} {reg}, {ptr[p] + imm - base}" for k, reg, p, imm in b) + "}" for b in seq) + f", {cycles} cycles"
    return n, text


def judge_sequences(job: list[tuple[list[list[Step]], np.ndarray, np.ndarray, int]]) -> list[tuple[int, str]]:
    return [fits(*x) for x in job]


@part
def accesses_in_flight(r: Report) -> None:
    """Random sequences of loads and stores close to each other give the memory, registers and cycles of the model of accesses in flight.

    10 to 40 bundles with up to three accesses (lda, ldb and st slot) of 1 to 64 bytes, at any alignment, in a 130-byte region; the model
    (``arttools.sim.memory_order``) has to explain the NPU's result with one of the 9 start states of the two arbiters."""
    rng = r.rng("sequences")
    n = r.pick(8192, 256)
    lengths = (10, 16, 24, 40)
    seqs = [sequence(rng, length) for length in lengths for _ in range(n)]
    total = len(seqs)
    s = blank(total)
    s[:, :MEM] = rng.integers(0, 256, (total, MEM), np.uint8)
    for reg in [f"r{k}" for k in range(32)] + [f"q{k}" for k in range(4)] + [f"wl{k}" for k in range(12)] + [f"bmll{k}" for k in range(5)]:
        put(s, reg, rng.integers(0, 256, (total, len(get(s[:1], reg).reshape(-1).view(np.uint8))), np.uint8))
    put(s, "s0", rng.integers(0, 24, total).astype(np.uint32))
    for reg, top in (("crRnd", 14), ("crSat", 4), ("crSRSMode", 2), ("srsSign0", 2)):
        put(s, reg, rng.integers(0, top, total).astype(np.uint32))
    off = rng.integers(0, REGION, (total, POINTERS)) & np.where(rng.random((total, POINTERS)) < 0.6, -4, -1)
    for k in range(POINTERS):
        put(s, f"p{k}", (window(np.arange(total)) + FIRST + off[:, k]).astype(np.uint32))
    codes = [isa.program([I(CNTR, dst="l8"), *([access(x) for x in b] or 1 for b in q), 20, I(CNTR, dst="l9")], pad=False) for q in seqs]
    out = np.empty_like(s)
    for first in range(0, total, BATCH):
        with Rig() as rig:
            out[first:first + BATCH] = run(rig, codes[first:first + BATCH], s[first:first + BATCH])
    r.equal("sequences that got to their end", int(done(out).sum()), total)
    jobs = [[(seqs[k], s[k], out[k], k) for k in range(first, min(first + 64, total))] for first in range(0, total, 64)]
    judged = [x for chunk in spread(judge_sequences, jobs) for x in chunk]
    for j, length in enumerate(lengths):
        part_ = judged[j * n:(j + 1) * n]
        bad = [k for k, (m, _) in enumerate(part_) if not m]
        r.count(f"sequences of {length} bundles", n, len(bad), [f"sequence {j * n + k}: {part_[k][1]}" for k in bad[:2]])
    mean = float(np.mean([m for m, _ in judged]))
    r.note(f"{mean:.2f} of the 9 start states explain a sequence on average")
    r.equal("the order of the accesses shows: not every start state explains a sequence", mean < 8.5, True)


TURN = {(1, 1, 0): 1, (1, 0, 1): 2, (0, 1, 1): 0}  # three times {lda | st} of one word, does the lda see the new word -> accesses until it has priority


@part
def arbiter_states(r: Report) -> None:
    """Each access turns the arbiter of every bank it touches by one of three states, a byte or halfword store by two.

    Three bundles {lda | st} of one word show the state of a bank's arbiter, before and after one access of each kind."""
    n = 512
    w = window(np.arange(n)).astype(np.uint32)
    probe = lambda first, p: [[I("LDA_dms_lda_idx_imm", dst=f"r{first + j}", ptr=p, imm=4 * j), I("ST_dms_sts_idx_imm", src="r2", ptr=p, imm=4 * j)]
                              for j in range(3)]
    s = blank(n)
    s[:, :MEM] = 0xEE
    put(s, "r2", np.full(n, 0x22222222, np.uint32))
    put(s, "p0", w)
    put(s, "p7", w + 512)
    offsets = (0, 16, 32, 64, 96)
    for k, o in enumerate(offsets):
        put(s, f"p{k + 1}", w + 256 + o)
    cases = []
    for kind, v in ACCESSES.items():
        for k, o in enumerate(offsets):
            if o % v.size and v.size > 16:
                continue
            reg = "r20" if kind == "lda" or kind.startswith("lda.") else v.regs[-1]
            cases.append((kind, o, isa.program([*probe(8, "p0"), 6, access((kind, reg, k + 1, 0)), 12, *probe(11, "p7")], pad=False)))
    with Rig() as rig:
        out = run(rig, [c for _, _, c in cases for _ in range(n)], np.concatenate([s] * len(cases))).reshape(len(cases), n, -1)
    for (kind, o, _), got in zip(cases, out, strict=True):
        v = ACCESSES[kind]
        new = np.stack([get(got, f"r{8 + j}") == 0x22222222 for j in range(6)], 1).astype(int)
        moved = np.array([(TURN.get(tuple(b[:3]), 9) - TURN.get(tuple(b[3:]), 0)) % 3 for b in new.tolist()])
        lines = (v.size + 31) // 32
        bank = memory_order.bank(int(w[0]))
        hits = sum(memory_order.bank(int(w[0]) + 256 + o + 32 * i) == bank for i in range(lines))
        asks = 2 if kind in ("st.s8", "st.s16") else 1
        r.arrays(f"{kind} at +{o}: the arbiter turns by {asks * hits % 3}", moved, np.full(n, asks * hits % 3), lambda t: f"test {t}")


@part
def part_word_stores(r: Report) -> None:
    """Byte and halfword stores share one address register, and the st slot's write port.

    A second one 1 to 3 cycles later takes the first one's data to its own address. A store of the st slot that writes in the same cycle wins over
    it (32 bits) or lends it its address (wider)."""
    rng = r.rng("part word")
    n = r.pick(256, 64)
    s = blank(n)
    s[:, :MEM] = rng.integers(0, 256, (n, MEM), np.uint8)
    a, b, c = (4 * rng.integers(0, 40, n) for _ in range(3))
    b, c = (np.where(b == a, b + 160, b)), (np.where(c == a, c + 320, c + 320))  # (three different words)
    a, b, c = a + rng.integers(0, 4, n), (b & -4), c + rng.integers(0, 4, n)
    b += rng.integers(0, 4, n)
    wide = 16 * rng.integers(0, 6, n) + 544
    for reg, at in (("p0", a), ("p1", b), ("p2", c), ("p3", wide)):
        put(s, reg, (window(np.arange(n)) + at).astype(np.uint32))
    for reg in ("r1", "r2", "r3", "r4"):
        put(s, reg, rng.integers(0, 1 << 32, n, np.uint64).astype(np.uint32))
    put(s, "q0", rng.integers(0, 256, (n, 16), np.uint8))
    byte = lambda reg: get(s, reg).astype(np.uint8)
    memory = s[:, :MEM]
    row = np.arange(n)
    st8 = lambda reg, p: I("ST_s8_idx_imm", src=reg, ptr=p, imm=0)

    def merged(word_at: np.ndarray, place: np.ndarray, value: np.ndarray) -> np.ndarray:
        """The word at ``word_at`` of the old memory with the byte ``value`` at position ``place``."""
        w = np.stack([memory[row, word_at + k] for k in range(4)], 1)
        w[row, place] = value
        return w

    def put_word(out: np.ndarray, at: np.ndarray, w: np.ndarray) -> None:
        for k in range(w.shape[1]):
            out[row, at + k] = w[:, k]

    tests: list[tuple[str, list, np.ndarray, np.ndarray, np.ndarray]] = []  # (what, program, states, expected memory, B's byte)

    def test(what: str, program: list, want: np.ndarray) -> None:
        tests.append((what, program, s, want, b))

    for d in (1, 2, 3, 4, 5):
        want = memory.copy()
        if d >= 4:
            want[row, a] = byte("r1")
        want[row, b] = byte("r2")
        test(f"a second st.s8 {d} cycles later", [st8("r1", "p0"), *([d - 1] if d > 1 else []), st8("r2", "p1")], want)
    want = memory.copy()
    put_word(want, b & -4, merged(a & -4, b & 3, byte("r1")))
    want[row, c] = byte("r3")
    test("three stores, 2 apart: the first one's whole word stays at the second address",
         [st8("r1", "p0"), 1, st8("r2", "p1"), 1, st8("r3", "p2")], want)
    odd = (b & -4) + 1 + 2 * (row % 2)
    t = s.copy()
    put(t, "p1", (window(row) + odd).astype(np.uint32))
    want = memory.copy()
    put_word(want, odd & -4, merged(a & -4, odd & 3, byte("r1")))
    want[row, c] = byte("r3")
    program = [st8("r1", "p0"), 1, I("ST_s16_idx_imm", src="r2", ptr="p1", imm=0), 1, st8("r3", "p2")]
    tests.append(("a halfword store at an odd address moves an earlier byte to that odd address", program, t, want, odd))
    for d in (5, 6, 7):
        want = memory.copy()
        if d != 6:
            want[row, a] = byte("r1")
        put_word(want, b & -4, get(s, "r4").reshape(n, 1).view(np.uint8))
        test(f"a 32-bit store {d} cycles after a byte store", [st8("r1", "p0"), d - 1, I("ST_dms_sts_idx_imm", src="r4", ptr="p1", imm=0)], want)
        want = memory.copy()
        if d == 6:
            put_word(want, wide, merged(a & -4, a & 3, byte("r1")))
        else:
            want[row, a] = byte("r1")
            put_word(want, wide, get(s, "q0"))
        test(f"a 128-bit store {d} cycles after a byte store", [st8("r1", "p0"), d - 1, I("ST_dmv_sts_q_idx_imm", src="q0", ptr="p3", imm=0)], want)
    with Rig() as rig:
        outs = [run(rig, isa.program(program, pad=False), states_) for _, program, states_, _, _ in tests]
    for (what, _, _, want, second), got in zip(tests, outs, strict=True):
        texts = [f"A at byte {x}, B at {y}, C at {z}" for x, y, z in zip(a.tolist(), second.tolist(), c.tolist(), strict=True)]
        r.arrays(what, got[:, :MEM], want, texts.__getitem__)
