"""Control flow of an AIE2P core: the sequencing rules as pure functions, a sequencer that composes them, and the @op functions
of the flow family (what changes the machine state: jnzd's counter, locks, done; nops, events and the jumps change none).

Pure functions, each a rule measured on the NPU (the check ``flow`` compares the composed sequencer with random programs):

- ``fetch_next(fc, ls, le, lc)``: the fetch unit reads a 16-byte window; the zero-overhead loop is decided there.
- ``next_pc(pc, size, ls, le, looping)``: the program counter, a counter of its own beside the fetch unit.
- ``jump_taken(name, s0)``, ``jnzd(s0)``: conditions. ``agu_bus(ins)``: the registers whose OR is a register jump's target.
- ``change_of(s1)``, ``acquire(value, change)``, ``release(value, change)``: one access of a lock (``locks.py`` has the unit that sends them).

``Sequencer`` is the fetch unit and the program counter of one core. Per bundle: ``issue()`` returns its address and bytes,
the simulator executes it on ``seq.regs`` (lc, ls, le, lr), then calls ``write()`` and ``jump()`` for what the bundle does
to the program flow, and ``retire()``. Data registers, memory and their latencies are the simulator's."""

from __future__ import annotations

import copy
import functools

import numpy as np

from .. import isa
from .machine import Ins, Machine, op

DELAY_SLOTS = 5
PM_BYTES = 0x4000
ADDRESS = 0xFFFFF  # pc, the fetch counter, ls, le and lr are 20 bits
LOOKAHEAD = 4  # windows the fetch unit holds beyond the window of the issuing bundle's last byte
PC_WRITE = 3  # bundles after the writer from which the program counter's loop sees a write of lc, ls or le
LOCKS = 16
OWN = 48  # lock ids 48..63 are the locks of the core's own memory module
TAKEN_JUMPS = ("J_lng", "J_alumv_or", "JL_lng", "JL_alumv_or", "RET")
CONDITIONAL = ("JZ", "JNZ", "JNZD")
REGISTER_JUMPS = ("J_alumv_or", "JL_alumv_or", "JNZD")
AGU_FILES = ("p", "m", "dn", "dj", "dc", "sp")
AGU_MOVES = ("MOV_alu_mv_mv_mv_scl", *(f"MOV_d{k}" for k in range(1, 7)))
AGU_STORES = ("ST_dms_sts", "ST_2D_dms_sts", "ST_3D_dms_sts", "MOV_tlast", "MOV_nb_tlast", "MOV_st_mMStream", "MOV_nb_st_mMStream")


# --- pure rules -------------------------------------------------------------------------------------------------------

def window(address: int) -> int:
    """The program memory offset of the 16-byte window the fetch unit reads for ``address``."""
    return address & (PM_BYTES - 16)


def fetch_next(fc: int, ls: int, le: int, lc: int) -> tuple[int, int, bool]:
    """(next fetch counter, lc, whether the window at ``fc`` closes a loop pass) after the fetch of the window at ``fc``.
    The comparison takes all 20 bits: an ``le`` with low bits set does not match the fetches of an aligned loop."""
    if fc == le & ADDRESS and lc != 1:
        return ls & ADDRESS, (lc - 1) & 0xFFFFFFFF, True
    return (fc + 16) & ADDRESS, lc, False


def next_pc(pc: int, size: int, ls: int, le: int, lc: int) -> tuple[int, int]:
    """(the address after a bundle of ``size`` bytes at ``pc``, the program counter's lc). The program counter runs the loop
    on a count of its own: written with lc, decremented when a bundle at ``le`` sends it back to ``ls``."""
    if pc == le & ADDRESS and lc != 1:
        return ls & ADDRESS, (lc - 1) & 0xFFFFFFFF
    return (pc + size) & ADDRESS, lc


def jnzd(s0: int) -> tuple[int, int, bool]:
    """(d0, srCarry, taken) of ``jnzd d0, s0, p``: d0 = s0 - 1; the carry of s0 + 0xFFFFFFFF; the jump goes if s0 != 0."""
    return (s0 - 1) & 0xFFFFFFFF, int(s0 != 0), s0 != 0


def jump_taken(name: str, s0: int = 0) -> bool:
    """Whether the jump ``name`` goes; ``s0``: the condition register of jz, jnz and jnzd (all 32 bits are tested)."""
    if name == "JZ":
        return s0 == 0
    return s0 != 0 if name in ("JNZ", "JNZD") else True


def agu_bus(bundle: list[isa.I]) -> tuple[str, ...]:
    """The registers whose bitwise OR is on the bundle's address-register read bus. A ``mov`` / ``mov.dN`` source, the target
    of ``j p`` / ``jl p`` / ``jnzd`` and the data of a scalar ``st`` or a stream write (``mov ms, src``) in the files p, m, dn, dj,
    dc and sp share it: one register of each file is read, that of the mov before that of the jump before that of the store, and
    all of them drive the bus. Every one of these readers in the bundle gets the bus's value. (ret's lr, ``movs``, the address of
    ``mov.cph``, and the addresses of loads and stores do not use it.)"""
    movs = [i.ops["src"] for i in bundle if i.name in AGU_MOVES]
    jumps = [i.ops["a"] for i in bundle if i.name in REGISTER_JUMPS]
    stores = [i.ops["src"] for i in bundle if i.name.startswith(AGU_STORES)]
    files: dict[str, str] = {}
    for r in map(str, movs + jumps + stores):
        file = r.rstrip("0123456789")
        if file in AGU_FILES:
            files.setdefault(file, r)
    return tuple(files.values())


def change_of(s1: int) -> int:
    """The signed change of a lock instruction: the low 7 bits of its register."""
    return (s1 & 0x7F) - (s1 & 0x40) * 2


def own_lock(lock_id: int) -> int | None:
    """The index (0..15) among the core's own locks, or None for a neighbour's. Bits above the low 6 are ignored."""
    lock_id &= 0x3F
    return lock_id - OWN if lock_id >= OWN else None


def acquire(value: int, change: int) -> tuple[int, bool]:
    """(value, whether it succeeds) of one attempt; a core whose acquire fails stalls and the attempt repeats.
    change < 0: take -change if the value is at least that; change >= 0: wait for value == change, leave it."""
    if change < 0:
        return (value + change, True) if value >= -change else (value, False)
    return value, value == change


def release(value: int, change: int) -> tuple[int, bool]:
    """(value, whether the lock is broken now): value + change in 6 bits. A result outside 0..63 is stored modulo 64 and every
    later acquire and release of the lock waits, until the host writes 1 to the lock's bit in Locks_Overflow or Locks_Underflow."""
    return (value + change) & 0x3F, not 0 <= value + change <= 63


@functools.lru_cache(maxsize=4096)
def _size(code: bytes) -> int:
    (_, fmt, _), = isa.decode(code, count=1)
    assert fmt is not None, f"no bundle: {code.hex()}"
    return isa.FORMATS[fmt]["bits"] // 8


# --- the composed sequencer -------------------------------------------------------------------------------------------

class _Window:
    __slots__ = ("data", "fc")

    def __init__(self, data: bytes, fc: int):
        self.data, self.fc = data, fc


class Sequencer:
    """The fetch unit and program counter of one core, from a jump-like start at ``start``."""

    def __init__(self, pm: bytes, start: int = 0, *, lc: int = 0, ls: int = 0, le: int = ADDRESS, lr: int = 0):
        self.pm = pm + bytes(PM_BYTES - len(pm))
        self.regs = {"lc": lc, "ls": ls, "le": le, "lr": lr}
        self.cycle = 0
        self.pc = start
        self.fc = start
        self.pc_loop = {"lc": lc, "ls": ls, "le": le}  # the program counter's own copy (regs is the fetch unit's: programs read it)
        self.pc_writes: list[tuple[int, str, int]] = []  # (cycle from which pc_loop holds it, register, value)
        self.current: list[_Window] = []  # fetched windows of the stream being decoded
        self.filling = self.current  # the stream the fetch unit appends to
        self.offset = 0  # of the next bundle, in current[0]
        self.writes: list[tuple[str, int]] = []  # of the bundle before: land after this cycle's fetch
        self.next_writes: list[tuple[str, int]] = []
        self.jumps: list[tuple[int, int, bool, list[_Window]]] = []  # (issue cycle, target, linking, its stream)
        self.size = 0

    def _fetch(self) -> None:
        base = window(self.fc)
        fc = self.fc
        self.fc, self.regs["lc"], _ = fetch_next(fc, self.regs["ls"], self.regs["le"], self.regs["lc"])
        self.filling.append(_Window(self.pm[base:base + 16], fc))

    def _bytes(self) -> bytes:
        while len(self.current) < 2 and self.filling is self.current:
            self._fetch()
        return b"".join(w.data for w in self.current[:2]).ljust(32, b"\0")[self.offset:self.offset + 16]

    def issue(self) -> tuple[int, bytes]:
        """(pc, bytes) of the bundle of this cycle, after the fetches of the cycle and the writes of the bundle before."""
        for at, _, _, stream in self.jumps:
            if self.cycle == at + DELAY_SLOTS + 1:  # decoding moves to the target: it starts at its window's first byte
                self.current, self.offset = stream, 0
                self.pc = [t for a, t, _, _ in self.jumps if a <= at + 2][-1]  # (a jump in delay slot 1 or 2 has set it)
        self.jumps = [j for j in self.jumps if self.cycle <= j[0] + DELAY_SLOTS]
        for at, target, _, stream in self.jumps:
            if self.cycle == at + 2:
                self.fc, self.filling = target, stream
        data = self._bytes()
        self.size = _size(data)
        if self.filling is not self.current or any(self.cycle == at + 1 for at, *_ in self.jumps):
            self._fetch()  # after a jump: one window per cycle, first one more of the old stream, then the target's
        else:
            last = (self.offset + self.size - 1) // 16
            while len(self.current) < last + 1 + LOOKAHEAD:
                self._fetch()
        if any(linking and self.cycle == at + 4 for at, _, linking, _ in self.jumps):
            self.regs["lr"] = self._pc_after_slots()
        for reg, value in self.writes:
            self.regs[reg] = value
        self.writes, self.next_writes = self.next_writes, []
        return self.pc, data[:self.size]

    def _pc_after_slots(self) -> int:
        """At delay slot 4 of a jl: the value of lr, the address of its slot 5 plus that bundle's size (a loop that ends at
        slot 5 does not turn it into ls)."""
        ahead = copy.copy(self)
        ahead.regs, ahead.writes, ahead.next_writes = dict(self.regs), [], []
        ahead.pc_loop = dict(self.pc_loop)
        streams: dict[int, list[_Window]] = {}
        for stream in [self.current, self.filling] + [j[3] for j in self.jumps]:
            streams.setdefault(id(stream), list(stream))
        ahead.current, ahead.filling = streams[id(self.current)], streams[id(self.filling)]
        ahead.jumps = [(a, t, False, streams[id(s)]) for a, t, _, s in self.jumps]  # (no link in the copy: no recursion)
        ahead.retire()
        ahead.issue()
        return (ahead.pc + ahead.size) & ADDRESS

    def write(self, reg: str, value: int) -> None:
        """A write of lc, ls, le or lr by the issued bundle."""
        value &= 0xFFFFFFFF if reg == "lc" else ADDRESS
        self.writes.append((reg, value))
        if reg in self.pc_loop:
            self.pc_writes.append((self.cycle + PC_WRITE, reg, value))

    def jump(self, target: int, *, link: bool = False) -> None:
        """The issued bundle's jump goes to ``target`` after its delay slots."""
        self.jumps.append((self.cycle, target & ADDRESS, link, []))

    def retire(self) -> None:
        """Ends the bundle's cycle."""
        for at, reg, value in self.pc_writes:
            if at == self.cycle:
                self.pc_loop[reg] = value
        self.pc_writes = [w for w in self.pc_writes if w[0] > self.cycle]
        loop = self.pc_loop
        if not any(self.cycle == at + DELAY_SLOTS for at, *_ in self.jumps):  # (else a jump takes the pc: no loop step)
            self.pc, loop["lc"] = next_pc(self.pc, self.size, loop["ls"], loop["le"], loop["lc"])
        self.offset += self.size
        while self.offset >= 16:
            self.offset -= 16
            del self.current[0]
        self.cycle += 1


# --- state changes ----------------------------------------------------------------------------------------------------

@op("NOP", "NOPA", "NOPB", "NOPM", "NOPS", "NOPV", "NOPX", "NOPXM", "EVENT_event0", "EVENT_event1", "EVENT_ERROR",
    "EVENT_WARNING", "J_lng", "J_alumv_or", "JL_lng", "JL_alumv_or", "JZ", "JNZ", "RET")
def unchanged(m: Machine, i: Ins) -> None:
    """No register and no memory changes: jumps and jl's link are the sequencer's."""


@op("JNZD")
def jnzd_op(m: Machine, i: Ins) -> None:
    s0 = m.get(i.s0, np.uint32)
    m[i.d0] = s0 - np.uint32(1)
    m["srCarry"] = (s0 != 0).astype(np.uint32)


@op("DONE")
def done(m: Machine, i: Ins) -> None:
    """The core halts after four more bundles; the simulator watches ``m.done``."""
    m.done = True


def _lock(m: Machine, i: Ins, *, acquiring: bool) -> None:
    """``m.locks`` [n, 16] holds the values, ``m.broken`` [n, 16] the locks a release took out of 0..63, ``m.stalled`` [n]
    the tests whose core waits at this instruction (nothing of it has happened yet)."""
    if not hasattr(m, "locks"):
        m.locks, m.broken = np.zeros((m.n, LOCKS), np.uint8), np.zeros((m.n, LOCKS), bool)
    ids = m.get(i.id, np.uint32) if isinstance(i.id, str) else np.full(m.n, i.id)
    s1 = m.get(i.s1, np.uint32)
    active = m.get(i.s2, np.uint32) & 1 if "COND" in i.name else np.ones(m.n, np.uint32)
    m.stalled = np.zeros(m.n, bool)
    for t in np.flatnonzero(active):
        k = own_lock(int(ids[t]))
        assert k is not None, "a neighbour's lock is outside one core's state"
        value, change = int(m.locks[t, k]), change_of(int(s1[t]))
        if m.broken[t, k]:
            m.stalled[t] = True
        elif acquiring:
            value, ready = acquire(value, change)
            m.locks[t, k], m.stalled[t] = value, not ready
        else:
            m.locks[t, k], m.broken[t, k] = release(value, change)


@op("ACQ_mLockId_imm", "ACQ_mLockId_reg", "ACQ_COND_mLockId_imm", "ACQ_COND_mLockId_reg")
def acq(m: Machine, i: Ins) -> None:
    _lock(m, i, acquiring=True)


@op("REL_mLockId_imm", "REL_mLockId_reg", "REL_COND_mLockId_imm", "REL_COND_mLockId_reg")
def rel(m: Machine, i: Ins) -> None:
    _lock(m, i, acquiring=False)
