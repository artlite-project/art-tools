"""The simulator: one Python function per instruction (or group), over a batch of machine states at once.

    @op("VADD_8", "VADD_16", "VADD_32")
    def vadd(m, i):
        t = {"VADD_8": np.uint8, "VADD_16": np.uint16, "VADD_32": np.uint32}[i.name]
        m[i.d] = m.get(i.s1, t) + m.get(i.s2, t)

- ``i.<operand>`` is the operand's register name or immediate; ``i.name`` the def.
- ``m.get(reg, dtype)`` -> [n, elements] (a scalar register: [n]); ``m[reg] = value`` writes a register the way it stores
  values (p and dn keep 20 bits, m and dj sign-extend them, s 6 bits ...: the documentation, ``registers.md``).
- ``m.set(reg, value, where)``: only the tests of a mask. ``m.sticky("srSRS_of", flag)``: ors into a status register.
- ``m.load(address, nbytes)`` -> uint8 [n, nbytes]; ``m.store(address, bytes, mask=None)``: the test's own data memory (its
  state block, which holds the memory window); ``m.sp`` the stack pointer [n].

A function reads all it needs before it writes (an instruction reads its inputs before its results land). Numbers are
exact: integers in numpy types wide enough, floats by integer arithmetic on their bits unless a numpy operation is
proven identical.

``run(ins, states)``: the states after one instruction (or a list of them, each settled before the next)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import DTypeLike

from .. import isa
from ..isa.state import BLOCK, OFF, PER_CORE, get, put, window

if TYPE_CHECKING:
    from .streams import Ports

I = isa.I
OPS: dict[str, Callable] = {}
SETUP: dict[str, Callable] = {}


def op(*names: str) -> Callable:
    def deco(f: Callable) -> Callable:
        for n in names:
            assert n in isa.INS, n
            assert n not in OPS, f"{n} has two functions"
            OPS[n] = f
        return f
    return deco


class TestCase(Protocol):
    """What ``setup``'s functions know of a test: the instruction with its operands, and the addresses that it accesses."""

    name: str
    ops: dict[str, str | int]
    target: np.ndarray | None
    sp: bool


def setup(*names: str) -> Callable:
    """Registers ``f(case, states, rng)``, which shapes the random inputs of a def's tests in place (valid configuration
    words, shifts near the interesting limits). Leave a part of the tests as they are: they show what the rest does."""
    def deco(f: Callable) -> Callable:
        for n in names:
            assert n in isa.INS, n
            SETUP[n] = f
        return f
    return deco


STORAGE = {n: (r["bits"], r["extended"] == "sign") for n, r in isa.REGS.items() if "extended" in r}  # scalar register -> bits kept, sign-extended on a read


class Ins:
    """An instruction's operands as attributes."""

    if TYPE_CHECKING:  # (an operand is a register's name, unless it says otherwise here; MOVX_mvx_cr_imm's src is a number too: moves.mov_imm)
        i: int
        imm: int
        nw: int
        pcktType: int
        id: str | int
        idx: str | int
        op: str | int

        def __getattr__(self, name: str) -> str: ...

    def __init__(self, i: I):
        self.name, self.ops = i.name, i.ops
        self.asm = isa.INS[i.name]["asm"]
        for k, v in i.ops.items():
            setattr(self, k, v)


class Machine:
    # set by the functions that use them or by their caller, not in every machine
    cycles: np.ndarray | int
    done: bool
    locks: np.ndarray
    broken: np.ndarray
    stalled: np.ndarray
    ports: Ports
    raw: np.ndarray
    used: np.ndarray | None
    own: np.ndarray | None = None  # what the pointer register of a fill or pop holds, if the address unit got something else for it
    tile_lines: np.ndarray | None = None  # the address on the lines of the tile's registers, if it is not the instruction's own

    def __init__(self, s: np.ndarray, k0: int = 0, sp: np.ndarray | None = None):
        """s: the states [n, BLOCK] (a copy is changed); test j is at place k0 + j of its batch."""
        self.s = s.copy()
        self.n = len(s)
        self.place = k0 + np.arange(self.n)  # (which core and test: for what depends on the tile)
        self.base = window(self.place).astype(np.int64)
        self.sp = self.base + BLOCK if sp is None else np.asarray(sp, np.int64)
        self.sp0 = self.sp.copy()
        self.tile: dict[int, np.ndarray] = {}  # (registers of the tile, for lda.tm and st.tm)
        self.bus: dict[str, np.ndarray] = {}  # (what earlier instructions left in the data path: ``data_path.py``)

    def get(self, reg: str, dtype: DTypeLike = np.uint8) -> np.ndarray:
        if reg == "sp":
            return self.sp.astype(np.uint32 if dtype is np.uint8 else dtype)  # (a scalar register's default, as state.get)
        return get(self.s, reg, dtype).copy()

    __getitem__ = get

    def __setitem__(self, reg: str, v: np.ndarray | int) -> None:
        self.set(reg, v)

    def set(self, reg: str, v: np.ndarray | int, where: np.ndarray | None = None) -> None:
        reg = isa.ASM2REG.get(reg, reg)
        if reg == "sp":
            v = np.asarray(v, np.int64) & 0xFFFFF
            self.sp = v if where is None else np.where(where, v, self.sp)
            return
        old = self.s.copy() if where is not None else None
        if reg in STORAGE:
            bits, sign = STORAGE[reg]
            v = np.broadcast_to(np.asarray(v), (self.n,)).astype(np.int64) & (1 << bits) - 1
            if sign:
                v = np.where(v >> bits - 1 & 1, v - (1 << bits), v)
            v = v.astype(np.int64).astype(np.uint32)
        elif reg in OFF and OFF[reg][1] == 4 and np.ndim(v) <= 1:
            v = np.broadcast_to(np.asarray(v), (self.n,)).astype(np.int64).astype(np.uint32)
        put(self.s, reg, v)
        if where is not None:
            assert old is not None
            self.s[~where] = old[~where]

    def sticky(self, reg: str, v: np.ndarray) -> None:
        self[reg] = self.get(reg).astype(np.int64) | np.asarray(v).astype(np.int64)

    def _at(self, address: np.ndarray, nbytes: int) -> np.ndarray:
        a = np.asarray(address, np.int64) - self.base
        assert ((a >= 0) & (a + nbytes <= BLOCK)).all(), "an access outside the test's block"
        return a[:, None] + np.arange(nbytes)

    def load(self, address: np.ndarray, nbytes: int) -> np.ndarray:
        return np.take_along_axis(self.s, self._at(address, nbytes), 1)

    def store(self, address: np.ndarray, data: np.ndarray, mask: np.ndarray | None = None) -> None:
        """mask: bool [n, nbytes], the bytes written."""
        data = np.ascontiguousarray(data).reshape(self.n, -1).view(np.uint8)
        at = self._at(address, data.shape[1])
        if mask is not None:
            data = np.where(mask, data, np.take_along_axis(self.s, at, 1))
        np.put_along_axis(self.s, at, data, 1)


    def tile_load(self, offset: np.ndarray) -> np.ndarray:
        """uint32 [n]: a register of the tile, by its offset (``lda.tm``). ``self.tile``: dict offset -> uint32 [n]."""
        o = np.zeros(self.n, np.uint32)
        for a in np.unique(offset):
            o = np.where(offset == a, self.tile[int(a)], o)
        return o.astype(np.uint32)

    def tile_store(self, offset: np.ndarray, v: np.ndarray) -> None:
        for a in np.unique(offset):
            self.tile[int(a)] = np.where(offset == a, v, self.tile[int(a)]).astype(np.uint32)


def run(ins: I | list[I], states: np.ndarray, k0: int = 0, sp: np.ndarray | None = None) -> np.ndarray:
    m = Machine(states, k0, sp)
    for i in [ins] if isinstance(ins, I) else ins:
        OPS[i.name](m, Ins(i))
    return m.s


def load_all() -> None:
    """Imports every module of the simulator, which registers its functions."""
    import importlib
    for f in sorted(Path(__file__).parent.glob("*.py")):
        if f.stem not in ("__init__", "machine", "pipeline", "tile", "diagnose"):
            importlib.import_module(f"{__package__}.{f.stem}")


__all__ = ["BLOCK", "OPS", "PER_CORE", "I", "Ins", "Machine", "isa", "np", "op", "run", "setup"]
