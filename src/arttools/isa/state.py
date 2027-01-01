"""The state of a core as bytes: a block of 4096 per test, with a window of data memory and every register. The simulator computes on such blocks, and
``arttools.npu.harness`` loads them into a core and stores them again.

    from arttools.isa.state import *
    s = blank(n); randomize(s, rng)            # uint8 [n, BLOCK]: one state block per test
    put(s, "x3", values)                       # any register, composites included (uint8 [n, bytes] or any dtype viewed so)
    get(s, "dm0", np.int32); mem(s)            # registers; the test's memory window (uint8 [n, MEM])

The block:

    [0, 832) memory window: a test's loads and stores go here. ``window(k)`` is its address (test k of the batch)
    [832, 896) aux 2 (``AUX2``): kept, for a snippet's own vector stores
    [896, 3392) the 512-bit registers: x0-11, bmll/lh/hl/hh0-4, sfl, sfh, lfl0, lfh0, lfl1, lfh1, lfe
    [3392, 3456) q0-3
    [3456, 3520) aux (``AUX``): the end mark, then 60 bytes for a snippet's own scalar stores
    [3520, 3904) r0-31, p0-7, m0-7, dn0-7, dj0-7, dc0-7, el0-11, eh0-11
    [3904, 4096) s0-3, the control and status registers, lr, lc, ls, le

16 blocks fill a core's data memory. sp is the block's end during a test."""

from __future__ import annotations

from typing import overload

import numpy as np
from numpy.typing import DTypeLike

from .registers import ASM2REG, CLASSES, REGS

DM = 0x70000  # a core's own data memory in its address space
BLOCK, MEM, PER_CORE = 4096, 832, 16
MARK = 1023
CR = [r for r in CLASSES["OP_mMvSclDst"] if r.startswith("cr") or "Sign" in r]
SR = [r for r in CLASSES["OP_mMvSclDst"] if r.startswith("sr") and "Sign" not in r]
V512 = [f"x{i}" for i in range(12)] + [f"bm{h}{i}" for i in range(5) for h in ("ll", "lh", "hl", "hh")] + [
    "sfl", "sfh", "lfl0", "lfh0", "lfl1", "lfh1", "lfe"]
SCALARS = [f"r{i}" for i in range(32)] + [f"{c}{i}" for c in ("p", "m", "dn", "dj", "dc") for i in range(8)] + [
    f"e{h}{i}" for h in "lh" for i in range(12)]
SPECIALS = [f"s{i}" for i in range(4)] + CR + SR + ["lr", "lc", "ls", "le"]
AUX2, AT_V, AT_Q, AUX, AT_S, AT_C = 832, 896, 3392, 3456, 3520, 3904
OFF: dict[str, tuple[int, int]] = {}
OFF |= {r: (AT_V + 64 * i, 64) for i, r in enumerate(V512)}
OFF |= {f"q{i}": (AT_Q + 16 * i, 16) for i in range(4)}
OFF |= {r: (AT_S + 4 * i, 4) for i, r in enumerate(SCALARS)}
OFF |= {r: (AT_C + 4 * i, 4) for i, r in enumerate(SPECIALS)}
assert AT_V + 64 * len(V512) == AT_Q and AT_Q + 64 == AUX and AT_S + 4 * len(SCALARS) == AT_C and AT_C + 4 * len(SPECIALS) == BLOCK
for _i in range(12):
    OFF[f"wl{_i}"], OFF[f"wh{_i}"] = (OFF[f"x{_i}"][0], 32), (OFF[f"x{_i}"][0] + 32, 32)
for _i in range(4):
    OFF[f"ql{_i}"], OFF[f"qh{_i}"] = (OFF[f"q{_i}"][0], 8), (OFF[f"q{_i}"][0] + 8, 8)


def pieces(reg: str) -> list[tuple[int, int]]:
    """A register's places in the block, low part first (ex: x, el, eh; qx: x, q; dm: bmll, bmlh, bmhl, bmhh)."""
    reg = ASM2REG.get(reg, reg)
    if reg in OFF:
        return [OFF[reg]]
    sub = REGS[reg].get("parts")
    assert sub, reg
    return [p for s in sub for p in pieces(s)]


def nbytes(reg: str) -> int:
    return sum(n for _, n in pieces(reg))


def get(s: np.ndarray, reg: str, dtype: DTypeLike = np.uint8) -> np.ndarray:
    """[n, elements] of ``dtype`` (a scalar register: [n])."""
    p = pieces(reg)
    a = s[:, p[0][0]:p[0][0] + p[0][1]] if len(p) == 1 else np.concatenate([s[:, o:o + n] for o, n in p], axis=1)
    if len(p) == 1 and p[0][1] == 4 and dtype is np.uint8:
        dtype = np.uint32
    a = np.ascontiguousarray(a).view(dtype)
    return a[:, 0] if a.shape[1] == 1 else a


def put(s: np.ndarray, reg: str, v: np.ndarray | int) -> None:
    p = pieces(reg)
    n = sum(k for _, k in p)
    if isinstance(v, int):
        assert n <= 8
        v = np.full(len(s), v & (1 << 8 * n) - 1, np.uint32 if n == 4 else np.uint64)
    v = np.asarray(v)
    if v.dtype.itemsize != n and v.ndim == 1 and n <= 8:
        v = v.astype(np.uint32 if n == 4 else np.uint64)
    v = np.ascontiguousarray(v.reshape(len(v), -1)).view(np.uint8)
    v = np.broadcast_to(v, (len(s), v.shape[1]))
    assert v.shape[1] == n, (reg, v.shape, n)
    at = 0
    for o, k in p:
        s[:, o:o + k] = v[:, at:at + k]
        at += k


def mem(s: np.ndarray) -> np.ndarray:
    return s[:, :MEM]


def done(s: np.ndarray) -> np.ndarray:
    return s[:, AUX:AUX + 4].view(np.uint32)[:, 0] == MARK


@overload
def window(k: int) -> int: ...
@overload
def window(k: np.ndarray) -> np.ndarray: ...
def window(k: int | np.ndarray) -> int | np.ndarray:
    """The core address of test k's memory window."""
    return DM + BLOCK * (k % PER_CORE)


def blank(n: int) -> np.ndarray:
    """States with every register 0 (what a program needs of the control registers is not there: ``reset``)."""
    return np.zeros((n, BLOCK), np.uint8)


def reset(n: int) -> np.ndarray:
    """States of a core out of its reset (``core_reset`` in registers.json): the ``..Sign1`` registers, ``crSCDEn``, ``crMCDEn`` and the float masks hold
    ones. Compiled programs rely on it: none writes ``..Sign1``. What a reset keeps (data and address registers) is 0."""
    s = blank(n)
    for reg in SPECIALS:
        if (v := REGS[reg].get("core_reset", "kept")) != "kept":
            put(s, reg, v)
    return s


def randomize(s: np.ndarray, rng: np.random.Generator, *, control: bool = False) -> np.ndarray:
    """Random bits in the memory window and in every register but the special ones (``control``: random bits in the
    control and status registers and s0-3 too)."""
    s[:, :MEM] = rng.integers(0, 256, (len(s), MEM), np.uint8)
    s[:, AT_V:AUX] = rng.integers(0, 256, (len(s), AUX - AT_V), np.uint8)
    s[:, AT_S:AT_C] = rng.integers(0, 256, (len(s), AT_C - AT_S), np.uint8)
    if control:
        n = 4 * (4 + len(CR) + len(SR))
        s[:, AT_C:AT_C + n] = rng.integers(0, 256, (len(s), n), np.uint8)
    return s


def diff(a: np.ndarray, b: np.ndarray, *, memory: bool = True) -> dict[str, np.ndarray]:
    """The registers (and "mem") that differ in some test -> a mask of the tests."""
    ne = a != b
    out = {}
    if memory and (m := ne[:, :MEM].any(1)).any():
        out["mem"] = m
    for r in V512 + [f"q{i}" for i in range(4)] + SCALARS + SPECIALS:
        o, k = OFF[r]
        if (m := ne[:, o:o + k].any(1)).any():
            out[r] = m
    return out
