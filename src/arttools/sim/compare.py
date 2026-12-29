"""The vector add / compare unit of the mv slot: integer add and subtract, the compares, min / max and their relatives on
8, 16 and 32-bit lanes, the bf16 compares and min / max, the bitwise and / or.

The reserved size code 3 of these families is in ``undocumented.py``.

A comparison mask has lane i in bit i and 0 in the bits above the lane count (``mask``). bf16 values are ordered as
sign-magnitude integers, so -0 < +0 and denormals keep their value; a NaN on either side makes both lt and ge false
(``bf16_lt``, ``bf16_ge``)."""

from __future__ import annotations

import re

import numpy as np

from .. import isa
from .machine import op

UINT = {8: np.uint8, 16: np.uint16, 32: np.uint32}
SINT = {8: np.int8, 16: np.int16, 32: np.int32}


def mask(flags: np.ndarray) -> np.ndarray:
    """bool [n, lanes] -> [n] uint64 (64 lanes) or uint32: lane i in bit i, the bits above 0."""
    b = np.packbits(flags, axis=1, bitorder="little")
    size = 8 if flags.shape[1] > 32 else 4
    out = np.zeros((len(flags), size), np.uint8)
    out[:, :b.shape[1]] = b
    return out.view(np.uint64 if size == 8 else np.uint32)[:, 0]


def bits(m: np.ndarray, lanes: int) -> np.ndarray:
    """[n] integers -> bool [n, lanes]: bit i for lane i."""
    return (np.asarray(m).astype(np.uint64)[:, None] >> np.arange(lanes, dtype=np.uint64) & np.uint64(1)).astype(bool)


def bf16_key(x: np.ndarray) -> np.ndarray:
    """uint16 -> int32 that orders as the values do, -0 (-1) below +0 (0). NaNs have keys past the infinities'."""
    v = x.astype(np.int32)
    return np.where(v < 0x8000, v, 0x7FFF - v)


def bf16_nan(x: np.ndarray) -> np.ndarray:
    return (x & 0x7FFF) > 0x7F80


def bf16_lt(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """uint16, uint16 -> bool: a < b."""
    return ~bf16_nan(a) & ~bf16_nan(b) & (bf16_key(a) < bf16_key(b))


def bf16_ge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """uint16, uint16 -> bool: a >= b."""
    return ~bf16_nan(a) & ~bf16_nan(b) & (bf16_key(a) >= bf16_key(b))


def _defs(pattern: str) -> list[str]:
    return [n for n in isa.INS if re.fullmatch(pattern, n)]


def _width(name: str) -> int:
    width = re.search(r"_s?(8|16|32)(_|$)", name)
    assert width, name
    return int(width[1])


def _signed(m, name: str) -> np.ndarray:
    """[n, 1] bool: the signedness that the def's vaddSign register gives."""
    return m.get(f"vaddSign{name[-1]}")[:, None] != 0


def _lt(m, name: str, a: np.ndarray, b: np.ndarray, w: int) -> np.ndarray:
    """a < b on the unsigned lanes a, b of width w, signed where the def's vaddSign is 1."""
    return np.where(_signed(m, name), a.view(SINT[w]) < b.view(SINT[w]), a < b)


@op(*_defs(r"V(ADD|SUB)_(8|16|32)"))
def add_sub(m, i):
    t = UINT[_width(i.name)]
    a, b = m.get(i.s1, t), m.get(i.s2, t)
    m[i.d] = a + b if i.name.startswith("VADD") else a - b


@op(*_defs(r"VADDSUB_(8|16|32)"))
def addsub(m, i):
    """Lane i subtracts where bit i of sel is 1."""
    t = UINT[_width(i.name)]
    a, b = m.get(i.s1, t), m.get(i.s2, t)
    m[i.d] = np.where(bits(m.get(i.sel, np.uint64 if t is np.uint8 else np.uint32), a.shape[1]), a - b, a + b)


@op("VBAND", "VBOR")
def logic(m, i):
    a, b = m.get(i.s1, np.uint32), m.get(i.s2, np.uint32)
    m[i.d] = a & b if i.name == "VBAND" else a | b


@op(*_defs(r"V(LT|GE)_(8|16|32)_vaddSign[01]"))
def compare(m, i):
    w = _width(i.name)
    lt = _lt(m, i.name, m.get(i.s1, UINT[w]), m.get(i.s2, UINT[w]), w)
    m[i.cmp] = mask(lt if i.name.startswith("VLT") else ~lt)


@op(*_defs(r"VEQZ_(8|16|32)"))
def eqz(m, i):
    m[i.cmp] = mask(m.get(i.s2, UINT[_width(i.name)]) == 0)


@op(*_defs(r"V(MAX_LT|MIN_GE|MAXDIFF_LT|SUB_LT|SUB_GE)_(8|16|32)_vaddSign[01]"))
def select(m, i):
    w = _width(i.name)
    a, b = m.get(i.s1, UINT[w]), m.get(i.s2, UINT[w])
    lt = _lt(m, i.name, a, b, w)
    kind = i.name[:i.name.index(f"_{w}_")]
    if kind == "VMAX_LT":
        d, flag = np.where(lt, b, a), lt
    elif kind == "VMIN_GE":
        d, flag = np.where(lt, a, b), ~lt
    elif kind == "VMAXDIFF_LT":
        d, flag = np.where(lt, 0, a - b), lt
    else:  # (the difference in every lane)
        d, flag = a - b, lt if kind == "VSUB_LT" else ~lt
    m[i.d] = d.astype(UINT[w])
    m[i.cmp] = mask(flag)


@op(*_defs(r"VABS_GTZ_(8|16|32)_vaddSign[01]"), *_defs(r"VNEG_GTZ_(8|16|32)"), *_defs(r"VBNEG_LTZ_s(8|16|32)"))
def unary(m, i):
    w = _width(i.name)
    a = m.get(i.s2, UINT[w])
    s = a.view(SINT[w])
    if i.name.startswith("VABS"):
        flag = np.where(_signed(m, i.name), s > 0, a != 0)
        d = np.where(flag, a, 0 - a)
    elif i.name.startswith("VNEG"):
        flag, d = s > 0, 0 - a
    else:
        flag, d = s < 0, ~a
    m[i.d] = d.astype(UINT[w])
    m[i.cmp] = mask(flag)


@op("VLT_bf16", "VGE_bf16")
def compare_bf16(m, i):
    f = bf16_lt if i.name == "VLT_bf16" else bf16_ge
    m[i.cmp] = mask(f(m.get(i.s1, np.uint16), m.get(i.s2, np.uint16)))


@op("VMAX_LT_bf16", "VMIN_GE_bf16")
def select_bf16(m, i):
    """s2 where the flag (a < b, or a >= b) holds, else s1: with a NaN on either side the result is s1's lane."""
    a, b = m.get(i.s1, np.uint16), m.get(i.s2, np.uint16)
    flag = (bf16_lt if i.name == "VMAX_LT_bf16" else bf16_ge)(a, b)
    m[i.d] = np.where(flag, b, a)
    m[i.cmp] = mask(flag)
