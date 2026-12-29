"""The integer multiply-accumulate unit: vmul, vmac, vmsc, vnegmul, vaddmac, vaddmsc, and the accumulator operations of its
slot: vadd, vsub, vneg, vclr, vmov.d.

A scalar register holds the configuration word ([configuration] below). Which x element meets which y element in which
accumulator lane, for every accumulator mode, width mode and variant, is measured: ``multiplier_modes.json``. A word whose mode is not in the table adds no product.
The table is Strix Halo's: mode 0,0,0 gives other results on Krackan ("Modes that no intrinsic uses" on the documentation's page of vmul).

[configuration]  bit 0 zero_acc, bits 1-2 amode, bits 3-4 bmode, bits 5-7 variant, bit 8 y signed, bit 9 x signed, bit 10
shift16, bit 11 negate the products, bits 12 and 13 negate the first and the second accumulator, bits 16-23 negate groups of
partial products; the other bits are not read."""

from __future__ import annotations

import re

import numpy as np

from .. import isa
from ..isa.data import load
from .machine import Ins, Machine, TestCase, op, setup

_TABLE = load("multiplier_modes")


def _layout(m: dict) -> tuple[np.ndarray, ...]:
    """A mode's products as arrays [lanes, products]: x element, y element, group bit (two: of the two parts of a split), there."""
    nl, nt = len(m["terms"]), max(map(len, m["terms"]))
    a = np.zeros((nl, nt, 5), np.int64)
    for k, lane in enumerate(m["terms"]):
        for t, v in enumerate(lane):
            a[k, t] = (*v, 1) if len(v) == 4 else (*v, v[2], 1)
    return a[..., 0], a[..., 1], a[..., 2], a[..., 3], a[..., 4].astype(bool)


MODES: dict[int, dict] = {}
for _k, _m in _TABLE.items():
    _a, _b, _v = map(int, _k.split(","))
    MODES[_a << 1 | _b << 3 | _v << 5] = {**_m, "layout": _layout(_m)}


def elements(v: np.ndarray, bits: int, signed: np.ndarray) -> np.ndarray:
    """int64 [n, elements] of uint8 [n, bytes]; signed: bool [n]."""
    if bits == 4:
        u = np.stack([v & 15, v >> 4], 2).reshape(len(v), -1).astype(np.int64)
    else:
        u = np.ascontiguousarray(v).view({8: "u1", 16: "<u2", 32: "<u4"}[bits]).astype(np.int64)
    return u - ((u >> bits - 1 & 1) << bits) * signed[:, None]


def expand(data: np.ndarray, mask: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A compressed operand: data uint8 [n, 64], mask uint8 [n, 16] (one bit per byte of the result), elements of ``width`` bytes.
    An element of the 1024-bit result is present when any mask bit of its bytes is set. Every group of 4 elements has its own 2
    elements of the data: two present elements take them in order, a lone one takes the first if it is element 0 or 1 of the
    group and the second if it is element 2 or 3. A group with 3 or 4 present elements is all zero. -> uint8 [n, 128], int
    [n, 128 // width]: the data element (0 or 1) each element of the result took, bool [n]: some group had more than 2."""
    n = len(data)
    bits = np.unpackbits(mask, axis=1, bitorder="little").astype(bool)
    present = bits.reshape(n, 128 // width, width).any(2).reshape(n, -1, 4)
    d = data.reshape(n, -1, 2, width)
    count = present.sum(2)
    lone_high = (count == 1) & present[:, :, 2:].any(2)
    slot = np.clip(np.cumsum(present, 2) - 1 + lone_high[..., None], 0, 1)
    over = count > 2
    v = np.take_along_axis(d, slot[..., None].repeat(width, 3), 2) * (present & ~over[..., None])[..., None]
    return v.reshape(n, 128).astype(np.uint8), slot.reshape(n, -1), over.any(1)


def _sum(m: dict, c: np.ndarray, x: np.ndarray, y: np.ndarray, slot: np.ndarray | None = None) -> np.ndarray:
    """int64 [n, lanes of the mode]: the sum of each lane's products; c: the configuration words [n]; slot: of an expanded y."""
    xi, yi, g0, g1, there = m["layout"]
    a = elements(x, m["x"], (c >> 9 & m["sx"]).astype(bool))[:, xi]
    b = elements(y, m["y"], (c >> 8 & m["sy"]).astype(bool))[:, yi]
    sign = lambda g: 1 - 2 * ((c[:, None, None] >> 16 + g[None] ^ c[:, None, None] >> 11) & 1)
    if m["split"] == "x16":
        p = ((a & 0xFFFF) * sign(g0) + (a - (a & 0xFFFF)) * sign(g1)) * b
    elif m["split"] == "y4":
        p = a * ((b & 15) * sign(g0) + (b - (b & 15)) * sign(g1))
    elif slot is None:
        p = a * b * sign(g0)
    else:
        second = slot[:, yi // (2 if m["y"] == 4 else 1)] == 1
        p = a * b * np.where(second, sign(g1), sign(g0))
    return (p * there).sum(2)


def products(conf: np.ndarray, x: np.ndarray, ys: list[tuple[np.ndarray, np.ndarray | None]]) -> tuple[np.ndarray, np.ndarray]:
    """conf: int64 [n]; x: uint8 [n, 128]; ys: the y operand, (data, mask) per 512-bit register of it, mask None for a dense one.
    -> the products of each accumulator lane (int64 [n, 64]; the 64-bit modes use the first 32) and, per test, whether a
    compressed operand that was read had a group with more than 2 elements."""
    n = len(conf)
    out = np.zeros((n, 64), np.int64)
    over = np.zeros(n, bool)
    dense = np.concatenate([d for d, _ in ys] + [np.zeros((n, 64), np.uint8)], 1)[:, :128]
    for k, m in MODES.items():
        sel = np.flatnonzero((conf & 0xFE) == k)
        if not len(sel) or (m["sparse"] and ys[0][1] is None):
            continue
        c = conf[sel]
        if not m["sparse"]:
            v = _sum(m, c, x[sel], dense[sel])
            out[sel, :v.shape[1]] = v
            continue
        for part, (data, mask) in enumerate(ys[:2 if m["second"] else 1]):
            assert mask is not None
            y, slot, o = expand(data[sel], mask[sel], m["sparse"])
            v = _sum(m, c, x[sel], y, slot)
            used = np.flatnonzero(m["layout"][4].any(1))
            out[sel[:, None], used + 8 * part] = v[:, used]
            over[sel] |= o
    return out, over


def accumulator(m: Machine, reg: str, conf: np.ndarray, *, shift: bool = False) -> np.ndarray:
    """A dm register as int64 lanes [n, 64] under the configuration's amode: 32 lanes of 64 bits for amode 1 and 3 (the upper 32
    entries are 0), 64 of 32 bits for amode 0 and 2. shift: the first accumulator of a multiply-add, shifted up by 16 bits where
    conf says so (per 64-bit lane for amode 1, per 32-bit word otherwise) or zeroed."""
    w = m.get(reg, np.uint32)
    if shift:
        up = (conf >> 10 & 1).astype(bool)[:, None]
        by64 = (w.view(np.uint64) << np.uint64(16)).view(np.uint32)
        w = np.where(up, np.where((conf >> 1 & 3 == 1)[:, None], by64, w << np.uint32(16)), w)
        w = np.where((conf & 1).astype(bool)[:, None], 0, w).astype(np.uint32)
    w = np.ascontiguousarray(w)
    wide = (conf & 2).astype(bool)[:, None]
    return np.where(wide, np.concatenate([w.view(np.int64), np.zeros((len(w), 32), np.int64)], 1), w.view(np.int32).astype(np.int64))


def write_accumulator(m: Machine, reg: str, conf: np.ndarray, v: np.ndarray) -> None:
    """int64 lanes [n, 64] (modulo the lane width) into a dm register."""
    narrow = np.ascontiguousarray(v.astype(np.uint32))
    wide = np.ascontiguousarray(v[:, :32]).view(np.uint32)
    m[reg] = np.where((conf & 2).astype(bool)[:, None], wide, narrow)


def _sources(name: str) -> tuple[bool, bool]:
    """(an accumulator is added, the sign of the products is turned) of a multiply's mnemonic."""
    mn = isa.INS[name]["mnemonic"]
    return mn in ("vmac", "vmsc", "vaddmac", "vaddmsc"), mn in ("vmsc", "vnegmul", "vaddmsc")


def _operand(m: Machine, reg: str) -> list[tuple[np.ndarray, np.ndarray | None]]:
    """The y operand as (data, mask) per 512-bit register: x, y (two x), qx (x and q) or qy (two qx)."""
    if reg.startswith("qy"):
        return [p for k in (0, 1) for p in _operand(m, f"qx{2 * int(reg[2:]) + k}")]
    if reg.startswith("qx"):
        return [(m.get("x" + reg[2:]), m.get("q" + reg[2:]))]
    v = m.get(reg)
    return [(v[:, k:k + 64], None) for k in range(0, v.shape[1], 64)]


MULTIPLIES = [n for n in isa.INS if "_vmul_cm_core_" in n and not re.search(r"\bscd\b", isa.INS[n]["asm"])]


@op(*MULTIPLIES)
def multiply(m: Machine, i: Ins) -> None:
    conf = m.get(i.acc, np.uint32).astype(np.int64)
    x = np.zeros((m.n, 128), np.uint8)
    v = m.get(i.s1)
    x[:, :v.shape[1]] = v
    p, over = products(conf, x, _operand(m, i.s2))
    adds, turned = _sources(i.name)
    r = -p if turned else p
    if adds:
        a1 = accumulator(m, i.acc1, conf, shift=True)
        r = r + np.where((conf >> 12 & 1).astype(bool)[:, None], -a1, a1)
        if hasattr(i, "acc2"):
            a2 = accumulator(m, i.acc2, conf)
            r = r + np.where((conf >> 13 & 1).astype(bool)[:, None], -a2, a2)
    write_accumulator(m, i.dst, conf, r)
    if i.s2.startswith("q"):
        m.sticky("srSparse_of", over)


@op("VADD_vmac_cm2_add_reg", "VSUB_vmac_cm2_add_reg")
def add_sub(m: Machine, i: Ins) -> None:
    conf = m.get(i.acc, np.uint32).astype(np.int64)
    a1 = accumulator(m, i.acc1, conf, shift=True)
    a2 = accumulator(m, i.acc2, conf)
    a1 = np.where((conf >> 12 & 1).astype(bool)[:, None], -a1, a1)
    a2 = np.where(((conf >> 13 & 1) != (i.name[1] == "S")).astype(bool)[:, None], -a2, a2)
    write_accumulator(m, i.dst, conf, a1 + a2)


@op("VNEG")
def neg(m: Machine, i: Ins) -> None:
    conf = m.get(i.acc, np.uint32).astype(np.int64)
    a1 = accumulator(m, i.acc1, conf, shift=True)
    write_accumulator(m, i.dst, conf, np.where((conf >> 12 & 1).astype(bool)[:, None], a1, -a1))


@op("VCLR")
def clear(m: Machine, i: Ins) -> None:
    m[i.dst] = np.zeros((m.n, 64), np.uint32)


@op("VMOV_D")
def move(m: Machine, i: Ins) -> None:
    m[i.dst] = m.get(i.acc1, np.uint32)


def configuration(rng: np.random.Generator, n: int, *, keys: list[int] | None = None) -> np.ndarray:
    """Configuration words of measured modes with random other bits (uint32 [n])."""
    k = np.array(keys or sorted(MODES), np.int64)
    w = rng.integers(0, 1 << 32, n) & ~0xFE
    # half of them without the accumulator controls, so that the products show alone
    w = np.where(rng.random(n) < 0.3, w & 0x0300, w)
    return (w | k[rng.integers(0, len(k), n)]).astype(np.uint32)


@setup(*MULTIPLIES)
def setup_multiply(case: TestCase, s: np.ndarray, rng: np.random.Generator) -> None:
    """Three quarters of the tests take a measured mode (of the compressed ones mostly, with a q operand) and masks that do not
    overflow in most groups; the rest keep their random configuration word."""
    from ..isa.state import put
    n = len(s)
    ops = case.ops
    sparse = str(ops["s2"]).startswith("q")
    keys = sorted(k for k, m in MODES.items() if not m["sparse"] or sparse)
    w = configuration(rng, n, keys=keys)
    if sparse:
        w = np.where(rng.random(n) < 0.5, configuration(rng, n, keys=[k for k, m in MODES.items() if m["sparse"]]), w)
        for q in range(4):
            mask = rng.integers(0, 256, (n, 16), np.uint8) & rng.integers(0, 256, (n, 16), np.uint8)
            thin = mask & rng.integers(0, 256, (n, 16), np.uint8)
            put(s, f"q{q}", np.where(rng.random((n, 1)) < 0.5, thin, mask))
    sel = np.flatnonzero(rng.random(n) < 0.75)
    t = s[sel]
    put(t, str(ops["acc"]), w[sel])
    s[sel] = t


@setup("VADD_vmac_cm2_add_reg", "VSUB_vmac_cm2_add_reg", "VNEG")
def setup_accumulate(case: TestCase, s: np.ndarray, rng: np.random.Generator) -> None:
    """Every accumulator mode with few and with many control bits."""
    from ..isa.state import put
    n = len(s)
    w = rng.integers(0, 1 << 32, n)
    w = np.where(rng.random(n) < 0.5, w & 0x3407, w)
    sel = np.flatnonzero(rng.random(n) < 0.75)
    t = s[sel]
    put(t, str(case.ops["acc"]), w[sel].astype(np.uint32))
    s[sel] = t
