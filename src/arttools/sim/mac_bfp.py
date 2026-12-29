"""The floating-point MAC instructions with block floating point operands: vmul.f, vnegmul.f, vmac.f, vmsc.f, vaddmac.f and
vaddmsc.f on ex, ey, qex and qey.

The multiplier is the integer one (``mac_integer.py``: modes, matrix shapes, sign and negation bits, compressed operands) on the
int8 mantissas; a lane's sum is exact, 19 bits of it are read as a signed number, and it goes into the fp32 adder
(``float_sum.py``) as one term at the scale 2**(ex + ey - 266) beside the accumulators, ex and ey the exponent bytes the lane reads
([exponent_index]: a function of the mode). 64-bit accumulator lanes (amode 1, 3) split a sum as the bf16 instructions do
(``mac_float.lane_terms``, ``mac_float.pair_carry``).

``multiply_add`` is the whole instruction, with the second accumulator input given as lanes (the cascade forms)."""

from __future__ import annotations

import numpy as np

from . import mac_integer
from .float_sum import Term, f32_term, zero_term
from .mac_float import bit, finish, first_acc, lane_terms, pair_carry, widen
from .machine import Ins, Machine, TestCase, op, setup

FORMS = ("EX_EX", "EX_EY", "EX_QEY", "EY_QEX")
MUL = {n: [f"{n}_f_vmul_bfp_vmul_bfp_core_{c}" for c in FORMS] for n in ("VMUL", "VNEGMUL")}
MAC = {n: [f"{n}_f_vmac_bfp_vmul_bfp_core_{c}" for c in FORMS] for n in ("VMAC", "VMSC")}
ADDMAC = {n: [f"{n}_f_vaddmac_bfp_vmac_cm2_add_reg_vmul_bfp_core_{c}" for c in FORMS] for n in ("VADDMAC", "VADDMSC")}
NEGATED = ("VNEGMUL", "VMSC", "VADDMSC")


# (amode, bmode, variant) -> the conf bits 1-7 of the modes that read the exponents in another layout than the default one
_KEY = lambda a, b, v: a << 1 | b << 3 | v << 5
_LAYOUT_8X8 = [_KEY(2, b, 0) for b in range(3)]
_LAYOUT_4X16 = [_KEY(2, b, 6) for b in range(3)]
_LAYOUT_SPARSE = [_KEY(2, 0, 5), _KEY(0, 1, 5), _KEY(2, 1, 5), _KEY(2, 2, 5)]


def exponent_index(conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[n, 64]: which exponent byte of x and of y each fp32 lane reads (an operand has 16 places: what it does not hold is 0)."""
    lane = np.arange(64)[None]
    mode = (conf & 0xFE)[:, None]
    eight, wide, sparse = (np.isin(mode, k) for k in (_LAYOUT_8X8, _LAYOUT_4X16, _LAYOUT_SPARSE))
    xi = np.select([eight, wide, sparse], [lane // 8, lane // 16, 2 * (lane // 8)], 2 * (lane // 16))
    yi = np.where(eight | sparse, lane % 8, lane % 16)
    return xi, yi


Sparse = list[tuple[np.ndarray, np.ndarray | None]]  # (data uint8 [n, 64 or 128], mask uint8 [n, 16] or None) per part


def mode_sums(mode: dict, c: np.ndarray, x: np.ndarray, ys: Sparse, there: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One mode's lane sums of the products that ``there`` [lanes, products] marks, int64 [n, 64], and per test whether a
    compressed group had more than 2 elements. c: the configuration words; x: uint8 [n, 128]."""
    xi, yi, g0, g1, all_there = mode["layout"]
    m = {**mode, "layout": (xi, yi, g0, g1, there)}
    out, over = np.zeros((len(c), 64), np.int64), np.zeros(len(c), bool)
    if not mode["sparse"]:
        v = mac_integer._sum(m, c, x, np.concatenate([d for d, _ in ys] + [np.zeros((len(c), 64), np.uint8)], 1)[:, :128])
        out[:, :v.shape[1]] = v
        return out, over
    used = np.flatnonzero(all_there.any(1))
    for part, (data, mask) in enumerate(ys[:2 if mode["second"] else 1]):
        assert mask is not None
        y, slot, o = mac_integer.expand(data, mask, mode["sparse"])
        out[:, used + 8 * part] = mac_integer._sum(m, c, x, y, slot)[:, used]
        over |= o
    return out, over


def network_sums(conf: np.ndarray, x: np.ndarray, ys: Sparse, neg: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The lane sums of the mantissas under conf, their second-half part and the upper-half sums, int64 [n, 64], and per test
    whether a compressed operand that was read had a group with more than 2 elements. x: uint8 [n, 128]; ys: the y operand,
    dense (its mask None) or compressed, one entry per (mantissas, mask) pair. neg: the instruction negates the products
    (as conf bit 11 does)."""
    c = conf.astype(np.int64) ^ (neg << 11)
    n = len(c)
    total, second, upper = (np.zeros((n, 64), np.int64) for _ in range(3))
    over = np.zeros(n, bool)
    for key, mode in mac_integer.MODES.items():
        sel = np.flatnonzero((c & 0xFE) == key)
        if not len(sel) or (mode["sparse"] and ys[0][1] is None):
            continue
        there = mode["layout"][4]
        parts = [(d[sel], None if q is None else q[sel]) for d, q in ys]
        total[sel], over[sel] = mode_sums(mode, c[sel], x[sel], parts, there)
        if mode["split"] == "x16":
            high = x[sel].copy()
            high[:, 0::4] = high[:, 1::4] = 0
            second[sel] = mode_sums(mode, c[sel], high, parts, there)[0]
            upper[sel] = second[sel] >> 16
        else:
            half = there.copy()
            half[:, :max(2, there.shape[1] // 2)] = False
            second[sel] = mode_sums(mode, c[sel], x[sel], parts, half)[0]
    return total, second, upper, over


def block_terms(conf: np.ndarray, total: np.ndarray, second: np.ndarray, upper: np.ndarray, xe: np.ndarray, ye: np.ndarray) -> list[Term]:
    """The product terms of the lane sums: a lane's sum counts at the scale 2**(ex + ey - 266), ex and ey the exponent bytes it
    reads of x and y (uint8 [n, 16]), and is NaN when one of them is 255."""
    xi, yi = exponent_index(conf)
    ex, ey = np.take_along_axis(xe.astype(np.int64), xi, 1), np.take_along_axis(ye.astype(np.int64), yi, 1)
    return lane_terms(conf, total, second, upper, ex + ey - 127, (ex == 255) | (ey == 255))


def operand(m: Machine, reg: str) -> tuple[Sparse, np.ndarray]:
    """An ex, ey, qex or qey register: its parts (mantissas and, when compressed, their mask) and its exponent bytes."""
    if reg.startswith("qey"):
        parts, exps = zip(*(operand(m, f"qex{2 * int(reg[3:]) + k}") for k in (0, 1)), strict=True)
        return [p for ps in parts for p in ps], np.concatenate(exps, 1)
    v = m.get(reg)
    if reg.startswith("qex"):  # (two halves of [mask 8, exponents 4, mantissas 32])
        cut = lambda a, b: np.concatenate([v[:, a:b], v[:, 44 + a:44 + b]], 1)
        return [(cut(12, 44), cut(0, 8))], cut(8, 12)
    at = range(0, v.shape[1], 72)
    return [(np.concatenate([v[:, k:k + 64] for k in at], 1), None)], np.concatenate([v[:, k + 64:k + 72] for k in at], 1)


def products(m: Machine, i: Ins, conf: np.ndarray, neg: bool) -> list[Term]:
    (xs, xe), (ys, ye) = operand(m, i.s1), operand(m, i.s2)
    total, second, upper, over = network_sums(conf, widen(xs[0][0], 128), ys, neg)
    if i.s2.startswith("q"):
        m.sticky("srSparse_of", over)
    return block_terms(conf, total, second, upper, widen(xe, 16), widen(ye, 16))


def multiply_add(m: Machine, i: Ins, second: np.ndarray | None = None) -> None:
    """An instruction of this module: i has s1, s2, acc and dst, acc1 if it accumulates; second: the lanes (uint32 [n, 64]) of
    the second accumulator input of vaddmac / vaddmsc. The products are negated for the mnemonics of NEGATED."""
    conf = m.get(i.acc)
    first = f32_term(first_acc(m, i.acc1, conf), bit(conf, 12)) if hasattr(i, "acc1") else zero_term(bit(conf, 12))
    other = zero_term(bit(conf, 13)) if second is None else f32_term(second, bit(conf, 13))
    terms = [first, other, *products(m, i, conf, i.name.split("_")[0] in NEGATED)]
    finish(m, i.dst, pair_carry(terms, conf), conf)


@op(*MUL["VMUL"], *MUL["VNEGMUL"], *MAC["VMAC"], *MAC["VMSC"])
def vmac_bfp(m: Machine, i: Ins) -> None:
    multiply_add(m, i)


@op(*ADDMAC["VADDMAC"], *ADDMAC["VADDMSC"])
def vaddmac_bfp(m: Machine, i: Ins) -> None:
    multiply_add(m, i, m.get(i.acc2, np.uint32))


def _registers(kind: str, reg: str) -> list[str]:
    """The exponent (kind "e") or mask ("q") registers of an operand."""
    n = int(reg.lstrip("qexy"))
    if reg.startswith(("ey", "qey")):
        return [f"{kind}{2 * n}", f"{kind}{2 * n + 1}"]
    return [f"{kind}{n}"]


@setup(*(n for d in (MUL, MAC, ADDMAC) for names in d.values() for n in names))
def shape(case: TestCase, s: np.ndarray, rng: np.random.Generator) -> None:
    """Three quarters of the tests take a mode that multiplies; in half of them the exponents are close to each other and the
    accumulators near the products, so that the alignment rounds; compressed operands mostly have masks without overflow."""
    from ..isa.state import put
    n = len(s)
    ops = case.ops
    sparse = str(ops["s2"]).startswith("q")
    keys = np.array(sorted(k for k, m in mac_integer.MODES.items() if not m["sparse"] or sparse))
    packed = np.array(sorted(k for k, m in mac_integer.MODES.items() if m["sparse"]))
    mode = rng.choice(keys, n)
    if sparse:
        mode = np.where(rng.random(n) < 0.5, rng.choice(packed, n), mode)
        for q in range(4):
            mask = rng.integers(0, 256, (n, 16), np.uint8) & rng.integers(0, 256, (n, 16), np.uint8)
            thin = mask & rng.integers(0, 256, (n, 16), np.uint8)
            put(s, f"q{q}", np.where(rng.random((n, 1)) < 0.5, thin, mask))
    conf = rng.integers(0, 1 << 32, n) & ~0xFE
    conf = np.where(rng.random(n) < 0.3, conf & 0x0301, conf)  # (half of the accumulator controls off, and no negations)
    conf = (conf | mode).astype(np.uint32)
    sel = np.flatnonzero(rng.random(n) < 0.75)
    t = s[sel]
    put(t, str(ops["acc"]), conf[sel])
    near = np.flatnonzero(rng.random(len(sel)) < 0.6)
    u = t[near]
    m = len(u)
    base = rng.choice([20, 64, 100, 127, 130, 160, 200, 250], (2, m, 1))
    spread = rng.choice([0, 1, 3, 12], (2, m, 1))
    for k, name in enumerate(("s1", "s2")):
        for r in _registers("e", str(ops[name])):
            e = base[k] + (rng.integers(-12, 13, (m, 8)) * spread[k]) // 12
            e = np.where(rng.random((m, 8)) < 0.02, rng.choice([0, 1, 254, 255], (m, 8)), np.clip(e, 0, 255))
            put(u, r, e.astype(np.uint8))
    for name in ("acc1", "acc2"):
        if name in ops:
            exp = np.clip(base[0] + base[1] - 127 + rng.integers(-30, 31, (m, 1)) + rng.integers(-4, 5, (m, 64)), 0, 254)
            v = rng.integers(0, 2, (m, 64)) << 31 | exp << 23 | rng.integers(0, 1 << 23, (m, 64)) & -(1 << rng.integers(0, 23, (m, 64)))
            put(u, str(ops[name]), v.astype(np.uint32))
    t[near] = u
    s[sel] = t
