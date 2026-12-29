"""The floating-point MAC instructions with bf16 operands and the adds of fp32 accumulators (``float_sum.py``: the adder).

The configuration register (operand ``acc``): bit 0 the accumulator of the first input reads as +0; bits 1-2 amode, 3-4 bmode, 5-7
cmode (the mode); bit 10 the first accumulator input is shifted left by 16 bits (as a bit pattern, in 64-bit lanes when amode is
1); bit 11 negates the products, bit 12 the first and bit 13 the second accumulator input; bits 16-23 negate products by lane.

The documented mode 2 / 3 / 1 multiplies the bf16 elements one by one (``elementwise_term``). Under any other mode the product
is the integer multiplier's lane sum of the raw register bytes, read as a mantissa (``network_terms``); there bits 11 and 16-23
and the instruction's negation do nothing. The adds (vadd, vsub, vneg) use the mode for the accumulator width only."""

from __future__ import annotations

import numpy as np

from . import mac_integer
from .float_sum import Flags, Term, bf16_term, f32_term, fp_sum, largest_exponent, zero_term
from .machine import Ins, Machine, TestCase, op, setup

CORES = ("X_X", "Y_Y")
MUL = {n: [f"{n}_f_vmul_bf_vmul_bf_core_{c}" for c in CORES] for n in ("VMUL", "VNEGMUL")}
MAC = {n: [f"{n}_f_vmac_bf_vmul_bf_core_{c}" for c in CORES] for n in ("VMAC", "VMSC")}
ADDMAC = {n: [f"{n}_f_vaddmac_bf_vmac_cm2_add_reg_vmul_bf_core_{c}" for c in CORES] for n in ("VADDMAC", "VADDMSC")}
ADD = ["VADD_f_vmac_cm2_add_reg", "VSUB_f_vmac_cm2_add_reg", "VNEG_f"]
NEGATED = ("VNEGMUL", "VMSC", "VADDMSC")
ELEMENTWISE = 2 << 1 | 3 << 3 | 1 << 5  # amode / bmode / cmode of the bf16 multiply, conf bits 1-7


def bit(conf: np.ndarray, k: int) -> np.ndarray:
    """Bit k of the configuration words [n] as [n, 1] bools."""
    return (conf >> k & 1).astype(bool)[:, None]


def high_lanes(conf: np.ndarray) -> np.ndarray:
    """[n, 64]: the upper halves of 64-bit accumulator lanes (amode odd)."""
    return bit(conf, 1) & (np.arange(64) % 2 == 1)


def first_acc(m: Machine, reg: str, conf: np.ndarray) -> np.ndarray:
    """The first accumulator input as the adder reads it: shifted (per 32- or 64-bit lane), zeroed."""
    a = m.get(reg, np.uint32)
    wide = (a.view(np.uint64) << np.uint64(16)).view(np.uint32)
    shifted = np.where(((conf >> 1 & 3) == 1)[:, None], wide, a << np.uint32(16))
    a = np.where(bit(conf, 10), shifted, a)
    return np.where(bit(conf, 0), np.uint32(0), a)


def widen(v: np.ndarray, lanes: int) -> np.ndarray:
    """[n, up to lanes] -> [n, lanes], padded with zeros."""
    return np.pad(v, ((0, 0), (0, lanes - v.shape[1])))


def elementwise_term(x: np.ndarray, y: np.ndarray, conf: np.ndarray, neg: bool) -> Term:
    """The product of the documented mode, 64 lanes: lane k is x[k] y[k] as bf16 numbers; x, y: uint16 [n, 32 or 64]."""
    lanes = x.shape[1]
    odd = np.arange(lanes) % 2 == 1
    flip = neg ^ bit(conf, 11) ^ np.where(odd, bit(conf, 20), bit(conf, 16))
    t = bf16_term(x, y, flip)
    return Term(*(widen(np.broadcast_to(v, x.shape), 64) for v in t))  # (keep: False)


def wrap19(v: np.ndarray) -> np.ndarray:
    return (v + (1 << 18)) % (1 << 19) - (1 << 18)


def network_sums(conf: np.ndarray, xb: np.ndarray, yb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The integer multiplier's lane sums of the raw register bytes (uint8 [n, 128]) under conf's mode and sign bits (8, 9),
    with no negation: (the sums, what of them comes from the second half of a 64-bit lane's multipliers, the upper-half products
    of the 32 x 16 bit modes without their 16-bit shift), int64 [n, 64] each. The second half is a lane's products from the
    third on (of 8: from the fifth on), in the 32 x 16 bit modes the products of the upper 16 bits of x."""
    n = len(conf)
    total, second, upper = (np.zeros((n, 64), np.int64) for _ in range(3))
    for key, mode in mac_integer.MODES.items():
        sel = np.flatnonzero(conf & 0xFE == key)
        if not len(sel) or mode["sparse"] or key == ELEMENTWISE:  # (a sparse mode multiplies a compressed y only)
            continue
        xi, yi, _g0, _g1, there = mode["layout"]
        c = conf[sel]
        a = mac_integer.elements(xb[sel], mode["x"], (c >> 9 & mode["sx"]).astype(bool))[:, xi]
        b = mac_integer.elements(yb[sel], mode["y"], (c >> 8 & mode["sy"]).astype(bool))[:, yi]
        lanes, per = xi.shape
        total[sel, :lanes] = (a * b * there).sum(2)
        if mode["split"] == "x16":
            high = ((a - (a & 0xFFFF)) * b * there).sum(2)
            second[sel, :lanes], upper[sel, :lanes] = high, high >> 16
        else:
            k = max(2, per // 2)
            second[sel, :lanes] = (a[:, :, k:] * b[:, :, k:] * there[:, k:]).sum(2)
    return total, second, upper


NEVER = -1000  # an exponent below every result: the lane underflows


def network_terms(x: np.ndarray, y: np.ndarray, conf: np.ndarray) -> list[Term]:
    """The product terms of every mode but the documented one, 64 lanes: the integer multiplier's lane sums M of the registers'
    raw bytes (``network_sums``), 19 bits of each read as a signed mantissa at the scale 2**(ex + ey - 268), ex and ey the
    exponent fields of the bf16 elements of x and y that have the number of the fp32 lane. No bit of conf negates them, and
    neither does the instruction. x, y: uint16 [n, 32 or 64].

    - Lane j underflows when the fraction bits of x[j] or of y[j] are zero (a missing element of an x register is 0); an
      exponent field of 0 counts as 1, 255 is a number as any other.
    - With 64-bit lanes (amode 1, 3) integer lane k is in fp32 lane 2k, and the adder gets it in two parts: the 19 bits of the
      lane's first half, aligned as a product is, and the rest of the 19 bits of M, not aligned (``loose``). fp32 lane 2k + 1
      holds bits 5-18 of the upper-half products of the 32 x 16 bit modes at the scale 2**(ex + ey - 279), as a two's complement
      number, and zero in the other modes; its exponent counts in the adder also when it is zero."""
    n = len(conf)
    xb, yb = (widen(v.view(np.uint8).reshape(n, -1), 128) for v in (x, y))
    total, second, upper = network_sums(conf, xb, yb)
    xe, ye = (widen(v.astype(np.int64), 64) for v in (x, y))
    live = (xe & 0x7F != 0) & (ye & 0x7F != 0)
    exp = np.where(live, np.maximum(xe >> 7 & 0xFF, 1) + np.maximum(ye >> 7 & 0xFF, 1) - 129, NEVER)
    return lane_terms(conf, total, second, upper, exp)


def lane_terms(conf: np.ndarray, total: np.ndarray, second: np.ndarray, upper: np.ndarray, exp: np.ndarray,
               nan: Flags = np.False_) -> list[Term]:
    """The integer multiplier's lane sums as terms of the adder, as the block-float instructions (``mac_bfp.py``) take them too:
    the sums of ``network_sums``, the exponent [n, 64] the adder takes a lane's mantissa at, and the lanes that are NaN."""
    wide = (conf >> 1 & 1).astype(bool)[:, None]
    odd = np.arange(64) % 2 == 1

    def pair(low: np.ndarray, high: np.ndarray | int) -> np.ndarray:
        v = np.zeros_like(low)
        v[:, 0::2], v[:, 1::2] = low[:, :32], high[:, :32] if isinstance(high, np.ndarray) else high
        return v

    value = wrap19(total)
    first = wrap19(total - second)
    split = np.isin(conf & 0xFE, [k for k, v in mac_integer.MODES.items() if v["split"] == "x16"])[:, None]
    aligned = np.where(wide, pair(first, np.where(split, wrap19(upper) >> 5, 0)), value)
    loose = np.where(wide, pair(wrap19(np.where(split, second >> 16, second)), 0), 0)
    high = wide & odd  # (there the product goes into the adder as the two's complement number it is, not as sign and magnitude)
    mant = np.where(high, aligned, np.abs(aligned) << 11)
    return [Term((aligned < 0) & ~high, exp, mant, np.False_, nan, keep=np.True_, spill=high),
            Term(np.False_, 0, loose << 11, np.False_, np.False_, loose=np.True_)]


def products(m: Machine, i: Ins, conf: np.ndarray, neg: bool) -> list[Term]:
    """The product terms of the two vector operands, 64 lanes: one of the documented mode, two of the others."""
    x, y = m.get(i.s1, np.uint16), m.get(i.s2, np.uint16)
    documented = (conf & 0xFE == ELEMENTWISE)[:, None]
    a, (b, carry) = elementwise_term(x, y, conf, neg), network_terms(x, y, conf)
    main = Term(*(np.where(documented, u, v) for u, v in zip(a, b, strict=True)))
    return [main, carry._replace(mant=np.where(documented, 0, carry.mant))]


def pair_carry(terms: list[Term], conf: np.ndarray) -> list[Term]:
    """The terms of a multiply with its second half (the last, after the product) as the two lanes of a 64-bit lane get it. It
    goes through the upper lane's shifter, by as many places d as the upper product is shifted: the lower lane gets x >> d
    (truncated; in the 32 x 16 bit modes then 16 bits up), the upper one the increment that rounding x >> d to nearest even
    would have added. x: the second half's 19 bits << 11."""
    *_, product, carry = terms
    places = np.clip(largest_exponent(terms) - product.exp, 0, 62)
    x = np.broadcast_to(carry.mant, places.shape)[:, 0::2]
    d = places[:, 1::2]
    low = x >> d
    rest, half = x - (low << d), np.where(d > 0, np.int64(1) << np.maximum(d - 1, 0), 0)
    split = np.isin(conf & 0xFE, [k for k, v in mac_integer.MODES.items() if v["split"] == "x16"])[:, None]
    mant = np.zeros(places.shape, np.int64)
    mant[:, 0::2] = low << np.where(split, 16, 0)
    mant[:, 1::2] = (d > 0) & ((rest > half) | ((rest == half) & (low & 1 == 1)))
    return [*terms[:-1], carry._replace(mant=mant, lost=np.dstack([np.zeros_like(rest, bool), rest != 0]).reshape(places.shape))]


def finish(m: Machine, dst: str, terms: list[Term], conf: np.ndarray) -> None:
    r, flags = fp_sum(terms, high_lanes(conf), width=30)
    mask = m.get("crFPMask")
    m[dst] = r
    m.sticky("srFPFlags", np.bitwise_or.reduce(flags, axis=1) & mask)


@op(*MUL["VMUL"], *MUL["VNEGMUL"])
def vmul_f(m: Machine, i: Ins) -> None:
    conf = m.get(i.acc)
    terms = [zero_term(bit(conf, 12)), zero_term(bit(conf, 13)), *products(m, i, conf, i.name.split("_")[0] in NEGATED)]
    finish(m, i.dst, pair_carry(terms, conf), conf)


@op(*MAC["VMAC"], *MAC["VMSC"])
def vmac_f(m: Machine, i: Ins) -> None:
    conf = m.get(i.acc)
    terms = [f32_term(first_acc(m, i.acc1, conf), bit(conf, 12)), zero_term(bit(conf, 13)),
             *products(m, i, conf, i.name.split("_")[0] in NEGATED)]
    finish(m, i.dst, pair_carry(terms, conf), conf)


@op(*ADDMAC["VADDMAC"], *ADDMAC["VADDMSC"])
def vaddmac_f(m: Machine, i: Ins) -> None:
    conf = m.get(i.acc)
    terms = [f32_term(first_acc(m, i.acc1, conf), bit(conf, 12)), f32_term(m.get(i.acc2, np.uint32), bit(conf, 13)),
             *products(m, i, conf, i.name.split("_")[0] in NEGATED)]
    finish(m, i.dst, pair_carry(terms, conf), conf)


@op(*ADD)
def vadd_f(m: Machine, i: Ins) -> None:
    conf = m.get(i.acc)
    name = i.name.split("_")[0]
    terms = [f32_term(first_acc(m, i.acc1, conf), bit(conf, 12) ^ (name == "VNEG"))]
    second = bit(conf, 13) ^ (name == "VSUB")
    terms.append(zero_term(second) if name == "VNEG" else f32_term(m.get(i.acc2, np.uint32), second))
    finish(m, i.dst, terms, conf)


@setup(*MUL["VMUL"], *MUL["VNEGMUL"], *MAC["VMAC"], *MAC["VMSC"], *ADDMAC["VADDMAC"], *ADDMAC["VADDMSC"])
def multiplier_modes(case: TestCase, s: np.ndarray, rng: np.random.Generator) -> None:
    """A third of the tests each: the documented mode, a mode that multiplies, any configuration word (most give no product)."""
    from ..isa.state import get, put
    reg = str(case.ops["acc"])
    conf = get(s, reg).copy()
    modes = np.where(rng.integers(0, 2, len(conf)) == 0, ELEMENTWISE, rng.choice(np.array(sorted(mac_integer.MODES)), len(conf))).astype(np.uint32)
    put(s, reg, np.where(rng.integers(0, 3, len(conf)) == 2, conf, (conf & ~np.uint32(0xFE)) | modes))
