"""The fp32 accumulator adder of the vector unit, in integers: bit patterns in, bit patterns and flags out.

Every floating-point result of a fp32 accumulator lane is one sum of up to a few *terms* (an accumulator, a product, ...),
done in one step: the terms are aligned to the largest exponent among them, added, and the sum is normalized and rounded once.

    Term      sign, exponent, magnitude (23 fraction bits at that exponent), infinity and NaN marks; value = mant * 2**(exp - 150)
    f32_term  the term of an fp32 bit pattern (an accumulator lane)
    bf16_term the term of a bf16 x bf16 product (exact); its exponent is ea + eb - 129, 2 or 3 below that of its value
    fp_sum    the adder: the terms -> fp32 bits and the lane's flags

- A term is shifted right onto the grid 2**(emax - 150), emax the largest exponent of the terms with a nonzero magnitude (or
  with ``keep``), and rounded there to nearest even. Since a product's exponent is 2 or 3 below that of its value,
  a product that has the largest one gives a grid 2 or 3 bits finer than its last place as an fp32.
- The sum is exact on that grid and is rounded to 24 bits, nearest even.
- A sum below 2**-126 is flushed to a zero of its sign; a sum that is zero on the grid is +0. A sum of 2**128 or more is an
  infinity. A zero sum of terms that lost bits in their alignment counts as an underflow (``spill`` marks a term whose lost bits do not count).
- The multiply instructions add in ``width`` = 30 bits: the sum on the grid wraps as a two's complement number and is then read
  as sign and 29-bit magnitude, so the most negative one is -0. Accumulators and products of numbers stay below 2**29 and never
  wrap; the raw integer sums of the undocumented modes do.
- A ``loose`` term is added as it is, in units of the grid (the second half of a 64-bit lane: ``mac_float.pair_carry``).
- A NaN term, or infinities of both signs, give ``r | 0x7F800001``, r the result of the ordinary sum (NaN and infinite terms
  taken as the numbers their fields spell). Otherwise an infinite term gives that infinity.
- ``high`` marks the upper 32-bit lane of a 64-bit accumulator lane (the accumulate mode amode = 1, 3): there the shifter
  truncates and a negative term is the one's complement of its aligned magnitude, both carry-ins being given to the low lane only.

Flags per lane (the bits of srFPFlags): 1 zero, 2 infinity, 4 NaN, 8 underflow (flushed), 16 overflow (with 2)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

ZERO, INF, NAN, UNDERFLOW, OVERFLOW = 1, 2, 4, 8, 16
# one for each lane, or one for all
Flags = np.ndarray | np.bool
Ints = np.ndarray | np.int64 | int


class Term(NamedTuple):
    neg: Flags  # bool: the term is subtracted
    exp: Ints  # int, biased by 127, unbounded
    mant: Ints  # int >= 0, below 2**40; the value is mant * 2**(exp - 150)
    inf: Flags  # bool
    nan: Flags  # bool (also an invalid product, 0 * inf)
    keep: Flags = np.False_  # bool: its exponent takes part in the largest one even with a zero magnitude
    loose: Flags = np.False_  # bool: not aligned: ``mant``, signed, is already in units of the grid; ``exp`` is not read
    lost: Flags = np.False_  # bool: bits were dropped before the term reached the adder (counts as lost in its alignment)
    spill: Flags = np.False_  # bool: the bits its alignment drops are in another lane and do not count as lost


def zero_term(neg: np.ndarray | bool = False) -> Term:
    """An input of the adder that no operand drives: +0, negated as the configuration says."""
    return Term(np.asarray(neg, bool), np.int64(1), np.int64(0), np.False_, np.False_)


def f32_term(bits: np.ndarray, neg: np.ndarray | bool = False) -> Term:
    """The term of fp32 bit patterns (``neg``: negated by the instruction or its configuration)."""
    b = np.asarray(bits).astype(np.int64)
    e, f = b >> 23 & 0xFF, b & 0x7FFFFF
    special = e == 255
    return Term((b >> 31 & 1).astype(bool) ^ neg, np.maximum(e, 1), np.where(e == 0, f, f | 1 << 23), special & (f == 0), special & (f != 0))


def bf16_term(x: np.ndarray, y: np.ndarray, neg: np.ndarray | bool = False) -> Term:
    """The term of the products of bf16 bit patterns x y; denormal operands are used as they are."""
    a, b = np.asarray(x).astype(np.int64), np.asarray(y).astype(np.int64)
    ea, fa, eb, fb = a >> 7 & 0xFF, a & 0x7F, b >> 7 & 0xFF, b & 0x7F
    ma, mb = np.where(ea == 0, fa, fa | 0x80), np.where(eb == 0, fb, fb | 0x80)
    inf_a, inf_b = (ea == 255) & (fa == 0), (eb == 255) & (fb == 0)
    nan = ((ea == 255) & (fa != 0)) | ((eb == 255) & (fb != 0)) | (inf_a & (mb == 0)) | (inf_b & (ma == 0))
    return Term(((a ^ b) >> 15 & 1).astype(bool) ^ neg, np.maximum(ea, 1) + np.maximum(eb, 1) - 129, (ma * mb) << 11, (inf_a | inf_b) & ~nan, nan)


def shift_right(v: Ints, d: np.ndarray) -> np.ndarray:
    """v >= 0 shifted right by d >= 0, rounded to nearest even."""
    d = np.minimum(d, 62)
    q = v >> d
    r = v - (q << d)
    half = np.where(d > 0, np.int64(1) << np.maximum(d - 1, 0), 0)
    return q + ((r > half) | ((r == half) & (d > 0) & (q & 1 == 1)))


def bit_length(v: np.ndarray | np.int64) -> np.ndarray:
    """v >= 0, below 2**52."""
    return np.frexp(v.astype(np.float64))[1].astype(np.int64)


def largest_exponent(terms: list[Term]) -> np.ndarray:
    """The exponent the terms are aligned to, lane by lane: 0 when no term counts."""
    low = np.int64(-1 << 40)
    emax = low
    for t in terms:
        emax = np.maximum(emax, np.where(((t.mant == 0) & ~t.keep) | t.loose, low, t.exp))
    return np.where(emax == low, 0, emax)


def fp_sum(terms: list[Term], high: np.ndarray | bool = False, *, width: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The sums of the terms, lane by lane (arrays of one broadcastable shape): (uint32 fp32 bits, uint8 flags).
    width: the sum on the grid wraps as a two's complement number of this many bits (None: it does not)."""
    emax = largest_exponent(terms)
    total = np.int64(0)
    nan = pos_inf = neg_inf = lost = np.False_
    for t in terms:
        d = np.minimum(np.where((t.mant == 0) | t.loose, 0, emax - t.exp), 62)
        v = np.where(high | t.loose, t.mant >> d, shift_right(t.mant, d))
        lost = lost | (((v << d) != t.mant) & ~t.spill) | t.lost
        total = total + np.where(t.neg, np.where(high, ~v, -v), v)
        nan = nan | t.nan
        pos_inf, neg_inf = pos_inf | (t.inf & ~t.neg), neg_inf | (t.inf & t.neg)
    if width is not None:
        total = (total + (1 << width - 1)) % (1 << width) - (1 << width - 1)
    neg = total < 0
    mag = np.abs(total)
    if width is not None:
        mag = mag & (1 << width - 1) - 1  # (sign and magnitude of width - 1 bits: the most negative sum is -0)
    sh = bit_length(mag) - 24
    q = np.where(sh > 0, shift_right(mag, np.maximum(sh, 0)), mag << np.maximum(-sh, 0))
    carry = q >> 24
    e = emax + sh + carry
    q = q >> carry
    sign = neg.astype(np.int64) << 31
    zero, under, over = mag == 0, (mag != 0) & (e <= 0), (mag != 0) & (e >= 255)
    r = sign | np.clip(e, 0, 255) << 23 | (q & 0x7FFFFF)
    r = np.where(under, sign, r)
    r = np.where(over, sign | 0x7F800000, r)
    r = np.where(zero, sign, r)  # (a sum that is zero on the grid is +0)
    nan = nan | (pos_inf & neg_inf)
    inf = (pos_inf | neg_inf) & ~nan
    flags = np.where(zero, ZERO, 0) | np.where(under | (zero & lost), ZERO | UNDERFLOW, 0) | np.where(over, INF | OVERFLOW, 0)
    flags = np.where(inf, INF, np.where(nan, NAN, flags))
    r = np.where(inf, neg_inf.astype(np.int64) << 31 | 0x7F800000, r)
    r = np.where(nan, r | 0x7F800001, r)
    return r.astype(np.uint32), flags.astype(np.uint8)
