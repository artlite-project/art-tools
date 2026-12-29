"""The arithmetic of the floating-point conversions, on plain arrays: what vconv, vfloor and mov .flt2fx / .fx2flt compute,
and what the converting loads and stores (vlda.conv, vst.conv) compute.

Values are bit patterns (fp32: uint32, bf16: uint16), all arithmetic is integer. ``rnd`` is crRnd (0..15), one number or
one per value (broadcast). Every conversion that has status flags returns them per value or per block, before the mask:
the core ORs ``flags & mask`` over the lanes into the sticky status register (``reduce_flags``).

    fp32_from_bf16(x)                    bf16 -> fp32
    bf16_from_fp32(x, rnd)               fp32 -> bf16, F2F flags
    bfp16_from_fp32(x, rnd, block)       fp32 [..., 64] -> mantissas [..., 64], exponents [..., 8], F2B flags per block
    ebs16_from_ebs8(m, e, rnd)           bfp16ebs8 -> bfp16ebs16, F2B flags per block
    floor_s32_from_bf16(x, shift)        floor(x * 2^shift) as int32, F2I flags
    fix_from_fp32(x, shift)              x * 2^shift to the nearest int32, FPCnvFl2Fx flags
    fp32_from_fix(v, shift)              v * 2^-shift as fp32, FPCnvFx2Fl flags

A bfp16 register ex holds 64 int8 mantissas in x and 8 exponent bytes in e; a value is m * 2^(E - 133)."""

from __future__ import annotations

import numpy as np

# crRnd: what each value does with an inexact result
FLOOR, CEIL, TOWARD_ZERO, AWAY, EVEN_NB, ODD_NB = 0, 1, 2, 3, 4, 5  # (6 is 4, 7 is 5)
HALF_FLOOR, HALF_CEIL, HALF_ZERO, HALF_AWAY, HALF_EVEN, HALF_ODD = 8, 9, 10, 11, 12, 13  # (14 is 12, 15 is 13)

# flag bits of the status registers (the mask registers have the same layout)
ZERO, INF, NAN, UNDERFLOW, OVERFLOW = 1, 2, 4, 8, 16  # srF2FFlags, srF2IFlags, srF2BFlags
INEXACT, SATURATED = 32, 64  # srFPCnvFl2Fx, srFPCnvFx2Fl (bits 0 and 2 as above)


def round_shift(mag: np.ndarray, shift: np.ndarray | int, neg: np.ndarray | bool, rnd: np.ndarray | int) -> np.ndarray:
    """mag / 2^shift rounded to an integer magnitude. mag >= 0 and < 2^56, shift >= 0 of any size, neg: the value's
    sign (the floor and ceil modes look at it)."""
    mag = np.asarray(mag, np.int64)
    shift = np.minimum(np.asarray(shift, np.int64), 62)  # (past the width of mag everything is below half)
    neg = np.asarray(neg, bool)
    rnd = np.asarray(rnd, np.int64)
    q = mag >> shift
    r = mag - (q << shift)
    half = np.where(shift > 0, np.int64(1) << np.maximum(shift - 1, 0), np.int64(1))  # (shift 0: r = 0 < half)
    inexact, gt, tie, odd = r != 0, r > half, (r == half) & (shift > 0), (q & 1) == 1
    up = np.select(
        [rnd == FLOOR, rnd == CEIL, rnd == TOWARD_ZERO, rnd == AWAY, (rnd == 4) | (rnd == 6), (rnd == 5) | (rnd == 7),
         rnd == HALF_FLOOR, rnd == HALF_CEIL, rnd == HALF_ZERO, rnd == HALF_AWAY, (rnd == 12) | (rnd == 14), (rnd == 13) | (rnd == 15)],
        [inexact & neg, inexact & ~neg, np.zeros_like(inexact), inexact, inexact & odd, inexact & ~odd,
         gt | tie & neg, gt | tie & ~neg, gt, gt | tie, gt | tie & odd, gt | tie & ~odd])
    return q + up


def reduce_flags(flags: np.ndarray) -> np.ndarray:
    """OR of the flags over the lanes (all axes but the first)."""
    return np.bitwise_or.reduce(np.asarray(flags).reshape(len(flags), -1), axis=1)


def fp32_from_bf16(x: np.ndarray) -> np.ndarray:
    """Exact: the 16 bits above 16 zeros, denormals and NaN payloads included."""
    return np.asarray(x, np.uint16).astype(np.uint32) << np.uint32(16)


def bf16_from_fp32(x: np.ndarray, rnd: np.ndarray | int) -> tuple[np.ndarray, np.ndarray]:
    """The magnitude's low 16 bits rounded off (a carry goes into the exponent, up to infinity; denormals are kept).
    A NaN keeps its sign and top 7 payload bits, 1 if those are 0. Returns (bf16, F2F flags)."""
    x = np.asarray(x, np.uint32).astype(np.int64)
    sign, mag = x >> 31, x & 0x7FFFFFFF
    nan = mag > 0x7F800000
    r = round_shift(mag, 16, sign == 1, rnd)
    r = np.where(nan, 0x7F80 | np.maximum(mag >> 16 & 0x7F, 1), r)
    inf = (r == 0x7F80) & ~nan
    flags = (r == 0) * ZERO | inf * INF | nan * NAN | ((r == 0) & (mag != 0)) * UNDERFLOW | (inf & (mag < 0x7F800000)) * OVERFLOW
    return (sign << 15 | r).astype(np.uint16), flags.astype(np.uint8)


def _fp32_parts(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(negative, biased exponent, 24-bit significand) with denormals as zeros. Exponent 255 is read as a number."""
    x = np.asarray(x, np.uint32).astype(np.int64)
    exp = x >> 23 & 0xFF
    sig = np.where(exp == 0, 0, x & 0x7FFFFF | 0x800000)
    return x >> 31 == 1, exp, sig


def bfp16_from_fp32(x: np.ndarray, rnd: np.ndarray | int, block: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x [n, 64] fp32 bits -> (int8 mantissas [n, 64], exponent bytes [n, 8], F2B flags [n, 64 // block]).

    The exponent E of a block of ``block`` (8 or 16) values is its largest fp32 exponent; denormals count as zeros,
    infinity and NaN as numbers with exponent 255. Mantissas are value * 2^(133 - E) rounded as ``rnd`` says. If one
    rounds to +128, E goes up by one and the block is rounded again from the inputs. E is stored clamped to 255 (the
    mantissas are those of the unclamped E); OVERFLOW is set when the unclamped E is 255 or more. A block of zeros has
    E = 0. With blocks of 16 the exponent byte is stored twice."""
    n = len(x)
    neg, exp, sig = _fp32_parts(np.asarray(x).reshape(n, 64 // block, block))
    rnd = np.broadcast_to(np.asarray(rnd), (n,))[:, None, None]
    top = exp.max(-1, keepdims=True)  # [n, blocks, 1]

    def mantissas(e: np.ndarray) -> np.ndarray:
        # value = sig * 2^(exp - 150), mantissa = value * 2^(133 - e)
        m = round_shift(sig, e - exp + 17, neg, rnd)
        return np.where(neg, -m, m)

    m = mantissas(top)
    over = m.max(-1, keepdims=True) > 127
    top = top + over
    m = np.where(over, mantissas(top), m)
    zero = (sig == 0).all(-1, keepdims=True)
    top = np.where(zero, 0, top)
    flags = (top[..., 0] >= 255) * OVERFLOW
    e = np.minimum(top[..., 0], 255).astype(np.uint8)
    return m.reshape(n, 64).astype(np.int8), np.repeat(e, block // 8, axis=1), flags.astype(np.uint8)


def ebs16_from_ebs8(m: np.ndarray, e: np.ndarray, rnd: np.ndarray | int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """m [n, 64] int8, e [n, 8] uint8 -> (mantissas [n, 64], exponent bytes [n, 8], F2B flags [n, 4]).

    A block of 16 takes the larger of its two exponents, and each half's mantissas are shifted right by the difference
    and rounded as ``rnd`` says (all-zero halves count: their exponent competes too). Nothing is normalised. OVERFLOW is
    set when the block's exponent is 255."""
    n = len(m)
    m = np.asarray(m, np.int8).reshape(n, 4, 2, 8).astype(np.int64)
    e = np.asarray(e, np.uint8).reshape(n, 4, 2).astype(np.int64)
    rnd = np.broadcast_to(np.asarray(rnd), (n,))[:, None, None, None]
    top = e.max(-1, keepdims=True)  # [n, 4, 1]
    r = round_shift(np.abs(m), (top - e)[..., None], m < 0, rnd)
    r = np.where(m < 0, -r, r)
    flags = (top[..., 0] >= 255) * OVERFLOW
    return r.reshape(n, 64).astype(np.int8), np.repeat(top[..., 0], 2, axis=1).astype(np.uint8), flags.astype(np.uint8)


def signed_shift(s: np.ndarray) -> np.ndarray:
    """The shift of an s register: 6 bits, two's complement (-32..31)."""
    return (np.asarray(s).astype(np.int64) & 63 ^ 32) - 32


def floor_s32_from_bf16(x: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """floor(x * 2^shift) saturated to int32. shift: -32..31, broadcast to x. NaN of either sign gives 2^31 - 1,
    denormals have their value. Returns (int32, F2I flags)."""
    x = np.asarray(x, np.uint16).astype(np.int64)
    neg, exp, frac = x >> 15 == 1, x >> 7 & 0xFF, x & 0x7F
    nan, inf = (exp == 255) & (frac != 0), (exp == 255) & (frac == 0)
    sig = np.where(exp == 0, frac, frac | 0x80)
    scale = np.maximum(exp, 1) - 134 + np.asarray(shift, np.int64)  # the value is sig * 2^scale
    big = np.where(neg, -1, 1) * (sig << np.clip(scale, 0, 40))
    small = np.where(neg, -1, 1) * round_shift(sig, np.maximum(-scale, 0), neg, FLOOR)
    v = np.where(scale >= 0, big, small)
    v = np.where(inf, np.where(neg, -(1 << 40), 1 << 40), v)
    v = np.where(nan, (1 << 31) - 1, v)
    r = np.clip(v, -(1 << 31), (1 << 31) - 1)
    flags = (r == 0) * ZERO | nan * NAN | ((r == 0) & (sig != 0)) * UNDERFLOW | (~nan & (r != v)) * OVERFLOW
    return r.astype(np.int32), flags.astype(np.uint8)


def fix_from_fp32(x: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x * 2^shift to the nearest int32, halves to even, saturated (crRnd and crSat play no part). Denormals count as
    zeros that are inexact. NaN gives 2^31 - 1. shift: -32..31. Returns (int32, FPCnvFl2Fx flags)."""
    x = np.asarray(x, np.uint32).astype(np.int64)
    neg, exp, frac = x >> 31 == 1, x >> 23 & 0xFF, x & 0x7FFFFF
    nan, inf = (exp == 255) & (frac != 0), (exp == 255) & (frac == 0)
    sig = np.where(exp == 0, 0, frac | 0x800000)
    scale = exp - 150 + np.asarray(shift, np.int64)
    down = np.maximum(-scale, 0)
    mag = np.where(scale >= 0, sig << np.clip(scale, 0, 32), round_shift(sig, down, neg, HALF_EVEN))
    v = np.where(neg, -mag, mag)
    r = np.clip(v, -(1 << 31), (1 << 31) - 1)
    r = np.where(inf, np.where(neg, -(1 << 31), (1 << 31) - 1), r)
    inexact = (scale < 0) & (sig & (np.int64(1) << np.minimum(down, 62)) - 1 != 0) | (exp == 0) & (frac != 0)
    saturated = ~nan & (inf | (r != v))
    r = np.where(nan, (1 << 31) - 1, r)
    flags = (r == 0) * ZERO | nan * NAN | (~nan & (inexact | inf)) * INEXACT | saturated * SATURATED
    return r.astype(np.int32), flags.astype(np.uint8)


def fp32_from_fix(v: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """v (int32 bits) * 2^-shift as fp32, halves to even. shift: -32..31. Returns (fp32 bits, FPCnvFx2Fl flags)."""
    v = np.asarray(v).astype(np.int64) & 0xFFFFFFFF
    v = np.where(v >> 31 == 1, v - (1 << 32), v)
    neg, mag = v < 0, np.abs(v)
    top = np.frexp(mag.astype(np.float64))[1] - 1  # (exact: mag <= 2^31; -1 for 0)
    drop = np.maximum(top - 23, 0)
    sig = np.where(top > 23, round_shift(mag, drop, neg, HALF_EVEN), mag << np.maximum(23 - top, 0))
    carry = sig >> 24
    exp = top + carry + 127 - np.asarray(shift, np.int64)
    bits = neg.astype(np.int64) << 31 | exp << 23 | (sig >> carry) & 0x7FFFFF
    bits = np.where(mag == 0, 0, bits)
    inexact = (mag & (np.int64(1) << drop) - 1) != 0
    flags = (mag == 0) * ZERO | inexact * INEXACT
    return bits.astype(np.uint32), flags.astype(np.uint8)
