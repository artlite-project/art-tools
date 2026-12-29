"""vexp2 and vtanh: fp32 lanes to bf16 lanes (bit patterns in, bit patterns out). Apart from the test for a NaN, which
reads all 32 bits, both read only the upper 16 bits of a lane: their argument is the fp32 value truncated to bf16
(toward zero).

vexp2 is Schraudolph's exponential: the argument as a fixed-point number with 7 fraction bits, added to the bits of
1.0. vtanh is the argument itself below 0.5, 1 from 4 on, and in between a straight line in the result's bits on each
quarter of a binade."""

from __future__ import annotations

import numpy as np

NAN = 0x7F81  # the NaN that both produce (vtanh keeps the sign)
ONE, INFINITY = 0x3F80, 0x7F80
# vtanh's lines for |x| in [0.5, 4): per quarter of each binade (1, 1, and 2 as exponent) the result's bits at its start
# and the right shift of i & 15, where i is the mantissa's top six bits
TANH_BASE = np.array([0x3F00, 0x3F11, 0x3F24, 0x3F34, 0x3F47, 0x3F59, 0x3F69, 0x3F70, 0x3F78, 0x3F7C, 0x3F80, 0x3F80], np.int64)
TANH_SHIFT = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 4, 4], np.int64)


def _parts(x: np.ndarray) -> tuple[np.ndarray, ...]:
    """(upper half, sign, exponent, upper 7 mantissa bits, whether the fp32 value is a NaN)."""
    x = np.asarray(x, np.uint32)
    b = (x >> np.uint32(16)).astype(np.int64)
    return b, b >> 15, b >> 7 & 0xFF, b & 0x7F, x & np.uint32(0x7FFFFFFF) > np.uint32(0x7F800000)


def vexp2(x: np.ndarray) -> np.ndarray:
    """2**x, as bf16 bits."""
    _, sign, exp, frac, nan = _parts(x)
    # |x| * 128, truncated (values from 2**20 on saturate the result all the same)
    sig = np.where(exp == 0, frac, frac | 0x80)
    scale = np.maximum(exp, 1) - 127  # (|x| = sig * 2**(exp - 134))
    mag = np.where(scale >= 0, sig << np.clip(scale, 0, 20), sig >> np.clip(-scale, 0, 62))
    k = np.where(sign == 1, ~mag, mag)  # (one's complement: -0.0 is -1)
    bits = k + (127 << 7)
    # below 2**-126: the value (1.fraction * 2**(k >> 7)) on the denormals' grid, halves to even, at most 0x7f
    e = k >> 7
    shift = np.clip(-126 - e, 1, 20)
    v = 128 | k & 127
    den = (v >> shift) + ((v & (1 << shift) - 1) + ((v >> shift) & 1) > 1 << shift - 1)
    r = np.where(e >= -126, np.minimum(bits, INFINITY), np.minimum(den, 0x7F))
    return np.where(nan, NAN, r).astype(np.uint16)


def vtanh(x: np.ndarray) -> np.ndarray:
    """tanh(x), as bf16 bits."""
    b, sign, exp, frac, nan = _parts(x)
    mag = b & 0x7FFF
    i = frac >> 1
    k = np.clip((exp - 126) * 4 + (i >> 4), 0, 11)
    line = TANH_BASE[k] + ((i & 15) >> TANH_SHIFT[k])
    r = np.where(exp < 126, mag, np.where(exp > 128, ONE, line))
    r = np.where(nan, NAN, r)
    return (sign << 15 | r).astype(np.uint16)
