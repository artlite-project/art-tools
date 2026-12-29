"""The scalar non-linear unit's three functions of fp32 bit patterns: inv (1 / x), sqrt and invsqrt (1 / sqrt(x)).

Each returns (fp32 bits, flags of srFPNlf before the mask). A function looks at the sign, the exponent and the mantissa
m (23 bits). For a normal input the result's significand S comes from a table of quadratics over m, the exponent from the
input's (halved for the roots, whose tables are chosen by the exponent's parity). The tables are in
``function_tables.json``: segments [first m, log2 of the width, C0, C1, C2] and, with d = m - first,

    T1 = (C1 * d) >> slope_shift
    T2 = (C2 * (((d >> square_shift) ** 2) >> 12)) >> 14
    S  = (C0 - T1 + T2) >> guard          (inv, invsqrt)
    S  = (C0 + T1 - T2) >> guard          (sqrt)

Both terms are truncated on their own. C0 holds the rounding constant: nothing else rounds.

    value of S: inv, invsqrt  S * 2**-24 (of 1 / x and 1 / sqrt(x) for x in [1, 4))
                sqrt          S * 2**-23"""

from __future__ import annotations

import numpy as np

from ..isa.data import load

ZERO, INF, INVALID, UNDERFLOW, INEXACT, DIVBYZERO = 1, 2, 4, 8, 32, 128  # bits of srFPNlf
NEGATIVE_ROOT = 0xFFC00000  # sqrt and invsqrt of a negative number



def _expand() -> dict[str, np.ndarray]:
    """Per table: an int64 array [6, 128] of first, C0, C1, C2 (and two zeros) for each value of m >> 16."""
    out = {}
    for name, t in load("function_tables").items():
        a = np.zeros((4, 128), np.int64)
        for first, width, c0, c1, c2 in t["segments"]:
            a[:, first >> 16:(first >> 16) + (1 << width - 16)] = np.array([first, c0, c1, c2])[:, None]
        out[name] = a
    return out


_T = load("function_tables")
_A = _expand()


def significand(name: str, m: np.ndarray) -> np.ndarray:
    """S of the table ``name`` ("inv_0", "sqrt_0", "sqrt_1", "invsqrt_0", "invsqrt_1") at the mantissas m."""
    t = _T[name]
    m = np.asarray(m, np.int64)
    first, c0, c1, c2 = (row[m >> 16] for row in _A[name])
    d = m - first
    t1 = c1 * d >> t["slope_shift"]
    t2 = c2 * ((d >> t["square_shift"]) ** 2 >> 12) >> 14
    v = c0 + t1 - t2 if name.startswith("sqrt") else c0 - t1 + t2
    return v >> t["guard"]


def _pack(sign: np.ndarray, biased: np.ndarray, sig: np.ndarray) -> np.ndarray:
    return sign << 31 | biased << 23 | sig & 0x7FFFFF


def _parts(x: np.ndarray) -> tuple[np.ndarray, ...]:
    x = np.asarray(x, np.uint32).astype(np.int64)
    exp, frac = x >> 23 & 0xFF, x & 0x7FFFFF
    nan = (exp == 255) & (frac != 0)
    inf = (exp == 255) & (frac == 0)
    zero = exp == 0  # (denormals too)
    return x, x >> 31, exp, frac, nan, inf, zero


def inv(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, sign, exp, frac, nan, inf, zero = _parts(x)
    s = significand("inv_0", frac)
    one = s >> 24  # (S = 2**24, the value 1: a mantissa of 0)
    biased = 253 - exp + one  # (1 / x = S * 2**-24 * 2**-(exp - 127))
    under = biased <= 0
    r = np.where(under, sign << 31, _pack(sign, biased, np.where(one == 1, 0, s)))
    flags = np.where(under, ZERO | UNDERFLOW | INEXACT, np.where(frac != 0, INEXACT, 0))
    r = np.where(zero, sign << 31 | 0x7F800000, np.where(inf, sign << 31, np.where(nan, x | 0x400000, r)))
    flags = np.where(zero, DIVBYZERO | INF, np.where(inf, ZERO, np.where(nan, INVALID, flags)))
    return r.astype(np.uint32), flags.astype(np.uint8)


def _root(x: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    x, sign, exp, frac, nan, inf, zero = _parts(x)
    odd = (exp - 127) & 1
    half = (exp - 127 - odd) >> 1  # x = y * 4**half with y in [1, 4)
    s = np.where(odd == 1, significand(f"{kind}_1", frac), significand(f"{kind}_0", frac))
    top = s >> 24  # (S = 2**24)
    biased = (127 + half if kind == "sqrt" else 126 - half) + top
    r = _pack(np.zeros_like(x), biased, np.where(top == 1, 0, s))
    flags = np.full_like(x, INEXACT)
    negative = (sign == 1) & ~zero
    r = np.where(negative, NEGATIVE_ROOT, r)
    flags = np.where(negative, INVALID, flags)
    if kind == "sqrt":
        r = np.where(zero, sign << 31, np.where(inf & ~negative, x, r))
        flags = np.where(zero, ZERO, np.where(inf & ~negative, INF, flags))
    else:
        r = np.where(zero, sign << 31 | 0x7F800000, np.where(inf & ~negative, 0, r))
        flags = np.where(zero, DIVBYZERO | INF, np.where(inf & ~negative, ZERO, flags))
    r = np.where(nan, x | 0x400000, r)
    flags = np.where(nan, INVALID, flags)
    return r.astype(np.uint32), flags.astype(np.uint8)


def sqrt(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _root(x, "sqrt")


def invsqrt(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _root(x, "invsqrt")


FUNCTIONS = {"inv": inv, "sqrt": sqrt, "invsqrt": invsqrt}
