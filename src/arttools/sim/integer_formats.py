"""The integer conversions between vector and accumulator lanes: shift-round-saturate (SRS), upshift (UPS), pack, unpack.

The lane functions (``srs``, ``ups``, ``pack``, ``unpack``) work on integer arrays of any shape and take every parameter
explicitly; the parameters broadcast against the lanes, so one value per test is an array [n, 1]. The vector functions
(``srs_vec``, ``ups_vec``, ``pack_vec``, ``unpack_vec``) take the raw bytes of the registers [n, bytes] and one value per
test of each control register, as the instructions and the fused loads and stores (vst.srs, vlda.ups, vst.pack,
vldb.unpack) do.

Control values:

- ``rnd`` (crRnd, 4 bits): 0 floor, 1 ceil, 2 toward zero, 3 away from zero, 4 and 6 an inexact value to its even
  neighbour, 5 and 7 to its odd neighbour; 8..13 round to nearest with a half going to -inf, +inf, zero, away from zero,
  even, odd; 14 is 12 and 15 is 13.
- ``sat`` (crSat, 2 bits): SRS wraps at 0, clamps at 1, clamps to the symmetric signed range (no most negative value)
  at 2 and 3. Pack with a signed result wraps at 0 and 2, clamps at 1 and clamps symmetrically at 3; with an unsigned
  result it clamps at 1, 2 and 3. UPS wraps at 0 and clamps to the accumulator's full signed range at 1, 2 and 3.
- ``shift``: the 6 bits of an s register. SRS shifts right by 0..59 for 0..59 and left by 4..1 for 60..63; UPS shifts left
  by 0..63.
- ``signed``: the sign bit of the instruction (srsSign, upsSign, packSign, unpackSign)."""

from __future__ import annotations

import numpy as np

Int = np.ndarray | int | np.integer

_MAX, _MIN = np.int64((1 << 63) - 1), np.int64(-(1 << 63))


def round_shift(v: np.ndarray, shift: Int, rnd: Int) -> np.ndarray:
    """v * 2**-shift rounded to an integer, exactly. v: int64; shift 0..63; rnd 0..15."""
    v = np.asarray(v, np.int64)
    shift = np.asarray(shift, np.int64)
    rnd = np.asarray(rnd, np.int64)
    q = v >> shift
    rest = v.view(np.uint64) & ((np.uint64(1) << shift.astype(np.uint64)) - np.uint64(1))
    half = np.where(shift > 0, np.uint64(1) << np.maximum(shift - 1, 0).astype(np.uint64), np.uint64(0))
    inexact = rest != 0
    above = inexact & (rest > half)
    tie = inexact & (rest == half)
    neg, odd = v < 0, (q & 1) != 0
    kind = rnd & 7  # which way a direction or a tie goes: down, up, to zero, from zero, to even, to odd, even, odd
    up = np.select([kind == 0, kind == 1, kind == 2, kind == 3, (kind == 4) | (kind == 6)], [np.False_, np.True_, neg, ~neg, odd], ~odd)
    return q + np.where(rnd < 8, inexact & up, above | (tie & up))


def srs_amount(shift: Int) -> np.ndarray:
    """The right shift that SRS does for the value of an s register: -4..59 (60..63 are left shifts by 4..1)."""
    shift = np.asarray(shift, np.int64) & 63
    return np.where(shift >= 60, shift - 64, shift)


def shift_left(v: np.ndarray, k: Int) -> tuple[np.ndarray, np.ndarray]:
    """v << k (k 0..62) -> (its low 64 bits, itself clamped to int64)."""
    v = np.asarray(v, np.int64)
    k = np.asarray(k, np.int64)
    low = v << k
    big, small = v > _MAX >> k, v < _MIN >> k
    return low, np.where(big, _MAX, np.where(small, _MIN, low))


def bounds(bits: int, signed: Int, symmetric: Int) -> tuple[np.ndarray, np.ndarray]:
    """The range of a lane of ``bits`` bits (at most 32): what SRS and pack clamp to and compare against."""
    signed = np.asarray(signed, bool)
    lo = np.where(signed, -(1 << bits - 1) + np.asarray(symmetric, np.int64), 0)
    hi = np.where(signed, (1 << bits - 1) - 1, (1 << bits) - 1)
    return lo.astype(np.int64), hi.astype(np.int64)


def srs(acc: np.ndarray, *, shift: Int, rnd: Int, sat: Int, signed: Int, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Accumulator lanes (signed, at most 64 bits, as int64) -> (lanes of ``bits`` bits as int64 whose low bits are the
    result, the lanes that raise srSRS_of). ``shift``: the s register's value.

    A lane raises the flag when its rounded value is above the output range or its value before rounding is below it
    (a negative value with an unsigned output does, even where it rounds to 0)."""
    amount = srs_amount(shift)
    right = np.maximum(amount, 0)
    q = round_shift(acc, right, rnd)
    low, clamped = shift_left(acc, np.maximum(-amount, 0))
    q = np.where(amount < 0, low, q)
    rounded = np.where(amount < 0, clamped, q)
    before = np.where(amount < 0, clamped, np.asarray(acc, np.int64) >> right)  # (the floor of the exact value)
    lo, hi = bounds(bits, signed, np.asarray(sat) >= 2)
    over = (before < lo) | (rounded > hi)
    return np.where(np.asarray(sat) != 0, np.clip(rounded, lo, hi), q), over


def ups(v: np.ndarray, *, shift: Int, sat: Int, acc_bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Vector lanes (already sign- or zero-extended to int64) -> (accumulator lanes of ``acc_bits`` bits as int64 whose
    low bits are the result, the lanes that raise srUPS_of)."""
    v = np.asarray(v, np.int64)
    shift = np.asarray(shift, np.int64)
    hi = (1 << acc_bits - 1) - 1
    lo = -hi - 1
    room = np.minimum(shift, acc_bits - 1)
    low, high = v < lo >> room, v > hi >> room
    # (a shift of acc_bits - 1 or more raises the flag for every value but 0, -1 included, whose result -2**(acc_bits-1) fits)
    wide = shift >= acc_bits - 1
    over = low | high | (wide & (v != 0))
    low, high = low | (wide & (v < 0)), high | (wide & (v > 0))
    shifted = np.where(shift >= 64, 0, v << np.minimum(shift, 63))
    return np.where(np.asarray(sat) != 0, np.where(low, lo, np.where(high, hi, shifted)), shifted), over


def pack(v: np.ndarray, *, sat: Int, signed: Int, bits: int) -> np.ndarray:
    """Lanes of 2 * ``bits`` bits (their bit patterns, any integer type) -> lanes of ``bits`` bits as int64 whose low bits
    are the result."""
    signed = np.asarray(signed, bool)
    v = np.asarray(v, np.int64) & (1 << 2 * bits) - 1
    v = np.where(signed & (v >> 2 * bits - 1 != 0), v - (1 << 2 * bits), v)
    sat = np.asarray(sat)
    lo, hi = bounds(bits, signed, sat == 3)
    return np.where(np.where(signed, sat & 1, sat) != 0, np.clip(v, lo, hi), v)


def unpack(v: np.ndarray, *, signed: Int, bits: int) -> np.ndarray:
    """Lanes of ``bits`` bits (their bit patterns) -> their values as int64, sign- or zero-extended."""
    v = np.asarray(v, np.int64) & (1 << bits) - 1
    return np.where(np.asarray(signed, bool) & (v >> bits - 1 != 0), v - (1 << bits), v)


# --- on the bytes of registers --------------------------------------------------------------------------------------------

def lanes(b: np.ndarray, bits: int) -> np.ndarray:
    """uint8 [n, bytes] -> the lanes' bit patterns [n, lanes] as int64; lane 0 is in the lowest bits."""
    b = np.ascontiguousarray(b)
    if bits == 4:
        return np.stack([b & 15, b >> 4], axis=2).reshape(len(b), -1).astype(np.int64)
    return b.view({8: np.uint8, 16: np.uint16, 32: np.uint32, 64: np.int64}[bits]).astype(np.int64)


def to_bytes(v: np.ndarray, bits: int) -> np.ndarray:
    """The low ``bits`` bits of each lane of v [n, lanes] -> uint8 [n, bytes]."""
    v = np.ascontiguousarray(v, np.int64)
    if bits == 4:
        return (v[:, 0::2] & 15 | (v[:, 1::2] & 15) << 4).astype(np.uint8)
    u = v.astype({8: np.uint8, 16: np.uint16, 32: np.uint32, 64: np.uint64}[bits])
    return np.ascontiguousarray(u).view(np.uint8)


def _per_test(x: Int, n: int) -> np.ndarray:
    return np.broadcast_to(np.asarray(x, np.int64), (n,))[:, None]


def _by_mode(mode: Int, n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a where mode is 0, b where it is 1."""
    return np.where(_per_test(mode, n) != 0, b, a)


def srs_vec(acc: np.ndarray, *, factor: int, mode: Int, shift: Int, rnd: Int, sat: Int, signed: Int) -> tuple[np.ndarray, np.ndarray]:
    """vsrs.2x / vsrs.4x (factor 2 / 4). acc: uint8 [n, B] of an accumulator; ``mode`` (crSRSMode): lanes of 32 bits (0) or
    64 (1), each giving a lane of 1 / factor of its width. -> (uint8 [n, B / factor], srSRS_of [n])."""
    n = len(acc)
    out, over = [], []
    for acc_bits in (32, 64):
        v = lanes(acc, acc_bits)
        if acc_bits == 32:
            v = v.astype(np.int32).astype(np.int64)
        r, o = srs(v, shift=_per_test(shift, n), rnd=_per_test(rnd, n), sat=_per_test(sat, n), signed=_per_test(signed, n),
                   bits=acc_bits // factor)
        out.append(to_bytes(r, acc_bits // factor))
        over.append(o.any(1))
    return _by_mode(mode, n, *out), np.where(_per_test(mode, n)[:, 0] != 0, over[1], over[0])


def ups_vec(vec: np.ndarray, *, factor: int, mode: Int, shift: Int, sat: Int, signed: Int) -> tuple[np.ndarray, np.ndarray]:
    """vups.2x / vups.4x (factor 2 / 4). vec: uint8 [n, B] of a vector; ``mode`` (crUPSMode): accumulator lanes of 32 bits
    (0) or 64 (1), each from a lane of 1 / factor of that width. -> (uint8 [n, B * factor], srUPS_of [n])."""
    n = len(vec)
    out, over = [], []
    for acc_bits in (32, 64):
        v = unpack(lanes(vec, acc_bits // factor), signed=_per_test(signed, n), bits=acc_bits // factor)
        r, o = ups(v, shift=_per_test(shift, n), sat=_per_test(sat, n), acc_bits=acc_bits)
        out.append(to_bytes(r, acc_bits))
        over.append(o.any(1))
    return _by_mode(mode, n, *out), np.where(_per_test(mode, n)[:, 0] != 0, over[1], over[0])


def pack_vec(src: np.ndarray, *, size: Int, sat: Int, signed: Int) -> np.ndarray:
    """vpack. ``size`` (crPackSize): lanes of 8 -> 4 bits (0) or 16 -> 8 bits (1). uint8 [n, B] -> uint8 [n, B / 2]."""
    n = len(src)
    out = [to_bytes(pack(lanes(src, 2 * bits), sat=_per_test(sat, n), signed=_per_test(signed, n), bits=bits), bits) for bits in (4, 8)]
    return _by_mode(size, n, *out)


def unpack_vec(src: np.ndarray, *, size: Int, signed: Int) -> np.ndarray:
    """vunpack. ``size`` (crUnpackSize): lanes of 4 -> 8 bits (0) or 8 -> 16 bits (1). uint8 [n, B] -> uint8 [n, 2 B]."""
    n = len(src)
    out = [to_bytes(unpack(lanes(src, bits), signed=_per_test(signed, n), bits=bits), 2 * bits) for bits in (4, 8)]
    return _by_mode(size, n, *out)
