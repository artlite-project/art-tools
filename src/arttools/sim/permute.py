"""Vector moves, permutes and element access of the mv slot.

For other modules: ``shuffle_index(mode)`` (where each byte of a ``vshuffle`` result comes from), ``exponent_index(mode)``
(the same for the block exponents of the ``ex`` form), ``shuffle(a, b, mode)`` and the table ``MODES``."""

from __future__ import annotations

import numpy as np

from ..isa.data import load
from ..isa.state import put
from .machine import op, setup

# mode -> (name, kind, element bits, rows, columns, half). The 1024 bits a || b (a first, lane 0 lowest) are
#   "t":    a matrix of rows x columns elements, row-major; the result is its transpose, out[k] = in[(k % rows) * columns + k // rows].
#           A matrix of 1024 bits takes a and b, and ``half`` picks the low or high 512 bits of the transpose. A smaller matrix
#           takes a alone, and the same transpose is applied to each following matrix-sized piece of a.
#   "flip": a alone, ``rows`` elements: the order of the elements within each group of that many is reversed.
_MODES = load("shuffle_modes")
MODES: tuple[tuple[str, str, int, int, int, int], ...] = tuple((m["name"], m["kind"], m["bits"], m["rows"], m["columns"], m["half"]) for m in _MODES["modes"])
ZERO = 128  # the source index of a byte that is 0


def _source_bytes(mode: int) -> np.ndarray:
    """int [64]: the byte of a || b that each byte of the result takes, ZERO for none. ``mode`` 0 .. 63."""
    if mode >= len(MODES):  # reserved: 16-bit lane 0 of a, zeros above
        return np.array([0, 1] + [ZERO] * 62)
    _, kind, bits, rows, cols, half = MODES[mode]
    width = bits // 8
    if kind == "flip":
        k = np.arange(64 // width)
        lanes = k - k % rows + rows - 1 - k % rows
    elif rows * cols * bits == 1024:
        k = half * (64 // width) + np.arange(64 // width)
        lanes = (k % rows) * cols + k // rows
    else:
        size = rows * cols
        k = np.arange(size)
        one = (k % rows) * cols + k // rows
        lanes = np.concatenate([one + size * j for j in range(64 // (size * width))])
    return (lanes[:, None] * width + np.arange(width)).reshape(64)


TABLE = np.stack([_source_bytes(m) for m in range(64)])

# mode bits 15 .. 8 -> the 8 block exponents of the result, as indices into a's 8 (0 .. 7) followed by b's (8 .. 15); values from
# 12 on: a's, as with 0
EXPONENTS = np.array(_MODES["exponents"])


def shuffle_index(mode: int) -> np.ndarray:
    """int [64]: the byte of a || b (0 .. 127, a first) that byte k of ``vshuffle``'s result takes; -1: the byte is 0."""
    t = TABLE[int(mode) & 63]
    return np.where(t == ZERO, -1, t)


def exponent_index(mode: int) -> np.ndarray:
    """int [8]: the exponent of a's 8 followed by b's 8 that exponent k of the ``ex`` result takes."""
    return EXPONENTS[_exponent_row(np.asarray(int(mode)))].copy()


def _exponent_row(mode: np.ndarray) -> np.ndarray:
    k = mode.astype(np.int64) >> 8 & 255
    return np.where(k < len(EXPONENTS), k, 0)


def shuffle(a: np.ndarray, b: np.ndarray, mode: np.ndarray) -> np.ndarray:
    """uint8 [n, 64] a, b, mode [n] (only bits 5 .. 0 count) -> uint8 [n, 64]."""
    cat = np.concatenate([a, b, np.zeros((len(a), 1), np.uint8)], 1)
    return np.take_along_axis(cat, TABLE[np.asarray(mode).astype(np.int64) & 63], 1)


def shift(a: np.ndarray, b: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """``vshift``: uint8 [n, 64] a, b, amount [n] unsigned -> bytes amount .. amount + 63 of a || b || zeros; all zeros from 128 on."""
    n = len(a)
    s = np.asarray(amount).astype(np.uint32).astype(np.int64)
    cat = np.concatenate([a, b, np.zeros((n, 64), np.uint8)], 1)
    out = np.take_along_axis(cat, np.minimum(s, 128)[:, None] + np.arange(64), 1)
    return np.where(s[:, None] < 128, out, 0).astype(np.uint8)


def shift_align(a: np.ndarray, b: np.ndarray, step: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """``vshift.align``: with step % 8 in 1 .. 4 and amount < 64, bytes 0 .. 63 - amount of (a shifted down by 2 << step % 8
    bytes, zeros entering at the top), then the first ``amount`` bytes of b; otherwise ``shift(a, b, amount)``."""
    t = np.asarray(step).astype(np.int64) & 7
    s = np.asarray(amount).astype(np.uint32).astype(np.int64)
    aligned = (t >= 1) & (t <= 4) & (s < 64)
    drop = np.where(aligned, 2 << np.minimum(t, 4), 0)
    x = shift(a, np.zeros_like(a), drop)
    lane = np.arange(64)
    cat = np.concatenate([x, b], 1)
    joined = np.take_along_axis(cat, np.where(lane < 64 - s[:, None], lane, lane + np.minimum(s, 64)[:, None]) % 128, 1)
    return np.where(aligned[:, None], joined, shift(a, b, s))


# --- vshuffle -------------------------------------------------------------------------------------------------------------

@op("VSHUFFLE_vec_shuffle_x", "VSHUFFLE_vec_shuffle_bm")
def vshuffle(m, i):
    m[i.dst] = shuffle(m.get(i.s1), m.get(i.s2), m.get(i.mod))


@op("VSHUFFLE_vec_shuffle_ex")
def vshuffle_ex(m, i):
    mode = m.get(i.mod).astype(np.int64)
    a, b = m.get(i.s1), m.get(i.s2)  # [n, 72]: the mantissas, then the 8 exponents
    x = shuffle(a[:, :64], b[:, :64], mode)
    e = np.take_along_axis(np.concatenate([a[:, 64:], b[:, 64:]], 1), EXPONENTS[_exponent_row(mode)], 1)
    m[i.dst] = np.concatenate([x, e], 1)


def _scalar_bytes(m, reg: str, width: int) -> np.ndarray:
    """uint8 [n, width]: the low ``width`` bytes of a scalar register (8: a register pair, its even register low)."""
    return m.get(reg, "u1").reshape(m.n, -1)[:, :width]


def _mode_setup(case, s, rng) -> None:
    """Half of the tests: a mode 0 .. 63 alone in the mode register (the other half: 32 random bits)."""
    n = len(s)
    r = str(case.ops["mod"])
    put(s, r, np.where(rng.random(n) < 0.5, rng.integers(0, 64, n), rng.integers(0, 1 << 32, n)).astype(np.uint32))


setup("VSHUFFLE_vec_shuffle_x", "VSHUFFLE_vec_shuffle_bm")(_mode_setup)


@setup("VSHUFFLE_vec_shuffle_ex")
def _ex_mode_setup(case, s, rng) -> None:
    """Three quarters of the tests: bits 15 .. 8 from 0 .. 15, with any mode and any bits above and between."""
    n = len(s)
    low = rng.integers(0, 256, n)
    high = rng.integers(0, 1 << 16, n) * (rng.random(n) < 0.5)
    mode = low | rng.integers(0, 16, n) << 8 | high << 16
    put(s, str(case.ops["mod"]), np.where(rng.random(n) < 0.75, mode, rng.integers(0, 1 << 32, n)).astype(np.uint32))


@op(*(f"VBCSTSHFL_{w}_vec_broadcast_shuffle_{d}" for w in (8, 16, 32, 64) for d in ("x", "bm")))
def vbcstshfl(m, i):
    width = int(i.name.split("_")[1]) // 8
    v = np.tile(_scalar_bytes(m, i.src, width), (1, 64 // width))
    m[i.dst] = shuffle(v, np.zeros_like(v), m.get(i.mod))


setup(*(f"VBCSTSHFL_{w}_vec_broadcast_shuffle_{d}" for w in (8, 16, 32, 64) for d in ("x", "bm")))(_mode_setup)


# --- broadcast, extract, insert -------------------------------------------------------------------------------------------

@op("VBCST_8", "VBCST_16", "VBCST_32", "VBCST_64")
def vbcst(m, i):
    width = int(i.name.split("_")[1]) // 8
    m[i.dst] = np.tile(_scalar_bytes(m, i.src, width), (1, 64 // width))


def _element(m, reg: str, index: np.ndarray, width: int) -> np.ndarray:
    """uint8 [n, width]: element ``index`` (mod the number of elements) of a vector register."""
    at = (np.asarray(index).astype(np.int64) % (64 // width))[:, None] * width + np.arange(width)
    return np.take_along_axis(m.get(reg), at, 1)


def _index(m, i) -> np.ndarray:
    """The element index [n]: an immediate or a register (unsigned)."""
    return np.full(m.n, i.idx) if isinstance(i.idx, int) else m.get(i.idx).astype(np.int64)


EXTBCST = [f"VEXTBCST_{w}_vec_extract_broadcast_{k}" for w in (8, 16, 32, 64, 128) for k in ("imm", "r")]
EXTBCSTSHFL = [f"VEXTBCSTSHFL_{w}" for w in (16, 32, 64, 128)]


@op(*EXTBCST)
def vextbcst(m, i):
    width = int(i.name.split("_")[1]) // 8
    m[i.dst] = np.tile(_element(m, i.s1, _index(m, i), width), (1, 64 // width))


@op(*EXTBCSTSHFL)
def vextbcstshfl(m, i):
    width = int(i.name.split("_")[1]) // 8
    v = np.tile(_element(m, i.s1, _index(m, i), width), (1, 64 // width))
    m[i.dst] = shuffle(v, np.zeros_like(v), m.get(i.mod))


setup(*EXTBCSTSHFL)(_mode_setup)


@op(*(f"VEXTRACT_{w}_vec_extract_{k}_vaddSign{s}" for w in (8, 16, 32, 64) for k in ("imm", "r") for s in (0, 1)))
def vextract(m, i):
    width = int(i.name.split("_")[1]) // 8
    v = _element(m, i.s1, _index(m, i), width)
    if width == 8:
        m[i.dst] = v
        return
    signed = m.get(f"vaddSign{i.name[-1]}") != 0
    fill = np.where(signed & (v[:, -1] >= 128), 255, 0).astype(np.uint8)
    m[i.dst] = np.concatenate([v, np.repeat(fill[:, None], 4 - width, 1)], 1).view(np.uint32)[:, 0] if width < 4 else v.view(np.uint32)[:, 0]


@op(*(f"VINSERT_{w}_{k}" for w in (8, 16, 32, 64) for k in ("mIdxImm0", "mR29_insert")))
def vinsert(m, i):
    width = int(i.name.split("_")[1]) // 8
    index = m.get(i.idx).astype(np.int64) if i.name.endswith("insert") else np.zeros(m.n, np.int64)
    at = (index % (64 // width))[:, None] * width + np.arange(width)
    out = m.get(i.s1)
    np.put_along_axis(out, at, _scalar_bytes(m, i.src, width), 1)
    m[i.dst] = out


# --- shifts and push ------------------------------------------------------------------------------------------------------

@op("VPUSH_lo_8", "VPUSH_lo_16", "VPUSH_lo_32", "VPUSH_lo_64")
def vpush_lo(m, i):
    width = int(i.name.split("_")[2]) // 8
    m[i.d] = np.concatenate([_scalar_bytes(m, i.s1, width), m.get(i.s2)[:, :64 - width]], 1)


@op("VPUSH_hi_8", "VPUSH_hi_16", "VPUSH_hi_32", "VPUSH_hi_64")
def vpush_hi(m, i):
    width = int(i.name.split("_")[2]) // 8
    m[i.d] = np.concatenate([m.get(i.s1)[:, width:], _scalar_bytes(m, i.s2, width)], 1)


@op("VSHIFT")
def vshift(m, i):
    m[i.d] = shift(m.get(i.s1), m.get(i.s2), m.get(i.shift))


@op("VSHIFT_ALIGN")
def vshift_align(m, i):
    m[i.d] = shift_align(m.get(i.s1), m.get(i.s2), m.get(i.pre), m.get(i.shift))


@setup("VSHIFT", "VSHIFT_ALIGN")
def _shift_setup(case, s, rng) -> None:
    """Most tests: an amount around the ranges that differ."""
    n = len(s)
    r = str(case.ops["shift"])
    near = np.where(rng.random(n) < 0.7, rng.integers(0, 140, n), rng.integers(0, 1 << 32, n))
    put(s, r, np.where(rng.random(n) < 0.9, near, 64 * rng.integers(0, 4, n) - rng.integers(0, 2, n)).astype(np.uint32))


# --- select, move ---------------------------------------------------------------------------------------------------------

@op("VSEL_8", "VSEL_16", "VSEL_32")
def vsel(m, i):
    width = int(i.name.split("_")[1]) // 8
    n = 64 // width
    mask = m.get(i.sel, "u1").reshape(m.n, -1)
    bits = np.unpackbits(mask, axis=1, bitorder="little")[:, :n]
    m[i.d] = np.where(np.repeat(bits, width, 1) != 0, m.get(i.s2), m.get(i.s1))


@op("VMOV_alu_mv_mv_cm", "VMOV_alu_mv_mv_ex", "VMOV_alu_mv_mv_q", "VMOV_alu_mv_mv_qex", "VMOV_alu_mv_mv_qx", "VMOV_alu_mv_mv_w",
    "VMOV_alu_mv_mv_x")
def vmov(m, i):
    m[i.dst] = m.get(i.src)


@op("VMOV_alu_mv_mv_w_to_q")
def vmov_w_to_q(m, i):
    m[i.dst] = m.get(i.src)[:, :16]


@op("VMOV_alu_mv_mv_q_to_w")
def vmov_q_to_w(m, i):
    m[i.dst] = np.concatenate([m.get(i.src), np.zeros((m.n, 16), np.uint8)], 1)
