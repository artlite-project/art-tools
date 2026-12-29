"""The integer conversion instructions: vsrs, vups, vpack, vunpack (the arithmetic is in ``integer_formats.py``)."""

from __future__ import annotations

import numpy as np

from .. import isa
from ..isa.state import put
from . import integer_formats
from .machine import op, setup

SRS = [n for n in isa.INS if n.startswith("VSRS_")]
UPS = [n for n in isa.INS if n.startswith("VUPS_")]
PACK = [n for n in isa.INS if n.startswith("VPACK_")]
UNPACK = [n for n in isa.INS if n.startswith("VUNPACK_")]


def _factor(name: str) -> int:
    return 2 if "_2x_" in name else 4


@op(*SRS)
def vsrs(m, i):
    r, over = integer_formats.srs_vec(m.get(i.src), factor=_factor(i.name), mode=m.get("crSRSMode"), shift=m.get(i.su), rnd=m.get("crRnd"),
                          sat=m.get("crSat"), signed=m.get("srsSign" + i.name[-1]))
    m[i.dst] = r
    m.sticky("srSRS_of", over)


@op(*UPS)
def vups(m, i):
    r, over = integer_formats.ups_vec(m.get(i.src), factor=_factor(i.name), mode=m.get("crUPSMode"), shift=m.get(i.su), sat=m.get("crSat"),
                          signed=m.get("upsSign" + i.name[-1]))
    m[i.dst] = r
    m.sticky("srUPS_of", over)


@op(*PACK)
def vpack(m, i):
    m[i.dst] = integer_formats.pack_vec(m.get(i.src), size=m.get("crPackSize"), sat=m.get("crSat"), signed=m.get("packSign" + i.name[-1]))


@op(*UNPACK)
def vunpack(m, i):
    m[i.dst] = integer_formats.unpack_vec(m.get(i.src), size=m.get("crUnpackSize"), signed=m.get("unpackSign" + i.name[-1]))


# --- test values: shifts that leave a result in range, accumulator lanes near the output's limits and near a tie ----------

def _shifts(states: np.ndarray, su: str, rng: np.random.Generator) -> np.ndarray:
    n = len(states)
    s = rng.integers(0, 64, n)
    s = np.where(rng.random(n) < 0.6, rng.integers(0, 20, n), s)
    put(states, su, s.astype(np.uint32))
    return s


def corner_acc(rng: np.random.Generator, shift: np.ndarray, factor: int, acc_bits: int, nlanes: int) -> np.ndarray:
    """Accumulator lanes [n, nlanes] whose value times 2**-shift is close to an integer or a half near the output's limits."""
    n = len(shift)
    bits = acc_bits // factor
    size = (n, nlanes)
    marks = np.array([0, 1, 2, 3, -1, -2, -3, (1 << bits - 1) - 1, 1 << bits - 1, -(1 << bits - 1), -(1 << bits - 1) + 1,
                      (1 << bits) - 1, 1 << bits, -(1 << bits)], np.int64)
    t = marks[rng.integers(0, len(marks), size)] + rng.integers(-2, 3, size)
    t = np.where(rng.random(size) < 0.3, rng.integers(-(1 << bits), 1 << bits, size), t)
    s = shift[:, None].astype(np.int64)
    one = np.int64(1) << s  # (wraps at 63, as the lanes themselves do)
    half = np.where(s > 0, np.int64(1) << np.maximum(s - 1, 0), 0)
    frac = np.stack([np.zeros(size, np.int64), np.ones(size, np.int64), np.broadcast_to(half, size), np.broadcast_to(half - 1, size),
                     np.broadcast_to(half + 1, size), np.broadcast_to(one - 1, size),
                     rng.integers(-(1 << 62), 1 << 62, size) & (one - 1)])
    pick = rng.integers(0, len(frac), size)
    v = (t << s) + np.take_along_axis(frac, pick[None], 0)[0]
    left = (t >> np.clip(64 - s, 1, 4)) + rng.integers(-2, 3, size)  # (s 60..63 shifts left)
    v = np.where(s >= 60, left, v)
    top = (1 << acc_bits - 1) - 1
    edge = np.array([0, top, top - 1, -top - 1, -top, top >> 1], np.int64)
    e = edge[rng.integers(0, len(edge), size)] - rng.integers(0, 2, size) * np.broadcast_to(half, size)
    v = np.where(rng.random(size) < 0.1, e, v)
    noise = rng.integers(-(1 << 63), (1 << 63) - 1, size) >> rng.integers(0, 64, size)
    return np.where(rng.random(size) < 0.1, noise, v)


@setup(*SRS)
def srs_states(c, s, rng):
    # half of the tests keep the fuzzer's values
    half = s[len(s) // 2:]
    su = str(c.ops["su"])
    shift = _shifts(half, su, rng)
    src = str(c.ops["src"])
    nbytes = {"b": 64, "c": 128, "d": 256}[src[0]]
    for acc_bits in (32, 64):
        which = rng.random(len(half)) < 0.5
        v = corner_acc(rng, shift[which], _factor(c.name), acc_bits, nbytes * 8 // acc_bits)
        part = half[which]
        put(part, src, integer_formats.to_bytes(v, acc_bits))
        put(part, "crSRSMode", np.full(len(part), acc_bits == 64, np.uint32))
        half[which] = part


@setup(*UPS)
def ups_states(c, s, rng):
    half = s[len(s) // 2:]
    _shifts(half, str(c.ops["su"]), rng)
