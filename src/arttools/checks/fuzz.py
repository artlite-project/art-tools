"""Register values that reach an instruction's corners: every register of every test draws a kind of its own."""

from __future__ import annotations

import numpy as np

from ..isa.state import MEM, OFF, SCALARS, SPECIALS, V512

BF16 = np.array([0, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFFFF, 0x7FFF, 1, 0x8001, 0x7F, 0x807F, 0x80, 0x8080, 0x3F80, 0xBF80, 0x3F81, 0x3F7F,
                 0x7F7F, 0xFF7F, 0x4000, 0x3F00, 0x4B00, 0x4F00, 0xCF00, 0x3FC0, 0x4020], np.uint16)
FP32 = np.array([0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001, 0xFFFFFFFF, 1, 0x80000001, 0x7FFFFF, 0x807FFFFF, 0x800000,
                 0x80800000, 0x3F800000, 0xBF800000, 0x3F800001, 0x3F7FFFFF, 0x7F7FFFFF, 0xFF7FFFFF, 0x40000000, 0x3F000000, 0x4B000000, 0x4B7FFFFF,
                 0x4F000000, 0xCF000000, 0x4EFFFFFF, 0x3F808000, 0x3F818000, 0x3F807FFF, 0x3F808001, 0x7F7F8000, 0x7F7F7FFF], np.uint32)


def values(rng: np.random.Generator, kind: str, n: int, nbytes: int) -> np.ndarray:
    """uint8 [n, nbytes] of a kind."""
    def ints(w: int) -> np.ndarray:
        k = nbytes // w
        t = {1: np.int8, 2: np.int16, 4: np.int32, 8: np.int64}[w]
        lo, hi = np.iinfo(t).min, np.iinfo(t).max
        edge = np.array([0, 1, -1, 2, -2, lo, lo + 1, hi, hi - 1, lo // 2, hi // 2, hi // 2 + 1], t)
        a = edge[rng.integers(0, len(edge), (n, k))]
        b = rng.integers(lo, hi, (n, k), t, endpoint=True) >> rng.integers(0, 8 * w, (n, k)).astype(t)
        return np.where(rng.random((n, k)) < 0.4, a, b).astype(t).view(np.uint8)
    if kind == "bits":
        return rng.integers(0, 256, (n, nbytes), np.uint8)
    if kind in ("i8", "i16", "i32", "i64"):
        w = int(kind[1:]) // 8
        return ints(w) if nbytes >= w else ints(nbytes)
    if kind == "bf16":
        k = nbytes // 2
        a = BF16[rng.integers(0, len(BF16), (n, k))]
        c = rng.integers(100, 160, (n, 1))
        b = (rng.integers(0, 2, (n, k)) << 15 | np.clip(c + rng.integers(-6, 7, (n, k)), 1, 254) << 7 | rng.integers(0, 128, (n, k))).astype(np.uint16)
        return np.where(rng.random((n, k)) < rng.choice([0, 0.05, 0.5], (n, 1)), a, b).astype(np.uint16).view(np.uint8)
    if kind == "fp32":
        k = nbytes // 4
        a = FP32[rng.integers(0, len(FP32), (n, k))]
        c = rng.integers(90, 170, (n, 1))
        frac = rng.integers(0, 1 << 23, (n, k)) & -(1 << rng.integers(0, 23, (n, k)))
        b = (rng.integers(0, 2, (n, k)) << 31 | np.clip(c + rng.integers(-26, 27, (n, k)), 1, 254) << 23 | frac).astype(np.uint32)
        return np.where(rng.random((n, k)) < rng.choice([0, 0.05, 0.5], (n, 1)), a, b).astype(np.uint32).view(np.uint8)
    if kind == "zero":
        return np.zeros((n, nbytes), np.uint8)
    if kind == "ones":
        return np.full((n, nbytes), 255, np.uint8)
    raise ValueError(kind)


KINDS = ("bits", "i8", "i16", "i32", "i64", "bf16", "fp32", "zero", "ones")
P = np.array([0.22, 0.12, 0.14, 0.14, 0.08, 0.14, 0.12, 0.02, 0.02])


def fuzz(s: np.ndarray, rng: np.random.Generator, kinds: tuple[str, ...] | None = None, p: np.ndarray | None = None) -> np.ndarray:
    """Fills the memory window, the vector and the general registers (not the pointers' upper bits) and random valid
    control, status and shift registers."""
    if kinds is None:
        kinds, p = KINDS, P
    n = len(s)

    def fill(o: int, nb: int) -> None:
        which = rng.choice(len(kinds), n, p=p)
        for k, kd in enumerate(kinds):
            m = which == k
            if m.any():
                s[m, o:o + nb] = values(rng, kd, int(m.sum()), nb)
    for r in V512:
        fill(*OFF[r])
    for o in range(0, MEM, 64):
        fill(o, 64)
    for k in range(4):
        fill(*OFF[f"q{k}"])
    for r in SCALARS:
        fill(*OFF[r])
        if r[0] in "pm" or r[:2] in ("dn", "dj", "dc"):
            v = s[:, OFF[r][0]:OFF[r][0] + 4].copy().view(np.int32)
            v = v << 12 >> 12 if r[0] == "m" or r[:2] == "dj" else v & 0xFFFFF
            s[:, OFF[r][0]:OFF[r][0] + 4] = v.view(np.uint8)
    from ..sim.machine import STORAGE
    for r in SPECIALS:
        if r in STORAGE and r not in ("lr", "ls", "le"):  # (a random le could trigger a loop in the test's code)
            v = rng.integers(0, 1 << STORAGE[r][0], n)
            if r[0] == "s" and r[1:].isdigit():
                v = np.where(rng.random(n) < 0.6, rng.integers(0, 20, n), v)
            if r.startswith("sr") and "Sign" not in r:
                v = np.where(rng.random(n) < 0.7, 0, v)
            s[:, OFF[r][0]:OFF[r][0] + 4] = v.astype(np.uint32)[:, None].view(np.uint8)
    return s


__all__ = ["BF16", "FP32", "KINDS", "fuzz", "values"]
