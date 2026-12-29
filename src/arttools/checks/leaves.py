"""The registers of a state in their smallest parts, for tests that change or time one of them."""

from __future__ import annotations

import numpy as np

from ..isa.state import CR, MEM, OFF, SCALARS, SPECIALS, SR, V512, blank, pieces, randomize

LEAVES = [*(f"w{h}{i}" for i in range(12) for h in "lh"), *V512[12:], *(f"q{h}{i}" for i in range(4) for h in "lh"), *SCALARS,
          *SPECIALS[:-3]]  # (the halves of x and q: some instructions write one; not lc, ls, le)
BITS = {**dict.fromkeys(("s0", "s1", "s2", "s3"), 6), **dict.fromkeys(CR + SR, 1), "crSat": 2, "srSS0": 2, "crRnd": 4,
        **dict.fromkeys(("crFPMask", "crF2IMask", "crF2FMask", "crF2BMask", "srFPFlags", "srF2IFlags", "srF2FFlags", "srF2BFlags"), 5),
        **dict.fromkeys(("crFPNlfMask", "crFPCnvFx2FlMask", "crFPCnvFl2FxMask", "srFPNlf", "srFPCnvFx2Fl", "srFPCnvFl2Fx"), 8)}  # the special registers' widths
_START = np.array([OFF[r][0] for r in LEAVES])
_END = _START + np.array([OFF[r][1] for r in LEAVES])


def leaves_of(reg: str) -> set[str]:
    """The parts of a register; none for what a state does not hold (sp, the part-word store's register)."""
    if reg in ("sp", "pe2_ads", "CORE_ID"):
        return set()
    p = pieces(reg)
    return {r for r in LEAVES for o, n in p if OFF[r][0] < o + n and o < OFF[r][0] + OFF[r][1]}


def touched(different: np.ndarray) -> list[set[int]]:
    """Per test, from a mask of bytes [n, BLOCK]: the numbers of the leaves with a differing byte, -1 for the memory window."""
    total = np.concatenate([np.zeros((len(different), 1), np.int32), np.cumsum(different, 1, dtype=np.int32)], 1)
    d, m = total[:, _END] != total[:, _START], total[:, MEM] != 0
    return [set(np.flatnonzero(x).tolist()) | ({-1} if y else set()) for x, y in zip(d, m.tolist(), strict=True)]


def canonical(s: np.ndarray) -> None:
    """m and dj read back sign-extended from 20 bits: writes them that way into the states."""
    for r in SCALARS:
        if r[0] == "m" or r[:2] == "dj":
            o = OFF[r][0]
            v = np.ascontiguousarray(s[:, o:o + 4]).view(np.int32)
            s[:, o:o + 4] = (v << 12 >> 12).view(np.uint8)


def random_state(rng: np.random.Generator) -> np.ndarray:
    """[1, BLOCK]: a random state whose special registers have values of their width and whose address registers have 20 bits."""
    b = randomize(blank(1), rng)
    for q in SPECIALS[:-4]:
        b[0, OFF[q][0]] = rng.integers(0, 1 << BITS[q])
    for q in SCALARS:
        if q[0] in "pm" or q[:2] in ("dn", "dj", "dc"):
            b[0, OFF[q][0] + 2] &= 0xF
            b[0, OFF[q][0] + 3] = 0
    canonical(b)
    return b
