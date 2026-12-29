"""Which instructions disturb each other at which distance: the measured conflicts of the documentation (``hazards.json``), for tests that have to stay clear of them."""

from __future__ import annotations

import functools
import re

from .. import isa
from ..isa.data import load

LONGEST = 8  # cycles; no conflict reaches further
_LIKE = {"VCONV_bfp16ebs16_last": "VCONV_bfp16ebs16_ebs8", **{f"VMOV_alu_mv_mv_bus{k}": "VMOV_alu_mv_mv_x" for k in range(3)}}  # (forms that read what an earlier one left: the same ports)
_PART = re.compile(r"ST_(2D_|3D_)?s(8|16)")


@functools.lru_cache(None)
def measured() -> dict[tuple[str, str], frozenset[int]]:
    """(first, second) -> distances at which one of the two results is wrong, for some of the registers their operands allow."""
    out: dict[tuple[str, str], set[int]] = {}
    for first, v in load("hazards").items():
        for h in v["then"]:
            for second in h["with"]:
                out.setdefault((first, second.split(" (")[0]), set()).add(h["distance"])
    return {k: frozenset(v) for k, v in out.items()}


@functools.lru_cache(None)
def fits(first: str, second: str) -> bool:
    """Whether a bundle has room for both: two slots that some format holds."""
    slots = {isa.INS[first]["slot"], isa.INS[second]["slot"]}
    return len(slots) == 2 and any(slots <= set(f["slots"]) for f in isa.FORMATS.values())


def conflict(first: str, second: str, distance: int) -> bool:
    """Whether ``second``, issued ``distance`` cycles after ``first`` (0: in its bundle), disturbs it or is disturbed, on registers and memory of their own."""
    a, b = (_LIKE.get(n, n) for n in (first, second))
    if (gather := [n.startswith("VLDB_4x") for n in (a, b)]) != [False, False]:  # (it also uses the lda slot's memory port and, like a store, a port of the q registers)
        other = isa.INS[b if gather[0] else a]
        return not all(gather) and ((distance == 0 and "[" in other["asm"] and (other["slot"] == "lda" or "_sts_q" in (b if gather[0] else a)))
                                    or (bool(_PART.match(a)) and distance < LONGEST))
    return distance in measured().get((a, b), ()) or (distance == 0 and 0 in measured().get((b, a), ()))
