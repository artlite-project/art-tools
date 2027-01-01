"""``paddxm`` steps sp in the address unit of the lda slot: what it and an access of that slot in one bundle do to each other (the documentation,
``instructions/paddxm.md``), and that the other slots' accesses do not notice it."""

from __future__ import annotations

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import PER_CORE, blank, put, window
from ..cases import RUNNABLE
from ..code import MOVE
from ..fuzz import fuzz
from ..leaves import canonical
from ..report import Report, part
from ..sweep import Job, sweep

INS = isa.INS
SEEN, SAVED, HERE = "r23", "r22", "r21"  # sp after the bundle; the test's own sp; the sp of the bundle


def accesses(slot: str) -> list[str]:
    """The definitions of a slot with a memory operand or a pointer to step, those of sp included."""
    return [n for n in RUNNABLE if INS[n]["slot"] == slot and "[" in INS[n]["asm"] and not n.startswith("VLDB_4x")]


def _states(rng: np.random.Generator) -> np.ndarray:
    """Pointers, an sp and steps with which p | sp, the sums and what they address stay in the test's own block: its own sp is the block's end, and a pointer
    ORed with that lies in the next test's block."""
    s = fuzz(blank(PER_CORE), rng)
    w = window(np.arange(PER_CORE)).astype(np.int64)
    for i in range(8):
        put(s, f"p{i}", w + 256 + 4 * rng.integers(0, 64, PER_CORE))
        for c in ("m", "dj"):
            put(s, f"{c}{i}", (4 * rng.integers(-24, 24, PER_CORE) & 0xFFFFFFFF).astype(np.uint32))
        for c in ("dn", "dc"):
            put(s, f"{c}{i}", rng.integers(0, 3, PER_CORE).astype(np.uint32))
    put(s, HERE, w + 256 + 64 * rng.integers(0, 4, PER_CORE) + rng.integers(0, 64, PER_CORE) * (rng.random(PER_CORE) < 0.5))
    for r in ("r24", "r25"):  # (0: a fill or pop starts a stream, at the place in the line that its own pointer names)
        put(s, r, (rng.integers(0, 128, PER_CORE) * (rng.random(PER_CORE) < 0.6)).astype(np.uint32))
    put(s, "r26", (-rng.integers(0, 128, PER_CORE)).astype(np.int32).view(np.uint32))
    canonical(s)
    return s


def _jobs(name: str, rng: np.random.Generator) -> list[Job]:
    """The access beside both forms of ``paddxm``."""
    jobs = []
    for k in range(12):
        ops = isa.random_ops(name, rng)
        if "imm" in ops:
            low, high, step = isa.limits(next(o["class"] for o in INS[name]["operands"] if o["name"] == "imm"))
            ops["imm"] = max(low, min(high, step * int(rng.integers(-3, 3))))
        x = I("PADDXM_pstm_sp", mod=f"m{int(rng.integers(8))}") if k % 2 else I("PADDXM_pstm_sp_imm", imm=64 * int(rng.integers(-3, 3)))
        if {SEEN, SAVED, HERE, "sp", "lr", "lc", "ls", "le"} & {str(v) for v in ops.values()}:
            continue
        jobs.append(Job([I(MOVE, dst=SAVED, src="sp"), 1, I(MOVE, dst="sp", src=HERE), 3, [I(name, **ops), x], I(MOVE, dst=SEEN, src="sp"), 8, I(MOVE, dst="sp", src=SAVED)], _states(rng), f"{name} beside paddxm"))
    return jobs


@part
def one_address_unit(r: Report) -> None:
    """``paddxm`` beside an access of the lda slot with a pointer: both use p | sp, and if the access steps its pointer, p and sp get one sum. The FIFO of a fill or
    pop reads the pointer itself: a stream starts at p's place in the line of p | sp. Accesses through sp and those of the slots ldb and st stay as they are alone."""
    names = [n for slot in ("lda", "ldb", "st") for n in accesses(slot)]
    sweep(r, _jobs, names[r.seed % 4::4] if r.quick else names, group=8)
