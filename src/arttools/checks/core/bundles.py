"""What a bundle's length costs."""

from __future__ import annotations

import numpy as np

from ... import isa
from ...npu.rig import DM, Rig
from ..code import COUNTER, STORE, I
from ..report import Report, part

BUNDLES = 400


def program(sizes: np.ndarray) -> bytes:
    """Reads the cycle counter before and after bundles of ``sizes`` bytes."""
    read = lambda reg: isa.bundle([I(COUNTER, dst=reg)], 32)
    body = b"".join(isa.bundle([], 8 * int(s)) if s > 2 else isa.program([1], pad=False) for s in sizes)
    code = isa.program([I("MOVXM", dst="p0", i=DM), 8], pad=False) + read("l0") + body + read("l1")
    return isa.program([code, 8, I(STORE, src="r0", ptr="p0", imm=4), I(STORE, src="r2", ptr="p0", imm=4), 8, I("DONE"), 4])


@part
def lengths(r: Report) -> None:
    """Straight code runs one bundle a cycle, whatever the lengths of the bundles: 2 to 16 bytes, alone, mixed, short ones before long ones."""
    rng = r.rng()
    cases = {f"{s} bytes": np.full(BUNDLES, s) for s in range(2, 17, 2)}
    cases |= {f"random lengths {k}": rng.choice(range(2, 17, 2), BUNDLES) for k in range(16)}
    cases |= {"2, then 16 bytes": np.repeat([2, 16], BUNDLES // 2), "16, then 2 bytes": np.repeat([16, 2], BUNDLES // 2)}
    cases |= {f"2 and 16 bytes in turn, {k} of each": np.resize([2] * k + [16] * k, BUNDLES) for k in (1, 3, 7, 8, 20, 50)}
    programs = [program(s) for s in cases.values()]
    size = max(map(len, programs))
    with Rig() as rig:
        out = rig.run([p.ljust(size, b"\0") for p in programs], None, out_len=64, cycles=1 << 11).view(np.uint32)
    names = list(cases)
    r.arrays("cycles of 400 bundles", out[:, 1].astype(np.int64) - out[:, 0] - 1, np.full(len(names), BUNDLES), lambda k: names[k])
