"""How far apart the cores start. The rig's transaction resets a core's timer and enables the core with two register writes, then the next core's. The firmware makes
them, and it runs on a clock of its own, so in cycles of the cores the distance depends on the ratio of the two clocks, which the power mode sets. Checks that let several
cores meet measure it first."""

from __future__ import annotations

import time

import numpy as np

from ..isa import I
from ..npu.rig import CORES, DM, Rig
from .code import COUNTER, END, STORE, assemble, movx

LOCK, LATE = 3, 3000  # the lock of the measurement; cycles after which it is released (the one who waits for it has started by then)
RESUMES = 5  # cycles from the release to the bundle that waited


def pace() -> int:
    """Cycles between the starts of two cores that follow each other in the rig's transaction, and between the resets of their timers: about 200 to 250. A context of its own
    measures it: a core waits for a lock that the core four places after it releases, and both log their timers. (Now and then the firmware pauses for some thousand cycles
    between two writes: the median has none.)"""
    regs = [movx("p7", DM), movx("r25", 1), movx("r26", -1)]
    log = [I(COUNTER, dst="l0"), 2, I(STORE, ptr="p7", src="r0", imm=4), *END]
    waits = assemble([*regs, I("ACQ_mLockId_imm", id=48 + LOCK, s1="r26"), 3, *log])
    frees = assemble([*regs, LATE, (I("REL_mLockId_imm", id=16 + LOCK, s1="r25"), I(COUNTER, dst="l0")), 2, I(STORE, ptr="p7", src="r0", imm=4), *END])
    pairs = [(CORES.index((c, r)), CORES.index((c + 1, r))) for c, r in CORES if c % 2 == 0]
    programs = [waits] * 32
    for _, b in pairs:
        programs[b] = frees
    with Rig() as rig:
        t = rig.run(programs, np.zeros((32, 64), np.uint8), out_len=64, cycles=1 << 14).view(np.uint32)[:, 0].astype(np.int64)
    return round(float(np.median([t[a] - RESUMES - t[b] for a, b in pairs])) / 4)


def clock() -> int:
    """MHz of the array's clock, from the time that the host sees two dispatches of known length take. (The clock that a driver reports can be an average that follows slowly.)"""
    short, long = 1 << 22, 1 << 25  # cycles: 2 and 19 ms at 1.8 GHz
    idle = assemble(END)

    def seconds(rig: Rig, cycles: int) -> float:
        t = time.perf_counter()
        rig.run([idle], None, out_len=64, cycles=cycles)
        return time.perf_counter() - t
    with Rig() as rig:
        rig.run([idle], None, out_len=64, cycles=long)  # (awake by now)
        best = [min(seconds(rig, n) for _ in range(3)) for n in (short, long)]
    return round((long - short) / (best[1] - best[0]) / 1e6)
