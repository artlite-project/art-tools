"""A core that stops itself and is started again by an event: ``done`` with Enable_Events, the halt bit of Debug_Control0 and a halt event of
Debug_Control1 with its resume event. The waking event is the core's own performance counter."""

from __future__ import annotations

import numpy as np

from ...isa import I
from ...npu.rig import DM, Rig, Write
from ..accesses import TM
from ..code import COUNTER, NOP, b, movxm
from ..report import Report, part
from ..scope import C, scope

ENABLE_EVENTS, DEBUG0, DEBUG1 = 0x32008, 0x32010, 0x32014
PERF_CONTROL, PERF_COUNTER, PERF_EVENT = 0x31500, 0x31520, 0x31580  # counter 0: what it counts, its value, the value at which it raises PERF_CNT_0
BEHIND = 6  # bundles behind the stopping one that are watched
RESULTS, KEPT = 0xBE00, 8
# (how the core stops, the bundles behind the stopping one that run before the core stands, those whose read of the counter is made by then, and
# the cycles from the event to the next bundle)
CASES = (("nothing stops it", 6, 6, 0), ("done", 2, 4, 1), ("the halt bit", 2, 2, 2), ("a halt event", 1, 1, 2))


def _body(case: str) -> list[bytes]:
    """The counter before the stopping bundle and in each bundle behind it: l0 is r0, l1 is r2 and so on."""
    cntr = lambda d: b(I(COUNTER, dst=d))
    stop = {"nothing stops it": NOP, "done": b(I("DONE")), "the halt bit": b(I("ST_TM_idx_imm", src="r28", ptr="p3", imm=0)), "a halt event": b(I("EVENT_event0"))}[case]
    arm = b(I("ST_TM_idx_imm", src="r29", ptr="p2", imm=0))
    stored = [f"r{2 * i}" for i in range(BEHIND + 1)] + [f"r{16 + i}" for i in range(KEPT)]
    return [arm, *[NOP] * 6, cntr("l6"), stop, *[cntr(f"l{i}") for i in range(BEHIND)], *[NOP] * 12,
            *[b(I("ST_dms_sts_pstm_nrm_imm", src=r, ptr="p1", imm=4)) for r in stored], *[NOP] * 8]


@part
def stop_and_go(r: Report) -> None:
    """done and the halts stop a core 1 or 2 bundles later; an event starts it again, 1 cycle after it (done) or 2 (halt), and its registers stay."""
    n = r.pick(32, 8)
    rng = r.rng()
    cases = [CASES[k % len(CASES)] for k in range(n)]
    kept = rng.integers(0, 1 << 32, (n, KEPT), dtype=np.uint64)
    after_cycles = rng.integers(100, 600, n)
    before, setup = [], []
    for k, (case, *_) in enumerate(cases):
        before.append([movxm("p1", DM + RESULTS), movxm("p2", TM + PERF_CONTROL), movxm("p3", TM + DEBUG0), movxm("r29", 1), movxm("r28", 1),
                       *[movxm(f"r{16 + i}", int(v)) for i, v in enumerate(kept[k])]])
        event = C["PERF_CNT_0"]
        setup += [(k, PERF_COUNTER, 0), (k, PERF_EVENT, int(after_cycles[k])), (k, PERF_CONTROL, 0)]
        if case == "done":
            setup.append((k, ENABLE_EVENTS, event))
        elif case != "nothing stops it":
            setup.append((k, DEBUG1, event | (C["INSTR_EVENT_0"] << 16 if case == "a halt event" else 0)))
    after: list[Write] = [(-1, ENABLE_EVENTS, 0), (-1, DEBUG1, 0), (-1, DEBUG0, 0), (-1, PERF_CONTROL, 0), (-1, PERF_EVENT, 0xFFFFFFFF)]
    names = ["PERF_CNT_0", "DISABLED", "DEBUG_HALTED"]
    with Rig() as rig:
        out = scope(rig, [_body(case) for case, *_ in cases], core_events=[C[e] for e in names], mem_events=[], before=before, setup=setup, after=after)
    cycles, expected, stopped, wanted, state = [], [], [], [], []
    for (case, ran, read, delay), x in zip(cases, out, strict=True):
        words = x["dm"][RESULTS:RESULTS + 4 * (BEHIND + 1 + KEPT)].view(np.uint32).astype(np.int64)
        state.append(words[BEHIND + 1:])
        stop = int(words[6]) + 1  # (the cycle of the stopping bundle; l6 is r12)
        cycles.append([int(words[i]) - stop for i in range(BEHIND)])
        event = x["core"].get(0, [0])[0] - stop
        expected.append([i + 1 if i < read else event + delay + i - ran for i in range(BEHIND)])
        seen = [sorted(t - stop for t in x["core"].get(slot, [])) for slot in (1, 2)]
        stopped.append([[len(s), s[0] if s else 0, s[-1] if s else 0] for s in seen])
        span = [0, 0, 0] if case == "nothing stops it" else [event + delay - ran - 1, ran + 1, event + delay - 1]
        wanted.append([span if case == "done" else [0, 0, 0], span if case in ("the halt bit", "a halt event") else [0, 0, 0]])
    where = lambda k: f"core {k}, {cases[k][0]}, the event {after_cycles[k]} counts after the core arms it"
    r.arrays(f"the cycles of the {BEHIND} bundles behind the stopping one, from its own cycle", np.array(cycles), np.array(expected), where)
    r.arrays("DISABLED and DEBUG_HALTED: how many cycles, the first and the last", np.array(stopped), np.array(wanted), where)
    r.arrays("registers set before the stop, read after it", np.array(state, np.uint32), kept.astype(np.uint32), where)
