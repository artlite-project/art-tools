"""A barrier of all cores in one instruction, ``done``: every core broadcasts its ACTIVE level on one broadcast channel, and both edges of that channel
(Edge_Detection) are its Enable_Events event. The level is up while any core is active; the last core to stop takes it down, and all go on."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from ...npu.rig import CORES, DM, Rig, Write
from ...sim.tile import barrier_wake
from ..accesses import events
from ..code import NOP, Code, I, b, movxm
from ..report import Report, part
from ..scope import scope

C, T = events("core"), events("memtile")
CHANNEL = 5  # the broadcast channel of the barrier
SYNC = 9  # the channel on which the memtile of column 0 resets all timers at once
BARRIERS = 64
STARTED = 0x600D
ENABLE_EVENTS, TIMER_CONTROL, EVENT_BROADCAST, EDGE_DETECTION = 0x32008, 0x34000, 0x34010, 0x34408
MEMTILE_GENERATE, MEMTILE_BROADCAST = 0x94008, 0x94010
SET: list[Write] = [(-1, EVENT_BROADCAST + 4 * CHANNEL, C["ACTIVE"]), (-1, EDGE_DETECTION, C[f"BROADCAST_{CHANNEL}"] | 3 << 9),  # (rising and falling)
                  (-1, ENABLE_EVENTS, C["EDGE_DETECTION_EVENT_0"])]
OFF: list[Write] = [(-1, EVENT_BROADCAST + 4 * CHANNEL, 0), (-1, EDGE_DETECTION, 0), (-1, ENABLE_EVENTS, 0)]


def _delay(c: Code, passes: int) -> None:
    """A loop of ``passes`` passes of 7 cycles."""
    c.add(movxm("r2", passes), NOP)
    c.at((c.pc + 15) & ~15)
    top = c.pc
    c.add(b(I("ADD_add_r_ri", d0="r2", s0="r2", imm=-1)), b(I("JNZ", s0="r2", i=top)), *[NOP] * 5)


def _start(c: Code, cycles: int) -> None:
    """Loop registers off, p1 at data memory, and a wait that the cores need because they are enabled one after the other."""
    c.add(movxm("lc", 0), movxm("le", 0xFFFFF), movxm("ls", 0), movxm("p1", DM), *[NOP] * 6)
    _delay(c, cycles // 7)


def _end(c: Code) -> bytes:
    """Stays active: no more edges."""
    c.at((c.pc + 15) & ~15)
    c.add(b(I("J_lng", i=c.pc)), *[NOP] * 5)
    return c.build()


def _worker(work: np.ndarray, start: int) -> bytes:
    """``BARRIERS`` times: a delay of its own, ``done`` between two reads of the cycle counter, the two stored. Then the mark."""
    st = lambda reg: b(I("ST_dms_sts_pstm_nrm_imm", src=reg, ptr="p1", imm=4))
    cntr = lambda d: b(I("MOV_alu_mv_mv_mv_cntr2l", dst=d))
    c = Code(0)
    _start(c, start)
    for passes in work:
        _delay(c, int(passes))
        c.add(cntr("l5"), b(I("DONE")), *[NOP] * 6, cntr("l6"), *[NOP] * 3, st("r10"), st("r12"))
    c.add(*[NOP] * 8, movxm("r9", STARTED), NOP, st("r9"), *[NOP] * 2000)
    return _end(c)


@part
def barrier(r: Report) -> None:
    """32 cores with random work stop with done and all go on 9 to 28 cycles after the last one stopped, the farthest one within 47, each in a cycle that
    follows from when the others stopped and how far they are away."""
    # The cores' timers are reset together: a broadcast of the memtile of column 0, which reaches core (c, r) after 2 (r - 1) + 4 c cycles more than a
    # constant. The time of a core is its timer plus that. From the timer read before a done to the one behind it are 3 cycles more than from done to wake.
    work_ranges = r.pick([(15, 120), (3, 10), (15, 30), (3, 120), (60, 61), (15, 120), (3, 40)], [(15, 120), (3, 10)])
    where = np.array(CORES)
    offset = 2 * (where[:, 1] - 1) + 4 * where[:, 0]
    setup: list[Write] = [*SET, ((0, 1), MEMTILE_BROADCAST + 4 * SYNC, T["USER_EVENT_0"])]
    late: list[Write] = [(-1, TIMER_CONTROL, C[f"BROADCAST_{SYNC}"] << 8), ((0, 1), MEMTILE_GENERATE, T["USER_EVENT_0"])]  # (reset_event)
    after: list[Write] = [*OFF, (-1, TIMER_CONTROL, 0), ((0, 1), MEMTILE_BROADCAST + 4 * SYNC, 0)]
    out_len = 8 * BARRIERS + 4
    n = len(CORES)
    for run, (low, high) in enumerate(work_ranges):
        work = r.rng("barrier", run).integers(low, high, (n, BARRIERS))
        with Rig() as rig:
            o = rig.run([_worker(w, 30000) for w in work], np.zeros((n, out_len), np.uint8), out_len=out_len, cycles=1 << 17, setup=setup, late=late,
                        after=after).view(np.uint32)
        name = f"run {run}, work of {7 * low} to {7 * (high - 1)} cycles"
        if not r.equal(f"{name}: cores that passed all barriers", int((o[:, 2 * BARRIERS] == STARTED).sum()), n):
            continue
        t = o[:, :2 * BARRIERS].reshape(n, BARRIERS, 2).astype(np.int64) + offset[:, None, None]
        stop, wake = t[..., 0], t[..., 1]
        first, last = wake.min(0) - stop.max(0), wake.max(0) - stop.max(0)
        r.arrays(f"{name}: the first core goes on 9 to 28 cycles after the last stop", (first >= 9) & (first <= 28), np.ones(BARRIERS, bool),
                 lambda k, first=first: f"barrier {k}, {first[k]} cycles")
        r.arrays(f"{name}: the last core goes on at most 47 cycles after the last stop", last <= 47, np.ones(BARRIERS, bool), lambda k, last=last: f"barrier {k}, {last[k]} cycles")
        want = np.array([[w[core] for core in CORES] for w in (barrier_wake(dict(zip(CORES, stop[:, j].tolist(), strict=True))) for j in range(BARRIERS))]).T + 3
        r.arrays(f"{name}: the cycle in which each core goes on", wake.ravel(), want.ravel(), lambda k: f"core {CORES[k // BARRIERS]}, barrier {k % BARRIERS}")
        r.note(f"{name}: first {first.min()} to {first.max()}, farthest up to {last.max()} cycles")


def _bound_program(gap: int) -> bytes:
    c = Code(0)
    _start(c, 16000)
    for _ in range(200):
        c.add(b(I("DONE")), *[NOP] * gap)
    c.add(*[NOP] * 8, movxm("r9", STARTED), NOP, b(I("ST_dms_sts_pstm_nrm_imm", src="r9", ptr="p1", imm=4)), *[NOP] * 20)
    return _end(c)


@part
def shortest_work(r: Report) -> None:
    """The barrier needs 7 bundles from one done to the next: with fewer the rising edge behind the falling one ends the next wait of some core."""
    # A core that wakes too early is a barrier ahead at the end and then stays active: the others never finish.
    gaps = r.pick([4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20], [6, 7])
    runs = r.pick(5, 2)
    ended: dict[int, list[int]] = {}
    with Rig() as rig:
        for gap in gaps:
            program = _bound_program(gap)
            ended[gap] = [int((rig.run([program] * len(CORES), np.zeros((len(CORES), 4), np.uint8), out_len=4, setup=SET, after=OFF,
                                       cycles=1 << 17).view(np.uint32)[:, 0] == STARTED).sum()) for _ in range(runs)]
    for gap, counts in ended.items():
        what = f"{gap} bundles from a done to the next, {runs} runs of 200 barriers"
        r.note(f"{what}: cores that finished {counts}")
        if gap < 7:
            r.equal(f"{what}: runs in which not all 32 cores finish", sum(c < len(CORES) for c in counts), runs)
        else:
            r.equal(f"{what}: cores that finish, by run", counts, [len(CORES)] * runs)


def _spans(cycles: list[int]) -> list[tuple[int, int]]:
    """The runs of a level: the first and the last cycle of each."""
    out: list[tuple[int, int]] = []
    for v in cycles:
        if out and v == out[-1][1] + 1:
            out[-1] = out[-1][0], v
        else:
            out.append((v, v))
    return out


@part
def edges(r: Report) -> None:
    """A stopped core is woken by the falling edge of the barrier's level, the last core by the rising one: a module does not see its own broadcast."""
    names = ["DISABLED", f"BROADCAST_{CHANNEL}", "EDGE_DETECTION_EVENT_0", "INSTR_EVENT_0", "ACTIVE"]
    n = 4
    # core k (column 0) does less than core k - 1, by more than the cores start apart: core 0 stops last
    bodies = [[*[NOP] * (3000 - 800 * k), b(I("EVENT_event0")), b(I("DONE")), *[NOP] * 60] for k in range(n)]
    with Rig() as rig:
        out = scope(rig, bodies, core_events=[C[x] for x in names], mem_events=[events("memory")[f"BROADCAST_{CHANNEL}"]], setup=SET, after=OFF)
    for k, run in enumerate(out):
        what = f"core {CORES[k]}" + (" (the last to stop)" if k == 0 else "")
        t = run["core"].get(3, [0])[0]  # cycle 0: the event before the done
        seen = {name: [v - t for v in run["core"].get(i, [])] for i, name in enumerate(names)}
        memory = [v - t for v in run["mem"].get(0, [])]
        disabled = [s for s in _spans(seen["DISABLED"]) if s[0] >= 0][:1]
        level, mem_level = _spans(seen[names[1]]), _spans(memory)
        # the first time the level is down at or behind cycle 0: from the first low cycle to the first high one
        down = [(a[1] + 1, z[0]) for a, z in pairwise(level) if z[0] >= 0][:1]
        mem_down = [(a[1] + 1, z[0]) for a, z in pairwise(mem_level) if z[0] >= 0][:1]
        if not r.equal(f"{what}: it stops and the level falls and rises", (len(disabled), len(down), len(mem_down)), (1, 1, 1)):
            continue
        (start, end), (low, high), (mem_low, _) = disabled[0], down[0], mem_down[0]
        r.equal(f"{what}: it is disabled from 4 cycles behind the event before done", start, 4)
        r.equal(f"{what}: the edges of the level raise the event a cycle later", [v for v in seen["EDGE_DETECTION_EVENT_0"] if low <= v <= high + 3], [low + 1, high + 1])
        if k:
            r.equal(f"{what}: it is disabled up to the falling edge's event", end, low + 1)
        else:
            r.equal(f"{what}: it sees the level down before it stops", low < 0, True)
            r.equal(f"{what}: it is disabled up to the rising edge's event", end, high + 1)
        r.equal(f"{what}: it is active again in the next cycle", end + 1 in seen["ACTIVE"], True)
        r.equal(f"{what}: its memory module, which sees the core's own level, sees it down only behind the done", mem_low > 0, True)
