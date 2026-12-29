"""The event broadcast network of the array, and what the trace units of a core tile show cycle by cycle: when events happen and when a lock request
reaches the lock unit."""

from __future__ import annotations

import numpy as np

from ... import isa
from ...npu.rig import CORES, DM, Rig, Write
from ..accesses import accesses, events
from ..code import NOP, I, b, movxm
from ..report import REGISTERS, Report, part
from ..scope import scope

C, M = events("core"), events("memory")
EVENT_GENERATE, EVENT_BROADCAST, EVENT_STATUS = 0x34008, 0x34010, 0x34200  # core module (and the shim's)
MEMORY_GENERATE, MEMORY_BROADCAST, MEMORY_STATUS = 0x14008, 0x14010, 0x14200
MEMTILE_GENERATE, MEMTILE_BROADCAST, MEMTILE_STATUS = 0x94008, 0x94010, 0x94200
PERFORMANCE_CONTROL0, PERFORMANCE_COUNTER0 = 0x31500, 0x31520
BROADCASTS = 16
SENDER = 9  # the core (2, 3)


def _numbers(words: list[int], first: int) -> list[int]:
    """The broadcast events 0..15 that are set in event status words; ``first``: the event number of BROADCAST_0."""
    return [n for n in range(BROADCASTS) if words[(first + n) // 32] >> (first + n) % 32 & 1]


def _send(column: int, row: int) -> tuple[list[Write], list[Write]]:
    """Register writes that make core (column, row)'s core module broadcast on channel 6 and its memory module on channel 7, and the writes back."""
    config = [((column, row), EVENT_BROADCAST + 4 * 6, C["INSTR_EVENT_0"]), ((column, row), MEMORY_BROADCAST + 4 * 7, M["USER_EVENT_0"]),
              ((column, row), EVENT_GENERATE, C["INSTR_EVENT_0"]), ((column, row), MEMORY_GENERATE, M["USER_EVENT_0"])]
    return config, [((column, row), EVENT_BROADCAST + 4 * 6, 0), ((column, row), MEMORY_BROADCAST + 4 * 7, 0)]


@part
def reach(r: Report) -> None:
    """A broadcast reaches both modules of every core tile; the module that sends it does not see its own."""
    clear: list[Write] = [(-1, base + 4 * w, 0xFFFFFFFF) for base in (EVENT_STATUS, MEMORY_STATUS) for w in range(4)]
    config, undo = _send(*CORES[SENDER])
    script = [("wait", 200), *[("r", base + 4 * w) for base in (EVENT_STATUS, MEMORY_STATUS) for w in range(4)]]
    with Rig() as rig:
        out = accesses(rig, [script] * len(CORES), setup=[*clear, *config], after=undo)
    r.equal("cores whose program ended", sum(o["done"] for o in out), len(CORES))
    for k, module in ((0, "core module"), (1, "memory module")):
        got = [_numbers(o["v"][1 + 4 * k:5 + 4 * k], C["BROADCAST_0"] if not k else M["BROADCAST_0"]) for o in out]
        expected = [[7 if k == 0 else 6] if n == SENDER else [6, 7] for n in range(len(CORES))]
        wrong = [f"core {CORES[n]}: broadcasts {got[n]} seen, expected {expected[n]}" for n in range(len(CORES)) if got[n] != expected[n]]
        r.count(f"the channels that the {module} of each core saw", len(CORES), len(wrong), wrong)


@part(needs=REGISTERS)
def reach_below(r: Report) -> None:
    """A broadcast from a core reaches the memtiles and the shims of all columns."""
    rows = {1: (MEMTILE_STATUS, 6, events("memtile")["BROADCAST_0"]), 0: (EVENT_STATUS, 4, events("shim")["BROADCAST_A_0"])}
    clear: list[Write] = [((c, row), base + 4 * w, 0xFFFFFFFF) for row, (base, words, _) in rows.items() for c in range(8) for w in range(words)]
    config, undo = _send(*CORES[SENDER])
    with Rig() as rig:
        rig.run([isa.program([I("DONE"), 8])], None, out_len=4, setup=[*clear, *config], after=undo)
        for row, (base, words, first) in rows.items():
            got = [_numbers([rig.context.read_register(c, row, base + 4 * w) for w in range(words)], first) for c in range(8)]
            wrong = [f"column {c}: broadcasts {got[c]} seen, expected [6, 7]" for c in range(8) if got[c] != [6, 7]]
            r.count(f"the channels that the {'memtile' if row else 'shim'} of each column saw", 8, len(wrong), wrong)


@part
def latency(r: Report) -> None:
    """A broadcast takes 2 cycles per row and 4 cycles per column."""
    # Every core counts the cycles from a broadcast of the memtile of column 0 to one of the memory module of the top right core: the count of core
    # (c, r) is a constant plus 2 v (3 - r) + h (7 - 2 c) with v cycles per row and h per column.
    last = CORES[-1]
    count = events("core")["BROADCAST_1"] | events("core")["BROADCAST_2"] << 8  # counter 0: start and stop event
    setup: list[Write] = [(-1, PERFORMANCE_CONTROL0, count), (-1, PERFORMANCE_COUNTER0, 0),
             ((0, 1), MEMTILE_BROADCAST + 4 * 1, events("memtile")["USER_EVENT_0"]), (last, MEMORY_BROADCAST + 4 * 2, M["USER_EVENT_0"]),
             ((0, 1), MEMTILE_GENERATE, events("memtile")["USER_EVENT_0"]), (last, MEMORY_GENERATE, M["USER_EVENT_0"])]
    after: list[Write] = [(-1, PERFORMANCE_CONTROL0, 0), ((0, 1), MEMTILE_BROADCAST + 4 * 1, 0), (last, MEMORY_BROADCAST + 4 * 2, 0)]
    where = np.array([(c, row) for c, row in CORES])
    expected = -(4 * (where[:, 1] - 2) + 8 * where[:, 0])
    with Rig() as rig:
        for n in range(r.pick(8, 2)):
            out = accesses(rig, [[("wait", 100), ("r", PERFORMANCE_COUNTER0)]] * len(CORES), setup=setup, after=after)
            got = np.array([o["v"][1] for o in out], np.int64)
            r.arrays(f"run {n}: cycles minus those of core (0, 2), at 2 a row and 4 a column", (got - got[0])[:-1], expected[:-1], lambda k: f"core {CORES[k]}")
            r.note(f"core (0, 2) counted {got[0]} cycles between the two")


# --- the trace units --------------------------------------------------------------------------------------------------------

def _st(src: str, ptr: str) -> I:
    return I("ST_dms_sts_idx_imm", src=src, ptr=ptr, imm=0)


def _lda(dst: str, ptr: str) -> I:
    return I("LDA_dms_lda_idx_imm", dst=dst, ptr=ptr, imm=0)


def _watch(register: int, address: int) -> tuple[int, int, int]:
    """Watchpoint ``register`` of the memory module: every access of the 32-byte line at ``address``."""
    return -1, 0x14100 + 4 * register, 0xFF << 24 | 0xFF << 16 | address >> 5


CNTR = b(I("MOV_alu_mv_mv_mv_cntr2l", dst="l10"))  # the bundle from which the times of a test count
BASE = 0xBF10  # where a test leaves the counter's value


def _base(run: dict) -> int:
    return int(run["dm"][BASE:BASE + 4].view(np.uint32)[0])


@part
def trace_times(r: Report) -> None:
    """A load or a store raises its event in the bundle's 2nd cycle and reaches the memory in the 5th; an event instruction raises its in the 1st."""
    core = ["INSTR_EVENT_0", "INSTR_LOAD", "INSTR_STORE", "MEMORY_STALL"]
    memory = ["WATCHPOINT_0", "WATCHPOINT_1"]
    # bundles 0 (the counter), 1 (event 0), 12 (a store), 23 (a load), 34 (the store of the counter)
    body = [CNTR, b(I("EVENT_event0")), *[NOP] * 10, b(_st("r1", "p2")), *[NOP] * 10, b(_lda("r2", "p3")), *[NOP] * 10, b(_st("r20", "p1")), *[NOP] * 20]
    before = [movxm("p2", DM + 0x100), movxm("p3", DM + 0x200), movxm("p1", DM + BASE)]
    n = r.pick(8, 2)
    with Rig() as rig:
        out = scope(rig, [body] * n, core_events=[C[x] for x in core], mem_events=[M[x] for x in memory], before=[before] * n,
                    setup=[_watch(0, 0x100), _watch(1, 0x200)])
    for k, run in enumerate(out):
        t = _base(run)
        seen = {name: [v - t + 1 for v in run[module].get(i, []) if -10 <= v - t < 40]  # (1: the first cycle of the counter's bundle)
                for module, names in (("core", core), ("mem", memory)) for i, name in enumerate(names)}
        r.equal(f"core {CORES[k]}: the store in bundle 12 and the store in bundle 34, INSTR_STORE", seen["INSTR_STORE"], [14, 36])
        r.equal(f"core {CORES[k]}: the load in bundle 23, INSTR_LOAD", seen["INSTR_LOAD"], [25])
        r.equal(f"core {CORES[k]}: the store's access, WATCHPOINT_0", seen["WATCHPOINT_0"], [17])
        r.equal(f"core {CORES[k]}: the load's access, WATCHPOINT_1", seen["WATCHPOINT_1"], [28])
        r.equal(f"core {CORES[k]}: the event instruction in bundle 1, INSTR_EVENT_0", seen["INSTR_EVENT_0"], [2])


@part
def lock_requests(r: Report) -> None:
    """A lock request is raised in its bundle's 2nd cycle, the lock unit grants or releases in the 5th, and serves a core every other cycle."""
    core = ["INSTR_EVENT_0", "INSTR_LOAD", "INSTR_STORE", "MEMORY_STALL", "INSTR_LOCK_ACQUIRE_REQ", "INSTR_LOCK_RELEASE_REQ", "LOCK_STALL", "ACTIVE"]
    memory = ["LOCK_SEL0_ACQ_GE", "LOCK_0_REL", "WATCHPOINT_0", "LOCK_SEL0_ACQ_EQ", "LOCK_SEL1_ACQ_GE", "LOCK_SEL0_EQUAL_TO_VALUE", "LOCK_1_REL",
              "LOCK_SEL1_EQUAL_TO_VALUE"]
    acq = lambda k, reg: I("ACQ_mLockId_imm", id=48 + k, s1=reg)  # (48: the core's own lock 0)
    rel = lambda k, reg: I("REL_mLockId_imm", id=48 + k, s1=reg)
    wait = [NOP] * 9
    store, load = _st("r1", "p2"), _lda("r5", "p2")
    # name -> (bundles behind the counter's, the values of locks 0 and 1 before, {event: the cycles of the test's bundle (1) on, up to cycle 12},
    #          {level: the first and the last cycle up to 12})
    tests: dict[str, tuple[list[bytes], tuple[int, int], dict[str, list[int]], dict[str, tuple[int, int]]]] = {
        "rel 0 (0 to 1), a store beside it": ([*wait, b(rel(0, "r1"), store)], (0, 0),
            {"INSTR_LOCK_RELEASE_REQ": [2], "INSTR_STORE": [2], "LOCK_STALL": [5], "LOCK_0_REL": [5], "WATCHPOINT_0": [5]}, {"LOCK_SEL0_EQUAL_TO_VALUE": (5, 12)}),
        "acq 0 (1 to 0), a store beside it": ([*wait, b(acq(0, "r2"), store)], (1, 0),
            {"INSTR_LOCK_ACQUIRE_REQ": [2], "INSTR_STORE": [2], "LOCK_STALL": [5], "LOCK_SEL0_ACQ_GE": [5], "WATCHPOINT_0": [5]},
            {"LOCK_SEL0_EQUAL_TO_VALUE": (-10, 4)}),
        "rel 0, 4 bundles later acq 0": ([*wait, b(rel(0, "r1")), *[NOP] * 3, b(acq(0, "r2"), store)], (0, 0),
            {"INSTR_LOCK_RELEASE_REQ": [2], "INSTR_LOCK_ACQUIRE_REQ": [7], "INSTR_STORE": [7], "LOCK_STALL": [5, 10], "LOCK_0_REL": [5], "LOCK_SEL0_ACQ_GE": [10],
             "WATCHPOINT_0": [10]}, {"LOCK_SEL0_EQUAL_TO_VALUE": (5, 9)}),
        "rel 1, one bundle later rel 0": ([*wait, b(rel(1, "r1")), b(rel(0, "r1"), store)], (0, 0),
            {"INSTR_LOCK_RELEASE_REQ": [2, 3], "INSTR_STORE": [3], "LOCK_STALL": [5], "LOCK_1_REL": [5], "LOCK_0_REL": [7], "WATCHPOINT_0": [6]},
            {"LOCK_SEL0_EQUAL_TO_VALUE": (7, 12), "LOCK_SEL1_EQUAL_TO_VALUE": (5, 12)}),
        "acq 0, a load and a store of one bank beside it": ([*wait, b(acq(0, "r2"), store, load)], (1, 0),
            {"INSTR_LOCK_ACQUIRE_REQ": [2], "INSTR_LOAD": [2], "INSTR_STORE": [2], "MEMORY_STALL": [5], "LOCK_STALL": [5], "LOCK_SEL0_ACQ_GE": [5],
             "WATCHPOINT_0": [5, 6]}, {"LOCK_SEL0_EQUAL_TO_VALUE": (-10, 4)})}
    before = [movxm("p2", DM + 0x100), movxm("p1", DM + BASE), movxm("r1", 1), movxm("r2", -1)]
    bodies = [[CNTR, *x, *[NOP] * 20, b(_st("r20", "p1")), *[NOP] * 10] for x, *_ in tests.values()]
    # a core that waits: core (1, 3) acquires its lock 0, which holds 0, and the core north of it releases it, by its id for its south tile's lock 0
    waiter = 5  # (the releaser is the body behind it: core (1, 4))
    bodies += [[CNTR, *wait, b(acq(0, "r2")), b(_st("r20", "p1")), *[NOP] * 20], [CNTR, *[NOP] * 2000, b(I("REL_mLockId_imm", id=0, s1="r1")), *[NOP] * 20]]
    setup = [_watch(0, 0x100), (-1, 0x1F100, 1), (-1, 0x1F104, 1 << 16 | 1)]  # (Locks_Event_Selection: lock 0 and lock 1, value 1)
    for k, (_, locks, *_) in enumerate(tests.values()):
        setup += [(k, 0x1F000, locks[0]), (k, 0x1F010, locks[1])]
    setup += [(waiter, 0x1F000, 0)]
    with Rig() as rig:
        out = scope(rig, bodies, core_events=[C[x] for x in core], mem_events=[M[x] for x in memory], before=[before] * len(bodies), setup=setup)

    def times(run: dict, t: int) -> dict[str, list[int]]:
        """Each event's cycles, cycle 1 being bundle 10 behind the counter's (the test's)."""
        return {name: [v - t - 10 + 1 for v in run[module].get(i, [])] for module, names in (("core", core), ("mem", memory)) for i, name in enumerate(names)}
    for (name, (_, _, events_expected, levels)), run in zip(tests.items(), out, strict=False):
        seen = times(run, _base(run))
        for event in [e for e in (*core, *memory) if e not in ("ACTIVE", "LOCK_SEL0_EQUAL_TO_VALUE", "LOCK_SEL1_EQUAL_TO_VALUE")]:  # (levels)
            r.equal(f"{name}: {event}", [v for v in seen[event] if 1 <= v <= 12], events_expected.get(event, []))
        for level, expected in levels.items():
            at = [v for v in seen[level] if -10 <= v <= 12]
            r.equal(f"{name}: {level}, the first and the last cycle", (at[0], at[-1]) if at else (), expected)
    seen = times(out[waiter], _base(out[waiter]))
    stall, grant = seen["LOCK_STALL"], seen["LOCK_SEL0_ACQ_GE"]
    r.equal("a wait: the first cycle of LOCK_STALL", stall[0] if stall else None, 5)
    r.equal("a wait: LOCK_STALL holds without a gap and lasts for a long time", bool(stall) and stall == list(range(stall[0], stall[-1] + 1)) and len(stall) > 1000, True)
    r.equal("a wait: it ends where the lock is granted", grant[:1], stall[-1:])
    # (1 cycle mostly, 2 at some times of the release: the lock unit's turn)
    later = [g - x for g, x in zip(grant[:1], seen["LOCK_0_REL"][:1], strict=False)]
    r.equal("a wait: the grant comes 1 or 2 cycles after the release event of the release that lets it go on", bool(later) and later[0] in (1, 2), True)
