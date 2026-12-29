"""The lock instructions of a core: ``acq`` and ``rel`` on the locks of its own tile and of its neighbours' tiles, how close two of them may follow each
other, how long a release takes to wake a core, and which stores the woken one sees. ``sim.locks`` is the model. Lock values are read by the core that owns
them (``lda.tm``), so nothing here needs the driver."""

from __future__ import annotations

import collections
import dataclasses

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import blank
from ...npu.rig import CORE_LOCK, CORES, DM, Rig
from ...sim import machine, pipeline
from ...sim.locks import Locks, LockUnit, issue_times
from ..accesses import BUS, TM, events
from ..code import COUNTER, END, STORE, assemble, movx, neighbour
from ..report import Report, part
from ..work import spread

FIRST = {"south": 0, "west": 16, "north": 32, "own": 48}  # the id of a module's lock 0
ACQ, REL = "ACQ_mLockId_imm", "REL_mLockId_imm"
IDLE = assemble([1, *END])


def lock_at(i: int) -> int:
    """The register of the value of lock i of a tile."""
    return CORE_LOCK + 16 * i


READER = assemble([movx("p7", DM), *[x for i in range(16) for x in (movx("p0", TM + lock_at(i)), 6, I("LDA_TM_idx_imm", dst=f"r{i}", ptr="p0", imm=0))], 12,
                   *[I(STORE, src=f"r{i}", ptr="p7", imm=4) for i in range(16)], *END])


def own_registers(rig: Rig, reader: bytes, out_len: int) -> np.ndarray:
    """Every core runs ``reader``, which loads registers of its tile with ``lda.tm`` (the core's bus to them is switched on)."""
    return rig.run([reader] * 32, None, out_len=out_len, setup=[(-1, BUS, 1)]).view(np.uint32).astype(np.int64)


def lock_values(rig: Rig) -> np.ndarray:
    """int [32, 16]: every core reads the locks of its tile."""
    return own_registers(rig, READER, 64)


def freeing(ids: list[int]) -> bytes:
    """Releases by 0 of these locks, at every phase of 3 cycles: a request that an earlier program left behind takes their kind and change, is served and
    goes away."""
    body = []
    for i in ids:
        body += [x for gap in (5, 6, 7) * 2 for x in (I(REL, id=i, s1="r0"), gap - 1)] + [I(REL, id=i, s1="r0"), 10]
    return assemble([movx("r0", 0), 4, *body, *END])


FREE_OWN = freeing([63])


def free(rig: Rig, programs: list[bytes] | None = None) -> None:
    """No request stays at a lock; locks 15 (which the programs here release by 0) keep the value 0."""
    rig.run(programs or [FREE_OWN] * 32, None, out_len=16, cycles=1 << 11, setup=[(-1, lock_at(15), 0)])


# --- one lock instruction ---------------------------------------------------------------------------------------------------------------------

DEFS = [f"{a}{c}_mLockId_{f}" for a in ("ACQ", "REL") for c in ("", "_COND") for f in ("imm", "reg")]
INITS = [0, 1, 2, 3, 4, 5, 30, 31, 32, 33, 40, 60, 61, 62, 63]
CHANGES = [0, 1, 2, 3, 5, 31, 32, 33, 62, 63, 64, 65, 127, 128, 129, 0x80000000, 0x7FFFFFFF, 0xFFFFFF00]


@dataclasses.dataclass(frozen=True)
class Single:
    """One lock instruction on lock ``lock`` of the own tile, which holds ``init``; the registers of its change, predicate and id."""

    name: str
    lock: int
    init: int
    change: int
    pred: int
    ident: int

    def ins(self) -> I:
        ops: dict = {"id": "r28" if self.name.endswith("reg") else 48 + self.lock, "s1": "r25"}
        if "COND" in self.name:
            ops["s2"] = "r26"
        return I(self.name, **ops)

    def __str__(self) -> str:
        cond = f", r26 {self.pred:#x}" if "COND" in self.name else ""
        ident = f", id {self.ident:#x}" if self.name.endswith("reg") else ""
        return f"{self.name} on lock {self.lock} of value {self.init}, change register {self.change:#x}{cond}{ident}"


def random_single(name: str, lock: int, rng: np.random.Generator) -> Single:
    init = int(rng.choice(INITS)) if rng.random() < 0.7 else int(rng.integers(0, 64))
    pick = rng.random()
    if pick < 0.35:  # near the limit of an acquire or a release
        change = int(rng.choice([-init, -init - 1, 1 - init, init, 63 - init, 64 - init, -init + int(rng.integers(-3, 4))]))
    elif pick < 0.7:
        change = int(rng.integers(-64, 64))
    else:
        change = int(rng.choice(CHANGES)) if rng.random() < 0.6 else int(rng.integers(0, 1 << 32))
    pred = int(rng.choice([0, 1, 1, 1, 2, 3, 0xFFFFFFFF, 0xFFFFFFFE, 0x10000, 0x80000001]))
    ident = 48 + lock + 64 * int(rng.integers(0, 1 << 20)) * int(rng.random() < 0.5)
    return Single(name, lock, init, change & 0xFFFFFFFF, pred, ident)


def expected_single(cases: list[Single]) -> np.ndarray:
    """uint32 [n, 4] by the simulator: (the core goes on behind the instruction, what r26 holds there, it goes on behind a ``rel`` by 0 of the same lock,
    the lock's value). A release out of 0..63 goes on itself and breaks the lock."""
    machine.load_all()
    out = np.zeros((len(cases), 4), np.uint32)
    groups: dict[tuple, list[int]] = collections.defaultdict(list)
    for k, c in enumerate(cases):
        groups[c.name, c.lock].append(k)
    for (name, lock), at in groups.items():
        n = len(at)
        m = machine.Machine(blank(n))
        m["r25"] = np.array([cases[k].change for k in at], np.uint32)
        m["r26"] = np.array([cases[k].pred for k in at], np.uint32)
        m["r28"] = np.array([cases[k].ident for k in at], np.uint32)
        m.locks, m.broken = np.zeros((n, 16), np.uint8), np.zeros((n, 16), bool)
        m.locks[:, lock] = [cases[k].init for k in at]
        machine.OPS[name](m, machine.Ins(cases[at[0]].ins()))
        on = ~m.stalled
        after = on & ~m.broken[:, lock] if name.startswith("REL") else on
        pred = np.array([cases[k].pred for k in at], np.uint32)
        out[at] = np.stack([on, np.where(on, pred, 0), after, m.locks[:, lock]], 1)
    return out


def single_program(c: Single) -> bytes:
    second = [I(REL, id=48 + c.lock, s1="r27"), 8] if c.name.startswith("REL") else []
    flag = I(STORE, src="r9", ptr="p7", imm=4)
    return assemble([movx("p7", DM), movx("r9", 1), movx("r25", signed(c.change)), movx("r26", signed(c.pred)), movx("r27", 0), movx("r28", signed(c.ident)), 8,
                     c.ins(), 8, flag, I(STORE, src="r26", ptr="p7", imm=4), *second, flag, *END])


def signed(v: int) -> int:
    return ((v + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def run_singles(rig: Rig, cases: list[Single]) -> np.ndarray:
    """``expected_single``, on the NPU: 32 cases a dispatch."""
    out = np.zeros((len(cases), 4), np.uint32)
    programs = [single_program(c) for c in cases]
    for a in range(0, len(cases), 32):
        some = cases[a:a + 32]
        o = rig.run(programs[a:a + 32], np.zeros((len(some), 16), np.uint8), out_len=16, cycles=1 << 11,
                    setup=[(k, lock_at(c.lock), c.init) for k, c in enumerate(some)]).view(np.uint32)
        values = lock_values(rig)
        out[a:a + 32, :3] = o[:, :3]
        out[a:a + 32, 3] = [values[k, c.lock] for k, c in enumerate(some)]
        free(rig)
    return out


def check_singles(r: Report, cases: list[Single]) -> None:
    """The cases against the simulator. A release out of 0..63 breaks its lock for the life of the context: those run in contexts of their own, each on a lock
    that no earlier one of its core broke."""
    want = expected_single(cases)
    breaking = [k for k, c in enumerate(cases) if c.name.startswith("REL") and want[k, 0] and not want[k, 2]]
    whole = sorted(set(range(len(cases))) - set(breaking))
    cases = list(cases)
    for j, k in enumerate(breaking):
        lock = j // 32 % 15
        cases[k] = dataclasses.replace(cases[k], lock=lock, ident=cases[k].ident - cases[k].lock + lock)
    want = expected_single(cases)
    got = np.zeros_like(want)
    with Rig() as rig:
        got[whole] = run_singles(rig, [cases[k] for k in whole])
    for a in range(0, len(breaking), 480):
        at = breaking[a:a + 480]
        with Rig() as rig:
            got[at] = run_singles(rig, [cases[k] for k in at])
    for name in sorted({c.name for c in cases}):
        at = [k for k, c in enumerate(cases) if c.name == name]
        r.arrays(f"{name}: goes on, r26, the lock open after it, the lock's value", got[at], want[at], lambda i, at=at: str(cases[at[i]]))


@part
def one_instruction(r: Report) -> None:
    """Every form of ``acq`` and ``rel``, the ``.cond`` ones and those with a register id included, on random lock values, change registers, ids and
    predicates does what the simulator says: whether the core goes on, the lock's value, and r26, which the instruction reads bit 0 of and does not write."""
    rng = r.rng()
    check_singles(r, [random_single(name, i % 15, rng) for name in DEFS for i in range(r.pick(512, 32))])


@part
def every_change(r: Report) -> None:
    """``acq`` and ``rel`` with every lock value 0..63 and every change -64..63."""
    cases = [Single(name, k % 15, k // 128, (k % 128 - 64) & 0xFFFFFFFF, 0, 48 + k % 15) for name in (ACQ, REL) for k in range(64 * 128)
             if k // 128 in r.pick(range(64), (0, 1, 63))]
    check_singles(r, cases)


# --- programs with lock instructions close together -------------------------------------------------------------------------------------------

NB, LATE, BACK = 12, 50, 30  # logged bundles; the value of the late writes; a wait that ends this late was ended by them
CHANGE_REGS = ("r24", "r25", "r27", "r28", "r29")  # (r26: the predicate, r30: a lock id, r31: what the conflicts load)
KINDS = [(1, 1), (2, 5), (3, 4), (4, 3), (6, 2)]  # lock instructions, and at most how many bundles from one to the next


@dataclasses.dataclass(frozen=True)
class Program:
    code: bytes
    ids: tuple[int, ...]  # the locks it uses, by id
    values: tuple[int, ...]
    what: str


@dataclasses.dataclass(frozen=True)
class Outcome:
    locks: tuple[int, ...]  # the values of ``ids`` at the end
    steps: tuple[int, ...] | None  # cycles from each logged bundle to the next, None if the core waits for ever
    broken: bool


def close_program(k: int, near: int, conflicts: bool, ids: tuple[int, ...], rng: np.random.Generator, what: str) -> Program:
    """NB bundles that all read the cycle counter, k of them with a lock instruction, 1 to ``near`` bundles apart, on the locks ``ids``; then the counters
    and the word 0x5a5a go to the start of the data memory."""
    while True:
        at = np.cumsum([int(rng.integers(0, 3)), *rng.integers(1, near + 1, k - 1)])
        if at[-1] <= 8:
            break
    values = tuple(int(x) for x in rng.choice([0, 1, 5, 10, 15, 20, 30, 45, 60], len(ids)))
    regs = {x: int(rng.choice([0, 1, 2, 3, 5, 7, 10, 12, 15, 17, 20, 27, 33])) * int(rng.choice([-1, 1], p=[0.7, 0.3])) for x in CHANGE_REGS}
    regs |= {"r26": int(rng.integers(0, 4)), "r30": int(rng.choice(ids)) + 64 * int(rng.integers(0, 3))}
    body: list[list[I]] = [[I(COUNTER, dst=f"l{j}")] for j in range(NB)]
    for where in at:
        name = ("ACQ" if rng.random() < 0.65 else "REL") + ("_COND" if rng.random() < 0.3 else "") + ("_mLockId_reg" if rng.random() < 0.3 else "_mLockId_imm")
        ops: dict = {"id": "r30" if name.endswith("reg") else int(rng.choice(ids)), "s1": str(rng.choice(CHANGE_REGS))}
        body[where].append(I(name, **ops, **({"s2": "r26"} if "COND" in name else {})))
    for j in np.flatnonzero(rng.random(NB) < 0.35) if conflicts else ():  # (two or three accesses of one bank: 1 or 2 cycles)
        body[j] += [I("LDA_dms_lda_idx_imm", dst="r31", ptr="p6", imm=0), I("VLDB_dmx_ldb_x_idx_imm", dst="x9", ptr="p5", imm=0)]
        body[j] += [I("ST_dms_sts_idx_imm", ptr="p4", src="r31", imm=0)] * int(rng.integers(0, 2))
    out = [I(STORE, ptr="p7", src=f"r{j}", imm=4) for j in range(2 * NB)]
    code = assemble([movx("p7", DM), *[movx(p, DM + 0x800) for p in ("p4", "p5", "p6")], *[movx(x, v) for x, v in regs.items()], 10, *map(tuple, body), 12, *out,
                     movx("r0", 0x5A5A), 1, I(STORE, ptr="p7", src="r0", imm=4), *END])
    return Program(code, ids, values, what)


def close_model(job: tuple[Program, bool]) -> Outcome:
    """The simulator's outcome; late: all locks of the program are set to LATE long after the core has gone on or waits, which serves what is still up."""
    program, late = job
    c = pipeline.Core(program.code, np.zeros((1, 1 << 16), np.uint8))
    c.run()
    locks: list[int | None] = [0] * 64
    for i, v in zip(program.ids, program.values, strict=True):
        locks[i] = v
    unit = LockUnit(Locks(locks))
    others = {300 + 100 * j: (i, LATE) for j, i in enumerate(program.ids)} if late else None
    t = c.issue_times(0, unit, limit=1000 + 100 * len(program.ids), others=others)
    first = next(k for k, i in enumerate(isa.decode(program.code)) if i[2] and any(x is not None and x.name == COUNTER for x in i[2]))
    steps = tuple(int(x) for x in np.diff(t[first:first + NB])) if len(t) == c.issued else None
    values = [unit.locks.values[i] for i in program.ids]
    return Outcome(tuple(int(v or 0) for v in values), steps, bool(unit.locks.broken))


def of_tile(k: int, ident: int) -> tuple[int, int]:
    """(core, lock) that the lock id ``ident`` of core k means."""
    way = next(w for w, first in FIRST.items() if first <= ident < first + 16)
    other = neighbour(k, way)
    assert other is not None
    return other, ident - FIRST[way]


Placed = tuple[int, Program]  # the core that runs it


def run_close(rig: Rig, chunk: list[Placed], late: bool, freers: list[bytes] | None) -> list[tuple[tuple[int, ...], tuple[int, ...] | None]]:
    """At most one program per core: (the values of its locks, the cycles between its logged bundles)."""
    programs = [IDLE] * 32
    setup, delayed = [], []
    for k, p in chunk:
        programs[k] = p.code
        for i, v in zip(p.ids, p.values, strict=True):
            core, lock = of_tile(k, i)
            setup.append((core, lock_at(lock), v))
            if late:
                delayed.append((core, lock_at(lock), LATE))
    o = rig.run(programs, np.zeros((32, 4096), np.uint8), out_len=256, cycles=1 << 12 if late else 1 << 11, setup=setup, late=delayed)
    o = o.view(np.uint32).astype(np.int64)
    values = lock_values(rig)
    free(rig, freers)
    out = []
    for k, p in chunk:
        steps = tuple(int(x) for x in np.diff(o[k, 0:2 * NB:2])) if o[k, 2 * NB] == 0x5A5A else None
        out.append((tuple(int(values[of_tile(k, i)]) for i in p.ids), steps))
    return out


def compare_close(r: Report, what: str, placed: list[list[Placed]], models: list[list[list[Outcome]]], got: list[list[list]], late: bool) -> None:
    """The results of the chunks (``placed``), one kind of dispatch (``late`` or not), against the simulator."""
    wrong, total = [], 0
    for chunk, model, npu in zip(placed, models, got, strict=True):
        for (_, p), want, (locks, steps) in zip(chunk, model, npu, strict=True):
            m, expected = want[late], (want[late].locks, want[late].steps)
            if late and m.steps is not None and steps is not None and max(m.steps) > BACK:  # (how long it waits for the late write is not known)
                steps = tuple(x if x < BACK else 0 for x in steps)
                expected = (m.locks, tuple(x if x < BACK else 0 for x in m.steps))
            total += 1
            if (locks, steps) != expected:
                wrong.append(f"{p.what}: NPU locks {locks} steps {steps}, simulator locks {expected[0]} steps {expected[1]}")
    r.count(f"{what}{', and all locks set long after' if late else ''}", total, len(wrong), wrong[:4])


def close_programs(r: Report, conflicts: bool) -> None:
    """Every kind of KINDS: programs on 4 own locks. A lock that one of them breaks is refused for ever, so those run in contexts in which no program has
    broken that lock of the core before."""
    machine.load_all()
    for kind, (k, near) in enumerate(KINDS):
        rng = r.rng(int(conflicts), kind)
        programs, groups = [], []
        for i in range(r.pick(2048, 64)):
            g = i % 3
            what = f"program {i} of those with {k} lock instructions, 1 to {near} bundles apart"
            programs.append(close_program(k, near, conflicts, tuple(range(48 + 4 * g, 52 + 4 * g)), rng, what))
            groups.append(g)
        flat = list(spread(close_model, [(p, late) for p in programs for late in (False, True)]))
        outcomes = [flat[2 * i:2 * i + 2] for i in range(len(programs))]
        broken = [o[0].broken or o[1].broken for o in outcomes]
        whole = [i for i in range(len(programs)) if not broken[i]]
        rest = [[i for i in range(len(programs)) if broken[i] and groups[i] == g] for g in range(3)]
        chunks = [whole[a:a + 32] for a in range(0, len(whole), 32)]
        contexts = [[(False, chunks), (True, chunks)]]  # per hardware context: (with the late writes, chunks of programs)
        for a in range(0, max(map(len, rest)), 32):  # (each breaking program needs the locks of its core unbroken: a context for each kind of run)
            some = [x[a:a + 32] for x in rest if x[a:a + 32]]
            contexts += [[(False, some)], [(True, some)]]
            chunks = chunks + some
        got: list[list] = [[], []]
        for runs in contexts:
            with Rig() as rig:
                for late, todo in runs:
                    got[late] += [run_close(rig, list(enumerate(programs[i] for i in chunk)), late, None) for chunk in todo]
        placed = [list(enumerate(programs[i] for i in chunk)) for chunk in chunks]
        models = [[outcomes[i] for i in chunk] for chunk in chunks]
        what = f"{k} lock instructions 1 to {near} bundles apart: the locks, going on, the cycle of every bundle"
        for late in (False, True):
            compare_close(r, what, placed, models, got[late], late)


@part
def close_together(r: Report) -> None:
    """Programs with 1 to 6 lock instructions on locks of one tile close together do what ``sim.locks`` says, to the cycle of every bundle: one register
    per sender holds kind and change of all requests without an answer, and the first answer ends a send."""
    close_programs(r, False)


@part
def close_with_conflicts(r: Report) -> None:
    """The same with bank conflicts in some bundles, which stop the issue and the accesses on their way."""
    close_programs(r, True)


# --- two close lock instructions, case by case ----------------------------------------------------------------------------------------------

REGS = {"r25": 1, "r26": -1}
Step = tuple[str, int, str]  # the instruction, the lock (1: A, 2: B), the change register


@dataclasses.dataclass(frozen=True)
class Pair:
    what: str
    one: Step
    two: Step
    start: tuple[int, int]  # A, B


PAIRS = (Pair("acq A that is not free, acq B that is", (ACQ, 1, "r26"), (ACQ, 2, "r26"), (0, 1)),
         Pair("acq A that is not free, rel B", (ACQ, 1, "r26"), (REL, 2, "r25"), (0, 0)),
         Pair("rel A, rel A", (REL, 1, "r25"), (REL, 1, "r25"), (0, 0)),
         Pair("acq A, acq A", (ACQ, 1, "r26"), (ACQ, 1, "r26"), (5, 0)),
         Pair("acq A that is free, acq B that is not", (ACQ, 1, "r26"), (ACQ, 2, "r26"), (1, 0)),
         Pair("rel A, acq B that is not free", (REL, 1, "r25"), (ACQ, 2, "r26"), (0, 0)))
# (goes on, A, B) with the second 1, 2, 3, 4 bundles behind the first
STATED = {0: [(1, 0, 0)] * 3 + [(0, 0, 1)], 1: [(1, 1, 1)] * 3 + [(0, 0, 0)], 2: [(1, 1, 0)] * 2 + [(1, 2, 0)] * 2, 3: [(1, 4, 0)] * 2 + [(1, 3, 0)] * 2}


def pair_expected(p: Pair, d: int, first: int) -> tuple[int, int, int]:
    """By the simulator: (goes on, A, B)."""
    values: list[int | None] = [0] * 64
    values[first + 1], values[first + 2] = p.start
    unit = LockUnit(Locks(values))
    requests = {at: (name == ACQ, first + lock, REGS[reg]) for at, (name, lock, reg) in ((0, p.one), (d, p.two))}
    t = issue_times(d + 14, requests, {}, unit, limit=300)
    return int(len(t) == d + 14), int(unit.locks.values[first + 1] or 0), int(unit.locks.values[first + 2] or 0)


@part
def two_close(r: Report) -> None:
    """Two lock instructions on locks of one tile less than four bundles apart disturb each other, on the own tile and on a neighbour's: if the first one
    waits, the second one's kind and change apply to both locks and the core goes on when either is served; on one lock a second one 1 or 2 bundles
    later is lost. Four bundles apart they run one after the other."""
    for way in ("own", "south"):
        first = FIRST[way]
        cores = [k for k in range(32) if neighbour(k, way) is not None]
        cases = [(p, d) for p in range(len(PAIRS)) for d in (1, 2, 3, 4)]
        programs, setup, placed = [IDLE] * 32, [], []
        for k, (p, d) in zip(cores, cases, strict=False):
            x = PAIRS[p]
            ins = [I(name, id=first + lock, s1=reg) for name, lock, reg in (x.one, x.two)]
            programs[k] = assemble([movx("p7", DM), movx("r9", 1), *[movx(n, v) for n, v in REGS.items()], 8, ins[0], *([d - 1] if d > 1 else []), ins[1], 12,
                                    I(STORE, src="r9", ptr="p7", imm=4), *END])
            owner = neighbour(k, way)
            assert owner is not None
            setup += [(owner, lock_at(1), x.start[0]), (owner, lock_at(2), x.start[1])]
            placed.append((k, owner, p, d))
        with Rig() as rig:
            o = rig.run(programs, np.zeros((32, 16), np.uint8), out_len=16, cycles=1 << 11, setup=setup).view(np.uint32)
            values = lock_values(rig)
        for k, owner, p, d in placed:
            got = (int(o[k, 0]), int(values[owner, 1]), int(values[owner, 2]))
            stated = STATED[p][d - 1] if p in STATED else None
            r.equal(f"{way} locks, {PAIRS[p].what}, {d} bundles apart: goes on, A, B", got, stated or pair_expected(PAIRS[p], d, first))
            if stated:
                r.equal(f"{way} locks, {PAIRS[p].what}, {d} bundles apart: the simulator", pair_expected(PAIRS[p], d, first), stated)


# --- locks of different tiles ---------------------------------------------------------------------------------------------------------------

SLOTS = {"own": 0, "south": 4, "west": 8, "north": 12}  # which two locks of a tile a core takes, by where the tile is: no two cores share one


def tile_ids(k: int, rng: np.random.Generator) -> tuple[int, ...]:
    """Two or three lock ids, of at least two of the modules that core k reaches."""
    ways = [w for w in SLOTS if neighbour(k, w) is not None]
    some = rng.choice(ways, min(len(ways), int(rng.integers(2, 4))), replace=False)
    return tuple(FIRST[str(w)] + SLOTS[str(w)] + int(rng.integers(2)) for w in some)


@part
def different_tiles(r: Report) -> None:
    """Lock instructions on locks of different tiles do not disturb each other at any distance: a core has a sender for each of the four lock modules it
    reaches, and the fourth bundle after a lock instruction waits for that sender only. Random programs on 2 or 3 modules, against ``sim.locks``."""
    machine.load_all()
    rng = r.rng()
    freers = [freeing([FIRST[w] + 15 for w in FIRST if neighbour(k, w) is not None]) for k in range(32)]
    chunks, outcomes = [], []
    for i in range(r.pick(192, 6)):
        k_locks, near = KINDS[1 + i % 4]
        chunk = []
        for k in range(32):
            what = f"chunk {i} core {k} ({k_locks} lock instructions, 1 to {near} apart)"
            chunk.append((k, close_program(k_locks, near, i % 2 == 1, tile_ids(k, rng), rng, what)))
        chunks.append(chunk)
    flat = list(spread(close_model, [(p, late) for chunk in chunks for _, p in chunk for late in (False, True)]))
    outcomes = [[flat[64 * i + 2 * k:64 * i + 2 * k + 2] for k in range(32)] for i in range(len(chunks))]
    # (a broken lock stays broken: such a program stays out)
    kept = [[j for j in range(32) if not (o[j][0].broken or o[j][1].broken)] for o in outcomes]
    placed = [[chunk[j] for j in keep] for chunk, keep in zip(chunks, kept, strict=True)]
    models = [[o[j] for j in keep] for o, keep in zip(outcomes, kept, strict=True)]
    got: list[list] = [[], []]
    with Rig() as rig:
        for chunk in placed:
            for late in (False, True):
                got[late].append(run_close(rig, chunk, late, freers))
    for late in (False, True):
        compare_close(r, "lock instructions on several tiles: the locks, going on, the cycle of every bundle", placed, models, got[late], late)


@part
def stall_cycles(r: Report) -> None:
    """A lock instruction that is served at once costs one cycle. On locks of two tiles, less than four bundles apart, two of them cost one cycle
    together; four apart, or on one tile four apart, two."""
    combos = [(a, b, d) for a, b in (("own", "south"), ("own", "west"), ("own", "north"), ("south", "west")) for d in (1, 2, 3, 4, 6)]
    combos += [("own", "own", 4), ("own", "own", 6), ("south", "south", 4)]

    def timed(ins: list[tuple[int, I]]) -> bytes:
        body: list = [1] * 14
        for at, x in ins:
            body[at] = x
        return assemble([movx("p7", DM), movx("r25", 1), 8, I(COUNTER, dst="l0"), *body, I(COUNTER, dst="l1"), 4,
                         *[I(STORE, src=f"r{i}", ptr="p7", imm=4) for i in (0, 2)], *END])

    ways = ("own", "south", "west", "north")
    cores = [k for k in range(32) if all(neighbour(k, w) is not None for w in ways)]
    todo = [(a, b, d, 1 if d < 4 and a != b else 2) for a, b, d in combos] + [(a, "", 0, 1) for a in ways] + [("", "", 0, 0)]
    for at in range(0, len(todo), len(cores)):
        some = todo[at:at + len(cores)]
        programs = [IDLE] * 32
        for k, (a, b, d, _) in zip(cores, some, strict=False):
            ins = [(0, I(REL, id=FIRST[a] + SLOTS[a], s1="r25"))] if a else []
            ins += [(d, I(REL, id=FIRST[b] + SLOTS[b] + 1, s1="r25"))] if b else []
            programs[k] = timed(ins)
        with Rig() as rig:
            o = rig.run(programs, np.zeros((32, 16), np.uint8), out_len=16, cycles=1 << 11, setup=[(-1, lock_at(i), 0) for i in range(16)])
        o = o.view(np.uint32).astype(np.int64)
        for k, (a, b, d, extra) in zip(cores, some, strict=False):
            what = f"rel {a} and rel {b} {d} bundles later" if b else f"rel {a}" if a else "no lock instruction"
            r.equal(f"cycles that {what} add to 15 bundles", int(o[k, 1] - o[k, 0]) - 15, extra)


CONFLICT = (I("LDA_dms_lda_idx_imm", dst="r31", ptr="p6", imm=0), I("VLDB_dmx_ldb_x_idx_imm", dst="x9", ptr="p5", imm=0))  # one bank: one cycle


@part
def hidden_stalls(r: Report) -> None:
    """The memory accesses of a bundle go on while the core waits for a lock, and a bank conflict stops everything: a conflict in the bundle of a lock
    instruction or up to three before it hides that instruction's cycle, and a long wait hides the conflicts of the ``acq``'s bundle and of the three
    after it."""
    where = range(-5, 8)  # the conflict's bundle against the lock instruction's

    def body(lock: I, at: int | None, log: tuple[int, int]) -> bytes:
        rows: list[list[I]] = [[] for _ in range(20)]
        rows[6].append(lock)
        if at is not None:
            rows[6 + at] += CONFLICT
        rows[log[0]].append(I(COUNTER, dst="l0"))
        rows[log[1]].append(I(COUNTER, dst="l1"))
        return assemble([movx("p7", DM), movx("p5", DM + 0x800), movx("p6", DM + 0x800), movx("r25", 1), movx("r26", -1), 8, *[tuple(x) or 1 for x in rows], 6,
                         *[I(STORE, src=f"r{i}", ptr="p7", imm=4) for i in (0, 2)], *END])

    cases = [None, *where]
    for what, ins, log, start, late in (("served at once", I(REL, id=49, s1="r25"), (0, 19), 0, False), ("waited long for", I(ACQ, id=49, s1="r26"), (10, 18), 0, True)):
        programs = [body(ins, at, log) if at is None or 6 + at not in log else IDLE for at in cases]
        with Rig() as rig:
            o = rig.run(programs, np.zeros((len(cases), 16), np.uint8), out_len=16, cycles=1 << 12, setup=[(-1, lock_at(1), start)],
                        late=[(-1, lock_at(1), 1)] if late else [])
        o = o.view(np.uint32).astype(np.int64)
        for k, at in enumerate(cases):
            if programs[k] == IDLE:
                continue
            got = int(o[k, 1] - o[k, 0]) - (log[1] - log[0])
            if late:  # (from the first bundle that the wait held back: only conflicts of bundles issued behind it show)
                want = int(at is not None and at >= 4)
                r.equal(f"lock {what}, conflict {at} bundles from the acq: cycles lost behind the wait", got, want)
            else:
                want = 1 if at is None or -3 <= at <= 0 else 2
                r.equal(f"lock {what}, conflict {at} bundles from the rel: cycles lost", got, want)


# --- requests that a core leaves behind -------------------------------------------------------------------------------------------------------


@part
def left_behind(r: Report) -> None:
    """A request stays at its lock while its core is reset. A later lock instruction on a lock of the same tile gives it its own kind and change and takes
    it down when it is served; lock instructions on another tile's locks change nothing about it."""
    wait = assemble([movx("r26", -1), 4, I(ACQ, id=49, s1="r26"), 8, *END])
    after = {"nothing": None, "a rel of a neighbour's lock": (REL, "south", 3, 0), "rel by 2 of another own lock": (REL, "own", 2, 2),
             "rel by 0 of another own lock": (REL, "own", 2, 0)}
    # (lock 1 after the second program; after lock 1 is set to 1 and nothing runs: 0 means that the request left behind has taken it)
    want = {"nothing": (0, 0), "a rel of a neighbour's lock": (0, 0), "rel by 2 of another own lock": (2, 1), "rel by 0 of another own lock": (0, 1)}
    cores = {name: [k for k in range(32) if k % len(after) == j and (name != "a rel of a neighbour's lock" or neighbour(k, "south") is not None)]
             for j, name in enumerate(after)}
    second = [IDLE] * 32
    for name, step in after.items():
        for k in cores[name]:
            if step:
                op, way, lock, change = step
                second[k] = assemble([movx("r25", change), 4, I(op, id=FIRST[way] + lock, s1="r25"), 8, *END])
    with Rig() as rig:
        rig.run([wait] * 32, None, out_len=16, cycles=1 << 11, setup=[(-1, lock_at(i), 0) for i in range(16)])
        first = lock_values(rig)
        rig.run(second, None, out_len=16, cycles=1 << 11, setup=[(-1, lock_at(2), 1)])
        then = lock_values(rig)
        rig.run([IDLE] * 32, None, out_len=16, cycles=1 << 11, setup=[(-1, lock_at(1), 1)])
        last = lock_values(rig)
    r.arrays("lock 1 while the core waits for it", first[:, 1], np.zeros(32, np.int64), lambda k: f"core {k}")
    for name, some in cores.items():
        got = np.stack([then[some, 1], last[some, 1]], 1)
        r.arrays(f"a second program with {name}: lock 1 after it, and after it is set to 1", got, np.tile(want[name], (len(some), 1)),
                 lambda j, some=some: f"core {some[j]}")


# --- the neighbours' locks --------------------------------------------------------------------------------------------------------------------


@part
def lock_ids(r: Report) -> None:
    """Lock ids 0..15 are the locks of the south neighbour, 16..31 of the west one, 32..47 of the north one and 48..63 of the own tile."""
    for way, first in FIRST.items():
        runs = [k for k in range(32) if neighbour(k, way) is not None]
        programs = [assemble([movx("r5", k % 4 + 1), 4, I(REL, id=first + 5, s1="r5"), *END]) if k in runs else IDLE for k in range(32)]
        with Rig() as rig:
            rig.run(programs, None, out_len=64, setup=[(-1, lock_at(i), 0) for i in range(16)])
            got = lock_values(rig)
        want = np.zeros((32, 16), np.int64)
        for k in runs:
            owner = neighbour(k, way)
            assert owner is not None
            want[owner, 5] += k % 4 + 1
        r.arrays(f"ids {first}..{first + 15}: all locks of all tiles after each core's rel of lock {first + 5}", got, want, lambda k: f"the locks of core {k}")


STATUS = (0x34200, 0x34204, 0x34208, 0x3420C)  # the event status registers of the core module
EVENT_READER = assemble([movx("p7", DM), *[x for i, a in enumerate(STATUS) for x in (movx("p0", TM + a), 6, I("LDA_TM_idx_imm", dst=f"r{i}", ptr="p0", imm=0))],
                         12, *[I(STORE, src=f"r{i}", ptr="p7", imm=4) for i in range(4)], *END])


@part
def no_module(r: Report) -> None:
    """An ``acq`` or a ``rel`` with a lock id of a neighbour that does not exist (below row 2 is the memory tile) waits for ever, changes no lock, and
    raises the events of a lock stall, of the request and of an access to an unavailable lock."""
    names = events("core")
    for way in ("north", "west", "south"):
        gone = [k for k in range(32) if neighbour(k, way) is None]
        for op in ("rel", "acq"):
            ins = I(REL if op == "rel" else ACQ, id=FIRST[way] + 9, s1="r5" if op == "rel" else "r6")
            code = assemble([movx("p7", DM), movx("r5", 1), movx("r6", 0), movx("r9", 1), 8, ins, 9, I(STORE, src="r9", ptr="p7", imm=4), *END])
            with Rig() as rig:
                o = rig.run([code if k in gone else IDLE for k in range(32)], np.zeros((32, 16), np.uint8), out_len=16,
                            setup=[*[(-1, lock_at(i), 0) for i in range(16)], *[(-1, a, 0xFFFFFFFF) for a in STATUS]]).view(np.uint32)
                locks = lock_values(rig)
                status = own_registers(rig, EVENT_READER, 16)
            who = f"{op} on a module {way} of the array's edge"
            r.arrays(f"{who}: the core goes on", o[gone, 0], np.zeros(len(gone), np.uint32), lambda j, gone=gone: f"core {gone[j]} {CORES[gone[j]]}")
            r.equal(f"{who}: locks that changed", int((locks != 0).sum()), 0)
            expected = {"LOCK_STALL", "INSTR_LOCK_ACQUIRE_REQ" if op == "acq" else "INSTR_LOCK_RELEASE_REQ", "LOCK_ACCESS_TO_UNAVAILABLE"}
            watched = {e: names[e] for e in names if e in ("LOCK_STALL", "INSTR_LOCK_ACQUIRE_REQ", "INSTR_LOCK_RELEASE_REQ", "LOCK_ACCESS_TO_UNAVAILABLE")}
            r.equal(f"{who}: lock events that the event unit has seen, watched", len(watched), 4)
            for k in gone:
                seen = {e for e, n in watched.items() if status[k, n // 32] >> n % 32 & 1}
                r.equal(f"{who}, core {CORES[k]}: lock events raised", sorted(seen), sorted(expected))


# --- how long a release takes to wake a core --------------------------------------------------------------------------------------------------

NORTH_PAIRS = [(k, k + 1) for k in range(0, 32, 2)]  # (X, its north neighbour Y)


def side(first: bool, ida: int, idb: int, w1: int, w2: int) -> bytes:
    """X (first): w1 cycles, releases a, then waits for b. Y: waits for a, w2 cycles, releases b. Each logs the counter in the bundle of its rel and in the
    fourth to ninth bundle after its acq (the first ones that the wait holds back)."""
    after = [I(COUNTER, dst=f"l{j}") for j in range(1, 7)]
    rel = (I(REL, id=ida if first else idb, s1="r25"), I(COUNTER, dst="l0"))
    acq = I(ACQ, id=idb if first else ida, s1="r26")
    body = [w1, rel, 6, acq, *after] if first else [acq, *after, w2, rel]
    return assemble([movx("p7", DM), movx("r25", 1), movx("r26", -1), 8, *body, 12, *[I(STORE, src=f"r{j}", ptr="p7", imm=4) for j in range(14)], *END])


@part
def wake_up(r: Report) -> None:
    """A release wakes a waiting core in 6 or 7 cycles from the bundle of the ``rel`` to the first bundle that was held back: the waiting core asks every
    3 cycles, and a request in the cycle of the ``rel`` or one later is answered one cycle late at most. A round trip of two cores is 12 to 14 cycles plus
    their bundles; 14 is the rarest."""
    sweep = range(600, 600 + r.pick(18, 9))
    with Rig() as rig:
        for where in ("XY", "XX", "YY", "YX"):  # the modules of the locks a and b
            total: collections.Counter = collections.Counter()
            stalls: collections.Counter = collections.Counter()
            for w1 in sweep:
                for w2 in range(100, 100 + r.pick(4, 3)):
                    programs = [IDLE] * 32
                    for q, (x, y) in enumerate(NORTH_PAIRS):
                        at = lambda who, module: 48 if who == module else FIRST["north" if who == "X" else "south"]
                        programs[x] = side(True, at("X", where[0]) + 1, at("X", where[1]) + 2, w1 + q % 5, w2)
                        programs[y] = side(False, at("Y", where[0]) + 1, at("Y", where[1]) + 2, w1, w2 + q % 3)
                    o = rig.run(programs, np.zeros((32, 64), np.uint8), out_len=64, setup=[(-1, lock_at(i), 0) for i in range(16)])
                    o = o.view(np.uint32)[:, 0:14:2].astype(np.int64)
                    for x, y in NORTH_PAIRS:
                        stall = [int(o[k, 4] - o[k, 3] - 1) for k in (x, y)]
                        stalls.update(s % 3 for s in stall)
                        if min(o[y, 4] - o[y, 3], o[x, 4] - o[x, 3]) > 12:  # (both waited: now and then the array starts a core late)
                            total[int(o[y, 4] - o[x, 0] + o[x, 4] - o[y, 0])] += 1
            modules = f"lock a in {where[0]}'s tile, lock b in {where[1]}'s"
            r.equal(f"{modules}: sums of the two wake times that are not 12, 13 or 14 cycles", sorted(set(total) - {12, 13, 14}), [])
            r.equal(f"{modules}: 14 is rare: each of 12 and 13 at least twice as frequent", bool(total[14] and min(total[12], total[13]) >= 2 * total[14]), True)
            r.note(f"{modules}: sum of the two wake times {dict(sorted(total.items()))}")
            r.equal(f"{modules}: a wait of 3n or 3n + 2 cycles behind the acq (requests 3 cycles apart, answered at once or one later)", stalls[0], 0)


# --- which stores around the rel the woken one sees -------------------------------------------------------------------------------------------

STORES = {"st": "ST_dms_sts_pstm_nrm_imm", "st.s16": "ST_s16_pstm_nrm_imm", "st.s8": "ST_s8_pstm_nrm_imm"}
# how many bundles after the rel a store may be issued and still be seen for sure, by who waits: the core, the tile's DMA
SEEN_CORE = {"st": 4, "st.s16": -2, "st.s8": -2}
SEEN_DMA = {"st": 3, "st.s16": -3, "st.s8": -3}


def storing(store: str, phase: int) -> bytes:
    """Stores a word (or its low part) into each of four words, in one bundle of four, around a ``rel`` in bundle 6."""
    body = []
    for j in range(16):
        ins = [I(STORES[store], src="r9", ptr="p1", imm=4)] if j % 4 == phase else []
        body.append(tuple([*ins, I(REL, id=49, s1="r25")] if j == 6 else ins) or 1)
    return assemble([movx("p1", DM + 0x800), movx("r25", 1), movx("r9", 1), 308, *body, *END])


def loading(wait: int) -> bytes:
    """Acquires the south neighbour's lock 1 and loads 64 bytes of its memory in the fourth bundle behind the ``acq``."""
    return assemble([movx("p7", DM), movx("p1", 0x40800), movx("r26", -1), 8 + wait, I(ACQ, id=1, s1="r26"), 3, I("VLDA_dmx_lda_x_idx_imm", dst="x1", ptr="p1", imm=0),
                     12, I("VST_dmx_sts_x_idx_imm", src="x1", ptr="p7", imm=64), *END])


def seen_shares(r: Report, who: str, store: str, seen: collections.Counter, tests: collections.Counter, last: int) -> None:
    """All stores up to ``last`` bundles after the rel were seen, not all of those one bundle later."""
    shares = {n: seen[n] / tests[n] for n in sorted(tests)}
    r.note(f"{who}, {store}: share of cases that see the store issued n bundles after the rel: { {n: round(float(x), 3) for n, x in shares.items()} }")
    early = [n for n in tests if n <= last]
    r.count(f"{who} sees every {store} issued up to {last} bundles after the rel", sum(tests[n] for n in early), sum(tests[n] - seen[n] for n in early),
            [f"{store} {n} bundles after the rel: {tests[n] - seen[n]} of {tests[n]} not seen" for n in early if seen[n] != tests[n]])
    r.equal(f"{who} misses some {store} issued {last + 1} bundles after the rel", bool(tests[last + 1] and seen[last + 1] < tests[last + 1]), True)


@part
def stores_before_a_wake_up(r: Report) -> None:
    """A core that a release wakes sees every word ``st`` of the releasing core issued up to 4 bundles behind the ``rel``; an ``st.s8`` or ``st.s16`` must be
    2 bundles before it or earlier."""
    with Rig() as rig:
        for store, last in SEEN_CORE.items():
            seen: collections.Counter = collections.Counter()
            tests: collections.Counter = collections.Counter()
            for phase in range(4):
                for wait in range(3, 200, r.pick(4, 8)):
                    programs = [IDLE] * 32
                    for q, (x, y) in enumerate(NORTH_PAIRS):
                        programs[x], programs[y] = storing(store, phase), loading(wait + q % 4)
                    o = rig.run(programs, np.zeros((32, 0x900), np.uint8), out_len=128, setup=[(-1, lock_at(i), 0) for i in range(16)]).view(np.uint32)
                    for _, y in NORTH_PAIRS:
                        n = int((o[y, 16:32] != 0).sum())
                        if n < 4:  # (else the acquire came long after the release)
                            for i, at in enumerate(j - 6 for j in range(16) if j % 4 == phase):
                                tests[at] += 1
                                seen[at] += i < n
            seen_shares(r, "a woken core", store, seen, tests, last)


@part
def stores_in_the_rel_bundle(r: Report) -> None:
    """A vector store of 32 or 64 bytes may share the bundle of a ``rel`` that wakes a core, or follow it: the woken core sees it."""
    with Rig() as rig:
        for name, ins, src, words in (("vst of 32 bytes", "VST_dmw_sts_w_idx_imm", "wl1", 8), ("vst of 64 bytes", "VST_dmx_sts_x_idx_imm", "x1", 16)):
            missed, total = collections.Counter(), collections.Counter()
            for n in (0, 1, 2):
                body: list = [[] for _ in range(8)]
                body[3].append(I(REL, id=49, s1="r25"))
                body[3 + n].append(I(ins, src=src, ptr="p1", imm=0))
                code = assemble([movx("p1", DM + 0x800), movx("p2", DM + 0xC00), movx("r25", 1), I("VLDA_dmx_lda_x_idx_imm", dst="x1", ptr="p2", imm=0), 308,
                                 *[tuple(x) or 1 for x in body], *END])
                for wait in range(3, 200, r.pick(4, 16)):
                    programs = [IDLE] * 32
                    for q, (x, y) in enumerate(NORTH_PAIRS):
                        programs[x], programs[y] = code, loading(wait + q % 4)
                    data = np.zeros((32, 0x500), np.uint8)
                    data[:, 0x400:0x440:4] = 1
                    o = rig.run(programs, data, data_at=0x800, out_len=128, setup=[(-1, lock_at(i), 0) for i in range(16)]).view(np.uint32)
                    for _, y in NORTH_PAIRS:
                        total[n] += 1
                        missed[n] += int((o[y, 16:16 + words] != 1).any())
            for n in (0, 1, 2):
                r.count(f"a woken core sees a {name} {n} bundles behind the rel", total[n], missed[n])


def port_settings(rig: Rig, address: int) -> list[tuple[int, int, int]]:
    """Every core's stream switch register at ``address``, as the write that puts it back."""
    reader = assemble([movx("p7", DM), movx("p0", TM + address), 6, I("LDA_TM_idx_imm", dst="r0", ptr="p0", imm=0), 12, I(STORE, src="r0", ptr="p7", imm=4), *END])
    return [(k, address, int(x)) for k, x in enumerate(own_registers(rig, reader, 16)[:, 0])]


def dma_setup(rig: Rig) -> tuple[list[tuple], list[tuple]]:
    """(register writes before, after) a run in which the tile's MM2S 1 waits for lock 1, reads 16 bytes at 0x4800 and sends them to S2MM 1, which writes
    them to 0x8000."""
    after = [*port_settings(rig, 0x3F000 + 8), *port_settings(rig, 0x3F100 + 8)]
    acquire, valid = 1 << 12 | (-1 & 0x7F) << 5 | 1, 1 << 25  # (lock 1, at least 1, minus 1)
    before = [(-1, 0x3F100 + 8, 1 << 31), (-1, 0x3F000 + 8, 1 << 31 | 2)]
    for k, at, last in ((4, 0x4800, valid | acquire), (5, 0x8000, valid)):
        before += [(-1, 0x1D000 + 32 * k + 4 * i, w) for i, w in enumerate((at // 4 << 14 | 4, 0, 0, 0, 0, last))]
    before += [(-1, 0x1DE0C, 5), (-1, 0x1DE1C, 4)]
    return before, after


@part
def stores_before_a_dma(r: Report) -> None:
    """The tile's DMA, waiting for a lock that its core releases, sees every word ``st`` issued up to 3 bundles behind the ``rel``; an ``st.s8`` or ``st.s16``
    must be 3 bundles before it or earlier."""
    rng = r.rng()
    with Rig() as rig:
        before, after = dma_setup(rig)
        for store, last in SEEN_DMA.items():
            seen: collections.Counter = collections.Counter()
            tests: collections.Counter = collections.Counter()
            for _ in range(r.pick(24, 6)):
                programs, at = [], []
                for _ in range(32):
                    while True:  # (closer part-word stores would disturb each other)
                        when = np.sort(rng.choice(24, 4, replace=False))
                        if np.diff(when).min() >= 4:
                            break
                    body = [[I(STORES[store], src="r9", ptr="p1", imm=4)] if j in when else [] for j in range(24)]
                    body[8].append(I(REL, id=49, s1="r25"))
                    programs.append(assemble([movx("p1", DM + 0x4800), movx("r25", 1), movx("r9", 1), 200, *[tuple(x) or 1 for x in body], *END]))
                    at.append(when - 8)
                o = rig.run(programs, np.zeros((32, 16), np.uint8), data_at=0x4800, out_at=0x8000, out_len=16,
                            setup=[*[(-1, lock_at(i), 0) for i in range(16)], *before], after=after).view(np.uint32)
                for k in range(32):
                    for word, j in zip(o[k], at[k], strict=True):
                        tests[int(j)] += 1
                        seen[int(j)] += int(word & 1)
            seen_shares(r, "a waiting DMA", store, seen, tests, last)


@part
def second_writer(r: Report) -> None:
    """``st.s8`` is a read, a change and a write of the word that lasts some cycles: a word that the neighbour stores into the same place in those cycles is
    undone; stored before or after, both stay or the neighbour's covers the byte."""
    words, gap, rng = 60, 100, r.rng()
    kinds = {0x22222211: "both stay: Y's word, then X's byte", 0x33333311: "Y's word is undone", 0x22222222: "Y's word covers X's byte"}

    def code(base: int, op: str, value: int, start: int, at: list[int]) -> bytes:  # (each store with the cycle of its bundle, logged at 0x4c00)
        body, now = [], 0
        for t in at:
            body += [t - now, (I(STORES[op], src="r9", ptr="p1", imm=4), I(COUNTER, dst="l6")), 1, I(STORE, src="r12", ptr="p7", imm=4)]
            now = t + 3
        return assemble([movx("p1", base + 0x4800), movx("p7", DM + 0x4C00), movx("r9", value), start, *body, *END])

    x_code = code(DM, "st.s8", 0x11, 700, [gap * i for i in range(words)])
    with Rig() as rig:
        def run(phases: dict[int, np.ndarray]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
            """For each Y: what is in the words at the end, and by how many cycles its store came later (plus the offset of the clocks)."""
            programs = [IDLE] * 32
            for x, y in NORTH_PAIRS:
                programs[x], programs[y] = x_code, code(0x40000, "st", 0x22222222, 440, [gap * i + int(q) + 60 for i, q in enumerate(phases[y])])
            o = rig.run(programs, np.full((32, 4 * words), 0x33, np.uint8), data_at=0x4800, out_at=0x4800, out_len=0x400 + 4 * words, cycles=1 << 13).view(np.uint32)
            return {y: (o[x, :words], (o[y, 256:] - o[x, 256:]).astype(np.int32)) for x, y in NORTH_PAIRS}

        coarse = {y: np.random.default_rng(y).permutation(100)[:words] - 50 for _, y in NORTH_PAIRS}
        got = run(coarse)
        middle = {}
        for _, y in NORTH_PAIRS:
            undone_last, covered_first = coarse[y][got[y][0] == 0x22222211], coarse[y][got[y][0] == 0x22222222]
            middle[y] = int(np.median(np.r_[undone_last.max(initial=-50), covered_first.min(initial=50)]))
        count: collections.Counter = collections.Counter()
        width: collections.Counter = collections.Counter()
        mixed = 0
        for _ in range(r.pick(4, 1)):
            for word, late in run({y: middle[y] + rng.integers(-12, 13, words) for _, y in NORTH_PAIRS}).values():
                count.update(kinds.get(int(v), hex(v)) for v in word)
                first, undone, after = (late[word == v] for v in kinds)
                if len(undone) and len(first) and len(after):
                    mixed += int(first.max() > undone.min() + 1 or undone.max() > after.min() + 1)
                    width[int(undone.max() - undone.min() + 1)] += 1
    r.equal("what a word holds at the end: one of the three, and all three happen", sorted(count), sorted(kinds.values()))
    r.equal("runs in which the three outcomes overlap by more than a cycle", mixed, 0)
    r.equal("the cycles in which the neighbour's word is undone span at most 7 and in some run at least 5", bool(width and 5 <= max(width) <= 7), True)
    r.note(f"outcomes {dict(count)}; spans of the cycles in which the word is undone {dict(sorted(width.items()))}")


# --- a lock instruction behind one that waits -------------------------------------------------------------------------------------------------


@part
def behind_a_wait(r: Report) -> None:
    """An ``acq`` of an own lock that is not free, followed 1 to 3 bundles later by an ``acq`` or a ``rel`` of a neighbour's lock: the core waits, and both
    locks come out right. With a second own lock instead it goes on without the first."""
    for way, first in FIRST.items():
        for kind, ins in (("acq", I(ACQ, id=first + 2, s1="r6")), ("rel", I(REL, id=first + 2, s1="r5"))):
            runs = [k for k in range(32) if neighbour(k, way) is not None]
            got, want = [], []
            with Rig() as rig:
                for d in (1, 2, 3):
                    code = assemble([movx("p7", DM), movx("r5", 1), movx("r6", -1), 40, I(COUNTER, dst="l4"), I(ACQ, id=49, s1="r6"), *([d - 1] if d > 1 else []), ins, 9,
                                     I(COUNTER, dst="l5"), 2, I(STORE, src="r8", ptr="p7", imm=4), I(STORE, src="r10", ptr="p7", imm=4), *END])
                    owners = [neighbour(k, way) or 0 for k in runs] if way != "own" else runs
                    setup = [*[(-1, lock_at(i), 0) for i in range(16)], *[(o, lock_at(2), int(kind == "acq")) for o in owners]]
                    o = rig.run([code if k in runs else IDLE for k in range(32)], np.zeros((32, 64), np.uint8), out_len=64, setup=setup,
                                late=[(k, lock_at(1), 1) for k in runs]).view(np.int32)
                    now = lock_values(rig)
                    free(rig)
                    model = after_a_wait(first, kind, d)
                    for k, owner in zip(runs, owners, strict=True):
                        got.append((int(o[k, 1] - o[k, 0] > 100), int(now[k, 1]), int(now[owner, 2])))
                        want.append(model)
                        if way != "own":
                            r.equal(f"own, then {kind} {way}, {d} bundles later, core {k}: the core waits and both locks are right", got[-1], (1, 0, int(kind == "rel")))
                        else:
                            r.equal(f"own, then {kind} of an own lock, {d} bundles later, core {k}: the core goes on", got[-1][0], 0)
            r.arrays(f"own, then {kind} {way}: waits, own lock, other lock as the simulator", np.array(got), np.array(want), lambda j: f"case {j}")


def after_a_wait(first: int, kind: str, d: int) -> tuple[int, int, int]:
    """By the simulator: (the core waits, own lock 1, the other lock) of an acq of own lock 1 and, d bundles later, ``kind`` of lock 2 from ``first`` on."""
    values: list[int | None] = [0] * 64
    values[first + 2] = int(kind == "acq")
    unit = LockUnit(Locks(values))
    t = issue_times(d + 12, {0: (True, 49, -1), d: (kind == "acq", first + 2, -1 if kind == "acq" else 1)}, {}, unit, others={1000: (49, 1)}, limit=1400)
    return int(t[-1] > 500), int(unit.locks.values[49] or 0), int(unit.locks.values[first + 2] or 0)
