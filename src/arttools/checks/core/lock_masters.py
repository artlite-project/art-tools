"""Several masters at one lock: the cores that reach it and the DMA channels of its tile. A lock answers one request a cycle, releases before acquires, then
the first in a priority list, one for releases and one for acquires, that turns with every answer. ``sim.locks`` is the model. The cores log the cycles of
their bundles, the simulator runs all of them at once, and the unknown offsets of their timers and places of the lists are searched until every logged cycle
comes out."""

from __future__ import annotations

import collections
import dataclasses
import itertools
from collections.abc import Hashable, Iterable, Iterator, Sequence

import numpy as np

from ... import isa
from ...isa import I
from ...npu.links import ENABLE, FIFO0, MASTER, SLAVE
from ...npu.rig import CORE_LOCK, CORES, DM, Rig, Writes
from ...sim.locks import LOOKS, RESUME, RING, START, Issuer, Locks, LockUnit, run_together
from ..code import COUNTER, END, STORE, assemble, movx
from ..report import Report, part
from ..scope import routes
from ..timers import pace
from ..work import spread

# a core, by where it stands as seen from the lock's tile: columns and rows from the tile to it, the id of the tile's lock 0 for it, its name in the list
PARTY = {"own": (0, 0, 48, "own"), "north": (0, 1, 0, "south"), "south": (0, -1, 32, "north"), "east": (1, 0, 16, "west")}
BASE_NAMES = {first: name for _, _, first, name in PARTY.values()}
IDLE = assemble([1, *END])
TOPIC = 4  # the contested lock
OPS, PASSES = 80, 24  # lock instructions of a loop, and how often it runs
BUNDLES, DENSE = 740, 44  # logged bundles of a program that takes turns; its first lock instructions, which only tell the offsets of the timers
REACH, FAR = 150, 9000  # cycles between two timers beyond what ``timers.pace`` says: mostly, and with pauses of the transaction
UNCLEAR, MANY, FEW = 8, 1500, 40  # more offsets that fit equally well: the cores did not meet; combinations kept in a search; places of the next core
FREE = (5, 6, 7, 8, 0)  # the places of the list that no core has
Request = tuple[bool, int, int]  # acquiring, lock id, change
Side = tuple[str, int, dict[int, Request], dict[int, int]]  # party, bundles, lock instructions by bundle, bundle -> logged cycle (``timed``)
View = dict[str, dict[int, tuple[Hashable, str]]]  # per party: lock id -> (the lock, the party's name in its list)
Silent = tuple[str, int, dict[int, Request]]  # a core without a log: party, bundles, lock instructions
Places = tuple[int, int]  # of a lock's two lists: releases, acquires
VIEW: View = {p: {first + i: (i, name) for i in range(16)} for p, (_, _, first, name) in PARTY.items()}  # (the locks of one tile)


def lock_at(i: int) -> int:
    """The register of the value of lock i of a tile."""
    return CORE_LOCK + 16 * i


def all_locks(value: int) -> Writes:
    return [(-1, lock_at(i), value) for i in range(16)]


def lock_ins(acquiring: bool, i: int, change: int) -> I:
    return I("ACQ_mLockId_imm" if acquiring else "REL_mLockId_imm", id=i, s1={1: "r25", -1: "r26", 63: "r28"}[change])


def order(party: str) -> int:
    """The core's number, counted from the one of the lock's tile."""
    return PARTY[party][0] * 4 + PARTY[party][1]


def timed(log: np.ndarray, party: str, step: int) -> list[int]:
    """A core's log on the time scale of the lock's tile, but for what the transaction did not take as long as usual. step: ``timers.pace``."""
    return (log + step * order(party)).tolist()


def groups_of(parties: Sequence[str], rng: np.random.Generator) -> list[dict[str, int]]:
    """Disjoint groups of cores around a tile: party -> core."""
    busy: set[tuple[int, int]] = set()
    out = []
    for k in rng.permutation(len(CORES)):
        c, row = CORES[int(k)]
        cells = {p: (c + PARTY[p][0], row + PARTY[p][1]) for p in parties}
        if all(x in CORES and x not in busy for x in cells.values()):
            busy |= set(cells.values())
            out.append({p: CORES.index(x) for p, x in cells.items()})
    return out


# --- the search ----------------------------------------------------------------------------------------------------------------------------------

class Guess(Locks):
    """Locks whose lists stand at unknown places. ``may``: (lock, acquiring) -> how far from the simulator's start the list can have stood. At an answer
    whose winner depends on that ``choices`` decides, and the places that disagree are ruled out; a choice that is not made yet is the first one, and added."""

    def __init__(self, values: dict[Hashable, int], choices: list[tuple[int, int]]):
        super().__init__(values)
        self.choices, self.made = choices, 0
        self.may: dict[tuple[Hashable, bool], set[int]] = collections.defaultdict(lambda: set(range(9)))

    def first(self, k: Hashable, acquiring: bool, names: Sequence[str]) -> str:
        if len(names) == 1:
            return names[0]
        may, now = self.may[k, acquiring], self.places[k][acquiring]
        who = {p: min(names, key=lambda n: (p + now - RING[n]) % 9) for p in may}
        options = sorted(set(who.values()))
        if len(options) == 1:
            return options[0]
        if self.made == len(self.choices):
            self.choices.append((0, len(options)))
        name = options[self.choices[self.made][0]]
        self.made += 1
        may -= {p for p, n in who.items() if n != name}
        return name


def explained(sides: list[Side], values: dict[Hashable, int], view: View, offsets: Iterable[tuple[int, ...]], *, silent: Silent | None = None,
              places: Places | None = None) -> Locks | None:
    """The locks (behind the run) with which the simulator gives every logged cycle, for some offsets of the timers and (for the silent core) some phase;
    None if there are none. places: where the lists of lock TOPIC stand at the start, instead of a search."""
    for off in offsets:
        starts = [min(log.values()) - min(log) + o for (_, _, _, log), o in zip(sides, off, strict=True)]
        for phase in range(3) if silent else (0,):
            choices: list[tuple[int, int]] = []
            while True:
                locks: Locks = Guess(values, choices) if places is None else Locks(values)
                if places is not None:
                    locks.places[TOPIC] = list(places)
                cores = [Issuer(n, req, {}, LockUnit(locks, view[p].__getitem__), s) for (p, n, req, _), s in zip(sides, starts, strict=True)]
                extra = [] if silent is None else [Issuer(silent[1], silent[2], {}, LockUnit(locks, view[silent[0]].__getitem__), min(starts) - 60 + phase)]
                want = [{log[b] + o: b for b in log} for (_, _, _, log), o in zip(sides, off, strict=True)]
                wrong = False

                def stop(now: int) -> bool:
                    nonlocal wrong
                    done = True
                    for c, w, (_, _, _, log) in zip(cores, want, sides, strict=True):  # noqa: B023
                        b = len(c.times) - 1
                        if b >= 0 and c.times[b] == now:
                            wrong |= b in log and w.get(now) != b
                        else:
                            wrong |= now in w
                        done &= b + 1 >= c.bundles
                    return wrong or done

                run_together(cores + extra, locks, first=min(x.start for x in cores + extra), limit=1 << 16, stop=stop)
                if not wrong and all(len(c.times) == c.bundles for c in cores):
                    return locks
                while choices and choices[-1][0] + 1 == choices[-1][1]:
                    choices.pop()
                if not choices:
                    break
                choices[-1] = (choices[-1][0] + 1, choices[-1][1])
    return None


Grants = list[list[tuple[int, Hashable, int]]]  # per core: when (its own timer) a lock instruction was served, the lock, the change


def grants_of(sides: list[Side], view: View, among: int | None) -> Grants:
    """among: only so many lock instructions of each core (one is served 5 cycles before the fourth bundle after it)."""
    out: Grants = []
    for p, _, req, log in sides:
        at = np.array(sorted(log))
        then = {b: int(at[np.searchsorted(at, b + LOOKS)]) for b in itertools.islice(req, among) if b + LOOKS <= at[-1]}
        out.append([(log[x] - (x - b - LOOKS) - RESUME, view[p][req[b][1]][0], req[b][2]) for b, x in then.items()])
    return out


def broken_rules(grants: Grants, off: Sequence[int], values: dict[Hashable, int] | None) -> int:
    """How often these offsets of the timers let a lock answer twice in a cycle or, if all cores are there (``values``), an acquire come before its release."""
    bad = 0
    for k in {g[1] for core in grants for g in core}:
        a = np.array(sorted((t + o, -c) for core, o in zip(grants, off, strict=True) for t, kk, c in core if kk == k))
        bad += int((np.diff(a[:, 0]) == 0).sum()) + (int((np.cumsum(-a[:, 1]) + values[k] < 0).sum()) if values else 0)
    return bad


def near_offsets(grants: Grants, values: dict[Hashable, int] | None = None, keep: int = 12) -> tuple[int, list[tuple[int, ...]]]:
    """The offsets against the first core's, up to REACH, that break the rules least: (how often, which). keep: so many of each step go on to the next core."""
    low = 0
    found: list[tuple[int, ...]] = [(0,)]
    for j in range(1, len(grants)):
        last = j == len(grants) - 1
        near = range(-REACH, REACH + 1)
        new = [(broken_rules(grants[:j + 1], (*off, o), values if last else None), (*off, o)) for off in found for o in near]
        low = min(new)[0]
        found = [x for b, x in new if b == low][:None if last else keep]
    return low, found


def distances(sides: list[Side], view: View, among: int | None) -> dict[tuple[int, int], np.ndarray]:
    """[(i, j)][FAR + d]: how well the logs of the cores i and j fit if j's timer is d behind i's. +2 for each wait of one that ends 1 to 3 cycles after a
    release by the other (+1 a few cycles off: close lock instructions disturb each other), -6 for each cycle in which one lock serves both, +2 if d is what
    the transaction gives without a pause."""
    served, every = grants_of(sides, view, among), grants_of(sides, view, None)
    waits = []
    for p, _, req, log in sides:
        lost = {b: log[b + LOOKS] - log[b] - LOOKS for b, (acquiring, *_) in req.items() if acquiring and b in log and b + LOOKS in log}
        waits.append([(log[b + LOOKS] - RESUME, view[p][req[b][1]][0], -1) for b, n in lost.items() if n > 3])

    def count(a: list[tuple[int, Hashable, int]], b: list[tuple[int, Hashable, int]], later: Iterable[int]) -> np.ndarray:
        """How many pairs of one lock have a = b + d + x with x in ``later``, for each d."""
        n = np.zeros(2 * FAR + 1, np.int64)
        for k in {x[1] for x in a} & {x[1] for x in b}:
            d = np.subtract.outer(np.array([t for t, kk, _ in a if kk == k]), np.array([t for t, kk, _ in b if kk == k]))
            for x in later:
                y = (d - x + FAR).ravel()
                n += np.bincount(y[(y >= 0) & (y <= 2 * FAR)], minlength=2 * FAR + 1)
        return n
    out = {}
    for i, j in itertools.combinations(range(len(sides)), 2):
        rel = [[x for x in every[k] if x[2] > 0] for k in (i, j)]
        f = sum(count(waits[i], rel[1], x) + count(waits[j], rel[0], x)[::-1] for x in ((1, 2, 3), range(-4, 9))) - 6 * count(served[i], served[j], (0,))
        f[FAR - REACH:FAR + REACH + 1] += 2
        out[i, j], out[j, i] = f, f[::-1]
    return out


def far_offsets(sides: list[Side], view: View, values: dict[Hashable, int], among: int | None = None) -> list[tuple[int, ...]]:
    """The offsets that break no rule, the best by ``distances`` first: the transaction that resets the timers and starts the cores can pause for some
    thousand cycles, also twice. The cores are added in every order, each at its best places against those that are there; MANY combinations go on."""
    fit, grants, found = distances(sides, view, among), grants_of(sides, view, among), dict[tuple[int, ...], int]()
    for turn in itertools.permutations(range(len(sides))):
        if turn[0] > turn[-1]:
            continue
        some = [(0, {turn[0]: 0})]
        for j in turn[1:]:
            new, each = [], max(FEW, MANY // len(some))
            for score, at in some:
                n = np.full(2 * FAR + 1, score)
                for i, o in at.items():  # (j at x: x - o behind i)
                    n = n + np.roll(fit[i, j], o)
                new += [(int(n[x]), at | {j: int(x) - FAR}) for x in np.argpartition(-n, each)[:each]]
            some = sorted(new, key=lambda x: -x[0])[:MANY]
        for score, at in some:
            found[tuple(at[i] - at[0] for i in range(len(sides)))] = score
    return [off for off in sorted(found, key=found.__getitem__, reverse=True) if not broken_rules(grants, off, values)]


def offsets_of(sides: list[Side], view: View, values: dict[Hashable, int], among: int | None = None) -> Iterator[tuple[int, ...]]:
    """The offsets of the timers against the first core's that are worth a try."""
    yield from near_offsets(grants_of(sides, view, among), values)[1]
    yield from far_offsets(sides, view, values, among)


def told(sides: list[Side], view: View, values: dict[Hashable, int], among: int | None = None) -> list[tuple[int, ...]]:
    """The offsets if the logs tell them: a few that never break the two rules. Else none: the cores hardly met."""
    low, found = near_offsets(grants_of(sides, view, among), values)
    found = found if low == 0 else far_offsets(sides, view, values, among)
    return found if len(found) <= UNCLEAR else []


# --- cores that change one lock all the time -------------------------------------------------------------------------------------------------------

def changing(ops: list[Request], gaps: list[int], start: int, passes: int) -> tuple[bytes, dict[int, Request], list[int]]:
    """A loop of the lock instructions ``ops``, each with a look at the counter. (code, lock instructions by bundle, the bundles with a look)."""
    body: list = []
    for op, g in zip(ops, gaps, strict=True):
        body += [(lock_ins(*op), I(COUNTER, dst="l0")), 2, I(STORE, ptr="p7", src="r0", imm=4), g - 4]

    def head(at: int) -> bytes:
        return assemble([*[movx(x, v) for x, v in (("p7", DM), ("r25", 1), ("r26", -1), ("r24", passes - 1), ("p6", at))], start])

    code = head(len(head(0))) + isa.program([*body, I("JNZD", d0="r24", s0="r24", a="p6"), 5, *END], pad=False)
    at = [int(x) for x in np.cumsum([0, *([*gaps[:-1], gaps[-1] + 6] * passes)])[:-1]]
    return code + bytes(-len(code) % 16), {b: ops[j % OPS] for j, b in enumerate(at)}, at


def random_ops(rng: np.random.Generator, i: int, acquires: float) -> list[Request]:
    """+1 and -1 by turns, so that the lock stays near its first value; the -1 is an acquire or a release."""
    return [(False, i, 1) if j % 2 == 0 else (bool(rng.random() < acquires), i, -1) for j in range(OPS)]


@dataclasses.dataclass
class Contest:
    """One group of cores that changed a lock: the cores (party -> core) and what they logged."""

    cores: dict[str, int]
    sides: list[Side]
    topic: int

    @property
    def values(self) -> dict[Hashable, int]:
        return {self.topic: 30}


def silent_core(topic: int) -> Silent:
    """The east core, which asks for a value that the lock never has."""
    return "east", 5, {0: (True, PARTY["east"][2] + topic, 63)}


def contests(rig: Rig, rng: np.random.Generator, step: int, *, waits: bool = False, channel: str = "", acquires: float = 0.5, topic: int = TOPIC,
             passes: int = PASSES) -> list[Contest]:
    """One dispatch: the own, north and south core of many tiles change a lock every 7 to 9 bundles; the lock always serves them. waits: with the east core,
    which waits. step: ``timers.pace``. channel: this DMA channel of the lock's tile changes it too, with releases only (acquires 0) or by turns an acquire and a release."""
    programs, use = [IDLE] * 32, []
    late = 20 * step if waits else 900  # (the waiting core has to ask before the others begin, and the transaction can start it some thousand cycles late)
    for g in groups_of(("own", "north", "south", "east") if waits else ("own", "north", "south"), rng):
        sides = []
        for p in ("own", "north", "south"):
            ops, gaps = random_ops(rng, PARTY[p][2] + topic, acquires), rng.integers(7, 10, OPS).tolist()
            programs[g[p]], req, at = changing(ops, gaps, late + step * (1 - order(p)), passes)
            sides.append((p, req, at))
        if waits:
            programs[g["east"]] = assemble([movx("r28", 63), 8, lock_ins(True, PARTY["east"][2] + topic, 63), 20, *END])
        use.append((g, sides))
    setup, after = descriptors(rig, [g["own"] for g, _ in use], channel, acquires > 0) if channel else ([], [])
    o = rig.run(programs, None, out_len=4 * OPS * passes, cycles=1 << 16, setup=[*all_locks(30), *setup], after=after).view(np.uint32).astype(np.int64)
    if waits:  # (the waiting core's request goes on until it is served)
        rig.run([IDLE] * 32, None, out_len=64, setup=all_locks(63))
    return [Contest(g, [(p, at[-1] + 1, req, dict(zip(at, timed(o[g[p]], p, step), strict=True))) for p, req, at in sides], topic) for g, sides in use]


def contest_comes_out(job: tuple[Contest, bool]) -> bool:
    c, waits = job
    offsets = offsets_of(c.sides, VIEW, c.values)
    return explained(c.sides, c.values, VIEW, offsets, silent=silent_core(c.topic) if waits else None) is not None


def every(r: Report, what: str, ok: Sequence[bool | None], describe: str) -> None:
    """Every one of the groups of a search is explained. No group at all is a difference too."""
    bad = [k for k, x in enumerate(ok) if x is False]
    r.count(what, max(len(ok), 1), len(bad) if ok else 1, [f"{describe}, group {k}: no offsets of the timers give its cycles" for k in bad[:3]]
            if ok else [f"{describe}: no group to judge"])


@part
def three_cores(r: Report) -> None:
    """When three cores change one lock all the time, a lock answers one of them a cycle, releases first and then by its two priority lists: the simulator
    gives the cycle of every lock instruction. A fourth core that waits takes part with its refused acquires, which turn the list of the acquires too."""
    rng, step = r.rng(), pace()
    for waits, what in ((False, "three cores"), (True, "three cores, the east one waits")):
        with Rig() as rig:
            runs = [c for _ in range(r.pick(3, 1)) for c in contests(rig, rng, step, waits=waits)]
        every(r, f"{what}: groups whose every cycle the simulator gives", list(spread(contest_comes_out, [(c, waits) for c in runs])), what)


# --- cores that wake each other -----------------------------------------------------------------------------------------------------------------

def id_of(party: str, home: str, i: int) -> int:
    """Lock i of the tile of party ``home``, as ``party`` names it."""
    (c, row), (hc, hrow) = PARTY[party][:2], PARTY[home][:2]
    return {(0, 0): 48, (0, -1): 0, (0, 1): 32, (-1, 0): 16}[hc - c, hrow - row] + i


def view_of(parties: Sequence[str], locks: Iterable[tuple[str, int]]) -> View:
    """The locks as (tile, number), in every party's words."""
    return {p: {id_of(p, h, i): ((h, i), BASE_NAMES[id_of(p, h, i) - i]) for h, i in locks} for p in parties}


def random_programs(parties: Sequence[str], rng: np.random.Generator, close: bool) -> tuple[dict[str, dict[int, Request]], dict[tuple[str, int], int]]:
    """Per core the lock instructions by bundle, and the locks' first values. All start with DENSE changes of lock TOPIC that are always served (they tell
    the offsets of the timers). After them lock 10 + j is released by any core and acquired by the j-th only, lock 9 is a mutex. An order in which all of it
    can run is drawn first, so nobody waits for ever. close: 1 to 6 bundles from one of these to the next, not 4 to 8; then they disturb each other."""
    reached = {(0, 0), (0, -1), (0, 1), (-1, 0)}  # (from a core to a module that it reaches)
    seen = [p for p in parties if all((PARTY[p][0] - PARTY[q][0], PARTY[p][1] - PARTY[q][1]) in reached for q in parties)]  # (tiles that all reach)
    home = {i: str(rng.choice(seen or ["own"])) for i in (*range(10, 10 + len(parties)), 9)}
    value, todo = dict.fromkeys(home, 0), {p: list[tuple[bool, int]]() for p in parties}
    for _ in range(36 * len(parties)):
        j = int(rng.integers(len(parties)))
        p, kind = parties[j], rng.integers(4)
        if kind == 0:
            i = 10 + int(rng.choice([x for x in range(len(parties)) if x != j]))
            if value[i] < 20:
                value[i] += 1
                todo[p].append((False, i))
        elif kind == 1 and value[10 + j]:
            value[10 + j] -= 1
            todo[p].append((True, 10 + j))
        elif kind == 2:
            todo[p] += [(True, 9), (False, 9)]
    out = {}
    for p, x in todo.items():
        b, req = int(rng.integers(12)), {}
        for j in range(DENSE):
            req[b] = (bool(j % 2 and rng.integers(2)), id_of(p, "own", TOPIC), -1 if j % 2 else 1)
            b += int(rng.integers(5, 9))
        for acquiring, i in x:
            req[b] = (acquiring, id_of(p, home[i], i), -1 if acquiring else 1)
            b += int(rng.integers(1, 7) if close else rng.integers(4, 9))
        out[p] = req
    return out, {("own", TOPIC): 30} | {(home[i], i): int(i == 9) for i in home}


def stepped(req: dict[int, Request], start: int) -> bytes:
    """Every bundle reads the cycle counter and stores what the bundle two before it read."""
    code: list = [*[movx(x, v) for x, v in (("p7", DM), ("r25", 1), ("r26", -1))], start]
    for j in range(BUNDLES + 2):
        x = [lock_ins(*req[j])] if j in req else []
        x += [I(COUNTER, dst=f"l{j % 12}")] if j < BUNDLES else []
        x += [I(STORE, ptr="p7", src=f"r{2 * ((j - 2) % 12)}", imm=4)] if j >= 2 else []
        code.append(tuple(x) or 1)
    return assemble([*code, *END])


def ends(req: dict[str, dict[int, Request]], values: dict[tuple[str, int], int], rng: np.random.Generator) -> bool:
    """Whether all cores come to their end and no lock breaks, with four random starts."""
    view, first = view_of(list(req), values), dict[Hashable, int](values.items())
    for _ in range(4):
        locks = Locks(first)
        cores = [Issuer(BUNDLES, x, {}, LockUnit(locks, view[p].__getitem__), int(rng.integers(40))) for p, x in req.items()]
        run_together(cores, locks, limit=4 * BUNDLES, stop=lambda now: all(len(c.times) == BUNDLES for c in cores))  # noqa: B023
        if locks.broken or any(len(c.times) < BUNDLES for c in cores):
            return False
    return True


@dataclasses.dataclass
class Turns:
    """One dispatch of cores that take turns: programs, register writes, per group (cores, lock instructions, locks' values)."""

    code: list[bytes]
    setup: list[tuple[int, int, int]]
    groups: list[tuple[dict[str, int], dict[str, dict[int, Request]], dict[tuple[str, int], int]]]


def draw_turns(job: tuple[np.random.Generator, tuple[str, ...], bool, int]) -> Turns:
    rng, parties, close, step = job
    code, groups, setup = [IDLE] * 32, [], [(-1, lock_at(i), 0) for i in range(16)]
    last = max(map(order, parties))
    for g in groups_of(list(dict.fromkeys((*parties, "own"))), rng):
        while True:
            req, values = random_programs(parties, rng, close)
            if all(x and max(x) < BUNDLES - LOOKS for x in req.values()) and (not close or ends(req, values, rng)):
                break
        for p in parties:
            code[g[p]] = stepped(req[p], 100 + step * (last - order(p)) + int(rng.integers(20)))
        setup += [(g[h], lock_at(i), v) for (h, i), v in values.items() if v]
        groups.append((g, req, values))
    return Turns(code, setup, groups)


Logged = tuple[list[Side], dict[Hashable, int], View]  # a group whose cores all came to their end


def run_turns(rig: Rig, t: Turns, step: int) -> list[Logged]:
    o = rig.run(t.code, np.zeros((32, 4 * BUNDLES), np.uint8), out_len=4 * BUNDLES, cycles=1 << 13, setup=t.setup).view(np.uint32).astype(np.int64)
    rig.run([IDLE] * 32, None, out_len=64, setup=all_locks(63))  # (a core that hangs keeps its request at the lock: it is served now)
    return [([(p, BUNDLES, req[p], dict(enumerate(timed(o[g[p]], p, step)))) for p in req], dict(values), view_of(list(req), values))
            for g, req, values in t.groups if all(o[g[p], -1] for p in req)]


def turns_come_out(job: tuple[Logged, bool]) -> bool | None:
    """None: a core started so late that many offsets are possible, and none of those that were tried gives the logs."""
    (sides, values, view), close = job
    among = DENSE if close else None
    if explained(sides, values, view, offsets_of(sides, view, values, among)) is not None:
        return True
    return False if told(sides, view, values, among) else None


def take_turns(r: Report, kinds: tuple[tuple[str, ...], ...], *, close: bool, dispatches: int) -> None:
    step = pace()
    for parties in kinds:
        who = " and ".join([", ".join(parties[:-1]), parties[-1]]) + " core"
        jobs = [(r.rng("turns", *parties, int(close), k), parties, close, step) for k in range(dispatches)]
        drawn = list(spread(draw_turns, jobs))
        with Rig() as rig:
            logged = [x for t in drawn for x in run_turns(rig, t, step)]
        ok = list(spread(turns_come_out, [(x, close) for x in logged]))
        every(r, f"{who}: groups whose every bundle comes out in the simulator's cycle", ok, who)
        total = sum(len(t.groups) for t in drawn)
        # (a core of a close program can wait for ever with other starts than those it was drawn with)
        share = 0.75 if close else 0.9
        few = ok.count(True) < share * total
        r.count(f"{who}: groups that ran to their end and whose logs tell the timers' offsets, at least {share:.0%}", 1, int(few),
                [f"{ok.count(True)} of {total}"] if few else [])
        r.note(f"{who}: {ok.count(True)} of {total} groups exact, {ok.count(None)} unclear, {sum(len(s[2]) for x in logged for s in x[0])} lock instructions")


PAIRS = (("own", "north"), ("own", "south"), ("own", "east"), ("north", "south"))
MORE = (("own", "north", "south"), ("own", "north", "south", "east"))


@part
def two_cores(r: Report) -> None:
    """Two cores that wake each other through locks and take turns with a mutex, a lock instruction every 4 to 8 bundles, run to the cycle of every bundle
    as ``sim.locks`` says."""
    take_turns(r, r.pick(PAIRS, PAIRS[:1]), close=False, dispatches=r.pick(12, 1))


@part
def three_and_four_cores(r: Report) -> None:
    """The same with three and four cores at the locks."""
    take_turns(r, r.pick(MORE, MORE[1:]), close=False, dispatches=r.pick(12, 1))


@part
def close_two_cores(r: Report) -> None:
    """Two cores whose lock instructions are 1 to 6 bundles apart, so that the requests of one core disturb each other while the other core asks for the
    same locks, run to the cycle of every bundle as ``sim.locks`` says: a send ends with its first answer, also for requests that another master kept from
    being answered."""
    take_turns(r, r.pick(PAIRS, PAIRS[:1]), close=True, dispatches=r.pick(12, 1))


@part
def close_three_cores(r: Report) -> None:
    """The same with three cores."""
    take_turns(r, MORE[:1], close=True, dispatches=r.pick(24, 1))


@part
def close_four_cores(r: Report) -> None:
    """The same with four cores."""
    take_turns(r, MORE[1:], close=True, dispatches=r.pick(24, 1))


# --- where the lists stand ------------------------------------------------------------------------------------------------------------------------

def fitting_places(c: Contest) -> list[list[int]]:
    """The places at which the lists (releases, acquires) of the contested lock can have stood before the contest."""
    locks = explained(c.sides, c.values, VIEW, offsets_of(c.sides, VIEW, c.values))
    if not isinstance(locks, Guess):
        return [[], []]
    return [sorted((START + x) % 9 for x in locks.may[c.topic, acquiring]) for acquiring in (False, True)]


def first_contests(r: Report, topics: list[int]) -> None:
    """The first contest of a new hardware context, one context for each of these locks: which places of its lists it can have started from."""
    rng, step = r.rng(topics[0]), pace()
    runs = []
    for topic in topics:
        with Rig() as rig:
            runs.append(contests(rig, rng, step, topic=topic))
    places = list(spread(fitting_places, [c for some in runs for c in some]))
    at = 0
    for topic, some in zip(topics, runs, strict=True):
        each, at = places[at:at + len(some)], at + len(some)
        fit = [sorted(set(range(9)).intersection(*(x[k] for x in each))) for k in (0, 1)]
        r.equal(f"lock {topic}: places that fit all {len(some)} first contests (releases, acquires)", fit, [[START], [START]])


@part
def new_context(r: Report) -> None:
    """In a new hardware context both priority lists of a lock stand as the simulator starts them: the core south of the tile first, then the own core, the
    north one, the east one and the DMA channels. Locks 0 to 7."""
    first_contests(r, r.pick(list(range(8)), [0, TOPIC]))


@part
def new_context_high_locks(r: Report) -> None:
    """The same for locks 8 to 15."""
    first_contests(r, r.pick(list(range(8, 16)), [8, 15]))


def carried(job: tuple[Contest, Contest]) -> tuple[bool, bool, bool]:
    """Two dispatches of one context: whether the first comes out from the start of a new context; whether the second comes out from where the first left the
    lists; whether it does from the start of a new context too, though the lists have moved."""
    one, two = job
    fresh = (START, START)
    first = explained(one.sides, one.values, VIEW, offsets_of(one.sides, VIEW, one.values), places=fresh)
    if first is None:
        return False, False, False
    left = (first.places[one.topic][0], first.places[one.topic][1])
    offsets = list(offsets_of(two.sides, VIEW, two.values))
    second = explained(two.sides, two.values, VIEW, offsets, places=left) is not None
    return True, second, left != fresh and explained(two.sides, two.values, VIEW, offsets, places=fresh) is not None


@part
def core_reset(r: Report) -> None:
    """A core reset moves neither of a lock's two priority lists: a second dispatch finds them as the first one left them, not as a new context has them."""
    jobs, step = [], pace()
    for k in range(r.pick(3, 1)):
        with Rig() as rig:  # (the same groups twice; 23 passes: the number of answers is no multiple of 9)
            one, two = (contests(rig, r.rng("groups", k), step, passes=p) for p in (23, PASSES))
        jobs += list(zip(one, two, strict=True))
    result = list(spread(carried, jobs))
    every(r, "groups whose first dispatch comes out from the start of a new context", [x[0] for x in result], "first dispatch")
    every(r, "groups whose second dispatch comes out from where the first one left the lists", [x[1] for x in result], "second dispatch")
    both = sum(x[2] for x in result)  # (a contest whose cores hardly met fits both)
    r.count("groups whose second dispatch does not come out from the start of a new context, at least 3 of 4", 1, int(both > len(jobs) / 4), [f"{both} of {len(jobs)} do"])


# --- DMA channels ------------------------------------------------------------------------------------------------------------------------------------

CHANNELS = ("s2mm0", "s2mm1", "mm2s0", "mm2s1")


def descriptors(rig: Rig, cores: list[int], channel: str, acquiring: bool, words: int = 44) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """(register writes before, after): the DMAs of these tiles copy ``words`` from 0x8000 to 0xc000 again and again, through the FIFO of the stream switch;
    two descriptors of ``channel`` by turns: +1 and -1 releases of the contested lock, or -1 acquire and +1 release. After: the channels stop."""
    def bd(k: int, at: int, rel: int, acq: int, then: int | None) -> list[tuple[int, int]]:
        w5 = 1 << 25 | (rel & 0x7F) << 18 | TOPIC << 13 | (1 << 12 | (acq & 0x7F) << 5 | TOPIC if acq else 0) | (0 if then is None else 1 << 26 | then << 27)
        return [(0x1D000 + 32 * k + 4 * i, w) for i, w in enumerate((at // 4 << 14 | words, 0, 0, 0, 0, w5))]

    ms = routes(rig)
    first, second = ((0, -1), (1, 0)) if acquiring else ((1, 0), (-1, 0))
    tx, rx = ((first, second), ((0, 0), (0, 0)))[:: 1 if channel.startswith("mm2s") else -1]
    out, into = 1 + (channel != "mm2s0"), 1 + (channel != "s2mm0")  # (the ports of the DMA's channels in the stream switch: 1 and 2)
    regs = [(MASTER + 4 * (3 - into), 0), (SLAVE + 4 * out, ENABLE), (MASTER + 4 * FIFO0, ENABLE | out), (SLAVE + 4 * FIFO0, ENABLE),
            (MASTER + 4 * into, ENABLE | FIFO0),
            *bd(4, 0x8000, *tx[0], 6), *bd(6, 0x8000, *tx[1], None), *bd(5, 0xC000, *rx[0], 7), *bd(7, 0xC000, *rx[1], None),
            (0x1DE04 + 8 * (into - 1), 5 | 255 << 16), (0x1DE14 + 8 * (out - 1), 4 | 255 << 16)]  # (each queue runs its first descriptor 256 times)
    # MM2S channel 0 brings the results out after the run: its way out is cut for the copies
    ways = {k: [MASTER + 4 * i for i, v in enumerate(ms[k]) if v == ENABLE | 1 and i != 1] if out == 1 else [] for k in cores}
    before = [(k, a, 0) for k in cores for a in ways[k]] + [(k, a, v) for a, v in regs for k in cores]
    stop = [(a, v) for a in (0x1DE10, 0x1DE18, 0x1DE00, 0x1DE08) for v in (2, 0)]
    off = [(SLAVE + 8, 0), (SLAVE + 4 * FIFO0, 0)]
    after = [(k, a, v) for k in cores
             for a, v in (*stop, *off, *((x, ms[k][(x - MASTER) // 4]) for x in (*(MASTER + 4 * i for i in (1, 2, FIFO0)), *ways[k])))]
    return before, after


def cycles_unexplained(up: dict[int, list[tuple[int, bool]]], won: dict[int, int], end: int, *, place: int, acquires: bool, most: int = 2) -> int:
    """The cycles that nothing explains if the channel is at this place of the list. up: cycle -> (place, acquiring) of the cores' requests; won: cycle ->
    the place of the core that was served. A state is: the places of the lock's two lists, whether an acquire and a release of the channel are up, how many
    acquires it is ahead (0 to ``most``: the acquire of a descriptor can overtake the release of the one before), and the cycles since its last acquire (if it
    only releases: since its last release), up to ``rest``, the least distance of two of these. The set of the states that are possible is one number with a bit
    per state, so that all of them take a cycle at once."""
    rest = 30 if acquires else 18
    cycles = rest + 1
    # the distance of the bits of two states that differ by one in a coordinate
    ahead, rel_up, acq_up, acq_place, rel_place = cycles, cycles * (most + 1), cycles * (most + 1) * 2, cycles * (most + 1) * 4, cycles * (most + 1) * 36
    size = 9 * rel_place

    def where(step: int, n: int, values: Iterable[int]) -> int:
        """All states in which the coordinate of this step (of n values) is one of ``values``."""
        block = sum(((1 << step) - 1) << step * v for v in values)
        return block * (((1 << size) - 1) // ((1 << step * n) - 1))

    full = (1 << size) - 1
    rested = where(1, cycles, [rest])
    young = full ^ rested
    behind, some_ahead = where(ahead, most + 1, range(most)), where(ahead, most + 1, range(1, most + 1))
    no_rel, no_acq = where(rel_up, 2, [0]), where(acq_up, 2, [0])
    combos = ((0, 0), (0, 1), (1, 0), (1, 1)) if acquires else ((0, 0), (0, 1))
    of = {(a, b): where(acq_up, 2, [a]) & where(rel_up, 2, [b]) for a, b in combos}
    lasts = {step: where(step, 9, [8]) for step in (acq_place, rel_place)}
    answers: dict[tuple, tuple[int, int, int]] = {}
    now, bad = full, 0
    for t in range(min(up), end):
        states = (now & young) << 1 | now & rested
        if acquires:  # (an acquire comes up, then a release, which may make room for another acquire in the same cycle)
            states |= ((states & no_acq & behind & rested) >> rest) << (acq_up + ahead)
            states |= (states & no_rel & some_ahead) << (rel_up - ahead)
            states |= ((states & no_acq & behind & rested) >> rest) << (acq_up + ahead)
        else:
            states |= ((states & no_rel & rested) >> rest) << rel_up
        cores, winner, then = up.get(t, []), won.get(t), 0
        for acq, rel in combos:
            if not (cores or acq or rel):
                then |= states & of[0, 0]
                continue
            key = (tuple(cores), acq, rel, winner)
            if key not in answers:  # (the list's coordinate that the answer turns, the places from which it goes to who got it, what stays up)
                who = [*cores, *([(place, True)] * acq), *([(place, False)] * rel)]
                acquiring = all(k for _, k in who)
                names = [p for p, k in who if k == acquiring]
                step = acq_place if acquiring else rel_place
                at = [x for x in range(9) if min(names, key=lambda p: (x - p) % 9) == (place if winner is None else winner)]
                left = (acq, rel) if winner is not None else (0, rel) if acquiring else (acq, 0)
                answers[key] = (step, where(step, 9, at), (left[0] - acq) * acq_up + (left[1] - rel) * rel_up)
            step, mask, move = answers[key]
            got = states & of[acq, rel] & mask
            if got:
                last = got & lasts[step]  # (a list at place x goes to x + 1)
                got = (got ^ last) << step | last >> 8 * step
                then |= got << move if move >= 0 else got >> -move
        if not then:
            bad += 1
            then = full
        now = then
    return bad


def requests_of(sides: list[Side], off: tuple[int, ...]) -> tuple[dict[int, list[tuple[int, bool]]], dict[int, int], int]:
    """(cycle -> the cores' requests that are up, cycle -> who was served, the first core's end): see ``cycles_unexplained``."""
    up: dict[int, list[tuple[int, bool]]] = collections.defaultdict(list)
    won: dict[int, int] = {}
    last = []
    for (p, _, req, log), o in zip(sides, off, strict=True):
        at, name = sorted(log), RING[PARTY[p][3]]
        for b, then in itertools.pairwise(at):
            asked = log[b] + o
            granted = log[then] + o - (then - b) - 1 if then - b > LOOKS else asked  # (one stall, and one for every cycle it had to wait)
            for t in range(asked, granted + 1):
                up[t].append((name, req[b][0]))
            won[granted] = name
        last.append(log[at[-1]] + o)
    return up, won, min(last)


def excluded(job: tuple[Contest, tuple[int, ...], bool, int]) -> list[int] | None:
    """For each of the places: how often the logs exclude it (the offsets of the timers that exclude least). None: the logs do not tell the offsets."""
    c, places, acquires, most = job
    found = told(c.sides, VIEW, c.values)
    each = []
    for off in found:
        up, won, end = requests_of(c.sides, off)
        each.append([cycles_unexplained(up, won, end, place=x, acquires=acquires, most=most) for x in places])
    return min(each, key=sum) if each else None


def channel_runs(r: Report, acquires: bool, dispatches: dict[str, int]) -> dict[str, list[Contest]]:
    """The contests of three cores, with a DMA channel of the lock's tile taking part, for each channel of ``dispatches``."""
    runs, step = {}, pace()
    with Rig() as rig:
        for channel, n in dispatches.items():
            rng = r.rng(channel, int(acquires))
            runs[channel] = [c for _ in range(n) for c in contests(rig, rng, step, channel=channel, acquires=float(acquires))]
    return runs


def judged(r: Report, channel: str, places: tuple[int, ...], results: list[list[int] | None]) -> dict[int, int]:
    """place -> how often the logs exclude it, over all groups; the channel's own place (the first of ``places``) is never excluded."""
    some = [x for x in results if x is not None]
    total = dict(zip(places, np.array(some).sum(0).tolist() if some else [0] * len(places), strict=True))
    r.count(f"{channel}: groups whose logs tell the timers' offsets, at least 9 of 10", 1, int(len(some) < 0.9 * len(results) or not some),
            [f"{len(some)} of {len(results)}"] if len(some) < 0.9 * len(results) or not some else [])
    r.equal(f"{channel}: cycles that nothing explains if the channel is at its place {RING[channel]}", total[RING[channel]], 0)
    r.note(f"{channel}: cycles that exclude a place {total}, {results.count(None)} of {len(results)} groups unclear")
    return total


def above(channel: str) -> tuple[int, ...]:
    """The places that the releases have to exclude: those behind the channel's own, counted from 5 up. A place below the right one is never excluded: a
    request that loses looks like one that came later."""
    return FREE[FREE.index(RING[channel]) + 1:]


@part
def channel_releases(r: Report) -> None:
    """The four DMA channels have places of their own in a lock's priority list, behind the cores S2MM 0, S2MM 1, MM2S 0 and MM2S 1: what three cores see
    while a channel releases the lock never excludes its place, and excludes the free places that it could else be taken for."""
    runs = channel_runs(r, False, dict.fromkeys(CHANNELS, r.pick(3, 1)))
    places = {c: (RING[c], *above(c)) for c in runs}
    results = list(spread(excluded, [(c, places[channel], False, 2) for channel, some in runs.items() for c in some]))
    at = 0
    for channel, some in runs.items():
        mine, at = results[at:at + len(some)], at + len(some)
        total = judged(r, channel, places[channel], mine)
        for place in above(channel):
            r.equal(f"{channel}: the releases exclude place {place}", total[place] > 0, True)


@part
def channel_acquires(r: Report) -> None:
    """The same places explain what the cores see while a channel acquires and releases the lock, if the acquire of its next descriptor can come up before the
    release of the one before has been answered, up to 2 acquires ahead. With at most 1, as if a channel asked in the order of its descriptors, they do
    not."""
    runs = channel_runs(r, True, {c: r.pick(16 if c == "mm2s0" else 8, 2) for c in CHANNELS})  # (MM2S 0's acquires exclude the fewest places)
    results = list(spread(excluded, [(c, (RING[channel],), True, 2) for channel, some in runs.items() for c in some]))
    at = 0
    for channel, some in runs.items():
        mine, at = results[at:at + len(some)], at + len(some)
        judged(r, channel, (RING[channel],), mine)
    some = [(channel, c) for channel, some in runs.items() for c in some[:16]]
    in_order = list(spread(excluded, [(c, (RING[channel],), True, 1) for channel, c in some]))
    short = collections.Counter(channel for (channel, _), x in zip(some, in_order, strict=True) if x is not None and x[0] > 0)
    r.equal("groups that nothing explains with at most 1 acquire ahead exist", sum(short.values()) > 0, True)
    r.note(f"{sum(short.values())} of {len(some)} groups need 2 acquires ahead: {dict(short)}")
