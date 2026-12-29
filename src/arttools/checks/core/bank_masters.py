"""Who gets a bank of the data memory when the core, the neighbours that see this memory, the tile's DMA channels and control packets want it in one cycle,
and what a bundle that needs several banks does while others use them."""

from __future__ import annotations

import collections
import itertools
from collections.abc import Callable, Iterator

import numpy as np

from ... import isa
from ...isa import I
from ...npu.links import ENABLE, FIFO0, MASTER, SLAVE
from ...npu.rig import CORES, DM, Rig
from ...sim import arbiter
from ...sim.arbiter import SharedBank, bank
from ..accesses import BUS, EMPTY, TM, odd, stream_header
from ..code import COUNTER, END, NOP, assemble, b, movx, movxm
from ..report import Report, part
from ..scope import START, STOP, TRACE_AT, TRACE_BYTES, C, M, decode, packets, program, routes
from ..timers import pace
from ..work import spread

# a party: its place relative to the bank's owner, the window in which it sees the owner's memory, its name in the arbiter
PARTY = {"O": (0, 0, 0x70000, ""), "S": (0, 1, 0x40000, "south"), "N": (0, -1, 0x60000, "north"), "W": (1, 0, 0x50000, "west")}
NAMES = {"O": "owner", "S": "south", "N": "north", "W": "west"}
IDLE = assemble([1, *END])
OPS = {"a": I("VLDA_dmw_lda_w_idx_imm", dst="wl4", ptr="p1", imm=0), "b": I("VLDB_dmw_ldb_idx_imm", dst="wl5", ptr="p1", imm=0)}


def address(base: int, number: int) -> int:
    """A line of bank ``number`` of the memory that is seen at ``base``."""
    return base + (number >> 1 << 14) + (number & 1) * 32 + 0x900


def order(party: str) -> int:
    """The core's number, counted from the one of the bank's owner."""
    return PARTY[party][0] * 4 + PARTY[party][1]


def cells_of(c: int, r: int, parties: str) -> list[tuple[int, int]]:
    return [(c + PARTY[p][0], r + PARTY[p][1]) for p in parties]


def groups_of(parties: str) -> Iterator[list[tuple[str, int]]]:
    """Disjoint groups of cores around a tile: (party, core)."""
    busy: set[tuple[int, int]] = set()
    for c, r in CORES:
        cells = cells_of(c, r, parties)
        if all(x in CORES and x not in busy for x in cells) and (c, r) not in busy:
            busy |= {*cells, (c, r)}
            yield [(p, CORES.index(x)) for p, x in zip(parties, cells, strict=True)]


def every(r: Report, what: str, ok: list[bool], describe: Callable[[int], str]) -> None:
    """Every one of the groups of a search is explained. No group at all is a difference too."""
    bad = [k for k, x in enumerate(ok) if not x]
    r.count(what, max(len(ok), 1), len(bad) if ok else 1, [describe(k) for k in bad[:2]] if ok else ["no group to judge"])


def logged(base: int, number: int, pattern: list[str], start: int) -> bytes:
    """Bundle j makes the accesses pattern[j] ("", "a", "b", "ab"), reads the cycle counter and stores what bundle j - 2 read."""
    code: list = [movx("p1", address(base, number)), movx("p7", DM), start]
    for j in range(len(pattern) + 2):
        x = [OPS[c] for c in pattern[j]] + [I(COUNTER, dst=f"l{j % 12}")] if j < len(pattern) else []
        code.append((*x, *([I("ST_dms_sts_pstm_nrm_imm", ptr="p7", src=f"r{2 * ((j - 2) % 12)}", imm=4)] if j >= 2 else []), *([] if x or j >= 2 else [I("NOP")])))
    return assemble([*code, *END])


# --- the core's own order ------------------------------------------------------------------------------------------------------------------------

def probe(i: int, value: str) -> tuple:
    """An lda, a vldb and a store of one address: which of the two loads see the new value tells the order of the three."""
    return (I("LDA_dms_lda_idx_imm", dst=f"r{8 + i}", ptr="p1", imm=0), I("VLDB_dmw_ldb_idx_imm", dst=f"wl{i}", ptr="p1", imm=0),
            I("ST_dms_sts_idx_imm", src=value, ptr="p1", imm=0))


@part
def own_order(r: Report) -> None:
    """A neighbour core's accesses to a bank do not move the order in which the bank serves the slots of its own core."""
    rng, step = r.rng(), pace()
    seen: dict[tuple[str, bool], np.ndarray] = {}
    pairs = 0
    with Rig() as rig:
        for party, m, own in itertools.product("SNW", range(6), (False, True)):
            if own and m not in (1, 2):
                continue
            programs, use, busy = [IDLE] * 32, [], set()
            for k, (c, row) in enumerate(CORES):
                other = cells_of(c, row, party)[0]
                if other not in CORES or {k, CORES.index(other)} & busy:
                    continue
                n, number = CORES.index(other), 1 + len(use) % 7
                busy |= {k, n}
                new = [int(x) for x in rng.integers(1, 1 << 30, 2)]
                out = [x for i in range(2) for x in (movx("p7", DM + 0x80 * i), 2, I("ST_dms_sts_idx_imm", src=f"r{8 + i}", ptr="p7", imm=0),
                                                     I("VST_dmw_sts_w_idx_imm", src=f"wl{i}", ptr="p7", imm=0x40))]
                mine = [OPS["a"]] * m if own else []  # (the positive control: the core's own accesses, between the two probes)
                programs[k] = assemble([movx("p1", address(DM, number)), movx("r0", new[0]), movx("r1", new[1]), 1200, probe(0, "r0"), 2400, *mine, probe(1, "r1"), 12,
                                        *out, *END])
                programs[n] = assemble([movx("p1", address(PARTY[party][2], number)), 2400 + step * -order(party), *([] if own else [OPS["a"]] * m), *END])
                use.append((k, new))
            o = rig.run(programs, None, out_len=256, cycles=1 << 13).view(np.uint32)
            moved = []
            for k, new in use:
                first, second = [(int(o[k, 32 * i]) == new[i], int(o[k, 32 * i + 16]) == new[i]) for i in range(2)]
                moved.append(int(first != second))
            seen[f"{party}{m}", own] = np.array(moved)
            pairs += 0 if own else len(use)
    for (key, own), moved in seen.items():
        who = f"the core itself makes {key[1]}" if own else f"its {NAMES[key[0]]} neighbour makes {key[1]}"
        r.arrays(f"a core's order moved while {who} accesses of the bank", moved, np.full(len(moved), int(own)), lambda i, key=key: f"pair {i} of {key}")
    r.note(f"{pairs} pairs of cores")


# --- up to four cores at one bank ----------------------------------------------------------------------------------------------------------------

class Player:
    """One core of the forward simulation: a bundle's accesses are up 4 places after it; the core stands until all are served."""

    def __init__(self, party: str, pattern: list[str], start: int):
        self.pattern, self.start, self.name = pattern, start, PARTY[party][3]
        self.times: list[int] = []
        self.place, self.line = -1, dict[int, int]()
        self.up: set[str] = set()

    def begin(self, now: int) -> None:
        if now >= self.start and not self.up:
            self.place += 1
            p = self.pattern[self.line.pop(self.place)] if self.place in self.line else ""
            self.up = ({self.name} if p else set()) if self.name else set(p.upper())

    def end(self, now: int) -> None:
        if now >= self.start and not self.up and len(self.times) < len(self.pattern):
            self.line[self.place + 4] = len(self.times)
            self.times.append(now)


def play(players: list[Player], shared: SharedBank, limit: int) -> None:
    for now in range(min(p.start for p in players), limit):
        for p in players:
            p.begin(now)
        if want := set().union(*(p.up for p in players)):
            who = shared.serve(want)
            for p in players:
                p.up.discard(who)
        for p in players:
            p.end(now)


Logs = list[tuple[list[str], np.ndarray]]  # per core of a group: its accesses by bundle, the cycle of every bundle


def run_duel(rig: Rig, parties: str, density: float, rng: np.random.Generator, step: int, n: int = 900) -> list[Logs]:
    """step: ``timers.pace``. The logs are on the time scale of the bank's owner, but for what the transaction did not take as long as usual."""
    programs, groups = [IDLE] * 32, []
    for g in groups_of(parties):
        number, last, group = 2 + len(groups) % 6, max(map(order, parties)), []
        for p, x in g:
            kinds = ["", "a", "b", "ab"] if p == "O" else ["", "a", "b", ""]
            pattern = [str(k) for k in rng.choice(kinds, n, p=[1 - density, density * 0.5, density * 0.25, density * 0.25])]
            programs[x] = logged(PARTY[p][2], number, pattern, 20 + step * (last - order(p)))
            group.append((x, pattern, step * order(p)))
        groups.append(group)
    o = rig.run(programs, None, out_len=4 * n, cycles=1 << 13).view(np.uint32).astype(np.int64)
    return [[(pattern, o[k] + behind) for k, pattern, behind in group] for group in groups]


def offsets_of(logs: Logs) -> list[tuple[int, ...]]:
    """The likeliest offsets of the cores' timers: no cycle has two served accesses, and what one core loses another one gets."""
    served = [np.array([t[j + 4] for j, p in enumerate(pattern[:-4]) if p]) for pattern, t in logs]
    lost = [np.array([c for j, p in enumerate(pattern[:-4]) if len(p) == 1 for c in range(t[j + 3] + 1, t[j + 4])], np.int64) for pattern, t in logs]
    may = [[0]]
    for s in served[1:]:
        clash: dict[int, int] = {}
        for reach in (150, 1500):  # (now and then a transaction starts a core some thousand cycles late: then they do not meet)
            both = [o for o in range(-reach, reach) if min(served[0][-1], s[-1] + o) - max(served[0][0], s[0] + o) > 100]
            clash = {o: int(np.isin(served[0], s + o).sum()) for o in both}
            if clash and min(clash.values()) == 0:
                break
        may.append([o for o, v in clash.items() if v == 0][:40])
    found = []
    for off in itertools.product(*may):
        at = [s + o for s, o in zip(served, off, strict=True)]
        if not any(np.isin(a, c).any() for a, c in itertools.combinations(at, 2)):
            every = np.concatenate(at)
            found.append((sum(int((~np.isin(x + o, every)).sum()) for x, o in zip(lost, off, strict=True)), off))
    return [off for _, off in sorted(found)[:60]]


def starts(parties: str, logs: Logs) -> Iterator[tuple[tuple[int, ...], tuple[int, int, int]]]:
    """The offsets of the timers and the arbiter's states (wheel, core, sides) at the start that give every bundle's cycle on every core."""
    for off in offsets_of(logs):
        times = [t + o for (_, t), o in zip(logs, off, strict=True)]
        for state in itertools.product(range(20), range(3), range(3 if "S" in parties and "N" in parties else 1)):
            for m in (60, len(times[0])):  # (a short run excludes most states)
                players = [Player(p, pattern[:m], int(t[0])) for p, (pattern, _), t in zip(parties, logs, times, strict=True)]
                end = min(int(t[m - 1]) for t in times) - 30 if m == 60 else 1 << 40
                play(players, SharedBank(*state), max(int(t[m - 1]) for t in times) + 200)
                if any(x != y for p, t in zip(players, times, strict=True) for x, y in zip(p.times, t.tolist(), strict=False) if y < end):
                    break
            else:
                yield off, state


def met(logs: Logs) -> bool:
    """Whether every core of a group lost cycles to another one: a core that started very late ran alone."""
    return all(int(t[-1] - t[0]) - len(t) + 1 > sum(p == "ab" for p in pattern) for pattern, t in logs)


def explained(job: tuple[str, Logs]) -> bool | None:
    """Whether the model gives every cycle of a group. None: no offsets of the timers let one access a cycle be served, so some core ran when the first one
    did not."""
    return next(starts(*job), None) is not None if offsets_of(job[1]) else None


DUELS = (("OS", 0.6), ("ON", 0.6), ("OW", 0.6), ("SN", 0.7), ("SW", 0.7), ("NW", 0.7), ("OSN", 0.5), ("SNW", 0.5), ("OSNW", 0.3), ("OSNW", 0.45), ("OSNW", 0.6))


@part
def cores(r: Report) -> None:
    """Two to four cores at one bank are served as a wheel of five places says, which turns with every access, over groups of masters with an order of their own
    each: one start state gives the cycle of every bundle of every core. South wins against north two times of three."""
    rng, step = r.rng(), pace()
    picked = [DUELS[0], DUELS[3], DUELS[6], DUELS[10]] if r.quick else list(DUELS)
    with Rig() as rig:
        runs = [(parties, d, run_duel(rig, parties, d, rng, step, r.pick(900, 400))) for parties, d in picked]
    jobs = [(f"{' '.join(NAMES[p] for p in parties)}, {d} accesses a bundle", parties, g) for parties, d, groups in runs for g in groups]
    result = list(spread(explained, [(parties, g) for _, parties, g in jobs]))
    used = [(j[0], x) for j, x in zip(jobs, result, strict=True) if x is not None and met(j[2])]
    every(r, "groups of cores whose every bundle one start state of the arbiter gives", [x for _, x in used], lambda k: f"{used[k][0]}, group {k}")
    few = len(used) < 0.85 * len(jobs)  # (the transaction can start a core some thousand cycles late, after the first one has ended)
    r.count("groups in which the cores ran at once: at least 85 of 100", 1, int(few), [f"{len(used)} of {len(jobs)}"] if few else [])


def first_states(logs: Logs) -> set[tuple[int, int]] | None:
    """The (wheel, sides) of the states that fit a group's duel, of the offsets of the timers that fit first (these cores load with one slot: the core's own
    order does not show)."""
    if not offsets_of(logs):
        return None
    found = next((list(x) for _, x in itertools.groupby(starts("OSN", logs), key=lambda x: x[0])), [])
    return {(wheel, sides) for _, (wheel, _, sides) in found}


@part
def new_context(r: Report) -> None:
    """The first program of a new hardware context finds a bank's wheel at place 3 of its second turn, and north first against south."""
    rng, step = r.rng(), pace()
    groups = []
    for _ in range(r.pick(3, 1)):
        with Rig() as rig:
            groups += [g for g in run_duel(rig, "OSN", 0.5, rng, step) if met(g)]
    states = [x for x in spread(first_states, groups) if x is not None]
    fresh = SharedBank()
    every(r, "groups whose duel only the state of a new context fits", [x == {(fresh.wheel, fresh.sides)} for x in states],
          lambda k: f"group {k} fits (wheel, sides) {sorted(states[k])}")
    r.equal("the default state of the simulator's arbiter (wheel, sides)", (fresh.wheel, fresh.sides), (8, 2))


def carried(job: tuple[Logs, Logs]) -> tuple[bool, bool] | None:
    """Whether the second duel starts in the state that the first one left; and whether only one state fits it."""
    one, two = job
    if not offsets_of(one) or not offsets_of(two):
        return None
    found = next(starts("OSN", one), None)
    if found is None:
        return False, False
    off, state = found
    players = [Player(p, pattern, int(t[0]) + o) for p, (pattern, t), o in zip("OSN", one, off, strict=True)]
    shared = SharedBank(*state)
    play(players, shared, max(int(t[-1]) + o for (_, t), o in zip(one, off, strict=True)) + 200)
    fit = {(wheel, sides) for _, (wheel, _, sides) in starts("OSN", two)}
    return (shared.wheel, shared.sides) in fit, len(fit) == 1


@part
def core_reset(r: Report) -> None:
    """A core reset leaves a bank's wheel and the order between south and north as they are: a second dispatch finds the bank as the first one left it."""
    rng, step = r.rng(), pace()
    jobs = []
    for _ in range(r.pick(3, 1)):
        with Rig() as rig:
            both = [run_duel(rig, "OSN", 0.5, rng, step) for _ in range(2)]
        jobs += [(one, two) for one, two in zip(*both, strict=True) if met(one) and met(two)]
    result = [x for x in spread(carried, jobs) if x is not None]
    every(r, "groups whose second duel starts where the first one ended", [x[0] for x in result], lambda k: f"group {k}")
    every(r, "groups in which one state only fits the second duel", [x[1] for x in result], lambda k: f"group {k}")


# --- DMA channels ----------------------------------------------------------------------------------------------------------------------------------

CHANNELS = {"mm2s0": (0x1DE14, 1), "mm2s1": (0x1DE1C, 2), "s2mm0": (0x1DE04, 4), "s2mm1": (0x1DE0C, 3)}  # start queue, buffer descriptor
NEAR = {"mm2s0": 0x0900, "mm2s1": 0x0940, "s2mm0": 0x0A00, "s2mm1": 0x0980, "axi": 0x0B00}  # lines of bank 0
FAR = {"mm2s0": 0x4900, "mm2s1": 0x8900, "s2mm0": 0x4920, "s2mm1": 0x8920}  # (a bank each)
CORE_LINE = 0x09C0


def descriptor(k: int, at: int, words: int, one_bank: bool, loop_on: bool = False) -> list[tuple[int, int]]:
    """A buffer descriptor's registers; one_bank: 32 bytes of every 64; loop_on: it follows itself."""
    flags = 1 << 25 | ((1 << 26 | k << 27) if loop_on else 0)
    return [(0x1D000 + 32 * k + 4 * i, w) for i, w in enumerate((at // 4 << 14 | words, 0, 15 << 13 if one_bank else 0, 8 << 13 if one_bank else 0, 0, flags))]


def ring(tiles: list[int], src: int, dst: int, reads: bool, channel: int) -> list[tuple[int, int, int]]:
    """Register writes that start both DMA channels ``channel`` of these tiles: memory at ``src`` to memory at ``dst`` over the tile's stream switch, 8 times
    8 KB."""
    port = 1 + channel
    regs = [(SLAVE + 4 * port, ENABLE), (MASTER + 4 * FIFO0, ENABLE | port), (SLAVE + 4 * FIFO0, ENABLE), (MASTER + 4 * port, ENABLE | FIFO0),
            *descriptor(4, src, 2048, reads), *descriptor(5, dst, 2048, not reads), (0x1DE04 + 8 * channel, 5 | 7 << 16), (0x1DE14 + 8 * channel, 4 | 7 << 16)]
    return [(k, a, v) for a, v in regs for k in tiles]


def outputs(ms: list[list[int]], k: int) -> list[int]:
    """The masters that carry a tile's output of every dispatch (slave DMA0): a test of MM2S 0 takes them off, or it would have to fill them too."""
    return [MASTER + 4 * i for i, v in enumerate(ms[k]) if v == ENABLE | 1 and i != 1]


def restore(ms: list[list[int]], k: int) -> list[tuple[int, int]]:
    """Stops the four channels, the sources first, and puts back the masters that a test may have changed. (Slave DMA0 stays on.)"""
    stop = [(a, v) for a in (0x1DE10, 0x1DE18, 0x1DE00, 0x1DE08) for v in (2, 0)]
    return [*stop, *[(a, ms[k][(a - MASTER) // 4]) for a in (*[MASTER + 4 * i for i in (1, 2, 3, 4)], *outputs(ms, k))]]


def first_of(master: str, rival: str, wheel: int) -> bool:
    """Whether ``master`` gets the bank before ``rival`` at this state of the upper arbiter."""
    name = {"core": "A", "sides": "south"}
    return SharedBank(wheel).serve({name.get(master, master), name.get(rival, rival)}) == name.get(master, master)


@part
def dma_places(r: Report) -> None:
    """A cycle that a core loses to a DMA channel at a bank lies in a place of the wheel that puts the channel's group before the core's (all four channels,
    against the own core and against a neighbour)."""
    n = r.pick(1200, 600)
    with Rig() as rig:
        ms = routes(rig)
        for channel, direction, party in itertools.product((1, 0), ("mm2s", "s2mm"), r.pick("OSNW", "OW")):
            name = f"{direction}{channel}"
            programs, use, busy = [IDLE] * 32, [], set()
            for k, (c, row) in enumerate(CORES):
                x = cells_of(c, row, party)[0]
                if x in CORES and x not in busy and (c, row) not in busy:
                    busy |= {x, (c, row)}
                    programs[CORES.index(x)] = logged(PARTY[party][2], 2, ["a"] * n, 20)
                    use.append((k, CORES.index(x)))
            src, dst = (0x4000, 0xC000) if direction == "mm2s" else (0xC000, 0x4000)
            setup = ring([k for k, _ in use], src, dst, direction == "mm2s", channel)
            cut = [(k, a, 0) for k, _ in use for a in outputs(ms, k)] if channel == 0 else []
            after = [(k, a, v) for k, _ in use for a, v in restore(ms, k)]
            o = rig.run(programs, None, out_len=4 * n, cycles=1 << 13, setup=[*cut, *setup], after=after).view(np.uint32).astype(np.int64)
            rival = {"O": "core", "S": "sides", "N": "sides", "W": "west"}[party]
            allowed = np.array([first_of(name, rival, w) for w in range(20)])
            wrong, total = [], 0
            for _, k in use:
                gap = np.maximum(np.diff(o[k])[3:] - 1, 0)  # (before the core's access j the bank served gap[j] of the DMA's)
                at = np.flatnonzero(np.concatenate([[True] * g + [False] for g in gap.tolist()]))
                total += len(at)
                wrong.append(min(int((~allowed[(at + w) % 20]).sum()) for w in range(20)))
            what = f"accesses of {name} against {'the own core' if party == 'O' else f'the {NAMES[party]} neighbour'} in a place the wheel excludes"
            r.arrays(what, np.array(wrong), np.zeros(len(use), int), lambda i, use=use: f"tile {CORES[use[i][0]]}")
            r.count(f"the channel {name} took cycles from the core", 1, int(total < 100), [] if total >= 100 else [f"{total} lost cycles"])


@part
def dma_costs(r: Report) -> None:
    """A DMA access to data memory is one line of up to 32 bytes, and a core that loads that line's bank in every cycle loses one cycle to it."""
    n = r.pick(1200, 800)
    load = I("VLDB_dmw_ldb_idx_imm", dst="wl5", ptr="p1", imm=0)
    with Rig() as rig:
        ms = routes(rig)
        for name, one_bank in itertools.product(CHANNELS, (True, False)):
            channel = int(name[-1])
            queue, bd = CHANNELS[name]
            other = f"{'s2mm' if name.startswith('mm2s') else 'mm2s'}{channel}"
            tiles = list(range(32))
            port = 1 + channel
            regs = [(SLAVE + 4 * port, ENABLE), (MASTER + 4 * FIFO0, ENABLE | port), (SLAVE + 4 * FIFO0, ENABLE), (MASTER + 4 * port, ENABLE | FIFO0),
                    *descriptor(bd, 0x4800, 512, one_bank), *descriptor(CHANNELS[other][1], 0xC000, 512, False),
                    (CHANNELS[other][0], CHANNELS[other][1])]
            setup = [(k, a, 0) for k in tiles for a in outputs(ms, k)] if channel == 0 else []
            code = assemble([movx("p1", DM + 0x4800), movx("p7", DM), movx("p5", TM + queue), movx("r4", bd), 40, I(COUNTER, dst="l0"),
                             I("ST_TM_idx_imm", src="r4", ptr="p5", imm=0), *[load] * n, 12, I(COUNTER, dst="l1"), 2, I("SUB", d0="r2", s0="r2", s1="r0"), 1,
                             I("ST_dms_sts_idx_imm", src="r2", ptr="p7", imm=0), *END])
            o = rig.run([code] * 32, np.zeros((32, 16), np.uint8), out_len=16, cycles=1 << 13, setup=[*setup, (-1, BUS, 1), *[(k, a, v) for a, v in regs for k in tiles]],
                        after=[(k, a, v) for k in tiles for a, v in restore(ms, k)]).view(np.uint32)
            lost = o[:, 0].astype(np.int64) - (n + 14)  # (the bundles between the two reads)
            lines = 64 if one_bank else 32
            what = f"cycles the core lost to {name}, 2 KB with {'all 64 lines in its bank' if one_bank else '32 of 64 lines in its bank'}"
            r.arrays(what, lost, np.full(32, lines), lambda k: f"tile {CORES[k]}")


# --- DMA channels and control packets together, traced into the south neighbour ------------------------------------------------------------------

AXI_ASKS = 7, 5  # a one-word packet's write can have the bank from the cycle max(control header + 7, data word + 5) on (both at the control port)
ALTERNATIVES = {  # other rules: (changed groups, the order in "dma", the order in "axi")
    "s2mm0 with s2mm1 and axi": ({"s2mm0": "axi"}, ("mm2s0", "mm2s1"), ("s2mm1", "s2mm0", "axi")),
    "dma in the other turn": ({}, ("mm2s0", "s2mm0", "mm2s1"), ("s2mm1", "", "axi", "")),
    "dma of four places": ({}, ("mm2s0", "mm2s1", "s2mm0", ""), ("s2mm1", "", "axi", "")),
    "axi of two": ({}, ("mm2s0", "mm2s1", "s2mm0"), ("s2mm1", "axi")),
    "axi of three, s2mm1 first in two": ({}, ("mm2s0", "mm2s1", "s2mm0"), ("s2mm1", "", "axi")),
    "axi of three, axi first in two": ({}, ("mm2s0", "mm2s1", "s2mm0"), ("axi", "", "s2mm1")),
    "axi of four, side by side": ({}, ("mm2s0", "mm2s1", "s2mm0"), ("s2mm1", "axi", "", "")),
}


def sinks(rig: Rig) -> list[tuple[int, int, int]]:
    """(core of a test, its south neighbour, a free stream port between them)."""
    ms, out = routes(rig), []
    for k, (c, r) in enumerate(CORES):
        if r in (3, 5):
            s = CORES.index((c, r - 1))
            n = next(n for n in range(4) if not ms[k][5 + n] and not any(v >> 30 == 2 and v & 0x7F == 15 + n for v in ms[s]))
            out.append((k, s, n))
    return out


def traced(rig: Rig, tests: list[dict], core_events: list[str], mem_events: list[str]) -> list[dict]:
    """``checks.scope.scope`` with the trace's packets going to the south neighbour's S2MM 0, so that the tile keeps all four channels. Test i ("body",
    "before", "setup", "after") runs on ``sinks(rig)[i]``; returns {"core", "mem": {event's place in the list: [cycles]}} per test."""
    ms, places = routes(rig), sinks(rig)
    word = lambda names, table: [int.from_bytes(bytes([table[x] for x in names] + [0] * (8 - len(names)))[i:i + 4], "little") for i in (0, 4)]
    on, off, programs = [(-1, BUS, 1)], [], [program([NOP] * 4)] * 32
    for t, (k, s, n) in zip(tests, places, strict=False):
        core, mem = word(core_events, C), word(mem_events, M)
        slots = 0x3F200 + 16 * (15 + n)  # (of slave North n)
        on += [(k, a, v) for a, v in ((0x3F15C, 0xC0000000), (0x3F160, 0xC0000000), (0x3F370, 1 << 24 | 31 << 16 | 1 << 8), (0x3F380, 2 << 24 | 31 << 16 | 1 << 8),
                                      (0x340D0, STOP << 24 | START << 16), (0x340D4, 1), (0x340E0, core[0]), (0x340E4, core[1]), (0x140D0, STOP << 24 | START << 16),
                                      (0x140D4, 2), (0x140E0, mem[0]), (0x140E4, mem[1]), (0x3F014 + 4 * n, 0xC0000008), (0x14000, 1 << 31))]
        on += [(s, a, v) for a, v in ((0x3F13C + 4 * n, 0xC0000000), (slots, 1 << 24 | 31 << 16 | 1 << 8), (slots + 4, 2 << 24 | 31 << 16 | 1 << 8),
                                      (0x3F004, 0xC0000008), *descriptor(15, TRACE_AT, TRACE_BYTES // 4, False), (0x1DE04, 15))]
        on += [(k, a, v) for a, v in t["setup"]]
        off += [(s, 0x1DE00, 2), (s, 0x1DE00, 0), (k, 0x340D0, 0), (k, 0x140D0, 0), (s, 0x3F004, ms[s][1]), (k, 0x3F014 + 4 * n, 0)]
        off += [(k, a, v) for a, v in t["after"]]
        programs[k] = program(t["body"], before=t["before"])
    data = np.zeros((32, 0x10000), np.uint8)
    data[:, TRACE_AT:].view(np.uint32)[:] = EMPTY
    o = rig.run(programs, data, setup=on, after=off)
    out = []
    for _, (k, s, _) in zip(tests, places, strict=False):
        p = packets(o[s, TRACE_AT:])
        c0, m0 = (int(v) for v in o[k, 0xBF00:0xBF08].view(np.uint32))
        r = {}
        for name, i, late in (("core", 1, 0), ("mem", 2, m0 - c0 - 3)):
            seen: dict[int, list[int]] = collections.defaultdict(list)
            for t, mask in decode(p[i]) if i in p else []:
                for e in range(8):
                    if mask >= 0 and mask >> e & 1:
                        seen[e].append(t - late)
            r[name] = dict(seen)
        out.append(r)
    return out


def contest_cases() -> list[dict]:
    """Which masters want bank 0, the core's loads a bundle, the two watched ones."""
    pairs = [("mm2s0", "mm2s1"), ("mm2s0", "s2mm0"), ("mm2s0", "s2mm1"), ("mm2s1", "s2mm0"), ("mm2s1", "s2mm1"), ("s2mm0", "s2mm1")]
    cases: list[dict] = [{"masters": p, "loads": n, "watch": p} for p in pairs for n in (0, 1, 2)]
    for others, watch in ((("s2mm1",), ("s2mm1", "axi")), (("s2mm1", "mm2s0"), ("mm2s0", "axi")), (("s2mm1", "s2mm0"), ("s2mm0", "s2mm1")),
                          (("s2mm1", "mm2s1"), ("s2mm1", "axi")), (("s2mm0",), ("s2mm0", "axi")), (("mm2s0", "mm2s1"), ("mm2s1", "axi"))):
        cases += [{"masters": (*others, "axi"), "loads": n, "watch": watch} for n in (1, 2)]
    return cases


def channel_route(near: tuple[str, ...]) -> list[tuple[int, int]]:
    """MM2S i -> S2MM i. Where that would tie two masters of the bank to each other, crosswise, the stream to a channel of the bank through FIFO 0 (straight
    from the other MM2S, it brings a word a cycle only)."""
    cross = any(f"mm2s{i}" in near and f"s2mm{i}" in near for i in (0, 1))
    to = [1, 2]  # (the slave that feeds S2MM 0 and S2MM 1: 1 MM2S 0, 2 MM2S 1)
    extra = []
    if cross:
        to = [2, 1]
        near_sink = 0 if "s2mm0" in near else 1
        extra = [(MASTER + 4 * FIFO0, ENABLE | to[near_sink]), (SLAVE + 4 * FIFO0, ENABLE)]
        to[near_sink] = FIFO0
    return [(MASTER + 4, ENABLE | to[0]), (MASTER + 8, ENABLE | to[1]), (SLAVE + 4, ENABLE), (SLAVE + 8, ENABLE), *extra]


def contest_test(case: dict, ms: list[list[int]], k: int, rng: np.random.Generator) -> dict:
    near = case["masters"]
    setup = [*[(a, 0) for a in outputs(ms, k)], *channel_route(near)]
    for name, (queue, bd) in CHANNELS.items():
        setup += [*descriptor(bd, (NEAR if name in near else FAR)[name], 2, False, True), (queue, bd)]
    for i, name in enumerate(case["watch"]):
        rd, axi = name.startswith("mm2s"), name == "axi"
        setup.append((0x14100 + 4 * i, rd << 31 | (not rd) << 30 | axi << 29 | (not axi) << 28 | 0xFF << 16 | NEAR[name] >> 5))
    loads = [I("VLDB_dmw_ldb_idx_imm", dst="wl5", ptr="p1", imm=0), I("VLDA_dmw_lda_w_idx_imm", dst="wl4", ptr="p1", imm=0)][:case["loads"]]
    idle = b(*loads) if loads else NOP
    before = [movxm("p1", DM + CORE_LINE)]
    if "axi" in near:  # packets of one word, apart enough that one never waits for another
        setup += [(MASTER + 4 * 3, ENABLE), (SLAVE, ENABLE), (0x3FF00, 1 << 5 | 3)]  # (event port 0: master TileControl)
        before += [movxm(f"r{4 + j}", w) for j, w in enumerate((stream_header(0), odd(NEAR["axi"]), 0xAAAA5555))]
        send = [b(I(name, src=f"r{4 + j}"), *loads) for j, name in enumerate(("MOV_st_mMStream_tlast_imm", "MOV_st_mMStream_tlast_imm", "MOV_tlast"))]
        send[2:2] = [idle] * case.get("late", 0)  # (the data word this much later than the control header)
        work = [x for _ in range(20) for x in (*send, *[idle] * int(rng.integers(16, 50)))]
    else:
        work = [idle] * 600
    after = [*restore(ms, k), (SLAVE, 0), (SLAVE + 8, 0), (SLAVE + 4 * FIFO0, 0)]
    return {"body": [*[NOP] * 20, *[idle] * 40, *work, *[idle] * 40, *[NOP] * 40], "before": before, "setup": setup, "after": after}


def contests(rig: Rig, rng: np.random.Generator, picked: list[dict]) -> list[dict]:
    """The cases with what was seen: the cycles of the watched masters' accesses in a window in which all masters want the bank."""
    ms, places = routes(rig), sinks(rig)
    for at in range(0, len(picked), len(places)):
        some = picked[at:at + len(places)]
        tests = [contest_test(c, ms, k, rng) for c, (k, _, _) in zip(some, places, strict=False)]
        for case, r in zip(some, traced(rig, tests, ["INSTR_LOAD", "PORT_TLAST_0", "PORT_RUNNING_0"], ["WATCHPOINT_0", "WATCHPOINT_1"]), strict=True):
            seen = [r["mem"].get(i, []) for i in (0, 1)]
            if not all(seen) or (case["loads"] and 0 not in r["core"]):
                case["cycles"], case["seen"], case["asks"] = (0, 0), None, []
                continue
            if case["loads"]:
                lo, hi = r["core"][0][0] + 20, r["core"][0][-1] - 20
            else:
                lo, hi = min(min(x) for x in seen) + 200, min(min(x) for x in seen) + 800
            case["cycles"] = (lo, hi)
            case["seen"] = [frozenset(t for t in x if lo <= t < hi) for x in seen]
            last, words = r["core"].get(1, []), r["core"].get(2, [])  # (the data word of each packet at the control port; the port event shows it and the header)
            case["asks"] = [max(max((w for w in words if w < t), default=t) + AXI_ASKS[0], t + AXI_ASKS[1]) for t in last]
    return picked


def explains(case: dict, delays: range | tuple[int, ...] = (0,)) -> bool:
    """Whether one start state of ``SharedBank`` gives the watched masters exactly the cycles seen. A channel wants the bank again 2 cycles after an access of its
    (2 words a descriptor), a packet's write in the cycle of ``AXI_ASKS`` or ``delays`` cycles later."""
    near, loads, asks, watch, seen = case["masters"], case["loads"], case["asks"], case["watch"], case["seen"]
    if seen is None:
        return False
    channels = [m for m in near if m != "axi"]
    lo, hi = case["cycles"]
    if "axi" not in near:
        delays = (0,)
    for delay, wheel, dma_, axi_ in itertools.product(delays, range(20), range(len(arbiter.DMA)), range(len(arbiter.AXI))):
        for first in itertools.product(range(2), repeat=len(channels)):  # (when each channel is back from the access before the window)
            shared = SharedBank(wheel, 0, 2, dma_, axi_)
            ready = {m: lo + x for m, x in zip(channels, first, strict=True)}
            packet = 0
            for t in range(lo, hi):
                want = {m for m in channels if ready[m] <= t}
                if loads:
                    want.add("A")
                if "axi" in near and packet < len(asks) and asks[packet] + delay <= t:
                    want.add("axi")
                who = shared.serve(want) if want else ""
                if who in ready:
                    ready[who] = t + 2
                packet += who == "axi"
                if (who == watch[0]) != (t in seen[0]) or (who == watch[1]) != (t in seen[1]):
                    break
            else:
                return True
    return False


def explains_instead(job: tuple[dict, str]) -> bool:
    """``explains`` with the rule of ``ALTERNATIVES[name]`` in the arbiter's place."""
    case, name = job
    saved = dict(arbiter.GROUP), arbiter.DMA, arbiter.AXI
    groups, arbiter.DMA, arbiter.AXI = ALTERNATIVES[name]
    arbiter.GROUP.update(groups)
    try:
        return explains(case, range(-4, 10))  # (another rule may want another delay)
    finally:
        arbiter.GROUP.update(saved[0])
        arbiter.DMA, arbiter.AXI = saved[1:]


def describe(c: dict) -> str:
    core = f"the core ({c['loads']} loads a bundle), " if c["loads"] else ""
    late = f", data words {c['late']} cycles late" if "late" in c else ""
    return f"{core}{', '.join(c['masters'])} at one bank, watching {' and '.join(c['watch'])}{late}"


@part
def channels_and_packets(r: Report) -> None:
    """The five groups of a bank's wheel are the core, south and north, west, MM2S 0, MM2S 1 and S2MM 0, and S2MM 1 with control packets; each group of DMA
    channels and packets has its own order. A channel asks again 2 cycles after an access, a packet's write 5 cycles after its data word, 7 after its header."""
    rng = r.rng()
    picked = contest_cases()
    late = [c | {"late": 8} for c in picked if "axi" in c["masters"] and c["loads"] == 1]  # (the data word well after the header: then its 5 cycles count)
    picked = [picked[i] for i in (0, 7, 14, 18, 22, 29)] + late[:2] if r.quick else picked + late
    with Rig() as rig:
        cases = contests(rig, rng, picked)
    ok = list(spread(explains, cases))
    every(r, "contests in which one start state of the arbiter gives every cycle of both watched masters", ok, lambda k: describe(cases[k]))
    r.count("accesses watched", 1, int(sum(sum(map(len, c["seen"])) for c in cases if c["seen"]) < 200 * len(cases)), [])


@part
def other_rules(r: Report) -> None:
    """Other rules of the lower level (S2MM 0 with S2MM 1, other turns or sizes of the two groups) do not give the cycles of the same contests."""
    rng = r.rng()
    with Rig() as rig:
        cases = contests(rig, rng, contest_cases())
    rules = [n for n in ALTERNATIVES if not r.quick or n in ("s2mm0 with s2mm1 and axi", "axi of two")]
    ok = np.array(list(spread(explains_instead, [(c, n) for n in rules for c in cases]))).reshape(len(rules), len(cases))
    for i, name in enumerate(rules):
        most = 10 if name == "s2mm0 with s2mm1 and axi" else 22
        r.count(f"{name}: explains at most {most} of the {len(cases)} contests", 1, int(ok[i].sum() > most), [f"it explains {ok[i].sum()}"] if ok[i].sum() > most else [])


@part
def rates(r: Report) -> None:
    """A 2 KB descriptor whose 64 lines lie in one bank moves 2048 bytes in 257 cycles on each channel; a core that loads that bank in every cycle leaves that rate
    to MM2S 0, MM2S 1 and S2MM 0, and S2MM 1 gets one access in 5 cycles."""
    cases = list(itertools.product(CHANNELS, (0, 1)))
    with Rig() as rig:
        ms, places = routes(rig), sinks(rig)
        tests = []
        for (near, loads), (k, _, _) in zip(cases, places, strict=False):
            setup = [*[(a, 0) for a in outputs(ms, k)], *channel_route((near,))]
            for name, (queue, bd) in CHANNELS.items():
                setup += [*descriptor(bd, (NEAR if name == near else FAR)[name], 512, True, True), (queue, bd)]
            idle = b(I("VLDB_dmw_ldb_idx_imm", dst="wl5", ptr="p1", imm=0)) if loads else NOP
            tests.append({"body": [idle] * 2500, "before": [movxm("p1", DM + CORE_LINE)], "setup": setup, "after": restore(ms, k)})
        events = [f"DMA_{n[:-1].upper()}_{n[-1]}_FINISHED_BD" for n in CHANNELS]
        results = traced(rig, tests, ["INSTR_LOAD"], events)
    for (near, loads), result in zip(cases, results, strict=True):
        done = result["mem"].get(list(CHANNELS).index(near), [])
        period = int(np.median(np.diff(done)[1:])) if len(done) > 2 else 0
        r.equal(f"cycles of 2 KB through {near}, {'the core loads the bank' if loads else 'the core idle'}", period, 320 if loads and near == "s2mm1" else 257)


# --- several banks at once ---------------------------------------------------------------------------------------------------------------------

N = 640  # bundles of a core
OWN = 0x70000
LOG_EVERY = {"O": 2, "S": 1, "N": 1, "W": 1}
INDEX = [f"{h}{i}" for i in range(9) for h in ("wl", "wh")]  # the registers with lane addresses, built by the preamble from x0 .. x8
PREAMBLE = 9 * 16 * 4  # cycles that the owner takes to build them: the neighbours wait as long
REACH, TRIES, KEPT = (60, 1500), 200_000, 500_000  # offsets of the timers beyond what ``timers.pace`` says: how far, how many to play and to keep
# what a bundle does, by its accesses: a32 / b32 / a64 / b64 loads of the lda and ldb slots, x a lookup, s4 / s32 / s64 stores
OWNER_KINDS = ["a32", "b32", "a32 b32", "a64", "b64", "a64 b64", "x", "x s4", "s4", "s32", "s64", "a64 s64", "b64 s32", "a32 b32 s4", "a64 b64 s32", "a64 b64 s64"]
NEIGHBOUR_KINDS = ["a32", "b32", "a64", "b64"]
LOADS = {"a32": ("VLDA_dmw_lda_w_idx_imm", "wl10", "A"), "b32": ("VLDB_dmw_ldb_idx_imm", "wl11", "B"), "a64": ("VLDA_dmx_lda_x_idx_imm", "x9", "A"),
         "b64": ("VLDB_dmx_ldb_x_idx_imm", "x10", "B")}
STORES = {"s4": ("ST_dms_sts_idx_imm", "r30"), "s32": ("VST_dmw_sts_w_idx_imm", "wh10"), "s64": ("VST_dmx_sts_x_idx_imm", "x11")}


def lane_banks(addresses: np.ndarray, hi: bool) -> list[tuple[str, int]]:
    """The requests of a vldb.4x: lanes 0, 1 go through port A, 2, 3 through B; lane k reads the half k & 1 of its line."""
    lanes = addresses[4:] if hi else addresses[:4]
    return sorted({("AB"[k // 2], int(bank((int(a) & -64) + 32 * (k % 2)))) for k, a in enumerate(lanes)})


def bundle_of(kind: str, party: str, lanes: dict[str, np.ndarray], rng: np.random.Generator) -> tuple[list, list[tuple[str, int]]]:
    """(instructions, requests (port, bank)) of one bundle with random addresses."""
    ins, requests = [], []
    for what in kind.split():
        region, half = int(rng.integers(1, 3)), int(rng.integers(2))
        pointer, first = f"p{region}", region * 2
        if what == "x":
            src, hi = str(rng.choice(INDEX)), bool(rng.integers(2))
            width = int(rng.choice([16, 32, 64]))
            ins.append(I(f"VLDB_4x{width}_{'hi' if hi else 'lo'}", dst="wl11", src=src))
            requests += lane_banks(lanes[src], hi)
        elif what in LOADS:
            name, dst, port = LOADS[what]
            wide = what.endswith("64")
            ins.append(I(name, dst=dst, ptr=pointer, imm=0 if wide else 32 * half))
            requests += [(port, first), (port, first + 1)] if wide else [(port, first + half)]
        else:
            name, src = STORES[what]
            wide = what == "s64"
            if what == "s4":  # (its immediate does not reach 32: p3, p4 point there)
                ins.append(I(name, src=src, ptr=f"p{region + 2 * half}", imm=0))
            else:
                ins.append(I(name, src=src, ptr=pointer, imm=0 if wide else 32 * half))
            requests += [("S", first), ("S", first + 1)] if wide else [("S", first + half)]
    if party != "O":
        requests = [(PARTY[party][3], x) for _, x in requests]
    return ins, requests


def usable(kind: str) -> bool:
    """Whether the instructions of ``kind`` fit in one bundle beside the counter read (and the log store, if they do not store)."""
    ins, _ = bundle_of(kind, "O", dict.fromkeys(INDEX, np.zeros(8, np.int64)), np.random.default_rng(0))
    try:
        isa.bundle([*ins, I(COUNTER, dst="l0")])
        if not any(w.startswith("s") for w in kind.split()):
            isa.bundle([*ins, I(COUNTER, dst="l0"), I("ST_dms_sts_pstm_nrm_imm", ptr="p7", src="r0", imm=4)])
    except ValueError:
        return False
    return True


def core_program(party: str, density: float, start: int, rng: np.random.Generator) -> tuple[bytes, list[list[tuple[str, int]]]]:
    """A core's program and the requests of its bundles to the shared banks (the owner's log stores among them)."""
    base = PARTY[party][2]
    code: list = [movx("p1", base + (1 << 14) + 0x900), movx("p2", base + (2 << 14) + 0x900), movx("p3", base + (1 << 14) + 0x920),
                  movx("p4", base + (2 << 14) + 0x920), movx("p7", OWN), movx("r30", 0)]
    lanes: dict[str, np.ndarray] = {}
    if party == "O":
        for i in range(9):
            a = OWN + (rng.integers(1, 3, 16) << 14) + 0x900 + 64 * rng.integers(0, 4, 16) + 4 * rng.integers(0, 16, 16)
            lanes[f"wl{i}"], lanes[f"wh{i}"] = a[:8], a[8:]
            for v in a.tolist():
                code += [movx("r29", v), 2, I("VPUSH_hi_32", d=f"x{i}", s1=f"x{i}", s2="r29")]
    code += [16, start if party == "O" else start + PREAMBLE]
    every, requests = LOG_EVERY[party], []
    owner_kinds = [k for k in OWNER_KINDS if usable(k)]
    for j in range(N + 4):
        ins, req = [], []
        logs = party == "O" and j % 2 == 1
        if j < N and rng.random() < density:
            kinds = NEIGHBOUR_KINDS if party != "O" else [k for k in owner_kinds if not (logs and any(w.startswith("s") for w in k.split()))]
            ins, req = bundle_of(str(rng.choice(kinds)), party, lanes, rng)
        if j < N and j % every == 0:
            ins = [*ins, I(COUNTER, dst=f"l{j % 12}")]
        back = 3 if every == 2 else 2  # (the bundle whose counter this one stores)
        if j >= back and (j - back) % every == 0 and (j - back) < N:
            ins = [*ins, I("ST_dms_sts_pstm_nrm_imm", ptr="p7", src=f"r{2 * ((j - back) % 12)}", imm=4)]
            if party == "O":
                req = [*req, ("S", int(bank((j - back) // every * 4)))]
        code.append(tuple(ins) if ins else 1)
        if j < N:
            requests.append(req)
    return assemble([*code, *END]), requests


Group = list[tuple[list[list[tuple[str, int]]], np.ndarray]]  # per core of a group: its requests by bundle, its logged cycles


def run_groups(rig: Rig, parties: str, density: float, rng: np.random.Generator, step: int) -> list[tuple[int, Group]]:
    """As many groups of ``parties`` as fit side by side: (the owner's core, the group). step: as in ``run_duel``."""
    programs, groups = [IDLE] * 32, []
    for g in groups_of(parties):
        last, members = max(map(order, parties)), []
        for p, x in g:
            programs[x], requests = core_program(p, density, 20 + step * (last - order(p)), rng)
            members.append((x, requests, p))
        owner = CORES.index((CORES[g[0][1]][0] - PARTY[parties[0]][0], CORES[g[0][1]][1] - PARTY[parties[0]][1]))
        groups.append((owner, members))
    o = rig.run(programs, None, out_len=4 * N, cycles=1 << 14).view(np.uint32).astype(np.int64)
    return [(owner, [(requests, o[k, : (N + LOG_EVERY[p] - 1) // LOG_EVERY[p]] + step * order(p)) for k, requests, p in members]) for owner, members in groups]


def single(parties: str, group: Group) -> list[np.ndarray]:
    """Per core, a number for each (bank, cycle) that one of its logged bundles with a single request used."""
    out = []
    for p, (requests, t) in zip(parties, group, strict=True):
        every = LOG_EVERY[p]
        out.append(np.array([(t[(j + 4) // every] << 3) + req[0][1] for j, req in enumerate(requests[:-4]) if len(req) == 1 and j % every == 0], np.int64))
    return out


SPAN = 1 << 15  # no difference of two cores' timers is as large


def clashes(one: np.ndarray, two: np.ndarray) -> np.ndarray:
    """bool [2 * SPAN]: at SPAN + d, whether two's timer d behind one's puts two of their singles on a bank in the same cycle."""
    table = np.zeros(2 * SPAN, bool)
    for x in range(8):
        d = np.subtract.outer(one[one & 7 == x] >> 3, two[two & 7 == x] >> 3).ravel()
        table[d[(d >= -SPAN) & (d < SPAN)] + SPAN] = True
    return table


def fits(ref: np.ndarray, u: np.ndarray, reach: int, center: int = 0) -> list[int]:
    """Offsets of the singles ``u`` within ``reach`` of ``center`` at which they overlap the singles ``ref`` and none shares a bank and cycle with one."""
    o = np.arange(center - reach, center + reach)
    both = np.minimum(ref[-1] >> 3, (u[-1] >> 3) + o) - np.maximum(ref[0] >> 3, (u[0] >> 3) + o) > 100
    found = o[both & ~clashes(ref, u)[o + SPAN]]
    return found[np.argsort(np.abs(found - center), kind="stable")].tolist()


def timer_offsets(parties: str, group: Group, reach: int, late: bool = False) -> Iterator[tuple[int, ...]]:
    """Offsets of the cores' timers to the first one's at which no bank serves two single requests in a cycle, up to ``reach`` cycles from where
    ``timers.pace`` has them (a transaction can start a core late), the nearest tuples first. A neighbour that never stood may have run after the owner. late: the
    neighbours enabled after the owner started after it had ended: the first of them is put behind it and the others fit that one."""
    used = single(parties, group)
    after = [int(group[0][1][-1] - t[0]) + 100 for _, t in group]
    behind = [k for k in range(1, len(parties)) if order(parties[k]) > order(parties[0])] if late else []
    if late and not behind:
        return
    near = []
    for k in range(1, len(parties)):
        t = group[k][1]
        if behind and k == behind[0]:
            found = [after[k]]
        elif k in behind:
            first = behind[0]
            found = fits(used[first] + (after[first] << 3), used[k], reach, after[first] + int(group[first][1][0] - t[0]))  # (they started together, whatever their timers say)
        else:
            found = fits(used[0], used[k], reach)
            if int(t[-1] - t[0]) == len(t) - 1:  # it never stood, so it ran alone: behind all the others, or before them
                found = [after[k] + REACH[1], int(group[0][1][0] - t[-1]) - REACH[1], after[k], *found]
        near.append(found)
    if not near:  # (the owner alone)
        yield (0,)
        return
    if not all(near):
        return
    # every combination of the neighbours' offsets in which no two of them clash, one neighbour after the other: (the offsets' places in ``near``)
    near_at = [np.array(x, np.int64) for x in near]
    at = np.arange(len(near_at[0]))[:, None]
    for k in range(1, len(near_at)):
        tables = [clashes(used[a + 1], used[k + 1]) for a in range(k)]
        longer = []
        for some in np.array_split(at, len(at) // 4096 + 1):
            free = np.ones((len(some), len(near_at[k])), bool)
            for a, table in enumerate(tables):
                free &= ~table[near_at[k][None] - near_at[a][some[:, a]][:, None] + SPAN]
            row, column = np.nonzero(free)
            longer.append(np.concatenate([some[row], column[:, None]], 1))
        at = np.concatenate(longer)
        at = at[np.argsort(at.sum(1), kind="stable")[:KEPT]]  # (the nearest places first)
    for row in at:
        yield 0, *(int(x[i]) for x, i in zip(near_at, row, strict=True))


def play_banks(parties: str, group: Group, off: tuple[int, ...], shared: list[SharedBank], again: bool = False) -> bool:
    """All cores forward from the arbiters' states in ``shared`` (which move): whether every logged bundle comes out in its cycle. A bundle's requests are up 4
    places after it; its core stands until every one is served. again: the other rule, that a served request is asked again as long as its core stands."""
    n = len(group)
    times = [t + o for (_, t), o in zip(group, off, strict=True)]
    every = [LOG_EVERY[p] for p in parties]
    issued, place, line = [0] * n, [-1] * n, [dict[int, int]() for _ in range(n)]
    up, served = [set[tuple[str, int]]() for _ in range(n)], [set[tuple[str, int]]() for _ in range(n)]
    now = min(int(t[0]) for t in times)
    start = [int(t[0]) for t in times]
    end = max(int(t[-1]) for t in times) + 100
    while now < end:
        wanted: dict[int, dict[str, int]] = {}
        for k in range(n):
            if now < start[k]:
                continue
            if not up[k]:
                place[k] += 1
                j = line[k].pop(place[k], None)
                if j is not None:
                    up[k] = set(group[k][0][j])
            for name, x in up[k] | served[k] if again and up[k] else up[k]:
                wanted.setdefault(x, {})[name] = k
        for x, who in wanted.items():
            name = shared[x].serve(set(who))
            k = who[name]
            if (name, x) in up[k]:
                up[k].remove((name, x))
                served[k].add((name, x))
        for k in range(n):
            if now >= start[k] and not up[k] and issued[k] < N:
                served[k].clear()
                j = issued[k]
                line[k][place[k] + 4] = j
                issued[k] += 1
                if j % every[k] == 0 and times[k][j // every[k]] != now:
                    return False
        now += 1
    return True


def copies(shared: list[SharedBank]) -> list[SharedBank]:
    return [SharedBank(x.wheel, x.core, x.sides) for x in shared]


def explain(parties: str, group: Group, shared: list[SharedBank]) -> tuple[bool, bool]:
    """(whether the model gives a group, whether the other rule does too); ``shared`` takes the states that the group leaves behind (kept if no offsets of the
    timers give every cycle)."""
    tried = set()
    for reach, late in ((REACH[0], False), (REACH[1], False), (REACH[1], True)):
        for off in itertools.islice(timer_offsets(parties, group, reach, late), TRIES):
            if off in tried:
                continue
            tried.add(off)
            moved = copies(shared)
            if play_banks(parties, group, off, moved):
                other = play_banks(parties, group, off, copies(shared), again=True)
                shared[:] = moved
                return True, other
    return False, False


def chain(job: list[tuple[str, float, Group]]) -> list[tuple[str, float, bool, bool, bool]]:
    """The groups of one tile in one hardware context, one after the other: the arbiters' states carry from dispatch to dispatch. Per group (parties, density,
    explained, explained by the other rule, every core lost cycles). The groups behind one that is not explained are left out."""
    shared = [SharedBank() for _ in range(8)]
    out = []
    for parties, density, group in job:
        ok, other = explain(parties, group, shared)
        ran = all(int(t[-1] - t[0]) > (len(t) - 1) * LOG_EVERY[p] + 20 for p, (_, t) in zip(parties, group, strict=True))
        out.append((parties, density, ok, other, ran))
        if not ok:
            break
    return out


CONFIGS = (("O", 0.8), ("OS", 0.6), ("ON", 0.6), ("OW", 0.6), ("OSN", 0.5), ("OSW", 0.5), ("ONW", 0.5), ("OSNW", 0.3), ("OSNW", 0.45), ("OSNW", 0.6))
CONTEXTS = 3


def several(r: Report, configs: tuple, contexts: int) -> None:
    rng, step = r.rng("several", len(configs[0][0]), len(configs)), pace()
    jobs = []
    for _ in range(contexts):
        with Rig() as rig:
            runs = [(parties, d, run_groups(rig, parties, d, rng, step)) for parties, d in configs]
        tiles: dict[int, list] = collections.defaultdict(list)
        for parties, density, groups in runs:
            for owner, group in groups:
                tiles[owner].append((parties, density, group))
        jobs += list(tiles.values())
    results = [x for part in spread(chain, jobs) for x in part]
    groups = sum(map(len, jobs))
    for parties, density in configs:
        mine = [x for x in results if x[:2] == (parties, density)]
        who = f"{' '.join(NAMES[p] for p in parties)}, {density} of the bundles with accesses"
        every(r, f"{who}: groups whose every logged cycle comes out", [x[2] for x in mine], lambda k, who=who: f"{who}, group {k}")
        if len(parties) > 1:
            r.count(f"{who}: groups in which every core lost cycles, at least 3 of 4", 1, int(sum(x[4] for x in mine) < 0.75 * len(mine)), [])
    r.count("groups that the rule 'a served request is asked again' explains too", len(results), sum(x[3] for x in results), [])
    r.count("groups behind one that did not come out, so their banks' states are unknown", 1, int(len(results) < groups), [f"{groups - len(results)} of {groups}"])


@part
def several_banks(r: Report) -> None:
    """The eight banks arbitrate on their own. A bundle that needs several (vldb.4x, 64-byte accesses, two accesses) asks each, a bank that has served does not
    serve again, and the core goes on when all are served. Here the owner of the banks, alone or with one neighbour."""
    several(r, r.pick(CONFIGS[:4], CONFIGS[:2]), r.pick(CONTEXTS, 1))


@part
def several_banks_three(r: Report) -> None:
    """The same with two neighbours at the banks, whose own loads wait while the owner's requests are served."""
    several(r, r.pick(CONFIGS[4:7], CONFIGS[4:5]), r.pick(CONTEXTS, 1))


@part
def several_banks_four(r: Report) -> None:
    """The same with all three neighbours at the banks, accesses in 0.3 and in 0.45 of the bundles."""
    several(r, r.pick(CONFIGS[7:9], CONFIGS[7:8]), r.pick(CONTEXTS, 1))


@part
def several_banks_four_dense(r: Report) -> None:
    """The same with accesses in 0.6 of the bundles of all four cores."""
    several(r, CONFIGS[9:], r.pick(CONTEXTS, 1))
