"""When an instruction reads each operand and when each of its results is there, in cycles, and the two bypass networks that shorten it.

An instruction issued at time t reads an operand of cycle u at time t + u - 1; its result of cycle c is there for reads from time t + c on, one earlier for a
reader on the same network. Nothing waits for a result: a read before it has landed gets the old value. So a result is read d bundles after the instruction, and
an operand written d bundles before or after it, and what comes out is the old value or the new one: every distance has to give what the cycles of the
instruction data say. The simulator picks the states on which the two differ."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import AUX, AUX2, BLOCK, OFF, PER_CORE, blank, get, put, randomize, window
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import machine
from ..cases import RUNNABLE, Case
from ..conflicts import conflict
from ..leaves import leaves_of
from ..report import Report, part
from ..sweep import simulate_code
from ..work import spread
from .dependences import CASCADE, SIZES, another, candidates, no_effect, operand_cases, roles, simulated

DMAX = 14  # bundles from the instruction to a reader of its result
OFFSETS = range(-8, 14)  # bundles from a writer of an operand to the instruction; negative: the writer comes after it
HALF = PER_CORE // 2  # states of one distance: two distances share a core
BATCH = 1 << 15  # tests of one use of the NPU
NOP = isa.program([1], pad=False)
TIMED = [n for n in RUNNABLE + sorted(CASCADE) if not n.startswith(("NOP", "PADDXM"))]  # (paddxm steps sp, which a state does not hold)
# r30 of a sliding-window load is two operands: the continuation mask (bits 5-0) read in cycle 1, the window's start (bits 8-6) in cycle 7
FIELDS = {(n, role): bits for n in ("VLDB_FILLX_512", "VLDB_POPX_512") for role, bits in (("conf_e1", 0x3F), ("conf_e7", 0x1C0))}


# --- moving a part of a register -------------------------------------------------------------------------------------------


def is_vector(leaf: str) -> bool:
    return leaf[0] == "w" or (leaf in OFF and OFF[leaf][1] == 64)


def whole(leaf: str) -> tuple[int, int]:
    """(place, size) in a state of the register that a move of the leaf writes."""
    if leaf[0] == "w":
        return OFF["x" + leaf[2:]]
    return OFF["q" + leaf[2:]] if leaf[0] == "q" else OFF[leaf]


def mover(dst: str, src: str) -> I | None:
    """A move of the mv slot; None if the slot has none for the two."""
    try:
        if is_vector(dst):
            x = {r: "x" + r[2:] if r[0] == "w" else r for r in (dst, src)}
            return I("VMOV_alu_mv_mv_x", dst=x[dst], src=x[src])
        if dst[0] == "q":
            return I("VMOV_alu_mv_mv_q", dst="q" + dst[2:], src="q" + src[2:])
        if dst[:2] in ("el", "eh"):
            return I(f"MOV_alu_mv_mv_mv_e_mv_r_to_{dst[:2]}", dst=dst, src=src)
        if src[:2] in ("el", "eh"):
            return I(f"MOV_alu_mv_mv_mv_e_mv_{src[:2]}_to_r", dst=dst, src=src)
        return I("MOV_alu_mv_mv_mv_scl", dst=dst, src=src)
    except AssertionError:
        return None


def stored(leaf: str) -> tuple[I, int] | None:
    """A store of the leaf's register, and where in the state its bytes land."""
    if is_vector(leaf):
        r = "x" + leaf[2:] if leaf[0] == "w" else leaf
        n = {"x": "VST_dmx_sts_x_spill", "b": "VST_dmx_sts_bm_spill"}.get(r[0], "VST_dmx_sts_fifohl_spill")
        return I(n, src=r, imm=AUX2 - BLOCK), AUX2 + (32 if leaf[:2] == "wh" else 0)
    if leaf[0] == "q":
        return I("ST_dmv_sts_q_spill", src="q" + leaf[2:], imm=AUX2 - BLOCK), AUX2 + (8 if leaf[1] == "h" else 0)
    if leaf in isa.CLASSES["OP_mSclSt"]:
        return I("ST_dms_sts_spill", src=leaf, imm=AUX + 4 - BLOCK), AUX + 4
    return None


def loaded(leaf: str) -> tuple[I, int] | None:
    """A load of the leaf's register, and where in the state it loads from."""
    if is_vector(leaf):
        r = "x" + leaf[2:] if leaf[0] == "w" else leaf
        n = {"x": "VLDA_dmx_lda_x_spill", "b": "VLDA_dmx_lda_bm_spill"}.get(r[0], "VLDA_dmx_lda_fifohl_spill")
        return I(n, dst=r, imm=AUX2 - BLOCK), AUX2
    if leaf[0] == "q":
        return I("LDA_dmv_lda_q_spill", dst="q" + leaf[2:], imm=AUX2 - BLOCK), AUX2
    if leaf in isa.CLASSES["OP_mLdaScl"]:
        return I("LDA_dms_lda_spill", dst=leaf, imm=AUX + 4 - BLOCK), AUX + 4
    return None


def spare(leaf: str, busy: set[str]) -> str:
    """A register of the leaf's shape that nothing uses."""
    if is_vector(leaf):
        return next(f"wl{i}" for i in range(12) if not {f"wl{i}", f"wh{i}"} & busy)
    if leaf[0] == "q":
        return next(f"ql{i}" for i in range(4) if not {f"ql{i}", f"qh{i}"} & busy)
    return next(f"r{i}" for i in range(31, -1, -1) if f"r{i}" not in busy)


def cycle(i: I, role: str) -> tuple[int, str]:
    c, net = isa.cycles(i.name, i.ops)[role]
    assert c is not None, (i.name, role)
    return c, net


# --- the tests of one instruction ------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Group:
    """Tests of one instruction, a core each: first its results without a reader or writer (``refs`` cores), then two distances a core."""

    codes: list[list[bytes]]  # per core: the code of its 16 places
    states: list[np.ndarray]  # per core [16, BLOCK]
    refs: int
    look: np.ndarray  # the bytes that tell
    at: np.ndarray  # where the references have them (a reader takes them elsewhere)
    # (the references' results at ``at`` [refs, 16, n], a distance) -> what has to be there [16, n]
    expect: Callable[[np.ndarray, int], np.ndarray]
    old_new: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]  # (the references' results) -> what each value gives
    distances: list[int]
    describe: Callable[[int, str], str]  # (a distance, what came) -> a line
    counter: bool = False  # the new value counts on: only whether a value is the old one tells
    ports: frozenset[int] = frozenset()  # distances whose writer lands in the cycle of a result: the ports decide, as the cycle-level simulator says


class Candidates:
    """States of one instruction with its results by the simulator, as many as it takes."""

    def __init__(self, c: Case, rng: np.random.Generator):
        self.c, self.rng, self.got = c, rng, {}

    def __call__(self, size: int) -> tuple[Case, np.ndarray, np.ndarray]:
        if size not in self.got:
            case = Case(self.c.name, self.c.ops, self.rng)
            s = candidates(case, self.rng, size)
            self.got[size] = case, s, simulated(case, s)
        return self.got[size]


def pick(mask: np.ndarray) -> np.ndarray | None:
    """A state for each of the 16 places (state i is for place i % 16); in each half of the places one where the mask holds."""
    w = mask.reshape(-1, PER_CORE)
    if not (w[:, :HALF].any() and w[:, HALF:].any()):
        return None
    return w.argmax(0) * PER_CORE + np.arange(PER_CORE)


def wrapped(c: Case, body: bytes, at: np.ndarray) -> list[bytes]:
    """The code of the 16 places, whose states are ``at``: sp around the body where the instruction addresses from it."""
    if not c.sp:
        return [body] * PER_CORE
    target = np.asarray(c.target)
    return [isa.program([I("MOVXM", dst="sp", i=int(target[at[k]]) - int(c.ops["imm"])), 2, body, 20, I("MOVXM", dst="sp", i=window(k) + BLOCK), 1],
                        pad=False) for k in range(PER_CORE)]


def two_a_core(programs: list[list[bytes]], states: np.ndarray) -> tuple[list[list[bytes]], list[np.ndarray]]:
    """Distance j runs on the places j % 2 * 8 ... + 7 of a core."""
    codes, out = [], []
    for j in range(0, len(programs), 2):
        a, b = programs[j], programs[min(j + 1, len(programs) - 1)]
        codes.append(a[:HALF] + b[HALF:])
        out.append(states)
    return codes, out


def fits(a: I, b: I) -> bool:
    try:
        isa.bundle([a, b])
    except ValueError:
        return False
    return True


class Instruction:
    """One instruction with its operands: the groups that time each of its operands."""

    def __init__(self, c: Case, rng: np.random.Generator):
        self.c, self.rng = c, rng
        self.found = Candidates(c, rng)
        self.roles = [(role, d, reg) for role, d, reg, o in roles(c) if not no_effect(c.name, role, o)]
        self.busy = set().union(*(leaves_of(reg) for _, _, reg, _ in roles(c)), {"r31"} if c.name in CASCADE else set())
        self.body = isa.program([c.ins], pad=False)

    def results(self, role: str, leaf: str, *, forwarded: bool) -> list[Group]:
        """Readers of one result. forwarded: those on the result's bypass network; otherwise the others, or those on it if there is no other."""
        c, (o, n) = self.c, OFF[leaf]
        cyc, net = cycle(c.ins, role)
        readers = []
        if (x := stored(leaf)) and not c.sp:
            readers.append(("a store", x[0], x[1]))
        t = spare(leaf, self.busy)
        if m := mover(t, leaf):
            readers.append(("a move", m, whole(t)[0] + o - whole(leaf)[0]))
        same = {how: net != "" and cycle(i, "src")[1] == net for how, i, _ in readers}
        plain = [r for r in readers if not same[r[0]]]
        use = ([r for r in readers if same[r[0]]] if plain else []) if forwarded else plain or readers
        if not use:
            return []
        for size in SIZES:
            case, s, result = self.found(size)
            counter = "cntr" in c.asm and leaf in leaves_of(str(c.ops["dst"]))
            at = pick(np.ones(len(s), bool) if counter else (s[:, o:o + n] != result[:, o:o + n]).any(1))
            if at is not None:
                break
        else:
            return []
        states = s[at]
        old = states[:, o:o + n]
        out = []
        for how, i, place in use:
            read = isa.program([i], pad=False)
            first = cyc - cycle(i, "src")[0] + 1 - same[how]
            # (a store that reads a register while the instruction's own store or FIFO line is on its way: a documented conflict, not the cycle)
            distances = [d for d in range(1, DMAX + 1) if not (c.ins.slot == i.slot == "st" and conflict(c.name, i.name, d))]
            programs = [wrapped(case, self.body + NOP * (d - 1) + read, at) for d in distances]
            codes, more = two_a_core(programs, states)

            def expect(ref: np.ndarray, d: int, first: int = first) -> np.ndarray:
                return old_new(ref)[int(d >= first)]

            def old_new(ref: np.ndarray, old: np.ndarray = old, counter: bool = counter) -> tuple[np.ndarray, np.ndarray]:
                return old, ~old if counter else ref[0]  # (a counter's new value: any but the old one)

            def describe(d: int, got: str, how: str = how, first: int = first) -> str:
                return (f"{c.ins}: {role} ({leaf}) read by {how} {d} bundles later is the {got} value, expected the {'new' if d >= first else 'old'} one "
                        f"(a result of cycle {cyc})")

            look, source = np.arange(place, place + n), np.arange(o, o + n)
            out.append(Group([wrapped(case, self.body, at), *codes], [states, *more], 1, look, source, expect, old_new, distances, describe, counter))
        return out

    def reads(self, role: str, leaf: str, *, forwarded: bool) -> list[Group]:
        """Writers of one operand. forwarded: the move of the mv slot where it is on the operand's network; otherwise the others."""
        c, (o, n) = self.c, OFF[leaf]
        cyc, net = cycle(c.ins, role)
        t = spare(leaf, self.busy)
        writers = []
        if m := mover(leaf, t):
            writers.append(("a move", m, whole(t)[0]))
        if leaf in isa.CLASSES["OP_mCRm"] and t in isa.CLASSES["eR"]:
            writers.append(("an alu move", I("MOVX_mvx_cr_r", dst=leaf, src=t), whole(t)[0]))
        if not c.sp and (x := loaded(leaf)):
            writers.append(("a load", x[0], x[1]))
        same = {how: net != "" and cycle(w, "dst")[1] == net for how, w, _ in writers}
        use = [w for w in writers if same[w[0]] == forwarded]
        out = []
        out_role = next((q for q, d, reg in self.roles if d == "out" and leaf in leaves_of(reg)), None)
        for how, w, source in use:
            found = self.operand_states(leaf, source, role)
            if found is None:
                continue
            case, at, a, z, see = found
            write = isa.program([w], pad=False)
            latency = cycle(w, "dst")[0]
            first = latency - cyc + 1 - same[how]
            distances = [d for d in OFFSETS if d or (w.slot != c.ins.slot and fits(w, c.ins))]
            programs = [wrapped(case, isa.program([[w, c.ins]], pad=False) if d == 0 else
                                write + NOP * (d - 1) + self.body if d > 0 else self.body + NOP * (-d - 1) + write, at) for d in distances]
            codes, more = two_a_core(programs, a)
            look = np.flatnonzero(see)
            # (an accumulator that only it shows: where the writer lands after the instruction's result, the register holds what the writer brought)
            alone = bool(see[o:o + n].all() and see.sum() == n)
            result = cycle(c.ins, out_role)[0] if alone and out_role else None
            written = z[:, look]
            landing = {cycle(c.ins, q)[0] for q, d, _ in self.roles if d == "out"}
            ports = frozenset(d for d in distances if latency - d in landing)
            ored = how != "a load" and not is_vector(leaf)

            def expect(ref: np.ndarray, d: int, first: int = first, latency: int = latency, result: int | None = result, ored: bool = ored,
                       written: np.ndarray = written) -> np.ndarray:
                value = ref[int(d >= first)]
                if result is None or latency < d + result:
                    return value
                # (both write the register in one cycle: the writer's stays, a move into a scalar register ORs the two)
                return written | value if latency == d + result and ored else written

            def describe(d: int, got: str, how: str = how, first: int = first) -> str:
                return (f"{c.ins}: {role} ({leaf}) written by {how} {abs(d)} bundles {'before' if d >= 0 else 'after'} gives the {got} value's result, "
                        f"expected the {'new' if d >= first else 'old'} one's (read in cycle {cyc})")

            out.append(Group([wrapped(case, self.body, at), wrapped(case, self.body, at), *codes], [a, z, *more], 2, look, look, expect,
                             lambda ref: (ref[0], ref[1]), distances, describe, ports=ports))
        return out

    def operand_states(self, leaf: str, source: int, role: str) -> tuple[Case, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """(case, places, states with the old value, with the new one, the bytes that tell). source: where the writer takes the new value from."""
        (o, n), (start, size) = OFF[leaf], whole(leaf)
        for count in SIZES:
            case, s, _ = self.found(count)
            a = s.copy()
            other = another(case, s, leaf, self.rng)
            if bits := FIELDS.get((case.name, role)):
                word = other.view(np.uint32) & bits | s[:, o:o + n].view(np.uint32) & ~np.uint32(bits)
                other = word.view(np.uint8)
            a[:, source:source + size] = a[:, start:start + size]
            a[:, source + o - start:source + o - start + n] = other
            z = a.copy()
            z[:, o:o + n] = other
            try:
                ra, rz = simulated(case, a), simulated(case, z)
            except AssertionError:  # (some of the new addresses leave the test's block)
                continue
            see = np.ones(BLOCK, bool)
            see[start:start + size] = False  # (the writer's register: it may write after the instruction)
            see[AUX:AUX + 64] = False
            at = pick(((ra != rz) & see).any(1))
            if at is None and any(d == "out" and leaf in leaves_of(reg) for _, d, reg in self.roles):  # (an accumulator: only it shows)
                see = np.zeros(BLOCK, bool)
                see[o:o + n] = True
                at = pick(((ra != rz) & see).any(1))
            if at is not None:
                return case, at, a[at], z[at], see
        return None


# --- running and judging ---------------------------------------------------------------------------------------------------


Operand = tuple[str, str, str]  # the instruction, the operand or implicit register, the kind of register that it names


@dataclasses.dataclass
class Tally:
    tests: int = 0
    wrong: int = 0
    explained: int = 0  # not what the cycles alone say, but what the cycle-level simulator says (a port that two writes meet on)
    bad: list[str] = dataclasses.field(default_factory=list)
    wanted: set[Operand] = dataclasses.field(default_factory=set)
    measured: set[Operand] = dataclasses.field(default_factory=set)

    def add(self, other: Tally) -> None:
        self.tests += other.tests
        self.wrong += other.wrong
        self.explained += other.explained
        self.bad += other.bad[:max(0, 8 - len(self.bad))]
        self.wanted |= other.wanted
        self.measured |= other.measured


def run_groups(groups: list[Group], tally: Tally) -> None:
    codes = [c for g in groups for core in g.codes for c in core]
    states = np.concatenate([s for g in groups for s in g.states])
    with Rig() as rig:
        out = run(rig, codes, states)
    at = 0
    for g in groups:
        n = len(g.codes)
        judge(g, out[at:at + n * PER_CORE].reshape(n, PER_CORE, BLOCK), tally)
        at += n * PER_CORE


def judge(g: Group, out: np.ndarray, tally: Tally) -> None:
    ref = out[:g.refs][:, :, g.at]
    done_ = out[:, :, AUX:AUX + 4].view(np.uint32)[:, :, 0] != 0
    for j, d in enumerate(g.distances):
        core = g.refs + j // 2
        places = np.arange(HALF) + HALF * (j % 2)
        got = out[core][places][:, g.look]
        expected = g.expect(ref, d)[places]
        tally.tests += 1
        wrong = (got != expected).any(1)
        if g.counter:
            old = g.old_new(ref)[0][places]
            wrong = (got != old).any(1) != (expected != old).any(1)
        wrong |= ~done_[core][places]
        if wrong.any() and d in g.ports:
            wrong &= ~simulator_agrees(g.codes[core], g.states[core], out[core], places, g.look)
            tally.explained += not wrong.any()
        if wrong.any():
            tally.wrong += 1
            if len(tally.bad) < 4:
                k = int(places[wrong][0])
                old, new = (x[k] for x in g.old_new(ref))
                value = out[core][k][g.look]
                came = "old" if (value == old).all() else "new" if (value == new).all() else "neither the old nor the new"
                tally.bad.append(g.describe(d, came))


def simulator_agrees(codes: list[bytes], states: np.ndarray, out: np.ndarray, places: np.ndarray, look: np.ndarray) -> np.ndarray:
    """Per place: whether the cycle-level simulator gets the NPU's bytes, for some state of the memory banks' arbiters."""
    agrees = np.zeros(len(places), bool)
    for code in dict.fromkeys(codes[int(k)] for k in places):
        mine = np.array([codes[int(k)] == code for k in places])
        for banks in [(a, b) for a in range(3) for b in range(3)]:
            try:
                sim = simulate_code(code, states, banks=banks)
            except (AssertionError, NotImplementedError):
                break
            agrees[mine] |= (out[places[mine]][:, look] == sim[places[mine]][:, look]).all(1)
            if agrees[mine].all():
                break
    return agrees


def measure(job: tuple[list[str], str, int]) -> Tally:
    """The groups of some instructions. kind: "results" or "reads", with "_forwarded" for the readers and writers on the operand's bypass network."""
    names, kind, seed = job
    direction, forwarded = "out" if kind.startswith("results") else "in", kind.endswith("forwarded")
    tally = Tally()
    groups: list[Group] = []
    tests = 0
    for name in names:
        rng = np.random.default_rng([seed, *f"{kind} {name}".encode()])
        missing: set[Operand] = set()
        for attempt in range(8):  # (operands that show nothing, such as a step of 0: others)
            for c in operand_cases(name, rng):
                x = Instruction(c, rng)
                for role, d, reg in x.roles:
                    key = name, role, isa.kind(reg)
                    if d != direction or (attempt and key not in missing):
                        continue
                    tally.wanted.add(key)
                    for leaf in sorted(leaves_of(reg)):
                        new = (x.results if direction == "out" else x.reads)(role, leaf, forwarded=forwarded)
                        if new:
                            tally.measured.add(key)
                            groups += new
                            tests += sum(len(g.codes) for g in new) * PER_CORE
                    if tests >= BATCH:
                        run_groups(groups, tally)
                        groups, tests = [], 0
            missing = {k for k in tally.wanted - tally.measured if k[0] == name and not unmeasured(*k[:2])}
            if forwarded or not missing:
                break
    if groups:
        run_groups(groups, tally)
    return tally


def all_of(r: Report, kind: str) -> Tally:
    names = [n for n in TIMED if n in machine.OPS][::r.pick(1, 8)]
    chunks = r.pick(96, 16)  # (each takes the NPU on its own: with few instructions, few chunks)
    todo = [(names[i::chunks], kind, r.seed) for i in range(chunks)]
    total = Tally()
    for t in spread(measure, [t for t in todo if t[0]]):
        total.add(t)
    if total.explained:
        r.note(f"{total.explained} distances differ from the cycles alone and are as the cycle-level simulator says")
    return total


def unmeasured(name: str, role: str) -> bool:
    """What is named but cannot be timed here:
    - sp is no part of a state, the harness holds it (``core/moves`` times it);
    - an accumulator instruction with a cascade input takes no word with r31 >= 4: crSCDEn and the lane c of the word do nothing."""
    return role in ("use sp", "def sp") or (name in CASCADE and role in ("use crSCDEn", "c"))


def report(r: Report, kind: str) -> None:
    total = all_of(r, kind)
    r.count("distances of a reader or a writer", total.tests, total.wrong, total.bad)
    if not kind.endswith("forwarded"):
        known = {x for x in total.wanted if unmeasured(*x[:2])}
        missing = total.wanted - total.measured
        odd = [f"{n} {role} ({k}): no state shows when" for n, role, k in sorted(missing - known)] + [
            f"{n} {role}: timed, though it could not be" for n, role, _ in sorted(known - missing)]
        r.count("operands and implicit registers, by kind of register, whose cycle is measured", len(total.wanted), len(odd), odd)


@part
def results(r: Report) -> None:
    """A result of cycle c is there for an instruction issued c cycles later; one issued before reads the old value, without a stall or an error."""
    report(r, "results")


@part
def results_forwarded(r: Report) -> None:
    """A move of the mv slot reads a vector result of the mv unit one cycle earlier than other instructions do: a bypass within that unit."""
    report(r, "results_forwarded")


@part
def reads(r: Report) -> None:
    """An operand of cycle u is read u - 1 cycles after the issue, whatever register it names: a write that has landed by then is seen, one issued later too."""
    report(r, "reads")


@part
def reads_forwarded(r: Report) -> None:
    """A vector result of a move in the mv slot is there one cycle earlier for the vector operands of the mv unit: 1 cycle, not 2."""
    report(r, "reads_forwarded")


# --- the accumulators' bypass ----------------------------------------------------------------------------------------------

DISTANCES, ACC_STATES = range(1, 6), 4


def with_accumulators(name: str, rng: np.random.Generator, accs: dict[str, str], lo: int) -> I:
    """An instruction with these accumulators, its vectors from registers lo .. lo + 5, its configuration in r<lo>."""
    ops: dict[str, str | int] = {}
    for o in isa.INS[name]["operands"]:
        n, cls = o["name"], o["class"]
        if n in accs:
            ops[n] = accs[n]
        elif n == "acc":
            ops[n] = f"r{lo}"
        elif n in ("s1", "s2", "src"):
            c = [reg for reg in isa.CLASSES[cls] if (d := "".join(x for x in reg if x.isdigit())) and lo <= int(d) * (2 if "y" in reg else 1) < lo + 5]
            ops[n] = c[int(rng.integers(len(c)))] if c else isa.CLASSES[cls][-1]
        else:
            ops[n] = isa.CLASSES[cls][-1] if cls in isa.CLASSES else 0
    return I(name, **ops)


def in_place(name: str) -> bool:
    """Whether the result's register is acc1."""
    return any(o.get("tied") == "acc1" for o in isa.INS[name]["operands"])


def accumulator_pairs(job: tuple[list[str], int]) -> tuple[int, list[str]]:
    """Each producer of this job with every consumer of an accumulator: (pairs, those that differ)."""
    producers, seed = job
    vec = [n for n in RUNNABLE if isa.INS[n]["slot"] == "vec" and n != "NOPV"]
    consumers = [(n, o["name"]) for n in vec for o in isa.INS[n]["operands"] if o["name"] in ("acc1", "acc2", "src") and "DM" in o["class"]]
    pairs, bad = 0, []
    for a in producers:
        rng = np.random.default_rng([seed, *a.encode()])
        st = randomize(blank(ACC_STATES * len(consumers)), rng)
        for reg in ("r0", "r6"):  # (configuration words: random; in three of four states bit 0, which drops the accumulator input, is 0)
            word = rng.integers(0, 1 << 32, len(st), np.uint32)
            put(st, reg, np.where(np.arange(len(st)) % ACC_STATES < ACC_STATES - 1, word & ~np.uint32(1), word))
        ia = with_accumulators(a, rng, {"dst": "dm1", "acc1": "dm1" if in_place(a) else "dm0", "acc2": "dm0"}, 0)
        code, meta, readers = [], [], []
        for k, (b, role) in enumerate(consumers):
            accs = {"dst": "dm2", "acc1": "dm2", "acc2": "dm3", "src": "dm3"} | {role: "dm1"}
            if in_place(b):
                accs["dst"] = accs["acc1"]
            ib = with_accumulators(b, rng, accs, 6)
            readers.append(ib)
            dst = str(ib.ops["dst"])
            for d in (-20, 20, *DISTANCES):
                seq = [ib, 19, ia] if d < 0 else [ia, *([d - 1] if d > 1 else []), ib]
                if d < 0 and dst == "dm1":  # (B's result, before A overwrites it: moved away)
                    seq = [ib, 9, I("VMOV_D", dst="dm4", acc1="dm1"), 9, ia]
                code += [isa.program(seq, pad=False)] * ACC_STATES
                meta.append((k, d, "dm4" if d < 0 and dst == "dm1" else dst))
        states = st[np.repeat(np.arange(len(consumers)), 7)[:, None] * ACC_STATES + np.arange(ACC_STATES)].reshape(-1, BLOCK)
        with Rig() as rig:
            out = run(rig, code, states).reshape(len(meta), ACC_STATES, BLOCK)
        values = {(k, d): get(out[m], reg) for m, (k, d, reg) in enumerate(meta)}
        for k, (b, role) in enumerate(consumers):
            old, new = values[k, -20], values[k, 20]
            tells = (old != new).any(1)
            pairs += 1
            float_result = ".f" in isa.INS[a]["mnemonic"]
            expected = 3 if float_result else 2
            (written, net), (read, other) = cycle(ia, "dst"), cycle(readers[k], role)
            data = written - read + 1 - (net != "" and net == other)
            if not tells.any():
                bad.append(f"{a} then {b} ({role}): no state tells the old accumulator from the new one")
                continue
            came = ["new" if (values[k, d][tells] == new[tells]).all() else "old" if (values[k, d][tells] == old[tells]).all() else "mixed" for d in DISTANCES]
            want = ["new" if d >= expected else "old" for d in DISTANCES]
            if came != want or data != expected:
                bad.append(f"{a} then {b} ({role}) 1 to 5 bundles later: {' '.join(came)}, expected the new value from {expected} on"
                           + (f" (the instruction data say {data})" if data != expected else ""))
    return pairs, bad


@part
def accumulators(r: Report) -> None:
    """An accumulator written by an integer instruction of the vector unit reaches an accumulator operand of it after 2 cycles, a float result after 3."""
    vec = [n for n in RUNNABLE if isa.INS[n]["slot"] == "vec" and any(o["name"] == "dst" for o in isa.INS[n]["operands"])]
    vec = vec[::r.pick(1, 8)]
    pairs, bad = 0, []
    for n, b in spread(accumulator_pairs, [([a], r.seed) for a in vec]):
        pairs += n
        bad += b
    r.count("pairs of a producer and a consumer", pairs, len(bad), bad)


# --- flags -----------------------------------------------------------------------------------------------------------------


def flag_clears(job: tuple[list[str], int]) -> tuple[int, int, list[str]]:
    """For instructions that raise a flag: a move of 0 into its register k bundles later, the flag at the end."""
    names, seed = job
    tests, wrong, bad = 0, 0, []
    code, states, jobs = [], [], []
    for name in names:
        rng = np.random.default_rng([seed, *name.encode(), 9])
        x = Instruction(operand_cases(name, rng)[0], rng)
        c = x.c
        for role, d, reg in x.roles:
            if d != "out" or not role.startswith("def sr") or not any(i["register"] == reg and i.get("accumulates") for i in isa.INS[name]["implicit"]):
                continue
            (o, n), flag_cycle = OFF[reg], cycle(c.ins, role)[0]
            for size in SIZES:
                case, s, _ = x.found(size)
                z = s.copy()
                z[:, o:o + n] = 0
                raised = simulated(case, z)[:, o:o + n]
                at = pick(raised.any(1))
                if at is not None:
                    break
            else:
                wrong += 1
                tests += 1
                bad.append(f"{c.ins}: no state raises {reg}")
                continue
            t = spare("r0", x.busy)
            s = s[at]
            put(s, t, 0)
            s[:, o:o + n] = 0
            s[:, o] = (1 << isa.REGS[reg]["bits"]) - 1  # (every bit: the move shows, whatever the instruction raises)
            clear = I("MOV_alu_mv_mv_mv_scl", dst=reg, src=t)
            distances = [k for k in range(DMAX) if k or (c.ins.slot != clear.slot and fits(clear, c.ins))]
            jobs.append((c, reg, flag_cycle, distances, len(code)))
            z = s.copy()
            z[:, o:o + n] = 0
            code += wrapped(case, x.body, at)
            states.append(z)
            for k in distances:
                program = isa.program([[clear, c.ins]], pad=False) if k == 0 else x.body + NOP * (k - 1) + isa.program([clear], pad=False)
                code += wrapped(case, program, at)
                states.append(s)
    if not code:
        return tests, wrong, bad
    s = np.concatenate(states)
    with Rig() as rig:
        out = run(rig, code, s)
    for c, reg, flag_cycle, distances, start in jobs:
        o, n = OFF[reg]
        raised = out[start:start + PER_CORE, o:o + n]
        for j, k in enumerate(distances):
            got = out[start + (1 + j) * PER_CORE:start + (2 + j) * PER_CORE, o:o + n]
            expected = raised if k + 1 < flag_cycle else np.zeros_like(raised)
            tests += 1
            if (got != expected).any():
                wrong += 1
                at = int(np.flatnonzero((got != expected).any(1))[0])
                bad.append(f"{c.ins}: a move of 0 into {reg} {k} bundles later leaves {int(got[at, 0]):#x}, expected {int(expected[at, 0]):#x} "
                           f"(the flag of cycle {flag_cycle})")
    return tests, wrong, bad[:2]


@part
def raised_flags(r: Report) -> None:
    """A flag is raised when its result lands, not written: a move that clears the register while an instruction is in flight does not cancel its flag."""
    names = [n for n in TIMED if n in machine.OPS and any(i.get("accumulates") for i in isa.INS[n]["implicit"])][::r.pick(1, 8)]
    tests, wrong, bad = 0, 0, []
    chunks = r.pick(48, 8)
    for n, w, b in spread(flag_clears, [(names[i::chunks], r.seed) for i in range(chunks) if names[i::chunks]]):
        tests += n
        wrong += w
        bad += b
    r.count("moves into a status register", tests, wrong, bad)


# --- one instruction, two cycles -------------------------------------------------------------------------------------------


@part
def one_register_twice(r: Report) -> None:
    """msc r1, r1, r1, r2 reads r1 as a factor in cycle 1 and as the accumulator in cycle 2: a load of r1 that lands in between gives it both values."""
    rng = r.rng()
    s = np.zeros((PER_CORE, BLOCK), np.uint8)
    old, new, factor = (rng.integers(0, 1 << 32, PER_CORE, np.uint64).astype(np.uint32) for _ in range(3))
    put(s, "r1", old)
    put(s, "r2", factor)
    load, at = loaded("r1")  # ty: ignore[not-iterable]
    s[:, at:at + 4] = new[:, None].view(np.uint8)
    msc = I("MSC", d0="r1", a0="r1", s0="r1", s1="r2")
    latency = cycle(load, "dst")[0]
    expected = {latency - 2: old - old * factor, latency - 1: new - old * factor, latency: new - new * factor}
    code = [isa.program([load, d - 1, msc], pad=False) for d in expected for _ in range(PER_CORE)]
    with Rig() as rig:
        out = run(rig, code, np.concatenate([s] * len(expected)))
    for k, (d, value) in enumerate(expected.items()):
        r.arrays(f"msc {d} bundles after the load", get(out[k * PER_CORE:(k + 1) * PER_CORE], "r1"), value,
                 lambda i: f"r1 {int(old[i]):#x} then {int(new[i]):#x}, r2 {int(factor[i]):#x}")


@part
def same_bundle(r: Report) -> None:
    """vups reads crUPSMode in cycle 2 and its other control registers in cycle 1: a write of crUPSMode in its own bundle applies to it, one of them not."""
    names = [n for n in RUNNABLE if isa.INS[n]["mnemonic"].startswith("vups")]
    code, states, jobs = [], [], []
    rng = r.rng()
    for name in names[::r.pick(1, 3)]:
        x = Instruction(Case(name, rng=rng), rng)
        for role, d, reg in x.roles:
            if d != "in" or not role.startswith("use "):
                continue
            t = spare(reg, x.busy)
            found = x.operand_states(reg, whole(t)[0], role)
            if found is None:
                r.count("control registers of vups", 1, 1, [f"{x.c.ins}: no state on which {reg} matters"])
                continue
            case, at, a, z, see = found
            write = I("MOVX_mvx_cr_r", dst=reg, src=t)
            jobs.append((x.c, reg, see, len(code)))
            code += wrapped(case, x.body, at) + wrapped(case, x.body, at) + wrapped(case, isa.program([[write, x.c.ins]], pad=False), at)
            states += [a, z, a]
    with Rig() as rig:
        out = run(rig, code, np.concatenate(states))
    for c, reg, see, start in jobs:
        old, new, got = (out[start + k * PER_CORE:start + (k + 1) * PER_CORE][:, see] for k in range(3))
        r.arrays(f"a move into {reg} in the bundle of a vups", got, new if reg == "crUPSMode" else old, lambda i, c=c: f"{c.ins}, state {i}")
