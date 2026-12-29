"""Random sequences of bundles leave the same registers and memory on the NPU as in the cycle-level simulator: results are read at every distance, also
too early, parts of registers overlap, sticky flags pile up. Each sequence runs on 16 random states and the whole state after it is compared.

A scheduled sequence is code that a scheduler could emit: no measured conflict, no two results for one register in one cycle, no overlapping memory
accesses. The other parts seek exactly these. A sequence that differs is shrunk to the instructions that it needs to differ."""

from __future__ import annotations

import dataclasses
import re
import time
from collections.abc import Iterator

import numpy as np

from ... import isa
from ...isa.state import AUX, BLOCK, DM, PER_CORE, blank, done, nbytes, pieces, put, window
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import machine
from ...sim.pipeline import roles
from ..cases import RUNNABLE, Case
from ..conflicts import conflict
from ..fuzz import fuzz
from ..leaves import canonical
from ..report import Report, compare, describe_state, part
from ..sweep import Job, after_code, simulate_code, sweep, text
from ..work import spread

INS = isa.INS
LOOPS = ("sp", "lc", "ls", "le", "lr", "CORE_ID")  # not operands of a random instruction
POINTERS = ("p4", "p5", "p6", "p7")  # an access of a scheduled sequence has one of these to itself, and 128 bytes of the window
AGU = re.compile(r"(p|m|dn|dj|dc|d)\d$")  # address registers, modifiers and counters
LENGTHS = (12, 14, 16, 20)  # bundles of a sequence
SHRUNK = 3  # sequences that differ are shrunk, the others are only counted
Bundles = list[list[isa.I]]  # an empty bundle is an empty cycle
Sequence = tuple[Bundles, np.ndarray]  # and the 16 states it starts from


@dataclasses.dataclass(frozen=True)
class Kind:
    """What a sequence may contain."""

    memory: bool = False  # every addressing mode, pointers that one access leaves to the next, accesses that overlap
    collide: bool = False  # results that arrive in one register in one cycle are sought
    conflicts: bool = False  # instructions that need one port or unit in one cycle may meet


def pool(memory: bool) -> list[str]:
    """The instructions of one kind of sequence."""
    out = []
    for n in RUNNABLE:
        d = INS[n]
        if n not in machine.OPS or n.startswith("NOP") or "cntr" in n or (d["mnemonic"].startswith("padd") and "sp" in d["asm"]):
            continue
        if not memory:
            if n.startswith("VLDB_4x") or "[sp" in d["asm"] or d["mnemonic"].startswith("padd"):
                continue
            if "[" in d["asm"] and ("_idx_imm" not in n or not any(o["name"] == "ptr" for o in d["operands"])):
                continue
        out.append(n)
    return out


def is_access(n: str) -> bool:
    return bool({"mayLoad", "mayStore"} & set(INS[n]["flags"])) or (INS[n]["slot"] in ("lda", "ldb", "st") and "[" in INS[n]["asm"])


def writes(c: Case) -> list[tuple[int, tuple[int, int]]]:
    """(cycle, place in the state) of what an instruction writes."""
    return [(w.cycle, x) for w in roles(c.ins)[1] if not w.sticky for x in w.leaves]


def aim(n: str, ops: dict, seq: list[tuple[int, Case]], t: int, rng: np.random.Generator) -> None:
    """Gives ``n`` a destination that a result of ``seq`` reaches in the same cycle, if there is one."""
    outs = [o for o in INS[n]["operands"] if o["dir"] == "out" and isinstance(ops.get(o["name"]), str) and not o["name"].endswith("_out") and not o["name"].startswith("dc")]
    for o in outs:
        own = next((w.cycle for w in roles(isa.I(n, **ops))[1] if w.name == o["name"]), None)
        due = [w.leaves for at, c in seq for w in roles(c.ins)[1] if own and not w.sticky and at + w.cycle == t + own]
        same = [r for r in isa.CLASSES[o["class"]] if r not in LOOPS
                and any(a[0] < b[0] + b[1] and b[0] < a[0] + a[1] for d in due for a in pieces(r) for b in d)]
        if same:
            ops[o["name"]] = same[int(rng.integers(len(same)))]


def one_register(x: Case, y: Case, d: int) -> bool:
    """Whether ``y``, issued d cycles after ``x``, has a result that arrives with one of x's in the same register."""
    return any(v.cycle == d + w.cycle and v.leaves == w.leaves and not v.sticky and not w.sticky for v in roles(x.ins)[1] for w in roles(y.ins)[1])


def excluded(seq: list[tuple[int, Case]], bundle: list[Case], c: Case, t: int, kind: Kind) -> bool:
    """Whether ``c`` may not join the bundle at time t."""
    if bundle:
        try:
            isa.bundle([*(x.ins for x in bundle), c.ins])
        except (ValueError, AssertionError):
            return True
    mine = writes(c)
    for at, a in [*seq, *((t, x) for x in bundle)]:
        if not kind.conflicts and conflict(a.name, c.name, t - at) and not (kind.collide and one_register(a, c, t - at)):
            return True
        if not kind.collide and any(at + ca == t + cc and oa < oc + kc and oc < oa + ka for ca, (oa, ka) in writes(a) for cc, (oc, kc) in mine):
            return True
    return False


def scheduled_bundles(names: list[str], rng: np.random.Generator, length: int, kind: Kind) -> list[list[Case]]:
    """Bundles of one to three instructions; at most four accesses, each with a pointer of its own."""
    seq: list[tuple[int, Case]] = []
    out: list[list[Case]] = []
    pointers = list(POINTERS)
    for t in range(length):
        b: list[Case] = []
        for _ in range(int(rng.integers(1, 4))):
            for _try in range(12):
                n = names[int(rng.integers(len(names)))]
                if any(INS[n]["slot"] == x.ins.slot for x in b):
                    continue
                ops = None
                if "[" in INS[n]["asm"]:
                    if not pointers:
                        continue
                    ops = isa.random_ops(n, rng)
                    ops["ptr"] = pointers[-1]
                    if ops["ptr"] not in isa.CLASSES[next(o["class"] for o in INS[n]["operands"] if o["name"] == "ptr")]:
                        continue
                try:
                    if kind.collide and rng.random() < 0.8:
                        ops = isa.random_ops(n, rng) if ops is None else ops
                        aim(n, ops, [*seq, *((t, x) for x in b)], t, rng)
                    c = Case(n, ops, rng)
                    c.ins.word()
                except (ValueError, AssertionError):
                    continue
                dst = {str(v) for o in INS[n]["operands"] if o["dir"] == "out" and isinstance(v := c.ops[o["name"]], str)}
                if dst & {*LOOPS, *POINTERS} or any(str(v) in LOOPS for v in c.ops.values()) or excluded(seq, b, c, t, kind):
                    continue
                b.append(c)
                if "[" in INS[n]["asm"]:
                    pointers.pop()
                break
        out.append(b)
        seq += [(t, c) for c in b]
    return out


def memory_bundles(names: list[str], rng: np.random.Generator, length: int, kind: Kind) -> list[list[Case]]:
    """Bundles of one to three instructions, half of them accesses; only these write address registers."""
    mem = [n for n in names if is_access(n) or n.startswith("PADD")]
    rest = [n for n in names if not is_access(n) and not n.startswith("PADD")]
    seq: list[tuple[int, Case]] = []
    out: list[list[Case]] = []
    for t in range(length):
        b: list[Case] = []
        for k in range(int(rng.integers(1, 4))):
            for _try in range(12):
                p = mem if k == 0 or rng.random() < 0.5 else rest
                n = p[int(rng.integers(len(p)))]
                if any(INS[n]["slot"] == x.ins.slot for x in b):
                    continue
                ops = isa.random_ops(n, rng)
                if "[sp" in INS[n]["asm"]:
                    step4 = "step4" in next(o["class"] for o in INS[n]["operands"] if o["name"] == "imm")
                    ops["imm"] = int(ops["imm"]) if step4 else -BLOCK + 64 * int(rng.integers(0, 12))
                elif "imm" in ops and is_access(n) and abs(int(ops["imm"])) > 128:
                    ops["imm"] = int(ops["imm"]) // 4 & -64
                try:
                    if kind.collide and rng.random() < 0.8:
                        aim(n, ops, [*seq, *((t, x) for x in b)], t, rng)
                    c = Case(n, ops, rng)
                    c.ins.word()
                except (ValueError, AssertionError):
                    continue
                dst = {str(v) for o in INS[n]["operands"] if o["dir"] == "out" and isinstance(v := c.ops[o["name"]], str)
                       and not ((o["name"] in ("ptr_out", "pos_out", "avail_out") or o["name"].startswith("dc")) and p is mem)}
                if any(AGU.match(x) for x in dst) or any(str(v) in LOOPS for v in c.ops.values()):
                    continue
                if excluded(seq, b, c, t, kind):
                    continue
                b.append(c)
                break
        out.append(b)
        seq += [(t, c) for c in b]
    return out


def program(q: Bundles) -> bytes:
    return isa.program([b or 1 for b in q], pad=False)


def memory_state(seq: list[list[Case]], rng: np.random.Generator) -> np.ndarray:
    """Pointers in the middle of the window, modifiers of a few lines, the positions of the FIFOs those of a running stream or 0."""
    s = fuzz(blank(PER_CORE), rng)
    w = window(np.arange(PER_CORE)).astype(np.int64)
    for i in range(8):
        low = int(rng.choice([0, 0, 0, 4, 16, 32])) * int(rng.integers(0, 2)) + int(rng.integers(0, 64)) * int(rng.random() < 0.15)
        put(s, f"p{i}", w + 64 * int(rng.integers(3, 9)) + low)
        for c in ("m", "dj", "dn", "dc"):
            v = 64 * int(rng.integers(0, 4) if c in ("dn", "dc") else rng.integers(-2, 3))
            put(s, f"{c}{i}", v & 0xFFFFFFFF)
    for r, low, high in (("r24", -64, 192), ("r25", -64, 192), ("r26", -128, 1)):
        put(s, r, (rng.integers(low, high, PER_CORE) * (rng.random(PER_CORE) < 0.7)).astype(np.int32).view(np.uint32))
    for c in (c for b in seq for c in b):
        if c.name.startswith("VLDB_4x"):
            r = str(c.ops["src"])
            put(s, r, (w[:, None] + 64 * rng.integers(0, 12, (PER_CORE, 16)) + 4 * rng.integers(0, 16, (PER_CORE, 16)) * int(rng.integers(0, 2))).astype(np.uint32)[:, :nbytes(r) // 4])
    return s


def inside(q: Bundles, s: np.ndarray) -> int:
    """How many bundles may run before an access leaves the test's block (above the window lie the saved registers, which are written again after the
    test: a store there goes unseen, a load does not). A pop or fill that loads nothing has the address DM."""
    watch: list = []
    simulate_code(program(q), s, watch=watch)
    w = window(np.arange(PER_CORE)).astype(np.int64)
    out = [t for t, _, a, k in watch if ((a < w) & (a != DM) | (a + k > w + BLOCK) | (a + k > w + AUX) & (a < w + AUX + 64)).any()]
    return min(out, default=len(q))


def make(kind: Kind, names: list[str], rng: np.random.Generator, length: int) -> Sequence:
    if kind.memory:
        while True:
            seq = memory_bundles(names, rng, length, kind)
            s = memory_state(seq, rng)
            canonical(s)
            q = [[c.ins for c in b] for b in seq]
            if (k := inside(q, s)) >= min(5, length):
                return q[:k], s
    seq = scheduled_bundles(names, rng, length, kind)
    s = fuzz(blank(PER_CORE), rng)
    for zone, c in enumerate(c for b in seq for c in b if c.pointer):
        w = window(np.arange(PER_CORE)) + 128 * zone + 64 * rng.integers(0, 2, PER_CORE)
        put(s, str(c.pointer), (w - int(c.ops.get("imm", 0))) & 0xFFFFF)
    canonical(s)
    return [[c.ins for c in b] for b in seq], s


def verdicts(sequences: list[Sequence]) -> Iterator[str | None]:
    """Per sequence: nothing if all 16 states end as in the simulator, else what differs. All run on the NPU at the first one; each is simulated when
    it is asked for."""
    codes = [program(q) for q, _ in sequences]
    with Rig() as rig:
        out = run(rig, [c for c in codes for _ in range(PER_CORE)], np.concatenate([s for _, s in sequences]))
    for k, ((q, s), code) in enumerate(zip(sequences, codes, strict=True)):
        o = out[PER_CORE * k:PER_CORE * (k + 1)]
        hw = o.copy()
        what = text(q_body(q))
        try:
            m = after_code(code, s, hw)
        except (AssertionError, NotImplementedError) as e:
            yield f"{what}: the simulator stops: {type(e).__name__} {e}"
            continue
        wrong = np.flatnonzero(compare(hw, m) | ~done(o))
        i = int(wrong[0]) if wrong.size else 0
        yield f"{what} ({len(wrong)} of 16 states): {describe_state(what, s[i], hw[i], m[i])}" if wrong.size else None


def q_body(q: Bundles) -> list:
    return [b or 1 for b in q]


@dataclasses.dataclass
class Found:
    sequences: int
    different: list[tuple[Sequence, str]]  # the first few, with what differs
    count: int  # how many differ
    drawn: set[str]  # the instructions that occurred


def batch(job: tuple[str, Kind, int, int, int]) -> tuple[str, Kind, Found]:
    """job: (label, kind, seed, number, sequences of this batch)."""
    label, kind, seed, number, count = job
    rng = np.random.default_rng([seed, number, *label.encode()])
    names = pool(kind.memory)
    seqs = [make(kind, names, rng, LENGTHS[number % len(LENGTHS)]) for _ in range(count)]
    res = list(verdicts(seqs))
    bad = [(q, r) for q, r in zip(seqs, res, strict=True) if r is not None]
    return label, kind, Found(count, bad[:SHRUNK], len(bad), {i.name for q, _ in seqs for b in q for i in b})


def without(q: Bundles, drop: set[tuple[int, int]]) -> Bundles:
    """``q`` without the instructions at (bundle, place), and without empty cycles at its ends."""
    z = [[i for j, i in enumerate(b) if (t, j) not in drop] for t, b in enumerate(q)]
    while z and not z[0]:
        z.pop(0)
    while z and not z[-1]:
        z.pop()
    return z


def shrink(x: Sequence, said: str, *, memory: bool, seconds: float = 30) -> str:
    """Drops instructions of a sequence that differs, in halves first and then in ever smaller parts, for as long as it still differs; what the shortest
    one shows."""
    q, s = x
    end = time.monotonic() + seconds
    size = sum(map(len, q)) // 2
    while size and time.monotonic() < end:
        places = [(t, j) for t, b in enumerate(q) for j in range(len(b))]
        tries = [z for k in range(0, len(places), size) if (z := without(q, set(places[k:k + size])))]
        if memory:
            tries = [z for z in tries if inside(z, s) >= len(z)]
        found = next(((z, r) for z, r in zip(tries, verdicts([(z, s) for z in tries]), strict=False) if r is not None), None) if tries else None
        if found is None:
            size //= 2
        else:
            q, said = found
            size = min(size, max(1, sum(map(len, q)) // 2))
    return said


def compare_sequences(r: Report, kinds: list[tuple[str, Kind, int, int]]) -> None:
    """kinds: (label, kind, sequences, sequences with --quick)."""
    jobs = []
    for label, kind, full, quick in kinds:
        size = r.pick(256, 32)
        jobs += [(label, kind, r.seed, k, size) for k in range(r.pick(full, quick) // size)]
    totals: dict[str, tuple[Kind, Found]] = {}
    for label, kind, f in spread(batch, jobs):
        _, t = totals.setdefault(label, (kind, Found(0, [], 0, set())))
        t.sequences += f.sequences
        t.different += f.different
        t.count += f.count
        t.drawn |= f.drawn
    left = SHRUNK
    for label, (kind, t) in totals.items():
        said = []
        for x, what in t.different[:left]:
            said.append(shrink(x, what, memory=kind.memory))
        left -= len(said)
        r.count(label, t.sequences, t.count, said)
        r.note(f"{label}: {t.sequences} sequences x 16 states, {len(t.drawn)} instructions")


@part
def scheduled(r: Report) -> None:
    """Code that a scheduler could emit, 12 to 20 bundles of one to three instructions, ends in the simulator's state, however early a result is read."""
    machine.load_all()
    compare_sequences(r, [("scheduled sequences", Kind(), 8192, 512)])


@part
def memory_accesses(r: Report) -> None:
    """Loads, stores and FIFOs of every addressing mode that leave pointers to each other, meet in a bank and overlap in any order act as in the simulator."""
    machine.load_all()
    compare_sequences(r, [("sequences about memory", Kind(memory=True), 8192, 256)])


@part
def shared_results(r: Report) -> None:
    """Results that arrive in one register in one cycle leave what the simulator's rules of the write ports say, with and without memory accesses."""
    machine.load_all()
    compare_sequences(r, [("results that collide", Kind(collide=True), 8192, 256),
                          ("results that collide, with memory accesses", Kind(memory=True, collide=True), 4096, 128)])


@part
def port_conflicts(r: Report) -> None:
    """Code in which no conflict of ports or units is avoided ends in the simulator's state, also when results for one register collide."""
    machine.load_all()
    compare_sequences(r, [("conflicts allowed", Kind(conflicts=True), 8192, 256),
                          ("conflicts allowed and results that collide", Kind(collide=True, conflicts=True), 4096, 128)])


@part
def conflicting_accesses(r: Report) -> None:
    """Code with memory accesses in which no conflict of ports or units is avoided ends in the simulator's state, colliding results included."""
    machine.load_all()
    compare_sequences(r, [("conflicts allowed, with memory accesses", Kind(memory=True, conflicts=True), 4096, 128),
                          ("conflicts allowed, with memory accesses and colliding results", Kind(memory=True, collide=True, conflicts=True), 4096, 128)])


# --- a move into a register of sticky flags --------------------------------------------------------------------------

STICKY = 10  # registers of sticky flags
MOVE = "MOV_alu_mv_mv_mv_scl"


def raisers() -> list[str]:
    """The instructions without a memory access that raise sticky flags."""
    rng = np.random.default_rng(0)
    out = []
    for n in pool(True):
        if "[" not in INS[n]["asm"] and any(w.sticky for w in roles(Case(n, rng=rng).ins)[1]):
            out.append(n)
    return out


def flag_jobs(item: str, rng: np.random.Generator) -> list[Job]:
    """item: an instruction; a ``mov`` into each register of flags it raises lands one cycle before the flags, with them and one after."""
    out: dict[str, list[tuple[Bundles, np.ndarray]]] = {}
    for _ in range(4):
        for delta in (-1, 0, 1):
            try:
                c = Case(item, rng=rng)
                for w in (w for w in roles(c.ins)[1] if w.sticky):
                    move, d = isa.I(MOVE, dst=w.reg, src="r29"), w.cycle - 1 + delta
                    if d < 0 or "r29" in str(c.ops.values()):
                        continue
                    q = [[c.ins], *([[]] * (d - 1)), [move]] if d else [[c.ins, move]]
                    isa.bundle(q[0])
                    s = fuzz(blank(PER_CORE), rng)
                    put(s, w.reg, np.zeros(PER_CORE, np.uint32))
                    canonical(s)
                    out.setdefault(w.reg, []).append((q, s))
            except (ValueError, AssertionError):
                continue
    return [Job(q_body(q), s, reg) for reg, jobs in out.items() for q, s in jobs]


@part
def flag_moves(r: Report) -> None:
    """A ``mov`` into a register of sticky flags that lands in the cycle in which an instruction raises them wins: the flags are lost. One cycle before,
    they are added to what it wrote; one cycle after, it replaces them."""
    machine.load_all()
    names = raisers()
    rng = np.random.default_rng(0)
    raised = {n: {w.reg for w in roles(Case(n, rng=rng).ins)[1] if w.sticky} for n in names}
    r.equal("registers of sticky flags that some instruction raises", len(set().union(*raised.values())), STICKY)
    step = r.pick(1, 5)
    items = dict.fromkeys(names[::step])
    for reg in sorted(set().union(*raised.values())):  # (every register in a quick run too)
        items.setdefault(next(n for n in names if reg in raised[n]))
    sweep(r, flag_jobs, list(items), group=4)
