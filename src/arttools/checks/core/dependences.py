"""Which registers and memory an instruction reads and writes: exactly what its operands, implicit registers and flags name.

A state is run beside copies of it in which one register, or the test's memory window, has other bytes: whatever differs in the results then is read, whatever
differs from the state is written. No simulator is needed for that; it only picks the operands on which a listed register shows."""

from __future__ import annotations

import itertools
import re

import numpy as np

from ... import isa
from ...isa.state import AUX, AUX2, BLOCK, DM, MEM, OFF, PER_CORE, blank, done, put, window
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import mac_cascade, machine
from ..cases import RUNNABLE, Case
from ..fuzz import fuzz
from ..leaves import BITS, LEAVES, canonical, leaves_of, random_state
from ..report import Report, part
from ..work import spread

CASCADE = frozenset(mac_cascade.DEFS)  # accumulator instructions with a cascade input: they run here with r31 >= 4, where they take no word
REPS = PER_CORE  # choices of operands, each with a random state, at its own place of a core: the copies of a state keep its pointers
SIZES = (256, 4096)  # states among which the simulator looks for one where an operand matters
MEMORY, MEMORY_READ, MEMORY_WRITE = "memory", "memory read", "memory write"


def operand_cases(name: str, rng: np.random.Generator) -> list[Case]:
    """One case per kind of register of each operand whose class has several; no register in two operands, none that is an implicit one too."""
    d = isa.INS[name]
    kinds: dict[str, dict[str, list[str]]] = {}
    for o in d["operands"]:
        if o["class"] in isa.CLASSES and "implied_by" not in o:  # (an implied operand follows the one that has the encoding's bits)
            m: dict[str, list[str]] = {}
            for r in isa.CLASSES[o["class"]]:
                if r not in ("sp", "lc", "ls", "le", "CORE_ID"):
                    m.setdefault(isa.kind(r), []).append(r)
            if len(m) > 1:
                kinds[o["name"]] = m
    want: list[dict[str, str]] = [{o: k} for o, m in kinds.items() for k in m] or [{}]
    out = []
    for w in want:
        for _ in range(400):
            c = Case(name, rng=rng)
            for o, k in w.items():
                c.ops[o] = str(rng.choice(kinds[o][k]))
            c.ops = isa.fix_implied(name, c.ops | {p["name"]: c.ops[p["tied"]] for p in d["operands"] if "tied" in p and p["tied"] in w})
            seen: set[str] = set()
            ok = True
            for o in d["operands"]:
                v = c.ops[o["name"]]
                if isinstance(v, str) and "tied" not in o and not (o["name"] in ("dc", "dcl", "dch") or o["name"].endswith("_out")):
                    ls = leaves_of(v)
                    ok &= not ls & seen
                    seen |= ls
            if ok and not {*d["implicit_defs"], *d["implicit_uses"]} & seen:
                out.append(Case(name, c.ops, rng))
                break
    return out or [Case(name, rng=rng)]  # (an instruction whose operands are its implicit registers too)


def roles(c: Case) -> list[tuple[str, str, str, dict]]:
    """(role, "in" or "out", register, data) of everything the instruction reads and writes: operands, implicit registers and flags."""
    d = isa.INS[c.name]
    out = [(o["name"], o["dir"], str(c.ops[o["name"]]), o) for o in d["operands"] if isinstance(c.ops[o["name"]], str)]
    return out + [(("def " if i["dir"] == "out" else "use ") + i["register"], i["dir"], i["register"], i) for i in d["implicit"]]


def candidates(c: Case, rng: np.random.Generator, n: int) -> np.ndarray:
    """n states (a multiple of 16; state k is for place k % 16) whose registers favour the corners of the number formats."""
    s = fuzz(blank(n), rng)
    put(s, "lr", rng.integers(0, 1 << 20, n))  # (fuzz leaves it 0)
    c.prepare(s)
    if c.name in machine.SETUP:
        machine.SETUP[c.name](c, s, rng)
    if c.name in CASCADE:
        put(s, "r31", rng.integers(4, 1 << 32, n))
    return s


def is_padd_sp(c: Case) -> bool:
    return c.sp and isa.INS[c.name]["mnemonic"].startswith("padd")


def simulated(c: Case, s: np.ndarray) -> np.ndarray:
    """The simulator's states after the instruction; after a padd of sp, r31 holds the new sp, as after the harness's snippet."""
    if is_padd_sp(c):
        x = machine.Machine(s)
        machine.OPS[c.name](x, machine.Ins(c.ins))
        x["r31"] = x.sp
        return x.s
    return machine.run(c.ins, s, 0, c.target - int(c.ops["imm"]) if c.sp and c.target is not None and "imm" in c.ops else None)


def moved_address(c: Case, s: np.ndarray, leaf: str, rng: np.random.Generator) -> np.ndarray | None:
    """[n, bytes] for a leaf that is a part of the address, None for others: other values that keep each test's accesses in its window."""
    o, n = OFF[leaf]
    v = s[:, o:o + n].copy().view(np.uint32)
    if leaf == c.pointer or ("$dj]" in c.asm and leaf == c.ops.get("dj")):
        low = (np.asarray(c.target).reshape(-1) - DM) % BLOCK < 384  # (towards the window's middle)
        v += 64 * rng.integers(1, 4, (len(s), 1)).astype(np.uint32) * np.where(np.resize(low, len(s)), 1, -1).astype(np.uint32)[:, None]
        v &= 0xFFFFF
    elif leaf == "r26" and "r26" in c.asm:
        v ^= 4
    elif "fifo_reg" in c.ops and leaf == c.ops.get("pos"):  # (its upper bytes are a part of the address, the lowest the place in the line)
        v = v & ~np.uint32(255) | (v + rng.integers(1, 128, (len(s), 1)).astype(np.uint32)) % 128
    elif c.name.startswith("VLDB_4x") and leaf in leaves_of(str(c.ops["src"])):  # (addresses in the lanes of a vector)
        v ^= 64
    else:
        return None
    return np.ascontiguousarray(v).view(np.uint8)


def another(c: Case, s: np.ndarray, leaf: str, rng: np.random.Generator) -> np.ndarray:
    """A second value of the leaf for each state: that of another state of the same place, or ``moved_address``."""
    o, n = OFF[leaf]
    moved = moved_address(c, s, leaf, rng)
    return s[np.roll(np.arange(len(s)), PER_CORE), o:o + n] if moved is None else moved


def flipped(c: Case, b: np.ndarray, leaf: str, rng: np.random.Generator) -> np.ndarray:
    """The state b [BLOCK] with another value in the leaf."""
    s = b.copy()
    o, n = OFF[leaf]
    moved = moved_address(c, b[None], leaf, rng)
    if moved is not None:
        s[o:o + n] = moved[0]
    elif leaf in BITS:
        s[o] = (int(b[o]) + rng.integers(1, 1 << BITS[leaf])) % (1 << BITS[leaf])
    else:
        s[o:o + n] ^= rng.integers(1, 256, n, np.uint8)
        if leaf[0] in "pm" or leaf[:2] in ("dn", "dj", "dc") or leaf == "lr":
            s[o + 2] &= 0xF
            s[o + 3] = 0
        if leaf[0] == "m" or leaf[:2] == "dj":
            canonical(s[None])
    return s


# --- what nothing names ----------------------------------------------------------------------------------------------------


def no_effect(name: str, role: str, data: dict) -> bool:
    """Whether no result depends on an operand that is read, or nothing changes one that is written."""
    return data.get("by") == "no effect"


class Listed:
    """What the data says an instruction with these operands reads and writes, as leaves."""

    def __init__(self, c: Case):
        self.reads: set[str] = set()
        self.writes: set[str] = set()
        self.sticky: set[str] = set()  # flags that are ORed to their old value
        for role, direction, reg, o in roles(c):
            if no_effect(c.name, role, o):
                continue
            (self.reads if direction == "in" else self.writes).update(leaves_of(reg))
            if o.get("accumulates"):
                self.sticky |= leaves_of(reg)
        self.flags = isa.INS[c.name]["flags"]
        if is_padd_sp(c):  # (the snippet hands the new sp over in r31)
            self.writes.add("r31")
        self.counter = leaves_of(str(c.ops["dst"])) if "cntr" in c.asm else set()  # (the cycle counter runs on from test to test)


def _places(name: str, rng: np.random.Generator) -> list[Case]:
    """REPS choices of operands."""
    got = operand_cases(name, rng)
    while len(got) < REPS:
        got += operand_cases(name, rng)
    return [got[int(k)] for k in rng.choice(len(got), REPS, replace=False)]


def _base(c: Case, place: int, rng: np.random.Generator) -> np.ndarray:
    """[BLOCK]: a random state for this place; in half of them small shift amounts, and no flag raised that the instruction can raise."""
    b = random_state(rng)
    if place % 2:
        for q in ("s0", "s1", "s2", "s3"):
            b[0, OFF[q][0]] = rng.integers(0, 24)
    for q in Listed(c).sticky:
        b[0, OFF[q][0]:OFF[q][0] + OFF[q][1]] = 0
    if c.name in CASCADE:
        b[0, OFF["r31"][0]:OFF["r31"][0] + 4] = np.frombuffer(int(rng.integers(4, 1 << 32)).to_bytes(4, "little"), np.uint8)
    w = window(place)
    s = np.broadcast_to(b, (place + 1, BLOCK)).copy()
    c.prepare(s[place:], place)
    if c.target is not None:
        c.target = np.asarray(c.target)[:1]
        assert not c.mem or c.sp or w <= c.target[0] < w + MEM
    return s[place]


def _variants(name: str, leaves: list[str], rng: np.random.Generator) -> tuple[list[Case], np.ndarray, list[bytes]]:
    """The tests of one instruction: variant v of place k at index v * 16 + k. Variant 0 is the state itself, variant i + 1 has leaf i changed, the last one the
    memory window."""
    cases = _places(name, rng)
    base = np.stack([_base(c, k, rng) for k, c in enumerate(cases)])
    s = np.broadcast_to(base, (len(leaves) + 2, REPS, BLOCK)).copy()
    for k, c in enumerate(cases):
        for i, leaf in enumerate(leaves):
            s[i + 1, k] = flipped(c, base[k], leaf, rng)
    s[-1, :, :MEM] ^= rng.integers(1, 256, (REPS, MEM), np.uint8)
    return cases, s.reshape(-1, BLOCK), [c.snippet(k) for k, c in enumerate(cases)] * len(s)  # (a test's code depends on its place alone)


def _leaf_bytes() -> tuple[np.ndarray, list[str]]:
    """(leaf number of every byte of a state block, -1 outside of registers), the leaves' names."""
    of = np.full(BLOCK, -1)
    for i, r in enumerate(LEAVES):
        o, n = OFF[r]
        of[o:o + n] = i
    return of, LEAVES


def _nothing_else(job: tuple[list[str], int]) -> list[tuple[str, int, int, list[str]]]:
    names, seed = job
    out = []
    of, leaves = _leaf_bytes()
    groups, code, states = [], [], []
    for name in names:
        rng = np.random.default_rng([seed, *name.encode(), 1])
        first = operand_cases(name, rng)[0]
        test = [r for r in leaves if r not in Listed(first).sticky]
        cases, s, snippets = _variants(name, test, rng)
        groups.append((name, cases, test, len(code)))
        code += snippets
        states.append(s)
        if len(code) >= 1 << 15 or name == names[-1]:
            s = np.concatenate(states)
            canonical(s)
            with Rig() as rig:
                o = run(rig, code, s)
            out += [_judge_nothing_else(n, cs, t, s[at:at + (len(t) + 2) * REPS], o[at:at + (len(t) + 2) * REPS], of) for n, cs, t, at in groups]
            groups, code, states = [], [], []
    return out


def _judge_nothing_else(name: str, cases: list[Case], test: list[str], s: np.ndarray, o: np.ndarray, of: np.ndarray) -> tuple[str, int, int, list[str]]:
    v = len(test) + 2
    s, o = s.reshape(v, REPS, BLOCK), o.reshape(v, REPS, BLOCK).copy()
    ok = done(o.reshape(-1, BLOCK)).reshape(v, REPS)
    bad: list[str] = []
    wrong = 0
    listed = [Listed(c) for c in cases]
    for k, (c, x) in enumerate(zip(cases, listed, strict=True)):
        hidden = np.isin(of, [LEAVES.index(r) for r in x.counter])
        o[:, k, hidden] = s[:, k, hidden]
        writes = np.zeros(BLOCK, bool)
        for r in x.writes:
            writes[OFF[r][0]:OFF[r][0] + OFF[r][1]] = True
        if "mayStore" in x.flags:
            writes[:MEM] = True
        outside = np.ones(BLOCK, bool)
        outside[AUX2:AUX2 + 64] = outside[AUX:AUX + 64] = False  # (the harness's own lines)
        for i in range(v):
            name_of = "the state as it is" if not i else "memory changed" if i == v - 1 else f"{test[i - 1]} changed"
            if not ok[i, k]:
                wrong += 1
                bad.append(f"{c.ins}, {name_of}: the test did not get to its end")
                continue
            written = (o[i, k] != s[i, k]) & outside & ~writes
            if written.any():
                wrong += 1
                bad.append(f"{c.ins}, {name_of}: changes {_names(written, of)}, which it does not name")
                continue
            if not i:
                continue
            leaf = None if i == v - 1 else test[i - 1]
            if (leaf is None and "mayLoad" in x.flags) or (leaf is not None and leaf in x.reads):
                continue
            # not an input: a byte of the result is that of the state as it is, or, if the instruction does not write it, what the change left
            differs = (o[i, k] != o[0, k]) & ~((o[i, k] == s[i, k]) & (o[0, k] == s[0, k])) & outside
            if differs.any():
                wrong += 1
                bad.append(f"{c.ins}, {name_of}: {_names(differs, of)} differ, so it reads what it does not name")
    return name, v * REPS, wrong, bad[:2]


def _names(mask: np.ndarray, of: np.ndarray) -> str:
    at = np.flatnonzero(mask)
    names = dict.fromkeys("memory" if a < MEM else LEAVES[of[a]] if of[a] >= 0 else f"byte {a}" for a in at)
    return ", ".join(list(names)[:4])


@part
def nothing_else(r: Report) -> None:
    """An instruction reads and changes no register and no memory but what its operands, implicit registers and flags name."""
    names = [n for n in RUNNABLE if n in machine.OPS][::r.pick(1, 8)]
    todo = [(names[i::32], r.seed) for i in range(32)]
    total, wrong, bad = 0, 0, []
    for res in spread(_nothing_else, [t for t in todo if t[0]]):
        for _, n, w, d in res:
            total += n
            wrong += w
            bad += d
    r.count("states with one register or the memory changed", total, wrong, bad)


# --- flags -----------------------------------------------------------------------------------------------------------------


def _sticky(job: tuple[list[str], int]) -> list[tuple[int, int, list[str]]]:
    names, seed = job
    groups, code, states, out = [], [], [], []
    for name in names:
        rng = np.random.default_rng([seed, *name.encode(), 2])
        cases = _places(name, rng)
        base = np.stack([_base(c, k, rng) for k, c in enumerate(cases)])
        flags = sorted(Listed(cases[0]).sticky)
        s = np.broadcast_to(base, (len(flags) + 1, REPS, BLOCK)).copy()
        for i, f in enumerate(flags):
            s[i + 1, :, OFF[f][0]] = np.where(np.arange(REPS) % 2, (1 << BITS[f]) - 1, rng.integers(1, 1 << BITS[f], REPS))
        groups.append((name, cases, flags, len(code)))
        code += [c.snippet(k) for k, c in enumerate(cases)] * len(s)
        states.append(s.reshape(-1, BLOCK))
        if len(code) >= 1 << 13 or name == names[-1]:
            s = np.concatenate(states)
            with Rig() as rig:
                o = run(rig, code, s)
            for _, cs, fl, at in groups:
                m = (len(fl) + 1) * REPS
                out.append(_judge_sticky(cs, fl, s[at:at + m], o[at:at + m]))
            groups, code, states = [], [], []
    return out


def _judge_sticky(cases: list[Case], flags: list[str], s: np.ndarray, o: np.ndarray) -> tuple[int, int, list[str]]:
    v = len(flags) + 1
    s, o = s.reshape(v, REPS, BLOCK), o.reshape(v, REPS, BLOCK).copy()
    total, wrong, bad = 0, 0, []
    for k, c in enumerate(cases):
        x = Listed(c)
        o[:, k][:, AUX2:AUX2 + 64] = o[:, k][:, AUX:AUX + 64] = 0
        for r in x.counter:
            o[:, k][:, OFF[r][0]:OFF[r][0] + OFF[r][1]] = 0
        for i, f in enumerate(flags):
            total += 1
            expected = o[0, k].copy()
            at, n = OFF[f]
            expected[at:at + n] |= s[i + 1, k, at:at + n]
            if (o[i + 1, k] != expected).any():
                wrong += 1
                bad.append(f"{c.ins} with {f} = {int(s[i + 1, k, at]):#x}: {f} is {int(o[i + 1, k, at]):#x}, with 0 before it is {int(o[0, k, at]):#x}"
                           f"; other bytes differ: {int((o[i + 1, k] != expected).sum())}")
    return total, wrong, bad[:2]


@part
def sticky_flags(r: Report) -> None:
    """A flag that an instruction raises is ORed to its status register: the old value stays in it and shows nowhere else."""
    names = [n for n in RUNNABLE if n in machine.OPS and any(i.get("accumulates") for i in isa.INS[n]["implicit"])][::r.pick(1, 8)]
    todo = [(names[i::32], r.seed) for i in range(32)]
    total, wrong, bad = 0, 0, []
    for res in spread(_sticky, [t for t in todo if t[0]]):
        for n, w, d in res:
            total += n
            wrong += w
            bad += d
    r.count("old values of a raised flag", total, wrong, bad)


# --- what is named shows ---------------------------------------------------------------------------------------------------


def _shows(job: tuple[list[str], int]) -> tuple[list[tuple[str, str]], int, int, list[str]]:
    """(the roles for which no state was found, tests, different, descriptions)."""
    names, seed = job
    silent: list[tuple[str, str]] = []
    jobs: list[tuple] = []  # (case, role, direction, leaf, states: n or (old, new), code, bytes that count, place of the chosen)
    total, wrong, bad = 0, 0, []
    for name in names:
        rng = np.random.default_rng([seed, *name.encode(), 3])
        cases = operand_cases(name, rng)
        for _ in range(3):  # (other operands: another immediate or step, where the first shows nothing)
            cases += operand_cases(name, rng)
        x = Listed(cases[0])
        want = [(role, d, o) for role, d, reg, o in roles(cases[0]) if not no_effect(name, role, o) and leaves_of(reg) - x.counter]
        if "mayLoad" in x.flags:
            want.append((MEMORY_READ, "in", {}))
        if "mayStore" in x.flags:
            want.append((MEMORY_WRITE, "out", {}))
        cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, Case]] = {}
        for role, direction, _ in want:
            found = None
            for (k, c), size in itertools.product(enumerate(cases), SIZES):
                reg = MEMORY if role in (MEMORY_READ, MEMORY_WRITE) else next(q for n_, _, q, _ in roles(c) if n_ == role)
                if (k, size) not in cache:
                    case = Case(name, c.ops, rng)
                    s = candidates(case, rng, size)
                    cache[k, size] = s, simulated(case, s), case
                s, result, case = cache[k, size]
                found = _find(case, s, result, direction, reg, rng)
                if found:
                    break
            if found is None:
                silent.append((name, role))
                continue
            jobs.append((case, role, direction, *found))
        if jobs and (sum(len(j[3]) for j in jobs) >= 1 << 13 or name == names[-1]):
            t, w, d = _run_shows(jobs)
            total, wrong, bad, jobs = total + t, wrong + w, bad + d, []
    if jobs:
        t, w, d = _run_shows(jobs)
        total, wrong, bad = total + t, wrong + w, bad + d
    return silent, total, wrong, bad[:4]


def _find(c: Case, s: np.ndarray, result: np.ndarray, direction: str, reg: str, rng: np.random.Generator) -> tuple | None:
    """(places, states [n, BLOCK], the bytes that have to differ) for one listed read or write, if the simulator finds a state for it."""
    look = np.ones(BLOCK, bool)
    look[AUX2:AUX2 + 64] = look[AUX:AUX + 64] = False
    if reg == MEMORY:
        if direction == "out":
            mask = (result[:, :MEM] != s[:, :MEM]).any(1)
            look[MEM:] = False
            return _pick(mask, s, None, look)
        z = s.copy()
        z[:, :MEM] ^= rng.integers(1, 256, (len(s), MEM), np.uint8)
        other = _try(c, z)
        if other is None:
            return None
        look[:MEM] = False
        return _pick(((result != other) & look).any(1), s, z, look)
    leaves = sorted(leaves_of(reg))
    if direction == "out":
        for leaf in leaves:
            o, n = OFF[leaf]
            mask = (s[:, o:o + n] != result[:, o:o + n]).any(1)
            if mask.any():
                only = np.zeros(BLOCK, bool)
                only[o:o + n] = True
                return _pick(mask, s, None, only)
        return None
    for leaf in leaves:
        o, n = OFF[leaf]
        z = s.copy()
        z[:, o:o + n] = another(c, s, leaf, rng)
        canonical(z)
        other = _try(c, z)
        if other is None:
            continue
        see = look.copy()
        see[o:o + n] = False
        mask = ((result != other) & see).any(1)
        if not mask.any() and any(d == "out" and leaf in leaves_of(q) for _, d, q, _ in roles(c)):  # (an accumulator: only it shows)
            see = np.zeros(BLOCK, bool)
            see[o:o + n] = True
            mask = ((result != other) & see).any(1)
        if mask.any():
            return _pick(mask, s, z, see)
    return None


def _try(c: Case, s: np.ndarray) -> np.ndarray | None:
    try:
        return simulated(c, s)
    except AssertionError:  # (some of the new addresses leave the test's block)
        return None


def _pick(mask: np.ndarray, s: np.ndarray, z: np.ndarray | None, see: np.ndarray) -> tuple | None:
    """A state for each place of a core where the simulator says that it shows; the other places keep their first."""
    w = mask.reshape(-1, PER_CORE)
    if not w.any():
        return None
    at = w.argmax(0) * PER_CORE + np.arange(PER_CORE)
    states = s[at] if z is None else np.concatenate([s[at], z[at]])
    return at, states, see, w.any(0)


def _run_shows(jobs: list[tuple]) -> tuple[int, int, list[str]]:
    code: list[bytes] = []
    for case, _, _, at, states, _, _ in jobs:
        for k in range(len(states)):
            code.append(case.snippet(int(at[k % PER_CORE]) if case.sp else k % PER_CORE))
    states = np.concatenate([j[4] for j in jobs])
    with Rig() as rig:
        out = run(rig, code, states)
    total, wrong, bad, start = 0, 0, [], 0
    for case, role, direction, _, states, see, where in jobs:
        n = len(states)
        o, start = out[start:start + n], start + n
        total += 1
        pairs = n == 2 * PER_CORE
        if not done(o).all():
            differs = np.zeros(PER_CORE, bool)
        elif pairs:
            differs = ((o[:PER_CORE] != o[PER_CORE:]) & see).any(1)
        else:
            differs = ((o != states) & see).any(1)
        if not (differs & where).any():
            wrong += 1
            bad.append(f"{case.ins}: {role} is listed as {'read' if direction == 'in' else 'written'}, but "
                       f"{'changes no result' if direction == 'in' else 'does not change'} on states where the simulator says it does")
    return total, wrong, bad


@part
def listed_shows(r: Report) -> None:
    """Every register and memory access that an instruction lists is real: a read changes a result, a write changes what it names, on operands that show it."""
    names = [n for n in RUNNABLE + sorted(CASCADE) if n in machine.OPS and not n.startswith("NOP")][::r.pick(1, 8)]
    silent: list[tuple[str, str]] = []
    total, wrong, bad = 0, 0, []
    todo = [(names[i::32], r.seed) for i in range(32)]
    for s, n, w, d in spread(_shows, [t for t in todo if t[0]]):
        silent += s
        total += n
        wrong += w
        bad += d
    r.count("listed reads and writes", total, wrong, bad)
    found, known = {f"{n} {role}" for n, role in silent}, set(silent_by_nature(names))
    odd = [f"{x}: no state is found on which it shows" for x in sorted(found - known)] + [f"{x}: shows, though nothing can" for x in sorted(known - found)]
    r.count("accesses that no state can show", len(known), len(odd), odd)


def silent_by_nature(names: list[str]) -> list[str]:
    """What these instructions list and no state can show here:
    - a part-word store reads the word that it rewrites and writes its other bytes back: a changed word is stored back changed;
    - an accumulator instruction with a cascade input takes no word with r31 >= 4, so neither crSCDEn, which enables that input, nor the lane c of the word
      does anything (a cascade between two cores shows them)."""
    out = [f"{n} {MEMORY_READ}" for n in names if re.match(r"ST_(2D_|3D_)?s(8|16)(_|$)", n)]
    for n in names:
        if n in CASCADE:
            out += [f"{n} use crSCDEn"] + ([f"{n} c"] if any(o["name"] == "c" for o in isa.INS[n]["operands"]) else [])
    return out
