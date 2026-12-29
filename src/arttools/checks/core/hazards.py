"""Instructions that disturb each other: every instruction followed by every other one, and the ports and units that two of them share.

A structural conflict is a pair of instructions that needs one port or unit in one cycle. The documentation lists the pairs and the distances (``hazards.json``,
``core/hazards.md``). The sweep runs each instruction of one list after each of another, 0 (one bundle) to 8 cycles later, on registers and memory of their
own: what the two leave together has to be what each leaves alone."""

from __future__ import annotations

import functools
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ... import isa
from ...isa import I
from ...isa.data import load
from ...isa.state import AT_V, AUX, BLOCK, DM, MEM, OFF, PER_CORE, SCALARS, SPECIALS, SR, blank, done, get, nbytes, put, randomize, window
from ...npu.harness import run
from ...npu.rig import Rig
from ..cases import RUNNABLE, Case
from ..code import COUNTER, EXIT, NOP, Code, mark, movxm, program, run_traced
from ..code import b as one_bundle
from ..conflicts import fits
from ..fuzz import fuzz
from ..leaves import BITS, canonical, leaves_of, random_state
from ..report import Report, compare, describe_state, part
from ..sweep import Job, after_code, simulate_code, sweep
from ..work import spread

LATER = 8  # cycles from the first instruction to the second one
NOPB = isa.program([1], pad=False)
LENGTH = 48  # bytes of a test's code
WHAT = {"this": 1, "other": 2, "both": 3}  # which result is wrong: the first one's, the second one's
WORDS = {1: "the first's result is wrong", 2: "the second's result is wrong", 4: "something else differs", 8: "the test does not end"}
_XA, _XB = (0, 1, 4, 5, 8, 9), (2, 3, 6, 7, 10, 11)


def _names(p: str, ks: tuple[int, ...]) -> set[str]:
    return {f"{p}{k}" for k in ks}


# The two sides of a pair use registers of their own. p2 is left to the pushes and flushes of both.
POOL = [
    _names("r", (*range(8), *range(16, 23), 24)) | _names("p", (0, 4, 6)) | {f"{c}{k}" for c in ("m", "dn", "dj", "dc") for k in (0, 1, 4, 5)}
    | {f"{c}{k}" for c in ("wl", "wh", "el", "eh") for k in _XA} | {"ql0", "ql1", "qh0", "qh1", "s0", "s2", "lfl0", "lfh0", "sfl", "sfh"}
    | {f"bm{h}{k}" for h in ("ll", "lh", "hl", "hh") for k in (0, 1)},
    _names("r", (*range(8, 16), 23, *range(25, 32))) | _names("p", (1, 3, 5, 7)) | {f"{c}{k}" for c in ("m", "dn", "dj", "dc") for k in (2, 3, 6, 7)}
    | {f"{c}{k}" for c in ("wl", "wh", "el", "eh") for k in _XB} | {"ql2", "ql3", "qh2", "qh3", "s1", "s3", "lfl1", "lfh1", "lfe"}
    | {f"bm{h}{k}" for h in ("ll", "lh", "hl", "hh") for k in (2, 3)}]
LOOPS = ("sp", "lc", "ls", "le", "lr", "CORE_ID")
NEEDS_MORE = re.compile("VLDB_4x|PADDXM_pstm_sp|NOP|VMOV_alu_mv_mv_zero|MOV_alu_mv_mv_mv_cntr2l")


@functools.lru_cache(None)
def documented() -> dict[tuple[str, str, int], int]:
    """(first, second, distance) -> what is wrong. A name has the kind of register in brackets where the conflict depends on it."""
    out: dict[tuple[str, str, int], int] = {}
    for name, v in load("hazards").items():
        for h in v["then"]:
            first = f"{name} ({h['kind']})" if "kind" in h else name
            what = WHAT[h["wrong"]]
            for second in h["with"]:
                out[first, second, h["distance"]] = out.get((first, second, h["distance"]), 0) | what
    return out


@dataclass
class Side:
    """The instructions of one side of the pairs: a case each, its name (with the kind of register), what it reads and writes, its code."""

    cases: list[Case]
    labels: list[str]
    reads: list[set[str]]
    writes: list[set[str]]
    code: list[bytes]


def _kind(reg: str) -> str:
    k = isa.kind(reg)
    return "cr" if k[:2] == "cr" else "sign" if "Sign" in k else "sr" if k[:2] == "sr" else k


def _make(name: str, side: int, *, want: dict[str, str], mixed: dict[str, dict[str, list[str]]], rng: np.random.Generator) -> Case | None:
    """A case of ``name`` with registers of the side's pool; want: operand -> kind of register."""
    d = isa.INS[name]
    for _ in range(3000):
        ops = isa.random_ops(name, rng)
        for o, k in want.items():
            ops[o] = str(rng.choice(mixed[o][k]))
            if k == "sign":  # (the two of one pair share a port)
                ops[o] = f"packSign{side}"
        for o in mixed.keys() - want.keys():
            ops[o] = str(rng.choice(mixed[o][next(iter(mixed[o]))]))
        for o in d["operands"]:  # (tied and implied operands follow)
            if "tied" in o:
                ops[o["name"]] = ops[o["tied"]]
        if set(LOOPS) & {str(v) for v in ops.values()}:
            continue
        free = [leaves_of(str(ops[o["name"]])) for o in d["operands"] if isinstance(ops[o["name"]], str)
                and len(isa.CLASSES[o["class"]]) > 1 and _kind(str(ops[o["name"]])) not in ("cr", "sr", "sign")]
        if any(f - POOL[side] for f in free):
            continue
        if "[sp" in d["asm"]:  # (the spills' own places in the test's block)
            scalar = d["mnemonic"] in ("lda", "st") and "_q_" not in name
            ops["imm"] = (AUX + (8 if side == 0 else 32) if scalar else 128 + 256 * side) - BLOCK
        return Case(name, ops, rng)
    return None


def _small_offset(c: Case) -> None:
    """An immediate offset that keeps the access in the side's part of the memory window."""
    if "$imm]" in c.asm and "[sp" not in c.asm:
        step = isa.IMMEDIATES[next(o["class"] for o in isa.INS[c.name]["operands"] if o["name"] == "imm")]["step"]
        c.ops["imm"] = (64 // step if step > 4 else 1) * step if step < 64 else 64
        c.ins = isa.I(c.name, **c.ops)


@functools.lru_cache(None)
def side(k: int) -> Side:
    """The same registers in every run, whatever the seed: whether two instructions collide depends on the register numbers."""
    out = Side([], [], [], [], [])
    rng = np.random.default_rng([1, k])
    for name in swept():
        d = isa.INS[name]
        mixed: dict[str, dict[str, list[str]]] = {}
        for o in d["operands"]:
            if o["class"] in isa.CLASSES:
                kinds: dict[str, list[str]] = {}
                for r in isa.CLASSES[o["class"]]:
                    if r not in LOOPS:
                        q = _kind(r)
                        if not (leaves_of(r) - POOL[k]) or q in ("cr", "sr", "sign"):
                            kinds.setdefault(q, []).append(r)
                if len(kinds) > 1:
                    mixed[o["name"]] = kinds
        for want in [{}] if not mixed else [{o: q} for o, kinds in mixed.items() for q in kinds]:
            c = _make(name, k, want=want, mixed=mixed, rng=rng)
            if c is None:
                continue
            _small_offset(c)
            reads, writes = set(d["implicit_uses"]), set(d["implicit_defs"])
            for o in d["operands"]:
                v = c.ops[o["name"]]
                if isinstance(v, str) and v != "CORE_ID":
                    (writes if o["dir"] == "out" else reads).update(leaves_of(v))
            out.cases.append(c)
            out.labels.append(f"{name} ({' '.join(want.values())})" if want else name)
            out.reads.append(reads - {"sp", "pe2_ads"})
            out.writes.append(writes - {"sp", "pe2_ads"})
            out.code.append(isa.program([c.ins], pad=False))
    return out


def common_states(rng: np.random.Generator) -> np.ndarray:
    """[16, BLOCK]: one random state for all tests, with each side's pointers in its own part of the memory window, at each of the 16 places of a core."""
    s = random_state(rng)

    def word(r: str, v: int) -> None:
        s[0, OFF[r][0]:OFF[r][0] + 4] = np.frombuffer(int(v).to_bytes(4, "little"), np.uint8)
    for r in ("s0", "s1", "s2", "s3"):
        word(r, int(rng.integers(24)))
    for k in (0, 1):
        for r in sorted(POOL[k]):
            if r[0] == "p":
                word(r, DM + 192 + 320 * k)
            if r[:2] == "dj":  # (the accesses that add one stay clear of each other; two dj registers differ, so that it shows if one is read for the other)
                word(r, 64 + 4 * int(rng.integers(16)))
    word("p2", DM + 64)
    for r in ("r24", "r25", "r26"):  # (the positions of the FIFOs)
        word(r, int(r[1:]))
    canonical(s)
    st = np.repeat(s, PER_CORE, 0)
    for k in range(8):
        o = OFF[f"p{k}"][0]
        v = st[:, o:o + 4].copy().view(np.uint32)
        v[:, 0] += (window(np.arange(PER_CORE)) - DM).astype(np.uint32)
        st[:, o:o + 4] = v.view(np.uint8)
    return st


def alone(st: np.ndarray, rig: Rig) -> np.ndarray:
    """[cases of both sides, 16, BLOCK]: what each instruction leaves alone, at each place."""
    code = [c for k in (0, 1) for c in side(k).code]
    states = np.tile(st, (len(code), 1))
    out = run(rig, [c for c in code for _ in range(PER_CORE)], states)
    if not done(out).all():
        raise RuntimeError("an instruction alone does not get to the end of its test")
    return out.reshape(len(code), PER_CORE, BLOCK)


def pair_code(a: int, b: int, d: int) -> bytes | None:
    """The second instruction of side 1 ``d`` cycles after the first of side 0; None where the two cannot be issued so."""
    A, B = side(0), side(1)
    if d:
        return A.code[a] + NOPB * (d - 1) + B.code[b]
    x, y = A.cases[a].ins, B.cases[b].ins
    if not fits(x.name, y.name):
        return None
    return isa.bundle([x, y])


def independent(a: int, b: int) -> bool:
    """Whether the two share no register but sticky flags."""
    A, B = side(0), side(1)
    return not (A.writes[a] & B.reads[b] or B.writes[b] & A.reads[a] or (A.writes[a] & B.writes[b]) - set(SR))


KEEP = np.zeros(BLOCK, bool)  # what a test compares: the memory window and every register but the sticky flags
KEEP[:MEM] = KEEP[AT_V:] = True
KEEP[AUX:AUX + 4] = False
for _r in SR:
    KEEP[OFF[_r][0]:OFF[_r][0] + 4] = False


def judge_pairs(pairs: np.ndarray, st: np.ndarray, refs: np.ndarray, *, rig: Rig | None = None) -> np.ndarray:
    """What is wrong of each pair [m, 3] (first, second, distance): the bits of ``WORDS``, 0 for nothing."""
    A = side(0)
    code = np.empty((len(pairs), LENGTH), np.uint8)
    code[:] = np.frombuffer(NOPB * (LENGTH // 2), np.uint8)
    for i, (a, b, d) in enumerate(pairs.tolist()):
        c = pair_code(a, b, d)
        assert c is not None
        code[i, :len(c)] = np.frombuffer(c, np.uint8)
    states = st[np.arange(len(pairs)) % PER_CORE]
    if rig is None:
        with Rig() as rig:
            out = run(rig, code, states)
    else:
        out = run(rig, code, states)
    what = np.where(done(out), 0, 8)
    for i in range(0, len(pairs), 4096):
        z = slice(i, i + 4096)
        place = np.arange(i, min(i + 4096, len(pairs))) % PER_CORE
        ra, rb = refs[pairs[z, 0], place], refs[len(A.cases) + pairs[z, 1], place]
        s = states[z]
        ca, cb = ra != s, rb != s
        ne = (out[z] != np.where(cb, rb, ra)) & KEEP
        for k in np.flatnonzero(ne.any(1)):
            what[i + k] |= (ne[k] & ca[k]).any() | 2 * (ne[k] & cb[k]).any() | 4 * (ne[k] & ~ca[k] & ~cb[k]).any()
    return what


def pairs_of(rows: list[int], distances: range) -> np.ndarray:
    """All tests [m, 3] of the first-side cases ``rows`` with every second one at these distances."""
    A, B = side(0), side(1)
    out = []
    for a in rows:
        for b in range(len(B.cases)):
            if independent(a, b):
                out += [(a, b, d) for d in distances if d or (A.cases[a].ins.slot != B.cases[b].ins.slot and fits(A.cases[a].name, B.cases[b].name))]
    return np.array(out, np.int64).reshape(-1, 3)


def _observe(job: tuple[np.ndarray | list[int], range, str, str]) -> tuple[np.ndarray, np.ndarray, int]:
    """In a process of its own: the pairs with something wrong, what, and the number of tests."""
    what_to_do, distances, st_file, ref_file = job
    pairs = what_to_do if isinstance(what_to_do, np.ndarray) else pairs_of(what_to_do, distances)
    if not len(pairs):
        return pairs, np.zeros(0, int), 0
    what = judge_pairs(pairs, np.load(st_file), np.load(ref_file, mmap_mode="r"))
    at = np.flatnonzero(what)
    return pairs[at], what[at], len(pairs)


def observe(r: Report, jobs: list[np.ndarray] | list[list[int]], *, distances: range, st: np.ndarray, workers: int = 16) -> tuple[dict[tuple[int, int, int], int], int]:
    """Runs the jobs (pairs, or rows of the first side) on the common states ``st``: (pair -> what is wrong, the number of tests)."""
    with Rig() as rig:
        refs = alone(st, rig)
    seen: dict[tuple[int, int, int], int] = {}
    tests = 0
    with tempfile.TemporaryDirectory() as tmp:
        st_file, ref_file = str(Path(tmp) / "st.npy"), str(Path(tmp) / "ref.npy")
        np.save(st_file, st)
        np.save(ref_file, refs)
        for pairs, what, n in spread(_observe, [(j, distances, st_file, ref_file) for j in jobs], workers=workers):
            tests += n
            for p, w in zip(pairs.tolist(), what.tolist(), strict=True):
                seen[p[0], p[1], p[2]] = w
    return seen, tests


def describe(p: tuple[int, int, int]) -> str:
    a, b, d = p
    return f"{side(0).cases[a].ins} ; {d}: {side(1).cases[b].ins}"


def words(what: int) -> str:
    return ", ".join(t for bit, t in WORDS.items() if what & bit) or "no conflict"


AGAIN = 6  # other states for a pair that did not behave as documented: a conflict does not show if both results happen to agree


def against_table(r: Report, label: str, distances: range) -> None:
    """The pairs at these distances: disturbed exactly as documented. --quick: the documented ones and 4000 others."""
    A, B = side(0), side(1)
    sample = r.pick(0, 4000)
    table = {k: w for k, w in documented().items() if k[2] in distances and {k[0].split(" (")[0], k[1].split(" (")[0]} <= {*swept()}}
    of = [by_label(0), by_label(1)]
    missing = [f"{a} ; {d}: {b}" for a, b, d in table if a not in of[0] or b not in of[1]]
    r.count(f"{label}: documented names that no case has", len(table), len(missing), missing[:4])
    named = lambda p: (A.labels[p[0]], B.labels[p[1]], p[2])

    def cases_of(key: tuple[str, str, int]) -> list[tuple[int, int, int]]:
        a, b, d = key
        return [(i, j, d) for i in of[0].get(a, ()) for j in of[1].get(b, ()) if independent(i, j) and pair_code(i, j, d) is not None]
    st = common_states(r.rng("state"))
    jobs: list
    if sample:
        rng = r.rng("sample", label)
        others: set[tuple[int, int, int]] = set()
        while len(others) < sample:
            a, b, d = int(rng.integers(len(A.cases))), int(rng.integers(len(B.cases))), int(rng.choice(list(distances)))
            if (A.labels[a], B.labels[b], d) not in table and independent(a, b) and pair_code(a, b, d) is not None:
                others.add((a, b, d))
        pairs = np.array(sorted({p for key in table for p in cases_of(key)} | others), np.int64)
        jobs = np.array_split(pairs, len(pairs) // 8192 + 1)
    else:
        jobs = [rows.tolist() for rows in np.array_split(np.arange(len(A.cases)), len(A.cases) // 8)]
    found, tests = observe(r, jobs, distances=distances, st=st)
    seen: dict[tuple[str, str, int], int] = {}
    example: dict[tuple[str, str, int], tuple[int, int, int]] = {}
    for p, w in found.items():
        seen[named(p)] = seen.get(named(p), 0) | w
        example[named(p)] = p
    def wrong(k: tuple[str, str, int]) -> bool:
        # Of two results that can be wrong one may be right by chance, and a wrong byte may be one that its instruction alone happens to leave as it was (4). The part
        # ``values`` compares the bytes themselves.
        got, want = seen.get(k, 0), table.get(k, 0)
        return bool(got) != bool(want) or bool(want and not got & (want | 4))
    odd = sorted(k for k in {*seen, *table} if wrong(k) and cases_of(k))

    for turn in range(AGAIN):
        if not odd:
            break
        again = common_states(r.rng("state", turn + 1))
        pairs = [p for k in odd for p in cases_of(k)]
        with Rig() as rig:
            what = judge_pairs(np.array(pairs), again, alone(again, rig), rig=rig)
        for p, w in zip(pairs, what.tolist(), strict=True):
            if w:
                seen[named(p)] = seen.get(named(p), 0) | w
                example[named(p)] = p
        odd = [k for k in odd if wrong(k)]
    r.count(label, tests, len(odd), [f"{describe(example.get(k) or cases_of(k)[0])}: NPU {words(seen.get(k, 0))}, documented {words(table.get(k, 0))}" for k in odd[:8]])


@part
def same_bundle(r: Report) -> None:
    """Two instructions of one bundle disturb each other exactly in the documented pairs; no other pair of all instructions does."""
    against_table(r, "pairs of one bundle", range(1))


@part
def next_bundle(r: Report) -> None:
    """An instruction disturbs the one in the next bundle exactly in the documented pairs; no other pair of all instructions does."""
    against_table(r, "pairs one cycle apart", range(1, 2))


@part
def two_and_three(r: Report) -> None:
    """Instructions 2 and 3 cycles apart disturb each other exactly in the documented pairs and distances."""
    against_table(r, "pairs 2 and 3 cycles apart", range(2, 4))


@part
def four_and_five(r: Report) -> None:
    """Instructions 4 and 5 cycles apart disturb each other exactly in the documented pairs and distances."""
    against_table(r, "pairs 4 and 5 cycles apart", range(4, 6))


@part
def six_to_eight(r: Report) -> None:
    """Instructions 6 to 8 cycles apart disturb each other exactly in the documented pairs and distances."""
    against_table(r, "pairs 6 to 8 cycles apart", range(6, LATER + 1))


def random_states(rng: np.random.Generator, n: int) -> np.ndarray:
    """[n, BLOCK]: a state of its own for each test, each with its pointers at the test's place."""
    return np.stack([common_states(rng)[i % PER_CORE] for i in range(n)])


@functools.lru_cache(None)
def by_label(k: int) -> dict[str, list[int]]:
    """Name -> the cases of side k that have it."""
    out: dict[str, list[int]] = {}
    for i, n in enumerate(side(k).labels):
        out.setdefault(n, []).append(i)
    return out


def first_case(key: tuple[str, str, int]) -> tuple[int, int] | None:
    """The first two cases with the names of a documented pair that can be issued so."""
    a, b, d = key
    for i in by_label(0).get(a, ()):
        for j in by_label(1).get(b, ()):
            if independent(i, j) and pair_code(i, j, d) is not None:
                return i, j
    return None


def body(i: int, j: int, d: int) -> list:
    x, y = side(0).cases[i].ins, side(1).cases[j].ins
    return [[x, y]] if not d else [x, *([d - 1] if d > 1 else []), y]


def _documented_jobs(item: list[tuple[str, str, int]], rng: np.random.Generator) -> list[Job]:
    out = []
    for key in item:
        found = first_case(key)
        assert found, key
        out.append(Job(body(*found, key[2]), random_states(rng, PER_CORE), f"documented pairs {key[2]} cycles apart"))
    return out


@part
def values(r: Report) -> None:
    """What a conflicting pair leaves is determined: every documented pair gives the simulator's values, bit for bit."""
    keys = sorted(documented())
    if r.quick:
        keys = [keys[i] for i in r.rng("pairs").choice(len(keys), 600, replace=False)]
    keys = [k for k in keys if first_case(k)]
    sweep(r, _documented_jobs, [keys[i:i + 100] for i in range(0, len(keys), 100)], group=4)


OWN: list[tuple[str, dict[str, str | int]]] = [("LDA_dms_lda_pstm_nrm_imm", {"imm": 4}), ("LDA_dms_lda_pstm_nrm", {"mod": "m1"}), ("LDA_2D_dms_lda", {"mod": "d1"}), ("LDA_3D_dms_lda", {"mod": "d1_3d"})]


def _own_jobs(item: tuple[str, dict[str, str | int], str, int], rng: np.random.Generator) -> list[Job]:
    name, ops, dst, d = item
    load, copy = I(name, dst=dst, ptr="p1", **ops), I("MOV_alu_mv_mv_mv_scl", dst="r9", src=dst)
    code = [load, *([d - 1] if d > 1 else []), copy]
    lost = [load, *([d - 1] if d > 1 else []), I("MOVA", dst="p5" if dst == "p1" else "dc3", i=77)]
    return [Job(c, random_states(rng, PER_CORE), f"{what} {d} cycles after a load into its own pointer or counter") for c, what in ((code, "a reader"), (lost, "a mova"))]


@part
def own_pointer(r: Report) -> None:
    """A load into its own pointer or counter gives two results: the step after 1 cycle, the loaded value after 7. A reader between them gets the step, and it stays if the second is lost."""
    items = [(name, ops, dst, d) for name, ops in OWN for dst in ("p1", *(("dc1",) if "mod" in ops and "D_" in name else ())) for d in range(1, 9)]
    sweep(r, _own_jobs, items, group=4)


# --- pairs over many register numbers ------------------------------------------------------------------------------------

Pair = tuple[Case, Case, int]  # the first, the second, and the distance between them
ADDRESS = ("p", "m", "dn", "dj", "dc")


def registers_of(c: Case) -> tuple[set[str], set[str]]:
    """What a case reads and writes, in the registers' smallest parts."""
    d = isa.INS[c.name]
    reads, writes = set(d["implicit_uses"]), set(d["implicit_defs"])
    for o in d["operands"]:
        v = c.ops[o["name"]]
        if isinstance(v, str) and v != "CORE_ID":
            (writes if o["dir"] == "out" else reads).update(leaves_of(v))
    return reads - {"sp", "pe2_ads"}, writes - {"sp", "pe2_ads"}


Want = dict[str, tuple[str, ...]]  # operand -> the kinds of register it may have, or their names


def draw(name: str, rng: np.random.Generator, want: Want | None = None) -> Case:
    """A case of ``name`` with random registers of these kinds, its accesses without offsets."""
    d = isa.INS[name]
    for _ in range(3000):
        ops = isa.random_ops(name, rng)
        for o in d["operands"]:
            if want and o["name"] in want:
                ops[o["name"]] = str(rng.choice([x for x in isa.CLASSES[o["class"]] if x not in LOOPS and {x, isa.kind(x)} & set(want[o["name"]])]))
        for o in d["operands"]:
            if "tied" in o:
                ops[o["name"]] = ops[o["tied"]]
        if set(LOOPS) & {str(v) for v in ops.values()}:
            continue
        if "imm" in ops and "[" in d["asm"] and "[sp" not in d["asm"]:
            ops["imm"] = 0
        return Case(name, ops, rng)
    raise ValueError(name)


def choose(rng: np.random.Generator, a: str, b: str, *, d: int, wa: Want | None = None, wb: Want | None = None) -> Pair | None:
    """Two cases that share no register and no pointer, and that fit ``d`` cycles apart. None where no registers can be found."""
    for _ in range(300):
        x, y = draw(a, rng, wa), draw(b, rng, wb)
        (rx, wx), (ry, wy) = registers_of(x), registers_of(y)
        if wx & (ry | wy) - set(SR) or wy & rx or (x.pointer and x.pointer in ry) or (y.pointer and y.pointer in rx):
            continue
        if not d and (x.ins.slot == y.ins.slot or not fits(a, b)):
            return None
        return x, y, d
    return None


def chosen_states(rng: np.random.Generator, x: Case, y: Case) -> np.ndarray:
    """16 random states, their pointers set for both cases with the two accesses far apart."""
    s = randomize(blank(PER_CORE), rng)
    for r in SPECIALS[:-4]:
        put(s, r, rng.integers(0, 1 << BITS[r], PER_CORE).astype(np.uint32))
    for r in SCALARS:
        if r[0] in "pm" or r[:2] in ("dn", "dj", "dc"):
            put(s, r, get(s, r, np.uint32) & 0xFFFFF)
    canonical(s)
    for r in ("r24", "r25", "r26"):
        put(s, r, rng.integers(0, 64, PER_CORE).astype(np.uint32))
    for c, at in ((x, 0), (y, 1)):
        c.rng = rng
        c.prepare(s, 0)
        if c.pointer and not c.name.startswith("VLDB_4x"):
            ptr = c.pointer
            move = (window(np.arange(PER_CORE)) + 64 + 448 * at + 64 * rng.integers(0, 3, PER_CORE)) - (window(np.arange(PER_CORE)) + 0)
            old = get(s, ptr, np.uint32).astype(np.int64)
            base = window(np.arange(PER_CORE)).astype(np.int64)
            # (keeps what an index register or the FIFO position adds)
            put(s, ptr, ((base + move + (old - c.target if c.target is not None else 0)) & 0xFFFFF).astype(np.uint32))
    return s


def joined(x: Case, y: Case, d: int) -> list:
    return [[x.ins, y.ins]] if not d else [x.ins, *([d - 1] if d > 1 else []), y.ins]


def measure(pairs: list[tuple[Pair, np.ndarray]], rig: Rig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """[n, 16, BLOCK] each, of the NPU: the states as the registers keep them, after the first alone, after the second alone, after both."""
    states = np.concatenate([s for _, s in pairs])
    s = run(rig, NOPB, states)
    out = [s]
    for code in ([isa.program([x.ins], pad=False) for (x, _, _), _ in pairs], [isa.program([y.ins], pad=False) for (_, y, _), _ in pairs],
                 [isa.program(joined(x, y, d), pad=False) for (x, y, d), _ in pairs]):
        o = run(rig, [c for c in code for _ in range(PER_CORE)], states)
        if not done(o).all():
            o[~done(o)] = 0  # (a test that does not end is a difference in every byte)
        out.append(o)
    s, a, b, both = (z.reshape(len(pairs), PER_CORE, BLOCK) for z in out)
    return s, a, b, both


def disturbed(*measured: np.ndarray) -> np.ndarray:
    """[n, 16]: the tests of ``measure`` in which the two together leave something else than the two alone."""
    s, a, b, both = measured
    return ((np.where(a != s, a, b) != both) & KEEP).any(2)


def over_registers(r: Report, what: str, families: list[tuple[str, str, int, Want | None, Want | None]], *, total: int, conflict: str) -> None:
    """(first, second, distance, registers of the first, of the second): each with many register choices, ``total`` in all. conflict: "none": no choice is
    disturbed; "all": every one is; "some": of every pair of instructions some choice is (which one depends on the register numbers)."""
    rng = r.rng(what)
    families = [f for f in families if "[sp" not in isa.INS[f[0]]["asm"] + isa.INS[f[1]]["asm"]]  # (the harness keeps the stack pointer)
    per = max(2, -(-r.pick(total, total // 16) // max(1, len(families))))
    pairs: list[tuple[Pair, np.ndarray]] = []
    for a, b, d, wa, wb in families:
        for _ in range(per):
            p = choose(rng, a, b, d=d, wa=wa, wb=wb)
            if p is None:
                break
            if conflict == "all" and str(p[0].ops.get("src")) == str(p[0].ops.get("dst", "")):
                continue  # (mov r3, r3: the register holds the result already, a lost one does not show)
            pairs.append((p, chosen_states(rng, p[0], p[1])))
    hits: list[bool] = []
    for i in range(0, len(pairs), 2048):
        with Rig() as rig:
            hits += disturbed(*measure(pairs[i:i + 2048], rig)).any(1).tolist()
    texts = [f"{x.ins} ; {d}: {y.ins}" for (x, y, d), _ in pairs]
    if conflict == "some":
        of: dict[tuple[str, str, int], list[int]] = {}
        for k, ((x, y, d), _) in enumerate(pairs):
            of.setdefault((x.name, y.name, d), []).append(k)
        bad = [f"no choice is disturbed, such as {texts[ks[0]]}" for ks in of.values() if not any(hits[k] for k in ks)]
        r.count(f"{what}: pairs, {len(pairs)} register choices", len(of), len(bad), bad[:6])
    else:
        bad = [texts[k] for k, hit in enumerate(hits) if hit != (conflict == "all")]
        r.count(f"{what}: register choices", len(pairs), len(bad), bad[:6])


@functools.lru_cache(None)
def swept() -> tuple[str, ...]:
    """The instructions of the pairwise sweep: those of the documentation's table that need nothing around them (the others: ``hazards_apart.py``)."""
    data = load("hazards")
    return tuple(n for n in RUNNABLE if n in data and not NEEDS_MORE.match(n))


def names(pattern: str) -> list[str]:
    """The instructions of the sweep whose whole name matches."""
    return [n for n in swept() if re.fullmatch(pattern, n)]


def _out(name: str) -> dict | None:
    return next((o for o in isa.INS[name]["operands"] if o["dir"] == "out" and o["name"] in ("dst", "d0", "d")), None)


def kinds_of(name: str, operand: str) -> set[str]:
    o = next((o for o in isa.INS[name]["operands"] if o["name"] == operand), None)
    return {isa.kind(x) for x in isa.CLASSES.get(o["class"], ())} if o else set()


def cycle_of(name: str, operand: str) -> int:
    return next(o["cycle"] for o in isa.INS[name]["operands"] if o["name"] == operand)


R_WRITERS = r"(MOV_alu_mv_mv_mv_scl|MOV_alu_mv_mv_mv_cg|MOVXM|ADD_NC_.*|VEXTRACT_.*|VLT_.*|VGE_.*|VEQZ_.*|MOV_d\d)"  # encoded r destinations, mv or lng slot
FIXED = r"(VMAX_LT.*|VMIN_GE.*|VSUB_(LT|GE).*|VMAXDIFF_LT.*|VABS_GTZ.*|VNEG_GTZ.*|VBNEG_LTZ.*)"  # a result in r16 (and r17)
FIFO_STORES = r"(VST_PUSH.*|VST_FLUSH.*)"  # a result in r26
FIXED_CLASSES = ("mR16_vcompare", "mL8m", "mR31_divs", "mR26_fifo_st")


@part
def fixed_register_readers(r: Report) -> None:
    """Two readers of r registers share a bundle although one of them reads a fixed register: divs, sel or a FIFO store."""
    readers = names(r"(DIVS|SEL_.*|" + FIFO_STORES + ")")
    others = [n for n in names(".*") if any("r" in kinds_of(n, o["name"]) for o in isa.INS[n]["operands"] if o["dir"] == "in")]
    fam: list[tuple[str, str, int, Want | None, Want | None]] = [
        (a, b, 0, None, {o["name"]: ("r",) for o in isa.INS[b]["operands"] if o["dir"] == "in" and "r" in kinds_of(b, o["name"])})
        for a in readers for b in others if _free(a, b, 0)]
    over_registers(r, "fixed-register readers", fam, total=15000, conflict="none")


@functools.lru_cache(None)
def _listed() -> set[tuple[str, str, int]]:
    return {(x.split(" (")[0], y.split(" (")[0], k) for x, y, k in documented()}


def _free(a: str, b: str, d: int) -> bool:
    """Whether the two can be issued ``d`` cycles apart and the documentation lists no conflict for any kind of their registers."""
    listed = _listed()
    return (bool(d) or (isa.INS[a]["slot"] != isa.INS[b]["slot"] and fits(a, b))) and (a, b, d) not in listed and (d > 0 or (b, a, d) not in listed)


@part
def fixed_register_results(r: Report) -> None:
    """A result in a fixed register (of a vector compare, divs or a FIFO store) lands with a mov, add.nc or vextract into r, and with a delayed mov into
    another kind of register: both are right."""
    fixed = names(rf"({FIXED}|DIVS|{FIFO_STORES})")
    writers = [n for n in names(R_WRITERS) if (o := _out(n)) and "r" in kinds_of(n, o["name"])]
    fam: list[tuple[str, str, int, Want | None, Want | None]] = []
    for a in fixed:
        landing = next((o["cycle"] for o in isa.INS[a]["operands"] if o["dir"] == "out" and o["class"] in FIXED_CLASSES), None)
        if landing is None:
            continue
        for b in writers:
            o = _out(b)
            assert o
            d = landing - o["cycle"]
            if d >= 0 and _free(a, b, d):
                fam.append((a, b, d, None, {o["name"]: ("r",)}))
        for k in range(1, 7):
            b = f"MOV_d{k}"
            if b in isa.INS and (d := landing - (k + 1)) >= 0 and _free(a, b, d):
                fam.append((a, b, d, None, {"dst": ("p", "m", "dn", "dj", "dc", "el", "eh")}))
    over_registers(r, "fixed-register results", fam, total=18000, conflict="none")


@part
def rounding_mode(r: Report) -> None:
    """A block-float conversion and, one cycle later, a shifting or bf16-converting store or move: both read crRnd in that cycle and are right."""
    fam = [(a, b, 1, None, None) for a in names(r"VCONV_bfp16.*") for b in names(r"(VSRS_.*|VST_.*SRS.*|VST_.*CONV_bf16.*|VCONV_bf16_.*)") if _free(a, b, 1)]
    over_registers(r, "srs after a block-float conversion", fam, total=1500, conflict="none")


@part
def quad_and_vector_writes(r: Report) -> None:
    """A load into el, eh or q lands with a shift, pack or conversion into an x register, and a vunpack 6 cycles before a store of them: no conflict."""
    loads = [n for n in names(r"LDA_.*") if {"el", "q"} & kinds_of(n, "dst")]
    writers = names(r"(VSRS_.*_x_.*|VPACK_mv_pack_x.*|VCONV_bf16_fp32_mv_x.*|VFLOOR_.*_w)")
    fam: list[tuple[str, str, int, Want | None, Want | None]] = []
    for a in loads:
        for b in writers:
            d = cycle_of(a, "dst") - cycle_of(b, "dst")
            kinds = tuple({"el", "eh", "q"} & kinds_of(a, "dst"))
            if d >= 0 and _free(a, b, d):
                fam.append((a, b, d, {"dst": kinds}, None))
    over_registers(r, "el, eh or q with x", fam, total=1800, conflict="none")
    stores = [n for n in names(r"ST_.*") if {"el", "q"} & kinds_of(n, "src")]
    fam = [(a, b, 6, None, {"src": tuple({"el", "eh", "q"} & kinds_of(b, "src"))}) for a in names(r"VUNPACK_.*") for b in stores if _free(a, b, 6)]
    over_registers(r, "vunpack, then a store of el, eh or q", fam, total=200, conflict="none")


@part
def stores_that_collide(r: Report) -> None:
    """An integer vst.srs and a push or flush one cycle later always collide, and so do a part-word store and a converting push or flush 4 cycles later."""
    srs = names(r"VST_.*_SRS_.*")
    fam: list[tuple[str, str, int, Want | None, Want | None]] = [(a, b, 1, None, None) for a in srs for b in names(r"VST_(PUSH_512|FLUSH_512_(2D|normal_flush))")]
    over_registers(r, "vst.srs, then vst.push or vst.flush", fam, total=256, conflict="all")
    fam = [(a, b, 4, None, None) for a in names(r"ST_(2D_|3D_)?s(8|16)(_.*)?") for b in names(r"VST_(PUSH|FLUSH).*CONV.*")]
    over_registers(r, "st.s8 or st.s16, then a converting push or flush", fam, total=256, conflict="all")


@part
def shared_units(r: Report) -> None:
    """vsrs.4x and block-float conversions meet vpack and vconv.bf16 two cycles later, lda el/eh a vconv.bfp16 three later, vunpack a vpack six later."""
    x = r"(VPACK_.*|VCONV_bf16_.*_bf)"
    fam: list[tuple[str, str, int, Want | None, Want | None]] = [(a, b, 2, None, None) for a in names(r"VSRS_4x_.*") for b in names(x)]
    fam += [(a, b, 2, None, None) for a in names(r"VCONV_bfp16.*") for b in names(x)]
    over_registers(r, "vsrs.4x or vconv.bfp16, then vpack or vconv.bf16", fam, total=512, conflict="some")
    fam = [(a, b, 3, {"dst": ("el", "eh")}, None) for a in names(r"LDA_dms_lda_(idx_imm|pstm_nrm_imm)") for b in names(r"VCONV_bfp16.*")]
    over_registers(r, "lda el or eh, then vconv.bfp16", fam, total=256, conflict="some")
    fam = [(a, b, 6, None, None) for a in names(r"VUNPACK_.*") for b in names(r"VPACK_.*")]
    over_registers(r, "vunpack, then vpack", fam, total=256, conflict="some")


@part
def one_port_for_encoded_r(r: Report) -> None:
    """The instructions of the mv and lng slots with an encoded r destination share one write port: of two results that land together one is lost."""
    fam: list[tuple[str, str, int, Want | None, Want | None]] = []
    for a in names(r"(MOV_d\d|VLT_.*|VGE_.*|VEQZ_.*|VEXTRACT_(8|16|32).*)"):
        o = next((o for o in isa.INS[a]["operands"] if o["dir"] == "out" and {"r", "l"} & kinds_of(a, o["name"]) and len(isa.CLASSES[o["class"]]) > 1), None)
        for b in names(r"(MOV_alu_mv_mv_mv_scl|MOVXM|ADD_NC_mv_add_rr)") if o else []:
            assert o
            d = o["cycle"] - 1
            if d >= 0 and (d or fits(a, b)):
                fam.append((a, b, d, {o["name"]: tuple({"r", "l"} & kinds_of(a, o["name"]))}, {"dst": ("r",)}))
    over_registers(r, "two r results on the mv and lng slots' port", fam, total=1024, conflict="all")


@part
def dj_read_port(r: Report) -> None:
    """A mov that reads a dj register and an st of another one share a read port: the store goes wrong, and with one register in both nothing does."""
    rng = r.rng()
    movers = names(r"(MOV_alu_mv_mv_mv_scl|MOV_d\d)")
    stores = [n for n in names(r"ST_.*") if "dj" in kinds_of(n, "src") and "_s8" not in n and "[sp" not in isa.INS[n]["asm"]]
    pairs, same = [], []
    for k in range(r.pick(512, 64)):
        a, b = str(rng.choice(movers)), str(rng.choice(stores))
        regs = [f"dj{int(i)}" for i in rng.choice(8, 2, replace=False)]
        one = k % 4 == 0
        while True:
            x = draw(a, rng, {"src": ("dj",)})
            y = draw(b, rng, {"src": ("dj",)})
            x.ops["src"], y.ops["src"] = regs[0], regs[0 if one else 1]
            x.ins, y.ins = isa.I(a, **x.ops), isa.I(b, **y.ops)
            used = {str(x.ops["dst"])} & {*(str(v) for v in y.ops.values())}
            if not used and y.pointer not in (str(x.ops["dst"]),):
                break
        if not fits(a, b) or x.ins.slot == y.ins.slot:
            continue
        s = chosen_states(rng, x, y)
        pairs.append(((x, y, 0), s))
        same.append(one)
    with Rig() as rig:
        hit = disturbed(*measure(pairs, rig))
    differ = [int(hit[k].any()) != int(not one) for k, one in enumerate(same)]
    texts = [f"{x.ins} | {y.ins}" for ((x, y, _), _), bad in zip(pairs, differ, strict=True) if bad]
    r.count("another dj disturbs, the same dj does not", len(pairs), sum(differ), texts[:4])


def _control_jobs(item: tuple[str, str], rng: np.random.Generator) -> list[Job]:
    a, b = item
    first = isa.I("MOVX_mvx_cr_r", dst=a, src=f"r{int(rng.integers(16))}")
    seconds = (isa.I("MOV_alu_mv_mv_mv_scl", dst=b, src=f"r{16 + int(rng.integers(8))}"), isa.I("ADD_NC_mv_add_rr", dst=b, s0=f"r{24 + int(rng.integers(8))}", s1="r16"))
    return [Job([[first, second]], fuzz(blank(PER_CORE), rng), "two control registers written in one cycle") for second in seconds]


@part
def control_registers(r: Report) -> None:
    """Control registers other than the pairs of sign registers share no write port: any two are written in one cycle."""
    cr = [c for c in isa.CLASSES["OP_mCRm"] if c.startswith("cr")]
    other = [c for c in isa.CLASSES["OP_mMvSclDst"] if c.startswith("cr") or "Sign" in c]
    items = [(a, b) for a in cr for b in other if a != b]
    items += [(a, b) for a in (c for c in isa.CLASSES["OP_mCRm"] if "Sign" in c) for b in other if a[:-1] != b[:-1]]
    if r.quick:
        items = [items[i] for i in r.rng().choice(len(items), 64, replace=False)]
    sweep(r, _control_jobs, items, group=64)


# --- no interlock ----------------------------------------------------------------------------------------------------------

def _timed(job: tuple[list[tuple[tuple[str, str, int], int]], str]) -> tuple[int, int, list[str]]:
    """The cycles of documented pairs between two reads of the cycle counter, on the NPU and in the simulator, which knows no structural conflict."""
    item, _ = job
    rng = np.random.default_rng([k for _, k in item])
    code, states, regs = [], [], []
    for key, _ in item:
        found = first_case(key)
        assert found
        i, j = found
        d = key[2]
        used = registers_of(side(0).cases[i])[0] | registers_of(side(0).cases[i])[1] | registers_of(side(1).cases[j])[0] | registers_of(side(1).cases[j])[1]
        free = [f"l{k}" for k in range(8, 16) if not leaves_of(f"l{k}") & used][:2]
        if len(free) < 2:
            continue
        code.append(isa.program([I(COUNTER, dst=free[0]), 8, *body(i, j, d), 10, I(COUNTER, dst=free[1])], pad=False))
        states.append(random_states(rng, PER_CORE))
        regs.append((free, f"{describe((i, j, d))}"))
    with Rig() as rig:
        out = run(rig, [c for c in code for _ in range(PER_CORE)], np.concatenate(states))
    wrong = []
    for k, (c, s, (free, text)) in enumerate(zip(code, states, regs, strict=True)):
        o = out[PER_CORE * k:PER_CORE * (k + 1)]
        m = simulate_code(c, s)
        took = [(get(z, free[1], np.uint64) - get(z, free[0], np.uint64)).astype(np.int64) for z in (o, m)]
        if not done(o).all() or (took[0] != took[1]).any():
            wrong.append(f"{text}: {'no end' if not done(o).all() else f'{took[0][0]} cycles, expected {took[1][0]}'}")
    return len(code), len(wrong), wrong[:4]


@part
def no_interlock(r: Report) -> None:
    """A structural conflict neither stalls the core nor traps: a conflicting pair takes the cycles that the same bundles take without it."""
    keys = [k for k in sorted(documented()) if first_case(k)]
    pick = r.rng("pairs").choice(len(keys), r.pick(6000, 200), replace=False)
    items = [(keys[i], int(i)) for i in pick]
    for n, bad, texts in spread(_timed, [(items[i:i + 200], "") for i in range(0, len(items), 200)]):
        r.count("cycles of conflicting pairs", n, bad, texts)


# --- read ports and shared units ---------------------------------------------------------------------------------------------

def _simulate(job: tuple[list, np.ndarray, np.ndarray]) -> np.ndarray:
    """The simulator's states after a body, for the arbiter's states that the NPU's result fits."""
    code, s, npu = job
    return after_code(isa.program(code, pad=False), s, npu)


def as_simulated(r: Report, what: str, pairs: list[tuple[Pair, np.ndarray]], *, disturbs: bool = True) -> None:
    """Pairs that share a port or a unit: the NPU leaves what the simulator says, which has the rules of ``core/hazards.md``, and some of them (disturbs=False:
    none of them) leave something else than the two alone."""
    assert pairs, what
    with Rig() as rig:
        s, a, b, both = measure(pairs, rig)
    sim = list(spread(_simulate, [(joined(x, y, d), s[k], both[k]) for k, ((x, y, d), _) in enumerate(pairs)]))
    wrong = [k for k in range(len(pairs)) if compare(both[k], sim[k]).any()]
    texts = []
    for k in wrong[:3]:
        (x, y, d), _ = pairs[k]
        at = int(np.flatnonzero(compare(both[k], sim[k]))[0])
        texts.append(f"{x.ins} ; {d}: {y.ins}: {describe_state(x.ins, s[k][at], both[k][at], sim[k][at])}")
    r.count(what, len(pairs), len(wrong), texts)
    hit = disturbed(s, a, b, both).any(1)
    if disturbs:
        r.equal(f"{what}: the two disturb each other", bool(hit.any()), True)
    else:
        r.count(f"{what}: no disturbance", len(pairs), int(hit.sum()), [f"{x.ins} ; {d}: {y.ins}" for ((x, y, d), _), h in zip(pairs, hit, strict=True) if h][:3])


def some(rng: np.random.Generator, firsts: list[str], seconds: list[str], *, d: int, n: int, wa: Want | None = None, wb: Want | None = None,
         keep: Callable[[Case, Case], bool] | None = None) -> list[tuple[Pair, np.ndarray]]:
    """n pairs of random instructions of the two lists with random registers."""
    out: list[tuple[Pair, np.ndarray]] = []
    for _ in range(20 * n):
        if len(out) == n:
            break
        p = choose(rng, str(rng.choice(firsts)), str(rng.choice(seconds)), d=d, wa=wa, wb=wb)
        if p and (keep is None or keep(p[0], p[1])):
            out.append((p, chosen_states(rng, p[0], p[1])))
    return out


def no_stack(found: list[str]) -> list[str]:
    return [n for n in found if "[sp" not in isa.INS[n]["asm"]]


AGU_KINDS = ("p", "m", "dn", "dj", "dc")


@part
def address_read_port(r: Report) -> None:
    """A mov and an st of one bundle that read p, m, dn, dj, dc or sp as data share a read port: each gets an or of one register per file."""
    rng = r.rng()
    movers = names(r"(MOV_alu_mv_mv_mv_scl|MOV_d\d)")
    stores = no_stack(names(r"ST_(dms_sts|2D_dms|3D_dms).*"))
    pairs = some(rng, movers, stores, d=0, n=r.pick(1500, 100), wa={"src": AGU_KINDS}, wb={"src": AGU_KINDS})
    as_simulated(r, "mov and st read address registers", pairs)
    free = some(rng, movers, stores, d=0, n=r.pick(200, 30), wa={"src": AGU_KINDS}, wb={"src": ("r",)})
    as_simulated(r, "a pointer used as an address is not on that port", free, disturbs=False)
    # the or itself, for registers of two files: mov r0, p1 | st m2, [..] leaves p1 | m2 in both
    pairs = []
    for _ in range(r.pick(64, 16)):
        x = draw("MOV_alu_mv_mv_mv_scl", rng, {"src": ("p",), "dst": ("r",)})
        y = draw("ST_dms_sts_idx_imm", rng, {"src": ("m", "dn", "dc")})
        if x.pointer == y.pointer or str(x.ops["src"]) == y.pointer or str(x.ops["dst"]) in (str(y.ops["ptr"]), str(y.ops["src"])):
            continue
        pairs.append(((x, y, 0), chosen_states(rng, x, y)))
    with Rig() as rig:
        s, _, _, both = measure(pairs, rig)
    got, want = [], []
    for k, ((x, y, _), _) in enumerate(pairs):
        merged = get(s[k], str(x.ops["src"]), np.uint32) | get(s[k], str(y.ops["src"]), np.uint32)
        at = get(s[k], str(y.ops["ptr"]), np.uint32).astype(np.int64) - DM - (window(np.arange(PER_CORE)) - DM)
        stored = np.array([both[k][i, at[i]:at[i] + 4].view(np.uint32)[0] for i in range(PER_CORE)])
        got.append(np.stack([get(both[k], str(x.ops["dst"]), np.uint32), stored], 1) & 0xFFFFF)
        want.append(np.stack([merged, merged], 1) & 0xFFFFF)
    r.arrays("mov r, p with st m: both get the or", np.array(got), np.array(want), lambda k: f"{pairs[k][0][0].ins} | {pairs[k][0][1].ins}")


@part
def register_jump_read_port(r: Report) -> None:
    """A register jump reads its pointer through that port too: beside an st of an m, dn, dj or dc register it goes to the or of the two."""
    low, high = 0x1000, 0x0800
    sources = {"m2": 3, "dn1": 3, "dc5": 3, "dj3": 3, "p3": 1}  # (the block that runs: p3 is of the jump's own file)
    programs = []
    for k, src in enumerate(sources):
        c = Code()
        c.add(movxm("p5", low), movxm(src, high), NOP * 6)
        c.add(one_bundle(I("J_alumv_or", a="p5"), I("ST_dms_sts_idx_imm", src=src, ptr="p4", imm=0)), *[NOP] * 5)
        for mark_id, at in enumerate((low, high, low | high), 1):
            c.at(at)
            c.add(mark(mark_id), one_bundle(I("J_lng", i=EXIT)), *[NOP] * 5)
        programs.append(program(c, {"p4": DM + 0x2000 + 4 * k}))
    for (src, block), got in zip(sources.items(), run_traced(programs), strict=True):
        r.equal(f"j p5 | st {src}: the block that ran", got["trace"], [block])


@part
def r_second_port(r: Report) -> None:
    """The second source of add.nc and the data of st r, movs r, st.s8 and st.s16 share a read port: all get the register of the one issued last."""
    rng = r.rng()
    add, store, movs = ["ADD_NC_mv_add_rr"], no_stack(names(r"ST_dms_sts.*")), ["MOVS"]
    r_src: Want = {"src": ("r",)}
    pairs = some(rng, add, store, d=0, n=r.pick(200, 24), wb=r_src) + some(rng, add, movs, d=0, n=r.pick(200, 24), wb=r_src)
    part_word = names(r"ST_s(8|16)_(idx_imm|pstm_nrm_imm)")
    pairs += some(rng, part_word, add, d=6, n=r.pick(200, 24)) + some(rng, part_word, store, d=6, n=r.pick(200, 24), wb=r_src)
    pairs += some(rng, part_word, movs, d=6, n=r.pick(200, 24), wb=r_src)
    as_simulated(r, "readers of the second r port", pairs)


@part
def x_read_port(r: Report) -> None:
    """The data of a store, the index of vldb.4x and the source of vunpack share the x registers' read port, by its lanes and banks."""
    rng = r.rng()
    four = [n for n in RUNNABLE if n.startswith("VLDB_4x")]
    stores = no_stack(names(r"VST_(2D_|3D_)?dm.*_sts_(x|w)_.*"))
    packs = no_stack(names(r"VST_(2D_|3D_)?PACK_.*"))
    unpacks = names(r"VUNPACK_.*")
    pairs = some(rng, stores, four, d=0, n=r.pick(600, 48)) + some(rng, packs, four, d=0, n=r.pick(200, 16))
    for (x, _, _), s in pairs:  # (the lookup gets the store's data for its addresses, or the or of both: the data are addresses in the window too)
        src = str(x.ops["src"])
        put(s, src, (window(np.arange(PER_CORE))[:, None] + 64 * rng.integers(0, 4, (PER_CORE, nbytes(src) // 4))).astype(np.uint32))
    pairs += some(rng, unpacks, stores, d=6, n=r.pick(300, 24)) + some(rng, unpacks, four, d=6, n=r.pick(300, 24))
    as_simulated(r, "readers of the x port", pairs)


@part
def accumulator_read_port(r: Report) -> None:
    """The vec slot's second accumulator and the accumulator that a mv-slot instruction reads three bundles later share a read port: the later one is right."""
    rng = r.rng()
    vec = [n for n in swept() if isa.INS[n]["slot"] == "vec" and any(o["name"] == "acc2" for o in isa.INS[n]["operands"])]
    movers = [n for n in swept() if isa.INS[n]["slot"] == "mv" and any(o["name"] in ("src", "acc", "s1") and {"bm", "cm", "dm"} & kinds_of(n, o["name"])
                                                                      for o in isa.INS[n]["operands"] if o["dir"] == "in")]
    want: Want = {"src": ("bm", "cm", "dm")}
    pairs = some(rng, vec, movers, d=3, n=r.pick(1000, 80), wb=want)
    as_simulated(r, "vec accumulator, then an accumulator in the mv slot", pairs)


FIFO_PAIR = ({"lfl0", "lfl1"}, {"lfh0", "lfh1"})


@part
def fifo_read_port(r: Report) -> None:
    """A vmov and a vst of FIFO registers in one bundle share a read port: both get the or of the two, or the vmov's register when both are of one bank."""
    rng = r.rng()
    pairs = some(rng, ["VMOV_alu_mv_mv_x"], no_stack(names(r"VST_(2D_|3D_)?dmx_sts_fifohl.*")), d=0, n=r.pick(600, 80), wa={"src": ("lf", "sf", "lfe")})
    as_simulated(r, "vmov and vst read FIFO registers", pairs)
    with Rig() as rig:
        s, _, _, both = measure(pairs, rig)
    got, want, texts = [], [], []
    for k, ((x, y, _), _) in enumerate(pairs):
        a, z, dst = str(x.ops["src"]), str(y.ops["src"]), str(x.ops["dst"])
        if nbytes(dst) != 64:
            continue
        value = get(s[k], a) if a == z or {a, z} in FIFO_PAIR else get(s[k], a) | get(s[k], z)
        at = get(s[k], str(y.ops["ptr"]), np.uint32).astype(np.int64)
        at = at + (get(s[k], str(y.ops["dj"]), np.uint32) if "$dj]" in y.asm else 0) + (int(y.ops["imm"]) if "$imm]" in y.asm else 0)
        at = ((at & 0xFFFFF) - window(np.arange(PER_CORE))) & ~63
        stored = np.stack([both[k][i, at[i]:at[i] + 64] for i in range(PER_CORE)])
        got.append(np.concatenate([get(both[k], dst), stored], 1))
        want.append(np.concatenate([value, value], 1))
        texts.append(f"{x.ins} | {y.ins}")
    r.arrays("the or of the two FIFO registers, or the vmov's", np.array(got), np.array(want), lambda i: texts[i])


def _streams_apart(x: Case, y: Case) -> bool:
    """x: a pop or fill; y: a move or store of a half of the other stream's FIFO register."""
    mine = str(x.ops["fifo_reg"])[-1]
    other = str(y.ops.get("src") if isa.INS[y.name]["slot"] == "st" or y.ops.get("src") in ("lfl0", "lfh0", "lfl1", "lfh1") else y.ops.get("dst"))
    return other[:2] == "lf" and other[-1] in "01" and other[-1] != mine


@part
def pop_and_fifo_reads(r: Report) -> None:
    """A vst or vmov of a half of the other stream's FIFO register 6 cycles after a vlda.pop or vlda.fill takes the pop's place on that bank. Not after vldb."""
    rng = r.rng()
    halves = ("lfl0", "lfh0", "lfl1", "lfh1")
    stores = no_stack(names(r"VST_(2D_|3D_)?dmx_sts_fifohl.*"))
    for slot, disturbs in (("VLDA", True), ("VLDB", False)):
        pops = names(rf"{slot}_(POP|FILL)_.*")
        pairs = some(rng, pops, stores, d=6, n=r.pick(300, 40), wb={"src": halves}, keep=_streams_apart)
        pairs += some(rng, pops, ["VMOV_alu_mv_mv_x"], d=6, n=r.pick(300, 40), wb={"src": halves}, keep=_streams_apart)
        as_simulated(r, f"{slot.lower()} pop or fill, then a read of the other stream's half", pairs, disturbs=disturbs)


@part
def pop_and_fifo_writes(r: Report) -> None:
    """A vmov into a half of the other stream's FIFO register 5 cycles after a vlda.pop or vlda.fill: the pop does not write its own half. Not after vldb."""
    rng = r.rng()
    halves = ("lfl0", "lfh0", "lfl1", "lfh1")
    for slot, disturbs in (("VLDA", True), ("VLDB", False)):
        pairs = some(rng, names(rf"{slot}_(POP|FILL)_.*"), ["VMOV_alu_mv_mv_x"], d=5, n=r.pick(400, 60), wb={"dst": halves}, keep=_streams_apart)
        as_simulated(r, f"{slot.lower()} pop or fill, then a write of the other stream's half", pairs, disturbs=disturbs)


@part
def bypassed_operand(r: Report) -> None:
    """A result that reaches its reader over a bypass does not come through the register file's read port and is not disturbed on it."""
    rng = r.rng()
    add = "VADD_vmac_cm2_add_reg"
    n = r.pick(200, 24)
    jobs: list[tuple[list, list, np.ndarray, str]] = []
    for _ in range(n):
        d0, d1, d2, c3 = rng.choice(5, 4, replace=False)
        acc = "r0"
        first = isa.I(add, dst=f"dm{d0}", acc1=f"dm{d1}", acc2=f"dm{d2}", acc=acc)
        second = isa.I(add, dst=f"dm{d1}", acc1=f"dm{d2}", acc2=f"dm{d0}", acc=acc)  # (reads dm{d0} the cycle it lands: over the bypass)
        mover = isa.I("VMOV_alu_mv_mv_cm", dst=f"cml{c3}", src=f"cmh{d2}")
        s = fuzz(blank(PER_CORE), rng)
        jobs.append(([first, 1, second, 2, mover], [first, 1, second, 8], s, f"{first} ; 1: {second} ; 2: {mover}"))
    with Rig() as rig:
        out = [run(rig, [isa.program(j[k], pad=False) for j in jobs for _ in range(PER_CORE)], np.concatenate([j[2] for j in jobs])) for k in (0, 1)]
    with_, without = (o.reshape(n, PER_CORE, BLOCK) for o in out)
    got = np.array([get(with_[k], str(j[0][2].ops["dst"])) for k, j in enumerate(jobs)])
    want = np.array([get(without[k], str(j[0][2].ops["dst"])) for k, j in enumerate(jobs)])
    r.arrays("the sum that read over the bypass", got, want, lambda k: jobs[k][3])


UPS = r"VLDA_UPS_(2x|4x)_d.*"


@part
def ups_unit(r: Report) -> None:
    """vlda.ups and a vups 6 bundles later share the ups unit: the vups' factor, shift, sign and input are used for both."""
    rng = r.rng()
    pairs = some(rng, no_stack(names(UPS)), names(r"VUPS_.*"), d=6, n=r.pick(1000, 80))
    as_simulated(r, "vlda.ups, then vups", pairs)


@part
def float_to_fixed_unit(r: Report) -> None:
    """inv, sqrt and invsqrt with .flt2fx and a mov .flt2fx 3 bundles later share a converter: both destinations get the later number."""
    rng = r.rng()
    early = [n for n in swept() if n.startswith(("INV_", "INVSQRT_", "SQRT_")) and "_mOptConvDel" in n]
    pairs = some(rng, early, ["MOV_alu_mv_alu_flt2fx"], d=3, n=r.pick(600, 80))
    as_simulated(r, "inv, sqrt or invsqrt with .flt2fx, then mov .flt2fx", pairs)
    with Rig() as rig:
        _, _, _, both = measure(pairs, rig)
    got = np.array([get(both[k], str(x.ops["d0"]), np.uint32) for k, ((x, _, _), _) in enumerate(pairs)])
    want = np.array([get(both[k], str(y.ops["d0"]), np.uint32) for k, ((_, y, _), _) in enumerate(pairs)])
    r.arrays("the earlier instruction's destination holds the later one's number", got, want, lambda k: f"{pairs[k][0][0].ins} ; 3: {pairs[k][0][1].ins}")
