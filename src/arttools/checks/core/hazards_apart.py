"""Which instructions disturb each other, for those that need more than registers and memory: jumps, locks, streams, cascades, tile registers, the stack
pointer, the cycle counter, table lookups, and the undocumented forms that read what an earlier instruction left.

They run as the pairs of ``hazards.py`` do, each before and after every other instruction, 0 (one bundle) to 8 cycles apart, and what two leave together
has to be what each leaves alone. Code around the pair gives them what they need and makes their effect visible: a stream that comes back at the core's
own input, with two words in it before the pair; locks and tile registers that are read and set back after the pair; a mark behind the delay slots of
every jump, that a jump skips. Cascade instructions run with ``crSCDEn`` = ``crMCDEn`` = 0, so that they need no neighbour."""

from __future__ import annotations

import collections
import contextlib
import functools
import re
import tempfile
from pathlib import Path

import numpy as np

from ... import isa
from ...isa import I
from ...isa.encoding import fix_implied
from ...isa.state import AUX, BLOCK, MEM, OFF, PER_CORE, SR, done, pieces, window
from ...npu.harness import SETTLE, run, snippet_address
from ...npu.links import LOOPBACK
from ...npu.rig import Rig
from ..cases import FLOW, Case
from ..conflicts import fits
from ..leaves import leaves_of
from ..report import Report, part
from ..work import spread
from . import hazards
from .hazards import AGAIN, KEEP, LATER, NOPB, POOL, Side, common_states, documented, words

TM = 0x80000
LOCKS, COUNTERS = 0x1F000, 0x31520  # the values of the tile's own locks, 16 bytes apart; the performance counters, which stand still
OWN = 48  # the id of the first own lock
FIRST, SECOND = (("p6", "r16", "r17", "dj0"), ("p7", "r8", "r9", "dj2"))  # the registers of a side with a fixed purpose: a pointer to a tile register or a jump's target, a lock's id, its change, 0
SPECIAL = (FIRST, SECOND)
LOCK_OF = ((2, 3), (6, 7))  # per side: the lock that an immediate names, the one that a register names
FULL = 32  # a lock's value before the pair
STILL = 0x1234  # counter 0's, one more for each of the next ones; the sides use counters 1 and 2: with the OR of their addresses both would be on counter 3
ZERO, ONE = ("r7", "r15"), ("r6", "r14")  # conditions of jumps
GROUPS = ("plain", "stack", "jump")
NEVER = {"DONE": "the core stands still"}
END_OF_SLOTS, TARGET = 112, 140  # byte offsets in a jump's test: behind the delay slots, where the jump goes (a multiple of 16 in program memory)
BYTES = {"plain": 48, "jump": 192}
SP = "[sp"


def group_of(name: str) -> str:
    return "jump" if name in FLOW else "stack" if name.startswith("PADDXM") else "plain"


@functools.lru_cache(None)
def apart() -> tuple[str, ...]:
    """The instructions that the sweep of ``hazards.py`` leaves out."""
    return tuple(n for n in isa.INS if n not in hazards.swept() and n not in NEVER)


def resources(name: str) -> set[str]:
    """What two instructions can share besides registers and data memory: such a pair is not independent."""
    d = isa.INS[name]
    asm, out = d["asm"], set()
    if re.search(r"\bms\b|\bss\b", asm):  # (a write is what a read at the same loopback finds)
        out.add("stream")
    if name.startswith(("ACQ", "REL")):
        out.add("lock")
    if name in FLOW:
        out.add("jump")
    if SP in asm:
        out.add("sp")
    return out


def _case(name: str, k: int, rng: np.random.Generator) -> Case:
    """A case of ``name`` with registers of side ``k``."""
    d, (pointer, ident, change, zero) = isa.INS[name], SPECIAL[k]
    fixed: dict[str, str | int] = {}
    if name.startswith(("ACQ", "REL")):
        fixed = {"id": ident if name.endswith("_reg") else OWN + LOCK_OF[k][0], "s1": change if name.startswith("ACQ") else {"r17": "r18", "r9": "r10"}[change]}
    elif "_TM_" in name:
        fixed = {"ptr": pointer} | ({"dj": zero} if name.endswith("_idx") else {}) | ({"imm": 0 if "_idx" in name else 4} if "imm" in name else {})
    elif name in FLOW:
        fixed = {o["name"]: v for o in d["operands"] for v in [{"a": pointer, "s0": ZERO[k] if name == "JZ" else ONE[k], "i": 0}.get(o["name"])] if v is not None}
    elif name == "PADDXM_pstm_sp_imm":
        fixed = {"imm": 64}
    elif name == "PADDXM_pstm_sp":
        fixed = {"mod": f"m{4 + 2 * k}"}
    for _ in range(5000):
        ops = isa.random_ops(name, rng) | fixed
        for o in d["operands"]:
            if "tied" in o:
                ops[o["name"]] = ops[o["tied"]]
        ops = fix_implied(name, ops)
        if set(hazards.LOOPS) & {str(v) for v in ops.values()}:
            continue
        free = [leaves_of(str(ops[o["name"]])) for o in d["operands"] if isinstance(ops[o["name"]], str) and len(isa.CLASSES[o["class"]]) > 1]
        if any(f - POOL[k] for f in free):
            continue
        return Case(name, ops, rng)
    raise ValueError(name)


@functools.lru_cache(None)
def side(k: int, group: str) -> Side:
    """The instructions of a group with the registers of side ``k``."""
    out = Side([], [], [], [], [])
    rng = np.random.default_rng([2, k])
    for name in (n for n in apart() if group_of(n) == group):
        c = _case(name, k, rng)
        reads, writes = hazards.registers_of(c)
        out.cases.append(c)
        out.labels.append(name)
        out.reads.append(reads)
        out.writes.append(writes)
        out.code.append(isa.program([c.ins], pad=False))
    return out


def sides(which: tuple[str, str]) -> tuple[Side, Side]:
    """The first and the second instructions of an experiment; "all": those of ``hazards.py``."""
    return tuple(hazards.side(k) if g == "all" else side(k, g) for k, g in enumerate(which))  # ty: ignore[invalid-explicit-return]


def group_with(which: tuple[str, str]) -> str:
    """What has to be around the pairs of an experiment."""
    return "+".join(g for g in GROUPS if g in which)


def states(which: tuple[str, str], rng: np.random.Generator) -> np.ndarray:
    """``common_states`` with the values that the instructions of ``which`` need, at the 16 places."""
    s = common_states(rng)

    def word(reg: str, v: int | np.ndarray) -> None:
        s[:, OFF[reg][0]:OFF[reg][0] + 4] = np.broadcast_to(np.asarray(v, np.int64) & 0xFFFFFFFF, (PER_CORE,)).astype(np.uint32)[:, None].view(np.uint8)
    s[:, :MEM] ^= np.arange(PER_CORE, dtype=np.uint8)[:, None]  # (a load that goes to another test's memory finds other data there)
    word("crSCDEn", 0)
    word("crMCDEn", 0)
    word("r26", 27)  # (odd: the conditional lock instructions run)
    target = np.array([_address(group_with(which), k) for k in range(PER_CORE)]) + TARGET
    for k, g in enumerate(which):
        if g == "all":
            continue
        pointer, ident, change, zero = SPECIAL[k]
        word(zero, 0)
        word(ident, OWN + LOCK_OF[k][1])
        word(change, -1)
        word({"r17": "r18", "r9": "r10"}[change], 1)
        word(pointer, target if g == "jump" else TM + COUNTERS + 4 + 4 * k)
        word(ZERO[k], 0)
        word(ONE[k], 5)
        word(f"m{4 + 2 * k}", -128)
        if g == "jump":
            word("lr", target)
        for c in side(k, g).cases:
            if c.name.startswith("VLDB_4x"):
                o, n = OFF[str(c.ops["src"])] if str(c.ops["src"]) in OFF else (OFF["x" + str(c.ops["src"])[2:]][0], 32)
                at = window(np.arange(PER_CORE))[:, None] + 192 + 320 * k + 64 * rng.integers(0, 3, (PER_CORE, n // 4)) + 4 * rng.integers(0, 16, (PER_CORE, n // 4))
                s[:, o:o + n] = at.astype(np.uint32).view(np.uint8)
    return s


STR, LDR, MOVE = "ST_dms_sts_spill", "LDA_dms_lda_spill", "MOV_alu_mv_mv_mv_scl"
ROOM = [AUX + 4 * i for i in range(1, 16) if i not in (2, 8)]  # (words of the block that are free: 2 and 8 are those of the scalar spills)


def _save(reg: str, k: int) -> I:
    return I(STR, src=reg, imm=ROOM[k] - BLOCK)


@functools.lru_cache(None)
def around(group: str, place: int) -> tuple[bytes, bytes]:
    """The code before and after a pair. group: a name of GROUPS, or two with a "+"."""
    # (the new sp is kept in lc; le is 0, so there is no loop)
    stack = isa.program([10, I(MOVE, dst="lc", src="sp"), 4, I("MOVXM", dst="sp", i=window(place) + BLOCK), 2], pad=False) if "stack" in group else b""
    if "plain" not in group:
        return b"", stack
    send = I("MOV_tlast", src="r0")
    # (two words wait at the input; the block-float converter and the bus of the mv slot hold x0 and what is made of it)
    before = [send, send, I("VCONV_bfp16ebs8_fp32", dst="ex0", src="dm0"), 8, *[I(LDR, dst=q, imm=OFF[q][0] - BLOCK) for q in ("el0", "eh0")],
              I("VLDA_dmx_lda_x_spill", dst="x0", imm=OFF["x0"][0] - BLOCK), 10, I("VMOV_alu_mv_mv_x", dst="x0", src="x0"), 20]
    after: list = [SETTLE, _save("r0", 0), I(MOVE, dst="ls", src="p0"), I("MOVX_alu_cg", dst="r0", i=77), 1, send, 26]
    for j in range(4):
        after += [I("MOV_nb_lda", dst="r0"), 6, _save("r0", 1 + j)]
    after += [I("MOV_nb_lda", dst="r0"), 6]
    tile = [(LOCKS + 16 * i, FULL) for i in (*LOCK_OF[0], *LOCK_OF[1])] + [(COUNTERS + 4 * i, STILL + i) for i in range(4)]
    # (one load a cycle: each is stored 7 cycles later, before the next one's value lands)
    ops: list[list[I]] = [[] for _ in range(len(tile) + 8)]
    for j, (a, _) in enumerate(tile):
        ops[j].append(I("MOVXM", dst="p0", i=TM + a))
        ops[j + 1].append(I("LDA_TM_idx_imm", dst="r0", ptr="p0", imm=0))
        ops[j + 8].append(_save("r0", 5 + j))
    after += [[*sorted(x, key=lambda i: i.slot != "lng")] for x in ops[:-1]] + [ops[-1]]
    for a, v in tile:
        after += [I("MOVXM", dst="p0", i=TM + a), I("MOVX_alu_cg", dst="r0", i=v) if -1024 <= v < 1024 else I("MOVXM", dst="r0", i=v), I("ST_TM_idx_imm", src="r0", ptr="p0", imm=0)]
    after += [I(LDR, dst="r0", imm=ROOM[0] - BLOCK), I(MOVE, dst="p0", src="ls"), 8]
    return isa.program(before, pad=False), stack + isa.program(after, pad=False)


BUS = 0x32038  # Core_Processor_Bus: lda.tm and st.tm wait for ever without bit 0
SETUP = [(-1, BUS, 1), *LOOPBACK, *((-1, LOCKS + 16 * i, FULL) for i in range(8)), *((-1, COUNTERS + 4 * i, STILL + i) for i in range(4))]


def _before_jump(group: str, place: int) -> bytes:
    """The code before a jump's test, a multiple of 16 bytes."""
    before = around(group, place)[0]
    return NOPB * (-len(before) % 16 // 2) + before


@functools.lru_cache(None)
def _address(group: str, place: int) -> int:
    """Where a jump's test begins in program memory."""
    before = len(_before_jump(group, place))
    a = snippet_address(before + BYTES["jump"] + len(around(group, place)[1]), place) + before
    assert (a + TARGET) % 16 == 0
    return a


def _placed(i: I, address: int) -> I:
    """A jump to the target of the test at ``address``."""
    return I(i.name, **{**i.ops, "i": address + TARGET}) if i.name in FLOW and "i" in i.ops else i


def _jump_code(group: str, first: I | None, second: I | None, d: int, place: int) -> bytes:
    """A jump among them ends its delay slots at END_OF_SLOTS; behind them a mark (lc), then the target."""
    a = _address(group, place)
    x, y = (None if i is None else _placed(i, a) for i in (first, second))
    if x is not None and y is not None and not d:
        bundles, jump = [isa.bundle([x, y])], 0
    else:
        bundles = [NOPB] * (d + 1)
        if x is not None:
            bundles[0] = isa.program([x], pad=False)
        if y is not None:
            bundles[-1] = isa.program([y], pad=False)
        jump = next((t for t, i in ((0, x), (d, y)) if i is not None and i.name in FLOW), 0)
    slots, late = bundles[:jump + 6], bundles[jump + 6:]
    head = b"".join(slots) + NOPB * (jump + 6 - len(slots))
    mark = isa.program([I("MOVXM", dst="lc", i=0x5A5)], pad=False)
    code = NOPB * ((END_OF_SLOTS - len(head)) // 2) + head + mark + NOPB * ((TARGET - END_OF_SLOTS - len(mark)) // 2) + b"".join(late)
    return _before_jump(group, place) + code + NOPB * ((BYTES["jump"] - len(code)) // 2) + around(group, place)[1]


def test_code(group: str, first: Case | None, second: Case | None, d: int, place: int) -> bytes:
    if "jump" in group:
        return _jump_code(group, first.ins if first else None, second.ins if second else None, d, place)
    before, after = around(group, place)
    x, y = (c.ins if c else None for c in (first, second))
    body = isa.bundle([x, y]) if x and y and not d else b"".join([
        isa.program([x], pad=False) if x else b"", NOPB * (d - 1) if x and y else b"", isa.program([y], pad=False) if y else b""])
    return before + body + NOPB * ((BYTES["plain"] - len(body)) // 2) + after


HISTORY = {"VMOV_alu_mv_mv_bus": re.compile("mv$"), "VCONV_bfp16ebs16_last": re.compile("st$")}


def left_by(first: str, second: str) -> bool:
    """Whether ``second`` reads what ``first`` can have left in the data path: its result alone is then the one long after ``first``."""
    return any(second.startswith(p) and bool(slot.search(isa.INS[first]["slot"])) for p, slot in HISTORY.items())


def independent(A: Side, a: int, B: Side, b: int) -> bool:
    x, y = A.cases[a].name, B.cases[b].name
    return not (A.writes[a] & B.reads[b] or B.writes[b] & A.reads[a] or (A.writes[a] & B.writes[b]) - set(SR) or resources(x) & resources(y))


def possible(x: Case, y: Case, d: int) -> bool:
    return d > 0 or (x.ins.slot != y.ins.slot and fits(x.name, y.name))


def _elsewhere(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The bytes of the stream's words that differ in more than a tile's place and the parity."""
    part = slice(ROOM[1], ROOM[4] + 4)
    return (((x[part].copy().view(np.uint32) ^ y[part].copy().view(np.uint32)) & 0x7000FFFF) != 0).repeat(4)


def judge(which: tuple[str, str], group: str, pairs: np.ndarray, st: np.ndarray, refs: tuple[np.ndarray, np.ndarray], *, single: bool = False, rig: Rig | None = None) -> np.ndarray:
    """What is wrong of each pair [m, 3], as ``hazards.judge_pairs``. single: each has a core to itself: a jump that goes astray then disturbs no other test."""
    A, B = sides(which)
    code = [test_code(group, A.cases[a], B.cases[b], d, i % PER_CORE) for i, (a, b, d) in enumerate(pairs.tolist())]
    at = np.arange(len(pairs))
    if single:
        at = at * PER_CORE + at % PER_CORE
        code = [code[i // PER_CORE] if i == at[i // PER_CORE] else test_code(group, None, None, 0, i % PER_CORE) for i in range(len(pairs) * PER_CORE)]
    place = np.arange(len(pairs)) % PER_CORE
    s = st[place]
    late = [i for i, (a, b, _) in enumerate(pairs.tolist()) if left_by(A.cases[a].name, B.cases[b].name)]
    with contextlib.nullcontext(rig) if rig else Rig() as r:
        out = run(r, code, st[np.arange(len(code)) % PER_CORE], cycles=1 << 15, setup=SETUP)[at]
        long = run(r, [test_code(group, A.cases[pairs[i, 0]], B.cases[pairs[i, 1]], 16, i % PER_CORE) for i in late], s[late], cycles=1 << 15, setup=SETUP) if late else None
        # (the places of ``late`` are not those of the tests: only registers that do not depend on the place are taken from it)
    what = np.where(done(out), 0, 8)
    ra, rb = refs[0][pairs[:, 0], place].copy(), refs[1][pairs[:, 1], place].copy()
    if long is not None:
        for i, o in zip(late, long, strict=True):
            for q in B.writes[pairs[i, 1]]:
                rb[i, OFF[q][0]:OFF[q][0] + OFF[q][1]] = o[OFF[q][0]:OFF[q][0] + OFF[q][1]]
    for i, (a, b, _) in enumerate(pairs.tolist()):  # (the counter's value: any small number is right)
        for c, ref in ((A.cases[a], ra), (B.cases[b], rb)):
            if "cntr" in c.asm:
                lo = pieces(str(c.ops["dst"]))[0][0]
                v = int(out[i, lo:lo + 4].view(np.uint32)[0])
                if 64 < v < 1 << 15:
                    ref[i, lo:lo + 4] = out[i, lo:lo + 4]
    base_a, base_b = refs[0][-1, place], refs[1][-1, place]  # (what the code around leaves without the pair)
    ca, cb = ra != base_a, rb != base_b
    ne = (out != np.where(cb, rb, ra)) & KEEP
    ne[:, ROOM[0]:ROOM[0] + 4] = False  # (r0 is compared itself)
    for i, (a, b, _) in enumerate(pairs.tolist()):
        if any(c.name.startswith("MOV_PH") for c in (A.cases[a], B.cases[b])):  # (a packet header holds the tile's place, bits 16 to 27, and the parity)
            ne[i, ROOM[1]:ROOM[4] + 4] &= _elsewhere(out[i], np.where(cb[i], rb[i], ra[i]))
    for k in np.flatnonzero(ne.any(1)):
        what[k] |= (ne[k] & ca[k]).any() | 2 * (ne[k] & cb[k]).any() | 4 * (ne[k] & ~ca[k] & ~cb[k]).any()
    return what


def alone(which: tuple[str, str], group: str, st: np.ndarray, rig: Rig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per side [cases + 1, 16, BLOCK]: what each instruction leaves alone; the last: nothing in the pair's place."""
    out = []
    for k, S in enumerate(sides(which)):
        code = [test_code(group, *((c, None) if k == 0 else (None, c)), 0, p) for c in (*S.cases, None) for p in range(PER_CORE)]
        with contextlib.nullcontext(rig) if rig else Rig() as r:
            o = run(r, code, np.tile(st, (len(S.cases) + 1, 1)), cycles=1 << 15, setup=SETUP)
        o = o.reshape(len(S.cases) + 1, PER_CORE, BLOCK)
        bad = [S.labels[i] for i in np.flatnonzero(~done(o.reshape(-1, BLOCK)).reshape(-1, PER_CORE).all(1)) if i < len(S.cases)]
        if bad:
            raise RuntimeError(f"alone these do not get to the end of their test: {bad}")
        out.append(o)
    return out[0], out[1]


def _observe(job: tuple[tuple[str, str], str, list[int], range, str]) -> tuple[list[tuple[int, int, int, int]], int]:
    which, group, rows, distances, tmp = job
    A, B = sides(which)
    pairs = np.array([(a, b, d) for a in rows for b in range(len(B.cases)) if independent(A, a, B, b) for d in distances if possible(A.cases[a], B.cases[b], d)], np.int64)
    if not len(pairs):
        return [], 0
    st, ra, rb = (np.load(Path(tmp) / f"{n}.npy", mmap_mode="r") for n in ("st", "a", "b"))
    out: list[tuple[int, int, int, int]] = []
    for i in range(0, len(pairs), 16384):
        p = pairs[i:i + 16384]
        w = judge(which, group, p, np.asarray(st), (ra, rb))
        if w.any():  # (what a disturbed pair stores or where it jumps can spoil the other tests of its core)
            at = np.flatnonzero(w)
            w[at] = judge(which, group, p[at], np.asarray(st), (ra, rb), single=True)
        out += [(int(p[k, 0]), int(p[k, 1]), int(p[k, 2]), int(w[k])) for k in np.flatnonzero(w)]
    return out, len(pairs)


EXPERIMENTS = [("plain", "all"), ("all", "plain"), ("plain", "plain"), ("stack", "all"), ("all", "stack"), ("stack", "plain"), ("plain", "stack"),
               ("jump", "all"), ("all", "jump"), ("jump", "plain"), ("plain", "jump"), ("jump", "stack"), ("stack", "jump")]


def observe(which: tuple[str, str], group: str, rng: np.random.Generator, *, every: int = 1) -> tuple[dict[tuple[str, str, int], int], dict[tuple[str, str, int], str], int]:
    """Every pair of an experiment (of ``every`` first instructions one): (first, second, distance) -> what is wrong; an example of each; the number of tests."""
    st = states(which, rng)
    refs = alone(which, group, st)
    A, B = sides(which)
    n = len(A.cases)
    seen: dict[tuple[str, str, int], int] = {}
    example: dict[tuple[str, str, int], str] = {}
    tests = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, v in zip(("st", "a", "b"), (st, *refs), strict=True):
            np.save(Path(tmp) / f"{name}.npy", v)
        rows = [r.tolist() for r in np.array_split(np.arange(int(rng.integers(every)), n, every), max(1, n // every // 6))]
        for found, m in spread(_observe, [(which, group, r, range(LATER + 1), tmp) for r in rows], workers=16):
            tests += m
            for a, b, d, w in found:
                key = A.labels[a], B.labels[b], d
                seen[key] = seen.get(key, 0) | w
                example.setdefault(key, f"{A.cases[a].ins} ; {d}: {B.cases[b].ins}")
    return seen, example, tests


def against_table(r: Report, number: int) -> None:
    """The pairs of an experiment: disturbed exactly as documented."""
    which = EXPERIMENTS[number]
    group = group_with(which)
    A, B = sides(which)
    label = f"{which[0]} instructions, then {which[1]}"
    every = r.pick(1, 6)
    rng = r.rng("state", number)
    seen, example, tests = observe(which, group, rng, every=every)
    at: list[dict[str, list[int]]] = [collections.defaultdict(list), collections.defaultdict(list)]
    for S, v in zip((A, B), at, strict=True):
        for i, n in enumerate(S.labels):
            v[n].append(i)
    table = {k: w for k, w in documented().items() if k[0] in at[0] and k[1] in at[1]}

    def pairs(k: tuple[str, str, int]) -> list[tuple[int, int, int]]:  # (a label with a kind of register stands for a case that writes it and one that reads it)
        return [(a, b, k[2]) for a in at[0][k[0]] for b in at[1][k[1]] if independent(A, a, B, b) and possible(A.cases[a], B.cases[b], k[2])]
    hidden = lambda k: "_scd_" in k[0] and k[1] == "VMOV_alu_mv_mv_zero" and not seen.get(k)  # (without a word from the cascade both results are 0)
    odd = sorted(k for k in {*seen, *(table if every == 1 else ())} if not hidden(k) and bool(seen.get(k)) != bool(table.get(k)) and pairs(k))
    for turn in range(AGAIN):  # (two results may agree by chance, and a jump that goes astray may do no harm at one place of program memory: each at four places)
        if not odd:
            break
        rng = r.rng("state", number, turn + 1)
        st = states(which, rng)
        again = np.array([(n, *p) for n, k in enumerate(odd) for p in pairs(k)] * 4)
        again = again[rng.permutation(len(again))]
        what = judge(which, group, again[:, 1:], st, alone(which, group, st), single=True)
        odd = [k for n, k in enumerate(odd) if bool(what[again[:, 0] == n].any()) != bool(table.get(k))]
    r.count(label, tests, len(odd), [f"{example.get(k) or k}: NPU {words(seen.get(k, 0))}, documented {words(table.get(k, 0))}" for k in odd[:8]])


@part
def streams_locks_and_tile(r: Report) -> None:
    """Locks, stream moves, cascade forms, tile register accesses, table lookups, the counter and the undocumented forms disturb others, and are disturbed, exactly in the documented pairs."""
    for k in range(3):
        against_table(r, k)


@part
def stack_pointer(r: Report) -> None:
    """``paddxm`` of sp uses the address adder of the lda slot: it disturbs the accesses of its bundle that use it, and nothing at a distance."""
    for k in range(3, 7):
        against_table(r, k)


@part
def jumps(r: Report) -> None:
    """A jump disturbs others, and is disturbed, only in the documented pairs of one bundle, whether they stand before it, in its delay slots or at its target."""
    for k in range(7, len(EXPERIMENTS)):
        against_table(r, k)
