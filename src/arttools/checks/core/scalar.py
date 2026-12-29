"""The scalar integer ALU on the r registers: its results for billions of inputs and for corner operands, ``srCarry``, the division step, two results that
arrive in one register, the cycle in which each source is read, and the short sequences that stand for longer ones."""

from __future__ import annotations

import dataclasses
import functools
import itertools
from pathlib import Path

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import blank, get, put, window
from ...npu.harness import run
from ...npu.rig import DM, Rig
from ...sim import machine
from ..cases import Case
from ..code import NOP, Code, b, movxm
from ..fuzz import fuzz
from ..report import Report, part
from ..sweep import Job, sweep
from ..work import spread

PROGRAMS = Path(__file__).parent.parent / "programs"
M32 = 0xFFFFFFFF
FAMILY = ["ABS", "ADC", "ADD_add_r_ri", "ADD_alu_r_rr", "AND", "ASHL", "CLB", "CLZ", "DIVS", "EQ", "EQZ", "EXTEND_s16", "EXTEND_s8", "EXTEND_u16",
          "EXTEND_u8", "GE", "GEU", "LSHL", "LT", "LTU", "MAC", "MSC", "MUL", "NE", "NEZ", "OR", "POPCOUNT", "SBC", "SEL_EQZ", "SEL_NEZ", "SUB", "XOR"]
CARRY_WRITERS = {"ADD_alu_r_rr", "ADD_add_r_ri", "ADC", "SUB", "SBC", "ABS"}
CARRY_READERS = {"ADC", "SBC"}
MOVE = "MOV_alu_mv_mv_mv_scl"


def alu(name: str, d: str, a: str, c: str) -> isa.I:
    return I(name, d0=d, s0=a, s1=c)


def one(name: str, d: str, a: str) -> isa.I:
    return I(name, d0=d, s0=a)


def plus(d: str, a: str, k: int) -> isa.I:
    return I("ADD_add_r_ri", d0=d, s0=a, imm=k)


def mov(d: str, a: str) -> isa.I:
    return I(MOVE, dst=d, src=a)


# --- billions of inputs: a loop on each core returns two weighted sums of its results y(x) -------------------------------
# sum(y * w) and sum((y >> 16) * w), w = (x * K) | 1: the second weighs the upper half by itself, so that wrong top bits of two results do not cancel

K = 2654435761
AMOUNTS = (0x87654321, 0x7654321F)  # the values that are shifted by every amount
CONSTANTS = {"r13": 0x9E3779B1, "r14": 0x85EBCA6B, "r15": -15, "r16": -13, "r19": 31, "r20": 0, "r21": -27, "r22": AMOUNTS[0], "r23": AMOUNTS[1]}
CARRY = [mov("r4", "srCarry")]
# r10, r11, r12: three pseudo-random words of x (multiplications and xor-shifts, one bijection after the other)
HASH = [alu("MUL", "r10", "r0", "r13"), 1, alu("LSHL", "r9", "r10", "r15"), alu("XOR", "r10", "r10", "r9"),
        alu("MUL", "r11", "r10", "r14"), 1, alu("LSHL", "r9", "r11", "r16"), alu("XOR", "r11", "r11", "r9"),
        alu("MUL", "r12", "r11", "r13"), 1, alu("LSHL", "r9", "r12", "r15"), alu("XOR", "r12", "r12", "r9")]
BIT = [alu("AND", "r6", "r12", "r8"), alu("LSHL", "r9", "r12", "r21"), alu("LSHL", "r6", "r6", "r9")]  # r6: 0, or one bit at a random place
NARROW = [alu("AND", "r9", "r11", "r19"), alu("SUB", "r9", "r20", "r9"), alu("LSHL", "r6", "r12", "r9")]  # r6: a number of a random width


@dataclasses.dataclass(frozen=True)
class Loop:
    """``body`` computes r4 from r0 = x. every: x runs through all 2^32 values; else 2^28 of them and the pseudo-random words of each."""

    group: str
    what: str
    body: list
    every: bool


def _loops() -> list[Loop]:
    out = [Loop("count", n, [one(n, "r4", "r0")], True) for n in ("ABS", "CLZ", "CLB", "POPCOUNT")]
    out.append(Loop("count", "ABS: srCarry", [one("ABS", "r6", "r0"), *CARRY], True))
    out += [Loop("extend", n, [one(n, "r4", "r0")], True) for n in ("EXTEND_s8", "EXTEND_s16", "EXTEND_u8", "EXTEND_u16", "EQZ", "NEZ")]
    for imm in (-64, -1, 63):
        out.append(Loop("imm", f"add #{imm}", [plus("r4", "r0", imm)], True))
        out.append(Loop("imm", f"add #{imm}: srCarry", [plus("r6", "r0", imm), *CARRY], True))
    out += [Loop("amount", f"{n} {CONSTANTS[r]:#x}", [alu(n, "r4", r, "r0")], True) for n, r in itertools.product(("LSHL", "ASHL"), ("r22", "r23"))]
    out += [Loop("pairs", n, [*HASH, alu(n, "r4", "r10", "r11"), 1], False) for n in ("ADD_alu_r_rr", "SUB", "AND", "OR", "XOR", "MUL", "LSHL", "ASHL")]
    out += [Loop("pairs", f"{n}: srCarry", [*HASH, alu(n, "r4", "r10", "r11"), *CARRY], False) for n in ("ADD_alu_r_rr", "SUB")]
    for n, flag in itertools.product(("ADC", "SBC"), (False, True)):
        body = [*HASH, mov("srCarry", "r12"), alu(n, "r4", "r10", "r11"), *(CARRY if flag else [])]
        out.append(Loop("pairs", f"{n}{': srCarry' if flag else ''}", body, False))
    out += [Loop("decide", f"{n} of equal or one bit apart", [*HASH, *BIT, alu("XOR", "r11", "r10", "r6"), alu(n, "r4", "r10", "r11")], False)
            for n in ("EQ", "NE")]
    out += [Loop("decide", f"{n} of pairs that differ in their low bits", [*HASH, *NARROW, alu("XOR", "r11", "r10", "r6"), alu(n, "r4", "r10", "r11")], False)
            for n in ("LT", "LTU", "GE", "GEU")]
    out += [Loop("decide", n, [*HASH, alu("OR", "r4", "r12", "r12"), alu(n, "r4", "r10", "r11"), 1], False) for n in ("MAC", "MSC")]
    out += [Loop("decide", f"{n}, r27 0 or one bit", [*HASH, *BIT, alu("OR", "r27", "r6", "r6"), I(n, d0="r4", s0="r10", s1="r11", s2="r27")], False)
            for n in ("SEL_EQZ", "SEL_NEZ")]
    near = [alu("ADD_alu_r_rr", "r11", "r10", "r10"), alu("XOR", "r11", "r11", "r6")]  # (a divisor near 2 * r10)
    for (what, div), quotient in itertools.product((("any divisor", HASH), ("divisor near the remainder", [*HASH, *NARROW, *near])), (False, True)):
        step = I("DIVS", d0="r9" if quotient else "r4", sd="r31", s0="r10", s1="r11")
        body = [*div, alu("OR", "r31", "r12", "r12"), step] + ([alu("OR", "r4", "r31", "r31")] if quotient else [])
        out.append(Loop("decide", f"DIVS, {what}{': r31' if quotient else ''}", body, False))
    return out


LOOPS = _loops()


def loop_program(body: list, count: int) -> bytes:
    """x0 from data word 2; ``count`` times: the body, then the sums r3 and r18; they and the last x go to data words 0, 1 and 3."""
    c = Code(0)
    c.add(movxm("p0", DM), NOP, NOP, b(I("LDA_dms_lda_idx_imm", dst="r0", ptr="p0", imm=8)))
    c.add(*[movxm(r, v) for r, v in ({"r1": count, "r2": K, "r8": 1, "r3": 0, "r18": 0, "r17": -16} | CONSTANTS).items()], 8)
    c.at((c.pc + 15) & ~15)
    top = c.pc
    c.add(*[b(*x) if isinstance(x, list) else b(x) if isinstance(x, isa.I) else NOP * x for x in body])
    c.add(*[b(x) for x in (alu("MUL", "r5", "r0", "r2"), plus("r1", "r1", -1), alu("OR", "r5", "r5", "r8"), alu("MUL", "r7", "r4", "r5"),
                           alu("LSHL", "r6", "r4", "r17"), alu("MUL", "r6", "r6", "r5"), alu("ADD_alu_r_rr", "r3", "r3", "r7"))])
    c.add(b(I("JNZ", s0="r1", i=top)), b(plus("r0", "r0", 1)), b(alu("ADD_alu_r_rr", "r18", "r18", "r6")), NOP, NOP, NOP)
    c.add(*[b(I("ST_dms_sts_idx_imm", src=r, ptr="p0", imm=at)) for r, at in (("r3", 0), ("r18", 4), ("r0", 12))], NOP, NOP, NOP)
    c.at((c.pc + 15) & ~15)
    c.add(b(I("J_lng", i=c.pc)), *[NOP] * 5)
    return c.build()


class Values:
    """As much of ``machine.Machine`` as an instruction on registers alone needs, for 2^18 values of x."""

    def __init__(self, x: np.ndarray):
        self.n = len(x)
        self.regs = {r: np.array([v & M32], np.uint32) for r, v in CONSTANTS.items()}
        self.regs |= {"r0": x, "r8": np.array([1], np.uint32), "srCarry": np.array([0], np.uint32)}

    def get(self, r: str) -> np.ndarray:
        return np.broadcast_to(self.regs[r], self.n)

    def __setitem__(self, r: str, v: np.ndarray) -> None:
        v = np.asarray(v).astype(np.uint32, copy=False)  # (the low 32 bits)
        self.regs[r] = v & np.uint32(1) if r == "srCarry" else v


CHUNK = 1 << 16


def _sums(job: tuple[int, int, int]) -> tuple[int, int]:
    """The simulator's two sums of loop ``job[0]`` over x = start .. start + count - 1."""
    case, start, count = job
    total = [0, 0]
    for at in range(start, start + count, CHUNK):
        x = np.arange(at, at + min(CHUNK, start + count - at), dtype=np.int64).astype(np.uint32)
        m = Values(x)
        for i in LOOPS[case].body:
            if i == 1:
                continue
            if i.name == MOVE:
                m[i.ops["dst"]] = m.get(i.ops["src"])
            else:
                machine.OPS[i.name](m, machine.Ins(i))
        y, w = m.get("r4"), x * np.uint32(K) | np.uint32(1)
        total[0] += int((y * w).sum(dtype=np.uint32))
        total[1] += int(((y >> 16) * w).sum(dtype=np.uint32))
    return total[0] & M32, total[1] & M32


def exhaust(r: Report, group: str) -> None:
    """The loops of a group on the NPU, their sums against the simulator's."""
    cases = [k for k, c in enumerate(LOOPS) if c.group == group]
    every = group not in ("pairs", "decide")
    per, dispatches = r.pick((1 << 23, 16) if every else (1 << 22, 2), (1 << 10, 1))
    if not every:
        start = r.seed * 0x9E3779B9 + np.arange(dispatches * 32, dtype=np.int64) * per
    elif r.quick:
        start = (np.arange(32, dtype=np.int64) << 27) - per // 2  # (0, -1, the largest and the smallest signed value among them)
    else:
        start = np.arange(dispatches * 32, dtype=np.int64) * per
    start &= M32
    todo = list(itertools.product(cases, range(dispatches)))
    got: dict[int, list[np.ndarray]] = {k: [] for k in cases}
    for at in range(0, len(todo), 16):  # (16 dispatches of 0.1 s hold the NPU for less than 2 s)
        with Rig() as rig:
            for k, d in todo[at:at + 16]:
                data = np.zeros((32, 16), np.uint8)
                data.view(np.uint32)[:, 2] = start[d * 32:d * 32 + 32]
                o = rig.run([loop_program(LOOPS[k].body, per)] * 32, data, out_len=16, cycles=r.pick(1 << 28, 1 << 20))
                got[k].append(o.view(np.uint32)[:, [0, 1, 3]].copy())
    want = list(spread(_sums, [(k, int(x), per) for k in cases for x in start]))
    for j, k in enumerate(cases):
        sums = np.array(want[j * len(start):(j + 1) * len(start)], np.uint32)
        last = ((start + per) & M32).astype(np.uint32)
        r.arrays(LOOPS[k].what, np.concatenate(got[k]), np.column_stack([sums, last]),
                 lambda i: f"sum of y*w, sum of (y>>16)*w, last x for x from {int(start[i]):#x}, {per} values")


@part
def bit_counts(r: Report) -> None:
    """``abs`` and its ``srCarry``, ``clz``, ``clb`` and ``popcount`` for every 32-bit input."""
    exhaust(r, "count")


@part
def extensions_and_zero(r: Report) -> None:
    """The four ``extend`` instructions and the two comparisons with zero for every 32-bit input."""
    exhaust(r, "extend")


@part
def add_immediate_every_input(r: Report) -> None:
    """``add r, r, #k`` gives the sum and the carry of the sign-extended constant for every 32-bit input, k = -64, -1, 63."""
    exhaust(r, "imm")


@part
def shift_every_amount(r: Report) -> None:
    """``lshl`` and ``ashl`` of two values by every 32-bit amount: the direction and the distance come from the whole register."""
    exhaust(r, "amount")


@part
def random_arithmetic(r: Report) -> None:
    """Add, subtract (with and without carry), logic, ``mul`` and the shifts, ``srCarry`` among inputs and results, on 2^28 random operands each."""
    exhaust(r, "pairs")


@part
def random_decisions(r: Report) -> None:
    """The comparisons, ``mac``, ``msc``, ``sel`` and ``divs`` on 2^28 pseudo-random operands each."""
    exhaust(r, "decide")


# --- corner operands, in full-state tests -------------------------------------------------------------------------------

def corners() -> np.ndarray:
    v = {0, M32, 0x55555555, 0xAAAAAAAA, 0x12345678, 0x87654321}
    for k in range(32):
        v |= {(1 << k) & M32, (1 << k) - 1, (-(1 << k)) & M32}
    for k in (7, 8, 15, 16, 31):
        v |= {(1 << k) + 1, (-(1 << k) - 1) & M32, (-(1 << k) + 1) & M32}
    return np.array(sorted(v), np.uint32)


def small_corners() -> np.ndarray:
    return np.array([0, 1, 2, 3, 5, 7, 31, 32, 33, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 0x10001, 0x3FFFFFFF, 0x40000000,
                     0x40000001, 0x7FFFFFFE, 0x7FFFFFFF, 0x80000000, 0x80000001, 0x80000002, 0xBFFFFFFF, 0xC0000000, 0xC0000001,
                     0xFFFF0000, 0xFFFF7FFF, 0xFFFF8000, 0xFFFFFF80, 0xFFFFFFE0, 0xFFFFFFE1, 0xFFFFFFFD, 0xFFFFFFFE, M32, 0x55555555,
                     0xAAAAAAAA, 0x12345678], np.uint32)


def grid(*axes: np.ndarray) -> list[np.ndarray]:
    return [g.reshape(-1) for g in np.meshgrid(*axes, indexing="ij")]


PIECE = 8192
TWO_OPERANDS = ("LSHL", "ASHL", "EQ", "NE", "LT", "LTU", "GE", "GEU", "MUL", "ADD_alu_r_rr", "SUB", "AND", "OR", "XOR")


@functools.lru_cache(None)
def inputs_of(name: str) -> tuple[dict, dict[str, np.ndarray]]:
    """An instruction's operands and the values of the registers they name, one per test."""
    c, sc = corners(), small_corners()
    ops = {"d0": "r8", "s0": "r1", "s1": "r2"}
    if name in TWO_OPERANDS:
        x, y = grid(c, c)
        return ops, {"r1": x, "r2": y}
    if name in ("ADC", "SBC"):
        x, y, carry = grid(c, c, np.array([0, 1], np.uint32))
        return ops, {"r1": x, "r2": y, "srCarry": carry}
    if name in ("MAC", "MSC"):
        u, v, t = grid(sc, sc, sc)
        return ops, {"r8": u, "r1": v, "r2": t}
    if name in ("SEL_EQZ", "SEL_NEZ"):
        x, y, z = grid(sc, sc, c)
        return ops | {"s2": "r27"}, {"r1": x, "r2": y, "r27": z}
    if name.startswith("DIVS"):
        rng = np.random.default_rng(7)
        u, v, t = (np.concatenate([g, random_words(rng, 1 << 16)]) for g in grid(sc, sc, sc))
        return ops | {"d0": "r31" if name.endswith("r31") else "r8", "sd": "r31"}, {"r1": u, "r2": v, "r31": t}
    if name.startswith("ADD_add_r_ri"):
        return {"d0": "r8", "s0": "r1", "imm": int(name.split("#")[1])}, {"r1": c}
    low = np.arange(1 << 16, dtype=np.uint32)
    upper = np.random.default_rng(5).integers(0, 1 << 16, 1 << 16, np.uint32) << 16
    return {"d0": "r8", "s0": "r1"}, {"r1": np.concatenate([low, low | 0xFFFF0000, low | upper])}


def input_jobs(item: tuple[str, int, int], rng: np.random.Generator) -> list[Job]:
    """item: (def, piece of its inputs, step through them)."""
    name, piece, step = item
    ops, inputs = inputs_of(name)
    values = {k: v[::step][piece * PIECE:(piece + 1) * PIECE] for k, v in inputs.items()}
    n = -(-len(next(iter(values.values()))) // 16) * 16
    s = fuzz(blank(n), rng)
    for reg, v in values.items():
        put(s, reg, np.resize(v, n).astype(np.uint32))
    return [Job(I(name.split()[0], **ops), s)]


def sweep_inputs(r: Report, names: list[str], step: int) -> None:
    items = [(n, k, step) for n in names for k in range(-(-len(next(iter(inputs_of(n)[1].values()))[::step]) // PIECE))]
    sweep(r, input_jobs, items, group=2)


@part
def corner_pairs(r: Report) -> None:
    """The two-operand instructions on every pair of corner values (``adc`` and ``sbc`` with both carries), ``add r, r, #k`` with all 128 constants."""
    add = [f"ADD_add_r_ri #{imm}" for imm in range(-64, 64)]
    sweep_inputs(r, [*TWO_OPERANDS, "ADC", "SBC", *add], r.pick(1, 37))


@part
def corner_triples(r: Report) -> None:
    """``mac``, ``msc``, ``sel`` and ``divs`` (into r8 and into r31) on corner triples, among them every single bit in ``r27``."""
    sweep_inputs(r, ["MAC", "MSC", "SEL_EQZ", "SEL_NEZ", "DIVS", "DIVS into r31"], r.pick(1, 101))


@part
def extend_halves(r: Report) -> None:
    """The ``extend`` instructions on every low half under three upper halves."""
    sweep_inputs(r, ["EXTEND_s8", "EXTEND_s16", "EXTEND_u8", "EXTEND_u16"], r.pick(1, 61))


def shifted(x: np.ndarray, amount: np.ndarray, *, arithmetic: bool) -> np.ndarray:
    """The rule: right by |a| & 31 if the amount's sign bit is set, else left by a & 31."""
    a = amount.view(np.int32).astype(np.int64)
    k = np.abs(a) & 31
    right = (x.view(np.int32) if arithmetic else x).astype(np.int64) >> k
    return (np.where(a < 0, right, x.astype(np.int64) << k) & M32).astype(np.uint32)


@part
def shift_distance(r: Report) -> None:
    """A shift moves by |s32(amount)| & 31, right if the amount's bit 31 is set: -1 is one right; 32, -32 and 0x80000000 leave the value."""
    near = [s * ((1 << k) + j) for k in range(32) for j in range(-33, 34) for s in (1, -1)]
    amounts = np.unique(np.concatenate([np.arange(-4096, 4097), np.array(near)]) & M32).astype(np.uint32)
    values = small_corners()[[1, 8, 20, 21, 23, 30, 37, 39]]
    x, a = grid(values, amounts[::r.pick(1, 29)])
    named = np.array([M32, 32, -32 & M32, 0x80000000], np.uint32)
    y, four = grid(values, named)
    x, a = np.concatenate([x, y]), np.concatenate([a, four])
    s = blank(-(-len(x) // 16) * 16)
    put(s[:len(x)], "r1", x)
    put(s[:len(x)], "r2", a)
    for name in ("LSHL", "ASHL"):
        with Rig() as rig:
            o = run(rig, isa.program([alu(name, "r8", "r1", "r2")], pad=False), s)
        got = get(o, "r8")[:len(x)]
        r.arrays(name, got, shifted(x, a, arithmetic=name == "ASHL"), lambda i: f"{int(x[i]):#x} by {int(a[i]):#x}")
        by_amount = {0: M32, 1: 32, 2: -32 & M32, 3: 0x80000000}
        tail = got[len(x) - len(y):].reshape(len(values), len(by_amount))
        one_right = shifted(values, np.full(len(values), M32, np.uint32), arithmetic=name == "ASHL")
        r.arrays(f"{name} by -1, 32, -32, 0x80000000", tail, np.column_stack([one_right, values, values, values]), lambda i: f"{int(values[i]):#x}")


# --- srCarry ------------------------------------------------------------------------------------------------------------

def carry_ops(name: str) -> isa.I:
    free = [o["name"] for o in isa.INS[name]["operands"] if o["class"] == "eR" and "tied" not in o]
    ops: dict = dict(zip(free, ("r8", "r1", "r2"), strict=False))
    return I(name, **ops | ({"imm": 5} if name == "ADD_add_r_ri" else {}))


@part
def carry_users(r: Report) -> None:
    """``srCarry`` is written by add, adc, sub, sbc and abs, and read by adc and sbc only: no other scalar instruction changes it or depends on it."""
    n = r.pick(1024, 64)
    s = fuzz(blank(n), r.rng("carry"), ("bits", "i8", "zero", "ones"), np.array([0.5, 0.3, 0.1, 0.1]))
    both = []
    for c in (0, 1):
        both.append(s.copy())
        put(both[c], "srCarry", np.full(n, c, np.uint32))
    code = [x for name in FAMILY for _ in (0, 1) for x in [isa.program([carry_ops(name)], pad=False)] * n]
    with Rig() as rig:
        out = run(rig, code, np.concatenate(both * len(FAMILY))).reshape(len(FAMILY), 2, n, -1)
    changes, depends = [], []
    for name, o in zip(FAMILY, out, strict=True):
        ins = carry_ops(name)
        changes.append(any((get(o[c], "srCarry") != c).any() for c in (0, 1)))
        results = [str(ins.ops[x]) for x in ("d0", "sd_out") if x in ins.ops]
        depends.append(any((get(o[0], x) != get(o[1], x)).any() for x in results))
    r.arrays("the instruction writes srCarry", np.array(changes), np.array([x in CARRY_WRITERS for x in FAMILY]), lambda i: FAMILY[i])
    r.arrays("the result depends on srCarry", np.array(depends), np.array([x in CARRY_READERS for x in FAMILY]), lambda i: FAMILY[i])


@part
def add_immediate_carry(r: Report) -> None:
    """``add r, r, #-k`` leaves the carry of adding the sign-extended constant, ``sub`` the borrow of subtracting k: complements for k != 0."""
    n = r.pick(8192, 512)
    rng = r.rng("borrow")
    x = np.concatenate([corners(), rng.integers(0, 1 << 32, n, np.uint32) >> rng.integers(0, 32, n).astype(np.uint32)])
    ks = r.pick(list(range(65)), [0, 1, 31, 32, 63, 64])
    m = -(-len(x) // 16) * 16
    s = blank(m)
    put(s, "r1", np.resize(x, m))
    code, states = [], []
    for k in ks:
        t = s.copy()
        put(t, "r2", np.full(m, k, np.uint32))
        for i in (plus("r8", "r1", -k), alu("SUB", "r8", "r1", "r2")):
            code += [isa.program([i], pad=False)] * m
            states.append(t)
    with Rig() as rig:
        out = run(rig, code, np.concatenate(states)).reshape(len(ks), 2, m, -1)
    v = np.resize(x, m).astype(np.int64)
    for k, (add, sub) in zip(ks, out, strict=True):
        r.arrays(f"add #-{k} and sub {k}: results", get(add, "r8"), get(sub, "r8"), lambda i: f"x = {int(v[i]):#x}")
        r.arrays(f"add #-{k}: srCarry", get(add, "srCarry"), ((v >= k) & (k != 0)).astype(np.uint32), lambda i: f"x = {int(v[i]):#x}")
        r.arrays(f"sub {k}: srCarry", get(sub, "srCarry"), (v < k).astype(np.uint32), lambda i: f"x = {int(v[i]):#x}")


# --- register numbers and shared registers ------------------------------------------------------------------------------

FEW = ("r0", "r5", "r16", "r26", "r27", "r31")


def register_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    """item: (def, step through its register choices)."""
    name, step = item
    free = [o["name"] for o in isa.INS[name]["operands"] if o["class"] == "eR" and "tied" not in o]
    choices = [dict(zip(free, c, strict=True)) for c in itertools.product(FEW, repeat=len(free))]
    for f in free:
        base = dict(zip(free, ("r8", "r9", "r10"), strict=False))
        choices += [base | {f: f"r{k}"} for k in range(32)]
    choices = choices[::step]
    states = fuzz(blank(32 * len(choices)), rng)
    out = []
    for k, c in enumerate(choices):
        case = Case(name, c | ({"imm": int(rng.integers(-64, 64))} if name == "ADD_add_r_ri" else {}), rng)
        s = states[32 * k:32 * k + 32]
        if name in machine.SETUP:
            machine.SETUP[name](case, s, rng)
        out.append(Job(case.ins, s, name))
    return out


@part
def register_numbers(r: Report) -> None:
    """Each operand takes every register number, and the operands together every pattern of shared registers, ``r27`` and ``r31`` among them."""
    step = r.pick(1, 11)
    sweep(r, register_jobs, [(n, step) for n in FAMILY])


# --- the division step and the division built from it -------------------------------------------------------------------

def random_words(rng: np.random.Generator, n: int) -> np.ndarray:
    """Numbers of every width, 30 % of them negative."""
    a = rng.integers(0, 1 << 32, n, np.uint32) >> rng.integers(0, 32, n).astype(np.uint32)
    return np.where(rng.random(n) < 0.3, ~a + np.uint32(1), a).astype(np.uint32)


def results(code: list, regs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """r0, r8 and r31 after a snippet that starts from the given registers and zeros."""
    n = len(next(iter(regs.values())))
    s = blank(-(-n // 16) * 16)
    for reg, v in regs.items():
        put(s[:n], reg, v.astype(np.uint32))
    with Rig() as rig:
        o = run(rig, isa.program(code, pad=False), s)
    return get(o, "r0")[:n], get(o, "r8")[:n], get(o, "r31")[:n]


@part
def division_step(r: Report) -> None:
    """``divs`` shifts the 32-bit remainder left by the next dividend bit, subtracts the divisor if it fits, and shifts that into ``r31``."""
    sc = small_corners()
    rng = r.rng("divs")
    n = r.pick(1 << 16, 1 << 10)
    u, v, t = grid(sc, sc, sc)
    every = r.pick(1, 31)
    high, divisor, low = (np.concatenate([g[::every], random_words(rng, n)]) for g in (u, v, t))
    shift = ((high.astype(np.int64) << 1) | (low >> np.uint32(31))) & M32  # (the bit that leaves the remainder is lost)
    fits = shift >= divisor
    rem = np.where(fits, shift - divisor, shift).astype(np.uint32)
    word = ((low.astype(np.int64) << 1 | fits) & M32).astype(np.uint32)
    for d0 in ("r8", "r31"):
        code = [I("DIVS", d0=d0, sd="r31", s0="r1", s1="r2")]
        _, got, q = results(code, {"r1": high, "r2": divisor, "r31": low})
        what = lambda i: f"remainder {int(high[i]):#x}, divisor {int(divisor[i]):#x}, r31 {int(low[i]):#x}"
        if d0 == "r8":
            r.arrays("remainder", got, rem, what)
            r.arrays("r31", q, word, what)
        else:
            r.arrays("d0 = r31: the OR of remainder and r31", q, rem | word, what)


def c_division(a: np.ndarray, d: np.ndarray, *, signed: bool) -> tuple[np.ndarray, np.ndarray]:
    """Quotient and remainder as C defines them; by 0 as the steps give it: the quotient all ones with the sign rule, the remainder the dividend."""
    sa, sd = (v.astype(np.int32 if signed else np.uint32).astype(np.int64) for v in (a, d))
    ua, ud = np.abs(sa), np.abs(sd)
    q = np.where(ud, ua // np.maximum(ud, 1), M32)
    rem = np.where(ud, ua % np.maximum(ud, 1), ua)
    q = np.where((sa < 0) ^ (sd < 0), -q, q)
    rem = np.where(sa < 0, -rem, rem)
    return (q & M32).astype(np.uint32), (rem & M32).astype(np.uint32)


def routine(name: str) -> list:
    """The bundles of a division routine of the compiler's runtime library (``__udivsi3`` ...: r1 / r2 to r0), without the return."""
    out = []
    for _, _, slots in isa.decode((PROGRAMS / f"scalar_{name}.bin").read_bytes()):
        assert all(x is not None for x in slots), f"{name}: an undecoded slot"
        out.append([x for x in slots if x is not None and not isa.INS[x.name]["mnemonic"].startswith("nop") and x.name != "RET"] or 1)
    return out


def dividends(r: Report, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of dividend and divisor: corners, the small ones -128..127, random ones of every width, small divisors."""
    x, y = grid(corners(), corners())
    u, v = grid(*[np.arange(-128, 128, dtype=np.int64).astype(np.uint32)] * 2)
    n = r.pick(1 << 16, 1 << 10)
    small = (rng.integers(0, 16, n) - 8).astype(np.int32).view(np.uint32)
    step = r.pick(1, 61)
    return (np.concatenate([x[::step], u[::step], random_words(rng, n), random_words(rng, n)]),
            np.concatenate([y[::step], v[::step], random_words(rng, n), small]))


@part
def division_routines(r: Report) -> None:
    """The compiler's runtime routines for 32-bit ``/`` and ``%``, built from 32 ``divs``, give C's quotient and remainder (stored machine code)."""
    a, d = dividends(r, r.rng("routines"))
    for name, signed, which in (("udivsi3", False, 0), ("umodsi3", False, 1), ("divsi3", True, 0), ("modsi3", True, 1)):
        got = results(routine(name), {"r1": a, "r2": d})[0]
        r.arrays(f"__{name}", got, c_division(a, d, signed=signed)[which], lambda i: f"{int(a[i]):#x} by {int(d[i]):#x}")


@part
def short_division(r: Report) -> None:
    """A dividend below 2^n needs n ``divs`` steps (r31 = dividend << (32 - n)); 64 / 32 bits work with high word < divisor <= 2^31."""
    rng = r.rng("short")
    a, d = dividends(r, rng)
    step = I("DIVS", d0="r0", sd="r31", s0="r0", s1="r2")
    for bits in (1, 8, 16, 31):
        lo = a & np.uint32((1 << bits) - 1)
        rem, _, quo = results([step] * bits, {"r2": d, "r31": lo << np.uint32(32 - bits)})
        q, m = c_division(lo, d, signed=False)
        ok = d != 0
        r.arrays(f"{bits} steps: quotient", quo[ok], q[ok])
        r.arrays(f"{bits} steps: remainder", rem[ok], m[ok])
    div = np.where(d & 0x7FFFFFFF, d & 0x7FFFFFFF, 0x80000000).astype(np.uint64)  # (64 bits by a divisor of 1..2^31, the high word below it)
    high = a.astype(np.uint64) % div
    wide = high << np.uint64(32) | random_words(rng, len(a)).astype(np.uint64)
    low = (wide & np.uint64(M32)).astype(np.uint32)
    rem, _, quo = results([step] * 32, {"r0": high.astype(np.uint32), "r2": div.astype(np.uint32), "r31": low})
    r.arrays("64 / 32 bits: quotient", quo, (wide // div).astype(np.uint32))
    r.arrays("64 / 32 bits: remainder", rem, (wide % div).astype(np.uint32))


# --- two results that arrive in one register in the same cycle ----------------------------------------------------------

def writers(d: str) -> dict[str, tuple[str, int, int, isa.I]]:
    """name -> (slots, cycle of the result, rank of its write port: 0 wins over 1 ..., an instruction that writes ``d``)."""
    two = ("ADD_alu_r_rr", "ADC", "SUB", "SBC", "AND", "OR", "XOR", "LSHL", "ASHL", "NE", "LT", "GEU")
    singles = ("ABS", "CLZ", "CLB", "POPCOUNT", "EXTEND_s8", "EXTEND_u16", "NEZ")
    out = {k: ("alu", 1, 4, alu(k, d, "r3", "r4")) for k in two} | {k: ("alu", 1, 4, one(k, d, "r3")) for k in singles}
    out |= {
        "ADD_add_r_ri": ("alu", 1, 4, plus(d, "r3", -7)),
        "SEL_EQZ": ("alu", 1, 4, I("SEL_EQZ", d0=d, s0="r3", s1="r4", s2="r27")),
        "MOVX": ("alu", 1, 4, I("MOVX_alu_cg", dst=d, i=-345)),
        "MUL": ("alu", 2, 1, alu("MUL", d, "r1", "r2")),
        "MAC": ("alu", 2, 1, alu("MAC", d, "r1", "r2")),
        "MSC": ("alu", 2, 1, alu("MSC", d, "r1", "r2")),
        "INV": ("alu", 4, 2, I("INV_mRx", d0=d, s0="r5")),
        "MOV": ("mv", 1, 4, mov(d, "r6")),
        "ADD.NC": ("mv", 1, 4, I("ADD_NC_mv_add_ri", dst=d, s0="r6", imm=9)),
        "VEXTRACT": ("mv", 2, 4, I("VEXTRACT_32_vec_extract_imm_vaddSign0", dst=d, s1="x3", idx=5)),
        "MOVA": ("lda", 1, 0, I("MOVA", dst=d, i=333)),
        "LDA": ("lda", 7, 3, I("LDA_dms_lda_idx_imm", dst=d, ptr="p1", imm=0)),
        "MOVXM": ("mv alu", 1, 4, I("MOVXM", dst=d, i=0x12345678)),
    }
    out["DIVS"] = ("alu", 1, 4, I("DIVS", d0="r8" if d == "r31" else d, sd="r31", s0="r3", s1="r4"))  # (of r31: its quotient word)
    return out


def conflict_states(rng: np.random.Generator, n: int) -> np.ndarray:
    s = fuzz(blank(n), rng, ("bits",), np.array([1.0]))
    put(s, "p1", window(np.arange(n)).astype(np.uint32))
    for reg in ("r27", "srCarry"):
        put(s, reg, rng.integers(0, 2, n).astype(np.uint32))
    return s


@part
def write_ranks(r: Report) -> None:
    """Results for one r register in one cycle: ``mova`` wins over mul/mac/msc, then ``inv``, then a load; the other alu and mv results are ORed."""
    n = r.pick(256, 32)
    s = conflict_states(r.rng("ranks"), n)
    for d in r.pick(("r0", "r8", "r23", "r31"), ("r0", "r31")):
        w = writers(d)
        alone = {k: get(machine.run(i, s), d) for k, (_, _, _, i) in w.items()}
        cases, code = [], []
        for (first, (sa, ca, _, ia)), (second, (sb, cb, _, ib)) in itertools.product(w.items(), repeat=2):
            gap = ca - cb  # (the second is issued this many cycles after the first, so that both results arrive together)
            if gap < 0 or first == second or (gap == 0 and (set(sa.split()) & set(sb.split()) or first > second)):
                continue
            cases.append((first, second, gap))
            code.append(isa.program([[ia, ib]] if gap == 0 else [ia, *([gap - 1] if gap > 1 else []), ib], pad=False))
        got = []
        for at in range(0, len(code), 48):
            chunk = code[at:at + 48]
            with Rig() as rig:
                got += list(get(run(rig, [c for c in chunk for _ in range(n)], np.concatenate([s] * len(chunk))), d).reshape(len(chunk), n))
        total: dict[str, list] = {}
        for (first, second, gap), hw in zip(cases, got, strict=True):
            (sa, _, ra, _), (sb, _, rb, _) = w[first], w[second]
            x, y = alone[first], alone[second]
            if ra != rb:
                want, rule = (x, "the lower rank stays") if ra < rb else (y, "the lower rank stays")
            elif {sa[:2], sb[:2]} == {"al", "mv"}:
                want, rule = x | y, "an alu and a mv result are ORed"
            else:
                want, rule = y, "of two results of one port the later stays"
            wrong = np.flatnonzero(hw != want)
            t = total.setdefault(rule, [0, 0, []])
            t[0] += n
            t[1] += len(wrong)
            if len(wrong):
                t[2].append(f"{first}, {second} {gap} later, test {wrong[0]}: NPU {int(hw[wrong[0]]):#x}, expected {int(want[wrong[0]]):#x} "
                            f"(alone {int(x[wrong[0]]):#x} and {int(y[wrong[0]]):#x})")
        for rule, (tests, bad, texts) in total.items():
            r.count(f"{d}, {rule}", tests, bad, texts)


@part
def accumulator_read(r: Report) -> None:
    """``mac`` and ``msc`` read the accumulator in cycle 2: a ``mov`` to it in the same bundle or before is seen, one bundle later it is not."""
    n = r.pick(1024, 64)
    s = conflict_states(r.rng("accumulator"), n)
    p, old, new = get(s, "r1") * get(s, "r2"), get(s, "r8"), get(s, "r6")
    set_it = mov("r8", "r6")
    for name, product in (("MAC", p), ("MSC", np.uint32(0) - p)):
        acc = alu(name, "r8", "r1", "r2")
        for what, code, base in (("one bundle before", [set_it, acc], new), ("in the same bundle", [[acc, set_it]], new),
                                 ("one bundle after", [acc, set_it], old)):
            with Rig() as rig:
                got = get(run(rig, isa.program(code, pad=False), s), "r8")
            r.arrays(f"{name}, mov to the accumulator {what}", got, base + product, lambda i: f"test {i}")


@part
def carry_write_conflict(r: Report) -> None:
    """A ``mov`` to ``srCarry`` in the bundle of an add, sub or abs is lost; one whose sum a ``mul``'s result replaces still writes ``srCarry``."""
    n = r.pick(1024, 64)
    s = conflict_states(r.rng("carries"), n)
    carry = mov("srCarry", "r6")
    adds = [alu(k, "r8", "r3", "r4") for k in ("ADD_alu_r_rr", "ADC", "SUB", "SBC")] + [one("ABS", "r8", "r3"), plus("r8", "r3", 60)]
    product = alu("MUL", "r8", "r1", "r2")
    progs = [isa.program(p, pad=False) for i in adds for p in ([[i, carry]], [product, i])]
    with Rig() as rig:
        out = run(rig, [p for p in progs for _ in range(n)], np.concatenate([s] * len(progs))).reshape(len(progs), n, -1)
    for k, i in enumerate(adds):
        alone = get(machine.run(i, s), "srCarry")
        r.arrays(f"{i.name} with a mov to srCarry in its bundle: srCarry", get(out[2 * k], "srCarry"), alone)
        r.arrays(f"mul then {i.name}: the add's srCarry", get(out[2 * k + 1], "srCarry"), alone)
        r.arrays(f"mul then {i.name}: r8 is the product", get(out[2 * k + 1], "r8"), get(s, "r1") * get(s, "r2"))


# --- the cycle in which a source is read --------------------------------------------------------------------------------

@part
def source_cycles(r: Report) -> None:
    """Every source of the scalar instructions, ``srCarry`` among them, is read in cycle 1; the accumulator of ``mac`` and ``msc`` in cycle 2."""
    n = r.pick(512, 128)
    s = fuzz(blank(n), r.rng("sources"), ("i8", "zero", "ones"), np.array([0.8, 0.1, 0.1]))
    # per def: (source register, instructions on the NPU, the same in the order the reads see, the result that tells the order)
    todo: list[tuple[str, str, list, list]] = []
    for name in FAMILY:
        i = carry_ops(name)
        sources = [str(i.ops[o["name"]]) for o in isa.INS[name]["operands"] if o["dir"] == "in" and o["name"] != "imm"]
        for reg in [*sources, *(["srCarry"] if name in CARRY_READERS else [])]:
            if name == "DIVS" and reg == "r31":
                continue
            m = mov(reg, "r6")
            same = [m, i] if reg == "r8" else [i] if reg == "srCarry" else [i, m]  # (the instruction's own carry stays, the mov's is lost)
            todo += [(name, reg, [m, i], [m, i]), (name, reg, [[i, m]], same)]
    code = [isa.program(p, pad=False) for _, _, p, _ in todo]
    with Rig() as rig:
        out = run(rig, [c for c in code for _ in range(n)], np.concatenate([s] * len(code))).reshape(len(code), n, -1)
    before: np.ndarray = blank(0)
    for k, (name, reg, _, order) in enumerate(todo):
        want = machine.run(order, s)
        r.states(f"{name}, mov to {reg}", s, out[k], want)
        if k % 2 == 0:
            before = want
        elif reg != "r8":  # (else the test could not see the read cycle)
            r.equal(f"{name}, {reg}: a mov before and in the bundle give other results", bool((get(want, "r8") != get(before, "r8")).any()), True)
    # divs's r31: the mov in its own bundle also writes r31, so only the remainder tells which value it read
    i = carry_ops("DIVS")
    for what, p, order in (("before", [mov("r31", "r6"), i], [mov("r31", "r6"), i]), ("in the bundle of", [[i, mov("r31", "r6")]], [i])):
        with Rig() as rig:
            got = get(run(rig, isa.program(p, pad=False), s), "r8")
        r.arrays(f"DIVS, mov to r31 {what} divs: the remainder", got, get(machine.run(order, s), "r8"))


# --- short sequences ----------------------------------------------------------------------------------------------------

@part
def idioms(r: Report) -> None:
    """Short sequences give rotation, ``clrsb``, ``ctz`` (32 for 0), 64-bit add, sub and doubling, a wide ``x - 5`` and flag masks."""
    c = corners()
    rng = r.rng("idioms")
    step = r.pick(1, 13)
    x, y = grid(c, c)
    n = r.pick(1 << 16, 512)
    a = np.concatenate([x[::step], rng.integers(0, 1 << 32, n, np.uint32)])
    d = np.concatenate([y[::step], rng.integers(0, 1 << 32, n, np.uint32)])
    h, g = rng.integers(0, 1 << 32, (2, len(a)), np.uint32)
    k = np.resize(np.arange(32, dtype=np.uint32), len(a))
    m = -(-len(a) // 16) * 16
    s = blank(m)
    for reg, v in {"r1": a, "r2": d, "r3": h, "r4": g, "r5": np.full(len(a), M32, np.uint32), "r7": k}.items():
        put(s[:len(a)], reg, v.astype(np.uint32))
    wide_a = a.astype(np.uint64) | h.astype(np.uint64) << np.uint64(32)
    wide_b = d.astype(np.uint64) | g.astype(np.uint64) << np.uint64(32)
    u = a.astype(np.uint64)
    sa = a.view(np.int32).astype(np.int64)
    low_zeros = np.where(a == 0, 32, np.bitwise_count((a & (~a + np.uint32(1))) - np.uint32(1)))
    mask = lambda z: np.where(z, M32, 0)
    top = np.uint64(32)
    cases = [  # (what, code, r8, r9)
        ("rotate left by 0..31: lshl, add #-32, lshl, or", [alu("LSHL", "r8", "r1", "r7"), plus("r9", "r7", -32), alu("LSHL", "r9", "r1", "r9"),
                                                          alu("OR", "r8", "r8", "r9")], u << k.astype(np.uint64) | u >> (32 - k).astype(np.uint64), None),
        ("clrsb: clb, add #-1", [one("CLB", "r8", "r1"), plus("r8", "r8", -1)], 32 - np.frexp((sa ^ sa >> 63).astype(np.float64))[1] - 1, None),
        ("ctz: popcount(~x & (x - 1))", [alu("XOR", "r8", "r1", "r5"), plus("r9", "r1", -1), alu("AND", "r8", "r8", "r9"), one("POPCOUNT", "r8", "r8")],
         low_zeros, None),
        ("64-bit add: add, adc", [alu("ADD_alu_r_rr", "r8", "r1", "r2"), alu("ADC", "r9", "r3", "r4")], wide_a + wide_b, wide_a + wide_b >> top),
        ("64-bit sub: sub, sbc", [alu("SUB", "r8", "r1", "r2"), alu("SBC", "r9", "r3", "r4")], wide_a - wide_b, wide_a - wide_b >> top),
        ("64-bit x - 5: add #-5, adc -1", [plus("r8", "r1", -5), alu("ADC", "r9", "r3", "r5")], wide_a - np.uint64(5), wide_a - np.uint64(5) >> top),
        ("64-bit x << 1: add x, x, adc", [alu("ADD_alu_r_rr", "r8", "r1", "r1"), alu("ADC", "r9", "r3", "r3")], wide_a << np.uint64(1),
         wide_a << np.uint64(1) >> top),
        ("mask of a < b unsigned: sub, sbc r, r, r, twice (sbc keeps the borrow)",
         [alu("SUB", "r8", "r1", "r2"), alu("SBC", "r8", "r6", "r6"), alu("SBC", "r9", "r1", "r1")], mask(a < d), mask(a < d)),
        ("|a| and the mask of a < 0: abs, sbc r, r, r", [one("ABS", "r8", "r1"), alu("SBC", "r9", "r6", "r6")], np.abs(sa), mask(sa < 0)),
    ]
    with Rig() as rig:
        out = run(rig, [x for _, code, _, _ in cases for x in [isa.program(code, pad=False)] * m], np.concatenate([s] * len(cases)))
    for j, (what, _, *want) in enumerate(cases):
        o = out[j * m:(j + 1) * m]
        for reg, v in zip(("r8", "r9"), want, strict=True):
            if v is not None:
                expected = (np.asarray(v).astype(np.uint64) & np.uint64(M32)).astype(np.uint32)
                r.arrays(f"{what}: {reg}", get(o, reg)[:len(a)], expected, lambda i: f"a {int(a[i]):#x}, b {int(d[i]):#x}, n {int(k[i])}")
