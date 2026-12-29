"""The approximate float instructions: inv, sqrt and invsqrt of an fp32 scalar with their converting forms, and vexp2 and vtanh of fp32 lanes. Every
input value of every function goes through the NPU.

A function of one argument is 2**32 inputs. The simulator sees the inputs that decide the others: for inv, sqrt and invsqrt every mantissa of one or two
binades and the special exponents, for vexp2 and vtanh every upper half. That all other inputs follow from those is compared on the cores themselves, in
loops that run a whole range of inputs and count the ones that differ. The directed parts test whole register states for what random states rarely reach."""

from __future__ import annotations

import itertools

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import CR, DM, blank, done, get, put
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import functions_scalar as N
from ...sim import functions_vector as V
from ...sim import machine
from ..code import movx
from ..fuzz import FP32, fuzz
from ..report import Report, compare, describe_state, part
from ..sweep import Job, on_npu, sweep
from ..work import spread

NAMES = ("inv", "sqrt", "invsqrt")
SCALAR = [n for n in isa.INS if n.startswith(("INV_", "INVSQRT_", "SQRT_"))]
VECTOR = ["VEXP2", "VTANH"]
MASKS = ("crFPNlfMask", "crFPCnvFl2FxMask", "crFPCnvFx2FlMask")
STATUS = ("srFPNlf", "srFPCnvFx2Fl", "srFPCnvFl2Fx")
# fp32 inputs: one or more per class of result and flags, and values whose results are near the integer limits
FLOATS = np.array([*FP32.tolist(), 0x7E800000, 0xFE800000, 0x7E800001, 0x7E7FFFFF, 0x7F000000, 0x7F000001, 0x3FEFFFFF, 0x3FF00000, 0x3FFFFFFF,
                   0x40800000, 0x00800001, 0x5E800000, 0x5F000000, 0x1F800000, 0x2F800000, 0x30000000, 0x30000001, 0x2FFFFFFF, 0x7F800001, 0xFF800001],
                  np.uint32)
INTS = np.array([0, 1, 2, 3, 4, 9, 255, 256, 0x7FFFFF, 0xFFFFFF, 0x1000000, 0x1000001, 0x1000003, 0x3FFFFFFF, 0x40000000, 0x7FFFFFBF, 0x7FFFFFC0,
                 0x7FFFFFFF, 0x80000000, 0x80000001, 0x80000040, 0xFFFFFFFF, 0xFFFFFFFE, 0xFEFFFFFF, 0x12345678, 0x87654321], np.uint32)


def instruction(name: str, d: str, s: str) -> I:
    """A scalar def from s into d; the converting forms take their shifts from s2 (before) and s3 (after)."""
    fixed = {"_mRx_mOptConv": {"m": "s2"}, "_mOptConvDel_mRx": {"m": "s3"}, "_mOptConvDel_mRx_mOptConv": {"m": "s3", "m_1": "s2"}, "_mRx": {}}
    return I(name, d0=d, s0=s, **fixed[name[name.index("_"):]])


def plain(name: str, d: str, s: str) -> I:
    return I(f"{name.upper()}_mRx", d0=d, s0=s)


def scalar(name: str, x: list[int], **regs: int) -> tuple[np.ndarray, np.ndarray]:
    """(results, srFPNlf) of the plain form on the NPU, one test per input; every flag passes its mask."""
    s = blank(len(x))
    put(s, "r3", np.array(x, np.uint32))
    put(s, "crFPNlfMask", 255)
    for reg, v in regs.items():
        put(s, reg, v)
    with Rig() as rig:
        o = run(rig, isa.program([plain(name, "r5", "r3")], pad=False), s)
    return get(o, "r5", np.uint32).copy(), get(o, "srFPNlf").copy()


def lanes(name: str, x: np.ndarray) -> np.ndarray:
    """vexp2 or vtanh of fp32 bits [n, 16] on the NPU -> bf16 bits [n, 16]."""
    s = blank(len(x))
    put(s, "bmll0", x)
    with Rig() as rig:
        o = run(rig, isa.program([I(name, dst="wl0", src="bmll0")], pad=False), s)
    out = get(o, "wl0", np.uint16).copy()
    out[~done(o)] = 0xDEAD  # (not a result of either function for these tests: a hung test shows)
    return out


# --- loops on the cores --------------------------------------------------------------------------------------------------------------------------

AT = 64  # where a core's records start in its data memory
RECORDS = 16000  # words per core and dispatch of a dump


def aligned(items: list) -> bytes:
    b = isa.program(items, pad=False)
    return b + isa.program([-len(b) % 16 // 2], pad=False)


def loop_program(body: list, tail: list, *, constants: dict[str, int], count: int) -> bytes:
    """r8 counts from the first word of the data memory, ``count`` times round ``body``; then ``tail`` and an endless loop.
    p1 is the records' address, every status flag reaches its register, r0 is 0."""
    mov = lambda d, s: I("MOV_alu_mv_mv_mv_scl", dst=d, src=s)
    head = [movx("p0", DM), movx("p1", DM + AT), movx("r9", count), movx("r0", 0), movx("r31", 255),
            I("LDA_dms_lda_idx_imm", dst="r8", ptr="p0", imm=0), 8, *[mov(c, "r31") for c in MASKS], *[mov(s, "r0") for s in STATUS]]
    head += [movx(r, v - (1 << 32) if v >= 1 << 31 else v) for r, v in constants.items()]
    start = aligned([*head, 4])
    loop = aligned([*body, I("ADD_add_r_ri", d0="r8", s0="r8", imm=1), I("ADD_add_r_ri", d0="r9", s0="r9", imm=-1), 2,
                    I("JNZ", s0="r9", i=len(start)), 6])
    rest = aligned([*tail, 6])
    end = len(start) + len(loop) + len(rest)
    return start + loop + rest + aligned([I("J_lng", i=end), 5])


def run_cores(rig: Rig, code: bytes, first: np.ndarray, *, out_len: int, cycles: int) -> np.ndarray:
    data = np.zeros((32, 64), np.uint8)
    data.view(np.uint32)[:, 0] = first & 0xFFFFFFFF
    return rig.run_array(np.tile(np.frombuffer(code, np.uint8), (32, 1)), data, out_at=AT, out_len=out_len, cycles=cycles).view(np.uint32)


def dump(name: str, first: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """(results, flags) of the plain form for the inputs first .. first + count - 1, on the NPU."""
    mov = lambda d, s: I("MOV_alu_mv_mv_mv_scl", dst=d, src=s)
    store = [I("ST_dms_sts_pstm_nrm_imm", src=r, ptr="p1", imm=4) for r in ("r1", "r2")]
    per = RECORDS // 2
    code = loop_program([mov("srFPNlf", "r0"), 1, plain(name, "r1", "r8"), 8, mov("r2", "srFPNlf"), 2, *store], [], constants={}, count=per)
    out = np.empty((-(-count // (32 * per)) * 32 * per, 2), np.uint32)
    with Rig() as rig:
        for k in range(0, len(out), 32 * per):
            o = run_cores(rig, code, first + k + per * np.arange(32, dtype=np.int64), out_len=4 * RECORDS, cycles=1 << 20)
            out[k:k + 32 * per] = o.reshape(32 * per, 2)
    return out[:count, 0], out[:count, 1]


CHUNK = 1 << 21  # inputs of one job of a dump


def chunks(name: str, firsts: list[int], count: int) -> list[tuple[str, int, int]]:
    return [(name, f + k, min(CHUNK, count - k)) for f in firsts for k in range(0, count, CHUNK)]


def table_chunk(job: tuple[str, int, int]) -> tuple[int, int, list[str]]:
    name, first, count = job
    r, f = dump(name, first, count)
    want, flags = N.FUNCTIONS[name](np.arange(first, first + count, dtype=np.uint32))
    wrong = np.flatnonzero((r != want) | (f != flags))
    return count, len(wrong), [f"x {first + j:#010x}: NPU {r[j]:#010x} flags {f[j]:#x}, expected {want[j]:#010x} flags {flags[j]:#x}" for j in wrong[:4]]


def every_mantissa(r: Report, name: str) -> None:
    """The table's binades and the exponents that are no shift of them (zeros, denormals, infinities, NaNs; inv: 253, 254) against the simulator."""
    table = [127] if name == "inv" else [126, 127]
    special = [0, 255] + ([253, 254] if name == "inv" else [])
    firsts = [e << 23 for e in table] + [s << 31 | e << 23 for s in (0, 1) for e in special]
    count = 1 << 23
    if r.quick:  # (four blocks spread over each binade, its first and its last mantissas among them)
        jobs = [(name, f + k, 1 << 14) for f in firsts for k in (0, 0x2AAAAA, 0x555555, count - (1 << 14))]
    else:
        jobs = chunks(name, firsts, count)
    total = bad = 0
    texts: list[str] = []
    for n, wrong, t in spread(table_chunk, jobs):
        total, bad, texts = total + n, bad + wrong, texts + t
    r.count(f"{name}: results and flags", total, bad, texts)


@part
def inv_every_mantissa(r: Report) -> None:
    """inv is a quadratic per segment of the mantissa, both products truncated, no rounding step: every mantissa and every special input."""
    every_mantissa(r, "inv")


@part
def sqrt_every_mantissa(r: Report) -> None:
    """sqrt is a quadratic per segment of the mantissa, both products truncated, no rounding step: every mantissa and every special input."""
    every_mantissa(r, "sqrt")


@part
def invsqrt_every_mantissa(r: Report) -> None:
    """invsqrt is a quadratic per segment of the mantissa, both products truncated, no rounding step: every mantissa and every special input."""
    every_mantissa(r, "invsqrt")


def compare_program(a: list, b: list, *, count: int, constants: dict[str, int], shifts: tuple[int, int] | None) -> bytes:
    """Per r8: x = (r8 & r20) | r21 in r12; the code ``a`` (result in r1) and ``b`` (result in r5), each from cleared
    status registers; r16 counts the inputs where a result or a status register differs, r17 keeps the last such r8.
    ``shifts`` (k, l): s2 = s3 = (r8 >> k) ^ (r8 >> l)."""
    alu = lambda name, d, x, y: I(name, d0=d, s0=x, s1=y)
    mov = lambda d, s: I("MOV_alu_mv_mv_mv_scl", dst=d, src=s)
    body: list = [I("NOP"), alu("AND", "r12", "r8", "r20"), alu("OR", "r12", "r12", "r21")]
    if shifts:
        body += [movx("r22", -shifts[0]), movx("r23", -shifts[1]), 1, alu("LSHL", "r13", "r8", "r22"), alu("LSHL", "r14", "r8", "r23"), 1,
                 alu("XOR", "r13", "r13", "r14"), 1, mov("s2", "r13"), mov("s3", "r13"), 2]
    for code, regs in ((a, ("r2", "r3", "r4")), (b, ("r6", "r7", "r15"))):
        body += [*[mov(s, "r0") for s in STATUS], 2, *code, 8, *[mov(d, s) for d, s in zip(regs, STATUS, strict=True)], 2]
    body += [alu("XOR", "r1", "r1", "r5"), alu("XOR", "r2", "r2", "r6"), alu("XOR", "r3", "r3", "r7"), alu("XOR", "r4", "r4", "r15"),
             alu("OR", "r1", "r1", "r2"), alu("OR", "r3", "r3", "r4"), 1, alu("OR", "r1", "r1", "r3"), 1, I("NEZ", d0="r2", s0="r1"), 1,
             alu("ADD_alu_r_rr", "r16", "r16", "r2"), mov("r27", "r2"), 1, I("SEL_NEZ", d0="r17", s0="r8", s1="r17"), 1]
    tail = [I("ST_dms_sts_pstm_nrm_imm", src=r, ptr="p1", imm=4) for r in ("r16", "r17", "r8")]
    return loop_program(body, tail, constants={"r16": 0, "r17": 0, **constants}, count=count)


PER_CALL = 8  # dispatches of one Rig


def compare_loop(a: list, b: list, first: int, total: int, *, constants: dict[str, int] | None = None,
                 shifts: tuple[int, int] | None = None) -> tuple[int, int, bool]:
    """``compare_program`` for r8 = first .. first + total - 1 (total: a multiple of 32) -> (inputs that differ, one of them, whether every core
    got to the end)."""
    constants = {"r20": 0xFFFFFFFF, "r21": 0, **(constants or {})}
    per = min(2_600_000, total // 32)
    code: dict[int, bytes] = {}
    bad, where, at = 0, -1, 0
    while at < total:
        with Rig() as rig:
            for _ in range(PER_CALL):
                if at >= total:
                    break
                k = min(per, (total - at) // 32)
                if k not in code:
                    code[k] = compare_program(a, b, count=k, constants=constants, shifts=shifts)
                starts = first + at + k * np.arange(32, dtype=np.int64)
                # (the dispatch lasts until a core's timer reaches ``cycles``: a turn takes under 100 of them)
                o = run_cores(rig, code[k], starts, out_len=64, cycles=1 << min(30, (100 * k).bit_length())).reshape(32, 16)
                if not np.array_equal(o[:, 2], (starts + k) & 0xFFFFFFFF):
                    return bad, where, False
                bad += int(o[:, 0].sum())
                if o[:, 0].any():
                    where = int(o[o[:, 0] != 0][0, 1])
                at += 32 * k
    return bad, where, True


def pieces(r: Report, first: int, total: int) -> list[tuple[int, int]]:
    """The range of inputs of a loop: all of it, or with --quick four blocks spread over it."""
    if not r.quick:
        return [(first, total)]
    return [(first + k, 1 << 18) for k in (0, total // 3 & ~31, total // 3 * 2 & ~31, total - (1 << 18))]


def on_cores(r: Report, what: str, a: list, b: list, ranges: list[tuple[int, int]], *, describe: str = "",
             constants: dict[str, int] | None = None, shifts: tuple[int, int] | None = None) -> None:
    """a and b give the same result (r1, r5) and status flags for every r8 of the ranges. A difference is run once more, to name both results."""
    total = bad = 0
    texts: list[str] = []
    for first, count in ranges:
        k, j, finished = compare_loop(a, b, first, count, constants=constants, shifts=shifts)
        total, bad = total + count, bad + k + (not finished)
        if not finished:
            texts.append(f"a core did not finish the inputs {first:#x} .. {first + count - 1:#x}")
        if k:
            texts.append(f"{k} of {count}, e.g. " + both(a, b, j & 0xFFFFFFFF, constants=constants, shifts=shifts, describe=describe))
    r.count(what, total, bad, texts)


def both(a: list, b: list, r8: int, *, constants: dict[str, int] | None, shifts: tuple[int, int] | None, describe: str) -> str:
    """The two results of one input of a compare loop."""
    c = {"r20": 0xFFFFFFFF, "r21": 0, **(constants or {})}
    x = r8 & c["r20"] | c["r21"]
    out = []
    for code, d in ((a, "r1"), (b, "r5")):
        s = blank(1)
        for reg, v in {**c, "r8": r8, "r12": x}.items():
            put(s, reg, v)
        for reg in MASKS:
            put(s, reg, 255)
        if shifts:
            for reg in ("s2", "s3"):
                put(s, reg, ((r8 >> shifts[0]) ^ (r8 >> shifts[1])) & 63)
        with Rig() as rig:
            o = run(rig, isa.program(code, pad=False), s)
        out.append(f"{int(get(o, d)[0]):#010x} flags " + "/".join(f"{int(get(o, f)[0]):#x}" for f in STATUS))
    shift = f", s2 = s3 = {((r8 >> shifts[0]) ^ (r8 >> shifts[1])) & 63}" if shifts else ""
    return f"x {x:#010x}{shift}{describe}: {out[0]} against {out[1]}"


def moved(name: str) -> list:
    """f(x) from the table's binade: f(c), c the reference input with x's mantissa (roots: and exponent parity), moved by c - x (roots: by half)."""
    alu = lambda op, d, x, y: I(op, d0=d, s0=x, s1=y)
    b: list = [alu("AND", "r13", "r12", "r24"), alu("OR", "r13", "r13", "r25"), 1, plain(name, "r5", "r13"), 6, alu("SUB", "r13", "r13", "r12"), 1]
    if name != "inv":
        b += [movx("r26", -1), 1, alu("ASHL", "r13", "r13", "r26"), 1]
    return [*b, alu("SUB" if name == "sqrt" else "ADD_alu_r_rr", "r5", "r5", "r13"), 1]


@part
def exponents(r: Report) -> None:
    """Every normal input of inv, sqrt and invsqrt is the result of the table's binade with the exponent moved; a negative root is one NaN."""
    mov = lambda d, s: I("MOV_alu_mv_mv_mv_scl", dst=d, src=s)
    for name in NAMES:
        root = name != "inv"
        ref = 0x3F000000 if root else 0x3F800000  # the binade(s) of the table: biased exponents 126, 127 (or 127)
        constants = {"r24": 0x00FFFFFF if root else 0x007FFFFF, "r25": ref}
        total = (254 if root else 252) << 23  # exponents 1 .. 254 (inv: 1 .. 252)
        for sign in (0,) if root else (0, 1):
            on_cores(r, f"{name}: exponents of {'negative' if sign else 'positive'} inputs", [plain(name, "r1", "r12")], moved(name),
                     pieces(r, sign << 31 | 1 << 23, total), constants=constants)
        if root:  # negative normals: the constant and the flag
            on_cores(r, f"{name}: negative inputs", [plain(name, "r1", "r12")], [mov("r5", "r28"), mov("srFPNlf", "r29")],
                     pieces(r, 0x80800000, total), constants={"r28": N.NEGATIVE_ROOT, "r29": N.INVALID})
    k, _, finished = compare_loop([plain("inv", "r1", "r12")], [plain("sqrt", "r5", "r12")], 0x3F800000, 1 << 16)
    r.equal("control: the loop sees that inv and sqrt differ on every input of 65536", (k, finished), (1 << 16, True))


def converting(r: Report, name: str) -> None:
    """The three converting forms of one function against mov .fx2flt, the plain form and mov .flt2fx."""
    up = name.upper()
    fx = I("MOV_alu_mv_alu_fx2flt", d0="r14", s0="r12", m="s2")
    forms = {
        "fx2flt": ([I(f"{up}_mRx_mOptConv", d0="r1", s0="r12", m="s2")], [fx, 2, plain(name, "r5", "r14")]),
        "flt2fx": ([I(f"{up}_mOptConvDel_mRx", d0="r1", m="s3", s0="r12")],
                   [plain(name, "r14", "r12"), 8, I("MOV_alu_mv_alu_flt2fx", d0="r5", s0="r14", m="s3")]),
        "both": ([I(f"{up}_mOptConvDel_mRx_mOptConv", d0="r1", m="s3", s0="r12", m_1="s2")],
                 [fx, 2, plain(name, "r14", "r14"), 8, I("MOV_alu_mv_alu_flt2fx", d0="r5", s0="r14", m="s3")]),
    }
    for form, (a, b) in forms.items():
        # all 2**32 inputs, the shifts varying with the input
        on_cores(r, f"{name} {form}: every input", a, b, pieces(r, 0, 1 << 32), shifts=(17, 23), describe=" (converting form, three instructions)")
        # every mantissa of one binade at every shift: x = the mantissa, the shift r8 >> 23
        base = 0x3F800000 if form == "flt2fx" else 0
        on_cores(r, f"{name} {form}: every mantissa at every shift", a, b, pieces(r, 0, 1 << 29), shifts=(23, 31),
                 constants={"r20": 0x007FFFFF, "r21": base}, describe=" (converting form, three instructions)")


@part
def inv_converting_forms(r: Report) -> None:
    """The converting forms of inv are mov .fx2flt, inv and mov .flt2fx in one instruction: results and flags on all 2**32 inputs."""
    converting(r, "inv")


@part
def sqrt_converting_forms(r: Report) -> None:
    """The converting forms of sqrt are mov .fx2flt, sqrt and mov .flt2fx in one instruction: results and flags on all 2**32 inputs."""
    converting(r, "sqrt")


@part
def invsqrt_converting_forms(r: Report) -> None:
    """The converting forms of invsqrt are mov .fx2flt, invsqrt and mov .flt2fx in one instruction: results and flags on all 2**32 inputs."""
    converting(r, "invsqrt")


# --- what the results are ------------------------------------------------------------------------------------------------------------------------

def shape_chunk(job: tuple[str, int, int]) -> tuple[list[int], int, int, int, list[str]]:
    """(inputs after which the result goes the wrong way, the first and the last result, inputs with other flags, their texts)."""
    name, first, count = job
    res, flags = dump(name, first, count)
    v = res.view(np.float32).astype(np.float64)
    down = name != "sqrt"
    turns = np.flatnonzero(np.diff(v) > 0 if down else np.diff(v) < 0)
    x = np.arange(first, first + count, dtype=np.uint32)
    expected = np.where((name == "inv") & (x & 0x7FFFFF == 0), 0, N.INEXACT)
    wrong = np.flatnonzero(flags != expected)
    return ([first + int(j) for j in turns[:8]], int(res[0]), int(res[-1]), len(wrong),
            [f"{name} of x {x[j]:#010x}: flags {flags[j]:#x}, expected {expected[j]:#x}" for j in wrong[:4]])


@part
def monotonicity_and_inexact(r: Report) -> None:
    """inv and sqrt are monotonic over all inputs, invsqrt but at one segment boundary; "inexact" is raised for every mantissa (inv: but 0)."""
    # [1, 4) and the first input after it: every other input's result is one of these moved by an exponent
    firsts = [0x3F800000, 0x40000000]
    count = 1 << 23
    for name in NAMES:
        jobs = chunks(name, firsts, count) if not r.quick else [(name, f + k, 1 << 15) for f in firsts for k in (0, 0x3FE000 if f == firsts[0] else 0)]
        if r.quick:  # (the block that holds invsqrt's turn at 0x3feffffff, and the binades' ends)
            jobs = sorted([*jobs, (name, 0x3FEFC000, 1 << 15), *[(name, f + count - (1 << 15), 1 << 15) for f in firsts]])
        jobs = [*jobs, (name, 0x40800000, 1)]
        results = list(spread(shape_chunk, jobs))
        turns = [x for t, *_ in results for x in t]
        for (_, a, na), (_, b, _), (ra, rb) in zip(jobs, jobs[1:], itertools.pairwise(results), strict=False):
            if a + na == b:  # (the step from one block to the next)
                before, after = np.array([ra[2], rb[1]], np.uint32).view(np.float32).astype(np.float64)
                if (after > before) if name != "sqrt" else (after < before):
                    turns.append(b - 1)
        expected = [0x3FEFFFFF] if name == "invsqrt" else []
        r.count(f"{name}: monotonic over [1, 4] but at {[hex(x) for x in expected]}", sum(n for _, _, n in jobs), len(set(turns) ^ set(expected)),
                [f"the result turns after x {x:#010x}" for x in sorted(set(turns) - set(expected))]
                + [f"no turn after x {x:#010x}" for x in sorted(set(expected) - set(turns))])
        r.count(f"{name}: inexact flag", sum(n for _, _, n in jobs), sum(e[3] for e in results), [t for e in results for t in e[4]])
    (a, b), _ = scalar("invsqrt", [0x3FEFFFFF, 0x3FF00000])
    r.equal("invsqrt(0x3FEFFFFF), one ulp below invsqrt(0x3FF00000)", int(b) - int(a), 1)


@part
def special_values(r: Report) -> None:
    """What inv, sqrt and invsqrt do with zeros, negative denormals and a result below 2**-126."""
    zero, inf_, under, inexact, divbyzero, invalid = N.ZERO, N.INF, N.UNDERFLOW, N.INEXACT, N.DIVBYZERO, N.INVALID
    rows = [  # function, input, result, flags
        ("inv", 0x7F000000, 0, zero | under | inexact),  # 2**127, whose inverse is an exact denormal
        ("inv", 0, 0x7F800000, divbyzero | inf_), ("inv", 0x80000000, 0xFF800000, divbyzero | inf_),
        ("sqrt", 0, 0, zero), ("sqrt", 0x80000000, 0x80000000, zero),
        ("sqrt", 0x807FFFFF, 0x80000000, zero), ("sqrt", 0x80000001, 0x80000000, zero),  # negative denormals: negative zeros, no invalid
        ("invsqrt", 0, 0x7F800000, divbyzero | inf_), ("invsqrt", 0x80000000, 0xFF800000, divbyzero | inf_),
        ("invsqrt", 0x807FFFFF, 0xFF800000, divbyzero | inf_), ("invsqrt", 0x80000001, 0xFF800000, divbyzero | inf_),
        ("sqrt", 0x40800000, 0x40000000, inexact), ("sqrt", 0xBF800000, N.NEGATIVE_ROOT, invalid), ("invsqrt", 0xBF800000, N.NEGATIVE_ROOT, invalid)]
    for name in NAMES:
        mine = [row for row in rows if row[0] == name]
        res, flags = scalar(name, [row[1] for row in mine])
        texts = [f"{name} of x {x:#010x}: NPU {a:#010x} flags {f:#x}, expected {w:#010x} flags {g:#x}"
                 for (_, x, w, g), a, f in zip(mine, res, flags, strict=True) if (a, f) != (w, g)]
        r.count(f"{name}: special inputs", len(mine), len(texts), texts)


def rounded_bf16(v: np.ndarray) -> np.ndarray:
    """float64 -> bf16 bits, nearest even."""
    with np.errstate(over="ignore", invalid="ignore"):
        b = np.asarray(v, np.float32).view(np.uint32).astype(np.int64)
    return (b + 0x7FFF + (b >> 16 & 1) >> 16).astype(np.int64)


@part
def not_correctly_rounded(r: Report) -> None:
    """None of inv, sqrt, invsqrt, vexp2 and vtanh is correctly rounded: each has inputs whose result is not the nearest number."""
    n = 1 << 16
    x = 0x3F800000 + np.arange(n, dtype=np.uint32) * 127  # (mantissas spread over [1, 2))
    f = x.view(np.float32).astype(np.float64)
    for name, true in (("inv", 1 / f), ("sqrt", np.sqrt(f)), ("invsqrt", 1 / np.sqrt(f))):
        res, _ = scalar(name, x.tolist())
        ulps = np.abs(res.astype(np.int64) - true.astype(np.float32).view(np.uint32).astype(np.int64))
        r.equal(f"{name} is not correctly rounded on [1, 2)", bool((ulps > 0).any()), True)
        r.note(f"{name}: {int((ulps > 0).sum())} of {n} inputs not correctly rounded, at most {int(ulps.max())} fp32 ulp")
    bf = np.arange(1 << 16, dtype=np.uint32)
    with np.errstate(invalid="ignore"):  # (signaling NaNs)
        values = (bf << 16).view(np.float32).astype(np.float64)
    for name, true in (("VEXP2", np.exp2), ("VTANH", np.tanh)):
        got = lanes(name, (bf << 16).reshape(-1, 16)).reshape(-1).astype(np.int64)
        sane = np.isfinite(values) & ((name == "VTANH") | (np.abs(values) < 126))
        with np.errstate(over="ignore", invalid="ignore"):
            want = rounded_bf16(true(values))
        ulps = np.where(sane, np.abs(got - want), 0)
        r.equal(f"{name.lower()} is not correctly rounded", bool((ulps > 0).any()), True)
        r.note(f"{name.lower()}: {int((ulps > 0).sum())} of {int(sane.sum())} bf16 arguments not correctly rounded, at most {int(ulps.max())} bf16 ulp")
        if name == "VTANH":
            small = sane & (np.abs(values) < 0.5)
            wrong = np.flatnonzero(small & (got != bf))
            r.count("vtanh(x) is x for every bf16 |x| < 0.5", int(small.sum()), len(wrong),
                    [f"x {bf[j] << 16:#010x}: NPU {got[j]:#06x}, expected {bf[j]:#06x}" for j in wrong[:4]])
            worst = np.flatnonzero(ulps == ulps.max())
            r.equal("vtanh's worst error in bf16 ulp", int(ulps.max()), 19)
            r.equal("0.5 and -0.5 have that error", {0x3F00, 0xBF00} <= set(worst.tolist()), True)


# --- vexp2 and vtanh -----------------------------------------------------------------------------------------------------------------------------

@part
def vexp2_saturates(r: Report) -> None:
    """vexp2 gives +inf past its range, one NaN for every NaN, and negates with one's complement: 2**-n is 2**-n (1 - 2**-8)."""
    finite = np.arange(0x43010000, 0x7F800000, 0x10000, dtype=np.uint32)  # every bf16 from 129 on
    rows = np.concatenate([finite, np.array([0x7F800000, 0x80000000], np.uint32)])
    rows = np.pad(rows, (0, -len(rows) % 16), constant_values=0x7F800000)
    got = lanes("VEXP2", rows.reshape(-1, 16)).reshape(-1)
    expected = np.where(rows == 0x80000000, 0x3F7F, 0x7F80)
    wrong = np.flatnonzero(got != expected)
    r.count("vexp2 of every finite bf16 >= 129, +inf and -0.0", len(rows), len(wrong),
            [f"x {rows[j]:#010x}: NPU {got[j]:#06x}, expected {expected[j]:#06x}" for j in wrong[:4]])
    n = np.arange(1, 126)
    x = (-n.astype(np.float32)).view(np.uint32)
    x = np.pad(x, (0, -len(x) % 16), constant_values=x[-1])
    got = lanes("VEXP2", x.reshape(-1, 16)).reshape(-1)[:len(n)].astype(np.int64)
    expected = (127 - n - 1 << 7) | 0x7F
    wrong = np.flatnonzero(got != expected)
    r.count("vexp2(-n) is 2**-n (1 - 2**-8)", len(n), len(wrong),
            [f"n {n[j]}: NPU {got[j]:#06x}, expected {expected[j]:#06x}" for j in wrong[:4]])
    nans = np.array([0x7FC00000, 0xFFC00000, 0x7F810000, 0xFF810000, 0x7F800001, 0xFF800001, 0x7FFFFFFF, 0xFFFFFFFF] * 2, np.uint32)
    exp, tanh = (lanes(name, nans[None])[0] for name in VECTOR)
    r.arrays("vexp2 of any NaN is +NaN 0x7F81", exp, np.full(16, 0x7F81, np.uint16), lambda j: f"x {nans[j]:#010x}")
    r.arrays("vtanh of a NaN keeps the sign", tanh, (nans >> 16 & 0x8000 | 0x7F81).astype(np.uint16), lambda j: f"x {nans[j]:#010x}")


def every_half(name: str, r: Report) -> None:
    """Every upper half with a low half of 0 and of 1 in every lane (--quick: once, in the lane it falls on) against the simulator."""
    n = r.pick(1 << 17, 1 << 13)
    k = (np.arange(n)[:, None] + 8192 * np.arange(16)) % (1 << 17) if not r.quick else np.arange(1 << 17).reshape(n, 16)
    x = ((k >> 1) << 16 | k & 1).astype(np.uint32)
    got = lanes(name, x).reshape(-1)
    want = (V.vexp2 if name == "VEXP2" else V.vtanh)(x).reshape(-1)
    wrong = np.flatnonzero(got != want)
    r.count(f"{name.lower()}: every upper half", len(got), len(wrong),
            [f"x {x.reshape(-1)[j]:#010x} in lane {j % 16}: NPU {got[j]:#06x}, expected {want[j]:#06x}" for j in wrong[:4]])


@part
def vexp2_every_upper_half(r: Report) -> None:
    """vexp2 of an fp32 lane is Schraudolph's exponential of its upper half: every upper half in every lane."""
    every_half("VEXP2", r)


@part
def vtanh_every_upper_half(r: Report) -> None:
    """vtanh of an fp32 lane is its upper half below 0.5, then a line per quarter of a binade up to 4: every upper half in every lane."""
    every_half("VTANH", r)


def vector_program(count: int) -> bytes:
    """x4: 16 consecutive fp32 patterns, stepped by 16 ``count`` times; y = x4 with its low half replaced by whether that
    half is non-zero (the word at byte 256); x3 collects the bits in which the results of x4 and y differ, per result register."""
    regs = [("x4", 0), ("x5", 64), ("x7", 128), ("x10", 192), ("x11", 256)]
    head = [movx("p0", DM), movx("p1", DM + 320), movx("r9", count), movx("r0", 0), I("MOV_alu_mv_mv_mv_scl", dst="vaddSign0", src="r0"),
            *[I("VLDA_dmx_lda_x_idx_imm", dst=r, ptr="p0", imm=a) for r, a in regs], 8,
            *[I("VSUB_32", d=r, s1="x5", s2="x5") for r in ("x0", "x1", "x2", "x3", "x6")], 3]
    start = aligned(head)
    body: list = [I("VBAND", d="x8", s1="x4", s2="x7"), I("VBAND", d="x9", s1="x4", s2="x10"), 2,
                  I("VMIN_GE_32_vaddSign0", d="x9", s1="x9", s2="x11"), 2, I("VBOR", d="x8", s1="x8", s2="x9"), 2,
                  I("VMOV_alu_mv_mv_x", dst="bmll0", src="x4"), I("VMOV_alu_mv_mv_x", dst="bmll1", src="x8"), 3,
                  I("VEXP2", dst="wl0", src="bmll0"), I("VEXP2", dst="wl1", src="bmll1"), I("VTANH", dst="wl2", src="bmll0"),
                  I("VTANH", dst="wl6", src="bmll1"), 4, I("VSUB_32", d="x8", s1="x0", s2="x1"), I("VSUB_32", d="x9", s1="x2", s2="x6"), 3,
                  I("VBOR", d="x3", s1="x3", s2="x8"), 2, I("VBOR", d="x3", s1="x3", s2="x9"), 2, I("VADD_32", d="x4", s1="x4", s2="x5")]
    loop = aligned([*body, I("ADD_add_r_ri", d0="r9", s0="r9", imm=-1), 2, I("JNZ", s0="r9", i=len(start)), 6])
    tail = aligned([I("VST_dmx_sts_x_pstm_nrm_imm", src="x3", ptr="p1", imm=64), 3,
                    I("VST_dmx_sts_x_pstm_nrm_imm", src="x4", ptr="p1", imm=64), 8])
    end = len(start) + len(loop) + len(tail)
    return start + loop + tail + aligned([I("J_lng", i=end), 5])


def vector_differences(rig: Rig, first: np.ndarray, count: int, mark: int) -> tuple[np.ndarray, bool]:
    """``vector_program`` from ``first`` [32] on, ``count`` turns: per core and lane whether a result of x and of y differed (bool [32, 16]), and
    whether every core got to the end. ``mark``: what stands in y for a low half that is not 0."""
    code = np.tile(np.frombuffer(vector_program(count), np.uint8), (32, 1))
    data = np.zeros((32, 320), np.uint8)
    d = data.view(np.uint32)
    d[:, 0:16] = (first[:, None] + np.arange(16)) & 0xFFFFFFFF
    d[:, 16:32], d[:, 32:48], d[:, 48:64], d[:, 64:80] = 16, 0xFFFF0000, 0xFFFF, mark
    out = rig.run_array(code, data, out_at=320, out_len=128, cycles=1 << min(30, (100 * count).bit_length())).view(np.uint32)
    return out[:, 0:16] != 0, bool(np.array_equal(out[:, 16], (first + 16 * count) & 0xFFFFFFFF))


TURNS = 1 << 21  # turns of a dispatch: 32 cores x 16 lanes x 2**21 = 2**30


def all_patterns(mark: int) -> tuple[np.ndarray, bool]:
    """``vector_differences`` over all 2**32 patterns: bool [4, 32, 16] by quarter."""
    out = np.zeros((4, 32, 16), bool)
    finished = True
    with Rig() as rig:
        for q in range(4):
            out[q], ok = vector_differences(rig, (q << 30) + 16 * TURNS * np.arange(32, dtype=np.int64), TURNS, mark)
            finished &= ok
    return out, finished


def locate(first: int, lane: int, mark: int) -> str:
    """The first x of one core and lane of x3, of a range of TURNS turns from ``first``, whose results differ from y's, and both results. A 32-bit
    lane of x3 holds the bf16 results of the inputs 2 lane and 2 lane + 1."""
    count = TURNS
    while count > 1:
        step = max(1, count // 32)
        with Rig() as rig:
            seen, _ = vector_differences(rig, first + 16 * step * np.arange(32, dtype=np.int64), step, mark)
        hit = np.flatnonzero(seen[:, lane])
        if not len(hit):
            return f"near x {first:#010x}: the difference does not repeat"
        first, count = first + 16 * step * int(hit[0]), step
    x = (first + 2 * lane + np.arange(2)) & 0xFFFFFFFF
    y = np.where(x & 0xFFFF, x & 0xFFFF0000 | mark, x)
    rows = np.zeros((2, 16), np.uint32)
    rows[0, :2], rows[1, :2] = x, y
    out = [lanes(name, rows).astype(np.int64) for name in VECTOR]
    k = int(np.argmax(np.any([o[0, :2] != o[1, :2] for o in out], axis=0)))
    results = ", ".join(f"{name.lower()} {o[0, k]:#06x} against {o[1, k]:#06x}" for name, o in zip(VECTOR, out, strict=True))
    return f"x {x[k]:#010x} against {y[k]:#010x}: {results}"


@part
def vector_low_half(r: Report) -> None:
    """vexp2 and vtanh of all 2**32 fp32 lane values are those of the value with its low half replaced by whether that half is 0."""
    seen, finished = all_patterns(1)
    r.equal("every core got to the end", finished, True)
    texts = []
    for q, c, lane in np.argwhere(seen)[:2]:
        texts.append(locate((int(q) << 30) + 16 * TURNS * int(c), int(lane), 1))
    r.count("ranges of 2**26 patterns (core and pair of lanes)", seen[:, :, :8].size, int(seen.sum()), texts)


@part
def nan_on_all_bits(r: Report) -> None:
    """The NaN test of vexp2 and vtanh reads all 32 bits of a lane: a NaN whose payload is in the low half alone is no infinity."""
    seen, finished = all_patterns(0)  # (y has a low half of 0: the NaNs of 0x7F80xxxx and 0xFF80xxxx become infinities)
    r.equal("every core got to the end", finished, True)
    got = np.flatnonzero(seen.reshape(128, 16).any(1)).tolist()
    r.equal("the ranges of 2**25 patterns in which x and its upper half differ", got, [0x7F80 >> 9, 0xFF80 >> 9])
    x = np.array([0x7F800001, 0xFF800001, 0x7F800000, 0xFF800000] * 4, np.uint32)[None]
    r.arrays("vexp2 of a NaN in the low half and of an infinity", lanes("VEXP2", x)[0, :4], np.array([0x7F81, 0x7F81, 0x7F80, 0], np.uint16),
             lambda j: f"x {x[0, j]:#010x}")
    r.arrays("vtanh of a NaN in the low half and of an infinity", lanes("VTANH", x)[0, :4], np.array([0x7F81, 0xFF81, 0x3F80, 0xBF80], np.uint16),
             lambda j: f"x {x[0, j]:#010x}")


# --- directed tests of whole states --------------------------------------------------------------------------------------------------------------

def kinds_of(name: str) -> tuple[str, ...]:
    return ("i32",) if name.endswith("_mOptConv") else ("fp32",)


def register_jobs(item: tuple[str, str], rng: np.random.Generator) -> list[Job]:
    name, s = item
    if name in VECTOR:
        w = [f"w{h}{i}" for i in range(12) for h in "lh"]
        return [Job(I(name, dst=d, src=s), fuzz(blank(16), rng, ("fp32", "bf16"))) for d in w]
    return [Job(instruction(name, f"r{d}", s), fuzz(blank(16), rng, kinds_of(name))) for d in range(32)]


@part
def registers(r: Report) -> None:
    """Every pair of destination and source registers of every form of the functions, the source as destination among them."""
    items = [(n, f"r{s}") for n in SCALAR for s in range(32)] + [(n, f"bm{h}{i}") for n in VECTOR for i in range(5) for h in ("ll", "lh", "hl", "hh")]
    if r.quick:
        items = items[::8]
    sweep(r, register_jobs, items, group=8)


def shift_jobs(item: tuple[str, int, int], rng: np.random.Generator) -> list[Job]:
    """(def, part of the pairs of shifts, parts)."""
    name, at, parts = item
    both = name.count("Conv") == 2
    v = INTS if name.endswith("_mOptConv") else FLOATS
    pairs = np.array(list(itertools.product(range(64), range(64) if both else [0])), np.uint32)[at::parts]
    x = np.tile(np.concatenate([v, rng.integers(0, 1 << 32, 32 - len(v) % 32, np.uint32)]), len(pairs))
    k = np.repeat(pairs, len(x) // len(pairs), axis=0)
    s = fuzz(blank(len(x)), rng, ("bits",))
    put(s, "r3", x)
    put(s, "s2", k[:, 0])
    put(s, "s3", k[:, 1] if both else k[:, 0])
    for reg in STATUS:
        put(s, reg, 0)
    for reg in MASKS:
        put(s, reg, 255)
    return [Job(instruction(name, "r5", "r3"), s)]


@part
def shifts(r: Report) -> None:
    """All 64 x 64 pairs of the two shifts of the converting forms (all 64 of a single one), on values at the limits of the conversions."""
    items = []
    for name in SCALAR:
        if not (name.endswith("_mRx") and "Del" not in name):
            parts = 64 if name.count("Conv") == 2 else 1
            items += [(name, k, parts) for k in range(parts)]
    if r.quick:
        items = [i for i in items if i[1] % 8 == 0]
    sweep(r, shift_jobs, items, group=4)


def mask_jobs(name: str, rng: np.random.Generator) -> list[Job]:
    n = 256 * 64
    v = np.resize(INTS if name.endswith("_mOptConv") else FLOATS, 64)
    s = fuzz(blank(n), rng, ("bits",))
    put(s, "r3", np.tile(v, 256))
    for j, (mask, status) in enumerate(zip(MASKS, STATUS, strict=True)):
        put(s, mask, (np.arange(n) // 64 * (2 * j + 1) & 255).astype(np.uint32))  # (each mask takes every value)
        put(s, status, np.where(rng.random(n) < 0.5, 0, rng.integers(0, 256, n)).astype(np.uint32))
    return [Job(instruction(name, "r5", "r3"), s)]


@part
def flag_masks(r: Report) -> None:
    """All 256 values of every flag mask for each class of input, over status registers that hold other flags: masks only gate flags."""
    sweep(r, mask_jobs, SCALAR[::r.pick(1, 4)])


def control_jobs(name: str, rng: np.random.Generator) -> list[Job]:
    n = 32768
    s = fuzz(blank(n), rng, ("fp32", "i32", "bits"))
    for reg in CR:
        put(s, reg, rng.integers(0, 1 << machine.STORAGE[reg][0], n).astype(np.uint32))
    put(s, "crRnd", (np.arange(n) & 15).astype(np.uint32))
    put(s, "crSat", (np.arange(n) >> 4 & 3).astype(np.uint32))
    return [Job(I(name, dst="wh3", src="bmhl2") if name in VECTOR else instruction(name, "r5", "r3"), s)]


@part
def control_registers(r: Report) -> None:
    """No control register, crRnd and crSat among them, reaches a result of inv, sqrt, invsqrt, vexp2 or vtanh."""
    sweep(r, control_jobs, [*SCALAR, *VECTOR][::r.pick(1, 3)])


@part
def seven_in_flight(r: Report) -> None:
    """Seven scalar functions in seven consecutive cycles, a vexp2 or vtanh in every bundle: each gives what it gives alone."""
    rng = r.rng("overlap")
    jobs, seqs = [], []
    for _ in range(r.pick(256, 32)):
        names = rng.choice(SCALAR, 7)
        d = rng.permutation(np.arange(16, 32))[:7]
        code, seq = [], []
        for j, name in enumerate(names):
            a = instruction(str(name), f"r{d[j]}", f"r{rng.integers(0, 16)}")
            b = I(str(rng.choice(VECTOR)), dst=f"w{'lh'[j & 1]}{j}", src=f"bm{rng.choice(['ll', 'lh', 'hl', 'hh'])}{rng.integers(0, 5)}")
            code.append([a, b])
            seq += [a, b]
        jobs.append(Job(code, fuzz(blank(64), rng, ("fp32", "i32", "bf16"))))
        seqs.append(seq)
    total = bad = 0
    texts: list[str] = []
    for j, seq, h in zip(jobs, seqs, on_npu(jobs), strict=True):
        m = machine.run(seq, j.states)
        wrong = np.flatnonzero(compare(h, m) | ~done(h))
        total, bad = total + len(h), bad + len(wrong)
        texts += [f"{[str(i) for i in seq]}: {describe_state('bundles', j.states[i], h[i], m[i])}" for i in wrong[:1]]
    r.count("states after 7 bundles", total, bad, texts)


CONVERTING = [n for n in SCALAR if "Del" in n]
MOVE = I("MOV_alu_mv_alu_flt2fx", d0="r7", s0="r8", m="s3")


@part
def one_converter(r: Report) -> None:
    """A .flt2fx form and a mov .flt2fx 3 cycles later share one converter: both destinations get the later number, the earlier flags are lost."""
    n = r.pick(512, 64)
    jobs = []
    for name, d in itertools.product(CONVERTING, (1, 3, 4, 5)):
        jobs.append(Job([instruction(name, "r5", "r3"), *([d - 1] if d > 1 else []), MOVE], fuzz(blank(n), r.rng(name, d), ("fp32",)), f"{name}, {d}"))
    for (name, d), j, h in zip(itertools.product(CONVERTING, (1, 3, 4, 5)), jobs, on_npu(jobs), strict=True):
        s = j.states
        m = machine.run([instruction(name, "r5", "r3"), MOVE], s)
        if d == 3:
            alone = machine.run(MOVE, s)
            put(m, "r5", get(alone, "r7"))
            put(m, "srFPCnvFl2Fx", get(alone, "srFPCnvFl2Fx"))
        wrong = np.flatnonzero(compare(h, m) | ~done(h))
        r.count(f"{name}, mov .flt2fx {d} cycles later", len(h), len(wrong),
                [describe_state(instruction(name, "r5", "r3"), s[i], h[i], m[i]) for i in wrong[:2]])
        lost = int((get(h, "r5") != get(machine.run(instruction(name, "r5", "r3"), s), "r5")).sum())
        r.equal(f"{name}, {d} cycles: the earlier result is another number", lost > 0, d == 3)


@part
def late_operands(r: Report) -> None:
    """The .flt2fx forms read s3 and their masks 3 cycles after their input, the fx2flt shift s2 with it: a write up to 2 cycles later counts."""
    n = r.pick(512, 64)
    mov = lambda d: I("MOV_alu_mv_mv_mv_scl", dst=d, src="r9")
    todo = []
    for name in SCALAR:
        ops = instruction(name, "r5", "r3").ops
        roles = isa.cycles(name, ops)
        for role, reg in (("m", "s3"), ("m_1", "s2"), ("use crFPNlfMask", "crFPNlfMask"), ("use crFPCnvFl2FxMask", "crFPCnvFl2FxMask"),
                          ("use crFPCnvFx2FlMask", "crFPCnvFx2FlMask")):
            if "Del" in name and role in roles:
                todo.append((name, reg, roles[role][0]))
    jobs, rows = [], []
    for name, reg, cycle in todo[::r.pick(1, 4)]:
        for d in (1, 2, 3, 4):
            s = fuzz(blank(n), r.rng(name, reg, d), ("fp32",) if not name.endswith("_mOptConv") else ("i32",))
            old, new = (0, 255) if reg.startswith("cr") else (0, 11)
            put(s, "r9", new)
            for m in MASKS:
                put(s, m, 255)
            put(s, reg, old)
            for st in STATUS:
                put(s, st, 0)
            put(s, "r3", FLOATS[:n] if n <= len(FLOATS) else np.resize(FLOATS, n))
            jobs.append(Job([instruction(name, "r5", "r3"), *([d - 1] if d > 1 else []), mov(reg)], s, f"{name}, {reg} {d}"))
            rows.append((name, reg, d, cycle, new))
    for (name, reg, d, cycle, new), j, h in zip(rows, jobs, on_npu(jobs), strict=True):
        s = j.states
        ins = instruction(name, "r5", "r3")
        counts = d <= cycle - 2
        t = s.copy()
        put(t, reg, new)
        m = machine.run(ins, t if counts else s)
        put(m, reg, get(t, reg))
        wrong = np.flatnonzero(compare(h, m) | ~done(h))
        r.count(f"{name}: {reg} written {d} cycles later {'counts' if counts else 'does not count'}", len(h), len(wrong),
                [describe_state(ins, s[i], h[i], m[i]) for i in wrong[:2]])
