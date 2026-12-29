"""Scalar integer ALU: one function per group of 32-bit instructions on the r registers.

Only the additions, the subtractions and ``abs`` write ``srCarry``, and only ``adc`` and ``sbc`` read it."""

import numpy as np

from ..isa.state import put
from .machine import op, setup


def signed(a: np.ndarray) -> np.ndarray:
    """int64 of a register's 32 bits read as two's complement."""
    return a.astype(np.uint32).astype(np.int32).astype(np.int64)


def shift(x: np.ndarray, amount: np.ndarray, *, arithmetic: bool) -> np.ndarray:
    """``lshl`` / ``ashl``: the sign of the signed 32-bit amount is the direction (negative: right), the low 5 bits of its
    magnitude are the distance."""
    n = signed(amount)
    k = np.abs(n) & 31
    right = (signed(x) if arithmetic else x.astype(np.int64)) >> k
    return np.where(n < 0, right, x.astype(np.int64) << k) & 0xFFFFFFFF


def leading_zeros(x: np.ndarray) -> np.ndarray:
    """The number of 0 bits above the highest 1 of 32 bits; 32 for 0."""
    return 32 - np.frexp(x.astype(np.uint32).astype(np.float64))[1].astype(np.int64)  # (exact: uint32 fits float64)


def divide_step(high: np.ndarray, low: np.ndarray, divisor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One step of restoring division: (partial remainder, dividend and quotient) -> the next pair. The shifted remainder
    keeps 32 bits: the bit that leaves ``high`` is lost."""
    t = (high.astype(np.int64) << 1 | low.astype(np.int64) >> 31) & 0xFFFFFFFF
    q = t >= divisor.astype(np.int64)
    return np.where(q, t - divisor.astype(np.int64), t), (low.astype(np.int64) << 1 | q) & 0xFFFFFFFF


@op("AND", "OR", "XOR")
def logic(m, i):
    a, b = m.get(i.s0), m.get(i.s1)
    m[i.d0] = {"AND": a & b, "OR": a | b, "XOR": a ^ b}[i.name]


@op("ADD_alu_r_rr", "ADC", "SUB", "SBC")
def add(m, i):
    """srCarry: the carry of an addition, the borrow of a subtraction."""
    a, b, c = (m.get(r).astype(np.int64) for r in (i.s0, i.s1, "srCarry"))
    r = {"ADD_alu_r_rr": a + b, "ADC": a + b + c, "SUB": a - b, "SBC": a - b - c}[i.name]
    m[i.d0] = r
    m["srCarry"] = r >> 32 & 1


@op("ADD_add_r_ri")
def add_immediate(m, i):
    """srCarry: the carry of the addition of the sign-extended immediate (also for a negative one)."""
    r = m.get(i.s0).astype(np.int64) + (i.imm & 0xFFFFFFFF)
    m[i.d0] = r
    m["srCarry"] = r >> 32 & 1


@op("ABS")
def absolute(m, i):
    """srCarry: the input's sign."""
    a = signed(m.get(i.s0))
    m[i.d0] = np.abs(a) & 0xFFFFFFFF
    m["srCarry"] = a < 0


@op("LSHL", "ASHL")
def shifts(m, i):
    m[i.d0] = shift(m.get(i.s0), m.get(i.s1), arithmetic=i.name == "ASHL")


@setup("LSHL", "ASHL")
def shift_amounts(case, s, rng):
    """Half of the amounts around the range -31..31, the others any 32 bits."""
    n = len(s)
    k = slice(0, n // 2)
    put(s[k], str(case.ops["s1"]), rng.integers(-70, 71, n // 2).astype(np.int32).view(np.uint32))


@op("CLZ", "CLB", "POPCOUNT")
def count(m, i):
    a = m.get(i.s0)
    if i.name == "POPCOUNT":
        r = np.bitwise_count(a).astype(np.int64)
    elif i.name == "CLZ":
        r = leading_zeros(a)
    else:  # (the leading bits equal to the sign bit, itself included)
        r = leading_zeros(np.where(a >> 31, ~a, a))
    m[i.d0] = r


@op("EXTEND_s8", "EXTEND_s16", "EXTEND_u8", "EXTEND_u16")
def extend(m, i):
    t = {"EXTEND_s8": np.int8, "EXTEND_s16": np.int16, "EXTEND_u8": np.uint8, "EXTEND_u16": np.uint16}[i.name]
    m[i.d0] = m.get(i.s0).astype(t).astype(np.int64)


@op("EQ", "NE", "LT", "LTU", "GE", "GEU")
def compare(m, i):
    a, b = m.get(i.s0), m.get(i.s1)
    if i.name in ("LT", "GE"):
        a, b = signed(a), signed(b)
    f = {"EQ": np.equal, "NE": np.not_equal, "LT": np.less, "LTU": np.less, "GE": np.greater_equal, "GEU": np.greater_equal}[i.name]
    m[i.d0] = f(a, b)


@setup("EQ", "NE", "LT", "LTU", "GE", "GEU")
def equal_operands(case, s, rng):
    """In a quarter of the tests s1 is s0, or s0 with one bit flipped."""
    n = len(s) // 4
    a = s[:n].copy()
    flip = np.where(rng.random(n) < 0.5, 0, 1 << rng.integers(0, 32, n)).astype(np.uint32)
    from ..isa.state import get
    put(s[:n], str(case.ops["s1"]), get(a, str(case.ops["s0"])) ^ flip)


@op("EQZ", "NEZ")
def compare_zero(m, i):
    z = m.get(i.s0) == 0
    m[i.d0] = z if i.name == "EQZ" else ~z


@op("SEL_EQZ", "SEL_NEZ")
def select(m, i):
    """s2 is r27."""
    a, b, c = (m.get(r) for r in (i.s0, i.s1, i.s2))
    m[i.d0] = np.where(c == 0 if i.name == "SEL_EQZ" else c != 0, a, b)


@setup("SEL_EQZ", "SEL_NEZ", "EQZ", "NEZ")
def zeros(case, s, rng):
    """The tested register is 0, or a single bit, in half of the tests."""
    n = len(s) // 2
    v = np.where(rng.random(n) < 0.6, 0, 1 << rng.integers(0, 32, n)).astype(np.uint32)
    put(s[:n], str(case.ops["s2" if case.name.startswith("SEL") else "s0"]), v)


@op("MUL", "MAC", "MSC")
def multiply(m, i):
    """The low 32 bits of the product, of a sum or of a difference with it."""
    p = m.get(i.s0).astype(np.uint32) * m.get(i.s1).astype(np.uint32)
    if i.name == "MUL":
        m[i.d0] = p
        return
    a = m.get(i.a0).astype(np.uint32)
    m[i.d0] = a + p if i.name == "MAC" else a - p


@op("DIVS")
def divide(m, i):
    r, q = divide_step(m.get(i.s0), m.get(i.sd), m.get(i.s1))
    m[i.sd_out] = q
    m[i.d0] = r | q if i.d0 == i.sd_out else r  # (r31 gets the OR of both results)


@setup("DIVS")
def division_edges(case, s, rng):
    """In half of the tests the divisor is at or next to the shifted remainder."""
    from ..isa.state import get
    n = len(s) // 2
    a = s[:n].copy()
    hi, lo = get(a, str(case.ops["s0"])), get(a, "r31")
    t = (hi.astype(np.int64) << 1 | lo.astype(np.int64) >> 31) + rng.integers(-2, 3, n)
    put(s[:n], str(case.ops["s1"]), (t & 0xFFFFFFFF).astype(np.uint32))
