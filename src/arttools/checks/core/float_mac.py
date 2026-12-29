"""The floating-point MAC instructions with bf16 operands and the adds of fp32 accumulators: vmul.f, vnegmul.f, vmac.f, vmsc.f, vaddmac.f, vaddmsc.f,
vadd.f, vsub.f and vneg.f.

A lane's result is one sum: the accumulators and the products are aligned to the largest exponent among them, added, and rounded once. The parts compare
whole states against the simulator, on operands that meet the corners of that rule, and show its consequences as numbers."""

from __future__ import annotations

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import blank, done, get, put
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import float_sum, mac_float, mac_integer, machine
from ..report import Report, part
from ..sweep import Job, sweep

MODE = mac_float.ELEMENTWISE  # amode 2, bmode 3, cmode 1: the bf16 multiply
MOV = "MOV_alu_mv_mv_mv_scl"
MULS = [(n, c) for n in ("VMUL", "VNEGMUL", "VMAC", "VMSC", "VADDMAC", "VADDMSC") for c in ("X_X", "Y_Y")]
ADDS = ("VADD_f_vmac_cm2_add_reg", "VSUB_f_vmac_cm2_add_reg", "VNEG_f")
CHUNK = 8192

# special fp32 and bf16 values
_F = np.array([0x00000000, 0x00000001, 0x007FFFFF, 0x00800000, 0x00800001, 0x00FFFFFF, 0x01000000, 0x0C800000, 0x0CFFFFFF, 0x33800000, 0x33800001,
               0x34000000, 0x3E800000, 0x3F000000, 0x3F7FFFFE, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x3F800002, 0x3F800003, 0x3FC00000, 0x3FFFFFFE,
               0x3FFFFFFF, 0x40000000, 0x40000001, 0x40400000, 0x4B000000, 0x4B000001, 0x4B7FFFFF, 0x4B800000, 0x4C000000, 0x4C000001, 0x4C800001,
               0x72800000, 0x7F000000, 0x7F7FFFFE, 0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FA00000, 0x7FC00000, 0x7FC01234, 0x7FFFFFFF], np.uint32)
FP32 = np.concatenate([_F, _F | 0x80000000])
_B = np.array([0x0000, 0x0001, 0x007F, 0x0080, 0x0081, 0x00FF, 0x0100, 0x3380, 0x3F00, 0x3F7F, 0x3F80, 0x3F81, 0x3FFF, 0x4000, 0x4001, 0x7F00,
               0x7F7F, 0x7F80, 0x7F81, 0x7FC0, 0x7FFF], np.uint16)
BF16 = np.concatenate([_B, _B | 0x8000])


def mul(name: str, core: str = "X_X") -> I:
    """A multiply of a mnemonic on distinct registers: x0, x1 (or y0, y1) and the configuration r0."""
    r = "x" if core == "X_X" else "y"
    stem = {"VMUL": "vmul_bf_vmul_bf", "VNEGMUL": "vmul_bf_vmul_bf", "VMAC": "vmac_bf_vmul_bf", "VMSC": "vmac_bf_vmul_bf",
            "VADDMAC": "vaddmac_bf_vmac_cm2_add_reg_vmul_bf", "VADDMSC": "vaddmac_bf_vmac_cm2_add_reg_vmul_bf"}[name]
    full = f"{name}_f_{stem}_core_{core}"
    if name.endswith("MUL"):
        return I(full, dst="dm0", s1=f"{r}0", s2=f"{r}1", acc="r0")
    if name in ("VMAC", "VMSC"):
        return I(full, dst="dm0", acc1="dm1", s1=f"{r}0", s2=f"{r}1", acc="r0")
    return I(full, dst="dm1", acc1="dm1", acc2="dm2", s1=f"{r}0", s2=f"{r}1", acc="r0")


def add(name: str) -> I:
    ops = {"dst": "dm0", "acc1": "dm1", "acc": "r0"} | ({} if name == "VNEG_f" else {"acc2": "dm2"})
    return I(name, **ops)


def width(core: str) -> tuple[str, int]:
    """The vector registers of a core's operands and their bf16 elements."""
    return ("x", 32) if core == "X_X" else ("y", 64)


def states(n: int, rng: np.random.Generator, **regs: np.ndarray) -> np.ndarray:
    """n states with random crRnd and crSat, every flag in crFPMask and none in srFPFlags, and ``regs``."""
    s = blank(n)
    put(s, "crRnd", rng.integers(0, 16, n).astype(np.uint32))
    put(s, "crSat", rng.integers(0, 4, n).astype(np.uint32))
    put(s, "crFPMask", np.full(n, 31, np.uint32))
    put(s, "srFPFlags", np.zeros(n, np.uint32))
    for reg, v in regs.items():
        put(s, reg, v)
    return s


def lanes(v: np.ndarray, k: int) -> np.ndarray:
    """One value per test [n] in all k lanes."""
    return np.repeat(v[:, None], k, 1)


# --- every value of an operand ------------------------------------------------------------------------------------------------------------------

OTHERS = (0x0000, 0x8000, 0x0001, 0x007F, 0x0080, 0x3F80, 0xBF81, 0x3FFF, 0x7F7F, 0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0xFFFF)


def element_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    name, v = item
    every = np.arange(65536, dtype=np.uint32).astype(np.uint16).reshape(2048, 32)
    other = np.full((2048, 32), v, np.uint16)
    return [Job(mul(name), states(2048, rng, x0=x, x1=y, r0=np.full(2048, MODE, np.uint32))) for x, y in ((every, other), (other, every))]


@part
def every_bf16(r: Report) -> None:
    """vmul.f and vnegmul.f of every bf16 value in x and in y with 14 special values of the other operand."""
    sweep(r, element_jobs, [(n, v) for n in ("VMUL", "VNEGMUL") for v in r.pick(OTHERS, OTHERS[::5])], group=4)


def adder_jobs(item: tuple[str, int, int], rng: np.random.Generator) -> list[Job]:
    name, amode, neg = item
    conf = amode << 1 | neg << 12
    if name == "VNEG_f":
        m = len(FP32)
        return [Job(add(name), states(m, rng, dm1=lanes(FP32, 64), r0=np.full(m, conf, np.uint32)))]
    a, b = (v.ravel() for v in np.meshgrid(FP32, FP32))
    n = len(a)
    return [Job(add(name), states(n, rng, dm1=lanes(a, 64), dm2=lanes(b, 64), r0=np.full(n, conf, np.uint32)))]


@part
def adds_of_special_values(r: Report) -> None:
    """vadd.f, vsub.f and vneg.f of every pair of 86 special fp32 values, under every accumulator mode and both negation bits."""
    items = [(n, a, neg) for n in ADDS for a in range(4) for neg in range(4)]
    sweep(r, adder_jobs, items if not r.quick else items[::5], group=4)


def fused_jobs(item: tuple[str, str, int, int], rng: np.random.Generator) -> list[Job]:
    name, core, _chunk, n = item
    near = np.array([0x3F800000, 0x3F800001, 0x3F7FFFFF, 0x40000000, 0x34000000, 0x33800000, 0x00800000, 0x0C800000, 0x7F000000, 0x7F7FFFFF, 0], np.uint32)
    pool = np.concatenate([FP32, near, near | 0x80000000, near, near | 0x80000000])
    pick = lambda p: p[rng.integers(0, len(p), n)]
    conf = (MODE | (rng.integers(0, 8, n) << 11) | rng.integers(0, 2, n) | (rng.integers(0, 2, n) << 10)).astype(np.uint32)
    conf = np.where(rng.random(n) < 0.5, conf, MODE).astype(np.uint32)
    reg, w = width(core)
    regs = {f"{reg}0": lanes(pick(BF16), w), f"{reg}1": lanes(pick(BF16), w)}
    return [Job(mul(name, core), states(n, rng, dm1=lanes(pick(pool), 64), dm2=lanes(pick(pool), 64), r0=conf, **regs))]


@part
def macs_of_special_values(r: Report) -> None:
    """vmac.f, vmsc.f, vaddmac.f and vaddmsc.f on 32768 triples of special accumulators and bf16 factors, with every control bit."""
    items = [(n, c, k, r.pick(CHUNK, 1024)) for n, c in MULS[4:] for k in range(r.pick(4, 1))]
    sweep(r, fused_jobs, items)


# --- the configuration word ----------------------------------------------------------------------------------------------------------------------

def operands(rng: np.random.Generator, n: int, w: int) -> np.ndarray:
    """bf16 operands [n, w]: special values, zero fractions, extreme exponents and random bits."""
    edge = np.concatenate([BF16, np.array([0x4000, 0x4080, 0x8000, 0x0080, 0x7F80, 0xFF80, 0x8001, 0x807F, 0x7FFF, 0xFFFF], np.uint16)])
    pick = rng.integers(0, 3, (n, w))
    return np.where(pick == 0, edge[rng.integers(0, len(edge), (n, w))], rng.integers(0, 65536, (n, w))).astype(np.uint16)


def accumulators(rng: np.random.Generator, n: int) -> np.ndarray:
    """fp32 [n, 64]: zeros, special values, random bits, and values over the range of the products."""
    near = (rng.integers(0, 2, (n, 64)) << 31 | rng.integers(70, 190, (n, 64)) << 23 | rng.integers(0, 1 << 23, (n, 64))).astype(np.uint32)
    pick = rng.integers(0, 6, (n, 64))
    return np.choose(pick, [np.zeros((n, 64), np.uint32), FP32[rng.integers(0, len(FP32), (n, 64))],
                            rng.integers(0, 1 << 32, (n, 64)).astype(np.uint32), near, near, near])


def word_jobs(item: tuple[str, str, str, int, int], rng: np.random.Generator) -> list[Job]:
    """(def's mnemonic or add, core, "fields" or "upper", part of the words, step)."""
    name, core, what, at, step = item
    if what == "fields":  # every mode field with every value of bits 0 and 8-13
        control = np.arange(128)
        control = (control & 1) | (control >> 1) << 8
        conf = ((np.arange(128) << 1)[:, None] | control[None]).ravel().astype(np.uint32)
        conf |= rng.integers(0, 1 << 32, len(conf)).astype(np.uint32) & np.uint32(0xFFFFC000)
    else:  # every value of bits 16-31, in the documented mode
        conf = (MODE | np.arange(65536, dtype=np.uint32) << 16 | (rng.integers(0, 64, 65536) << 8).astype(np.uint32)).astype(np.uint32)
    conf = conf[at * CHUNK:(at + 1) * CHUNK:step]
    n = len(conf)
    if name in ADDS:
        return [Job(add(name), states(n, rng, dm1=accumulators(rng, n), dm2=accumulators(rng, n), r0=conf))]
    reg, w = width(core)
    regs = {f"{reg}0": operands(rng, n, w), f"{reg}1": operands(rng, n, w)}
    return [Job(mul(name, core), states(n, rng, dm1=accumulators(rng, n), dm2=accumulators(rng, n), r0=conf, **regs))]


@part
def every_configuration_word(r: Report) -> None:
    """Every mode field with every value of bits 0 and 8-13, and every value of bits 16-31, on the multiplies and the adds."""
    defs = [("VMUL", "Y_Y"), ("VNEGMUL", "X_X"), ("VMAC", "X_X"), ("VMSC", "Y_Y"), ("VADDMAC", "Y_Y"), ("VADDMSC", "X_X"), *((n, "") for n in ADDS)]
    items = [(n, c, what, k, r.pick(1, 16)) for n, c in defs for what, parts in (("fields", 1), ("upper", 8)) for k in range(parts)]
    sweep(r, word_jobs, items)


def network_jobs(item: tuple[str, str, int], rng: np.random.Generator) -> list[Job]:
    name, core, each = item
    keys = np.array([k for k in sorted(mac_integer.MODES) if k != MODE], np.uint32)
    n = each * len(keys)
    conf = np.repeat(keys, each) | (rng.integers(0, 1 << 32, n).astype(np.uint32) & np.uint32(0xFFFFFF01))
    reg, w = width(core)
    x, y = operands(rng, n, w), operands(rng, n, w)
    x[::2], y[::2] = x[::2, :1], y[::2, :1]  # (half of the tests: one element value over a register, so that the sums reach their extremes)
    return [Job(mul(name, core), states(n, rng, dm1=accumulators(rng, n), dm2=accumulators(rng, n), r0=conf, **{f"{reg}0": x, f"{reg}1": y}))]


@part
def other_modes(r: Report) -> None:
    """Every other mode of the integer multiplier with elements at the edges: zero fractions, exponents 0 and 255, extreme bytes."""
    sweep(r, network_jobs, [(n, c, r.pick(512, 32)) for n, c in MULS])


def flag_mask_jobs(item: tuple[str, str, int], rng: np.random.Generator) -> list[Job]:
    """(mnemonic or add, core, step)."""
    name, core, step = item
    pairs = [(0x3F80, 0x3F80), (0x0000, 0x3F80), (0x7F80, 0x3F80), (0x7FC0, 0x3F80), (0x0080, 0x0080), (0x7F7F, 0x7F7F), (0x0001, 0x0001)]
    mask, before, k = (v.ravel()[::step] for v in np.meshgrid(np.arange(32), np.arange(32), np.arange(len(pairs))))
    n = len(mask)
    if name in ADDS:
        a, b = (lanes(FP32[rng.integers(0, len(FP32), n)], 64) for _ in range(2))
        s = states(n, rng, dm1=a, dm2=b, r0=np.zeros(n, np.uint32))
        ins = add(name)
    else:
        reg, w = width(core)
        x, y = (lanes(np.array(pairs, np.uint16)[k, j], w) for j in (0, 1))
        s = states(n, rng, r0=np.full(n, MODE, np.uint32), **{f"{reg}0": x, f"{reg}1": y})
        ins = mul(name, core)
    put(s, "crFPMask", mask.astype(np.uint32))
    put(s, "srFPFlags", before.astype(np.uint32))
    return [Job(ins, s)]


@part
def flag_masks(r: Report) -> None:
    """Every value of crFPMask with every value of srFPFlags before, over operands that raise each flag: flags accumulate, masks gate."""
    sweep(r, flag_mask_jobs, [(n, c, r.pick(1, 7)) for n, c in [*MULS, *((n, "") for n in ADDS)]], group=4)


# --- sums whose terms nearly cancel, tie, underflow or overflow -----------------------------------------------------------------------------------

def alike(v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Every second test gets one value in all lanes, so that srFPFlags shows that lane's flags."""
    v = v.copy()
    v[::2] = v[::2, rng.integers(0, v.shape[1]), None]
    return v


def factors(rng: np.random.Generator, n: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """bf16 [n, w] twice: exponents that put the product near the limits of fp32, or anywhere."""
    total = np.choose(rng.integers(0, 4, (n, 1)), [np.full((n, 1), 1), np.full((n, 1), 381), np.full((n, 1), 254), rng.integers(1, 500, (n, 1))])
    total = total + rng.integers(-4, 5, (n, w)) + rng.integers(0, 2, (n, 1)) * rng.integers(-24, 24, (n, w))
    ea = np.clip(rng.integers(0, 256, (n, w)), total - 255, total)
    ea = np.clip(ea, 0, 255)
    eb = np.clip(total - ea, 0, 255)
    few = lambda: np.where(rng.random((n, w)) < 0.5, rng.integers(0, 128, (n, w)), rng.choice([0, 1, 2, 64, 96, 126, 127], (n, w)))
    sign = lambda: rng.integers(0, 2, (n, w)) << 15
    return (sign() | ea << 7 | few()).astype(np.uint16), (sign() | eb << 7 | few()).astype(np.uint16)


def near(rng: np.random.Generator, p: np.ndarray) -> np.ndarray:
    """fp32 [n, 64] made from the fp32 values p: a few units away, or the exponent moved by up to 32 with a fraction of few bits."""
    p = p.astype(np.int64)
    n = p.shape
    ulp = p + np.where(rng.random(n) < 0.5, rng.integers(-3, 4, n), 0) & 0x7FFFFFFF
    frac = np.choose(rng.integers(0, 4, n), [rng.integers(0, 1 << 23, n), (1 << rng.integers(0, 23, n)), (1 << 23) - (1 << rng.integers(0, 23, n)),
                                             (1 << rng.integers(0, 23, n)) | (1 << rng.integers(0, 23, n))]) & 0x7FFFFF
    exp = np.clip((p >> 23 & 0xFF) + rng.integers(-32, 33, n), 0, 255)
    small = np.clip((p >> 23 & 0xFF) + rng.integers(-3, 4, n), 0, 255)
    v = np.choose(rng.integers(0, 4, n), [ulp, exp << 23 | frac, small << 23 | frac, small << 23 | (p & 0x7FFFFF)])
    return (v | rng.integers(0, 2, n) << 31).astype(np.uint32)


def words(rng: np.random.Generator, n: int) -> np.ndarray:
    """Configuration words: half the bf16 mode with few control bits, half any mode of the multiplier with any other bits."""
    any_bits = rng.integers(0, 1 << 32, n).astype(np.uint32)
    keys = np.array(sorted(mac_integer.MODES), np.uint32)[rng.integers(0, len(mac_integer.MODES), n)]
    plain = np.where(rng.random(n) < 0.5, 0, any_bits & 0x00113800)
    zeroed = np.where(rng.random(n) < 0.1, any_bits & 0x401, 0)
    documented = np.repeat(rng.random((n + 1) // 2) < 0.5, 2)[:n]  # (pairs of tests: one of them has its lanes alike)
    return np.where(documented, MODE | plain, keys | any_bits & ~np.uint32(0x4FF) | zeroed).astype(np.uint32)


def near_jobs(item: tuple[str, str, int, int], rng: np.random.Generator) -> list[Job]:
    """Accumulators made from the simulated product of the same lane (adds: from the first accumulator)."""
    name, core, _chunk, n = item
    if name in ADDS:
        base = np.choose(rng.integers(0, 4, (n, 1)), [1, 254, 127, rng.integers(0, 256, (n, 1))])
        a = np.clip(base + rng.integers(-3, 4, (n, 64)), 0, 255) << 23
        a = alike(near(rng, a | rng.integers(0, 1 << 23, (n, 64))), rng)
        b = alike(near(rng, a), rng)
        return [Job(add(name), states(n, rng, dm1=a, dm2=b, r0=words(rng, n)))]
    reg, w = width(core)
    x, y = factors(rng, n, w)
    x[::2], y[::2] = x[::2, :1], y[::2, :1]
    s = states(n, rng, r0=words(rng, n), **{f"{reg}0": x, f"{reg}1": y})
    p = get(machine.run(mul("VMUL", core), s), "dm0", np.uint32)
    one = alike(near(rng, p), rng)
    put(s, "dm1", one)
    put(s, "dm2", alike(near(rng, np.where(rng.random(p.shape) < 0.5, p, one)), rng))
    return [Job(mul(name, core), s)]


@part
def cancellations(r: Report) -> None:
    """Accumulators near the product or near each other: cancellations, ties, underflow and overflow of the sum."""
    n = r.pick(CHUNK, 1024)
    sweep(r, near_jobs, [(name, c, k, n) for name, c in [*MULS, *((a, "") for a in ADDS)] for k in range(r.pick(8, 1))])


def extreme_operands(rng: np.random.Generator, key: int, conf: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """bf16 [len(conf), w] twice, whose lane sums in the mode key are at the edges of 19 bits (the best of 32 tries each)."""
    n = 32 * len(conf)
    pool = np.array([0x7FFF, 0x8080, 0x8000, 0xFFFF, 0x7F7F, 0x0001, 0x4040, 0x8001, 0x3FFF, 0xC001, 0x80FF, 0x7F80, 0x88FF, 0xF7F1], np.uint16)
    part_ = lambda: np.where(rng.random((n, w)) < rng.choice([0, 0.1, 0.5], (n, 1)), rng.integers(0, 65536, (n, w)), pool[rng.integers(0, len(pool), (n, 1))])
    x, y = part_().astype(np.uint16), part_().astype(np.uint16)
    c = np.resize(conf, n)
    total, second, _ = mac_float.network_sums(c, *(mac_float.widen(v.view(np.uint8).reshape(n, -1), 128) for v in (x, y)))
    edge = lambda v: np.abs(np.abs(v) % (1 << 18)) <= 1
    distance = lambda v: np.minimum(np.abs(v) % (1 << 18), -np.abs(v) % (1 << 18))
    count = mac_integer.MODES[key]["layout"][0].shape[0]
    score = sum((edge(v)[:, :count] & (v[:, :count] != 0)).sum(1) + (distance(v)[:, :count] < 64).mean(1) for v in (total, total - second, second))
    best = np.argsort(-score.reshape(32, len(conf)), axis=0)[rng.integers(0, 3, len(conf)), np.arange(len(conf))]
    k = best * len(conf) + np.arange(len(conf))
    return x[k], y[k]


def extreme_jobs(item: tuple[str, str, int, int], rng: np.random.Generator) -> list[Job]:
    name, core, _chunk, n = item
    keys = [k for k in sorted(mac_integer.MODES) if k != MODE and not mac_integer.MODES[k]["sparse"]]
    each = max(16, n // len(keys) & -16)
    reg, w = width(core)
    conf = np.repeat(np.array(keys, np.uint32), each) | rng.integers(0, 1 << 32, each * len(keys)).astype(np.uint32) & np.uint32(0xFFFFFB00)
    x, y = (np.concatenate(v) for v in zip(*(extreme_operands(rng, k, conf[j * each:(j + 1) * each], w) for j, k in enumerate(keys)), strict=True))
    m = len(conf)
    exp = mac_float.widen(np.maximum(x >> 7 & 0xFF, 1).astype(np.int64) + np.maximum(y >> 7 & 0xFF, 1) - 129, 64)

    def accumulator() -> np.ndarray:
        e = np.clip(exp + rng.integers(-3, 3, (m, 64)), 0, 254)
        frac = np.choose(rng.integers(0, 4, (m, 64)), [0, (1 << 23) - 1, rng.integers(0, 1 << 23, (m, 64)), 1 << rng.integers(0, 23, (m, 64))])
        v = np.where(rng.random((m, 1)) < 0.2, 0, e << 23 | frac)
        return (v | rng.integers(0, 2, (m, 64)) << 31).astype(np.uint32)

    return [Job(mul(name, core), states(m, rng, r0=conf, dm1=accumulator(), dm2=accumulator(), **{f"{reg}0": x, f"{reg}1": y}))]


@part
def wrapping_sums(r: Report) -> None:
    """The other modes with lane sums at the edges of the 19-bit significand, against accumulators that make the 30-bit sum wrap."""
    n = r.pick(CHUNK, 1024)
    sweep(r, extreme_jobs, [(name, c, k, n) for name, c in MULS for k in range(r.pick(8, 1))])


def carry_jobs(item: tuple[str, str, int, int], rng: np.random.Generator) -> list[Job]:
    name, core, _chunk, n = item
    ma, mb = rng.integers(224, 256, (2, n))
    product = ma * mb << 11
    exp = np.where(rng.random(n) < 0.5, rng.integers(250, 256, n), rng.integers(30, 250, n))  # the term's: 2**128 is 2**27 at 251
    ea = np.clip((exp + 129) // 2 + rng.integers(-3, 4, n), 1, 254)
    eb = np.clip(exp + 129 - ea, 1, 254)
    exp = ea + eb - 129
    rest = (1 << 27) - product - rng.integers(-4, 12, n)
    size = np.maximum(float_sum.bit_length(np.abs(rest)), 1)
    frac = np.where(size <= 24, np.abs(rest) << np.maximum(24 - size, 0), np.abs(rest) >> np.maximum(size - 24, 0)) & 0x7FFFFF
    acc = ((rest < 0).astype(np.int64) << 31 | np.clip(exp + size - 24, 0, 254) << 23 | frac).astype(np.uint32)
    tiny = np.clip(exp - rng.integers(0, 6, n), 0, 254) << 23 | (1 << rng.integers(0, 23, n)) | rng.integers(0, 2, n) << 31
    flip = rng.integers(0, 2, n)
    reg, w = width(core)
    neg = flip ^ int(name in ("VMSC", "VADDMSC"))
    s = states(n, rng, r0=np.full(n, MODE, np.uint32), dm1=lanes(acc ^ (flip.astype(np.uint32) << np.uint32(31)), 64).astype(np.uint32),
               dm2=lanes(np.where(rng.random(n) < 0.5, 0, tiny), 64).astype(np.uint32),
               **{f"{reg}0": lanes(neg << 15 | ea << 7 | ma & 127, w).astype(np.uint16), f"{reg}1": lanes(eb << 7 | mb & 127, w).astype(np.uint16)})
    return [Job(mul(name, core), s)]


@part
def rounding_carries(r: Report) -> None:
    """Sums within a few units of a power of two, 2**128 among them, where rounding carries into the exponent."""
    n = r.pick(CHUNK, 1024)
    sweep(r, carry_jobs, [(name, c, k, n) for name, c in MULS[4:] for k in range(r.pick(8, 1))])


def pair_jobs(item: tuple[str, str, int, int], rng: np.random.Generator) -> list[Job]:
    """The modes with 64-bit lanes, all pairs of lanes alike: one lane's accumulators cancel to a unit in the last place, the other holds a number that
    raises no flag, so that srFPFlags shows the first one's."""
    name, core, _chunk, n = item
    keys = np.array([k for k in sorted(mac_integer.MODES) if k & 2 and not mac_integer.MODES[k]["sparse"]], np.uint32)
    conf = keys[rng.integers(0, len(keys), n)] | rng.integers(0, 1 << 32, n).astype(np.uint32) & np.uint32(0xFFFFFB00)
    e = rng.integers(60, 180, (n, 2))
    fraction = lambda: np.where(rng.random((n, 2)) < 0.5, rng.integers(1, 128, (n, 2)), rng.choice([1, 2, 64, 127], (n, 2)))
    x = (rng.integers(0, 2, (n, 2)) << 15 | e << 7 | fraction()).astype(np.uint16)
    y = (rng.integers(0, 2, (n, 2)) << 15 | (254 - e + rng.integers(-3, 4, (n, 2))) << 7 | fraction()).astype(np.uint16)
    own = np.maximum((x >> 7 & 255).astype(np.int64) + (y >> 7 & 255) - 129, 1)  # the exponents of the product terms
    a = np.clip(own + rng.integers(-2, 26, (n, 2)), 1, 254) << 23
    a = a | np.where(rng.random((n, 2)) < 0.5, rng.integers(0, 1 << 23, (n, 2)), rng.choice([0, 1, (1 << 23) - 1], (n, 2)))
    b = a + rng.integers(-2, 3, (n, 2))
    calm = rng.integers(0, 2, n)  # the lane of a pair that raises no flag: a large first accumulator, a small second one
    row = np.arange(n)
    a[row, calm], b[row, calm] = np.clip(own[row, calm] + 27, 1, 200) << 23 | 0x400000, 1 << 23
    sa, sb = rng.integers(0, 2, (n, 2)) << 31, (conf[:, None] >> 12 ^ conf[:, None] >> 13 ^ 1).astype(np.int64) & 1
    a, b = a | sa, b | sa ^ sb << 31
    tiled = lambda v, k, t: np.tile(v.astype(t), (1, k // 2))
    reg, w = width(core)
    s = states(n, rng, r0=conf, dm1=tiled(a, 64, np.uint32), dm2=tiled(b, 64, np.uint32), **{f"{reg}0": tiled(x, w, np.uint16), f"{reg}1": tiled(y, w, np.uint16)})
    return [Job(mul(name, core), s)]


@part
def wide_lane_pairs(r: Report) -> None:
    """In the 64-bit lane modes, one lane of a pair cancels and raises its flags while the other raises none."""
    n = r.pick(CHUNK, 1024)
    sweep(r, pair_jobs, [(name, c, k, n) for name, c in MULS for k in range(r.pick(8, 1))])


# --- what the sums are ----------------------------------------------------------------------------------------------------------------------------

def apply(ins: I, **regs: np.ndarray) -> np.ndarray:
    """The state after ``ins`` on the NPU; every flag passes crFPMask, srFPFlags starts at 0."""
    s = blank(1)
    put(s, "crFPMask", 31)
    for reg, v in regs.items():
        put(s, reg, v)
    with Rig() as rig:
        return run(rig, isa.program([ins], pad=False), s)


def fill(v: int, count: int, dtype: type) -> np.ndarray:
    return np.full((1, count), v, dtype)


def lane_result(r: Report, what: str, ins: I, result: int, regs: dict[str, np.ndarray], *, flags: int | None = None, once: int | None = None) -> None:
    """Lane 0 of dm0 and the flags after ``ins``. once: what a sum of the exact terms rounded once gives, to show that the result is another."""
    o = apply(ins, **regs)
    got = int(get(o, "dm0", np.uint32)[0, 0])
    text = ", ".join(f"{k} {int(v[0, 0] if v.ndim > 1 else v[0]):#x}" for k, v in regs.items())
    bad = not done(o)[0] or got != result
    r.count(what, 1, int(bad), [f"{text}: NPU {got:#010x}, expected {result:#010x}"] if bad else [])
    if once is not None:
        r.count(f"{what}, not the sum rounded once", 1, int(got == once), [f"{text}: NPU {got:#010x}, the exact sum rounded once"] if got == once else [])
    if flags is not None:
        f = int(get(o, "srFPFlags")[0])
        r.count(f"{what}: flags", 1, int(f != flags), [f"{text}: NPU flags {f:#x}, expected {flags:#x}"] if f != flags else [])


def acc_regs(a: int, b: int | None = None, conf: int = 0) -> dict[str, np.ndarray]:
    out = {"dm1": fill(a, 64, np.uint32), "r0": np.array([conf], np.uint32)}
    return out | ({"dm2": fill(b, 64, np.uint32)} if b is not None else {})


VADD, VSUB, VNEG = (add(n) for n in ADDS)
ZERO, UNDER = float_sum.ZERO, float_sum.ZERO | float_sum.UNDERFLOW


@part
def not_ieee_sums(r: Report) -> None:
    """vmac.f, vadd.f and vsub.f are not IEEE operations: no sticky bit, the grid of a product comes from its exponent fields, x - y can be 0."""
    mac = I("VMAC_f_vmac_bf_vmul_bf_core_X_X", dst="dm0", acc1="dm1", s1="x0", s2="x0", acc="r0")
    lane_result(r, "vmac.f of 2**-22 (1 + 2**-8) + 2.0 x 2.0", mac, 0x40800000,
                {"dm1": fill(0x34808000, 64, np.uint32), "x0": fill(0x4000, 32, np.uint16), "r0": np.array([MODE], np.uint32)}, flags=0, once=0x40800001)
    lane_result(r, "vadd.f of 0x3FC00001 and 0x3F000001", VADD, 0x40000000, acc_regs(0x3FC00001, 0x3F000001), once=0x40000001)
    lane_result(r, "vsub.f of 1.0 and 2**-24 (1 + 2**-6)", VSUB, 0x3F7FFFFE, acc_regs(0x3F800000, 0x33820000), once=0x3F7FFFFF)
    lane_result(r, "vsub.f of the neighbours below and at 2.0", VSUB, 0, acc_regs(0x3FFFFFFF, 0x40000000), flags=UNDER, once=0xB4000000)
    lane_result(r, "vsub.f of 1.0 and 1.0: a zero that dropped nothing", VSUB, 0, acc_regs(0x3F800000, 0x3F800000), flags=ZERO)


@part
def small_values(r: Report) -> None:
    """Results below 2**-126 are flushed to a signed zero while denormal inputs count with their value; vneg.f is an addition, not a sign flip."""
    lane_result(r, "vadd.f of 2**-127 and 2**-127 (denormals)", VADD, 0x00800000, acc_regs(0x00400000, 0x00400000))
    lane_result(r, "vsub.f of 2**-126 and 2**-127", VSUB, 0, acc_regs(0x00800000, 0x00400000), flags=UNDER)
    lane_result(r, "vsub.f of 2**-127 and 2**-126", VSUB, 0x80000000, acc_regs(0x00400000, 0x00800000), flags=UNDER)
    # (a NaN goes into the sum as the number that its fields spell, 2**128 and more: the sum overflows, and 1 is ored into the infinity)
    for x, result in ((0x3F800000, 0xBF800000), (0x00000001, 0x80000000), (0x80000000, 0x00000000), (0x00000000, 0x00000000), (0x7FC00000, 0xFF800001),
                      (0x7FC01234, 0xFF800001), (0xFFC00000, 0x7F800001)):
        lane_result(r, f"vneg.f of {x:#010x}", VNEG, result, acc_regs(x))


@part
def odd_lanes_of_64_bits(r: Report) -> None:
    """With amode 1 or 3 the shifter of the odd lanes truncates and negates by one's complement: vneg.f of 1.0 is 0xBF800001 there."""
    for amode in (1, 3):
        for x, even, odd, flags in ((0x3F800000, 0xBF800000, 0xBF800001, 0), (0x00000000, 0x00000000, 0x80000000, ZERO | UNDER)):
            o = apply(VNEG, **acc_regs(x, conf=amode << 1))
            got = get(o, "dm0", np.uint32)[0]
            r.arrays(f"vneg.f of {x:#010x} with amode {amode}: even and odd lanes", got[:2], np.array([even, odd], np.uint32), lambda j: f"lane {j}")
            r.equal(f"vneg.f of {x:#010x} with amode {amode}: flags", int(get(o, "srFPFlags")[0]), flags)


def with_mode(core: str, conf: int, x: np.ndarray, y: np.ndarray, name: str = "VMUL", **regs: np.ndarray) -> tuple[np.ndarray, int]:
    """(dm0, srFPFlags) of a multiply under a configuration word on the NPU."""
    reg, _ = width(core)
    o = apply(mul(name, core), r0=np.array([conf], np.uint32), **{f"{reg}0": x, f"{reg}1": y}, **regs)
    return get(o, str(mul(name, core).ops["dst"]), np.uint32)[0].copy(), int(get(o, "srFPFlags")[0])


@part
def lane_negation(r: Report) -> None:
    """Bits 16 and 20 of the configuration word negate the products of the even lanes or of the odd lanes alone."""
    ones = fill(0x3F80, 32, np.uint16)
    for bit, expected in ((16, [0xBF800000, 0x3F800000]), (20, [0x3F800000, 0xBF800000])):
        got, _ = with_mode("X_X", MODE | 1 << bit, ones, ones)
        r.arrays(f"1.0 x 1.0 with bit {bit} set: even and odd lanes", got[:2], np.array(expected, np.uint32), lambda j: f"lane {j}")
        r.arrays(f"bit {bit}: every even and every odd lane alike", got[:32], np.tile(np.array(expected, np.uint32), 16), lambda j: f"lane {j}")


@part
def other_modes_do_not_multiply(r: Report) -> None:
    """Under another mode than the documented one the multiplies take the integer multiplier's sums of the raw bytes: no negation, no bf16."""
    rng = r.rng("raw")
    x, y = (rng.integers(0, 65536, (1, 32)).astype(np.uint16) | 1 for _ in range(2))
    keys = [k for k in sorted(mac_integer.MODES) if k != MODE and not mac_integer.MODES[k]["sparse"]]
    for k in keys[::r.pick(1, 8)]:
        plain, _ = with_mode("X_X", k, x, y)
        other, _ = with_mode("X_X", k | 1 << 11 | 0xFF << 16, x, y)
        negated, _ = with_mode("X_X", k, x, y, "VNEGMUL")
        r.arrays(f"mode {k:#x}: sub mask and sub_mul do nothing", other, plain, lambda j: f"lane {j}")
        r.arrays(f"mode {k:#x}: vnegmul.f is vmul.f", negated, plain, lambda j: f"lane {j}")
    x0 = x.copy()
    x0[0, 0] &= 0xFF80  # (element 0 without fraction bits)
    _, flags = with_mode("X_X", keys[0], x0, y)
    r.equal("an element whose fraction bits are 0: the lane underflows", flags & float_sum.UNDERFLOW, float_sum.UNDERFLOW)


@part
def exponents_without_products(r: Report) -> None:
    """A configuration word that gives no product still aligns the accumulator to the exponents of the operands' elements."""
    none = next(k for k in range(0, 256, 2) if k not in mac_integer.MODES and k != MODE and not k & 2)
    big, small = fill(0x6001, 32, np.uint16), fill(0x3F81, 32, np.uint16)
    for what, v, expected in (("large exponents round the accumulator away", big, 0), ("small exponents leave it", small, 0x3F800001)):
        o = apply(mul("VMAC"), r0=np.array([none], np.uint32), dm1=fill(0x3F800001, 64, np.uint32), x0=v, x1=v)
        r.equal(f"1 + 2**-23 and no product: {what}", int(get(o, "dm0", np.uint32)[0, 0]), expected)


# --- when results and flags pass between instructions ------------------------------------------------------------------------------------------------

VECTORS = {"s1": "x0", "s2": "x1", "acc": "r0"}
WRITERS = {
    "vmul.f": I("VMUL_f_vmul_bf_vmul_bf_core_X_X", dst="dm0", **VECTORS),
    "vmac.f": I("VMAC_f_vmac_bf_vmul_bf_core_X_X", dst="dm0", acc1="dm2", **VECTORS),
    "vadd.f": I("VADD_f_vmac_cm2_add_reg", dst="dm0", acc1="dm2", acc2="dm2", acc="r0"),
    "vneg.f": I("VNEG_f", dst="dm0", acc1="dm2", acc="r0"),
    "vmul": I("VMUL_vmul_cm_core_X_X", dst="dm0", **VECTORS),
}
READERS = {
    "vmac.f": I("VMAC_f_vmac_bf_vmul_bf_core_X_X", dst="dm1", acc1="dm0", **VECTORS),
    "vadd.f": I("VADD_f_vmac_cm2_add_reg", dst="dm1", acc1="dm0", acc2="dm2", acc="r0"),
    "vneg.f": I("VNEG_f", dst="dm1", acc1="dm0", acc="r0"),
}


def apart(a: I, b: I, cycles: int) -> bytes:
    """a, and b issued that many cycles after it."""
    return isa.program([a, *([cycles - 1] if cycles > 1 else []), b], pad=False)


def distance(writer: I, role: str, reader: I, reading: str) -> int:
    """The documented cycles from which a reader sees a writer's result."""
    w, net = isa.cycles(writer.name, writer.ops)[role]
    c, other = isa.cycles(reader.name, reader.ops)[reading]
    assert w is not None and c is not None
    return w - c + 1 - bool(net and net == other)


def timed() -> tuple[np.ndarray, np.ndarray]:
    """(states for the accumulator distances, states whose products are 0, which raise the zero flag)."""
    s = blank(16)
    for reg in ("x0", "x1"):
        put(s, reg, np.full((16, 32), 0x3F81, np.uint16))
    put(s, "r0", MODE)
    put(s, "crFPMask", 31)
    put(s, "dm0", np.full((16, 64), 0x42000000, np.uint32))
    zeros = s.copy()
    put(s, "dm2", np.full((16, 64), 0x40000000, np.uint32))
    put(zeros, "x0", np.zeros((16, 32), np.uint16))
    return s, zeros


@part
def accumulator_distances(r: Report) -> None:
    """A floating-point result reaches the accumulator input of a floating-point add or MAC 3 cycles later: no bypass, unlike vmul (2)."""
    s, _ = timed()
    with Rig() as rig:
        for w, a in WRITERS.items():
            for name, b in READERS.items():
                d = distance(a, "dst", b, "acc1")
                old, new = (get(machine.run(b, x), "dm1", np.uint32) for x in (s, machine.run(a, s)))
                assert not np.array_equal(old, new), (w, name)
                got = np.array([get(run(rig, apart(a, b, k), s), "dm1", np.uint32)[0] for k in range(1, 9)])
                expected = np.array([new[0] if k >= d else old[0] for k in range(1, 9)])
                r.arrays(f"{w} -> {name}: {d} cycles", got, expected, lambda j: f"{j + 1} cycles apart")


@part
def flag_cycles(r: Report) -> None:
    """A floating-point instruction writes srFPFlags and reads crFPMask in its cycle 7, vadd.f and vneg.f as vmac.f."""
    _, zeros = timed()
    put(zeros, "r2", 0)
    mask = isa.cycles(WRITERS["vmac.f"].name, WRITERS["vmac.f"].ops)["use crFPMask"][0]
    flags = isa.cycles(WRITERS["vmac.f"].name, WRITERS["vmac.f"].ops)["def srFPFlags"][0]
    r.equal("the documented cycles of srFPFlags and crFPMask", (flags, mask), (7, 7))
    with Rig() as rig:
        for w, a in list(WRITERS.items())[:-1]:
            cycles = isa.cycles(a.name, a.ops)
            written, used = cycles["def srFPFlags"][0], cycles["use crFPMask"][0]
            assert written is not None and used is not None
            seen_from = written  # (a mov reads in its cycle 1)
            applies_to = used - 2  # (a mov's write counts for reads from the next cycle on)
            seen = np.array([get(run(rig, apart(a, I(MOV, dst="r1", src="srFPFlags"), k), zeros), "r1")[0] != 0 for k in range(1, 12)])
            r.arrays(f"{w}: a mov reads the flags from {seen_from} cycles later on", seen, np.arange(1, 12) >= seen_from, lambda j: f"{j + 1} cycles apart")
            kept = np.array([get(run(rig, apart(a, I(MOV, dst="crFPMask", src="r2"), k), zeros), "srFPFlags")[0] != 0 for k in range(1, 12)])
            r.arrays(f"{w}: a write of crFPMask applies up to {applies_to} cycles later", kept, np.arange(1, 12) > applies_to,
                     lambda j: f"{j + 1} cycles apart")


@part
def operand_distances(r: Report) -> None:
    """vmac.f reads its vectors and its configuration word in cycle 1: a move to them counts from its documented distance on."""
    s, _ = timed()
    ins = WRITERS["vmac.f"]
    moves = {"s1": I("VMOV_alu_mv_mv_x", dst="x0", src="x2"), "acc": I(MOV, dst="r0", src="r9")}
    put(s, "x2", np.full((16, 32), 0x4001, np.uint16))
    put(s, "r9", MODE | 1 << 11)
    with Rig() as rig:
        for role, mv in moves.items():
            d = distance(mv, "dst", ins, role)
            old, new = (get(machine.run(ins, x), "dm0", np.uint32) for x in (s, machine.run(mv, s)))
            assert not np.array_equal(old, new), role
            got = np.array([get(run(rig, apart(mv, ins, k), s), "dm0", np.uint32)[0] for k in range(1, 6)])
            expected = np.array([new[0] if k >= d else old[0] for k in range(1, 6)])
            r.arrays(f"a move to {role} counts from {d} cycles before on", got, expected, lambda j: f"{j + 1} cycles apart")
