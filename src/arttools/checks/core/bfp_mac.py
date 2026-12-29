"""The floating-point MACs on block floating point operands: vmul.f, vnegmul.f, vmac.f, vmsc.f, vaddmac.f and vaddmsc.f with ex, ey, qex and qey.

The multiplier is the integer one (modes, matrix shapes, signs, compressed operands) on the int8 mantissas; a lane's sum is read as a signed number
of 19 bits and goes into the fp32 adder of the bf16 instructions as one term at the scale 2**(ex + ey - 266), ex and ey the exponent bytes that the
lane reads."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import blank, done, get, put, randomize
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import mac_bfp, mac_integer, machine
from ..fuzz import FP32, fuzz
from ..report import Report, part
from ..sweep import Job, sweep

DEFS = [n for d in (mac_bfp.MUL, mac_bfp.MAC, mac_bfp.ADDMAC) for names in d.values() for n in names]
OPERANDS = {"EX_EX": ("ex0", "ex2"), "EX_EY": ("ex0", "ey1"), "EX_QEY": ("ex0", "qey1"), "EY_QEX": ("ey1", "qex0")}
KEYS = sorted(mac_integer.MODES)
PACKED = sorted(k for k, m in mac_integer.MODES.items() if m["sparse"])
MUL_EX_EX = "VMUL_f_vmul_bfp_vmul_bfp_core_EX_EX"
MUL_EX_EY = "VMUL_f_vmul_bfp_vmul_bfp_core_EX_EY"
MUL_EY_QEX = "VMUL_f_vmul_bfp_vmul_bfp_core_EY_QEX"
MAC_EX_EX = "VMAC_f_vmac_bfp_vmul_bfp_core_EX_EX"


def word(amode: int, bmode: int, variant: int) -> int:
    return amode << 1 | bmode << 3 | variant << 5


def name_of(key: int) -> str:
    return f"{key >> 1 & 3},{key >> 3 & 3},{key >> 5 & 7}"


def form_of(name: str) -> str:
    return "_".join(name.split("_")[-2:])


def instruction(name: str) -> I:
    s1, s2 = OPERANDS[form_of(name)]
    ops = {"dst": "dm0", "s1": s1, "s2": s2, "acc": "r1"}
    if name.startswith(("VMAC", "VMSC")):
        ops["acc1"] = "dm1"
    if name.startswith("VADD"):
        ops |= {"acc1": "dm0", "acc2": "dm2"}
    return I(name, **ops)


def registers(kind: str, reg: str) -> list[str]:
    """The exponent (kind "e") or mantissa ("x") registers of an operand."""
    n = int(reg.lstrip("qexy"))
    return [f"{kind}{2 * n}", f"{kind}{2 * n + 1}"] if reg.startswith(("ey", "qey")) else [f"{kind}{n}"]


def floats(rng: np.random.Generator, shape: tuple[int, ...], exp: np.ndarray) -> np.ndarray:
    frac = rng.integers(0, 1 << 23, shape) & -(1 << rng.integers(0, 23, shape))
    return (rng.integers(0, 2, shape) << 31 | np.clip(exp, 0, 255) << 23 | frac).astype(np.uint32)


def states(n: int, rng: np.random.Generator) -> np.ndarray:
    """Random mantissas and masks, exponents near 127, fp32 accumulators near the products, all flags enabled."""
    s = blank(n)
    for k in range(6):
        put(s, f"x{k}", rng.integers(0, 256, (n, 64), np.uint8))
        put(s, f"e{k}", rng.integers(120, 136, (n, 8), np.uint8))
    for q in range(4):
        put(s, f"q{q}", rng.integers(0, 256, (n, 16), np.uint8) & rng.integers(0, 256, (n, 16), np.uint8))
    for a in ("dm1", "dm2", "dm0"):
        put(s, a, floats(rng, (n, 64), rng.integers(100, 160, (n, 64))))
    put(s, "crFPMask", np.full(n, 31))
    return s


# --- whole states against the simulator -------------------------------------------------------------------------------------------------------------

def mode_jobs(name: str, rng: np.random.Generator) -> list[Job]:
    s = states(128 * 16, rng)
    put(s, "r1", (rng.integers(0, 1 << 32, len(s)) & ~0xFE | np.repeat(np.arange(128) << 1, 16)).astype(np.uint32))
    return [Job(instruction(name), s)]


@part
def every_mode_field(r: Report) -> None:
    """All 24 block floating point MACs under all 128 values of the mode field, with random operands and other bits."""
    sweep(r, mode_jobs, DEFS[::r.pick(1, 5)], group=2)


def exponent_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    """In the 8 x 8 x 8 mode lane 8i + j takes exponent i of x and j of y: 1024 tests hold all pairs."""
    name, conf = item
    xs, ys = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    ex = (8 * xs.reshape(-1, 1) + np.arange(8)).astype(np.uint8)
    ey = (8 * ys.reshape(-1, 1) + np.arange(8)).astype(np.uint8)
    s = states(1024, rng)
    put(s, "e0", ex)
    put(s, "e2", ey)
    put(s, "r1", np.full(1024, conf, np.uint32) | rng.integers(0, 2, 1024).astype(np.uint32))
    exp = np.repeat(ex.astype(np.int64), 8, 1) + np.tile(ey.astype(np.int64), (1, 8)) - 127 + rng.integers(-30, 31, (1024, 64))
    for a in ("dm0", "dm1", "dm2"):  # (every second test has accumulators near its products)
        v = get(s, a, np.uint32).copy()
        v[::2] = floats(rng, (512, 64), exp[::2])
        put(s, a, v)
    return [Job(instruction(name), s)]


@part
def every_exponent_pair(r: Report) -> None:
    """All 2**16 pairs of exponent bytes, 255 included, in 32-bit and 64-bit lanes."""
    sweep(r, exponent_jobs, [(n, c) for n in DEFS if n.endswith("EX_EX") for c in (0x30C, 0x30A)][::r.pick(1, 5)])


def mantissa_jobs(item: tuple[str, int, int], rng: np.random.Generator) -> list[Job]:
    """("pairs", signedness, half): one product per lane. ("sums", signedness, conf): sums of 8 products around the limits of 19 bits."""
    what, sign, at = item
    ins = instruction(MUL_EX_EX)
    if what == "pairs":
        a, b = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
        a, b = a.reshape(-1, 64), b.reshape(-1, 64)  # [1024, 64]
        n = 512
        s = states(n * 8, rng)
        x, y = np.zeros((n * 8, 64), np.uint8), np.zeros((n * 8, 64), np.uint8)
        for i in range(8):  # (test 8t + i: x block i holds one value at element i, y block j the values of b at element i)
            x[i::8, 8 * i + i] = a[at * n:(at + 1) * n, 8 * i]
            y[i::8, i::8] = b[at * n:(at + 1) * n, 8 * i:8 * i + 8]
        put(s, "x0", x)
        put(s, "x2", y)
        put(s, "r1", np.full(n * 8, 0x0C | sign << 8, np.uint32))
    else:
        n = 4096
        s = states(n, rng)
        base = rng.choice([255, 254, 181, 128, 127], (n, 1))
        put(s, "x0", np.clip(base + rng.integers(-2, 3, (n, 64)), 0, 255).astype(np.uint8))
        put(s, "x2", np.clip(rng.choice([255, 181, 129, 128, 127], (n, 1)) + rng.integers(-2, 3, (n, 64)), 0, 255).astype(np.uint8))
        put(s, "r1", np.full(n, at | sign << 8, np.uint32))
    return [Job(ins, s)]


@part
def every_mantissa_pair(r: Report) -> None:
    """All 2**16 pairs of mantissas under the four sign settings in the 8 x 8 x 8 mode, and lane sums at the limits of 19 bits."""
    items = [("pairs", sign, half) for sign in range(4) for half in r.pick((0, 1), (1,))]
    sweep(r, mantissa_jobs, items + [("sums", sign, c) for sign in range(4) for c in r.pick((0x0C, 0x0A, 0x02, 0xCC), (0x0C,))])


def align_jobs(item: tuple[str, int, int], rng: np.random.Generator) -> list[Job]:
    name, conf, reps = item
    dist = np.arange(-60, 61)
    n = len(dist) * reps
    s = states(n, rng)
    for reg in OPERANDS[form_of(name)]:
        for e in registers("e", reg):
            put(s, e, np.full((n, 8), 127, np.uint8))
    put(s, "r1", (conf | rng.integers(0, 16, n) << 10).astype(np.uint32))  # (shift16, negate and the two sub bits)
    d = np.repeat(dist, reps)[:, None]
    for a in ("dm0", "dm1", "dm2"):
        v = floats(rng, (n, 64), 115 + d + rng.integers(-2, 3, (n, 64)))
        edge = rng.choice(np.array([0, 1, 2, 3, 0x7FFFFF, 0x7FFFFE, 0x400000, 0x400001, 0x3FFFFF], np.uint32), (n, 64))
        put(s, a, np.where(rng.random((n, 64)) < 0.5, v & 0xFF800000 | edge, v).astype(np.uint32))
    return [Job(instruction(name), s)]


@part
def alignment_distances(r: Report) -> None:
    """Every distance of -60 to 60 between the exponents of an accumulator and of the product, with fractions that decide the rounding."""
    names = [n for n in DEFS if not n.startswith(("VMUL", "VNEG"))]
    sweep(r, align_jobs, [(n, c, r.pick(32, 4)) for n in names[::r.pick(1, 3)] for c in (0x30C, 0x30A, 0x3CC)], group=3)


def mask_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    """Group g of test t takes the mask nibble (t + g) % 16, or nibble t % 16 in all groups."""
    name, key = item
    n = 16 * 64
    s = states(n, rng)
    nib = (np.arange(n)[:, None] + np.where(np.arange(n)[:, None] % 32 < 16, np.arange(32)[None], 0)) % 16
    for q in range(4):
        v = np.roll(nib, q * 5, 1)
        put(s, f"q{q}", (v[:, ::2] | v[:, 1::2] << 4).astype(np.uint8))
    put(s, "r1", (rng.integers(0, 1 << 32, n) & ~0xFE | key).astype(np.uint32))
    return [Job(instruction(name), s)]


@part
def every_group_mask(r: Report) -> None:
    """All 16 element masks of a group of 4 in every group of the compressed operands, in every compressed mode."""
    names = [n for n in DEFS if n.endswith(("QEX", "QEY"))]
    sweep(r, mask_jobs, [(n, k) for n in names for k in PACKED][::r.pick(1, 7)], group=4)


def products_of(i: I, s: np.ndarray) -> np.ndarray:
    """int64 [n, 64]: the lanes of the instruction's products alone, as the simulator has them (fp32 bits)."""
    form = mac_bfp.FORMS.index(form_of(i.name))
    twin = mac_bfp.MUL["VNEGMUL" if i.name.split("_")[0] in mac_bfp.NEGATED else "VMUL"][form]
    ops = {k: i.ops[k] for k in ("s1", "s2", "acc")}
    return get(machine.run(I(twin, dst="dm4", **ops), s), "dm4", np.uint32).astype(np.int64)


def cancel_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    name, n = item
    i = instruction(name)
    lane = np.arange(64)
    s = states(n, rng)
    for k in range(6):  # (mostly few and small mantissas: a product that vanishes or leaves a remainder in the alignment)
        v = rng.integers(0, 256, (n, 64)) * (rng.random((n, 64)) < rng.choice([0.05, 0.3, 1], (n, 1)))
        v = np.where(rng.random((n, 1)) < 0.3, rng.integers(-2, 3, (n, 64)), v)
        put(s, f"x{k}", v.astype(np.uint8))
    conf = rng.choice(np.array(KEYS), n) | rng.integers(0, 4, n) << 8 | rng.integers(0, 2, n) << 11
    conf |= np.where(rng.random(n) < 0.3, rng.integers(0, 4, n) << 12, 0)
    put(s, "r1", conf.astype(np.uint32))
    here = lane // 2 == rng.integers(0, 32, (n, 1))  # (one pair of lanes has accumulators)
    only = here & (rng.random((n, 1)) < 0.3) | here & (lane % 2 == rng.integers(0, 2, (n, 1)))

    def flip(b: int) -> np.ndarray:
        return (conf >> b & 1)[:, None] << 31

    def near(v: np.ndarray) -> np.ndarray:
        return v + rng.integers(-3, 4, v.shape) * (rng.random(v.shape) < 0.6)

    p = products_of(i, s)
    if not name.startswith("VADD"):
        first = near(p ^ 1 << 31)
    else:
        far = floats(rng, (n, 64), (p >> 23 & 255) + rng.integers(-4, 26, (n, 64))).astype(np.int64)
        first = np.where(rng.random((n, 64)) < 0.8, far, near(p ^ 1 << 31))
    put(s, str(i.ops["acc1"]), ((first ^ flip(12)) * only & 0xFFFFFFFF).astype(np.uint32))
    if name.startswith("VADD"):
        twin = mac_bfp.MAC["VMSC" if name.startswith("VADDMSC") else "VMAC"][mac_bfp.FORMS.index(form_of(name))]
        ops = {k: v for k, v in i.ops.items() if k not in ("dst", "acc2")}
        both = get(machine.run(I(twin, dst="dm4", **ops), s), "dm4", np.uint32).astype(np.int64)
        put(s, str(i.ops["acc2"]), ((near(both ^ 1 << 31) ^ flip(13)) * only & 0xFFFFFFFF).astype(np.uint32))
    return [Job(i, s)]


@part
def cancellations(r: Report) -> None:
    """Accumulators that cancel the product to 0 or to a few units, one pair of lanes at a time, in every mode: which lost bits make an underflow."""
    names = [n for n in DEFS if not n.startswith(("VMUL", "VNEG"))]
    sweep(r, cancel_jobs, [(n, r.pick(8192, 1024)) for n in names[::r.pick(1, 3)]])


def random_operands(name: str, rng: np.random.Generator) -> I:
    """Random registers, in 3 of 10 cases with the two vector operands on the same registers."""
    form = name.split("_")[-2:]
    count = {"EX": 12, "EY": 6, "QEX": 4, "QEY": 2}
    s1, s2 = (int(rng.integers(0, count[f])) for f in form)
    if rng.random() < 0.3:
        k = int(rng.integers(0, 4))
        s1, s2 = (k // (2 if f.endswith("Y") else 1) for f in form)
    ops = {"dst": f"dm{rng.integers(0, 5)}", "s1": f"{form[0].lower()}{s1}", "s2": f"{form[1].lower()}{s2}", "acc": f"r{rng.integers(0, 32)}"}
    if name.startswith(("VMAC", "VMSC")):
        ops["acc1"] = f"dm{rng.integers(0, 5)}"
    if name.startswith("VADD"):
        ops |= {"acc1": ops["dst"], "acc2": f"dm{rng.integers(0, 5)}"}
    return I(name, **ops)


def limit_operands(i: I, s: np.ndarray, rng: np.random.Generator) -> None:
    """Mantissas at the ends of their ranges, few or tiny; exponent sums where results leave the fp32 range and at 0 and 510; thin masks."""
    n = len(s)
    for k in range(12):
        ends = rng.choice([0, 1, 127, 128, 129, 254, 255], (n, 1))
        few = rng.integers(0, 256, (n, 64)) * (rng.random((n, 64)) < 0.08)
        choices = [np.broadcast_to(ends, (n, 64)), np.clip(ends + rng.integers(-1, 2, (n, 64)), 0, 255), few, rng.choice([128, 127, 0], (n, 64)),
                   rng.integers(-3, 4, (n, 64)) & 255, rng.integers(0, 256, (n, 64))]
        put(s, f"x{k}", np.choose(np.minimum(rng.integers(0, 8, (n, 1)), 5), choices).astype(np.uint8))
        put(s, f"e{k}", np.zeros((n, 8), np.uint8))
    ranges = ((100, 160), (360, 410), (0, 12), (500, 511), (0, 511))
    goal = np.choose(rng.choice(5, n, p=[0.35, 0.25, 0.1, 0.1, 0.2]), [rng.integers(*x, n) for x in ranges])
    low, high = np.maximum(0, goal - 255), np.minimum(255, goal)
    first = low + rng.integers(0, 256, n) % (high - low + 1)
    spread = rng.choice([0, 1, 3], (n, 1))
    for reg, e in ((str(i.ops["s2"]), goal - first), (str(i.ops["s1"]), first)):
        for x in registers("e", reg):
            put(s, x, np.clip(e[:, None] + rng.integers(-3, 4, (n, 8)) * spread // 3, 0, 255).astype(np.uint8))
    for q in range(4):
        v = rng.integers(0, 256, (n, 16)) & rng.integers(0, 256, (n, 16))
        put(s, f"q{q}", np.where(rng.random((n, 1)) < 0.6, v & rng.choice([0x33, 0x55, 0x99, 0x11, 0xFF], (n, 16)), v).astype(np.uint8))


def near_values(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """int64 fp32 bits beside the fp32 bits p: -p, a few units from it, p, exponents up to 28 away; in some tests special values."""
    k = rng.integers(0, 8, p.shape)
    turned = p ^ 1 << 31
    some = floats(rng, p.shape, (p >> 23 & 255) + rng.integers(-28, 29, p.shape)).astype(np.int64)
    edge = some & 0xFF800000 | rng.choice([0, 1, 0x7FFFFF, 0x400000, 0x3FFFFF, 0x400001], p.shape)
    v = np.select([k == 0, k == 1, k == 2, k == 3], [turned, turned + rng.integers(-3, 4, p.shape) & 0xFFFFFFFF, p, edge], some)
    return np.where((k >= 6) & (rng.random((len(p), 1)) < 0.3), rng.choice(FP32, p.shape).astype(np.int64), v)


def corner_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    name, cases = item
    n = 160
    sparse = name.endswith(("QEX", "QEY"))
    keys = np.array([k for k, m in mac_integer.MODES.items() if sparse or not m["sparse"]] + [0x06, 0x0E, 0x1C])
    used = [0x0C, 0xCC] + [0xA8, 0xAC, 0xEC] * sparse
    jobs = []
    for _ in range(cases):
        i = random_operands(name, rng)
        s = fuzz(blank(n), rng)
        limit_operands(i, s, rng)
        conf = rng.integers(0, 1 << 32, n) & ~0xFE
        conf = np.where(rng.random(n) < 0.4, conf & 0x3B01, conf)
        conf = np.where(rng.random(n) < 0.6, conf & ~1, conf) | np.where(rng.random(n) < 0.3, rng.choice(used, n), rng.choice(keys, n))
        put(s, str(i.ops["acc"]), conf.astype(np.uint32))
        put(s, "crFPMask", np.where(rng.random(n) < 0.7, 31, rng.integers(0, 32, n)))
        put(s, "srFPFlags", np.where(rng.random(n) < 0.8, 0, rng.integers(0, 32, n)))
        if "acc1" in i.ops:
            p = products_of(i, s)
            first = near_values(p, rng)
            put(s, str(i.ops["acc1"]), (first ^ (conf >> 12 & 1)[:, None] << 31).astype(np.uint32))
            if i.ops.get("acc2", i.ops["acc1"]) != i.ops["acc1"]:
                other = near_values(np.where(rng.random((n, 1)) < 0.5, first, p), rng)
                put(s, str(i.ops["acc2"]), (other ^ (conf >> 13 & 1)[:, None] << 31).astype(np.uint32))
        jobs.append(Job(i, s))
    return jobs


@part
def limits_together(r: Report) -> None:
    """Mantissas, exponents, masks and accumulators at their limits together, on random registers with operands that share them."""
    sweep(r, corner_jobs, [(n, r.pick(32, 2)) for n in DEFS])


# --- what single inputs do --------------------------------------------------------------------------------------------------------------------------

def npu(ins: I | list, s: np.ndarray) -> np.ndarray:
    with Rig() as rig:
        return run(rig, isa.program([ins] if isinstance(ins, I) else ins, pad=False), s)


def exponent_places(key: int) -> tuple[np.ndarray, np.ndarray]:
    """The exponent byte of x and of y that each fp32 lane reads under the mode field."""
    lane = np.arange(64)
    a, b, v = key >> 1 & 3, key >> 3 & 3, key >> 5
    if a == 2 and v == 0 and b < 3:  # 8x8x8T
        return lane // 8, lane % 8
    if a == 2 and v == 6 and b < 3:  # 4x8x16T
        return lane // 16, lane % 16
    if v == 5 and (a, b) in ((2, 0), (0, 1), (2, 1), (2, 2)):  # compressed 8x16x8T
        return 2 * (lane // 8), lane % 8
    return 2 * (lane // 16), lane % 16


@part
def exponent_byte_per_lane(r: Report) -> None:
    """Which exponent byte of x and of y a lane reads depends on the mode field alone: an exponent of 255 moved over the bytes marks its lanes."""
    for name in (MUL_EX_EY, MUL_EY_QEX):
        ins = instruction(name)
        sizes = [8 * len(registers("e", reg)) for reg in OPERANDS[form_of(name)]]  # exponent bytes of x and y
        cases = [(k << 1, side, p) for k in range(0, 128, r.pick(1, 5)) for side in (0, 1) for p in range(sizes[side])]
        n = len(cases)
        s = blank(n)
        rng = r.rng(name)
        for k in range(6):
            put(s, f"x{k}", np.ones((n, 64), np.uint8))
        for q in range(4):
            put(s, f"q{q}", np.full((n, 16), 0x11, np.uint8))
        for side, reg in enumerate(OPERANDS[form_of(name)]):
            e = np.full((n, sizes[side]), 127, np.uint8)
            for t, (_, at, p) in enumerate(cases):
                if at == side:
                    e[t, p] = 255
            for j, x in enumerate(registers("e", reg)):
                put(s, x, e[:, 8 * j:8 * j + 8])
        put(s, "r1", (np.array([c[0] for c in cases]) | rng.integers(0, 1 << 24, n) << 8 | rng.integers(0, 2, n)).astype(np.uint32))
        put(s, "crFPMask", np.full(n, 31))
        got = (get(npu(ins, s), "dm0", np.uint32) & 0x7FFFFFFF) > 0x7F800000
        expected = np.stack([exponent_places(key)[side] == p for key, side, p in cases])
        r.arrays(f"{name.split('core_')[1]}: the NaN lanes", got, expected, lambda j, c=cases, g=got:
                 f"mode {name_of(c[j][0])}, 255 in {'xy'[c[j][1]]} byte {c[j][2]}: NaN in lanes {np.flatnonzero(g[j])[:8].tolist()}")


@part
def exponent_255_is_nan(r: Report) -> None:
    """An exponent byte of 255 gives NaN with the invalid flag, also against a zero block or with zero mantissas; no byte alone gives infinity."""
    for conf in (0x30C, 0x3CC):
        n = 2 * 512  # (operand whose bytes are all 0xFF, or exponent byte e with zero mantissas)
        s = blank(n)
        ex, ey = np.zeros((n, 8), np.uint8), np.zeros((n, 8), np.uint8)
        x, y = np.zeros((n, 64), np.uint8), np.zeros((n, 64), np.uint8)
        e = np.tile(np.arange(256), 2)
        ex[:256], ey[256:512] = 255, 255
        x[:256], y[256:512] = 255, 255
        ex[512:768], ey[768:] = e[:256, None], e[:256, None]
        put(s, "e0", ex)
        put(s, "e2", ey)
        put(s, "x0", x)
        put(s, "x2", y)
        put(s, "r1", np.full(n, conf, np.uint32))
        put(s, "crFPMask", np.full(n, 31))
        o = npu(instruction(MUL_EX_EX), s)
        rows = np.r_[np.ones(512, bool), np.tile(np.arange(256) == 255, 2)]  # (the tests whose operand has a byte 255)
        side = np.r_[np.zeros(256, int), np.ones(256, int), np.zeros(256, int), np.ones(256, int)]  # (which operand)
        xi, yi = exponent_places(conf & 0xFE)
        held = np.stack([xi < 8, yi < 8])  # (an ex operand holds 8 of the 16 exponent places; the others read as 0)
        nan = rows[:, None] & held[side]
        what = ["0xFF in all of x", "0xFF in all of y", "zero mantissas, x exponent", "zero mantissas, y exponent"]
        r.arrays(f"results under {conf:#x}", get(o, "dm0", np.uint32), np.where(nan, 0x7F800001, 0).astype(np.uint32),
                 lambda j, w=what: f"{w[j // 256]} {j % 256}")
        r.arrays(f"srFPFlags under {conf:#x}", get(o, "srFPFlags"), (4 * nan.any(1) | 1 * (~nan).any(1)).astype(np.uint32),
                 lambda j, w=what: f"{w[j // 256]} {j % 256}")


@part
def bmode_in_ex_times_ex(r: Report) -> None:
    """In the modes 2,b,0 and 2,b,6 of ex x ex, bmode 0, 1 and 2 give the same results and 3 has no products; in 2,b,1 only bmode 3 has them."""
    n = r.pick(512, 64)
    s = states(n, r.rng("bmode"))
    for variant in (0, 6, 1):
        out = []
        for b in range(4):
            t = s.copy()
            put(t, "r1", np.full(n, 0x300 | word(2, b, variant), np.uint32))
            out.append(get(npu(instruction(MUL_EX_EX), t), "dm0", np.uint32))
        if variant == 1:
            for b in range(3):
                r.arrays(f"2,{b},1 has no products", out[b], np.zeros_like(out[b]))
            r.equal("2,3,1 has products", bool((out[3] != 0).any(1).all()), True)
        else:
            for b in (1, 2):
                r.arrays(f"2,{b},{variant} equals 2,0,{variant}", out[b], out[0])
            r.arrays(f"2,3,{variant} has no products", out[3], np.zeros_like(out[3]))
            r.equal(f"2,0,{variant} has products", bool((out[0] != 0).any(1).all()), True)


@part
def zero_sum_still_aligns(r: Report) -> None:
    """A lane whose sum is 0 aligns the accumulator with the exponent ex + ey: large exponents round bits off it; vconv.bfp16 writes exponent 0."""
    acc = np.array([0x3F800001, 0x3FFFFFFF, 0x447FFFFF, 0xC0490FDB], np.uint32)
    exps = [0, 127, 133, 140, 150, 254]
    n = len(acc) * len(exps)
    s = blank(n)
    e = np.repeat(np.array(exps, np.uint8), len(acc))[:, None]
    put(s, "e0", np.tile(e, (1, 8)))
    put(s, "e2", np.tile(e, (1, 8)))
    put(s, "dm1", np.tile(acc, len(exps))[:, None].repeat(64, 1))
    put(s, "r1", np.full(n, 0x30C, np.uint32))
    put(s, "crFPMask", np.full(n, 31))
    got = get(npu(instruction(MAC_EX_EX), s), "dm0", np.uint32)[:, 0]
    kept = {0: acc.tolist(), 127: acc.tolist(), 254: [0] * len(acc)}
    for k, x in enumerate(exps):
        v = got[k * len(acc):(k + 1) * len(acc)]
        if x in kept:
            r.arrays(f"accumulator plus a zero block of exponents {x}", v, np.array(kept[x], np.uint32), lambda j: f"accumulator {int(acc[j]):#010x}")
        else:
            r.count(f"exponents {x} round bits off the accumulator", len(acc), int((v == acc).sum()),
                    [f"accumulator {int(a):#010x} came through unchanged" for a in acc[v == acc]])
    z = blank(16)
    put(z, "x0", np.full((16, 64), 0xFF, np.uint8))
    put(z, "e0", np.full((16, 8), 0xFF, np.uint8))
    o = npu(I("VCONV_bfp16ebs8_fp32", dst="ex0", src="dm0"), z)
    r.arrays("the exponents vconv.bfp16 writes for a block of zeros", get(o, "e0", np.uint8), np.zeros((16, 8), np.uint8))


@part
def lane_sum_of_19_bits(r: Report) -> None:
    """A lane's sum is read as a signed number of 19 bits: unsigned mantissas wrap, and a sum of 2**18, read as -2**18, makes vmul.f return -0."""
    xs = np.array([[255] * 8, [255] * 4 + [7] * 4, [255] * 4 + [7] * 3 + [6]], np.uint8)
    ys = np.array([[255] * 8, [255] * 4 + [73] * 4, [255] * 4 + [73] * 4], np.uint8)
    n = len(xs)
    s = blank(n)
    put(s, "x0", np.tile(xs, (1, 8)))  # (lane 8i + j is the sum over k of x[8i + k] y[8j + k]: y is transposed)
    put(s, "x2", np.tile(ys, (1, 8)))
    put(s, "e0", np.full((n, 8), 133, np.uint8))
    put(s, "e2", np.full((n, 8), 133, np.uint8))
    put(s, "r1", np.full(n, 0x0C, np.uint32))
    put(s, "crFPMask", np.full(n, 31))
    got = get(npu(instruction(MUL_EX_EX), s), "dm0", np.float32)
    sums = [int((x.astype(int) * y).sum()) for x, y in zip(xs, ys, strict=True)]
    r.equal("the true sums", sums, [520200, 1 << 18, (1 << 18) - 73])
    expected = np.array([-4088.0, -0.0, (1 << 18) - 73], np.float32)[:, None].repeat(64, 1)
    r.arrays("vmul.f of them", got.view(np.uint32), expected.view(np.uint32), lambda j: f"sum {sums[j]}")


@part
def lanes_of_64_bits_read_16_bit_elements(r: Report) -> None:
    """No mode of 64-bit lanes reads mantissas as block floating point: it takes two mantissa bytes of x as one element, the second weighing 256."""
    keys = [k for k in KEYS if k >> 1 & 3 == 1][::r.pick(1, 4)]
    wrong = []
    for key in keys:
        s = blank(2)  # test 0: byte 0 of x is 1; test 1: byte 1; byte 0 of y is 1 in both
        x, y = np.zeros((2, 64), np.uint8), np.zeros((2, 64), np.uint8)
        x[0, 0], x[1, 1], y[:, 0] = 1, 1, 1
        put(s, "x0", x)
        put(s, "x2", y)
        for q in range(4):
            put(s, f"q{q}", np.full((2, 16), 0x11, np.uint8))
        for e in range(6):
            put(s, f"e{e}", np.full((2, 8), 133, np.uint8))
        put(s, "r1", np.full(2, key, np.uint32))
        put(s, "crFPMask", np.full(2, 31))
        v = get(npu(instruction("VMUL_f_vmul_bfp_vmul_bfp_core_" + ("EX_QEY" if key in PACKED else "EX_EY")), s), "dm0", np.float32)[:, 0]
        if not v[0] or v[1] != 256 * v[0]:
            wrong.append(f"mode {name_of(key)}: lane 0 is {v[0]} for byte 0 of x and {v[1]} for byte 1")
    r.count("x bytes 0 and 1 are the low and high half of one element", len(keys), len(wrong), wrong)


@part
def sub_bits_without_accumulator(r: Report) -> None:
    """The bits sub_acc1 and sub_acc2 change vmul.f in 64-bit lanes, not in 32-bit lanes: the absent accumulator is a +0, its complement -1."""
    n = r.pick(2048, 256)
    ins = instruction(MUL_EX_EX)
    rng = r.rng("sub")
    s = states(n, rng)
    for e in (0, 2):
        put(s, f"e{e}", np.full((n, 8), 127, np.uint8))
    for amode, key in ((1, next(k for k in KEYS if k >> 1 & 3 == 1 and k not in PACKED)), (2, word(2, 1, 0))):
        for bit in (12, 13):
            t = s.copy()
            put(t, "r1", np.full(n, key | 0x300, np.uint32))
            plain = get(npu(ins, t), "dm0", np.uint32)
            put(t, "r1", np.full(n, key | 0x300 | 1 << bit, np.uint32))
            o = npu(ins, t)
            changed = (get(o, "dm0", np.uint32) != plain).any(1)
            r.equal(f"bit {bit} changes results in {'64' if amode == 1 else '32'}-bit lanes", bool(changed.any()), amode == 1)
            r.arrays(f"bit {bit}, word {name_of(key)}: the results", get(o, "dm0", np.uint32), get(machine.run(ins, t), "dm0", np.uint32))


@part
def compressed_modes_of_inner_length_16(r: Report) -> None:
    """The modes 2,b,5 and 2,b,7 take a qex or qey operand with 2 of 4 mantissas present and multiply 16 elements of x into a lane, not 8."""
    for name in ("VMUL_f_vmul_bfp_vmul_bfp_core_EX_QEY", MUL_EY_QEX):
        x_reg = OPERANDS[form_of(name)][0]
        for key in (word(2, 1, 5), word(2, 1, 7)):
            reach = []
            for mask in (0x33, 0xCC):
                n = 128
                s = blank(n)
                one = np.eye(128, dtype=np.uint8)
                for j, x in enumerate(registers("x", x_reg)):
                    put(s, x, one[:, 64 * j:64 * j + 64])
                for x in registers("x", OPERANDS[form_of(name)][1]):
                    put(s, x, np.ones((n, 64), np.uint8))
                for q in range(4):
                    put(s, f"q{q}", np.full((n, 16), mask, np.uint8))
                for e in range(6):
                    put(s, f"e{e}", np.full((n, 8), 133, np.uint8))
                put(s, "r1", np.full(n, key, np.uint32))
                put(s, "crFPMask", np.full(n, 31))
                o = npu(instruction(name), s)
                reach.append(get(o, "dm0", np.float32)[:, 0] != 0)
                r.equal(f"{name.split('core_')[1]} {name_of(key)} mask {mask:#x}: srSparse_of", int(get(o, "srSparse_of").sum()), 0)
            r.equal(f"{name.split('core_')[1]} {name_of(key)}: elements of x that reach lane 0 with either half of the mask present",
                    int((reach[0] | reach[1]).sum()), 16)


# --- cycles -----------------------------------------------------------------------------------------------------------------------------------------

def documented(first: I, role: str, second: I, reading: str) -> int:
    """The documented distance from which ``second`` sees what ``first`` wrote."""
    w, net = isa.cycles(first.name, first.ops)[role]
    c, other = isa.cycles(second.name, second.ops)[reading]
    assert w is not None and c is not None
    return w - c + 1 - bool(net and net == other)


def apart(first: I, second: I, d: int) -> bytes:
    """second issued d cycles after first (d < 0: before it)."""
    a, b = (first, second) if d >= 0 else (second, first)
    d = abs(d)
    return isa.program([[a, b]] if d == 0 else [a, b] if d == 1 else [a, d - 1, b], pad=False)


def seen_at(r: Report, what: str, code: Sequence[bytes], s: np.ndarray, *, reg: str, new: np.ndarray, old: np.ndarray, ds: Sequence[int],
            first: int) -> None:
    """code[i] has the distance ds[i]: from ``first`` on reg holds what ``new`` holds, before it what ``old`` holds."""
    assert not (get(new, reg) == get(old, reg)).reshape(len(s), -1).all(1).any(), what
    with Rig() as rig:
        outs = [run(rig, c, s) for c in code]
    wrong = []
    for d, o in zip(ds, outs, strict=True):
        got = get(o, reg).reshape(len(s), -1)
        state = np.where(~done(o), -1, np.where((got == get(new, reg).reshape(len(s), -1)).all(1), 1,
                                                np.where((got == get(old, reg).reshape(len(s), -1)).all(1), 0, -1)))
        if not (state == int(d >= first)).all():
            wrong.append(f"{d} cycles apart: NPU {'new' if (state == 1).all() else 'old' if (state == 0).all() else 'mixed'}")
    r.count(f"{what}: from {first} cycle{'s' * (first > 1)} on", len(ds), len(wrong), wrong)


@part
def srsparse_of_after_2(r: Report) -> None:
    """All 12 compressed block floating point MACs write srSparse_of, and a mov reads it from 2 cycles later, as documented."""
    names = [n for n in DEFS if n.endswith(("QEX", "QEY"))]
    s = blank(16)
    for q in range(4):
        put(s, f"q{q}", np.full((16, 16), 255, np.uint8))
    put(s, "r1", np.full(16, 0x3AC, np.uint32))
    read = I("MOV_alu_mv_mv_mv_scl", dst="r5", src="srSparse_of")
    for name in names[::r.pick(1, 3)]:
        ins = instruction(name)
        new = s.copy()
        put(new, "r5", 1)
        ds = range(8)
        seen_at(r, name, [apart(ins, read, d) for d in ds], s, reg="r5", new=new, old=s, ds=ds, first=documented(ins, "def srSparse_of", read, "src"))


@part
def documented_cycles(r: Report) -> None:
    """The result, the operands, the configuration word, the accumulator and the flags of a block floating point MAC are at their documented cycles."""
    rng = r.rng("cycles")
    s = randomize(blank(16), rng)
    states_of = states(16, rng)
    for reg in ("x0", "x2", "x11", "e0", "e2", "dm1"):
        put(s, reg, get(states_of, "x4" if reg == "x11" else reg, np.uint8))
    put(s, "dm4", floats(rng, (16, 64), rng.integers(100, 160, (16, 64))))
    put(s, "r1", 0x30C)
    put(s, "r9", 0x30C | 1 << 11 | 1 << 12)
    put(s, "crFPMask", 31)
    put(s, "srFPFlags", 0)
    mac = instruction(MAC_EX_EX)
    full = machine.run(mac, s)
    ds = range(1, 9)
    moves = {"acc1": (I("VMOV_D", dst="dm1", acc1="dm4"), "acc1"), "s1": (I("VMOV_alu_mv_mv_x", dst="x0", src="x11"), "s1"),
             "s2": (I("VMOV_alu_mv_mv_x", dst="x2", src="x11"), "s2"), "acc": (I("MOV_alu_mv_mv_mv_scl", dst="r1", src="r9"), "acc")}
    for role, (mv, reading) in moves.items():
        xs = range(-3, 6) if role != "acc1" else range(1, 6)
        first = documented(mv, "dst", mac, reading)
        seen_at(r, f"a write of {role}", [apart(mv, mac, d) for d in xs], s, reg="dm0", new=machine.run(mac, machine.run(mv, s)), old=full, ds=xs,
                first=first)
    mv = I("VMOV_D", dst="dm3", acc1="dm0")
    new, old = s.copy(), s.copy()
    put(new, "dm3", get(full, "dm0", np.uint8))
    put(old, "dm3", get(s, "dm0", np.uint8))
    seen_at(r, "the result, read by a vec move", [apart(mac, mv, d) for d in ds], s, reg="dm3", new=new, old=old, ds=ds,
            first=documented(mac, "dst", mv, "acc1"))
    read = I("MOV_alu_mv_mv_mv_scl", dst="r5", src="srFPFlags")
    t = s.copy()
    put(t, "e0", np.full((16, 8), 255, np.uint8))  # (every test raises the invalid flag)
    new, old = t.copy(), t.copy()
    put(new, "r5", get(machine.run(mac, t), "srFPFlags", np.uint32))
    put(old, "r5", 0)
    xs = range(10)
    seen_at(r, "srFPFlags, read by a mov", [apart(mac, read, d) for d in xs], t, reg="r5", new=new, old=old, ds=xs,
            first=documented(mac, "def srFPFlags", read, "src"))
