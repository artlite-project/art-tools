"""The integer multiply-accumulate unit: vmul, vmac, vmsc, vnegmul, vaddmac, vaddmsc and the accumulator operations of its slot, vadd, vsub, vneg,
vclr and vmov.d.

A configuration word in a scalar register says which element of x meets which element of y in which accumulator lane ([mode table] in the
documentation's data: ``multiplier_modes``). The parts probe that table on the NPU, compare whole states with the simulator on operands that reach
every value and end of the ranges, and time the unit per mode.

The bits of a configuration word: 0 zero_acc, 1-2 amode, 3-4 bmode, 5-7 variant, 8 y signed, 9 x signed, 10 shift16, 11 negate the products, 12 and
13 negate the first and the second accumulator, 16-23 negate groups of partial products."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import blank, done, get, put, randomize
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import mac_integer, machine
from ..fuzz import fuzz
from ..report import Report, part
from ..sweep import Job, sweep
from ..work import spread

Y_Y = "VMUL_vmul_cm_core_Y_Y"
ACCUMULATE = ["VADD_vmac_cm2_add_reg", "VSUB_vmac_cm2_add_reg", "VNEG"]
MULTIPLIES = mac_integer.MULTIPLIES
MODES = mac_integer.MODES
MEASURED = sorted(MODES)
SPARSE = sorted(k for k, m in MODES.items() if m["sparse"])


def word(amode: int, bmode: int, variant: int) -> int:
    return amode << 1 | bmode << 3 | variant << 5


def name_of(key: int) -> str:
    return f"{key >> 1 & 3},{key >> 3 & 3},{key >> 5}"


def instruction(name: str) -> I:
    """The def on distinct registers."""
    o = {x["name"] for x in isa.INS[name]["operands"]}
    ops: dict = {"dst": "dm0"}
    if "acc1" in o:
        ops["acc1"] = "dm0" if "acc2" in o and name.startswith(("VADDMAC", "VADDMSC")) else "dm1"
    if "acc2" in o:
        ops["acc2"] = "dm2"
    if "s1" in o:
        ops["s1"] = "y2" if "_core_Y_" in name else "x6"
        ops["s2"] = {"X": "x8", "Y": "y3", "QX": "qx0", "QY": "qy0"}[name.split("_")[-1]]
    if "acc" in o:
        ops["acc"] = "r0"
    return I(name, **ops)


def states(n: int, rng: np.random.Generator, conf: np.ndarray) -> np.ndarray:
    """Random states with the configuration word in r0 and masks that leave most groups of a compressed operand at most 2 elements."""
    s = fuzz(blank(n), rng)
    put(s, "r0", np.resize(conf, n).astype(np.uint32))
    for q in range(4):
        mask = rng.integers(0, 256, (n, 16), np.uint8) & rng.integers(0, 256, (n, 16), np.uint8)
        put(s, f"q{q}", np.where(rng.random((n, 1)) < 0.5, mask & rng.integers(0, 256, (n, 16), np.uint8), mask))
    return s


# --- the mode table, probed -----------------------------------------------------------------------------------------------------------------------

XV, YV = 3, 5  # one element of x and one of y: a product of 15 says where they meet
CODE = [I("VMUL_vmul_cm_core_Y_Y", dst="dm0", s1="y0", s2="y1", acc="r0")]
PAIR = [I("VMUL_vmul_cm_core_Y_QY", dst="dm0", s1="y2", s2="qy0", acc="r0")]
PACKED = [I("VMUL_vmul_cm_core_Y_QX", dst="dm0", s1="y0", s2="qx2", acc="r0")]
NEGATE_BITS = list(range(9, 32))


class Misfit(Exception):
    """The NPU's answers to the probes do not fit the form of a mode table."""


def ask(code: list, s: np.ndarray) -> np.ndarray:
    with Rig() as rig:
        o = run(rig, isa.program(code, pad=False), s)
    if not done(o).all():
        raise Misfit("a probe did not get to its end")
    return o


def probe(conf: np.ndarray, i: np.ndarray, j: np.ndarray, *, xv: np.ndarray | int, yv: np.ndarray | int, sparse: int = 0) -> np.ndarray:
    """dm0 (uint32 [n, 64]) with x byte i = xv and y byte j = yv under the configuration word conf, per test. sparse: y is a compressed operand whose
    elements are ``sparse`` bytes wide and j a byte of what they expand to: its mask bit alone is set, so it is the only element of its group of 4."""
    n = -(-len(i) // 16) * 16
    s = blank(n)
    x, y = np.zeros((n, 128), np.uint8), np.zeros((n, 128), np.uint8)
    k = np.arange(len(i))
    x[k, i] = xv
    if sparse:
        mask = np.zeros((n, 16), np.uint8)
        mask[k, j // 8] = 1 << j % 8
        slot = 2 * (j // (4 * sparse)) + (j // sparse % 4 >= 2)  # (the data element that a lone element of a group takes)
        y[k, slot * sparse + j % sparse] = yv
        put(s, "q2", mask)
        put(s, "x2", y[:, :64])
    else:
        y[k, j] = yv
        put(s, "y1", y)
    put(s, "y0", x)
    c = np.zeros(n, np.uint32)
    c[:len(i)] = conf
    put(s, "r0", c)
    return get(ask(PACKED if sparse else CODE, s), "dm0", np.uint32)[:len(i)].copy()


def lanes_of(o: np.ndarray, acc: int) -> np.ndarray:
    """The accumulator lanes (int64 [n, lanes]) of dm words."""
    return o.view(np.int64) if acc == 64 else o.view(np.int32).astype(np.int64)


def hits_of(o: np.ndarray, acc: int) -> list[tuple[int, int, int, int]]:
    """(x byte, y byte, lane, weight as a power of 256) of every word that is 15 at some byte, from the 128 x 128 probe."""
    found = []
    for t, w in zip(*(a.tolist() for a in np.nonzero(o)), strict=True):
        v = int(o[t, w])
        shift = (v.bit_length() - 1) // 8
        if v == XV * YV << 8 * shift:
            lane, up = (w // 2, 4 * (w % 2)) if acc == 64 else (w, 0)
            found.append((t // 128, t % 128, lane, shift + up))
    return found


def elements(hits: list[tuple[int, int, int, int]]) -> tuple[int, int, list[tuple[int, int, int]]]:
    """hits (x unit, y unit, lane, weight) -> element widths in units and the (lane, x, y) products: the widest split under which every unit pair of an
    element product is there with the weight that its place in the two elements says."""
    for wx in (4, 2, 1):
        for wy in (4, 2, 1):
            if all(i % wx + j % wy == w for i, j, _, w in hits):
                t = {(k, i // wx, j // wy) for i, j, k, _ in hits}
                if len(t) * wx * wy == len(hits):
                    return wx, wy, sorted(t)
    raise Misfit("the hits are not products of elements")


def negations(conf: int, pairs: list, p: np.ndarray, acc: int, sparse: int) -> dict[tuple[int, int], set[int]]:
    """pairs: unit pairs; p: [x byte, y byte, x value, y value] of each. -> the groups g (configuration bits 16 + g) that negate each."""
    n, m = len(p), len(NEGATE_BITS) + 1
    conf2 = np.repeat(np.array([conf] + [conf | 1 << b for b in NEGATE_BITS], np.uint32), n)
    o = probe(conf2, np.tile(p[:, 0], m), np.tile(p[:, 1], m), xv=np.tile(p[:, 2], m), yv=np.tile(p[:, 3], m), sparse=sparse)
    v = lanes_of(o, acc).reshape(m, n, -1)
    neg: dict[tuple[int, int], set[int]] = {u: set() for u in pairs}
    for b, bit in enumerate(NEGATE_BITS, 1):
        flipped = (v[b] == -v[0]) & (v[0] != 0)
        if not (flipped | (v[b] == v[0])).all():
            raise Misfit(f"bit {bit} does more than negate")
        if bit == 11:
            if flipped.sum() != (v[0] != 0).sum():
                raise Misfit("bit 11 does not negate every product")
            continue
        for q in np.flatnonzero(flipped.any(1)):
            if bit < 16:
                raise Misfit(f"bit {bit} negates a product")
            neg[pairs[q]].add(bit - 16)
    return neg


def which_multiply() -> dict[int, bool]:
    """The configuration words (amode, bmode, variant) that give a nonzero product of random operands -> whether only with a compressed y."""
    confs = np.array([word(a, b, v) for a in range(4) for b in range(4) for v in range(8)], np.uint32)
    rng = np.random.default_rng(0)
    n = 16 * len(confs)
    found = []
    for code in (CODE, PACKED):
        s = blank(n)
        for reg, size in (("y0", 128), ("y1", 128), ("x2", 64)):
            put(s, reg, rng.integers(0, 256, (n, size), np.uint8))
        put(s, "q2", np.packbits(np.tile([1, 0, 0, 0], (n, 32)), axis=1, bitorder="little"))  # (no group overflows)
        put(s, "r0", np.repeat(confs, 16))
        found.append((get(ask(code, s), "dm0", np.uint32).reshape(len(confs), -1) != 0).any(1))
    return {int(c): not dense for c, dense, packed in zip(confs, *found, strict=True) if dense or packed}


def element_bytes(conf: int) -> int:
    """The element width in bytes that a compressed mode expands: three mask bits in a row are three elements of 1 byte, one more than a group of 4 may
    hold (srSparse_of), or two elements of 2 bytes."""
    s = blank(16)
    put(s, "q2", np.tile(np.array([7] + [0] * 15, np.uint8), (16, 1)))
    put(s, "r0", np.full(16, conf, np.uint32))
    return 1 if get(ask(PACKED, s), "srSparse_of")[0] else 2


def second_operand(conf: int) -> list[int]:
    """The accumulator lanes of a compressed mode that multiply the second compressed operand (x1 and q1 of ``vmul dm0, y2, qy0``)."""
    s = blank(16)
    put(s, "y2", np.ones((16, 128), np.uint8))
    put(s, "x1", np.full((16, 64), 0x11, np.uint8))
    for q in ("q0", "q1"):
        put(s, q, np.tile(np.packbits(np.tile([1, 0, 0, 0], 32), bitorder="little"), (16, 1)))
    put(s, "r0", np.full(16, conf, np.uint32))
    o = get(ask(PAIR, s), "dm0", np.uint32)[0]
    return sorted(set(np.flatnonzero(lanes_of(o[None], 64 if conf >> 1 & 3 == 1 else 32)[0]).tolist()))


def measure_mode(conf: int, compressed: bool) -> dict:
    """The table's entry of a configuration word, from the NPU."""
    g = np.arange(128 * 128)
    i, j = g // 128, g % 128
    c = np.full(len(g), conf, np.uint32)
    acc = 64 if conf >> 1 & 3 == 1 else 32
    sparse = element_bytes(conf) if compressed else 0
    found = {(hx, hy): hits_of(probe(c, i, j, xv=XV << 4 * hx, yv=YV << 4 * hy, sparse=sparse), acc) for hx, hy in ((0, 0), (1, 0), (0, 1))}
    if not found[0, 0]:
        raise Misfit("no product of bytes")
    nx, ny = 2 if found[1, 0] else 1, 2 if found[0, 1] else 1  # elements per byte of x and y
    hits, at = [], {}
    for (hx, hy), f in found.items():
        for bx, by, lane, w in f:
            unit = (bx * nx + hx, by * ny + hy)
            hits.append((*unit, lane, w))
            at[unit] = (bx, by, XV << 4 * hx, YV << 4 * hy)
    wx, wy, trip = elements(hits)
    pairs = sorted(at)
    p = np.array([at[u] for u in pairs])
    neg = negations(conf, pairs, p, acc, sparse)
    xbits, ybits = wx * 8 // nx, wy * 8 // ny
    high = {}  # where an element is a byte or more, its high 4 bits may answer to another configuration bit than its low ones
    for side, col, bits in (("x", 2, xbits), ("y", 3, ybits)):
        if bits > 4:
            q = p.copy()
            q[:, col] <<= 4
            high[side] = negations(conf, pairs, q, acc, sparse)
    split = "x16" if xbits == 32 else "y4" if "y" in high and high["y"] != neg else None
    if high.get("x", neg) != neg or (split != "y4" and high.get("y", neg) != neg):
        raise Misfit("the high bits of an element have other negate bits")
    terms: list[list[list[int]]] = [[] for _ in range(2048 // acc)]
    for lane, x, y in trip:
        halves = []
        for h in range(2 if split else 1):
            units_x = range(x * wx + 2 * h, x * wx + 2 * h + 2) if split == "x16" else range(x * wx, x * wx + wx)
            table = high["y"] if split == "y4" and h else neg
            b = {tuple(sorted(table[(ux, uy)])) for ux in units_x for uy in range(y * wy, y * wy + wy)}
            if len(b) != 1 or len(next(iter(b))) != 1:
                raise Misfit(f"lane {lane}, x {x}, y {y}: negate bits {b}")
            halves.append(next(iter(b))[0])
        terms[lane].append([x, y, *halves])
    if sparse:  # (the negate bit belongs to the multiplier of a data slot: positions 0, 1 of a group showed slot 0's, positions 2, 3 slot 1's)
        per = 2 if ybits == 4 else 1
        bit_of: dict[tuple[int, int, int], int] = {}
        for lane, t in enumerate(terms):
            for _, y, g_ in t:
                if bit_of.setdefault((lane, y // (4 * per), int(y // per % 4 >= 2)), g_) != g_:
                    raise Misfit(f"lane {lane}: two negate bits for one data slot")
        terms = [[[x, y, bit_of[lane, y // (4 * per), 0], bit_of[lane, y // (4 * per), 1]] for x, y, _ in t] for lane, t in enumerate(terms)]
    ux, uy = pairs[0]  # signs: the top bit of one x element and of one y element, under each sign bit
    top_x, top_y = (ux // wx) * wx + wx - 1, (uy // wy) * wy + wy - 1
    signs = []
    for bit, t, other, hi, lo in ((9, top_x, uy, nx, ny), (8, ux, top_y, ny, nx)):
        msb = 0x80 if hi == 1 else 8 << 4 * ((t if bit == 9 else other) % 2)
        one = 1 if lo == 1 else 1 << 4 * ((other if bit == 9 else t) % 2)
        xv, yv = (msb, one) if bit == 9 else (one, msb)
        o3 = probe(np.array([conf | 1 << bit], np.uint32), np.array([t // nx]), np.array([other // ny]), xv=np.array([xv]), yv=np.array([yv]), sparse=sparse)
        signs.append(bool((lanes_of(o3, acc)[0] < 0).any()))
    if sparse and sparse != max(1, ybits // 8):
        raise Misfit(f"a compressed operand of {sparse}-byte elements with {ybits}-bit y")
    second = second_operand(conf) if sparse else []
    if second and second != [k + 8 for k, t in enumerate(terms) if t]:
        raise Misfit(f"the second operand multiplies on lanes {second}")
    return {"sparse": sparse, "second": bool(second), "x": xbits, "y": ybits, "sx": signs[0], "sy": signs[1], "split": split, "acc": acc, "terms": terms}


def table_job(job: tuple[int, bool]) -> tuple[int, dict | None, str]:
    conf, compressed = job
    try:
        return conf, measure_mode(conf, compressed), ""
    except Misfit as e:
        return conf, None, str(e)


@part
def configuration_words_that_multiply(r: Report) -> None:
    """30 configuration words multiply a dense y and 12 multiply a compressed one; every other word of amode, bmode and variant gives no product."""
    found = which_multiply()
    packed = sorted(k for k, v in found.items() if v)
    r.equal("words that multiply a dense y", len(found) - len(packed), 30)
    r.equal("words that multiply a compressed y alone", len(packed), 12)
    wrong = sorted(set(found) ^ set(MODES))
    r.count("the words that multiply", 128, len(wrong), [f"word {name_of(k)}: {'multiplies' if k in found else 'gives no product'}" for k in wrong[:8]])
    r.arrays("the words that need a compressed y", np.array(packed), np.array(SPARSE) if len(packed) == len(SPARSE) else np.full(len(packed), -1))


FIELDS = ("sparse", "second", "x", "y", "sx", "sy", "split", "acc", "terms")


@part
def mode_table(r: Report) -> None:
    """Which x element meets which y element in which lane, with which widths, signs and negate bits, per configuration word (one-hot probes)."""
    keys = MEASURED if not r.quick else [word(0, 0, 0), word(0, 1, 5), word(1, 0, 0), word(2, 3, 1)]
    measured: dict[int, dict] = {}
    for conf, m, error in spread(table_job, [(k, bool(MODES[k]["sparse"])) for k in keys]):
        if m is None:
            r.count(f"mode {name_of(conf)}: probes", 1, 1, [error])
            continue
        measured[conf] = m
        for field in FIELDS:
            want = MODES[conf][field]
            same = m[field] == want
            text = ""
            if not same and field == "terms":
                lane = next(i for i, (a, b) in enumerate(zip(m[field], want, strict=True)) if a != b)
                text = f"lane {lane}: NPU {m[field][lane][:8]}, expected {want[lane][:8]} ([x, y, negate bit])"
            elif not same:
                text = f"NPU {m[field]}, expected {want}"
            r.count(f"mode {name_of(conf)}: {field}", 1, int(not same), [text] if text else [])
    products = lambda m: sum(map(len, m["terms"]))
    r.equal("no word reads 4-bit elements of x", [name_of(k) for k, m in measured.items() if m["x"] == 4], [])
    odd = [name_of(k) for k, m in measured.items() if m["sparse"] and (m["x"] == 32 or (m["x"] == 16 and m["acc"] == 32))]
    r.equal("no compressed word multiplies int32 x int16, or 16-bit elements into 32-bit lanes", odd, [])
    r.equal("32-bit x elements: the low and the high 16 bits have negate bits of their own",
            [name_of(k) for k, m in measured.items() if m["x"] == 32 and m["split"] != "x16"], [])
    if word(0, 0, 0) in measured:
        r.equal("word 0,0,0 is int8 x int4 with 1024 products", (measured[0]["x"], measured[0]["y"], products(measured[0])), (8, 4, 1024))
    if word(2, 3, 1) in measured:
        m = measured[word(2, 3, 1)]
        r.equal("word 2,3,1 reads both as unsigned, in two partial products (low and high 4 bits of y)", (m["sx"], m["sy"], m["split"]),
                (False, False, "y4"))
    if not r.quick:
        r.equal("words with int16 x int8 products: 256 per instruction", sorted({products(m) for m in measured.values() if (m["x"], m["y"], m["acc"]) == (16, 8, 32)}),
                [256])
        r.equal("the compressed words that read the second operand of a qy register, on lanes L + 8",
                sorted(name_of(k) for k, m in measured.items() if m["second"]), ["0,0,1", "0,1,7", "2,0,7", "2,1,7", "2,2,7"])


# --- every value and end of the ranges ---------------------------------------------------------------------------------------------------------------

def mode_jobs(name: str, rng: np.random.Generator) -> list[Job]:
    n = 128 * 16
    conf = (rng.integers(0, 1 << 32, n) & ~0xFE) | np.repeat(np.arange(128) << 1, 16)
    conf = np.where(np.arange(n) % 4 == 0, conf & 0x3FE, conf)
    return [Job(instruction(name), states(n, rng, conf))]


@part
def every_mode_field(r: Report) -> None:
    """Every multiply under all 128 values of the mode field, with random operands and other bits: the words outside the table add no product."""
    sweep(r, mode_jobs, MULTIPLIES[::r.pick(1, 6)], group=4)


def bit_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    name, bit = item
    keys = np.array(SPARSE if "_Q" in name else MEASURED)
    conf = np.repeat(keys | 1 << bit, 16)
    return [Job(instruction(name), states(len(conf), rng, conf))]


@part
def every_configuration_bit(r: Report) -> None:
    """Every configuration bit alone, on every word of the table."""
    defs = ("VMAC_vmul_cm_core_Y_Y", "VADDMAC_vmac_cm2_add_reg_vmul_cm_core_Y_QX", "VMSC_vmul_cm_core_X_QY", Y_Y)
    items = [(n, b) for n in defs for b in range(32) if not 1 <= b <= 7]
    sweep(r, bit_jobs, items if not r.quick else items[::7], group=8)


def extremes(w: int) -> np.ndarray:
    """uint8 [8, w]: elements of w bytes at the ends of their ranges, of either sign."""
    return np.array([[0] * w, [255] * w, [0] * (w - 1) + [128], [255] * (w - 1) + [127], [1] + [0] * (w - 1), [0x88] * w, [0x77] * w,
                     [255] + [0] * (w - 1)], np.uint8)


def value_jobs(item: tuple[str, int, int], rng: np.random.Generator) -> list[Job]:
    """("bytes", word, signs), ("nibbles", word, signs) or ("ends", word, step)."""
    what, key, signs = item
    ins = instruction(Y_Y)
    if what == "bytes":  # every pair of bytes in the element-wise words
        g = np.arange(65536)
        wide = key >> 1 & 3 == 2  # (x8u y8u: the low byte of 16-bit elements)
        x, y = np.zeros((1024, 128), np.uint8), np.zeros((1024, 128), np.uint8)
        at = np.arange(64) * (2 if wide else 1)
        x[:, at], y[:, at] = (g >> 8).reshape(1024, 64), (g & 255).reshape(1024, 64)
        if wide:  # (the bytes it does not read)
            x[:, at + 1], y[:, at + 1] = rng.integers(0, 256, (2, 1024, 64), np.uint8)
        s = states(1024, rng, np.array([key | signs << 8]))
    elif what == "nibbles":  # every x byte with every y nibble in 4x16x16
        h = np.arange(256 * 16)
        s = states(len(h), rng, np.array([key | signs << 8]))
        x, y = np.repeat((h >> 4)[:, None], 128, 1).astype(np.uint8), np.repeat(((h & 15) * 17)[:, None], 128, 1).astype(np.uint8)
    else:  # elements at the ends of their ranges in every word
        m = MODES[key]
        wx, wy = max(1, m["x"] // 8), max(1, m["y"] // 8)
        ea, eb = extremes(wx), extremes(wy)
        cases = [(a, b, sg, c) for a in range(8) for b in range(8) for sg in range(4) for c in (0, 0x800, 0x550000, 0xAA0000)][::signs]
        n = len(cases)
        x, y = np.zeros((n, 128), np.uint8), np.zeros((n, 128), np.uint8)
        for t, (a, b, _, _) in enumerate(cases):
            x[t], y[t] = np.tile(ea[a], 128 // wx), np.tile(eb[b], 128 // wy)
        s = states(n, rng, np.array([key | sg << 8 | c for _, _, sg, c in cases]))
        put(s, "y2", x)
        if m["sparse"]:
            for q in (0, 1):
                put(s, f"x{q}", y[:, :64])
                put(s, f"q{q}", np.tile(np.array([0x11 if wy == 1 else 0x0F], np.uint8), (n, 16)))
            return [Job(instruction("VMUL_vmul_cm_core_Y_QY"), s)]
        put(s, "y3", y)
        return [Job(ins, s)]
    put(s, "y2", x)
    put(s, "y3", y)
    return [Job(ins, s)]


@part
def every_byte_pair(r: Report) -> None:
    """Every int8 x int8 and int8 x int4 pair under all sign settings in the element-wise words, and elements at the ends in every word."""
    items = [("bytes", w, s) for w in (word(0, 1, 1), word(2, 3, 1)) for s in range(4)] + [("nibbles", word(0, 0, 0), s) for s in range(4)]
    sweep(r, value_jobs, items + [("ends", k, r.pick(1, 16)) for k in MEASURED], group=4)


def wide_jobs(item: tuple[str, int, int, int], rng: np.random.Generator) -> list[Job]:
    """("16x8", signs, first k, tests) or ("16x16", signs, value of y, tests)."""
    what, signs, at, n = item
    ins = instruction(Y_Y)
    s = blank(n)
    if what == "16x8":
        # word 0,2,1: lane 16r + 4t + c is the sum over s of X[16r + 4s + c] Y[16s + 4t + c]; with y only in its first 16 elements each of 16
        # values of x (r, c) meets 4 values of y (t)
        r_c = (16 * np.arange(4)[:, None] + np.arange(4)).ravel()
        k = np.arange(at, at + n)
        x, y = rng.integers(0, 65536, (n, 64)), np.zeros((n, 128), np.uint8)
        x[:, r_c] = 16 * (k >> 6)[:, None] + np.arange(16)
        y[:, :16] = 4 * (k & 63)[:, None] + np.arange(16) // 4
        put(s, "r0", np.full(n, word(0, 2, 1) | signs << 8, np.uint32))
        put(s, "y2", x.astype("<u2"))
        put(s, "y3", y)
    else:
        put(s, "r0", np.full(n, word(0, 3, 1) | signs << 8, np.uint32))
        put(s, "y2", np.arange(32 * n, dtype="<u2").reshape(n, 64) if n < 1024 else np.arange(65536, dtype="<u2").reshape(n, 64))
        put(s, "y3", np.full((n, 64), at, "<u2"))
    return [Job(ins, s)]


@part
def every_16_bit_element(r: Report) -> None:
    """All 2**24 pairs of a 16-bit x and an 8-bit y under each sign setting, and every 16-bit x with 64 values of a 16-bit y."""
    n = 1 << 14
    items = [("16x8", signs, at, n) for signs in range(4) for at in range(0, 1 << 18, n) if not r.quick or at == 7 * n]
    rng = r.rng("y16")
    ys = [0, 1, 0xFFFF, 0x7FFF, 0x8000, 0x8001, 0xFF, 0x100, 0xFF00, 0x80, 0x7F, 0xFF80, 0x5555, 0xAAAA, *rng.integers(0, 65536, 50).tolist()]
    items += [("16x16", signs, y, 1024) for signs in range(4) for y in ys[::r.pick(1, 8)]]
    sweep(r, wide_jobs, items, group=1)


def mixed_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    name, reps = item
    keys = [k for k in MEASURED if "_Q" in name or not MODES[k]["sparse"]]
    n = reps * len(keys)
    k = np.repeat(np.array(keys), reps)
    s = states(n, rng, k | rng.integers(0, 4, n) << 8 | rng.integers(0, 2, n) << 11 | rng.integers(0, 256, n) << 16)
    for reg in ("y2", "y3", "y0", "y4"):
        v = np.zeros((n, 128), np.uint8)
        for w in (1, 2, 4):
            e = extremes(w)[rng.integers(0, 8, (n, 128 // w))].reshape(n, 128)
            at = np.array([MODES[x]["x" if reg in ("y2", "y3") and "Y_" in name else "y"] // 8 or 1 for x in k.tolist()]) == w
            v[at] = e[at]
        noise = rng.random((n, 128)) < rng.choice([0, 0.1, 0.5], (n, 1))
        put(s, reg, np.where(noise, rng.integers(0, 256, (n, 128), np.uint8), v))
    return [Job(instruction(name), s)]


@part
def ends_and_random_side_by_side(r: Report) -> None:
    """Range ends and random elements side by side under random sub masks, in every word of every multiply."""
    sweep(r, mixed_jobs, [(n, r.pick(64, 8)) for n in MULTIPLIES], group=2)


def compressed_jobs(item: tuple[str, int, int, int], rng: np.random.Generator) -> list[Job]:
    name, key, q, step = item
    n = 16 * 256
    s = states(n, rng, np.array([key]) | rng.integers(0, 4, n) << 8 | rng.integers(0, 256, n) << 16)
    thin = rng.integers(0, 256, (n, 16), np.uint8) & rng.integers(0, 256, (n, 16), np.uint8) & rng.integers(0, 256, (n, 16), np.uint8)
    thin[np.arange(n), np.arange(n) // 256] = np.arange(n) % 256  # (every value of every mask byte)
    put(s, f"q{q}", thin)
    return [Job(instruction(name), s[::step])]


@part
def every_mask_byte(r: Report) -> None:
    """Every value of every mask byte of a compressed operand, in every compressed word."""
    items = [(n, k, q, r.pick(1, 15)) for n in ("VMUL_vmul_cm_core_Y_QX", "VMUL_vmul_cm_core_Y_QY") for k in SPARSE
             for q in ((0, 1) if n.endswith("QY") else (0,))]
    sweep(r, compressed_jobs, items)


ADDING = [n for n in MULTIPLIES if isa.INS[n]["mnemonic"] in ("vmac", "vmsc", "vaddmac", "vaddmsc")] + ACCUMULATE
CLEAR = "VCLR"


def accumulate_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    name, reps = item
    limits = np.array([0, 1, 0xFFFFFFFF, 0x7FFFFFFF, 0x80000000, 0x0000FFFF, 0x00010000, 0xFFFF0000, 0x00008000], np.uint32)
    ctl = np.array([z | s10 << 10 | s12 << 12 | s13 << 13 for z in (0, 1) for s10 in (0, 1) for s12 in (0, 1) for s13 in (0, 1)])
    n = 4 * len(ctl) * reps
    conf = np.repeat(np.repeat((np.arange(4) << 1)[:, None], len(ctl), 1).ravel() | np.tile(ctl, 4), reps)
    if name in MULTIPLIES:  # half of them with products
        keys = np.array(SPARSE if "_Q" in name else MEASURED)
        mode = keys[rng.integers(0, len(keys), n)]
        conf = np.where((np.arange(n) % 2 == 0) & ((mode >> 1 & 3) == (conf >> 1 & 3)), conf | mode, conf)
    s = states(n, rng, conf)
    for reg in ("dm0", "dm1", "dm2"):
        put(s, reg, np.where(rng.random((n, 64)) < 0.7, limits[rng.integers(0, len(limits), (n, 64))], rng.integers(0, 1 << 32, (n, 64), np.uint32)))
    return [Job(instruction(name), s)]


@part
def accumulators_at_their_limits(r: Report) -> None:
    """Every accumulator input, every amode, all settings of zero_acc, shift16 and the two sub bits, on accumulators at the lanes' limits; vclr."""
    sweep(r, accumulate_jobs, [(n, r.pick(16, 4)) for n in [*ADDING, CLEAR]], group=4)


def alias_cases(name: str) -> list[dict[str, str]]:
    """Every choice of dst, acc1 and acc2 among dm0..dm4, and every pair of vector operands that share a register."""
    dm = [f"dm{k}" for k in range(5)]
    o = [x["name"] for x in isa.INS[name]["operands"]]
    cases: list[dict[str, str]] = []
    if "acc1" in o and ("acc2" not in o or name in ACCUMULATE):
        cases += [{"dst": a, "acc1": b, "acc2": c} for a in dm for b in dm for c in dm] if "acc2" in o else [{"dst": a, "acc1": b} for a in dm for b in dm]
    elif "acc1" in o:
        cases += [{"dst": a, "acc1": a, "acc2": c} for a in dm for c in dm]
    if "s1" in o:
        kind = name.split("_")[-1]
        for a in range(6) if "_core_Y_" in name else range(12):
            second = {"X": [f"x{x}" for x in ((2 * a, 2 * a + 1) if "_core_Y_" in name else (a,))], "Y": [f"y{a if '_core_Y_' in name else a // 2}"],
                      "QX": [f"qx{q}" for q in range(4)], "QY": ["qy0", "qy1"]}[kind]
            cases += [{"s1": ("y" if "_core_Y_" in name else "x") + str(a), "s2": x} for x in second]
    return cases


def alias_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    name, step = item
    base = instruction(name)
    keys = np.array([k for k in MEASURED if "_Q" in name or not MODES[k]["sparse"]])
    out = []
    for c in alias_cases(name)[::step]:
        s = states(32, rng, keys[rng.integers(0, len(keys), 32)] | rng.integers(0, 1 << 24, 32) << 8 | rng.integers(0, 2, 32))
        out.append(Job(I(name, **{**base.ops, **c}), s))
    return out


@part
def shared_registers(r: Report) -> None:
    """Every combination of the accumulator registers and every overlap of the two vector operands."""
    sweep(r, alias_jobs, [(n, r.pick(1, 8)) for n in [*MULTIPLIES, *ACCUMULATE, "VMOV_D"]])


# --- what the words mean ----------------------------------------------------------------------------------------------------------------------------

def one(ins: I, n: int = 1, **regs: np.ndarray) -> np.ndarray:
    """The states after ``ins`` on the NPU, from states with ``regs`` (arrays of n rows)."""
    s = blank(n)
    for reg, v in regs.items():
        put(s, reg, v)
    with Rig() as rig:
        return run(rig, isa.program([ins], pad=False), s)


@part
def word_zero_is_a_product(r: Report) -> None:
    """The configuration word 0 is a matrix product of unsigned int8 (4 x 16) and int4 (16 x 16) elements into 4 x 16 int32 lanes."""
    n = r.pick(512, 64)
    rng = r.rng("zero")
    x = rng.integers(0, 256, (n, 64), np.uint8)
    y = rng.integers(0, 256, (n, 128), np.uint8)
    o = one(I(Y_Y, dst="dm0", s1="y2", s2="y3", acc="r0"), n, y2=np.concatenate([x, x], 1), y3=y)
    y4 = np.stack([y & 15, y >> 4], 2).reshape(n, 16, 16).astype(np.int64)
    expected = (x.reshape(n, 4, 16).astype(np.int64) @ y4).reshape(n, 64).astype(np.int32)
    r.arrays("vmul with the word 0", get(o, "dm0", np.int32), expected, lambda j: f"x {x[j, :8].tolist()}..., y {y[j, :8].tolist()}...")


COMPLEX = 0x0A039A


@part
def complex_products(r: Report) -> None:
    """The word 0x0A039A gives the sum of two cint16 products per pair of 64-bit lanes: lanes 2k, 2k + 1 hold x[k] y[k] + x[k+16] y[k+16]."""
    n = r.pick(512, 64)
    rng = r.rng("complex")
    x, y = (rng.integers(-32768, 32768, (n, 32, 2)).astype(np.int16) for _ in range(2))
    x[::4], y[::4] = np.where(x[::4] < 0, -32768, 32767), np.where(y[::4] < 0, -32768, 32767)
    o = one(I(Y_Y, dst="dm0", s1="y2", s2="y3", acc="r0"), n, y2=x.reshape(n, 64), y3=y.reshape(n, 64), r0=np.full(n, COMPLEX, np.uint32))
    a, b = (v.astype(np.int64) for v in (x, y))
    re = a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1]
    im = a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0]
    expected = np.stack([re[:, :16] + re[:, 16:], im[:, :16] + im[:, 16:]], 2).reshape(n, 32)
    r.arrays("vmul with 0x0A039A", get(o, "dm0", np.int64), expected, lambda j: f"x[0] {x[j, 0].tolist()}, y[0] {y[j, 0].tolist()}")


@part
def amode_3_has_no_products(r: Report) -> None:
    """In amode 3 vmac copies, shifts or negates the accumulator: lanes add as 64 bits while shift16 shifts each 32-bit word."""
    n = r.pick(512, 64)
    rng = r.rng("amode3")
    a1, a2 = (rng.integers(0, 1 << 32, (n, 64), np.uint32) for _ in range(2))
    y = rng.integers(0, 256, (n, 128), np.uint8)
    for what, bits in (("copies", 0), ("shifts", 1 << 10), ("negates", 1 << 12), ("zeroes", 1), ("shifts and negates", 1 << 10 | 1 << 12)):
        conf = np.full(n, 3 << 1 | bits, np.uint32)
        w = a1 << np.uint32(16) if bits >> 10 & 1 else a1
        w = np.zeros_like(a1) if bits & 1 else w
        wide = np.ascontiguousarray(w).view(np.int64)
        expected = -wide if bits >> 12 & 1 else wide
        o = one(I("VMAC_vmul_cm_core_Y_Y", dst="dm0", acc1="dm1", s1="y2", s2="y3", acc="r0"), n, dm1=a1, y2=y, y3=y, r0=conf)
        r.arrays(f"vmac {what} the accumulator", get(o, "dm0", np.int64), expected, lambda j: f"acc1 {a1[j, :4].tolist()}")
        o = one(I("VADDMAC_vmac_cm2_add_reg_vmul_cm_core_Y_Y", dst="dm1", acc1="dm1", acc2="dm2", s1="y2", s2="y3", acc="r0"), n,
                dm1=a1, dm2=a2, y2=y, y3=y, r0=conf)
        r.arrays(f"vaddmac {what} and adds 64-bit lanes", get(o, "dm1", np.int64), expected + np.ascontiguousarray(a2).view(np.int64),
                 lambda j: f"acc1 {a1[j, :4].tolist()}, acc2 {a2[j, :4].tolist()}")


def y_uses(key: int) -> np.ndarray:
    """[128]: how many products of the word's table read each element of y."""
    return np.bincount([t[1] for lane in MODES[key]["terms"] for t in lane], minlength=128)


@part
def compressed_operand(r: Report) -> None:
    """A group of 4 takes its 2 data elements in order, a lone element of position 2 or 3 the second; 3 or 4 give zero and set srSparse_of."""
    key = word(0, 1, 5)  # int8 x int8, compressed: x is all ones, every group has the data 10 and 20
    masks = list(range(16))
    n = len(masks)
    data = np.tile(np.array([10, 20], np.uint8), (n, 32))
    mask = np.array([m | m << 4 for m in masks], np.uint8)[:, None].repeat(16, 1)
    o = one(I("VMUL_vmul_cm_core_Y_QX", dst="dm0", s1="y2", s2="qx0", acc="r0"), n, y2=np.ones((n, 128), np.uint8), x0=data, q0=mask,
            r0=np.full(n, key, np.uint32))
    uses = y_uses(key).reshape(32, 4)
    expected, over = [], []
    for m in masks:
        present = [p for p in range(4) if m >> p & 1]
        values = dict(zip(present, [10, 20], strict=False)) if len(present) == 2 else {p: 10 if p < 2 else 20 for p in present}
        if len(present) > 2:
            values = {}
        expected.append(int(sum(uses[g, p] * v for g in range(32) for p, v in values.items())))
        over.append(int(len(present) > 2))
    r.arrays("the sum of all lanes, per mask of a group", get(o, "dm0", np.int32).sum(1), np.array(expected), lambda j: f"mask {masks[j]:#06b}")
    r.arrays("srSparse_of", get(o, "srSparse_of"), np.array(over, np.uint32), lambda j: f"mask {masks[j]:#06b}")


@part
def second_compressed_operand(r: Report) -> None:
    """The second operand of a qy register is read by the words 0,0,1, 0,1,7 and 2,b,7 alone; the other compressed words ignore it, overflow too."""
    n = len(SPARSE)
    y = np.ones((n, 128), np.uint8)
    thin, full = np.packbits(np.tile([1, 0, 0, 0], 32), bitorder="little"), np.full(16, 255, np.uint8)
    o = one(I("VMUL_vmul_cm_core_Y_QY", dst="dm0", s1="y2", s2="qy0", acc="r0"), n, y2=y, x1=np.full((n, 64), 0x11, np.uint8),
            q0=np.tile(thin, (n, 1)), q1=np.tile(full, (n, 1)), r0=np.array(SPARSE, np.uint32))
    reads = [int(MODES[k]["second"]) for k in SPARSE]
    r.arrays("srSparse_of when the second operand overflows", get(o, "srSparse_of"), np.array(reads, np.uint32), lambda j: f"word {name_of(SPARSE[j])}")
    r.equal("the words that read it", sorted(name_of(k) for k, v in zip(SPARSE, get(o, "srSparse_of").tolist(), strict=True) if v),
            ["0,0,1", "0,1,7", "2,0,7", "2,1,7", "2,2,7"])


# --- when the unit reads and writes -----------------------------------------------------------------------------------------------------------------

DENSE = I("VMAC_vmul_cm_core_Y_Y", dst="dm0", acc1="dm1", s1="y2", s2="y3", acc="r0")
PACKED_MAC = I("VMAC_vmul_cm_core_Y_QY", dst="dm0", acc1="dm1", s1="y2", s2="qy0", acc="r0")
MOVES = {  # what is written before the instruction: role -> (move, the operand of the MAC, its register, the source)
    "acc1": (I("VMOV_D", dst="dm1", acc1="dm4"), "acc1"),
    "s1": (I("VMOV_alu_mv_mv_x", dst="x4", src="x11"), "s1"),
    "s2": (I("VMOV_alu_mv_mv_x", dst="x6", src="x11"), "s2"),
    "s2 data": (I("VMOV_alu_mv_mv_x", dst="x0", src="x11"), "s2"),
    "s2 mask": (I("VMOV_alu_mv_mv_q", dst="q0", src="q3"), "s2"),
    "acc": (I("MOV_alu_mv_mv_mv_scl", dst="r0", src="r9"), "acc"),
}
READS = {  # who reads a result: role -> (move, what it writes, what it reads, the MAC's role)
    "dst to a vec move": (I("VMOV_D", dst="dm3", acc1="dm0"), "dm3", "dm0", "dst"),
    "dst to an mv move": (I("VMOV_alu_mv_mv_x", dst="x10", src="bmll0"), "x10", "bmll0", "dst"),
    "srSparse_of": (I("MOV_alu_mv_mv_mv_scl", dst="r10", src="srSparse_of"), "r10", "srSparse_of", "def srSparse_of"),
}
TIMED = 16


def documented(first: I, role: str, second: I, reading: str) -> int:
    """The documented distance from which ``second`` sees what ``first`` wrote."""
    w, net = isa.cycles(first.name, first.ops)[role]
    c, other = isa.cycles(second.name, second.ops)[reading]
    assert w is not None and c is not None
    return w - c + 1 - bool(net and net == other)


def reading_of(mv: I) -> str:
    """The role in which a move reads its source."""
    return "acc1" if mv.name == "VMOV_D" else "src"


def at(first: I, second: I, d: int) -> bytes:
    """second issued d cycles after first (d < 0: before it)."""
    a, b = (first, second) if d >= 0 else (second, first)
    d = abs(d)
    return isa.program([[a, b]] if d == 0 else [a, b] if d == 1 else [a, d - 1, b], pad=False)


def timing_states(ins: I, keys: list[int]) -> np.ndarray:
    """16 tests per word: random registers, r9 with the products and the accumulator negated, q3 with other masks than q0."""
    s = randomize(blank(TIMED * len(keys)), np.random.default_rng(5))
    put(s, "r0", np.repeat(np.array(keys, np.uint32) | 0x300, TIMED))
    put(s, "r9", np.repeat(np.array(keys, np.uint32) | 0x300 | 1 << 11 | 1 << 12, TIMED))
    thin = np.packbits(np.tile([1, 0, 0, 1, 0, 0, 0, 0], (len(s), 16)), axis=1, bitorder="little")
    for q in range(3):
        put(s, f"q{q}", thin)
    put(s, "q3", np.packbits(np.tile([0, 0, 0, 0, 0, 1, 1, 0], (len(s), 16)), axis=1, bitorder="little"))
    put(s, "srSparse_of", 0)
    return s


def judge_distances(r: Report, role: str, keys: list[int], seen: np.ndarray, ds: Sequence[int], d: int) -> None:
    """seen [distances, tests]: 1 the new value, 0 the old one, -1 neither. From distance d on it is new, before it old, for every word."""
    wrong, texts = 0, []
    v = seen.reshape(len(ds), len(keys), TIMED)
    for j, k in enumerate(keys):
        for i, x in enumerate(ds):
            expected = int(x >= d)
            if not (v[i, j] == expected).all():
                wrong += 1
                got = "new" if (v[i, j] == 1).all() else "old" if (v[i, j] == 0).all() else "mixed"
                texts.append(f"word {name_of(k)}, {x} cycles apart: NPU {got}, expected {'new' if expected else 'old'}")
    r.count(f"{role}: from {d} cycle{'s' * (d > 1)} on in every word", len(ds) * len(keys), wrong, texts)


def keys_of(packed: bool) -> list[int]:
    """The words of the dense MAC (with amode 3, which has no products) or of the compressed one."""
    if packed:
        return SPARSE
    return [k for k in MEASURED if not MODES[k]["sparse"]] + [word(3, 0, 0), word(3, 1, 0)]


@part
def results_after_2_and_6(r: Report) -> None:
    """A product is read by the vec slot 2 cycles later, by the mv slot 6 cycles later, srSparse_of 2 cycles later, in every configuration word."""
    for ins, packed in ((DENSE, False), (PACKED_MAC, True)):
        keys = keys_of(packed)[::r.pick(1, 4)]
        s = timing_states(ins, keys)
        full = machine.run(ins, s)
        for role, (mv, dst, src, reading) in READS.items():
            t = s.copy()
            if reading == "def srSparse_of":
                if not packed:
                    continue
                put(t, "q0", np.full((len(s), 16), 255, np.uint8))
            res = machine.run(ins, t) if reading == "def srSparse_of" else full
            d = documented(ins, reading, mv, reading_of(mv))
            ds = [x for x in range(9) if not (x == 0 and "vec" in role)]
            with Rig() as rig:
                outs = [run(rig, at(ins, mv, x), t) for x in ds]
            seen = []
            for o in outs:
                got, new, old = (np.asarray(get(z, reg)).reshape(len(s), -1) for z, reg in ((o, dst), (res, src), (t, src)))
                seen.append(np.where(~done(o), -1, np.where((got == new).all(1), 1, np.where((got == old).all(1), 0, -1))))
            judge_distances(r, f"{'compressed' if packed else 'dense'}, {role}", keys, np.stack(seen), ds, d)


@part
def operands_read_in_cycle_1_accumulator_in_4(r: Report) -> None:
    """The accumulator, the vectors, masks and configuration word are read at their documented distances, the same in every configuration word."""
    for ins, packed in ((DENSE, False), (PACKED_MAC, True)):
        keys = keys_of(packed)[::r.pick(1, 4)]
        s = timing_states(ins, keys)
        full = machine.run(ins, s)
        for role, (mv, reading) in MOVES.items():
            if (role in ("s2 data", "s2 mask") and not packed) or (role == "s2" and packed):
                continue
            both = machine.run(ins, machine.run(mv, s))
            d = documented(mv, "dst", ins, reading)
            ds = [x for x in range(-4, 8) if not (x == 0 and role == "acc1")]
            with Rig() as rig:
                outs = [run(rig, at(mv, ins, x), s) for x in ds]
            seen = []
            for o in outs:
                got, new, old = (get(z, "dm0") for z in (o, both, full))
                seen.append(np.where(~done(o), -1, np.where((got == new).all(1), 1, np.where((got == old).all(1), 0, -1))))
            # (amode 3 has no products: a change of a vector, a mask or the word shows in no result)
            use = [k for k in keys if k in MODES or not role.startswith("s")]
            cols = np.repeat(np.isin(keys, use), TIMED)
            judge_distances(r, f"{'compressed' if packed else 'dense'}, {role}", use, np.stack(seen)[:, cols], ds, d)

