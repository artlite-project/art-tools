"""The permute instructions of the mv slot: element indices, broadcasts, ``vshuffle`` and its modes, shifts of vectors, selects and register moves.

The simulator (``sim/permute.py``) says what each does; the parts reach what random operands miss, and state the rules also as plain numpy."""

from __future__ import annotations

import re
from itertools import combinations

import numpy as np

from ... import isa
from ...isa.data import load
from ...isa.state import BLOCK, OFF, blank, diff, get, pieces, put
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import machine
from ..code import I
from ..fuzz import fuzz
from ..report import Report, part
from ..sweep import Job, sweep

DEFS = r"VSEL_.*|VSHUFFLE_.*|VSHIFT.*|VBCST.*|VEXTBCST.*|VEXTRACT_.*|VINSERT_.*|VPUSH_.*|VMOV_alu_mv_mv_.*"
FAMILY = [n for n in isa.INS if re.fullmatch(DEFS, n) and not isa.INS[n].get("history")]  # (history: forms that read what an earlier one left)
ALL_ONES = [1 << k for k in range(32)] + [0xFFFFFFFF - j for j in range(64)]  # single bits and the top 64 values
SHUFFLES = ("VSHUFFLE_vec_shuffle_x", "VSHUFFLE_vec_shuffle_bm")


def defs(pattern: str) -> list[str]:
    return [n for n in FAMILY if re.fullmatch(pattern, n)]


def states(n: int, rng: np.random.Generator) -> np.ndarray:
    """At least n random states, a multiple of 16."""
    return fuzz(blank((n + 15) // 16 * 16), rng, ("bits",), np.array([1.0]))


def cyc(values: list[int] | np.ndarray, n: int) -> np.ndarray:
    return np.resize(np.asarray(values, np.int64), n).astype(np.uint32)


# --- element indices and values ------------------------------------------------------------------------------------------------

def index_jobs(item: tuple[str, bool], rng: np.random.Generator) -> list[Job]:
    """Every index of a def: the immediates, or a register's values 0..255, single bits and the top 64 values."""
    name, quick = item
    values = list(range(0, 256, 1 if not quick else 7)) + ALL_ONES
    wide = name.startswith("VEXTRACT_64")
    if name.startswith("VEXTRACT"):
        ops: dict = {"dst": "l2" if wide else "r2", "s1": "x3"}
    elif name.startswith("VINSERT"):
        ops = {"dst": "x1", "s1": "x3", "src": "l2" if name.startswith("VINSERT_64") else "r2"}
    else:
        ops = {"dst": "x1", "s1": "x3"}
    if name.endswith("mIdxImm0"):
        return [Job(I(name, **ops), states(512, rng))]  # (its only index is 0)
    if "_imm" in name:
        return [Job(I(name, **ops, idx=imm), states(16, rng)) for imm in range(64)]
    reg = "r29" if name.startswith("VINSERT") else "r4"
    s = states(2 * len(values), rng)
    put(s, reg, cyc(values, len(s)))
    return [Job(I(name, **ops, idx=reg), s)]


@part
def element_indices(r: Report) -> None:
    """``vextract``, ``vinsert`` and ``vextbcst`` do the same for every immediate index and for index registers 0..255, single bits and the top values."""
    sweep(r, index_jobs, [(n, r.quick) for n in defs(r"VEXTRACT_.*|VEXTBCST_.*|VINSERT_.*(mR29|mIdxImm0).*")], group=r.pick(4, 16))


@part
def index_wrap(r: Report) -> None:
    """The element index of ``vextract``, ``vinsert`` and ``vextbcst`` wraps at the number of elements of the vector."""
    rng = r.rng("wrap")
    cases = []
    for w in (8, 16, 32, 64):
        n = 64 // (w // 8)
        indices = np.array([0, 1, n - 1, n, n + 1, 2 * n + 1, 127, 128, 255, 0x80000000, 0xFFFFFFFF, 0x1000 + n + 3], np.uint32)
        cases.append((w, n, indices))
    with Rig() as rig:
        for w, n, indices in cases:
            size = w // 8
            s = states(len(indices) * 8, rng)
            idx = cyc(indices, len(s))
            data = get(s, "x3")
            at = (idx.astype(np.int64) % n)[:, None] * size + np.arange(size)
            element = np.take_along_axis(data, at, 1)
            describe = lambda i, idx=idx, w=w: f"{w} bits, index {int(idx[i]):#x}"
            put(s, "r4", idx)
            put(s, "vaddSign0", np.zeros(len(s), np.uint32))
            o = run(rig, isa.program([I(f"VEXTRACT_{w}_vec_extract_r_vaddSign0", dst="l2" if w == 64 else "r2", s1="x3", idx="r4")], pad=False), s)
            r.arrays(f"vextract.{w}: the element at index mod {n}", get(o, "l2" if w == 64 else "r2", "u1").reshape(len(s), -1)[:, :size], element, describe)
            o = run(rig, isa.program([I(f"VEXTBCST_{w}_vec_extract_broadcast_r", dst="x1", s1="x3", idx="r4")], pad=False), s)
            r.arrays(f"vextbcst.{w}: the element at index mod {n}", get(o, "x1"), np.tile(element, (1, 64 // size)), describe)
            put(s, "r29", idx)
            o = run(rig, isa.program([I(f"VINSERT_{w}_mR29_insert", dst="x1", s1="x3", src="l2" if w == 64 else "r2", idx="r29")], pad=False), s)
            want = data.copy()
            np.put_along_axis(want, at, get(s, "l2" if w == 64 else "r2", "u1").reshape(len(s), -1)[:, :size], 1)
            r.arrays(f"vinsert.{w}: at index mod {n}", get(o, "x1"), want, describe)


def extension_jobs(name: str, rng: np.random.Generator) -> list[Job]:
    """Every element value through an extension (both signs of the register that says it) or a broadcast."""
    jobs = []
    if name.startswith("VEXTRACT"):
        width = 1 if name.startswith("VEXTRACT_8_") else 2
        count = 1 << 8 * width
        for sign in (0, 1):
            s = states(count, rng)
            v = cyc(np.arange(count), len(s))
            x = np.tile(v.astype(np.uint8 if width == 1 else np.uint16)[:, None], (1, 64 // width))
            put(s, "x3", x.view(np.uint8))
            put(s, f"vaddSign{name[-1]}", np.full(len(s), sign, np.uint32))
            put(s, f"vaddSign{1 - int(name[-1])}", np.full(len(s), 1 - sign, np.uint32))
            imm = "_imm_" in name
            if not imm:
                put(s, "r4", rng.integers(0, 64, len(s)).astype(np.uint32))
            jobs.append(Job(I(name, dst="r2", s1="x3", idx=5 if imm else "r4"), s))
    else:
        s = states(1 << 16, rng)
        put(s, "r2", cyc(np.arange(1 << 16) | (rng.integers(0, 1 << 16, 1 << 16) << 16), len(s)))
        jobs.append(Job(I(name, dst="x1", src="r2"), s))
    return jobs


@part
def extensions(r: Report) -> None:
    """``vextract`` of 8 and 16 bits extends every value by its vaddSign register alone; ``vbroadcast.8 / .16`` take the low bits of the register."""
    names = [*defs(r"VEXTRACT_(8|16)_.*"), "VBCST_8", "VBCST_16"]
    sweep(r, extension_jobs, r.pick(names, [*(n for n in names if "_16" in n and "_r_" in n), "VBCST_8"]))


# --- vshuffle ------------------------------------------------------------------------------------------------------------------

def shuffle_jobs(item: tuple[str, str, str, int], rng: np.random.Generator) -> list[Job]:
    """Every mode value 0..4095 and each mode 0..63 with each single bit above. item: (def, s2, destination, step through the modes)."""
    name, s2, dst, stride = item
    modes = np.concatenate([np.arange(0, 4096, stride)] + [np.arange(64) | 1 << k for k in range(6, 32)])
    s = states(len(modes), rng)
    put(s, "r4", cyc(modes, len(s)))
    return [Job(I(name, dst=dst, s1="x3", s2=s2, mod="r4"), s)]


@part
def shuffle_modes(r: Report) -> None:
    """``vshuffle`` of x and bm registers takes only bits 5..0 of its mode register: modes 0..4095 and every bit above, with two sources and with one."""
    items = [(n, s2, d, r.pick(1, 3)) for n, d in zip(SHUFFLES, ("x1", "bmhl2"), strict=True) for s2 in ("x5", "x3")]
    sweep(r, shuffle_jobs, items)


def transposed(mode: dict, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The result [n, 64] of a named mode on a, b [n, 64], in numpy: a transpose of a rows x columns matrix of elements, or a reversal in groups."""
    n, width = len(a), mode["bits"] // 8
    both = np.concatenate([a, b], 1).reshape(n, 128 // width, width)
    rows, cols = mode["rows"], mode["columns"]
    if mode["kind"] == "flip":
        lanes = 64 // width
        return both[:, :lanes].reshape(n, lanes // rows, rows, width)[:, :, ::-1].reshape(n, 64)
    if rows * cols * mode["bits"] == 1024:
        out = both.reshape(n, rows, cols, width).swapaxes(1, 2).reshape(n, 128)
        return out[:, 64 * mode["half"]:][:, :64]
    pieces_ = 64 // (rows * cols * width)
    return both[:, :pieces_ * rows * cols].reshape(n, pieces_, rows, cols, width).swapaxes(2, 3).reshape(n, 64)


@part
def named_modes(r: Report) -> None:
    """The 56 named ``vshuffle`` modes are one operation: 53 transpose an R x C matrix of w-bit elements, 3 reverse the elements within groups."""
    rng = r.rng("named")
    modes = load("shuffle_modes")["modes"]
    r.equal("named modes", len(modes), 56)
    r.equal("of them transposes, reversals", [sum(m["kind"] == k for m in modes) for k in ("t", "flip")], [53, 3])
    s = states(16, rng)
    put(s, "r4", np.zeros(len(s)))
    code, S = [], []
    for k, _ in enumerate(modes):
        x = s.copy()
        put(x, "r4", np.full(len(x), k, np.uint32))
        S.append(x)
        code.append(isa.program([I("VSHUFFLE_vec_shuffle_x", dst="x1", s1="x3", s2="x5", mod="r4")], pad=False))
    with Rig() as rig:
        o = run(rig, [c for c in code for _ in s], np.concatenate(S))
    a, b = get(s, "x3"), get(s, "x5")
    got = get(o, "x1").reshape(len(modes), len(s), 64)
    r.arrays("one transpose or reversal per mode", got, np.stack([transposed(m, a, b) for m in modes]), lambda k: f"mode {k} {modes[k]['name']}")


@part
def reserved_modes(r: Report) -> None:
    """The reserved ``vshuffle`` modes 56..63 give a's 16-bit lane 0 and zeros above."""
    rng = r.rng("reserved")
    s = states(8 * 16, rng)
    mode = 56 + np.arange(len(s)) % 8
    put(s, "r4", mode.astype(np.uint32))
    with Rig() as rig:
        o = run(rig, isa.program([I("VSHUFFLE_vec_shuffle_x", dst="x1", s1="x3", s2="x5", mod="r4")], pad=False), s)
    want = np.zeros((len(s), 64), np.uint8)
    want[:, :2] = get(s, "x3")[:, :2]
    r.arrays("result", get(o, "x1"), want, lambda i: f"mode {mode[i]}")


def exponent_jobs(item: tuple[str, str, int], rng: np.random.Generator) -> list[Job]:
    """Every mode 0..63 with every value of bits 15..8, and each of the values 0..15 with each other single bit. item: (a, b, step of the modes)."""
    a, b, stride = item
    ex = np.concatenate([np.arange(0, 64 * 256, stride) % 64 | (np.arange(0, 64 * 256, stride) // 64) << 8]
                        + [(np.arange(16) << 8 | rng.integers(0, 64, 16)) | 1 << k for k in (6, 7, *range(12, 32))])
    s = states(len(ex), rng)
    put(s, "r4", cyc(ex, len(s)))
    return [Job(I("VSHUFFLE_vec_shuffle_ex", dst="ex1", s1=a, s2=b, mod="r4"), s)]


@part
def exponent_shuffle(r: Report) -> None:
    """``vshuffle`` of ex registers moves mantissas and exponents as modes say, for every mode (bits 5..0) with every value of bits 15..8."""
    sweep(r, exponent_jobs, [(a, b, r.pick(1, 7)) for a, b in (("ex3", "ex5"), ("ex4", "ex4"))])


@part
def exponent_selector(r: Report) -> None:
    """The exponents of ``vshuffle`` on ex registers are chosen by mode bits 15..8 alone: 0..11 pick a permutation of a's and b's, 12..255 a's."""
    rng = r.rng("selector")
    table = np.array(load("shuffle_modes")["exponents"])
    s = states(64 * r.pick(256, 32), rng)
    n = len(s)
    low, high = np.arange(n) % 64, np.arange(n) // 64 % 256 if not r.quick else (np.arange(n) // 64 * 8) % 256
    put(s, "r4", (low | high << 8).astype(np.uint32))
    with Rig() as rig:
        o = run(rig, isa.program([I("VSHUFFLE_vec_shuffle_ex", dst="ex1", s1="ex3", s2="ex5", mod="r4")], pad=False), s)
    both = np.concatenate([get(s, reg, "u1") for reg in ("el3", "eh3", "el5", "eh5")], 1)
    got = np.concatenate([get(o, "el1", "u1"), get(o, "eh1", "u1")], 1)
    which = np.where(high < len(table), high, 0)
    r.equal("permutations of the exponents: a's, b's and ten of two inputs", [len(table), len({tuple(t) for t in table.tolist()})], [12, 12])
    r.arrays("exponents", got, np.take_along_axis(both, table[which], 1), lambda i: f"mode {low[i]}, selector {high[i]}")


# --- broadcast and shuffle -----------------------------------------------------------------------------------------------------

def bcstshfl_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    """item: (def, step through the mode values)."""
    name, stride = item
    if name.startswith("VEXT"):
        s = states(64 * 64, rng)
        put(s, "r29", cyc(np.arange(64), len(s)))
        put(s, "r4", (np.arange(len(s)) // 64).astype(np.uint32))
        return [Job(I(name, dst="x1", s1="x3", idx="r4", mod="r29"), s)]
    modes = np.concatenate([np.arange(0, 256, stride)] + [np.arange(64) | 1 << k for k in range(8, 32)])
    dst = "bmlh1" if name.endswith("_bm") else "x1"
    s = states(2 * len(modes), rng)
    put(s, "r29", cyc(modes, len(s)))
    return [Job(I(name, dst=dst, src="l2" if name.startswith("VBCSTSHFL_64") else "r2", mod="r29"), s)]


@part
def broadcast_shuffles(r: Report) -> None:
    """``vbroadcast`` and ``vextbroadcast`` with a shuffle mode do the same for every mode, width, destination kind and, of the latter, every index."""
    sweep(r, bcstshfl_jobs, [(n, r.pick(1, 3)) for n in defs(r"VBCSTSHFL_.*|VEXTBCSTSHFL_.*")], group=r.pick(2, 4))


@part
def shuffle_of_broadcast(r: Report) -> None:
    """A broadcast-and-shuffle shuffles the broadcast with zeros, not with a second copy of the broadcast."""
    rng = r.rng("zeros")
    modes = load("shuffle_modes")["modes"]
    with Rig() as rig:
        for w in (8, 16, 32, 64):
            size = w // 8
            s = states(len(modes), rng)
            put(s, "r29", np.arange(len(s), dtype=np.uint32) % len(modes))
            src = "l2" if w == 64 else "r2"
            o = run(rig, isa.program([I(f"VBCSTSHFL_{w}_vec_broadcast_shuffle_x", dst="x1", src=src, mod="r29")], pad=False), s)
            v = np.tile(get(s, src, "u1").reshape(len(s), -1)[:, :size], (1, 64 // size))
            want = np.stack([transposed(modes[k % len(modes)], v[k][None], np.zeros((1, 64), np.uint8))[0] for k in range(len(s))])
            r.arrays(f"vbroadcast.{w}", get(o, "x1"), want, lambda k: f"mode {k % len(modes)}")
            if w == 8:
                continue
            put(s, "r4", np.arange(len(s), dtype=np.uint32) % (64 // size))
            o = run(rig, isa.program([I(f"VEXTBCSTSHFL_{w}", dst="x1", s1="x3", idx="r4", mod="r29")], pad=False), s)
            at = (np.arange(len(s)) % (64 // size))[:, None] * size + np.arange(size)
            v = np.tile(np.take_along_axis(get(s, "x3"), at, 1), (1, 64 // size))
            want = np.stack([transposed(modes[k % len(modes)], v[k][None], np.zeros((1, 64), np.uint8))[0] for k in range(len(s))])
            r.arrays(f"vextbroadcast.{w}", get(o, "x1"), want, lambda k: f"mode {k % len(modes)}")


# --- shifts, selects -----------------------------------------------------------------------------------------------------------

AMOUNTS = [(1 << k) + j for k in range(8, 32) for j in (1, 5, 63)]
EDGES = [62, 63, 64, 65, 127, 128, 129]


def shift_jobs(item: tuple[int, int], rng: np.random.Generator) -> list[Job]:
    """item: (the step of vshift.align, or -1 for vshift; step through the small amounts)."""
    step, stride = item
    if step < 0:
        amounts = [*range(0, 1024, stride), *EDGES, *ALL_ONES, *AMOUNTS]
        s = states(len(amounts), rng)
        put(s, "r4", cyc(amounts, len(s)))
        return [Job(I("VSHIFT", d="x1", s1="x3", s2="x5", shift="r4"), s)]
    align = [*range(0, 200, stride), *EDGES, *ALL_ONES, *AMOUNTS]
    s = states(len(align), rng)
    put(s, "r30", cyc(align, len(s)))
    put(s, "s2", np.full(len(s), step, np.uint32))
    return [Job(I("VSHIFT_ALIGN", d="x1", s1="x3", pre="s2", s2="x5", shift="r30"), s)]


@part
def shifts(r: Report) -> None:
    """``vshift`` and ``vshift.align`` do the same for every amount around the ranges and, of the latter, for all 64 values of the step register."""
    sweep(r, shift_jobs, [(step, r.pick(1, 5)) for step in (-1, *range(0, 64, r.pick(1, 7)))], group=r.pick(8, 4))


def shifted(a: np.ndarray, b: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """Bytes amount .. amount + 63 of a || b || zeros, all zeros from an amount of 128 on."""
    cat = np.concatenate([a, b, np.zeros((len(a), 64), np.uint8)], 1)
    at = np.minimum(amount.astype(np.int64), 128)[:, None] + np.arange(64)
    return np.where(amount[:, None] < 128, np.take_along_axis(cat, at, 1), 0)


@part
def shift_amounts(r: Report) -> None:
    """``vshift``'s amount is the whole 32-bit register, unsigned: no wrap, an amount of 128 and above gives zeros."""
    rng = r.rng("amount")
    amounts = np.array([0, 1, 63, 64, 65, 127, 128, 129, 191, 192, 255, 256, 257, 384, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFC0, 0xFFFFFFFF, 0x10000040],
                       np.uint32)
    s = states(len(amounts) * 8, rng)
    amount = cyc(amounts, len(s))
    put(s, "r4", amount)
    with Rig() as rig:
        o = run(rig, isa.program([I("VSHIFT", d="x1", s1="x3", s2="x5", shift="r4")], pad=False), s)
    r.arrays("result", get(o, "x1"), shifted(get(s, "x3"), get(s, "x5"), amount), lambda i: f"amount {int(amount[i]):#x}")


@part
def shift_align_steps(r: Report) -> None:
    """``vshift.align``: only bits 2..0 of the step count; 1..4 shift a down by 2, 4, 8 or 16 bytes and append b below 64, all others act as ``vshift``."""
    rng = r.rng("align")
    amounts = np.array([0, 1, 2, 7, 16, 31, 32, 48, 62, 63, 64, 100, 128, 200, 0xFFFFFFFF, 0x80000000], np.uint32)
    steps = np.array([*range(64), 0xFFFFFFFF, 0xFFFFFFF9, 0x80000002, 100], np.uint32)
    s = states(len(amounts) * len(steps), rng)
    step, amount = np.repeat(steps, len(amounts))[:len(s)], cyc(amounts, len(s))
    put(s, "s2", step)
    put(s, "r30", amount)
    with Rig() as rig:
        o = run(rig, isa.program([I("VSHIFT_ALIGN", d="x1", s1="x3", pre="s2", s2="x5", shift="r30")], pad=False), s)
    a, b = get(s, "x3"), get(s, "x5")
    low = (step & 7).astype(np.int64)
    aligned = (low >= 1) & (low <= 4) & (amount < 64)
    lanes = np.arange(64)
    down = np.where(aligned, 2 << np.minimum(low, 4), 0).astype(np.uint32)
    x = shifted(a, np.zeros_like(a), down)
    n = amount.astype(np.int64)[:, None]
    joined = np.where(lanes < 64 - n, x, np.take_along_axis(b, np.clip(lanes - (64 - n), 0, 63), 1))
    want = np.where(aligned[:, None], joined, shifted(a, b, amount))
    r.arrays("result", get(o, "x1"), want, lambda i: f"step {int(step[i]):#x}, byte count {int(amount[i]):#x}")


def select_jobs(width: int, rng: np.random.Generator) -> list[Job]:
    """Walking ones and zeros through the mask, and each bit above its width."""
    bits = 64 if width == 8 else 32
    masks = np.array([0, (1 << bits) - 1] + [1 << k for k in range(bits)] + [(1 << bits) - 1 ^ 1 << k for k in range(bits)], np.uint64)
    s = states(len(masks), rng)
    reg = "l10" if width == 8 else "r20"
    put(s, reg, np.resize(masks, len(s)).astype(np.uint64 if width == 8 else np.uint32))
    return [Job(I(f"VSEL_{width}", d="x1", s1="x3", s2="x5", sel=reg), s)]


@part
def select_masks(r: Report) -> None:
    """``vsel`` takes element k from s2 if bit k of its mask register is set, for every single bit and every single zero of the register."""
    sweep(r, select_jobs, [8, 16, 32])


def move_jobs(name: str, rng: np.random.Generator) -> list[Job]:
    """Every source and every destination register of a move."""
    ops = {o["name"]: isa.CLASSES[o["class"]] for o in isa.INS[name]["operands"]}
    src, dst = ops["src"], ops["dst"]
    jobs = []
    for k in range(max(len(src), len(dst))):
        jobs.append(Job(I(name, dst=dst[k % len(dst)], src=src[k % len(src)]), states(64, rng)))
        jobs.append(Job(I(name, dst=dst[(k + 1) % len(dst)], src=src[k % len(src)]), states(16, rng)))
    return jobs


@part
def moves(r: Report) -> None:
    """Every ``vmov`` copies from each of its source registers into each of its destination registers."""
    sweep(r, move_jobs, [n for n in defs(r"VMOV_.*") if any(o["name"] == "src" for o in isa.INS[n]["operands"])], group=r.pick(2, 4))


def overlaps(ins: isa.I) -> tuple[str, ...]:
    """The pairs of operands that share register bytes (equal registers, or one inside the other)."""
    regs = {k: set().union(*(range(o, o + n) for o, n in pieces(v))) for k, v in ins.ops.items() if isinstance(v, str)}
    return tuple(f"{a}{'=' if regs[a] == regs[b] else '&'}{b}" for a, b in combinations(sorted(regs), 2) if regs[a] & regs[b])


def register_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    """item: (def, random operand choices searched for overlaps): every register in every operand's place, and up to 4 choices of each kind of overlap."""
    name, tries = item
    kinds = {o["name"]: isa.CLASSES[o["class"]] for o in isa.INS[name]["operands"] if o["class"] in isa.CLASSES}
    chosen = [I(name, **{**isa.random_ops(name, rng), op: reg}) for op, regs in kinds.items() for reg in regs]
    seen: dict[tuple[str, ...], int] = {}
    for _ in range(tries):
        ins = I(name, **isa.random_ops(name, rng))
        o = overlaps(ins)
        if o and seen.get(o, 0) < 4:
            seen[o] = seen.get(o, 0) + 1
            chosen.append(ins)
    jobs = []
    for ins in chosen:
        s = states(32, rng)
        if name in machine.SETUP:
            machine.SETUP[name](ins, s, rng)
        jobs.append(Job(ins, s))
    return jobs


@part
def operand_registers(r: Report) -> None:
    """Every instruction of the permute family does the same with every register in each operand's place and with operands that share registers."""
    sweep(r, register_jobs, [(n, r.pick(6000, 100)) for n in FAMILY], group=r.pick(4, 8))


# --- the cycle of the operands -------------------------------------------------------------------------------------------------

AT = 256  # where in the test's memory window the new value of a vector register is loaded from
SPARE = "r9"  # no case uses it: its place in the state block holds the new value of a scalar register, in reach of the scalar load


def writer(dst: str, slot: str) -> isa.I:
    """Slot "lda": a load of register ``dst`` from the test's memory window (sp is the end of the test's block); "mv": a move."""
    if slot == "mv":
        return I("VMOV_alu_mv_mv_x", dst=dst, src="x6") if dst.startswith("x") else I("MOV_alu_mv_mv_mv_scl", dst=dst, src=SPARE)
    if dst.startswith("x"):
        return I("VLDA_dmx_lda_x_spill", dst=dst, imm=AT - BLOCK)
    return I("LDA_dms_lda_spill", dst=dst, imm=OFF[SPARE][0] - BLOCK)


PROBES: tuple[tuple[str, str, str, dict, int | None], ...] = (  # what, instruction, operand, the values set before, the writer's new value (None: a vector)
    ("vshuffle s1", "shuffle", "x2", {"r1": 22}, None), ("vshuffle mode", "shuffle", "r1", {"r1": 22}, 23),
    ("vshift s1", "shift", "x2", {"r1": 0}, None), ("vshift s2", "shift", "x4", {"r1": 64}, None), ("vshift amount", "shift", "r1", {"r1": 0}, 64),
    ("vshift.align s1", "align", "x2", {"r30": 0, "s1": 1}, None), ("vshift.align s2", "align", "x4", {"r30": 63, "s1": 1}, None),
    ("vshift.align amount", "align", "r30", {"r30": 0, "s1": 1}, 63), ("vshift.align step", "align", "s1", {"r30": 0, "s1": 1}, 3),
    ("vextbcst s1", "ext", "x2", {"r1": 3}, None), ("vextbcstshfl s1", "extshfl", "x2", {"r1": 3, "r29": 0}, None))
PROBED = {"shuffle": ("VSHUFFLE_vec_shuffle_x", {"dst": "x0", "s1": "x2", "s2": "x4", "mod": "r1"}), "shift": ("VSHIFT", {"d": "x0", "s1": "x2", "s2": "x4", "shift": "r1"}),
          "align": ("VSHIFT_ALIGN", {"d": "x0", "s1": "x2", "pre": "s1", "s2": "x4", "shift": "r30"}),
          "ext": ("VEXTBCST_16_vec_extract_broadcast_r", {"dst": "x0", "s1": "x2", "idx": "r1"}),
          "extshfl": ("VEXTBCSTSHFL_16", {"dst": "x0", "s1": "x2", "idx": "r1", "mod": "r29"})}
DISTANCES = range(9)  # NOP cycles between the writer and the instruction


def first_seen(ins: isa.I, target: str, move: isa.I) -> int:
    """The number of bundles between a writer and ``ins`` from which the written value of ``target`` is read, from the instruction data."""
    role = next(k for k, v in ins.ops.items() if v == target)
    read, net = isa.cycles(ins.name, ins.ops)[role]
    out = isa.cycles(move.name, move.ops)["dst"]
    bypass = int(net != "" and net == out[1])
    return max(0, (out[0] or 1) - bypass - (read or 1))


@part
def operand_cycles(r: Report) -> None:
    """``vshift`` and ``vshift.align`` read s1, s2 and the amount in cycle 1, forwarded from the mv slot; ``vextbcstshfl``'s s1 has no forwarding."""
    rng = r.rng("cycles")
    start = blank(16)
    for reg in ("x2", "x4", "x6"):
        put(start, reg, rng.integers(0, 256, (16, 64), np.uint8))
    with Rig() as rig:
        for what, kind, target, base, value in PROBES:
            name, ops = PROBED[kind]
            ins = I(name, **ops)
            s = start.copy()
            for reg, v in base.items():
                put(s, reg, np.full(16, v, np.uint32))
            if value is None:
                s[:, AT:AT + 64] = get(s, "x6")
            else:
                put(s, SPARE, np.full(16, value, np.uint32))
            old = machine.run(ins, s)
            fresh = s.copy()
            put(fresh, target, get(s, "x6") if value is None else np.full(16, value, np.uint32))
            fresh = machine.run(ins, fresh)
            put(old, target, get(fresh, target) if value is None else np.full(16, value, np.uint32))  # (the writer's value lands in both)
            assert diff(old, fresh), (what, "the value does not matter")
            for slot in ("lda", "mv") if target != "s1" else ("mv",):
                move = writer(target, slot)
                seen = []
                for d in DISTANCES:
                    h = run(rig, isa.program([move, *([d] if d else []), ins], pad=False), s)
                    seen.append("new" if not diff(h, fresh) else "old" if not diff(h, old) else "other")
                first = first_seen(ins, target, move)
                r.equal(f"{what}, written by the {slot} slot: the value by distance", seen, ["old" if d < first else "new" for d in DISTANCES])
        # the step register: not read after its cycle
        ins = I("VSHIFT_ALIGN", **PROBED["align"][1])
        s = start.copy()
        put(s, "r30", np.zeros(16, np.uint32))
        put(s, "s1", np.ones(16, np.uint32))
        put(s, SPARE, np.full(16, 3, np.uint32))
        for what, code, step in (("a mov of the step one bundle before is read", [I("MOV_alu_mv_mv_mv_scl", dst="s1", src=SPARE), ins], 3),
                                 ("one bundle after is not", [ins, I("MOV_alu_mv_mv_mv_scl", dst="s1", src=SPARE)], 1)):
            x = s.copy()
            put(x, "s1", np.full(16, step, np.uint32))
            h = run(rig, isa.program(code, pad=False), s)
            r.arrays(what, get(h, "x0"), get(machine.run(ins, x), "x0"), lambda i: f"test {i}")
