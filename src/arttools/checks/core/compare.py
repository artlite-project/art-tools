"""The vector add / compare unit of the mv slot: integer add and subtract, the compares, min / max and their relatives on 8, 16 and 32-bit lanes,
the bf16 compares and min / max, the bitwise and / or.

A comparison mask has lane i in bit i and 0 in the bits above the lane count. The reserved size code 3 of these instructions splits carries at 16 bits
and selects per byte. The parts compare whole states with the simulator on every pair of values that fits, and on all 2**32 pairs of halfwords
through loops on the cores that hash their results."""

from __future__ import annotations

import itertools

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import blank, done, get, put
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import machine
from ..fuzz import fuzz
from ..report import Report, part
from ..sweep import Job, sweep
from ..work import spread

MOV = "MOV_alu_mv_mv_mv_scl"
SELECT = ("VMAX_LT", "VMIN_GE", "VSUB_LT", "VSUB_GE", "VMAXDIFF_LT")
WIDTHS = ("8", "16", "32")
FAMILY = [f"{n}_{w}" for n in ("VADD", "VSUB", "VADDSUB") for w in WIDTHS] + ["VBAND", "VBOR", "VLT_bf16", "VGE_bf16", "VMAX_LT_bf16", "VMIN_GE_bf16"]
FAMILY += [f"{n}_{w}_vaddSign{k}" for n in (*SELECT, "VLT", "VGE", "VABS_GTZ") for w in WIDTHS for k in "01"]
FAMILY += [f"{n}{w}" for n in ("VEQZ_", "VNEG_GTZ_", "VBNEG_LTZ_s") for w in WIDTHS]
FAMILY += ["VADDSUB_sz3", "VNEG_GTZ_sz3", "VBNEG_LTZ_sz3"] + [f"{n}_sz3_vaddSign{k}" for n in (*SELECT, "VABS_GTZ") for k in "01"]


def operands(name: str) -> set[str]:
    return {o["name"] for o in isa.INS[name]["operands"]}


def instruction(name: str, **ops: str) -> I:
    """The def on x10 and x11 with the destination x0; its choosable mask in r18 (16 and 32-bit lanes) or l5 (8-bit lanes), sel in r24 or l12."""
    wide = "_8" not in name
    defaults = {"d": "x0", "s1": "x10", "s2": "x11", "sel": "r24" if wide else "l12"}
    if name.startswith(("VLT", "VGE", "VEQZ")):
        defaults["cmp"] = "r18" if wide else "l5"
    have = operands(name)
    return I(name, **{k: v for k, v in (defaults | ops).items() if k in have})


class Snippet:
    """Instructions, and after each one that writes a fixed mask register, a copy of the mask to registers of its own."""

    def __init__(self) -> None:
        self.code: list = []
        self.copies = 0
        self.dst = 0

    def add(self, name: str, **ops: str) -> None:
        if "d" in operands(name):
            ops["d"] = f"x{self.dst}"
            self.dst += 1
        self.code.append(instruction(name, **ops))
        fixed = [o for o in isa.INS[name]["operands"] if o["name"] == "cmp" and o["class"] in ("mL8m", "mR16_vcompare")]
        if fixed:
            self.code.append(2)
            for src in ("r16", "r17")[:2 if fixed[0]["class"] == "mL8m" else 1]:
                self.code.append(I(MOV, dst=f"r{self.copies}", src=src))
                self.copies += 1


def binary(w: str, k: int) -> list:
    """Every def of two vectors with lanes of w bits whose vaddSign is k."""
    s = Snippet()
    for n in ("VADD", "VSUB", "VADDSUB"):
        s.add(f"{n}_{w}")
    for n in SELECT:
        s.add(f"{n}_{w}_vaddSign{k}")
    s.add(f"VLT_{w}_vaddSign{k}", cmp="l5" if w == "8" else "r18")
    s.add(f"VGE_{w}_vaddSign{k}", cmp="l6" if w == "8" else "r19")
    if w == "8":
        s.add("VBAND")
        s.add("VBOR")
    return s.code


def size3(k: int) -> list:
    s = Snippet()
    s.add("VADDSUB_sz3")
    for n in SELECT:
        s.add(f"{n}_sz3_vaddSign{k}")
    return s.code


def one_source(k: int) -> list:
    s = Snippet()
    for w in (*WIDTHS, "sz3"):
        s.add(f"VABS_GTZ_{w}_vaddSign{k}", s2="x10")
    for w in (*WIDTHS, "sz3"):
        s.add((f"VNEG_GTZ_{w}" if k == 0 else f"VBNEG_LTZ_s{w}" if w != "sz3" else "VBNEG_LTZ_sz3"), s2="x10")
    return s.code


def states(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, *, sign: int, k: int) -> np.ndarray:
    """Random registers with x10 = a, x11 = b, random sel masks, vaddSign<k> = sign and the other one its inverse, which the defs of k ignore."""
    s = fuzz(blank(len(a)), rng)
    put(s, "x10", a)
    put(s, "x11", b)
    for r in ("r24", "r25"):
        put(s, r, rng.integers(0, 1 << 32, len(a), np.uint32))
    put(s, f"vaddSign{k}", sign)
    put(s, f"vaddSign{1 - k}", 1 - sign)
    return s


def rows(v: np.ndarray, per: int) -> np.ndarray:
    """A flat array as [n, per], the last row filled with zeros."""
    return np.concatenate([v, np.zeros(-len(v) % per, v.dtype)]).reshape(-1, per)


# --- every byte, every halfword against edges -------------------------------------------------------------------------------------------------------

def int8_jobs(item: tuple[int, int, int], rng: np.random.Generator) -> list[Job]:
    k, sign, inverted = item
    g = np.arange(1 << 16)
    a, b = rows((g >> 8).astype(np.uint8), 64), rows((g & 255).astype(np.uint8), 64)
    s = states(a, b, rng, sign=sign, k=k)
    sel = np.random.default_rng(k).integers(0, 256, (len(a), 8), np.uint8)
    put(s, "l12", ~sel if inverted else sel)
    return [Job(binary("8", k), s, f"8-bit lanes, vaddSign{k}")]


@part
def every_int8_pair(r: Report) -> None:
    """All pairs of byte values through every def with 8-bit lanes, signed and unsigned, vaddsub with both operations in every lane."""
    sweep(r, int8_jobs, list(itertools.product((0, 1), (0, 1), (0, 1))))


def specials16(seed: int) -> np.ndarray:
    edge = [0, 1, 2, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF, 0x100, 0x101, 0x7F00, 0x7F7F, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0x807F, 0x8080, 0xFF00,
            0xFF7F, 0xFF80, 0xFFFE, 0xFFFF]
    return np.concatenate([np.array(edge, np.uint16), np.random.default_rng(seed).integers(0, 1 << 16, 64 - len(edge), np.uint16)])


CHUNK = 4096  # tests of one job


def int16_jobs(item: tuple[str, int, int, int, int, int], rng: np.random.Generator) -> list[Job]:
    """(snippet, k, sign, operands swapped, chunk, seed): every halfword against the 64 specials."""
    kind, k, sign, swapped, chunk, seed = item
    j = np.arange(chunk * CHUNK * 32, (chunk + 1) * CHUNK * 32)
    a, b = (j % 65536).astype(np.uint16).reshape(-1, 32), specials16(seed)[j // 65536].reshape(-1, 32)
    if swapped:
        a, b = b, a
    code = binary("16", k) if kind == "16" else size3(k)
    return [Job(code, states(a, b, rng, sign=sign, k=k), f"{'16-bit lanes' if kind == '16' else 'size code 3'}, vaddSign{k}")]


@part
def halfwords_against_edges(r: Report) -> None:
    """Every halfword against 64 edge and random halfwords, both ways round, signed and unsigned, in the 16-bit and size code 3 defs."""
    seed = int(r.rng("specials").integers(1 << 32))
    items = itertools.product(("16", "sz3"), (0, 1), (0, 1), (0, 1), range(0, 64 * 65536 // (32 * CHUNK), r.pick(1, 16)))
    sweep(r, int16_jobs, [(*x, seed) for x in items])


def specials32(seed: int) -> np.ndarray:
    """1000 words with carries, borrows and sign changes."""
    e = {0, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF}
    for k in range(32):
        e |= {(1 << k) + d & 0xFFFFFFFF for d in (-1, 0, 1)} | {-(1 << k) + d & 0xFFFFFFFF for d in (-1, 0, 1)}
    edges = (0, 1, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF)
    e |= {hi << 16 | lo for hi in edges for lo in edges}
    rng = np.random.default_rng(seed)
    while len(e) < 1000:
        e |= set(rng.integers(0, 1 << 32, 1000 - len(e), np.uint64).tolist())
    return np.array(sorted(e), np.uint32)


CLOSE = 1 << 19


def pairs32(seed: int, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pair number ``at``: all pairs of the 1000 words, then 2**19 pairs that are close."""
    sp = specials32(seed)
    n = len(sp)
    j = np.minimum(at, n * n + CLOSE - 1)
    rng = np.random.default_rng([seed, 1])
    near = rng.integers(0, 1 << 32, CLOSE, np.uint32)
    other = near + (rng.integers(-2, 3, CLOSE) << rng.integers(0, 31, CLOSE)).astype(np.uint32)
    first = j < n * n
    return (np.where(first, sp[np.where(first, j // n, 0)], near[np.where(first, 0, j - n * n)]),
            np.where(first, sp[np.where(first, j % n, 0)], other[np.where(first, 0, j - n * n)]))


def int32_jobs(item: tuple[str, int, int, int, int], rng: np.random.Generator) -> list[Job]:
    kind, k, sign, chunk, seed = item
    a, b = pairs32(seed, np.arange(chunk * CHUNK * 16, (chunk + 1) * CHUNK * 16))
    code = binary("32", k) if kind == "32" else size3(k)
    s = states(a.reshape(-1, 16), b.reshape(-1, 16), rng, sign=sign, k=k)
    return [Job(code, s, f"{'32-bit lanes' if kind == '32' else 'size code 3'}, vaddSign{k}")]


@part
def words_with_carries(r: Report) -> None:
    """All pairs of 1000 words with carries, borrows and sign changes, and 2**19 close pairs, in the 32-bit and size code 3 defs."""
    seed = int(r.rng("specials").integers(1 << 32))
    chunks = -(-(1000 * 1000 + CLOSE) // (16 * CHUNK))
    items = itertools.product(("32", "sz3"), (0, 1), (0, 1), range(0, chunks, r.pick(1, 8)))
    sweep(r, int32_jobs, [(*x, seed) for x in items])


def one_source_jobs(item: tuple[str, int, int, int], rng: np.random.Generator) -> list[Job]:
    what, k, sign, seed = item
    if what == "values":
        a = rows(np.concatenate([np.arange(1 << 16, dtype=np.uint16), specials32(seed).view(np.uint16)]), 32)
        return [Job(one_source(k), states(a, a, rng, sign=sign, k=k), f"one source, vaddSign{k}")]
    s = Snippet()
    for j, w in enumerate(WIDTHS):
        s.add(f"VEQZ_{w}", cmp="l5" if w == "8" else f"r{20 + j}", s2="x10")
    if what == "zeros":  # (zero lanes at every place: the halfwords above are mostly nonzero)
        a = rng.integers(0, 256, (16384, 64), np.uint8) * (rng.random((16384, 64)) < rng.random((16384, 1)))
        a = a.astype(np.uint8)
    else:
        a = rows(np.arange(1 << 16, dtype=np.uint16), 32)
    return [Job(s.code, states(a, a, rng, sign=sign, k=k), "veqz")]


@part
def every_halfword_of_one_source(r: Report) -> None:
    """Every halfword, so every byte, and the 1000 words through abs_gtz, neg_gtz, bneg_ltz and eqz."""
    seed = int(r.rng("specials").integers(1 << 32))
    items = [("values", k, sign, seed) for k in (0, 1) for sign in (0, 1)] + [("eqz", 0, 0, seed), ("zeros", 0, 0, seed)]
    sweep(r, one_source_jobs, items)


def specials_bf16(seed: int) -> np.ndarray:
    """320 bf16 values of every class."""
    e = [s << 15 | x << 7 | f for s in (0, 1) for x in (0, 1, 2, 63, 126, 127, 128, 129, 191, 253, 254, 255) for f in (0, 1, 2, 63, 64, 126, 127)]
    return np.concatenate([np.array(e, np.uint16), np.random.default_rng(seed).integers(0, 1 << 16, 320 - len(e), np.uint16)])


def bf16_code() -> list:
    s = Snippet()
    s.add("VMAX_LT_bf16")
    s.add("VMIN_GE_bf16")
    s.add("VLT_bf16", cmp="r18")
    s.add("VGE_bf16", cmp="r19")
    return s.code


def bf16_jobs(item: tuple[int, int, int], rng: np.random.Generator) -> list[Job]:
    """(operands swapped, chunk, seed): every value against the 320 specials, itself, its neighbours and itself with one bit flipped."""
    swapped, chunk, seed = item
    sp = specials_bf16(seed)
    j = np.arange(chunk * CHUNK * 32, (chunk + 1) * CHUNK * 32)
    j = np.minimum(j, (len(sp) + 19) * 65536 - 1)
    every = (j % 65536).astype(np.uint16)
    other = j // 65536
    near = np.stack([every, every + np.uint16(1), every - np.uint16(1), *(every ^ np.uint16(1 << b) for b in range(16))])
    y = np.where(other < len(sp), sp[np.minimum(other, len(sp) - 1)], near[np.maximum(other - len(sp), 0), np.arange(len(j))])
    a, b = every.reshape(-1, 32), y.reshape(-1, 32)
    if swapped:
        a, b = b, a
    return [Job(bf16_code(), states(a, b, rng, sign=0, k=0), "bf16")]


@part
def bf16_values_against_every_class(r: Report) -> None:
    """Every bf16 value against 320 of every class, itself, its neighbours and itself with a bit flipped, both ways round: lt, ge, max and min."""
    seed = int(r.rng("specials").integers(1 << 32))
    chunks = -(-(320 + 19) * 65536 // (32 * CHUNK))
    sweep(r, bf16_jobs, [(s, c, seed) for s in (0, 1) for c in range(0, chunks, r.pick(1, 16))])


def sel_jobs(w: str, rng: np.random.Generator) -> list[Job]:
    one = np.uint64(1) << np.arange(64, dtype=np.uint64)
    one = np.concatenate([one, ~one, np.array([0, 0xFFFFFFFFFFFFFFFF], np.uint64)])
    x, y = (rng.integers(0, 256, (len(one), 64), np.uint8) for _ in range(2))
    s = states(x, y, rng, sign=0, k=0)
    put(s, "r24", one.astype(np.uint32))
    put(s, "r25", (one >> np.uint64(32)).astype(np.uint32))
    return [Job(instruction(f"VADDSUB_{w}"), s)]


@part
def every_bit_of_sel(r: Report) -> None:
    """Every bit of vaddsub's sel alone set and alone clear; vaddsub with size code 3 ignores the sel field."""
    sweep(r, sel_jobs, list(WIDTHS))
    s = states(*(r.rng("x").integers(0, 256, (256, 64), np.uint8) for _ in range(2)), r.rng("y"), sign=0, k=0)
    code = [isa.program([I("VADDSUB_sz3", field << 6, d="x0", s1="x10", s2="x11")], pad=False) for field in range(16) for _ in range(16)]
    with Rig() as rig:
        o = run(rig, code, s)
    r.states("vaddsub with size code 3, all 16 values of the sel field", s, o, machine.run(I("VADDSUB_sz3", d="x0", s1="x10", s2="x11"), s))


def family_jobs(name: str, rng: np.random.Generator) -> list[Job]:
    n = 2048
    s = fuzz(blank(n), rng)
    ops = isa.random_ops(name, rng)
    return [Job(I(name, **ops), s)]


@part
def every_definition(r: Report) -> None:
    """All 87 definitions of the unit on random states, with random registers."""
    r.equal("the definitions of the unit", len(FAMILY), 87)
    sweep(r, family_jobs, FAMILY[::r.pick(1, 4)], group=4)


# --- all 2**32 pairs --------------------------------------------------------------------------------------------------------------------------------

class Pairs:
    """All 2**32 pairs of halfwords through a group of defs. A core takes the values v of s2 in turn and runs s1 through all 65536 values,
    v + 32 k + lane, in 2048 steps; every result goes into a hash that a difference in one step always changes: h = 3 h + d in every halfword of a
    vector, h = 0x01000193 h + mask for a mask. The host computes the same hashes from the simulator's functions.

    With one source (s2 alone) the values are words: s2 = (v << 16) + 16 k + lane in 4096 steps."""

    PER = 128  # values v of a core's dispatch
    AT = 256  # where the hashes start in the data memory
    K = 0x01000193

    def __init__(self, names: tuple[str, ...]):
        """names: at most 6 defs that write a vector and 8 that write a mask."""
        self.names = names
        self.words = "s1" not in operands(names[0])
        self.steps, self.lane = (4096, np.uint32) if self.words else (2048, np.uint16)
        self.vec = [n for n in names if "d" in operands(n)]
        self.cmp = [n for n in names if "cmp" in operands(n)]
        assert len(self.vec) <= 6 and len(self.cmp) <= 8
        self.size = 64 * (len(self.vec) + 1)  # bytes of a value's record: the vectors' hashes, then 16 words for the masks'

    def instruction(self, name: str) -> I:
        fields = {o["name"]: o["class"] for o in isa.INS[name]["operands"]}
        ops = {"d": "x4", "s1": "x0", "s2": "x0" if self.words else "x1", "cmp": "r18" if len(isa.CLASSES[fields.get("cmp", "OP_mXm")]) > 1 else "r16"}
        return I(name, **{k: v for k, v in ops.items() if k in fields})

    def program(self) -> bytes:
        def aligned(items: list) -> bytes:
            b = isa.program(items, pad=False)
            return b + isa.program([-len(b) % 16 // 2], pad=False)

        # x2: the lanes' numbers, x3: the number of lanes in every lane; the first v is in the word at 128, the signedness behind it
        head = aligned([
            I("MOVXM", dst="p0", i=0x70000), I("MOVXM", dst="p1", i=0x70000 + self.AT), I("MOVXM", dst="p2", i=0x70000 + 128),
            I("MOVXM", dst="r11", i=self.K), I("MOVXM", dst="r25", i=self.PER), I("MOVXM", dst="r14", i=16),
            I("VLDA_dmx_lda_x_idx_imm", dst="x2", ptr="p0", imm=0), I("VLDA_dmx_lda_x_idx_imm", dst="x3", ptr="p0", imm=64),
            I("LDA_dms_lda_idx_imm", dst="r10", ptr="p2", imm=0), I("LDA_dms_lda_idx_imm", dst="r12", ptr="p2", imm=4), 8,
            I(MOV, dst="vaddSign0", src="r12"), I(MOV, dst="vaddSign1", src="r12"), 2])
        add = "VADD_32" if self.words else "VADD_16"
        bcst = [I("LSHL", d0="r13", s0="r10", s1="r14"), 1, I("VBCST_32", dst="x1", src="r13")] if self.words else [I("VBCST_16", dst="x1", src="r10")]
        outer: list = [*bcst, 2, I(add, d="x0", s1="x2", s2="x1"), I("MOVXM", dst="r24", i=self.steps)]
        outer += [I("VSUB_16", d=f"x{6 + k}", s1="x3", s2="x3") for k in range(len(self.vec))]
        outer += [I("MOVX_alu_cg", dst=f"r{k}", i=0) for k in range(len(self.cmp))] + [2]
        inner: list = []
        for n in self.names:
            ins = self.instruction(n)
            inner += [ins, 2]
            if n in self.vec:
                h = f"x{6 + self.vec.index(n)}"
                inner += [I("VADD_16", d="x5", s1=h, s2=h), 2, I("VADD_16", d=h, s1="x5", s2=h), 2, I("VADD_16", d=h, s1=h, s2="x4"), 2]
            if n in self.cmp:
                h = f"r{self.cmp.index(n)}"
                inner += [I("MUL", d0=h, s0=h, s1="r11"), 3, I("ADD_alu_r_rr", d0=h, s0=h, s1=ins.ops["cmp"]), 1]
        inner += [I(add, d="x0", s1="x0", s2="x3"), I("ADD_add_r_ri", d0="r24", s0="r24", imm=-1), 2]
        tail: list = [2, *[I("VST_dmx_sts_x_pstm_nrm_imm", src=f"x{6 + k}", ptr="p1", imm=64) for k in range(len(self.vec))],
                      *[I("ST_dms_sts_pstm_nrm_imm", src=f"r{k}", ptr="p1", imm=4) for k in range(len(self.cmp))],
                      *[I("ST_dms_sts_pstm_nrm_imm", src="r10", ptr="p1", imm=4) for _ in range(16 - len(self.cmp))],
                      I("ADD_add_r_ri", d0="r10", s0="r10", imm=1), I("ADD_add_r_ri", d0="r25", s0="r25", imm=-1), 2]
        at_outer = len(head)
        outer_b = aligned(outer)
        at_inner = at_outer + len(outer_b)
        inner_b = aligned([*inner, I("JNZ", s0="r24", i=at_inner), 5])
        tail_b = aligned([*tail, I("JNZ", s0="r25", i=at_outer), 5])
        end = at_inner + len(inner_b) + len(tail_b)
        return head + outer_b + inner_b + tail_b + aligned([I("J_lng", i=end), 5])

    def npu(self, rig: Rig, first: int, sign: int) -> np.ndarray:
        """The records of the 32 * PER values from ``first`` on: uint8 [32 * PER, size]."""
        data = np.zeros((32, 192), np.uint8)
        lanes = 64 // np.dtype(self.lane).itemsize
        data[:, :64] = np.arange(lanes, dtype=self.lane).view(np.uint8)
        data[:, 64:128] = np.full(lanes, lanes, self.lane).view(np.uint8)
        data[:, 128:132] = (first + self.PER * np.arange(32, dtype=np.uint32))[:, None].view(np.uint8)
        data[:, 132:136] = np.full((32, 1), sign, np.uint32).view(np.uint8)
        code = np.tile(np.frombuffer(self.program(), np.uint8), (32, 1))
        return rig.run_array(code, data, out_at=self.AT, out_len=self.PER * self.size, cycles=1 << 26).reshape(32 * self.PER, self.size).copy()

    def host(self, v0: int, count: int, sign: int) -> np.ndarray:
        """The records that the simulator gives for ``count`` values of s2 from v0 on: uint8 [count, size]."""
        v = (v0 + np.arange(count, dtype=np.uint32))[:, None, None]
        a = (np.arange(1 << 16, dtype=np.uint32).reshape(1, self.steps, -1) + (v << 16 if self.words else v)).astype(self.lane).reshape(count * self.steps, -1)
        b = np.broadcast_to(v, (count, self.steps, 32)).astype(np.uint16).reshape(-1, 32)
        signs = np.full(len(a), sign, np.uint32)
        m = Registers({"x0": a, "x1": b, "vaddSign0": signs, "vaddSign1": signs})
        out = np.zeros((count, self.size), np.uint8)
        p3 = np.array([pow(3, self.steps - 1 - k, 1 << 16) for k in range(self.steps)], np.uint16)
        pk = np.array([pow(self.K, self.steps - 1 - k, 1 << 32) for k in range(self.steps)], np.uint32)
        for n in self.names:
            ins = self.instruction(n)
            machine.OPS[n](m, machine.Ins(ins))
            if n in self.vec:
                k = 64 * self.vec.index(n)
                d = m.get("x4", np.uint16).reshape(count, self.steps, 32)
                out[:, k:k + 64] = (d * p3[None, :, None]).sum(1, dtype=np.uint16).view(np.uint8)
            if n in self.cmp:
                k = 64 * len(self.vec) + 4 * self.cmp.index(n)
                d = m.get(str(ins.ops["cmp"]), np.uint32).reshape(count, self.steps)
                out[:, k:k + 4] = (d * pk).sum(1, dtype=np.uint32)[:, None].view(np.uint8)
        out[:, 64 * len(self.vec) + 4 * len(self.cmp):] = np.repeat(v[:, 0].astype(np.uint32), 16 - len(self.cmp), 1).view(np.uint8)
        return out


class Registers:
    """The part of the simulator's machine that the functions of this unit use, on the registers alone: a hundred times less to copy."""

    def __init__(self, regs: dict[str, np.ndarray]):
        self.regs = regs
        self.n = len(next(iter(regs.values())))

    def get(self, reg: str, dtype: type = np.uint32) -> np.ndarray:
        a = self.regs[reg]
        return a if a.ndim == 1 else a.view(dtype)

    def __setitem__(self, reg: str, v: np.ndarray) -> None:
        self.regs[reg] = np.ascontiguousarray(v)


def host_job(job: tuple[tuple[str, ...], int, int]) -> np.ndarray:
    names, v, sign = job
    return Pairs(names).host(v, 16, sign)


def all_pairs(r: Report, names: tuple[str, ...], what: str) -> None:
    """The NPU's hashes of the results of all pairs against the simulator's; quick: 1 in 16 of the blocks of 4096 values of s2."""
    p = Pairs(names)
    signs = (0, 1) if any("vaddSign" in n for n in names) else (0,)
    chunk = 32 * p.PER
    starts = [(sign, v) for sign in signs for v in range(0, 1 << 16, chunk)][r.pick(0, 5)::r.pick(1, 16)]
    hardware = []
    for sign, v in starts:
        with Rig() as rig:
            hardware.append(p.npu(rig, v, sign))
    jobs = [(names, w, sign) for sign, v in starts for w in range(v, v + chunk, 16)]
    simulated = spread(host_job, jobs)
    for (sign, v), hw in zip(starts, hardware, strict=True):
        sim = np.concatenate([next(simulated) for _ in range(chunk // 16)])
        bad = np.flatnonzero((hw != sim).any(1))
        texts = []
        if len(bad):
            j = bad[0]
            at = np.flatnonzero(hw[j] != sim[j])
            which = sorted({p.vec[b // 64] if b < 64 * len(p.vec) else p.cmp[(b - 64 * len(p.vec)) // 4] for b in at.tolist() if b < 64 * len(p.vec) + 4 * len(p.cmp)})
            texts = [f"the hashes of {what} {v + j:#x} differ, for {', '.join(which)}"]
        r.count(f"values of {what} from {v:#x} on, vaddSign {sign}", chunk, len(bad), texts)


@part
def every_pair_of_bf16(r: Report) -> None:
    """All 2**32 pairs of bf16 values through lt, ge, max and min."""
    all_pairs(r, ("VMAX_LT_bf16", "VMIN_GE_bf16", "VLT_bf16", "VGE_bf16"), "s2")


def signed16(k: int) -> tuple[str, ...]:
    return tuple(f"{n}_16_vaddSign{k}" for n in (*SELECT, "VLT", "VGE"))


@part
def every_pair_of_halfwords_register_0(r: Report) -> None:
    """All 2**32 pairs of halfwords, signed and unsigned, through the 16-bit compares and selections that read vaddSign0."""
    all_pairs(r, signed16(0), "s2")


@part
def every_pair_of_halfwords_register_1(r: Report) -> None:
    """All 2**32 pairs of halfwords, signed and unsigned, through the 16-bit compares and selections that read vaddSign1."""
    all_pairs(r, signed16(1), "s2")


@part
def every_pair_of_halfwords_added(r: Report) -> None:
    """All 2**32 pairs of halfwords through vadd.16 and vsub.16."""
    all_pairs(r, ("VADD_16", "VSUB_16"), "s2")


def selections_sz3(k: int) -> tuple[str, ...]:
    return tuple(f"{n}_sz3_vaddSign{k}" for n in SELECT) + ("VADDSUB_sz3",) * k


@part
def every_pair_of_halfwords_size_3_register_0(r: Report) -> None:
    """All 2**32 pairs of halfwords through the selections with size code 3 that read vaddSign0."""
    all_pairs(r, selections_sz3(0), "s2")


@part
def every_pair_of_halfwords_size_3_register_1(r: Report) -> None:
    """All 2**32 pairs of halfwords through the selections with size code 3 that read vaddSign1, and its vaddsub."""
    all_pairs(r, selections_sz3(1), "s2")


@part
def every_word_of_one_source(r: Report) -> None:
    """All 2**32 words through the 32-bit abs_gtz, neg_gtz, bneg_ltz and eqz."""
    all_pairs(r, ("VABS_GTZ_32_vaddSign0", "VABS_GTZ_32_vaddSign1", "VNEG_GTZ_32", "VBNEG_LTZ_s32", "VEQZ_32"), "a word's upper half")


# --- what single inputs do --------------------------------------------------------------------------------------------------------------------------

def together(cases: list[tuple[list, np.ndarray]]) -> list[np.ndarray]:
    """For each (instructions, states) the states after the instructions, two NOPs apart; all in one run of the NPU."""
    code = [c for x, s in cases for c in [isa.program([z for i in x for z in (i, 2)], pad=False)] * len(s)]
    with Rig() as rig:
        out = run(rig, code, np.concatenate([s for _, s in cases]))
    return np.split(out, np.cumsum([len(s) for _, s in cases])[:-1])


def npu(code: list, s: np.ndarray) -> np.ndarray:
    return together([(code, s)])[0]


def pair_states(a: np.ndarray, b: np.ndarray, **regs: int) -> np.ndarray:
    """States with x10 = a and x11 = b (flat arrays, their lanes' type as theirs), the rest 0 but ``regs``."""
    per = 64 // a.dtype.itemsize
    s = blank(len(rows(a, per)))
    put(s, "x10", rows(a, per))
    put(s, "x11", rows(b, per))
    for reg, v in regs.items():
        put(s, reg, v)
    return s


def lane_bits(o: np.ndarray, reg: str, lanes: int, count: int) -> np.ndarray:
    """The first ``count`` bits of a mask register over the tests."""
    return np.unpackbits(get(o, reg).reshape(len(o), -1).view(np.uint8), axis=1, bitorder="little")[:, :lanes].reshape(-1)[:count].astype(bool)


@part
def bf16_order(r: Report) -> None:
    """bf16 values are ordered as sign and magnitude: -0 < +0, denormals count by value; with a NaN lt and ge are false and max and min give s1."""
    nan, qnan = 0x7F81, 0xFFC0
    cases = [(0x8000, 0x0000, 1, 0), (0x0000, 0x8000, 0, 1), (0x8000, 0x8000, 0, 1), (0x0001, 0x0002, 1, 0), (0x8002, 0x8001, 1, 0),
             (0x007F, 0x0080, 1, 0), (0x0001, 0x0000, 0, 1), (0x8001, 0x8000, 1, 0), (nan, 0x3F80, 0, 0), (0x3F80, nan, 0, 0), (nan, nan, 0, 0),
             (qnan, 0x7F80, 0, 0), (0xFF80, qnan, 0, 0), (0x3F80, 0x4000, 1, 0), (0xBF80, 0xC000, 0, 1)]
    a = np.array([c[0] for c in cases], np.uint16)
    b = np.array([c[1] for c in cases], np.uint16)
    s = pair_states(a, b)
    o = npu([instruction("VLT_bf16", cmp="r18"), instruction("VGE_bf16", cmp="r19"), instruction("VMAX_LT_bf16", d="x0"), I(MOV, dst="r20", src="r16"),
             instruction("VMIN_GE_bf16", d="x1")], s)
    text = lambda j: f"a {cases[j][0]:#06x}, b {cases[j][1]:#06x}"
    r.arrays("vlt.bf16", lane_bits(o, "r18", 32, len(cases)), np.array([c[2] for c in cases], bool), text)
    r.arrays("vge.bf16", lane_bits(o, "r19", 32, len(cases)), np.array([c[3] for c in cases], bool), text)
    lt, ge = np.array([c[2] for c in cases], bool), np.array([c[3] for c in cases], bool)
    r.arrays("vmax_lt.bf16 takes s2 where s1 < s2, else s1", get(o, "x0", np.uint16).reshape(-1)[:len(cases)], np.where(lt, b, a), text)
    r.arrays("vmin_ge.bf16 takes s2 where s1 >= s2, else s1", get(o, "x1", np.uint16).reshape(-1)[:len(cases)], np.where(ge, b, a), text)
    r.arrays("no status flag is written", get(o, "srFPFlags"), np.zeros(len(s), np.uint32))


@part
def maxdiff_wraps(r: Report) -> None:
    """vmaxdiff_lt does not saturate: a difference of signed lanes past the lane's maximum wraps to a negative value; its mask is exact."""
    cases = []
    for w, t in (("8", np.int8), ("16", np.int16), ("32", np.int32)):
        lo, hi = int(np.iinfo(t).min), int(np.iinfo(t).max)
        a = np.array([hi, 100, lo, hi, -100, lo], t)
        b = np.array([lo, -100, hi, -1, 100, lo], t)
        cases.append((w, t, a, b, ([instruction(f"VMAXDIFF_LT_{w}_vaddSign0"), I(MOV, dst="r20", src="r16")], pair_states(a, b, vaddSign0=1))))
    for (w, t, a, b, _), o in zip(cases, together([c[-1] for c in cases]), strict=True):
        exact = a.astype(np.int64) - b.astype(np.int64)
        expected = np.where(exact < 0, 0, exact).astype(t)
        text = lambda j, a=a, b=b: f"a {a[j]}, b {b[j]}"
        r.arrays(f"{w}-bit: the difference wraps", get(o, "x0", t).reshape(-1)[:len(a)], expected, text)
        r.arrays(f"{w}-bit: the mask says a < b", lane_bits(o, "r20", 512 // int(w), len(a)), exact < 0, text)


@part
def crsat_changes_nothing(r: Report) -> None:
    """crSat has no effect on any definition of the unit: the same states with each of its 4 values."""
    n = r.pick(256, 64)
    rng = r.rng("states")
    names = FAMILY[::r.pick(1, 3)]
    s = fuzz(blank(n), rng)
    code, inputs = [], []
    for name in names:
        ins = isa.program([I(name, **isa.random_ops(name, rng))], pad=False)
        for sat in range(4):
            t = s.copy()
            put(t, "crSat", sat)
            code += [ins] * n
            inputs.append(t)
    with Rig() as rig:
        o = run(rig, code, np.concatenate(inputs))
    o = o.reshape(len(names), 4, n, -1)
    for name, v in zip(names, o, strict=True):
        v = v.copy()
        finished = np.logical_and.reduce([done(x) for x in v])
        for x in v:
            put(x, "crSat", 0)
        differs = (v[1:] != v[0]).any((0, 2)) | ~finished
        r.count(f"{name}: the same for every crSat", n, int(differs.sum()), [f"test {int(np.flatnonzero(differs)[0])} depends on crSat"] if differs.any() else [])


@part
def masks_of_32_bit_lanes(r: Report) -> None:
    """The 16 lanes of 32 bits set bits 0 to 15 of their mask register and clear bits 16 to 31."""
    names = [n for n in FAMILY if "_32" in n or n.startswith("VBNEG_LTZ_s32")]
    names = [n for n in names if "cmp" in operands(n)]
    rng = r.rng("states")
    n = r.pick(256, 64)
    cases = []
    for name in names:
        ins = instruction(name)
        reg = str(ins.ops.get("cmp", "r16"))
        s = fuzz(blank(n), rng)
        put(s, "x10", rng.integers(-2, 3, (n, 16), np.int32))
        put(s, "x11", rng.integers(-2, 3, (n, 16), np.int32))
        put(s, reg, 0xFFFFFFFF)
        cases.append(([ins], s))
    for name, ([ins], _), o in zip(names, cases, together(cases), strict=True):
        reg = str(ins.ops.get("cmp", "r16"))
        m = get(o, reg)
        r.count(f"{name}: bits 16 to 31 of {reg} are 0", n, int((m >> 16 != 0).sum()), [f"mask {int(v):#010x}" for v in m[m >> 16 != 0][:2]])
        r.equal(f"{name}: a mask of lanes 0 to 15", bool((m & 0xFFFF).any()), True)


@part
def size_3_splits_carries_at_16_bits(r: Report) -> None:
    """With size code 3 adds and subtracts split carries at 16 bits and select per byte: 0 in byte 0 of a word, the halves' compare in byte 1."""
    n = r.pick(512, 64)
    rng = r.rng("states")
    a, b = (rng.integers(0, 256, (n, 64), np.uint8) for _ in range(2))
    sel = rng.integers(0, 1 << 32, n, np.uint32)
    halves = lambda x: x.view(np.uint16)
    diff = (halves(a) - halves(b)).view(np.uint8)
    for sign in (0, 1):
        s = fuzz(blank(n), rng)
        for reg, v in (("x10", a), ("x11", b), ("r24", sel), ("vaddSign0", sign), ("r16", 0xDEADBEEF), ("r17", 0x12345678), ("r18", 0x0BADF00D)):
            put(s, reg, v)
        lane = np.arange(64) % 4
        wide = np.int16 if sign else np.uint16
        word = np.int32 if sign else np.uint32
        low = np.repeat(a.view(wide) < b.view(wide), 2, 1)
        full = np.repeat(a.view(word) < b.view(word), 4, 1)
        lt = np.where(lane == 0, False, np.where(lane == 1, low, full))
        expected = {"VADDSUB_sz3": (halves(a) + halves(b)).view(np.uint8), "VSUB_LT_sz3_vaddSign0": diff, "VSUB_GE_sz3_vaddSign0": diff,
                    "VMAXDIFF_LT_sz3_vaddSign0": np.where(lt, 0, diff), "VMAX_LT_sz3_vaddSign0": np.where(lt, b, a),
                    "VMIN_GE_sz3_vaddSign0": np.where(lt | (lane == 0), a, b)}
        outs = together([([instruction(name)], s) for name in expected])
        for (name, want), o in zip(expected.items(), outs, strict=True):
            text = lambda j, a=a, b=b: f"a {a[j, :4].tolist()}, b {b[j, :4].tolist()}"
            r.arrays(f"{name}, vaddSign {sign}", get(o, "x0", np.uint8), want.astype(np.uint8), text)
            for reg, keep in (("r16", 0xDEADBEEF), ("r17", 0x12345678), ("r18", 0x0BADF00D)):
                r.arrays(f"{name}: writes no mask to {reg}", get(o, reg), np.full(n, keep, np.uint32))


@part
def size_3_changes_nothing_elsewhere(r: Report) -> None:
    """Size code 3 of vadd, vsub, vlt, vge and veqz changes no register."""
    flips = {"VADD_32": 1 << 7, "VSUB_32": 1 << 7, "VEQZ_32": 1 << 12, **{f"{n}_32_vaddSign{k}": 1 << 6 for n in ("VLT", "VGE") for k in "01"}}
    rng = r.rng("states")
    s = fuzz(blank(r.pick(4096, 512)), rng)
    code = [isa.program([I(name, bit, **isa.random_ops(name, rng))], pad=False) for name, bit in flips.items() for _ in range(len(s))]
    with Rig() as rig:
        out = run(rig, code, np.concatenate([s] * len(flips)))
    for name, o in zip(flips, np.split(out, len(flips)), strict=True):
        r.states(f"{name} with size code 3", s, o, s)


@part
def gtz_transforms_every_lane(r: Report) -> None:
    """vneg_gtz negates and vbneg_ltz inverts every lane; only the mask depends on the sign."""
    cases = []
    for w, t in (("8", np.int8), ("16", np.int16), ("32", np.int32)):
        lo, hi = int(np.iinfo(t).min), int(np.iinfo(t).max)
        a = np.array([0, 1, -1, lo, hi, 5, -5, 7], t)
        for name, op, flag in ((f"VNEG_GTZ_{w}", np.negative, a > 0), (f"VBNEG_LTZ_s{w}", np.invert, a < 0)):
            code = [instruction(name, s2="x10"), I(MOV, dst="r20", src="r16")]
            cases.append((name, w, a, op(a.astype(np.int64)).astype(t), flag, (code, pair_states(a, a))))
    for (name, w, a, want, flag, _), o in zip(cases, together([c[-1] for c in cases]), strict=True):
        text = lambda j, a=a: f"lane value {a[j]}"
        r.arrays(f"{name}: every lane", get(o, "x0", a.dtype.type).reshape(-1)[:len(a)], want, text)
        r.arrays(f"{name}: the mask", lane_bits(o, "r20", 512 // int(w), len(a)), flag, text)


@part
def abs_of_a_negative_float(r: Report) -> None:
    """vabs_gtz.32 takes the absolute value of the integer: -1.0, 0xbf800000, becomes 0x40800000, which is 4.0."""
    a = np.array([0xBF800000, 0xC0000000, 0x3F800000, 0x80000000], np.uint32)
    s = pair_states(a, a, vaddSign0=1)
    o = npu([instruction("VABS_GTZ_32_vaddSign0", s2="x10")], s)
    r.arrays("vabs_gtz.32 of fp32 bits, signed", get(o, "x0", np.uint32)[0, :4], np.array([0x40800000, 0x40000000, 0x3F800000, 0x80000000], np.uint32),
             lambda j: f"of {int(a[j]):#010x}")


# --- cycles -----------------------------------------------------------------------------------------------------------------------------------------

@part
def veqz_reads_in_cycle_1(r: Report) -> None:
    """veqz.16 and veqz.32 read s2 in cycle 1, as veqz.8 does: a new s2 written by a move or a load is seen after its documented distance."""
    writers = {"a move": I("VMOV_alu_mv_mv_x", dst="x1", src="x2"), "a load": I("VLDA_dmx_lda_x_idx_imm", dst="x1", ptr="p0", imm=0)}
    ds = range(1, 13)
    for w in WIDTHS:
        veqz = I(f"VEQZ_{w}", cmp="l13" if w == "8" else "r26", s2="x1")
        s = blank(16 * len(ds))
        put(s, "x1", np.full((len(s), 64), 1, np.uint8))
        put(s, "p0", 0x70000 + 4096 * (np.arange(len(s)) % 16))
        for what, writer in writers.items():
            written = isa.cycles(writer.name, writer.ops)["dst"]
            read = isa.cycles(veqz.name, veqz.ops)["s2"]
            assert written[0] is not None and read[0] is not None
            first = written[0] - read[0] + 1 - bool(written[1] and written[1] == read[1])
            code = [isa.program([writer, *([d - 1] if d > 1 else []), veqz], pad=False) for d in ds for _ in range(16)]
            with Rig() as rig:
                o = run(rig, code, s)
            seen = get(o, str(veqz.ops["cmp"])).reshape(len(ds), 16, -1)[:, :, 0] != 0  # (all lanes are zero once the new value arrives)
            expected = np.array([[d >= first] * 16 for d in ds])
            r.arrays(f"veqz.{w} after {what}: seen from {first} cycle{'s' * (first > 1)} on", seen, expected, lambda j: f"{ds[j]} cycles apart")


# --- combinations -----------------------------------------------------------------------------------------------------------------------------------

@part
def xor_difference_and_saturating_add(r: Report) -> None:
    """a ^ b = (a | b) - (a & b); |a - b| is vsub_lt, then vaddsub from 0 with its mask; min(a + b, 255) = ~vmaxdiff_lt(~a, b)."""
    g = np.arange(1 << 16)
    a, b = (g >> 8).astype(np.uint8), (g & 255).astype(np.uint8)
    x, y, sx, sy = (v.astype(np.int64) for v in (a, b, a.view(np.int8), b.view(np.int8)))
    cases = {
        "a ^ b": ([I("VBOR", d="x0", s1="x10", s2="x11"), I("VBAND", d="x1", s1="x10", s2="x11"), I("VSUB_8", d="x2", s1="x0", s2="x1")], 0, a ^ b),
        "|a - b| unsigned": ([I("VSUB_LT_8_vaddSign0", d="x0", s1="x10", s2="x11"), I("VADDSUB_8", d="x2", s1="x9", s2="x0", sel="l8")], 0, abs(x - y)),
        "|a - b| signed": ([I("VSUB_LT_8_vaddSign0", d="x0", s1="x10", s2="x11"), I("VADDSUB_8", d="x2", s1="x9", s2="x0", sel="l8")], 1, abs(sx - sy)),
        "min(a + b, 255)": ([I("VBNEG_LTZ_s8", d="x0", s2="x10"), I("VMAXDIFF_LT_8_vaddSign0", d="x1", s1="x0", s2="x11"),
                             I("VBNEG_LTZ_s8", d="x2", s2="x1")], 0, np.minimum(x + y, 255)),
    }
    for what, (code, sign, want) in cases.items():
        s = pair_states(a, b, vaddSign0=sign)
        o = npu(code, s)
        r.arrays(f"{what} on all pairs of bytes", get(o, "x2", np.uint8).reshape(-1), want.astype(np.uint8), lambda j, a=a, b=b: f"a {a[j]}, b {b[j]}")


@part
def nan_test_and_replacement(r: Report) -> None:
    """vge.bf16 x, x is 0 exactly for a NaN; vmin_ge.bf16 or vmax_lt.bf16 with a constant in s1 replace a NaN by it."""
    v = np.arange(1 << 16, dtype=np.uint16)
    nan = (v & 0x7FFF) > 0x7F80
    c = np.full_like(v, 0x4000)
    s = pair_states(v, c)
    o = npu([I("VGE_bf16", cmp="r20", s1="x10", s2="x10"), I("VMIN_GE_bf16", d="x0", s1="x11", s2="x10")], s)
    r.arrays("vge.bf16 x, x", lane_bits(o, "r20", 32, len(v)), ~nan, lambda j: f"x {int(v[j]):#06x}")
    got = get(o, "x0", np.uint16).reshape(-1)
    r.arrays("vmin_ge.bf16 c, x for a NaN x", got[nan], c[nan], lambda j: f"x {int(v[nan][j]):#06x}")
    o = npu([I("VMAX_LT_bf16", d="x0", s1="x11", s2="x10")], s)
    got = get(o, "x0", np.uint16).reshape(-1)
    r.arrays("vmax_lt.bf16 c, x for a NaN x", got[nan], c[nan], lambda j: f"x {int(v[nan][j]):#06x}")


@part
def bf16_equality_from_the_integer_ones(r: Report) -> None:
    """vsub.16 then veqz.16 is equality of the bits: it differs from le & ge only for NaNs with equal bits; both say that -0 is not +0."""
    v = np.arange(1 << 16, dtype=np.uint16)
    others = np.array([0, 0x8000, 0x7F80, 0xFF80, 0x7F81, 0xFFC0, 0x7FC0, 0xFFFF, 1, 0x8001, 0x7F, 0x807F, 0x80, 0x3F80, 0xBF80, 0x7F7F], np.uint16)
    others = np.concatenate([others, r.rng("values").integers(0, 1 << 16, r.pick(7, 1), np.uint16)])
    a = np.concatenate([v] * (len(others) + 1))
    b = np.concatenate([v, *(np.full_like(v, o) for o in others)])
    s = pair_states(a, b)
    code = [I("VSUB_16", d="x0", s1="x10", s2="x11"), I("VEQZ_16", cmp="r20", s2="x0"), I("VGE_bf16", cmp="r18", s1="x10", s2="x11"),
            I("VGE_bf16", cmp="r19", s1="x11", s2="x10")]
    o = npu(code, s)
    eq = lane_bits(o, "r20", 32, len(a))
    ieee = lane_bits(o, "r18", 32, len(a)) & lane_bits(o, "r19", 32, len(a))
    nan = (a & 0x7FFF) > 0x7F80
    text = lambda j: f"a {int(a[j]):#06x}, b {int(b[j]):#06x}"
    r.arrays("vsub.16, veqz.16 is equality of the bits", eq, a == b, text)
    zeros = ((a | b) & 0x7FFF) == 0
    r.arrays("they differ for NaNs with equal bits alone", eq != ieee, nan & (a == b), text)
    r.equal("le & ge is false for -0 against +0", bool(ieee[zeros & (a != b)].any()), False)

