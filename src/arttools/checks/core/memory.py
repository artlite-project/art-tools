"""The vector load and store FIFOs and the parallel lookups ``vldb.4x*``: the bytes at every position, the streams that instruction sequences make of
them, the cycle of every register, and the stalls of the lookups.

A load FIFO's position register (r24 / r25) counts the valid bytes in the FIFO, the store FIFO's (r26) holds minus the bytes that wait; the simulator
(``sim/fifo.py``) says what each instruction does with them. The parts here show it on the NPU, and each fact also as a plain rule of its own."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ... import isa
from ...isa.state import AUX, MEM, OFF, blank, get, put, window
from ...npu.harness import run
from ...npu.rig import DM, Rig
from ...sim import fifo, machine
from ...sim.memory import lookup_start
from ..cases import Case
from ..code import COUNTER, I
from ..fuzz import fuzz
from ..report import Report, compare, part
from ..sweep import Job, sweep

M32 = 0xFFFFFFFF
FORMS = r"(normal_pop|fifo_1d_pop|2D|3D)"
POPS = [n for n in isa.INS if re.fullmatch(r"VLD[AB]_POP_\d+_" + FORMS, n)]
LOADS = [*POPS, "VLDA_FILL_512", "VLDB_FILL_512"]
PUSHES = [f"VST_PUSH_{w}" for w in (512, 544, 576)]
FLUSHES = [f"VST_FLUSH_512_{f}" for f in ("normal_flush", "fifo_1d_flush", "2D", "3D")]
LOOKUPS = [f"VLDB_4x{w}_{h}" for w in (16, 32, 64) for h in ("lo", "hi")]
NAME = {512: "x", 544: "ex", 576: "ex", 640: "qx", 704: "qex"}  # the destination of a pop or the source of a push of a width


def high(bits: int) -> list[int]:
    """Values of a position register above its position: single bits and all ones."""
    return [1 << b for b in range(bits, 32)] + [M32 << bits & M32, 0xFFF00000]


def bits_states(n: int, rng: np.random.Generator) -> np.ndarray:
    """At least n random states, a multiple of 16."""
    return fuzz(blank((n + 15) // 16 * 16), rng, ("bits",), np.array([1.0]))


def line_at(n: int) -> np.ndarray:
    """A line in each test's window."""
    return window(np.arange(n)) + 256


def operands(name: str) -> dict:
    return Case(name, rng=np.random.default_rng(len(name))).ops


def cyc(values: list[int] | np.ndarray, n: int) -> np.ndarray:
    return np.resize(np.asarray(values, np.int64), n)


# --- every position: the NPU against the simulator ------------------------------------------------------------------------------

def pop_jobs(item: tuple[str, bool], rng: np.random.Generator) -> list[Job]:
    """Every position with every pointer offset, then every bit above the position. item: (def, quick)."""
    name, quick = item
    ops = operands(name)
    positions = np.array([0, 1, 31, 63, 64, 65, 100, 127, 128, 129, 191, 192, 193, 254, 255, 32] if quick else range(256))
    offsets = np.array([0, 1, 31, 32, 33, 60, 62, 63] if quick else range(64))
    above = high(8)
    plain = len(positions) * len(offsets)
    s = bits_states(plain + len(above) * len(positions), rng)
    n = len(s)
    k = np.arange(n)
    pos = np.where(k < plain, positions[k // len(offsets) % len(positions)], positions[k % len(positions)] | cyc(np.repeat(above, len(positions)), n))
    off = np.where(k < plain, offsets[k % len(offsets)], cyc([0, 1, 63], n))
    put(s, ops["pos"], pos.astype(np.uint32))
    put(s, ops["ptr"], ((line_at(n) + off - (pos & 0xFFF00)) & 0xFFFFF).astype(np.uint32))  # (the line stays in the window)
    return [Job(I(name, **ops), s)]


@part
def load_positions(r: Report) -> None:
    """The 42 fills and pops of the load FIFOs do the same at every position of the position register and every offset of the pointer."""
    sweep(r, pop_jobs, [(n, r.quick) for n in LOADS])


def window_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    """``vldb.fillx`` / ``vldb.popx`` with every value of r30's bits 8..0 and every pointer offset. item: (def, values of r30)."""
    name, values = item
    ops = operands(name)
    s = bits_states(64 * values, rng)
    k = np.arange(len(s))
    step = (k >> 6) % values if values == 512 else (k >> 6) * 37 % 512
    put(s, "r30", (step | (rng.integers(0, 1 << 23, len(s)) << 9)).astype(np.uint32))
    put(s, ops["ptr"], (line_at(len(s)) + (k & 63)).astype(np.uint32))
    return [Job(I(name, **ops), s)]


@part
def window_configurations(r: Report) -> None:
    """``vldb.fillx`` and ``vldb.popx`` do the same for every value of r30's mask and step (bits 8..0) at every offset of the pointer."""
    sweep(r, window_jobs, [(n, r.pick(512, 32)) for n in ("VLDB_FILLX_512", "VLDB_POPX_512")])


def store_jobs(item: tuple[str, list[int], int], rng: np.random.Generator) -> list[Job]:
    """item: (def, offsets of pointer + r26 in the line, step through r26's bits 8..0)."""
    name, offsets, stride = item
    ops = operands(name)
    positions = np.arange(0, 512, stride) if stride == 1 else np.unique(np.concatenate([np.arange(0, 512, stride), [0, 1, 2, 3, 4, 64, 320, 447, 509, 510, 511]]))
    m, above = len(offsets), high(9)
    plain = len(positions) * m
    s = bits_states(plain + len(above) * 4, rng)
    n = len(s)
    k = np.arange(n)
    pos = np.where(k < plain, positions[k // m % len(positions)], cyc([0, 1, 320, 511], n) | cyc(np.repeat(above, 4), n))
    off = np.where(k < plain, cyc(offsets, n), 9)
    put(s, ops["avail"], pos.astype(np.uint32))
    put(s, ops["ptr"], ((line_at(n) + off - pos) & 0xFFFFF).astype(np.uint32))  # (pointer + position is in the line)
    return [Job(I(name, **ops), s)]


@part
def push_positions(r: Report) -> None:
    """The pushes of 512, 544 and 576 bits do the same for every value of r26's bits 8..0 and above, at every offset of pointer + r26 in its line."""
    sweep(r, store_jobs, [(n, list(range(r.pick(64, 8))), r.pick(1, 5)) for n in PUSHES])


@part
def flush_positions(r: Report) -> None:
    """The four forms of ``vst.flush`` do the same for every value of r26's bits 8..0 and above, at eight offsets of pointer + r26 in its line."""
    sweep(r, store_jobs, [(n, [0, 1, 4, 31, 32, 60, 62, 63], r.pick(1, 5)) for n in FLUSHES])


def lookup_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    """item: (def, tests / 64)."""
    name, blocks = item
    ops = operands(name)
    s = bits_states(64 * blocks, rng)
    n = len(s)
    k = np.arange(n)
    lanes = window(np.arange(n))[:, None] + 64 * rng.integers(0, 12, (n, 8)) + rng.integers(0, 64, (n, 8))
    lanes = (lanes & ~63) | ((k[:, None] + 9 * np.arange(8)) & 63)
    lanes |= np.where(rng.random((n, 8)) < 0.5, rng.integers(0, 1 << 12, (n, 8)) << 20, 0)
    put(s, str(ops["src"]), lanes.astype(np.uint32))
    return [Job(I(name, **ops), s)]


@part
def lookup_addresses(r: Report) -> None:
    """The six ``vldb.4x*`` read the right bytes for every value of the low six address bits in every lane, random bits above bit 19 included."""
    sweep(r, lookup_jobs, [(n, r.pick(64, 4)) for n in LOOKUPS], group=r.pick(1, 6))


# --- single facts of the positions --------------------------------------------------------------------------------------------

def fresh_states(n: int, rng: np.random.Generator) -> np.ndarray:
    """Random states with random data in the whole memory window, the flags of the FIFOs clear."""
    s = bits_states(n, rng)
    s[:, :MEM] = rng.integers(0, 256, (len(s), MEM))
    for reg in ("srFifo_uf", "srFifo_of"):
        put(s, reg, np.zeros(len(s), np.uint32))
    s[:, AUX:AUX + 4] = 0
    return s


FILL = {"ptr": "p0", "fifo_reg": "lf0", "pos": "r24"}


def fifo_bytes(s: np.ndarray) -> np.ndarray:
    """The 128 bytes of lf0."""
    return np.concatenate([get(s, "lfl0"), get(s, "lfh0")], axis=1)


@part
def load_start(r: Report) -> None:
    """A load drops the bytes of its line below the pointer only when all 32 bits of the position register are 0: a set bit above the position keeps them."""
    rng = r.rng("start")
    bits = [0, *(1 << b for b in range(8, 32)), 0xFFFFFF00]
    n = 64 * len(bits)
    s = fresh_states(n, rng)
    off = np.arange(n) % 64
    reg = np.repeat(np.array(bits, np.uint32), 64)
    put(s, "r24", reg)
    put(s, "p0", ((line_at(n) - 64 + off - (reg & 0xFFFFF)) & 0xFFFFF).astype(np.uint32))  # (the line of pointer + register is at window + 192)
    with Rig() as rig:
        o = run(rig, isa.program([I("VLDA_FILL_512", **FILL)], pad=False), s)
    drop = np.where(reg == 0, off, 0)
    line = s[:, 192:256]
    k = np.arange(64)
    want = np.where(k + drop[:, None] < 64, np.take_along_axis(line, (k + drop[:, None]) % 64, 1), fifo_bytes(s)[:, :64])
    what = lambda i: f"position register {int(reg[i]):#x}, pointer offset {off[i]}"
    r.arrays("bytes in the FIFO", fifo_bytes(o)[:, :64], want, what)
    r.arrays("position register", get(o, "r24"), (64 - drop).astype(np.uint32), what)


@part
def load_not_taken(r: Report) -> None:
    """A fill that does not load, or a pop that does not, writes zeros into the FIFO at the position of the position register."""
    rng = r.rng("not taken")
    counts = np.arange(65, 256)  # (a fill loads only if 0 <= count <= 64; from 192 on the position is negative)
    s = fresh_states(len(counts), rng)
    n = len(s)
    c = np.resize(counts, n)
    put(s, "r24", c.astype(np.uint32))
    put(s, "p0", line_at(n).astype(np.uint32))
    at = (np.where(c < 192, c, c - 256)[:, None] + np.arange(64)) % 256
    zero = np.zeros((n, 256), bool)
    np.put_along_axis(zero, at, True, 1)
    with Rig() as rig:
        o = run(rig, isa.program([I("VLDA_FILL_512", **FILL)], pad=False), s)
        r.arrays("fill: the FIFO", fifo_bytes(o), np.where(zero[:, :128], 0, fifo_bytes(s)), lambda i: f"position {c[i]}")
        r.arrays("fill: the position register", get(o, "r24"), c.astype(np.uint32), lambda i: f"position {c[i]}")
        c = np.resize(np.arange(192, 256), n)  # (a pop of 64 bytes at a negative position does not load)
        put(s, "r24", c.astype(np.uint32))
        o = run(rig, isa.program([I("VLDA_POP_512_normal_pop", dst="x3", **FILL)], pad=False), s)
    before = np.concatenate([fifo_bytes(s), np.zeros((n, 128), np.uint8)], 1)
    np.put_along_axis(before, (c[:, None] - 256 + np.arange(64)) % 256, 0, 1)
    r.arrays("pop: the bytes popped", get(o, "x3"), before[:, :64], lambda i: f"position {c[i] - 256}")


@part
def push_position(r: Report) -> None:
    """A push takes its position from the pointer's offset only when all 32 bits of r26 are 0, and from -r26 (9 bits) otherwise; at -3..-1 it writes no memory."""
    rng = r.rng("push position")
    s = fresh_states(64 * 4, rng)
    n = len(s)
    off = np.arange(n) % 64
    kind = np.arange(n) // 64  # 0: r26 0; 1: r26 0x200 (its low 9 bits 0); 2: r26 1, 2, 3; 3: r26 0, offsets with p & 3 != 0
    reg = np.where(kind == 1, 0x200, np.where(kind == 2, 1 + off % 3, 0))
    put(s, "r26", reg.astype(np.uint32))
    put(s, "p2", (line_at(n) - 256 + off).astype(np.uint32))  # (the pointer's line is window + 0, pointer + 0x200 is in window + 512)
    with Rig() as rig:
        o = run(rig, isa.program([I("VST_PUSH_512", fifo_reg="sf", src="x3", ptr="p2", avail="r26")], pad=False), s)
    data = get(s, "x3")
    want = s[:, :MEM].copy()
    for i in range(n):
        if reg[i] == 0:  # the data from the position off & ~3 on; the bytes below it are not written
            at = off[i] & ~3
            want[i, at:64] = data[i, :64 - at]
        elif reg[i] == 0x200:  # the whole data, in the line of pointer + 0x200
            want[i, 512:576] = data[i]
    for name, sel in (("r26 is 0: the pointer's offset without its low 2 bits", (kind == 0) | (kind == 3)), ("r26 is 0x200: position 0", kind == 1),
                      ("r26 is 1, 2 or 3: nothing is written", kind == 2)):
        r.arrays(name, o[sel, :MEM], want[sel], lambda i, sel=sel: f"pointer offset {off[sel][i]}, r26 {reg[sel][i]:#x}")


@part
def flush_zeros(r: Report) -> None:
    """A flush of a number of waiting bytes that is no multiple of 4 writes a multiple of 4: zeros over the last (count & 3) waiting bytes."""
    rng = r.rng("flush")
    s = fresh_states(64, rng)
    n = len(s)
    w = np.arange(n)  # the number of waiting bytes
    put(s, "r26", (-w & M32).astype(np.uint32))
    put(s, "p2", (line_at(n) - 256 + w).astype(np.uint32))  # (pointer + r26 is the window's first line)
    with Rig() as rig:
        o = run(rig, isa.program([I("VST_FLUSH_512_normal_flush", fifo_reg="sf", ptr="p2", avail="r26")], pad=False), s)
    k = np.arange(64)
    want = s[:, :MEM].copy()
    stored = np.where(k < (w & ~3)[:, None], get(s, "sfl"), 0)
    want[:, :64] = np.where(k < ((w + 3) & ~3)[:, None], stored, want[:, :64])
    r.arrays("memory after the flush", o[:, :MEM], want, lambda i: f"{w[i]} bytes waiting")


@part
def lookup_lanes(r: Report) -> None:
    """In ``vldb.4x*`` the lane number chooses the 32-byte half of the address's 64-byte line, and bytes past that half are 0."""
    rng = r.rng("lanes")
    for name in LOOKUPS:
        width, first = int(name[7:9]), 4 * name.endswith("hi")
        s = fresh_states(r.pick(1024, 64), rng)
        n = len(s)
        a = window(np.arange(n))[:, None] + 64 * rng.integers(0, 12, (n, 8)) + rng.integers(0, 64, (n, 8))
        ops = operands(name)
        put(s, str(ops["src"]), a.astype(np.uint32))
        with Rig() as rig:
            o = run(rig, isa.program([I(name, **ops)], pad=False), s)
        want = np.zeros((n, 4, 8), np.uint8)
        for k in range(4):
            lane = a[:, first + k] - window(np.arange(n))
            start = (lane & -64) + 32 * (k & 1) + ((lane & 63) >> {16: 2, 32: 3, 64: 4}[width]) * (width // 8)
            end = (lane & -64) + 32 * (k & 1) + 32
            p = start[:, None] + np.arange(8)
            want[:, k] = np.where(p < end[:, None], np.take_along_axis(s[:, :MEM], np.minimum(p, MEM - 1), 1), 0)
        r.arrays(name, get(o, str(ops["dst"])), want.reshape(n, 32), lambda i, a=a: f"addresses {[hex(int(x)) for x in a[i]]}")


@part
def sticky_flags(r: Report) -> None:
    """srFifo_uf keeps a load stream's underflow until it is cleared, srFifo_of only says what the last push or flush found."""
    rng = r.rng("flags")
    s = fresh_states(64, rng)
    n = len(s)
    put(s, "p0", line_at(n).astype(np.uint32))
    put(s, "p2", line_at(n).astype(np.uint32))
    put(s, "r24", np.full(n, 255, np.uint32))  # (position -1: a pop does not load and runs dry)
    put(s, "r26", np.full(n, -150 & M32, np.uint32))  # (150 bytes wait: a push of 72 leaves more than 128)
    pop = I("VLDA_POP_704_normal_pop", dst="qex0", **FILL)
    again = [I("MOVXM", dst="r24", i=64), 1, I("VLDA_POP_704_normal_pop", dst="qex1", **FILL)]
    push = I("VST_PUSH_576", fifo_reg="sf", src="ex0", ptr="p2", avail="r26")
    flush = I("VST_FLUSH_512_normal_flush", fifo_reg="sf", ptr="p2", avail="r26")
    cases = [("a pop that runs dry sets srFifo_uf", [pop], "srFifo_uf", 1), ("a good pop does not set it", again, "srFifo_uf", 0),
             ("a good pop leaves it set", [pop, 8, *again], "srFifo_uf", 1), ("a push that leaves more than 128 bytes sets srFifo_of", [push], "srFifo_of", 1),
             ("the next push clears it", [push, 2, I("MOVXM", dst="r26", i=0), 1, push], "srFifo_of", 0), ("a flush clears it", [push, 2, flush], "srFifo_of", 0)]
    with Rig() as rig:
        for what, code, flag, want in cases:
            o = run(rig, isa.program([*code, 8], pad=False), s)
            r.arrays(what, get(o, flag), np.full(n, want, np.uint32))


# --- streams ------------------------------------------------------------------------------------------------------------------

STREAMS = 64  # tests of a sequence: every start offset
ALL = np.arange(STREAMS)


def popped(s: np.ndarray, at: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """(x, e, q) that pops of n bytes from the offsets ``at`` of the block give."""
    return fifo.unpack(s[ALL[:, None], at[:, None] + np.arange(n)], 8 * n)


def wrong_element(o: np.ndarray, j: int, data: tuple[np.ndarray, np.ndarray | None, np.ndarray | None]) -> np.ndarray:
    """Which tests do not hold the data in the registers number j."""
    x, e, q = data
    wrong = (get(o, f"x{j}") != x).any(axis=1)
    if e is not None:
        wrong |= (np.concatenate([get(o, f"el{j}", "u1"), get(o, f"eh{j}", "u1")], axis=1) != e).any(axis=1)
    if q is not None:
        wrong |= (get(o, f"q{j}").reshape(STREAMS, -1) != q).any(axis=1)
    return wrong


def read_stream(rig: Rig, rng: np.random.Generator, width: int, *, fills: int, step: int | None, gap: int, first: int = 1, every: int = 1,
                pops: int = 0) -> np.ndarray:
    """The tests (start offsets 0..63) in which pops do not return the bytes of a stream: elements one after another (``step`` None: ``first`` fills,
    then ``fills`` more before every ``every``-th pop) or ``step`` bytes apart (the 1D pop, ``fills`` fills before every pop). The last pops are
    compared, and srFifo_uf, which keeps every underflow."""
    s = fresh_states(STREAMS, rng)
    n, keep = width // 8, 12 if width <= 576 else 4
    pops = pops or (9 if step is None and width < 640 else 4)
    put(s, "p0", (window(ALL) + 64 + ALL).astype(np.uint32))
    put(s, "r24", np.zeros(STREAMS, np.uint32))
    put(s, "m0", np.full(STREAMS, step or 0, np.uint32))
    fill = [I("VLDA_FILL_512", **FILL), gap]
    form, mod = ("normal_pop", {}) if step is None else ("fifo_1d_pop", {"mod": "m0"})
    items: list = fill * first if step is None else []
    for j in range(pops):
        items = items + fill * (fills if j % every == 0 else 0) + [I(f"VLDA_POP_{width}_{form}", dst=f"{NAME[width]}{j % keep}", **FILL, **mod), gap]
    o = run(rig, isa.program(items), s)
    wrong = get(o, "srFifo_uf") != 0
    for j in range(max(0, pops - keep), pops):
        wrong |= wrong_element(o, j % keep, popped(s, 64 + ALL + j * (n + (step or 0)), n))
    return wrong


def dry(n: int, step: int, pops: int) -> np.ndarray:
    """The start offsets at which some element of a strided stream starts so late in its line that a fill and a pop's load (128 - offset bytes) are short."""
    at = (ALL[:, None] + np.arange(pops) * (n + step)) % 64
    return (at > 128 - n).any(1)


def stream_result(r: Report, what: str, wrong: np.ndarray, expected: np.ndarray | None = None) -> None:
    expected = np.zeros(len(wrong), bool) if expected is None else expected
    r.arrays(what, wrong, expected, lambda i: f"start offset {i}: {'wrong' if wrong[i] else 'right'} data")


@part
def read_streams(r: Report) -> None:
    """One fill before the first pop of 512 bits, or two before the first of a wider pop and one before each other, give a stream from every offset."""
    rng = r.rng("read")
    with Rig() as rig:
        for gap in r.pick((0, 8), (0,)):
            stream_result(r, f"512 bits, one fill at the start, gap {gap}", read_stream(rig, rng, 512, fills=0, step=None, gap=gap))
            for w in (544, 576, 640, 704):
                stream_result(r, f"{w} bits, a fill before every pop and one more at the start, gap {gap}", read_stream(rig, rng, w, fills=1, step=None, gap=gap))


@part
def strided_reads(r: Report) -> None:
    """A stream of pops a step apart needs one fill a pop for 512 bits and two for the wider ones."""
    rng = r.rng("strided")
    with Rig() as rig:
        for gap in r.pick((0, 8), (0,)):
            stream_result(r, f"512 bits, one fill per pop, gap {gap}", read_stream(rig, rng, 512, fills=1, step=100, gap=gap))
            for w in (544, 576, 640, 704):
                stream_result(r, f"{w} bits, two fills per pop, gap {gap}", read_stream(rig, rng, w, fills=2, step=100, gap=gap))


@part
def fill_periods(r: Report) -> None:
    """After a fill at the start, a load stream of 544, 576, 640 or 704 bits needs a fill only every 16th, 8th, 4th or 2nd pop."""
    rng = r.rng("period")
    with Rig() as rig:
        for w, period in ((544, 16), (576, 8), (640, 4), (704, 2)):
            runs = [read_stream(rig, rng, w, fills=1, step=None, gap=0, every=e, pops=2 * period + 2) for e in (period, period + 1)]
            stream_result(r, f"{w} bits, a fill before every {period}th pop", runs[0])
            longer = runs[1]
            r.equal(f"{w} bits, a fill before every {period + 1}th pop loses data at some offset", bool(longer.any()), True)


@part
def read_ahead(r: Report) -> None:
    """A load stream of n bytes a pop has loaded at most 192 - n bytes past the last popped one (124 for 544 bits); one of 512 bits at most 64."""
    rng = r.rng("ahead")
    with Rig() as rig:
        for w in (512, 544, 576, 640, 704):
            s = fresh_states(STREAMS, rng)
            n = w // 8
            put(s, "p0", (window(ALL) + 64 + ALL).astype(np.uint32))
            put(s, "r24", np.zeros(STREAMS, np.uint32))
            fill = [I("VLDA_FILL_512", **FILL), 1]
            items: list = fill
            for j in range(8):
                items = items + (fill if w > 512 else []) + [I(f"VLDA_POP_{w}_normal_pop", dst=f"{NAME[w]}{j % 4}", **FILL), 8,
                                                             I("MOV_alu_mv_mv_mv_scl", dst=f"r{8 + j}", src="r24"), 1]
            o = run(rig, isa.program(items), s)
            left = np.stack([get(o, f"r{8 + j}") for j in range(8)], 1).astype(np.int64) & 0xFF
            r.equal(f"{w} bits: the most bytes left in the FIFO after a pop, over all start offsets", int(left.max()), 192 - n if w > 512 else 64)


def windows(rig: Rig, rng: np.random.Generator, *, step: int, prime: bool, gap: int) -> np.ndarray:
    """The start offsets at which ten windows of 64 bytes, ``fifo.SIDE[step]`` bytes apart, are wrong: ``vldb.popx`` (mask 63) and a pointer step back.
    ``prime``: lfe first gets the 64 bytes at the start (a fill, a pop and a move)."""
    s = fresh_states(STREAMS, rng)
    count, move = 10, int(fifo.SIDE[step])
    put(s, "p0", (window(ALL) + 64 + ALL).astype(np.uint32))
    put(s, "r24", np.zeros(STREAMS, np.uint32))
    put(s, "r30", np.full(STREAMS, step << 6 | 63, np.uint32))
    put(s, "m0", np.full(STREAMS, move - 64, np.int64))
    put(s, "m1", np.full(STREAMS, -64, np.int64))
    items: list = []
    if prime:
        items = [I("VLDA_FILL_512", **FILL), I("VLDA_POP_512_fifo_1d_pop", dst="x11", **FILL, mod="m1"), 8, I("VMOV_alu_mv_mv_x", dst="lfe", src="x11"), 2]
    for j in range(count):
        items += [I("VLDB_POPX_512", dst=f"x{j}", **FILL), I("PADDA_pstm_nrm", ptr="p0", mod="m0"), gap]
    o = run(rig, isa.program(items), s)
    wrong = np.zeros(STREAMS, bool)
    for j in range(count):
        wrong |= (get(o, f"x{j}") != s[ALL[:, None], 64 + ALL[:, None] + j * move + np.arange(64)]).any(axis=1)
    return wrong


@part
def sliding_windows(r: Report) -> None:
    """``vldb.popx`` with mask 63 gives a 64-byte window that moves by 8, 16, 32, 9, 18, 36, 17 or 34 bytes, one load a window: lfe keeps the rest."""
    rng = r.rng("windows")
    with Rig() as rig:
        for gap in r.pick((0, 8), (0,)):
            for step in range(8):
                what = f"windows {fifo.SIDE[step]} bytes apart, gap {gap}"
                stream_result(r, f"{what}, lfe primed, every offset", windows(rig, rng, step=step, prime=True, gap=gap))
                stream_result(r, f"{what}, lfe random, an aligned start", windows(rig, rng, step=step, prime=False, gap=gap)[:1])


def block_windows(rig: Rig, rng: np.random.Generator, width: int, *, step: int, gap: int) -> np.ndarray:
    """The same for windows of 68 or 72 bytes: ``vldb.fillx`` (mask 31), a plain pop, a pointer step back; lfe random at the start; offsets 0..32."""
    s = fresh_states(STREAMS, rng)
    n, count, move = width // 8, 10, int(fifo.SIDE[step])
    off = ALL % 33
    put(s, "p0", (window(ALL) + 64 + off).astype(np.uint32))
    put(s, "r30", np.full(STREAMS, step << 6 | 31, np.uint32))
    put(s, "m0", np.full(STREAMS, move - n, np.int64))
    items: list = []
    for j in range(count):
        items += [I("VLDB_FILLX_512", **FILL), I(f"VLDA_POP_{width}_normal_pop", dst=f"ex{j}", **FILL), I("PADDA_pstm_nrm", ptr="p0", mod="m0"), gap]
    o = run(rig, isa.program(items), s)
    wrong = get(o, "srFifo_uf") != 0
    for j in range(count):
        wrong |= wrong_element(o, j, popped(s, 64 + off + j * move, n))
    return wrong


@part
def sliding_blocks(r: Report) -> None:
    """A window of 68 or 72 bytes (a 544 or 576 bit block) costs two loads, ``vldb.fillx`` with mask 31 and a pop, for every step of ``vldb.popx``."""
    rng = r.rng("blocks")
    with Rig() as rig:
        for gap in r.pick((0, 8), (0,)):
            for w in (544, 576):
                for step in range(8):
                    stream_result(r, f"{w} bits, windows {fifo.SIDE[step]} bytes apart, gap {gap}", block_windows(rig, rng, w, step=step, gap=gap))


def write_stream(rig: Rig, rng: np.random.Generator, width: int, *, pushes: int, every: int, step: int | None, drain: bool, gap: int,
                 align: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(states after, expected memory, start offsets, memory before) of a stream with a flush after ``every`` pushes (0: none) and at its end (``drain``: two), or of
    elements ``step`` bytes apart, each one push and the 1D flush (``drain``: a plain flush before it). The start offsets are multiples of ``align``."""
    s = fresh_states(STREAMS, rng)
    n = width // 8
    off = ALL % (64 // align) * align
    put(s, "p2", (window(ALL) + 64 + off).astype(np.uint32))
    put(s, "r26", np.zeros(STREAMS, np.uint32))
    put(s, "m0", np.full(STREAMS, step or 0, np.uint32))
    flush = I("VST_FLUSH_512_normal_flush", fifo_reg="sf", ptr="p2", avail="r26")
    jump = I("VST_FLUSH_512_fifo_1d_flush", fifo_reg="sf", ptr="p2", avail="r26", mod="m0")
    items: list = []
    for j in range(pushes):
        items += [I(f"VST_PUSH_{width}", fifo_reg="sf", src=f"{NAME[width]}{j % 8}", ptr="p2", avail="r26"), gap]
        if step is not None:
            items += ([flush, gap] if drain else []) + [jump, gap]
        elif every and j % every == every - 1:
            items += [flush, gap]
    if step is None:
        items += [flush, gap] * (2 if drain else 1)
    o = run(rig, isa.program(items), s)
    want = s[:, :MEM].copy()
    at = 64 + off
    for j in range(pushes):
        e = np.concatenate([get(s, f"el{j % 8}", "u1"), get(s, f"eh{j % 8}", "u1")], axis=1)
        want[ALL[:, None], at[:, None] + np.arange(n)] = fifo.pack(get(s, f"x{j % 8}"), e, width)
        at = at + n + (step or 0)
    return o, want, off, s[:, :MEM]


def written(o: np.ndarray, want: np.ndarray) -> np.ndarray:
    return (o[:, :MEM] != want).any(axis=1) | (get(o, "srFifo_of") != 0)


@part
def write_streams(r: Report) -> None:
    """Pushes, a flush after a period and two at the end write a stream from every 4-byte aligned start; strided blocks take a push and two flushes."""
    rng = r.rng("write")
    with Rig() as rig:
        for gap in r.pick((0, 8), (0,)):
            for w, pushes, every in ((512, 9, 0), (544, 10, 0), (544, 10, 5), (576, 8, 0), (576, 9, 8)):
                o, want, _, _ = write_stream(rig, rng, w, pushes=pushes, every=every, step=None, drain=w > 512, gap=gap)
                stream_result(r, f"{w} bits, {pushes} pushes, a flush after every {every or pushes}, gap {gap}", written(o, want))
                o, want, _, _ = write_stream(rig, rng, w, pushes=3, every=0, step=100, drain=w == 576, gap=gap)
                stream_result(r, f"{w} bits, strided, {'a flush and ' if w == 576 else ''}the 1D flush, gap {gap}", written(o, want))


@part
def short_sequences(r: Report) -> None:
    """A shorter sequence than the above loses data, at the start offsets where its loads or flushes move too few bytes, and nowhere else."""
    rng = r.rng("short")
    with Rig() as rig:
        for w in (544, 576, 640, 704):
            n = w // 8
            stream_result(r, f"{w} bits, a fill before every pop and none at the start: dry from the offsets above 128 - {n}",
                          read_stream(rig, rng, w, fills=1, step=None, gap=8, first=0), ALL + n > 128)
            stream_result(r, f"{w} bits, strided, one fill per pop: dry where an element starts above 128 - {n}",
                          read_stream(rig, rng, w, fills=1, step=100, gap=8), dry(n, 100, 4))
        o, want, off, before = write_stream(rig, rng, 576, pushes=3, every=0, step=100, drain=False, gap=8)
        lost = np.zeros((STREAMS, MEM), bool)
        for j in range(3):
            at = 64 + off + j * 172
            last = (at % 64) + 72 - 128  # the bytes that one flush leaves in the FIFO
            for i in np.flatnonzero(last > 0):
                lost[i, at[i] + 72 - last[i]:at[i] + 72] = True
        r.arrays("576 bits strided, the 1D flush alone: the bytes of a block beyond the 128 of two lines are lost, nothing else", o[:, :MEM],
                 np.where(lost, before, want), lambda i: f"start offset {off[i]}")
        o, want, off, _ = write_stream(rig, rng, 512, pushes=4, every=0, step=None, drain=False, gap=8, align=1)
    stream_result(r, "512 bits from every byte offset: wrong where the start is no multiple of 4", written(o, want), off % 4 != 0)
    at = 64 + off[:, None] + np.arange(256)
    r.arrays("512 bits from a byte offset: the stream lands offset & 3 bytes early", np.take_along_axis(o[:, :MEM], at - (off % 4)[:, None], 1),
             np.take_along_axis(want, at, 1), lambda i: f"start offset {off[i]}")


def flush_program(width: int, *, pushes: int, every: int, off: int) -> bytes:
    """``pushes`` pushes from x0..x7 / e0..e7, loaded from data memory, to 0x4000 + off, a flush after ``every`` pushes and two at the end."""
    code: list = [I("MOVXM", dst="p1", i=DM), I("MOVXM", dst="p2", i=DM + 0x4000 + off), I("MOVXM", dst="r26", i=0), 4]
    code += [I("VLDA_dmx_lda_x_pstm_nrm_imm", dst=f"x{k}", ptr="p1", imm=64) for k in range(8)]
    code += [I("LDA_dms_lda_pstm_nrm_imm", dst=f"r{8 * half + k}", ptr="p1", imm=4) for k in range(8) for half in (0, 1)]
    code += [10]
    for k in range(8):
        code += [I("MOV_alu_mv_mv_mv_e_mv_r_to_el", dst=f"el{k}", src=f"r{k}"), I("MOV_alu_mv_mv_mv_e_mv_r_to_eh", dst=f"eh{k}", src=f"r{8 + k}")]
    code += [4]
    flush = I("VST_FLUSH_512_normal_flush", fifo_reg="sf", ptr="p2", avail="r26")
    for j in range(pushes):
        code += [I(f"VST_PUSH_{width}", fifo_reg="sf", src=f"ex{j % 8}" if width > 512 else f"x{j % 8}", ptr="p2", avail="r26"), 1]
        if j % every == every - 1:
            code += [flush, 1]
    code += [flush, 1, flush, 8, I("DONE"), 8]
    b = isa.program(code, pad=False)
    return b + bytes(-len(b) % 16)


@part
def flush_periods(r: Report) -> None:
    """A store stream holds up to 16 pushes of 544 bits or 8 of 576 bits between two flushes; one more push loses bytes at some start offset."""
    rng = r.rng("flush period")
    pushes = 40
    for w, period in ((544, 16), (576, 8)):
        n = w // 8
        offsets = [4 * (k % 16) for k in range(32)]
        data = np.zeros((32, 0x5000), np.uint8)  # (with zeros where the stream goes: a byte that is not written shows)
        data[:, :576] = rng.integers(1, 256, (32, 576))
        with Rig() as rig:
            out = [rig.run([flush_program(w, pushes=pushes, every=e, off=o) for o in offsets], data, out_at=0x4000, out_len=0x1000, cycles=1 << 12)
                   for e in (period, period + 1)]
        x = data[:, :512].reshape(32, 8, 64)
        e = data[:, 512:576].reshape(32, 8, 8)
        wrong = []
        for o in out:
            bad = np.zeros(32, bool)
            for c, off in enumerate(offsets):
                elements = [fifo.pack(x[c, j % 8][None], e[c, j % 8][None], w)[0] for j in range(pushes)]
                stream = np.concatenate(elements)
                bad[c] = (o[c, off:off + pushes * n] != stream).any()
            wrong.append(bad)
        r.arrays(f"{w} bits, a flush after every {period} pushes: the stream is in memory", wrong[0], np.zeros(32, bool), lambda i, offsets=offsets: f"start offset {offsets[i]}")
        r.equal(f"{w} bits, a flush after every {period + 1} pushes loses bytes at some offset", bool(wrong[1].any()), True)


# --- the AIE API's streams, compiled with Peano -------------------------------------------------------------------------------

# Functions  f(const uint8_t *in, uint8_t *out, int n)  of the AIE API, compiled with Peano for aie2p (the code at program address 0x400):
#   using In = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>; using Out = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;
#   read_all:      In s(in); Out d(out); for (i < n) d.push(s.pop());
#   read_strided:  ...                   for (i < n) d.push(s.pop_seek_byte(56));
#   write_strided: ...                   for (i < n) d.push_seek_byte(s.pop(), 56);
#   write_bytes:   fifo_state_t s; s.pos = 0; v64int8 *q = (v64int8 *)out; for (i < n) fifo_st_push(q, ((const v64int8 *)in)[i], s); fifo_st_flush(q, s);
#   store_bytes:   for (i < n) aie::store_unaligned_v((int8 *)out + 64 * i, aie::load_v<64>((const int8 *)in + 64 * i));
PROGRAMS = Path(__file__).parent.parent / "programs"  # memory_api_<function>.bin: the function's machine code


TEXT, IN, OUT, ENDMARK, STACK = 0x400, DM, DM + 0x2000, DM + 0xFFFC, 0x78000
CLOCK = ENDMARK - 12


def stub(args: list[int]) -> bytes:
    """Code at address 0 that sets every register as a compiled program expects it, the arguments (pointers in p0.., integers in r0..), calls the
    function at 0x400, stores the end mark 0x600D and loops."""
    zero = [*(f"r{i}" for i in range(32)), *(f"{c}{i}" for c in ("p", "m", "dn", "dj", "dc") for i in range(8))]
    control = [r for r in isa.CLASSES["OP_mMvSclDst"] if r[:2] in ("cr", "sr") or "Sign" in r] + ["s0", "s1", "s2", "s3"]
    code: list = [I("MOVA", dst=r, i=int(r == "r1")) for r in zero] + [2]
    code += [I("MOV_alu_mv_mv_mv_scl", dst=r, src="r1" if r.endswith("Sign1") else "r0") for r in control]  # (compilers count on ...Sign1 = 1)
    code += [I(f"MOV_alu_mv_mv_mv_e_mv_r_to_e{h}", dst=f"e{h}{i}", src="r0") for h in "lh" for i in range(12)]
    code += [I("VBCST_32", dst=f"x{i}", src="r0") for i in range(12)]
    code += [2, *([I("VMOV_alu_mv_mv_x", dst=f, src="x0")] for f in ("sfl", "sfh", "lfl0", "lfh0", "lfl1", "lfh1", "lfe"))]
    code += [I("VCLR", dst=f"dm{i}") for i in range(5)]
    code += [I("MOVXM", dst="p0", i=CLOCK), I(COUNTER, dst="l0"), 2, I("ST_dms_sts_idx_imm", src="r0", ptr="p0", imm=0), 12]
    code += [I("MOVA", dst=r, i=0) for r in ("r0", "r1", "p0")]
    code.append(I("MOVXM", dst="sp", i=STACK))
    pointers = numbers = 0
    for a in args:
        reg = f"p{pointers}" if a >= DM else f"r{numbers}"
        pointers, numbers = pointers + (a >= DM), numbers + (a < DM)
        code.append(I("MOVXM", dst=reg, i=a))
    aligned = lambda b: isa.program([1], pad=False) * (-len(b) % 16 // 2) + b
    head = aligned(isa.program([*code, 2, I("JL_lng", i=TEXT), 5], pad=False))
    tail = aligned(isa.program([I(COUNTER, dst="l0"), I("MOVXM", dst="p0", i=CLOCK), 2, I("ST_dms_sts_idx_imm", src="r0", ptr="p0", imm=4),
                                I("MOVXM", dst="p0", i=ENDMARK), I("MOVXM", dst="r0", i=0x600D), 2, I("ST_dms_sts_idx_imm", src="r0", ptr="p0", imm=0), 12],
                               pad=False))
    s = head + tail + isa.program([I("J_lng", i=len(head) + len(tail)), 5])
    assert len(s) <= TEXT
    return s


def api_run(function: str, starts: list[tuple[int, int]], count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(data memory before, after) of one core per start offset (of the input, of the output)."""
    text = (PROGRAMS / f"memory_api_{function}.bin").read_bytes()
    programs = [stub([IN + a, OUT + b, count]).ljust(TEXT, b"\0") + text for a, b in starts]
    programs = [p + bytes(-len(p) % 16 + 32) for p in programs]
    before = np.zeros((len(starts), 0x10000), np.uint8)
    before[:, :0x4000] = rng.integers(0, 256, (len(starts), 0x4000), np.uint8)
    with Rig() as rig:
        after = rig.run(programs, before)
    return before, after


@part
def api_streams(r: Report) -> None:
    """The AIE API's unaligned streams, compiled with Peano: input underflows from offset 57, strided output loses bytes, byte pushes land 4-byte aligned."""
    rng = r.rng("api")
    count = 8
    every, none = list(range(64)), [0] * 64
    late = [k for k in every if k > 56]  # (a 72-byte element brings 128 - offset bytes)
    cases: list[tuple[str, str, int, tuple[int, int], list[tuple[int, int]], list[int]]] = [
        ("72-byte blocks read one after another", "read_all", 72, (72, 72), [(k, 0) for k in every], late),
        ("72-byte blocks read 128 bytes apart", "read_strided", 72, (128, 72), [(k, 0) for k in every], late),
        ("72-byte blocks written 128 bytes apart", "write_strided", 72, (72, 128), [(0, k) for k in every[::4]], [15]),
        ("64 bytes pushed with fifo_st_push", "write_bytes", 64, (64, 64), [(a, b) for a, b in zip(none, every, strict=True)], [k for k in every if k & 3]),
        ("64 bytes stored with aie::store_unaligned_v", "store_bytes", 64, (64, 64), [(a, b) for a, b in zip(none, every, strict=True)], [])]
    for text, function, element, step, starts, want in cases:
        before, after = api_run(function, starts, count, rng)
        r.equal(f"{text}: every program ends", int((after[:, 0xFFFC:].copy().view(np.uint32) == 0x600D).sum()), len(starts))
        expected = before.copy()
        for k, (a, b) in enumerate(starts):
            for j in range(count):
                expected[k, 0x2000 + b + j * step[1]:][:element] = before[k, a + j * step[0]:][:element]
        area = slice(0x2000, 0x3000)
        bad = (after[:, area] != expected[:, area]).any(1)
        r.arrays(f"{text}: wrong output at the start offsets", bad, np.isin(np.arange(len(starts)), want),
                 lambda i, starts=starts: f"start offsets {starts[i]}")
        if function in ("read_all", "read_strided"):
            elements = np.array([[int((after[k, 0x2000 + j * 72:][:72] != expected[k, 0x2000 + j * 72:][:72]).any()) for j in range(count)] for k in late])
            r.arrays(f"{text}: the first element is wrong", elements[:, 0], np.ones(len(late), int), lambda i: f"start offset {late[i]}")
            if function == "read_strided":
                r.arrays(f"{text}: every element is wrong", elements, np.ones((len(late), count), int), lambda i: f"start offset {late[i]}")
        if function == "write_strided":  # (the strided flush alone: the last bytes beyond the 128 of two lines)
            k = 15
            lost = np.zeros(0x1000, bool)
            for j in range(count):
                at = 60 + 128 * j
                lost[at + 68:at + 72] = True
            r.arrays("72-byte blocks at offset 60: each loses its last 4 bytes", (after[k, area] != expected[k, area])[None], lost[None])
        if function == "write_bytes":
            early = np.stack([after[k, 0x2000 + b - (b & 3):][:64 * count] for k, (_, b) in enumerate(starts)])
            data = before[:, :64 * count]
            r.arrays("fifo_st_push: the stream lands offset & 3 bytes early", early, data, lambda i: f"start offset {i}")


# --- the cycle of each register ------------------------------------------------------------------------------------------------

N = 64
STORE = {"fifo_reg": "sf", "ptr": "p2", "avail": "r26"}
TIMED = {
    "VST_PUSH_512": STORE | {"src": "x9"}, "VST_PUSH_544": STORE | {"src": "ex9"}, "VST_PUSH_576": STORE | {"src": "ex9"},
    "VST_FLUSH_512_normal_flush": STORE, "VST_FLUSH_512_fifo_1d_flush": STORE | {"mod": "m1"}, "VST_FLUSH_512_2D": STORE | {"mod": "d1"},
    "VST_FLUSH_512_3D": STORE | {"mod": "d1_3d"}, "VLDB_FILLX_512": FILL, "VLDB_POPX_512": FILL | {"dst": "x9"},
    "VLDA_FILL_512": FILL, "VLDB_FILL_512": FILL, "VLDA_POP_576_normal_pop": FILL | {"dst": "ex9"}, "VLDB_POP_576_normal_pop": FILL | {"dst": "ex9"}}
GAPS = range(-10, 11)


def move(dst: str, src: str) -> I:
    if OFF[dst][1] == 64:
        return I("VMOV_alu_mv_mv_x", dst=dst, src=src)
    if dst[:2] in ("el", "eh"):
        return I(f"MOV_alu_mv_mv_mv_e_mv_r_to_{dst[:2]}", dst=dst, src=src)
    if src[:2] in ("el", "eh"):
        return I(f"MOV_alu_mv_mv_mv_e_mv_{src[:2]}_to_r", dst=dst, src=src)
    return I("MOV_alu_mv_mv_mv_scl", dst=dst, src=src)


def timing_base(name: str, rng: np.random.Generator) -> np.ndarray:
    """States in the middle of a stream."""
    s = bits_states(N, rng)
    at = window(np.arange(N)) + 256
    if name.startswith("VST"):
        k = rng.integers(1, 16, N) * 4
        put(s, "r26", (-k).astype(np.int64).astype(np.uint32))
        put(s, "p2", at + k)
    elif "X_512" in name:
        put(s, "p0", at + rng.integers(33, 64, N))
        put(s, "r30", rng.integers(0, 8, N) << 6 | 63)
    else:
        k = rng.integers(1, 64, N)
        put(s, "r24", k)
        put(s, "p0", at - k)
    for reg, v in (("m1", 20), ("m5", 24), ("dj1", 28), ("dj5", 32), ("dn1", 5), ("dc1", 3), ("dn5", 5), ("dc5", 3)):
        put(s, reg, np.full(N, v))
    return s


def changed(s: np.ndarray, reg: str, rng: np.random.Generator) -> np.ndarray:
    """Another value for the register that changes the result (the state may get other values first)."""
    v = get(s, reg)
    if OFF[reg][1] == 64:
        return rng.integers(0, 256, (N, 64), np.uint8)
    v = v.astype(np.int64)
    if reg == "m1":
        put(s, "dc1", np.full(N, 5))
        put(s, "dc5", np.full(N, 5))
    return {"r26": -4 * rng.integers(1, 16, N), "r24": (v + 17) & 63 | 1, "dn1": v * 0 + 1}.get(reg, v + (64 if reg[0] == "p" else 4 if reg != "dc1" else 9)) & M32


def without(a: np.ndarray, b: np.ndarray, reg: str) -> bool:
    """Whether two sets of states agree in everything but a register."""
    a, b = a.copy(), b.copy()
    for z in (a, b):
        z[:, OFF[reg][0]:OFF[reg][0] + OFF[reg][1]] = 0
    return not compare(a, b).any()


@part
def operand_cycles(r: Report) -> None:
    """A FIFO load or store reads and writes every register in the cycle that the instruction data give (the mask of r30 in cycle 1, its step in cycle 7)."""
    rng = r.rng("cycles")
    jobs: list[tuple[str, I, str, str, str, int, I, np.ndarray, np.ndarray, np.ndarray]] = []
    for name, ops in TIMED.items():
        ins = I(name, **ops)
        cycles = isa.cycles(name, ins.ops)
        of = lambda role, cycles=cycles: cycles[role][0] or 1
        parts_ = ["sfl", "sfh"] if name.startswith("VST") else ["lfl0", "lfh0"]
        read = dict.fromkeys(parts_, of("fifo_reg")) | {ops["ptr"]: of("ptr")}
        write = dict.fromkeys(parts_, of("fifo_reg_out")) | {ops["ptr"]: of("ptr_out")}
        pos = "avail" if name.startswith("VST") else "pos"
        read[ops[pos]], write[ops[pos]] = of(pos), of(f"{pos}_out")
        if "X_512" in name:
            read |= {"lfe": of("use lfe"), "r30": 0}
            write["lfe"] = of("def lfe")
        if "src" in ops:
            read |= {reg: of("src") for reg in ("x9", "el9", "eh9")[:3 if ops["src"] == "ex9" else 1]}
        if "dst" in ops:
            write |= {reg: of("dst") for reg in ("x9", "el9", "eh9")[:3 if ops["dst"] == "ex9" else 1]}
        elif "avail" in ops:
            write["srFifo_of"] = of("def srFifo_of")
        if "mod" in ops:
            d = ops["mod"][0] == "d"
            read |= dict.fromkeys(("m1", "dn1", "dj1", "dc1") if d else ("m1",), of("mod"))
            if d:
                write["dc1"] = of(next(k for k in cycles if k.startswith("dc")))
        for reg, c in read.items():
            for what in ("step", "mask") if reg == "r30" else ("",):
                s = timing_base(name, rng)
                new = changed(s, reg, rng) if not what else get(s, reg).astype(np.int64) ^ (5 << 6 if what == "step" else 63)
                src = "x11" if OFF[reg][1] == 64 else "r5"
                put(s, src, new)
                old, m = s.copy(), machine.Machine(s)
                m[reg] = new
                if what:
                    c = of("conf_e7" if what == "step" else "conf_e1")
                jobs.append((name, ins, "reads", reg, what, c, move(reg, src), s, old, m.s))
        for reg, c in write.items():
            s = timing_base(name, rng)
            if reg == "srFifo_of":
                put(s, reg, np.ones(N))
            jobs.append((name, ins, "writes", reg, "", c, move("x11" if OFF[reg][1] == 64 else "r5", reg), s, s, machine.run(ins, s)))
    code: list[bytes] = []
    for _, ins, kind, _, _, _, mv, _, _, _ in jobs:
        for d in GAPS:
            first, second = (mv, ins) if kind == "reads" else (ins, mv)
            if d < 0:
                first, second = second, first
            gap = [abs(d) - 1] if abs(d) > 1 else []
            code += [isa.program([[first, second]] if d == 0 else [first, *gap, second], pad=False)] * N
    with Rig() as rig:
        o = run(rig, code, np.concatenate([np.concatenate([j[7]] * len(GAPS)) for j in jobs]))
    got, want, names = [], [], []
    for k, (name, ins, kind, reg, what, c, mv, _, old, new) in enumerate(jobs):
        row = o[k * N * len(GAPS):(k + 1) * N * len(GAPS)].reshape(len(GAPS), N, -1)
        if kind == "reads":
            a, b = machine.run(ins, old), machine.run(ins, new)
            seen = [(without(h, a, reg), without(h, b, reg)) for h in row]
            visible = not without(a, b, reg)
        else:
            t = str(mv.ops["dst"])
            seen = [(bool((get(h, t) == get(old, reg)).all()), bool((get(h, t) == get(new, reg)).all())) for h in row]
            visible = bool((get(old, reg) != get(new, reg)).any())
        newest = next((i for i, (x, y) in enumerate(seen) if y and not x), None)
        if newest is None:
            cycle = -1  # the value does not show
        else:
            first = GAPS[newest]
            latency = (2 if OFF[reg][1] == 64 or reg[:2] in ("el", "eh") else 1) if kind == "reads" else 0
            cycle = latency - first + 1 if kind == "reads" else first
        got.append(cycle)
        want.append(c if visible else -1)
        names.append(f"{name} {kind} {reg} {what}".strip())
    r.arrays("cycle of each register (-1: its value shows in no result)", np.array(got), np.array(want), lambda i: names[i])


@part
def underflow_cycle(r: Report) -> None:
    """The srFifo_uf that a pop sets can be read two cycles after the pop's issue, as the instruction data give it."""
    rng = r.rng("uf")
    code: list[bytes] = []
    states = []
    for name in POPS:
        c = Case(name, rng=rng)
        for pos in (0, 250):
            x = bits_states(16, rng)
            put(x, "srFifo_uf", np.zeros(16))
            put(x, str(c.ops["ptr"]), window(np.arange(16)) + 256 + 63)
            put(x, str(c.ops["pos"]), np.full(16, pos))
            for d in range(6):
                rd = move("r5", "srFifo_uf")
                code += [isa.program([[c.ins, rd]] if d == 0 else [c.ins, *([d - 1] if d > 1 else []), rd], pad=False)] * 16
                states.append(x)
    with Rig() as rig:
        o = run(rig, code, np.concatenate(states))
    seen = get(o, "r5").reshape(-1, 6, 16)
    first = np.array([int(np.argmax(x.all(axis=1))) if x.all(axis=1).any() else -1 for x in seen])
    want = np.array([isa.cycles(n, Case(n, rng=rng).ops)["def srFifo_uf"][0] for n in POPS for _ in (0, 250)])
    r.arrays("the first distance at which the flag is read", first, want, lambda i: f"{POPS[i // 2]}, position {(0, 250)[i % 2]}")


# --- FIFO instructions together -----------------------------------------------------------------------------------------------

class Recorder(machine.Machine):
    """Notes the lines that a program loads and stores, in the test's window."""

    def __init__(self, s: np.ndarray, k0: int):
        super().__init__(s, k0)
        self.lines: dict[str, set[int]] = {"load": set(), "store": set()}

    def load(self, address: np.ndarray, nbytes: int) -> np.ndarray:
        self.lines["load"].add(int(address[0] - self.base[0]) // 64)
        return super().load(address, nbytes)

    def store(self, address: np.ndarray, data: np.ndarray, mask: np.ndarray | None = None) -> None:
        if mask is None or mask.any():
            self.lines["store"].add(int(address[0] - self.base[0]) // 64)
        super().store(address, data, mask)


def modifier(form: str, rng: np.random.Generator) -> dict[str, str]:
    k = int(rng.integers(0, 8))
    return {} if form.startswith("normal") else {"mod": f"m{k}" if "1d" in form else f"d{k}" if form == "2D" else f"d{k % 4}_3d"}


def random_load(slot: str, f: int, rng: np.random.Generator) -> I:
    ops = {"ptr": f"p{f}", "fifo_reg": f"lf{f}", "pos": f"r{24 + f}"}
    k, reg = rng.integers(0, 8), int(rng.integers(0, 2)) + 2 * (slot == "B")
    if k == 0:
        return I(f"VLD{slot}_FILL_512", **ops)
    if slot == "B" and k < 3:
        return I("VLDB_FILLX_512", **ops) if k == 1 else I("VLDB_POPX_512", dst=f"x{reg}", **ops)
    w, form = int(rng.choice(list(NAME))), str(rng.choice(["normal_pop", "fifo_1d_pop", "2D", "3D"]))
    return I(f"VLD{slot}_POP_{w}_{form}", dst=f"{NAME[w]}{reg}", **ops, **modifier(form, rng))


def random_store(rng: np.random.Generator) -> I:
    if rng.random() < 0.6:
        w = int(rng.choice([512, 544, 576]))
        return I(f"VST_PUSH_{w}", src=f"{NAME[w]}{rng.integers(8, 12)}", **STORE)
    form = str(rng.choice(["normal_flush", "fifo_1d_flush", "2D", "3D"]))
    return I(f"VST_FLUSH_512_{form}", **STORE, **modifier(form, rng))


def counter_sets(i: I) -> set[int]:
    m = str(i.ops.get("mod", "m"))
    return set() if m[0] == "m" else {int(m[1]), int(m[1]) + 4 * m.endswith("3d")}


@part
def fifo_programs(r: Report) -> None:
    """Random programs of FIFO loads and stores, up to three per bundle and 0 to 8 cycles apart, do what their instructions do one after another."""
    rng = r.rng("programs")
    n = r.pick(4096, 512)
    s = bits_states(n, rng)
    w = window(np.arange(n))
    for f in (0, 1):
        k = rng.integers(0, 4, n)
        put(s, f"r{24 + f}", np.where(k < 2, 0, rng.integers(0, 256, n) & np.where(k == 2, 255, 127)))
        put(s, f"p{f}", w + 192 * f + rng.integers(0, 64, n))
    k = np.where(rng.random(n) < 0.5, 0, 4 * rng.integers(1, 16, n))
    put(s, "r26", -k & M32)
    put(s, "p2", w + 448 + np.where(k == 0, rng.integers(0, 64, n), k))
    for i in range(8):
        for reg, lo, hi in (("m", -20, 40), ("dj", -20, 40), ("dn", 0, 3), ("dc", 0, 3)):
            put(s, f"{reg}{i}", rng.integers(lo, hi, n) & M32)
    code: list[bytes] = []
    sim = []
    several = 0
    while len(code) < n:
        items: list = []
        m = Recorder(s[len(code):len(code) + 1], len(code))
        for _ in range(4):
            f = int(rng.integers(0, 2))
            bundle: list[I] = []
            for i in (random_load("A", f, rng), random_load("B", 1 - f, rng), random_store(rng)):  # (one FIFO per slot, no counters in common)
                if rng.random() < 0.7 and not any(counter_sets(i) & counter_sets(j) for j in bundle):
                    bundle.append(i)
            if not bundle:
                continue
            items += [bundle, int(rng.choice([1, 2, 8]))][:1 + int(rng.random() < 0.5)]
            several += len(bundle) > 1
            for i in bundle:
                machine.OPS[i.name](m, machine.Ins(i))
        if m.lines["load"] & m.lines["store"] or max(m.lines["load"] | m.lines["store"], default=0) > 12 or not items:
            continue
        code.append(isa.program(items, pad=False))
        sim.append(m.s)
    with Rig() as rig:
        o = run(rig, code, s)
    wrong = np.flatnonzero(compare(o, np.concatenate(sim)))
    r.count("random programs", n, len(wrong), [f"program {i}: {isa.decode(code[i])}"[:600] for i in wrong[:2]])
    r.note(f"{several} bundles of two or three FIFO instructions")


@part
def same_fifo(r: Report) -> None:
    """Two loads of one bundle on one FIFO both read its old state; it keeps the lda slot's result, pointer and position get the or of both results."""
    rng = r.rng("same")
    s = bits_states(r.pick(256, 64), rng)
    n = len(s)
    count = rng.integers(1, 65, n)
    put(s, "r24", count)
    put(s, "p0", window(np.arange(n)) + 320 - count)
    loads = {slot: [I(f"VLD{slot}_FILL_512", **FILL), *(I(f"VLD{slot}_POP_{w}_normal_pop", dst=f"{NAME[w]}{2 + (slot == 'B')}", **FILL) for w in NAME)] for slot in "AB"}
    pairs = [(a, b) for a in loads["A"] for b in loads["B"]]
    with Rig() as rig:
        out = [run(rig, isa.program([list(p)], pad=False), s) for p in pairs]
    for (a, b), h in zip(pairs, out, strict=True):
        x, y = machine.run(a, s), machine.run(b, s)
        want = x.copy()
        for reg in ("x3", "el3", "eh3", "q3"):
            put(want, reg, get(y, reg))
        for reg in ("p0", "r24", "srFifo_uf"):
            put(want, reg, get(x, reg) | get(y, reg))
        r.states(isa.text(a) + " | " + isa.text(b), s, h, want)


# --- the data memory: what vldb.4x costs ---------------------------------------------------------------------------------------

COUNT = 96  # lookups per core
FREE = 14   # the cycles between the two counter reads without a stall


def lookup_program(name: str) -> bytes:
    """COUNT times: eight addresses from the record, the lookup between two reads of the cycle counter, result and cycles back."""
    code: list = [I("MOVXM", dst="p0", i=DM), I("MOVXM", dst="p1", i=DM + 32), I("MOVXM", dst="p2", i=DM), I("MOVXM", dst="m0", i=64), 4]
    unit = [I("VLDA_dmx_lda_x_pstm_nrm_imm", dst="x0", ptr="p0", imm=64), 8, I(COUNTER, dst="l0"), I(name, dst="wl3", src="wl0"), 12, I(COUNTER, dst="l1"), 1,
            I("SUB", d0="r4", s0="r2", s1="r0"), 1, I("VST_dmw_sts_w_pstm_nrm_imm", src="wl3", ptr="p2", imm=64),
            I("ST_dms_sts_pstm_nrm", ptr="p1", src="r4", mod="m0"), 1]
    b = isa.program([*code, *unit * COUNT, I("DONE"), 16], pad=False)
    return b + bytes(-len(b) % 16)


def lookups(tile: np.ndarray, region: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """tile, region [32 cores, COUNT, 8 lanes]: a lane's memory (0 .. 3: south, west, north, own) and 16 KB region in it. Returns, per lookup (of all
    cores), the results, the expected results, the stall cycles and the tile and region of its four lanes."""
    dm = rng.integers(0, 256, (32, 0x10000), np.uint8)
    at = region * 0x4000 + 0x2000 + rng.integers(0, 0x2000, region.shape)
    table = rng.integers(0, 256, (32, COUNT, 64), np.uint8)
    table[:, :, :32] = (0x40000 + 0x10000 * tile + at).astype(np.uint32).view(np.uint8).reshape(32, COUNT, 32)
    dm[:, :COUNT * 64] = table.reshape(32, -1)
    names = [LOOKUPS[c % 6] for c in range(32)]
    with Rig() as rig:
        o = rig.run([lookup_program(n) for n in names], dm)
    got, wants, stalls, tiles, regions = [], [], [], [], []
    for c, name in enumerate(names):
        width, first = int(name[7:9]), 4 * name.endswith("hi")
        out = o[c, :COUNT * 64].reshape(COUNT, 64)
        want = np.zeros((COUNT, 32), np.uint8)
        for k in range(4):
            a, t = at[c, :, first + k], tile[c, :, first + k]
            owner = c + np.array([-1, -4, 1, 0])[t]
            p = lookup_start(a, np.int64(k), width)[:, None] + np.arange(8)
            want[:, 8 * k:8 * k + 8] = np.where(p < (a[:, None] & -64) + 32 * (k & 1) + 32, dm[owner[:, None], p & 0xFFFF], 0)
        got.append(out[:, :32])
        wants.append(want)
        stalls.append(out[:, 32:36].copy().view(np.uint32)[:, 0].astype(np.int64) - FREE)
        tiles.append(tile[c, :, first:first + 4])
        regions.append(region[c, :, first:first + 4])
    return np.concatenate(got), np.concatenate(wants), np.concatenate(stalls), np.concatenate(tiles), np.concatenate(regions)


def region_text(region: np.ndarray, tile: np.ndarray | None = None) -> str:
    where = "" if tile is None else f", tiles {' '.join('SWNO'[t] for t in tile)}"
    return f"lanes in the regions {region.tolist()}{where}"


@part
def lookup_stalls(r: Report) -> None:
    """``vldb.4x*`` uses both load ports, lanes 0 and 1 on A, 2 and 3 on B: one stall cycle if lanes 0 and 2, or 1 and 3, share a 16 KB region."""
    rng = r.rng("stalls")
    for k in range(r.pick(4, 1)):
        region = np.arange(32 * COUNT)[:, None] >> np.array([0, 2, 4, 6]) & 3  # (all 256 combinations, for lo and for hi)
        region = np.concatenate([region, region], axis=1).reshape(32, COUNT, 8)
        if k:
            region = rng.integers(0, 4, region.shape)
        got, want, stalls, _, reg = lookups(np.full((32, COUNT, 8), 3), region, rng)
        r.arrays("values", got, want, lambda i, reg=reg: region_text(reg[i]))
        rule = ((reg[:, 0] == reg[:, 2]) | (reg[:, 1] == reg[:, 3])).astype(np.int64)
        r.arrays("stall cycles", stalls, rule, lambda i, reg=reg: region_text(reg[i]))
        only = (reg[:, 0] == reg[:, 1]) & (reg[:, 0] != reg[:, 2]) & (reg[:, 1] != reg[:, 3])
        r.equal("lanes 0 and 1 in one region, and no port shared with lanes 2 and 3: no stall", int(stalls[only].sum()), 0)


@part
def lookup_neighbours(r: Report) -> None:
    """With lanes in the neighbouring cores' memories, ``vldb.4x*`` also stalls whenever both load ports go to one neighbour."""
    rng = r.rng("neighbours")
    for _ in range(r.pick(4, 1)):
        tile = rng.integers(0, 4, (32, COUNT, 8))
        row = np.arange(32) % 4
        tile[row == 0] = np.where(tile[row == 0] == 0, 3, tile[row == 0])
        tile[row == 3] = np.where(tile[row == 3] == 2, 3, tile[row == 3])
        tile[:4] = np.where(tile[:4] == 1, 3, tile[:4])
        got, want, stalls, t, reg = lookups(tile, rng.integers(0, 4, tile.shape), rng)
        same = lambda i, j, t=t, reg=reg: (t[:, i] == t[:, j]) & (reg[:, i] == reg[:, j])
        shared = np.zeros(len(t), bool)
        for i in (0, 1):
            for j in (2, 3):
                shared |= (t[:, i] == t[:, j]) & (t[:, i] != 3)
        rule = same(0, 2) | same(1, 3) | shared
        r.arrays("values", got, want, lambda i, reg=reg, t=t: region_text(reg[i], t[i]))
        fewer = np.flatnonzero(stalls < rule)
        r.count("lookups that have to wait, do", int(rule.sum()), len(fewer), [region_text(reg[i], t[i]) for i in fewer[:2]])
        r.note(f"{int((stalls > rule).sum())} of {len(stalls)} lookups wait longer (the other cores load at the same time)")

