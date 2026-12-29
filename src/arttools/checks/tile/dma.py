"""The tile's DMA channels at the banks of its data memory, seen by watchpoints and the trace of the memory module: what one access is, how fast a
descriptor loop inside of the tile runs, and who goes first when two channels, or a channel and control packets, want a bank that the core uses."""

from __future__ import annotations

from typing import Any

import numpy as np

from ...isa import I
from ...npu.rig import DM, Rig, Write
from ..accesses import TM, odd, stream_header
from ..code import NOP, b, movxm
from ..report import Report, part
from ..scope import C, M, routes, scope

QUEUE_S2MM1, QUEUE_MM2S1, QUEUE_MM2S0 = 0x1DE0C, 0x1DE1C, 0x1DE14
SOURCE, SINK = 0x0900, 0x0A00  # lines of bank 0
VALID = 1 << 25  # word 5 of a descriptor, without a next one
TASK = lambda number: 255 << 16 | number  # a queue's entry that runs descriptor ``number`` 256 times: the loop ends by itself before the dispatch does
MM2S1_TO_S2MM1 = [(0x3F008, 0x80000002), (0x3F108, 0x80000000)]
RESET: list[Write] = [(-1, a, v) for a, v in ((0x1DE10, 2), (0x1DE10, 0), (0x1DE18, 2), (0x1DE18, 0), (0x1DE08, 2), (0x1DE08, 0), (0x3F008, 0))]
PAGE = 32  # cores a run


def _descriptor(k: int, number: int, at: int, words: int, last: int) -> list[tuple]:
    return [(k, 0x1D000 + 32 * number + 4 * i, v) for i, v in enumerate([(at // 4) << 14 | words, 0, 0, 0, 0, last])]


def _watch(at: int, *, read: bool, channels: bool = True, packets: bool = False) -> int:
    """A watchpoint on the 32-byte line of ``at``: reads or writes, of the DMA channels or of the AXI side (control packets)."""
    return int(read) << 31 | int(not read) << 30 | int(packets) << 29 | int(channels and not packets) << 28 | 0xFF << 16 | (at & 0xFFFF) >> 5


def _loop(k: int, words: int, source: int, sink: int, watch: tuple[int, int]) -> list[tuple]:
    """MM2S 1 -> S2MM 1 on core k's tile, one descriptor each, run again and again; the core starts MM2S 1."""
    return [*[(k, a, v) for a, v in MM2S1_TO_S2MM1], *_descriptor(k, 1, source, words, VALID), *_descriptor(k, 2, sink, words, VALID),
            (k, 0x14100, watch[0]), (k, 0x14104, watch[1]), (k, QUEUE_S2MM1, TASK(2))]


def _start(bundles: int) -> tuple[list[bytes], list[bytes]]:
    """(before, body): the core pushes descriptor 1 into MM2S 1 and then does nothing."""
    before = [movxm("p2", TM + QUEUE_MM2S1), movxm("r1", TASK(1))]
    return before, [b(I("ST_TM_idx_imm", src="r1", ptr="p2", imm=0)), *[NOP] * bundles]


def _run_loops(rig: Rig, cases: list[dict], events: list[str]) -> list[dict[int, list[int]]]:
    """Per case ("words", "source", "sink", "watch") the cycles of the memory module's events."""
    out: list[dict[int, list[int]]] = []
    before, body = _start(700)
    for at in range(0, len(cases), PAGE):
        some = cases[at:at + PAGE]
        setup = [e for k, c in enumerate(some) for e in _loop(k, c["words"], c["source"], c["sink"], c["watch"])]
        o = scope(rig, [body] * len(some), core_events=[], mem_events=[M[e] for e in events], before=[before] * len(some), setup=setup, after=RESET)
        out += [x["mem"] for x in o]
    return out


ENDS = ["WATCHPOINT_0", "WATCHPOINT_1", "DMA_MM2S_1_FINISHED_BD", "DMA_S2MM_1_FINISHED_BD"]
LIST = ((1, 0), (2, 0), (4, 0), (4, 16), (4, 8), (8, 0), (8, 16), (8, 4), (12, 0), (16, 0), (16, 16), (16, 4), (32, 0), (32, 4), (64, 0), (64, 28))


def _describe(c: dict) -> str:
    return f"{c['words']} words at byte {c['offset']} of a line, {'the S2MM writes' if c['write'] else 'the MM2S reads'}"


@part
def one_line_an_access(r: Report) -> None:
    """A DMA access to data memory is one line of up to 32 bytes: a buffer descriptor makes one access for each line that it touches."""
    rng = r.rng()
    shapes = [*LIST, *[(int(rng.integers(1, 65)), 4 * int(rng.integers(16))) for _ in range(r.pick(48, 0))]]
    cases: list[dict[str, Any]] = []
    for (words, offset), write in ((s, w) for s in shapes for w in (False, True)):
        source, sink = SOURCE + offset, SINK + offset
        base = SINK if write else SOURCE
        cases.append({"words": words, "offset": offset, "write": write, "source": source, "sink": sink,
                      "watch": (_watch(base, read=not write), _watch(base + 32, read=not write))})
    with Rig() as rig:
        seen = _run_loops(rig, cases, ENDS)
    got, expected = [], []
    for c, x in zip(cases, seen, strict=True):
        ends = x.get(3 if c["write"] else 2, [])
        n = min(8, len(ends) // 2)
        lo, hi = (ends[len(ends) // 3], ends[len(ends) // 3 + n]) if n else (0, 0)
        got.append([n > 3, *[sum(lo < t <= hi for t in x.get(slot, [])) for slot in (0, 1)]])
        first, end = c["offset"], c["offset"] + 4 * c["words"]
        expected.append([True, *[n * int(first < 32 * j + 32 and end > 32 * j) for j in (0, 1)]])
    r.arrays("descriptors seen, and accesses of the first and of the second line in that many descriptors", np.array(got, int), np.array(expected, int),
             lambda k: _describe(cases[k]))


@part
def cycles_of_a_descriptor(r: Report) -> None:
    """Inside of a tile a stream moves 8 bytes a cycle and each descriptor costs one cycle more: W words at a multiple of 8 take ceil(W / 2) + 1 cycles."""
    rng = r.rng()
    sizes = r.pick(list(range(1, 65)), [1, 2, 3, 4, 5, 8, 9, 12, 16, 17, 24, 31, 32, 33, 63, 64])
    cases: list[dict[str, Any]] = []
    for words in sizes:
        source, sink = (at + 8 * int(rng.integers(4)) for at in (SOURCE, SINK))
        cases.append({"words": words, "source": source, "sink": sink, "watch": (_watch(SOURCE, read=True), _watch(SINK, read=False))})
    with Rig() as rig:
        seen = _run_loops(rig, cases, ENDS)
    for slot, name in ((2, "MM2S"), (3, "S2MM")):
        got, expected = [], []
        for c, x in zip(cases, seen, strict=True):
            p = (c["words"] + 1) // 2 + 1
            gaps = np.diff(x.get(slot, []))[3:11]
            total = int(gaps.sum())
            # (single gaps vary by a cycle, for some sizes and places of the descriptor)
            got.append([len(gaps), 8 * p if abs(total - 8 * p) <= 1 else total])
            expected.append([8, 8 * p])
        r.arrays(f"8 gaps between ends of {name} descriptors: their number, and their sum to a cycle", np.array(got), np.array(expected),
                 lambda k: f"{cases[k]['words']} words, source {cases[k]['source']:#x}, sink {cases[k]['sink']:#x}")


@part
def write_follows_read(r: Report) -> None:
    """In a DMA loop inside of a tile, the S2MM write follows its MM2S read by 11 cycles for up to 4 words, and by 13 cycles for a whole line."""
    short = [(words, offset) for words in (1, 2, 3, 4) for offset in (0, 8, 16, 24) if offset + 4 * words <= 32]
    lines = [(words, offset) for words in (8, 16, 32, 64) for offset in (0, 32)]
    shapes = r.pick(short + lines, [short[0], short[3], short[-1], lines[0], lines[-1]])
    cases: list[dict[str, Any]] = [{"words": w, "offset": o, "source": SOURCE + o, "sink": SINK + o,
              "watch": (_watch(SOURCE + o // 32 * 32, read=True), _watch(SINK + o // 32 * 32, read=False))} for w, o in shapes]
    with Rig() as rig:
        seen = _run_loops(rig, cases, ENDS)
    got, expected = [], []
    for c, x in zip(cases, seen, strict=True):
        reads, writes = x.get(0, [])[:8], x.get(1, [])[:8]
        gaps = [w - a for a, w in zip(reads, writes, strict=False)] or [0]
        got.append([len(reads), len(writes), min(gaps), max(gaps)])
        d = 11 if c["words"] <= 4 else 13
        expected.append([8, 8, d, d])
    r.arrays("the first 8 reads of a line and writes of its copy, and the smallest and largest time between a pair", np.array(got), np.array(expected),
             lambda k: f"{cases[k]['words']} words at byte {cases[k]['offset']}")


def _window(x: dict, cycles: int = 0) -> tuple[int, int]:
    """The ``cycles`` after the first of the core's events of slot 0, or else all up to the last; without the edges."""
    seen = x["core"].get(0, [0])
    return seen[0] + 10, seen[0] + 10 + cycles if cycles else seen[-1] - 10


@part
def two_readers(r: Report) -> None:
    """Two MM2S channels that want one bank, which the core loads in every cycle, take turns 2 : 1 for channel 0."""
    n = r.pick(32, 4)
    rng = r.rng()
    get, ldb = I("MOV_lda", dst="r6"), I("VLDB_dmw_ldb_idx_imm", dst="wl5", ptr="p1", imm=0)
    bodies, befores, setups = [], [], []
    for k in range(n):
        l0, l1, l2, own = (int(a) * 64 + 0x900 for a in rng.permutation(32)[:4])  # (four lines of bank 0)
        setups.append([*[(k, a, v) for a, v in ((0x3F000, 0x80000001), (0x3F104, 0x80000000), *MM2S1_TO_S2MM1)], *_descriptor(k, 1, l0, 2, VALID),
                       *_descriptor(k, 2, l1, 2, VALID), *_descriptor(k, 3, l2, 2, VALID), (k, 0x14100, _watch(l0, read=True)),
                       (k, 0x14104, _watch(l1, read=True)), (k, QUEUE_S2MM1, TASK(3))])
        # (MM2S 0 runs its descriptor 75 times: the 150 words that the core takes from its stream)
        befores.append([movxm("p2", TM + QUEUE_MM2S1), movxm("p0", TM + QUEUE_MM2S0), movxm("p1", DM + own), movxm("r2", TASK(2)), movxm("r3", 1 | 74 << 16)])
        bodies.append([b(I("ST_TM_idx_imm", src="r3", ptr="p0", imm=0)), b(I("ST_TM_idx_imm", src="r2", ptr="p2", imm=0)), *[NOP] * 10,
                       *[b(get)] * 40, *[b(get, ldb)] * 90, *[b(get)] * 20])
    with Rig() as rig:
        ms = routes(rig)  # (MM2S 0 feeds the output of every dispatch: the other masters that it feeds let go of it for this one)
        cut = [(k, 0x3F000 + 4 * i, 0) for k in range(n) for i, v in enumerate(ms[k]) if i and v == 0x80000001]
        back = [(k, a, 0x80000001) for k, a, _ in cut]
        out = scope(rig, bodies, core_events=[C["MEMORY_STALL"]], mem_events=[M[e] for e in ("WATCHPOINT_0", "WATCHPOINT_1")], before=befores,
                    setup=[e for s in setups for e in s] + cut, after=[*RESET, (-1, 0x3F000, 0), *back])
    got, expected = [], []
    for x in out:
        lo, hi = _window(x, 120)  # (both channels have descriptors to move all of this time)
        turns = [channel for t, channel in sorted((t, channel) for channel in (0, 1) for t in x["mem"].get(channel, [])) if lo <= t <= hi]
        # of each three accesses in a row, one is channel 1's
        threes = [sum(turns[i:i + 3]) for i in range(len(turns) - 2)] or [0]
        got.append([len(turns) >= 45, min(threes), max(threes)])
        expected.append([True, 1, 1])
    r.arrays("accesses of both while the core waits for the bank; of each three in a row, the fewest and the most that are channel 1's", np.array(got, int),
             np.array(expected, int), lambda k: f"core {k}")


@part
def packets_wait_their_place(r: Report) -> None:
    """Against a core that uses a bank in every cycle, control packets are served 5, 10, 15, ... accesses apart, in the same place as S2MM 1."""
    n = r.pick(32, 4)
    rng = r.rng()
    lda = I("VLDA_dmw_lda_w_idx_imm", dst="wl4", ptr="p1", imm=0)
    ldb = I("VLDB_dmw_ldb_idx_imm", dst="wl5", ptr="p1", imm=0)
    send = [I("MOV_st_mMStream_tlast_imm", src="r4"), I("MOV_st_mMStream_tlast_imm", src="r5"), I("MOV_tlast", src="r6")]
    bodies, befores, setup, cases = [], [], [], []
    for k in range(n):
        loads, channels = [[lda], [lda, ldb]][k & 1], k >> 1 & 1
        l1, l2, target, own = (int(a) * 64 + 0x900 for a in rng.permutation(32)[:4])
        words = [stream_header(0), odd(target), 0xAAAA5555]
        setup += [*[(k, a, v) for a, v in (*MM2S1_TO_S2MM1, (0x3F00C, 0x80000000), (0x3F100, 0x80000000))], *_descriptor(k, 2, l1, 2, VALID),
                  *_descriptor(k, 3, l2, 2, VALID), (k, 0x14100, _watch(target, read=False, packets=True)), (k, 0x14104, _watch(l2, read=False)),
                  *([(k, QUEUE_S2MM1, TASK(3))] if channels else [])]
        befores.append([movxm("p2", TM + QUEUE_MM2S1), movxm("p1", DM + own), movxm("r2", TASK(2)), *[movxm(f"r{4 + i}", w) for i, w in enumerate(words)]])
        idle = b(*loads)
        packets = [y for g in rng.integers(6, 13, 12) for y in (*[b(x, *loads) for x in send], *[idle] * int(g))]
        start = b(I("ST_TM_idx_imm", src="r2", ptr="p2", imm=0)) if channels else NOP
        bodies.append([start, *[NOP] * 30, *[idle] * 10, *packets, *[idle] * 20, *[NOP] * 60])
        cases.append((len(loads), channels))
    with Rig() as rig:
        out = scope(rig, bodies, core_events=[C["INSTR_LOAD"]], mem_events=[M[e] for e in ("WATCHPOINT_0", "WATCHPOINT_1")], before=befores,
                    setup=setup, after=[*RESET, (-1, 0x3F00C, 0)])
    got, expected, shared = [], [], []
    for x, (_, channels) in zip(out, cases, strict=True):
        lo, hi = _window(x)
        sent = [t for t in x["mem"].get(0, []) if lo <= t <= hi]
        got.append([len(sent) >= 6, sum(g % 5 != 0 for g in np.diff(sent).tolist())])
        expected.append([True, 0])
        if channels:
            written = [t for t in x["mem"].get(1, []) if lo <= t <= hi]
            shared.append([len(written) >= 6, len({t % 5 for t in [*sent, *written]})])
    where = lambda k: f"core {k}: {cases[k][0]} loads a bundle, DMA {'on' if cases[k][1] else 'off'}"
    r.arrays("packets written while the core loads, and gaps between them that are no multiple of 5", np.array(got, int), np.array(expected, int), where)
    with_dma = [k for k in range(n) if cases[k][1]]
    r.arrays("writes of S2MM 1 and of the packets: enough of them, and residues mod 5 of their cycles", np.array(shared, int),
             np.array([[1, 1]] * len(with_dma)), lambda i: where(with_dma[i]))

