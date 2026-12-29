"""A core reaches the host's memory by itself: control packets to its shim write addresses into buffer descriptors and push them into the shim's DMA.

Core 0 (column 0, row 2) sends on its one stream output through its memory tile to the shim's TileControl. The routes are register writes of the dispatch,
taken back before it ends; what is written back is what ``npu/design/array.pdi`` sets there."""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

from ...isa import transactions as txn
from ...npu.device import Buffer
from ...npu.rig import DM, Rig
from ..accesses import accesses, odd, packet, stream_header
from ..code import NOP, Code, I, b, movxm
from ..report import Report, part

SHIM, MEMTILE, CORE = (0, 0), (0, 1), 0
ENABLE = 1 << 31
BD_REGISTERS, LOCK_VALUES = 0x1D000, 0x14000  # of the shim
PUSH_MM2S0, PUSH_S2MM1, S2MM1_STATUS = txn.QUEUE[txn.MM2S][0], txn.QUEUE[txn.S2MM][1], txn.QUEUE_STATUS[txn.S2MM][1]
DEMUX = 0x1F004  # of the shim; bit 6: South 3 of the switch goes to S2MM 1
QUEUE_SIZE, RUNNING, OVERFLOW = 7 << 20, 1 << 19, 1 << 18  # fields of a DMA channel's status
ANSWER = 5  # the packet id of the shim TileControl's answers
MARK = 0x600D
# The budget of a dispatch in core cycles (9 ms): far more than a part needs, since a core that is cut off in the middle of its reads leaves the shim's DMA
# and its queue waiting for it, and the next dispatch hangs
BUDGET = 1 << 24
CALL_BUDGET, MOST_POLLS = 1 << 26, 1 << 15  # of a dispatch with calls of the host, whose thread may sleep for milliseconds: the core gives up well before the end

# Routes: (tile, register, value, what the array configuration has there; None: it stays)
# the core's packets: core -> South 1, memtile North 1 -> South 1; and the way back: memtile South 2 -> North 2, core's South 2 -> core
TO_SHIM = [(CORE, 0x3F018, ENABLE, 0x80000012), (CORE, 0x3F100, ENABLE, None), (CORE, 0x3F11C, ENABLE, 0), (CORE, 0x3F000, ENABLE | 7, 0),
           (MEMTILE, 0xB000C, 0, 0x8000000E), (MEMTILE, 0xB0138, ENABLE, None), (MEMTILE, 0xB0020, ENABLE | 14, 0), (MEMTILE, 0xB0124, ENABLE, 0),
           (MEMTILE, 0xB0034, ENABLE | 9, 0)]
CONTROL = [(SHIM, 0x3F13C, ENABLE, 0), (SHIM, 0x3F000, ENABLE | 15, 0)]  # the shim's North 1 -> its TileControl
# the TileControl's answers (id 5, slot 1 of its slave port: slot 0 takes the task-complete tokens to the firmware) -> North 2
ANSWERS = [(SHIM, 0x3F204, 0x051F0104, 0), (SHIM, 0x3F038, 0xC000000C, 0)]
DATA = [(SHIM, 0x3F03C, 0, 0x80000005), (SHIM, 0x3F038, ENABLE | 5, 0)]  # MM2S 0 -> North 2 (to the core), not to the memtile
# one stream, split by the packet id at the shim's North 1: id 0 -> TileControl, id 1 -> South 3 without its header (S2MM 1)
SPLIT = [(SHIM, 0x3F13C, 0xC0000000, 0), (SHIM, 0x3F2F0, 0x001F0101, 0), (SHIM, 0x3F2F4, 0x011F0102, 0), (SHIM, 0x3F000, 0xC0000009, 0),
         (SHIM, 0x3F014, 0xC000008A, 0)]
# MM2S 0 in packets of id 6 and the TileControl's answers share North 2
BOTH = [(SHIM, 0x3F03C, 0, 0x80000005), (SHIM, 0x3F114, 0xC0000000, 0x80000000), (SHIM, 0x3F250, 0x061F0104, 0), *ANSWERS]

Writes = list[tuple]


def route(*groups: list) -> tuple[Writes, Writes]:
    """(register writes before the cores start, writes that take them back) of the groups; a later group overrides an earlier one."""
    regs = {(tile, offset): (value, before) for g in groups for tile, offset, value, before in g}
    return [(*k, v) for k, (v, _) in regs.items()], [(*k, old) for k, (_, old) in regs.items() if old is not None]


def shim_register(rig: Rig, offset: int) -> int:
    """A register of the shim of column 0, read by the core with a control packet."""
    setup, after = route(TO_SHIM, CONTROL, ANSWERS)
    script = [*packet(offset, 1, op=1, back=ANSWER), ("wait", 60), ("ss",), ("ss",)]
    return accesses(rig, [script], setup=setup, after=after)[0]["v"][-1]


def demux(rig: Rig) -> list[tuple]:
    """The route group that gives South 3 of the shim's switch to S2MM 1."""
    old = shim_register(rig, DEMUX)
    return [(SHIM, DEMUX, old | 1 << 6, old)]


def bd(number: int, address: int, nbytes: int, **fields: Any) -> Writes:
    """The register writes of a shim buffer descriptor."""
    t = txn.Txn()
    t.shim_bd(0, number, address=address, nbytes=nbytes, **fields)
    return [(SHIM, BD_REGISTERS + 32 * number + 4 * i, int(w)) for i, w in enumerate(t.words()[-8:])]


@contextlib.contextmanager
def host_buffer(rig: Rig, size: int) -> Generator[Buffer]:
    """A buffer of the context's whose addresses share their upper 32 bits (a core computes the lower word only)."""
    tried: list[Buffer] = [rig.device.buffer(size)]
    while (tried[-1].address & 0xFFFFFFFF) + size >= 1 << 32 and len(tried) < 4:
        tried.append(rig.device.buffer(size))
    try:
        assert (tried[-1].address & 0xFFFFFFFF) + size < 1 << 32, "no buffer below a 4 GB boundary"
        yield tried[-1]
    finally:
        for x in tried:
            x.free()


def send(reg: str, last: bool = False) -> bytes:
    return b(I("MOV_tlast" if last else "MOV_st_mMStream_tlast_imm", src=reg))


def take(reg: str) -> bytes:
    """A word of the stream input (the core waits for it)."""
    return b(I("MOV_lda", dst=reg))


def count(dst: str) -> bytes:
    """The cycle counter into an l register (l5: r10, l6: r12, l7: r14, l12: r24, l13: r26)."""
    return b(I("MOV_alu_mv_mv_mv_cntr2l", dst=dst))


def store(reg: str, pointer: str = "p1") -> bytes:
    return b(I("ST_dms_sts_pstm_nrm_imm", src=reg, ptr=pointer, imm=4))


def load(reg: str, pointer: str) -> bytes:
    return b(I("LDA_dms_lda_pstm_nrm_imm", dst=reg, ptr=pointer, imm=4))


def add(reg: str, imm: int) -> bytes:
    return b(I("ADD_add_r_ri", d0=reg, s0=reg, imm=imm))


def program_start(**regs: int) -> Code:
    """A program from address 0: the loop registers off, the given registers."""
    c = Code(0)
    c.add(movxm("lc", 0), movxm("le", 0xFFFFF), movxm("ls", 0), *[movxm(r, v) for r, v in regs.items()], *[NOP] * 8)
    return c


def align(c: Code) -> int:
    c.at((c.pc + 15) & ~15)
    return c.pc


def program_end(c: Code) -> bytes:
    c.add(b(I("DONE")))
    here = align(c)
    c.add(b(I("J_lng", i=here)), *[NOP] * 5)
    return c.build()


# --- reads ----------------------------------------------------------------------------------------------------------------

CHASE_BD, HOPS = 5, 512


def chase_program(words: int, hops: int) -> bytes:
    """Writes the pointer of the line it just read into the BD, pushes it, reads the next line; per hop: the time of the request, of the first word and
    of the last one, the pointer, the last word."""
    c = program_start(p1=DM, r0=stream_header(0), r2=odd(BD_REGISTERS + 32 * CHASE_BD + 4), r3=odd(PUSH_MM2S0), r4=CHASE_BD, r7=hops, r5=0)
    c.add(take("r1"), *[NOP] * 10)  # (the first pointer: the transaction pushed the BD once)
    c.add(*[take("r5")] * (words - 1), *[NOP] * 8)
    top = align(c)
    c.add(count("l5"), send("r0"), send("r2"), send("r1", True), send("r0"), send("r3"), send("r4", True))
    c.add(take("r1"), *[NOP] * 8, count("l6"), *[take("r5")] * (words - 1), *[NOP] * 8, count("l7"))
    c.add(add("r7", -1), *[store(r) for r in ("r10", "r12", "r14", "r1", "r5")], b(I("JNZ", s0="r7", i=top)), *[NOP] * 5)
    c.add(movxm("r9", MARK), NOP, store("r9"), *[NOP] * 8)
    return program_end(c)


def chase(r: Report, *, mb: int, words: int, hops: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """A walk through a table of lines in random order, each line read because the line before named it.
    -> (per hop [5]: the three times, the pointer, the last word; the pointers expected; the last words expected; the end mark)."""
    line = max(64, 4 * words)
    n = (mb << 20) // line
    ring = r.rng("chase", mb, words).permutation(n)
    follows = np.empty(n, np.int64)
    follows[ring] = np.roll(ring, -1)
    with Rig() as rig, host_buffer(rig, mb << 20) as buf:
        lo = buf.address & 0xFFFFFFFF
        table = buf.array.view(np.uint32).reshape(n, line // 4)
        table[:, words - 1] = np.arange(n, dtype=np.uint32) * 0x9E3779B1
        table[:, 0] = lo + follows * line
        buf.to_device()
        setup, after = route(TO_SHIM, CONTROL, DATA)
        setup += [*bd(CHASE_BD, buf.address + int(ring[0]) * line, 4 * words), (SHIM, PUSH_MM2S0, CHASE_BD)]
        out = rig.run([chase_program(words, hops)], None, out_len=20 * hops + 16, setup=setup, after=after, cycles=BUDGET)[0].view(np.uint32)
    pointers = lo + ring[(np.arange(hops) + 2) % n] * line
    last = (ring[(np.arange(hops) + 1) % n] * 0x9E3779B1) & 0xFFFFFFFF
    return out[:5 * hops].reshape(hops, 5).astype(np.int64), pointers, last, int(out[5 * hops])


@part
def reads(r: Report) -> None:
    """A core reads the host's memory by itself: it writes an address into a shim BD and pushes the BD by control packets, the data comes on its stream."""
    for mb, words in r.pick(((1, 1), (1, 16), (64, 16), (64, 256)), ((1, 16),)):
        hops = r.pick(HOPS, 64)
        out, pointers, last, mark = chase(r, mb=mb, words=words, hops=hops)
        r.equal(f"end mark, {mb} MB, {words} words", mark, MARK)
        r.arrays(f"pointers of a chain of dependent reads of {4 * words} bytes in {mb} MB", out[:, 3], pointers, lambda k: f"hop {k}")
        if words > 1:
            r.arrays(f"last words of the reads of {4 * words} bytes in {mb} MB", out[:, 4], last, lambda k: f"hop {k}")


@part(speed=True)
def read_latency(r: Report) -> None:
    """Cycles from the first word of a read request to the data, random 64 bytes; some reads take thousands (address translation)."""
    # (as many reads with --quick: the first one of each page takes longer; all of these depend on the address translation of the buffer's pages and on what else the host does: the numbers are of a quiet host)
    for mb, strix_first, strix_all, strix_p90, strix_slow in ((1, 436, 460, 843, 4), (64, 893, 917, 1072, 73)):
        out = chase(r, mb=mb, words=16, hops=HOPS)[0]
        first, whole = out[:, 1] - out[:, 0] - 9, out[:, 2] - out[:, 0] - 9  # (9 cycles of the code's own are between the two counter reads)
        r.speed(f"first data word after the request, {mb} MB, median", np.median(first), strix_first, "cycles")
        r.speed(f"all 16 words, {mb} MB, median", np.median(whole), strix_all, "cycles")
        r.speed(f"first data word, {mb} MB, 90th percentile", np.percentile(first, 90), strix_p90, "cycles")
        r.speed(f"reads of 512 that take over 1000 cycles, {mb} MB", 512 * float((first > 1000).mean()), strix_slow, "reads")


GATHER_BDS, RESULTS = range(4, 12), 0xFF00
SIZES, WINDOWS = (16, 64, 256), (1, 2, 3, 4, 5)


def gather_program(words: int, count_: int, window: int) -> bytes:
    """Random reads with ``window`` requests in flight: the requests are in data memory (6 stream words each); at the end the two times, the last word,
    the sum of the last words of all reads and the end mark."""
    regs = [f"r{i}" for i in range(10, 16)]
    c = program_start(p0=DM, p1=DM + RESULTS, r7=count_ - window, r8=0)
    ask = [*[load(x, "p0") for x in regs], *[NOP] * 5, *[send(x, i % 3 == 2) for i, x in enumerate(regs)]]
    receive = [take("r5")] * (words - 1) + [take("r4")]
    total = b(I("ADD_alu_r_rr", d0="r8", s0="r8", s1="r4"))
    c.add(count("l12"), *ask * window)
    top = align(c)
    c.add(*receive, *ask, add("r7", -1), total, b(I("JNZ", s0="r7", i=top)), *[NOP] * 5)
    c.add(*[*receive, *[NOP] * 8, total] * window, *[NOP] * 8, count("l13"), NOP, *[store(x) for x in ("r24", "r26", "r4", "r8")])
    c.add(movxm("r9", MARK), NOP, store("r9"), *[NOP] * 8)
    return program_end(c)


def gather(r: Report, rig: Rig, buf: Buffer, *, words: int, window: int, requests: int) -> tuple[int, tuple[int, int, int], tuple[int, int, int]]:
    """One run of ``gather_program`` over ``buf``, whose word i holds i. -> (cycles; the last word, the sum, the end mark; the same as expected)."""
    lo = buf.address & 0xFFFFFFFF
    at = r.rng("gather", words, window).integers(0, buf.size // (4 * words), requests) * 4 * words
    table = np.zeros((requests, 6), np.uint32)
    for i, a in enumerate(at):
        n = GATHER_BDS[i % len(GATHER_BDS)]
        table[i] = stream_header(0), odd(BD_REGISTERS + 32 * n + 4), lo + int(a), stream_header(0), odd(PUSH_MM2S0), n
    data = np.zeros((1, 24 * requests), np.uint8)
    data.view(np.uint32)[0] = table.reshape(-1)
    setup, after = route(TO_SHIM, CONTROL, DATA)
    setup += [w for n in GATHER_BDS for w in bd(n, buf.address, 4 * words)]
    out = rig.run([gather_program(words, requests, window)], data, setup=setup, after=after, cycles=BUDGET)[0, RESULTS:].view(np.uint32)
    ends = (at + 4 * words - 4) // 4
    got = int(out[2]), int(out[3]), int(out[4])
    return int(out[1] - out[0]) & 0xFFFFFFFF, got, (int(ends[-1]), int(ends.sum()) & 0xFFFFFFFF, MARK)


@part
def reads_queued(r: Report) -> None:
    """A core can have five reads of the host's memory in flight (the shim's DMA runs one and queues four); its stream brings at most 4 bytes a cycle."""
    requests = r.pick(1024, 64)
    with Rig() as rig, host_buffer(rig, 64 << 20) as buf:
        buf.array.view(np.uint32)[:] = np.arange(buf.size // 4, dtype=np.uint32)
        buf.to_device()
        for words in r.pick(SIZES, (16,)):
            for window in r.pick(WINDOWS, (5,)):
                cycles, got, want = gather(r, rig, buf, words=words, window=window, requests=requests)
                r.equal(f"{4 * words} bytes, {window} in flight: the last read's last word, the sum of all reads' last words, the end mark", got, want)
                r.equal(f"{4 * words} bytes, {window} in flight: cycles for each word of the reads, at least one", cycles >= words * requests, True)


@part(speed=True)
def read_rate(r: Report) -> None:
    """Bytes a cycle of random reads of the host's memory with 1 to 5 requests in flight."""
    strix = {16: (0.072, 0.07, 0.12, 0.203, 0.31), 64: (0.11, 0.26, 0.43, 0.73, 1.16), 256: (0.48, 0.72, 1.37, 2.92, 3.52)}  # (medians of 15 runs, which differ by a factor of up to 4)
    requests = 1024
    with Rig() as rig, host_buffer(rig, 64 << 20) as buf:
        buf.array.view(np.uint32)[:] = np.arange(buf.size // 4, dtype=np.uint32)
        buf.to_device()
        for words in SIZES:
            for window in WINDOWS:
                cycles = gather(r, rig, buf, words=words, window=window, requests=requests)[0]
                r.speed(f"reads of {4 * words} bytes, {window} in flight", 4 * words * requests / cycles, strix[words][window - 1], "bytes/cycle")


# --- writes ---------------------------------------------------------------------------------------------------------------

SCATTER_BDS, DATA_AT, FILL = range(4, 12), 0x1000, 0xEEEEEEEE


def scatter_program(words: int, writes: int, *, paced: bool) -> bytes:
    """Per write 7 + ``words`` stream words from data memory (the BD's address, the push, the data packet) and the time. paced (at most 8 words): before each
    push the core reads the channel's status by packet until fewer than 4 tasks are queued."""
    n = 7 + words
    ask = {"r24": stream_header(0), "r25": odd(S2MM1_STATUS | 1 << 22 | ANSWER << 24), "r26": 4 << 20} if paced else {}
    c = program_start(p1=DM + DATA_AT, p2=DM, r7=writes, **ask)
    top = align(c)
    c.add(*[load(f"r{8 + i}", "p1") for i in range(n)], *[NOP] * 8, count("l1"))
    sends = [send(f"r{8 + i}", i in (2, 5, n - 1)) for i in range(n)]
    c.add(*sends[:3])
    if paced:
        full = align(c)
        c.add(send("r24"), send("r25", True), take("r27"), take("r27"), *[NOP] * 8, b(I("AND", d0="r28", s0="r27", s1="r26")), NOP)
        c.add(b(I("JNZ", s0="r28", i=full)), *[NOP] * 5)
    c.add(*sends[3:], store("r2", "p2"))
    c.add(add("r7", -1), NOP, b(I("JNZ", s0="r7", i=top)), *[NOP] * 5)
    c.add(movxm("r9", MARK), NOP, store("r9", "p2"), *[NOP] * 8)
    return program_end(c)


def scatter(r: Report, *, mb: int, words: int, writes: int, paced: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Writes of ``words`` words to random 64-byte lines. -> (the buffer as lines of 16 words, each write's line, its data, the times, the end mark)."""
    rng = r.rng("scatter", mb, words)
    at = rng.choice((mb << 20) // 64, writes, replace=False)
    data = rng.integers(0, 1 << 32, (writes, words), dtype=np.uint32)
    with Rig() as rig, host_buffer(rig, mb << 20) as buf:
        buf.array.view(np.uint32)[:] = FILL
        buf.to_device()
        stream = np.zeros((1, 4 * writes * (7 + words) + DATA_AT), np.uint8)
        q = stream[0, DATA_AT:].view(np.uint32).reshape(writes, 7 + words)
        for k in range(writes):
            n = SCATTER_BDS[k % len(SCATTER_BDS)]
            q[k, :7] = (stream_header(0), odd(BD_REGISTERS + 32 * n + 4), (buf.address & 0xFFFFFFFF) + int(at[k]) * 64,
                        stream_header(0), odd(PUSH_S2MM1), n, stream_header(1))
        q[:, 7:] = data
        setup, after = route(TO_SHIM, CONTROL, SPLIT, ANSWERS, demux(rig))
        setup += [w for n in SCATTER_BDS for w in bd(n, buf.address, 4 * words)]
        out = rig.run([scatter_program(words, writes, paced=paced)], stream, out_len=4 * writes + 16, setup=setup, after=after, cycles=BUDGET)[0].view(np.uint32)
        buf.from_device()
        lines = buf.array.view(np.uint32).reshape(-1, 16).copy()
    return lines, at, data, out[:writes].astype(np.int64), int(out[writes])


@part
def writes(r: Report) -> None:
    """A core writes the host's memory by itself: two control packets set a shim BD to the address and push it to S2MM 1, a packet carries the data."""
    for mb, words in r.pick(((1, 4), (1, 16), (64, 4), (64, 16)), ((1, 16),)):
        compare_writes(r, f"writes of {4 * words} bytes in a row (the stream holds the core back) to random lines of {mb} MB", mb=mb, words=words)


def compare_writes(r: Report, what: str, *, mb: int, words: int, paced: bool = False) -> None:
    lines, at, data, _, mark = scatter(r, mb=mb, words=words, writes=r.pick(256, 64), paced=paced)
    r.equal(f"{what}: end mark", mark, MARK)
    r.arrays(what, lines[at, :words], data, [f"write {k}, line {line}" for k, line in enumerate(at.tolist())].__getitem__)
    lines[at, :words] = FILL
    r.equal(f"{what}: words that no write names and that changed", int((lines != FILL).sum()), 0)


@part
def paced_writes(r: Report) -> None:
    """A core writes single words of the host's memory if it reads the queue's size by control packet before each push and waits while it is 4."""
    for mb in r.pick((1, 64), (1,)):
        compare_writes(r, f"paced writes of 4 bytes to random lines of {mb} MB", mb=mb, words=1, paced=True)


@part
def short_writes(r: Report) -> None:
    """One-word writes sent in a row overrun the shim's task queue: a push is lost and the later data lands at later writes' addresses."""
    count_ = r.pick(256, 64)
    lines, at, data, _, mark = scatter(r, mb=1, words=1, writes=count_)
    r.equal("end mark (the core does not stall on a lost push)", mark, MARK)
    value = lines[at, 0]
    right = value == data[:, 0]
    landed = np.flatnonzero(value != FILL)
    whose = {int(x): k for k, x in enumerate(data[:, 0])}
    sender = np.array([whose.get(int(x), -1) for x in value[landed]])  # whose data is at the address of write landed[i]
    r.note(f"{int(right.sum())} of {count_} writes right")
    r.equal("a push of one-word writes in a row is lost", bool(right.sum() < count_), True)
    r.equal("the writes before the first lost push are right, none after it", right.tolist(), (np.arange(count_) < np.argmin(right)).tolist())
    r.equal("data that no write sent", int((sender < 0).sum()), 0)
    r.equal("data lands at its own or a later write's address, never at an earlier one", int((sender > landed).sum()), 0)
    r.equal("the data keeps its order", bool((np.diff(sender) > 0).all()), True)
    r.equal("the lines that no write names are unchanged", int((np.delete(lines, at, 0) != FILL).sum()), 0)


QUEUE_BDS, PUSHES = range(4, 16), 14


@part
def task_queue(r: Report) -> None:
    """A shim DMA channel queues 4 pushes behind the tasks it has taken and drops the next without a stall; its status shows the size and the loss."""
    ask = [*packet(S2MM1_STATUS, 1, op=1, back=ANSWER), ("wait", 100), ("ss",), ("ss",)]
    pushes = [e for n in range(PUSHES) for e in [*packet(PUSH_S2MM1, [QUEUE_BDS[n % len(QUEUE_BDS)]]), ("wait", 100), *ask]]

    def run(rig: Rig, buf: Buffer, script: list[tuple]) -> tuple[list[int], bool]:
        setup, after = route(TO_SHIM, CONTROL, SPLIT, ANSWERS, demux(rig))
        setup += [w for k, n in enumerate(QUEUE_BDS) for w in bd(n, buf.address + 64 * k, 16)]
        out = accesses(rig, [script], setup=setup, after=after)[0]
        return [out["v"][i] for i in [i for i, e in enumerate(script) if e[0] == "ss"][1::2]], out["done"]

    with Rig() as rig, host_buffer(rig, 4096) as buf:
        buf.array.view(np.uint32)[:] = FILL
        buf.to_device()
        status, through = run(rig, buf, pushes)  # no data yet: the channel takes some tasks ahead, then they wait in the queue
        sizes = [(x & QUEUE_SIZE) >> 20 for x in status]
        lost = [bool(x & OVERFLOW) for x in status]
        accepted = lost.index(True) if True in lost else PUSHES
        data = [("ms", w, int(i == 4)) for k in range(accepted) for i, w in enumerate((stream_header(1), *[(k + 1) << 16 | j for j in range(4)]))]
        after_data, sent = run(rig, buf, [*data, ("wait", 3000), *ask])
        buf.from_device()
        lines = buf.array.view(np.uint32).reshape(-1, 16)[:len(QUEUE_BDS), :4].copy()
    r.note(f"queued tasks after each push: {sizes}; {accepted} pushes accepted")
    r.equal("the core got through (no push stalls it)", (through, sent), (True, True))
    r.equal("the largest number of queued tasks", max(sizes), 4)
    r.equal("the queued tasks never get fewer while no data comes", bool((np.diff(sizes) >= 0).all()), True)
    r.equal("the first push that finds 4 queued is lost, and no earlier one (the status of the overflow)", accepted, sizes.index(4) + 1 if 4 in sizes else -1)
    r.equal("the overflow bit stays", all(lost[accepted:]), True)
    got = after_data[0]
    r.equal("queued tasks, running, overflow after the data of the accepted tasks",
            ((got & QUEUE_SIZE) >> 20, bool(got & RUNNING), bool(got & OVERFLOW)), (0, False, True))
    n = min(accepted, len(QUEUE_BDS))
    r.equal("BDs that got their data: those of the accepted pushes", (lines != FILL).all(1).tolist(), [True] * n + [False] * (len(QUEUE_BDS) - n))
    r.arrays("the data of the accepted pushes", lines[:n], (np.arange(1, n + 1, dtype=np.uint32)[:, None] << 16) + np.arange(4, dtype=np.uint32))


@part(speed=True)
def write_rate(r: Report) -> None:
    """Cycles of a core's write of 64 bytes to the host's memory; the first one waits for its address translation and stops the core."""
    for mb, strix_first, strix_median in ((1, 4185, 64), (64, 4394, 64)):
        _, _, _, times, _ = scatter(r, mb=mb, words=16, writes=256)
        gaps = np.diff(times)
        r.speed(f"a write of 64 bytes, {mb} MB, median", np.median(gaps), strix_median, "cycles")
        r.speed(f"the longest wait of a write, {mb} MB", gaps.max(), strix_first, "cycles")


# --- the fence -------------------------------------------------------------------------------------------------------------

FENCE_LOCK = 9  # of the shim
TRY = 0x40000 | FENCE_LOCK << 10 | 1 << 9 | (-1 & 0x7F) << 2  # a read of it acquires the lock by 1 if it can


def fence_program(words: int, rounds: int, *, wait: bool) -> bytes:
    """Per round: a block of the round's number to S2MM 1, lock tries by packet until one succeeds, the block's last word read back. Times: the
    last word sent, the lock taken, the word there; and the word."""
    c = program_start(p1=DM, r16=stream_header(0), r17=odd(PUSH_S2MM1), r18=4, r19=stream_header(1), r20=odd(PUSH_MM2S0), r21=5,
                      r22=odd(TRY | 1 << 22 | ANSWER << 24), r7=rounds, r6=0)
    top = align(c)
    c.add(add("r6", 1), movxm("r4", 0), *[NOP] * 3)
    c.add(send("r16"), send("r17"), send("r18", True), send("r19"), *[send("r6", i == words - 1) for i in range(words)], count("l5"))
    if wait:
        retry = align(c)
        c.add(send("r16"), send("r22", True), add("r4", 1), take("r1"), take("r1"), *[NOP] * 9, b(I("JZ", s0="r1", i=retry)), *[NOP] * 5)
    c.add(count("l6"), send("r16"), send("r20"), send("r21", True), take("r1"), take("r1"), *[NOP] * 8, count("l7"), *[NOP] * 3)
    c.add(*[store(x) for x in ("r10", "r12", "r14", "r1")], add("r7", -1), *[NOP] * 2, b(I("JNZ", s0="r7", i=top)), *[NOP] * 5)
    c.add(movxm("r9", MARK), NOP, store("r9"), *[NOP] * 8)
    return program_end(c)


def fence_run(r: Report, *, words: int, rounds: int, wait: bool) -> tuple[np.ndarray, int]:
    """-> (per round: three times and the word read back; the end mark)."""
    with Rig() as rig, host_buffer(rig, 4096) as buf:
        buf.array[:] = 0
        buf.to_device()
        setup, after = route(TO_SHIM, CONTROL, SPLIT, BOTH, demux(rig))
        lock: tuple = (SHIM, LOCK_VALUES + 16 * FENCE_LOCK, 0)
        setup += [lock, *bd(4, buf.address, 4 * words, release=(FENCE_LOCK, 1) if wait else None), *bd(5, buf.address + 4 * words - 4, 4, packet=6)]
        out = rig.run([fence_program(words, rounds, wait=wait)], None, out_len=16 * rounds + 16, setup=setup, after=[*after, lock],
                      cycles=BUDGET)[0].view(np.uint32)
    return out[:4 * rounds].reshape(rounds, 4).astype(np.int64), int(out[4 * rounds])


FENCE_SIZES = (1, 16, 64, 256)


@part
def fence(r: Report) -> None:
    """A shim BD's lock release is a fence: a core that takes the lock reads what the BD wrote to the host's memory, without the firmware."""
    rounds = r.pick(3500, 100)
    for words in FENCE_SIZES:
        out, mark = fence_run(r, words=words, rounds=rounds, wait=True)
        r.equal(f"end mark, {words} words", mark, MARK)
        r.arrays(f"the block of {words} words read back after the lock", out[:, 3], np.arange(1, rounds + 1), lambda k: f"round {k + 1}")
    out, mark = fence_run(r, words=256, rounds=r.pick(1000, 100), wait=False)
    r.equal("end mark without the lock", mark, MARK)
    r.arrays("without the lock a read right after a write of 256 words gets the round before", out[:, 3], np.arange(len(out)), lambda k: f"round {k + 1}")


@part(speed=True)
def fence_time(r: Report) -> None:
    """Cycles of write, fence and read back; the share of reads that are old when the core does not wait for the lock."""
    rounds = 1000  # (without the lock the reads of 1 and of 64 words are old in 1 % of the rounds of some runs and in all rounds of others)
    for words, strix_lock, strix_read, strix_old in ((1, 233, 402, 100), (16, 235, 388, 0), (64, 292, 388, 100), (256, 292, 405, 100)):
        out, _ = fence_run(r, words=words, rounds=rounds, wait=True)
        r.speed(f"last word of {words} sent -> lock taken, median", np.median(out[:, 1] - out[:, 0]), strix_lock, "cycles")
        r.speed(f"lock taken -> the block's last word back, {words} words, median", np.median(out[:, 2] - out[:, 1]), strix_read, "cycles")
        out, _ = fence_run(r, words=words, rounds=rounds, wait=False)
        r.speed(f"old reads without the lock, {words} words", 100 * float((out[:, 3] != np.arange(1, rounds + 1)).mean()), strix_old, "%")


# --- calls ------------------------------------------------------------------------------------------------------------------

REPLY_AT = 4096


def call_program(calls: int) -> bytes:
    """Per call: the call's number to the host (S2MM 1), then reads of the reply line until it holds 3 number + 1. Times before and after, the reads
    and the reply. After MOST_POLLS reads in all the core gives up, with no read on its way."""
    c = program_start(p1=DM, r16=stream_header(0), r17=odd(PUSH_S2MM1), r18=4, r19=stream_header(1), r20=odd(PUSH_MM2S0), r21=5, r7=calls, r6=0, r5=1,
                      r8=MOST_POLLS)
    c.add(b(I("J_lng", i=0x200)), *[NOP] * 5)
    give_up = c.add(b(I("DONE")), *[NOP] * 8)
    c.at(0x200)
    top = c.pc
    c.add(add("r6", 1), add("r5", 3), movxm("r4", 0), *[NOP] * 3, count("l5"))
    c.add(send("r16"), send("r17"), send("r18", True), send("r19"), send("r6", True))
    poll = align(c)
    c.add(send("r16"), send("r20"), send("r21", True), add("r4", 1), add("r8", -1), take("r1"), *[NOP] * 9)
    c.add(b(I("JZ", s0="r8", i=give_up)), *[NOP] * 5, b(I("NE", d0="r2", s0="r1", s1="r5")), *[NOP] * 3, b(I("JNZ", s0="r2", i=poll)), *[NOP] * 5)
    c.add(count("l6"), *[NOP] * 3, *[store(x) for x in ("r10", "r12", "r4", "r1")], add("r7", -1), *[NOP] * 2, b(I("JNZ", s0="r7", i=top)), *[NOP] * 5)
    c.add(movxm("r9", MARK), NOP, store("r9"), *[NOP] * 8)
    return program_end(c)


def answer(buf: Buffer, calls: int, dispatch: Future) -> int:
    """The host's side while the dispatch runs: polls the call word, writes the reply line. -> calls answered. The NPU does not look into the
    processor's caches: each look drops the line, each reply is written back."""
    words = buf.array.view(np.uint32)
    k = 1
    while k <= calls:
        buf.from_device(64, 0)
        if words[0] == k:
            words[REPLY_AT // 4] = 3 * k + 1
            buf.to_device(64, REPLY_AT)
            k += 1
        elif dispatch.done():
            break
    return k - 1


def run_calls(r: Report, calls: int) -> tuple[np.ndarray, int, int]:
    """-> (per call: two times, the reads of the reply line, the reply; calls the host answered; the end mark)."""
    with Rig() as rig, host_buffer(rig, 1 << 16) as buf, ThreadPoolExecutor(1) as pool:
        buf.array[:] = 0
        buf.to_device()
        setup, after = route(TO_SHIM, CONTROL, SPLIT, DATA, demux(rig))
        setup += [*bd(4, buf.address, 4), *bd(5, buf.address + REPLY_AT, 4)]
        dispatch = pool.submit(rig.run, [call_program(calls)], None, out_len=16 * calls + 16, setup=setup, after=after, cycles=CALL_BUDGET)
        answered = answer(buf, calls, dispatch)
        out = dispatch.result()[0].view(np.uint32)
    return out[:4 * calls].reshape(calls, 4).astype(np.int64), answered, int(out[4 * calls])


@part
def calls(r: Report) -> None:
    """A core calls the host in the middle of its program: it writes a word of host memory, a thread answers in another line, the core polls that."""
    n = r.pick(200, 20)
    out, answered, mark = run_calls(r, n)
    r.equal("calls that the host saw", answered, n)
    r.equal("end mark", mark, MARK)
    r.arrays("replies", out[:, 3], 3 * np.arange(1, n + 1) + 1, lambda k: f"call {k + 1}")


@part(speed=True)
def call_time(r: Report) -> None:
    """Cycles of a call of the host and its reply (the host is a polling thread of this program), and the reads of the reply line per call."""
    out, _, _ = run_calls(r, 200)
    round_trip = out[:, 1] - out[:, 0]
    r.speed("a call and its reply, median", np.median(round_trip), 4950, "cycles")
    r.speed("a call and its reply, 90th percentile", np.percentile(round_trip, 90), 5380, "cycles")
    r.speed("reads of the reply line per call, median", np.median(out[:, 2]), 12, "reads")
