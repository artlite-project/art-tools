"""A core's program memory, two banks of 8 KB, written and read by control packets while the core runs, waits, or has a DMA stream the packets.

Every core sends its packets to its own TileControl (``accesses.LOOP``); what a core answers comes back on its stream input."""

from __future__ import annotations

import numpy as np

from ... import isa
from ...npu.rig import CORES, DM, IDLE, Rig
from ...sim import linked
from ...sim.pipeline import Core
from ...sim.tile import Tile
from ..accesses import BUS, LOOP, TM, odd, stream_header
from ..code import NOP, Code, I, b, movxm
from ..report import Report, part
from ..work import spread

PM, BANK = 0x20000, 0x2000  # program memory in a tile's address map
HANDLER, EVENTS = 0x3FF30, 0x34204  # the control port handler's status; the events 32..63
SLVERR = 4  # of the handler's status
LOST_EVENTS = 1 << (55 - 32) | 1 << (57 - 32)  # PM_REG_ACCESS_FAILURE, CONTROL_PKT_ERROR
BACK = [(-1, 0x3F00C, 0), (-1, 0x3F000, 0)]  # what LOOP set up, off again
CLEAN = [(-1, BUS, 1), (-1, HANDLER, 0xF), (-1, EVENTS, 0xFFFFFFFF)]
ANSWER = 5


def send(reg: str, last: bool = False, size: int = 0) -> bytes:
    """A word to the stream output, in a bundle of ``size`` bytes (0: the shortest)."""
    return b(I("MOV_tlast" if last else "MOV_st_mMStream_tlast_imm", src=reg), size=8 * size)


def packet_sends(first: int, words: int, size: int = 0) -> list[bytes]:
    """The words of a packet from registers r<first> on, the last with TLAST."""
    return [send(f"r{first + i}", i == words - 1, size) for i in range(words)]


def idle(size: int) -> bytes:
    return NOP if size == 2 else isa.bundle([], 8 * size)


def filled(size: int, ins: I) -> bytes:
    return isa.bundle([ins], 8 * size)


def take(reg: str) -> bytes:
    return b(I("MOV_lda", dst=reg))


def store(reg: str) -> bytes:
    return b(I("ST_dms_sts_pstm_nrm_imm", src=reg, ptr="p1", imm=4))


def load_register(dst: str, offset: int, pointer: str = "p6") -> list[bytes]:
    """``lda.tm`` of a register of the own tile."""
    return [movxm(pointer, TM + offset), NOP, b(I("LDA_TM_idx_imm", dst=dst, ptr=pointer, imm=0)), *[NOP] * 9]


def start(**regs: int) -> Code:
    """A program from address 0: the loop registers off, the given registers, p1 at data memory 0."""
    c = Code(0)
    c.add(movxm("lc", 0), movxm("le", 0xFFFFF), movxm("ls", 0), movxm("p1", DM), *[movxm(r, v) for r, v in regs.items()], *[NOP] * 8)
    return c


def finish(c: Code, pm: dict[int, bytes] | None = None) -> bytes:
    """``done``, a jump to itself, and the program memory's image with ``pm`` (address -> bytes) in the gaps."""
    c.add(b(I("DONE")))
    c.at((c.pc + 15) & ~15)
    c.add(b(I("J_lng", i=c.pc)), *[NOP] * 5)
    pm = pm or {}
    assert not any(a < at + len(x) and at < a + len(code) for at, x in pm.items() for a, code in c.chunks.items()), "code in the lines under test"
    out = bytearray(c.build().ljust(max((at + len(x) for at, x in pm.items()), default=0), b"\0"))
    for at, x in pm.items():
        out[at:at + len(x)] = x
    return bytes(out)


def words_of(line: bytes) -> list[int]:
    return np.frombuffer(line, np.uint32).tolist()


def headers(address: int, *, words: int = 4, read: bool = False) -> int:
    """The control header of a packet for program memory: a write of ``words`` words, or a read of them."""
    return odd(PM + address | (words - 1) << 20 | (int(read) << 22 | ANSWER << 24 if read else 0))


# --- reading program memory --------------------------------------------------------------------------------------------------

def reader_program() -> bytes:
    """p0: control headers (0: the end), p1: the answers (header, word). The core waits at a stream read while the port reads: no fetch meets it."""
    c = start(p0=DM, r2=stream_header(0))
    c.add(movxm("p1", DM + 0x4000), *[NOP] * 2)
    c.at(c.pc + 15 & ~15)
    top = c.pc
    c.add(b(I("LDA_dms_lda_pstm_nrm_imm", dst="r3", ptr="p0", imm=4)), *[NOP] * 7)
    jz = c.add(b(I("JZ", s0="r3", i=0)))  # (its target is set below: the same length)
    c.add(*[NOP] * 5, send("r2"), send("r3", True), take("r4"), take("r5"), *[NOP] * 8, store("r4"), store("r5"), b(I("J_lng", i=top)), *[NOP] * 5)
    c.at(c.pc + 15 & ~15)
    c.chunks[jz] = b(I("JZ", s0="r3", i=c.pc))
    return finish(c)


def read_program_memory(rig: Rig, at: np.ndarray) -> np.ndarray:
    """at: [cores, n] program addresses -> [cores, n, 2]: the answer's header and word, by a dispatch of its own."""
    data = np.zeros((len(at), 0x4000), np.uint8)
    data[:, :4 * at.shape[1]].view(np.uint32)[:] = [[odd(PM + int(a) | 1 << 22 | ANSWER << 24) for a in row] for row in at]
    out = rig.run([reader_program()] * len(at), data, out_len=0x4000 + 8 * at.shape[1], setup=LOOP, after=BACK, cycles=1 << 16)
    return out[:, 0x4000:].view(np.uint32).reshape(len(at), at.shape[1], 2)


# --- one packet against the fetch ---------------------------------------------------------------------------------------------

TARGET, OLD, NEW = 0x1F00, bytes([0x11]) * 16, [0x22222222, 0x33333333, 0x44444444, 0x55555555]
CODE_AT, TAIL = 0x100, 120  # the code under test, and the bundles behind the packet


def probe_program(size: int, distance: int, *, words: int = 4, read: bool = False, target: int = TARGET, base: int = CODE_AT, tail: int = TAIL) -> bytes:
    """One packet (a write of ``words`` words, or a read of 1) for ``target`` in straight code of ``size``-byte bundles, ``distance`` bundles after its
    start; then the handler's status and events (at 0x0), and the answer of a read (at 0x8)."""
    packet = [stream_header(0), headers(target, words=1 if read else words, read=read), *([] if read else NEW[:words])]
    c = start(**{f"r{16 + i}": w for i, w in enumerate(packet)})
    c.add(b(I("J_lng", i=base)), *[NOP] * 5)
    c.at(base)
    c.add(*[idle(size)] * distance, *packet_sends(16, len(packet), max(4, size)), *[idle(size)] * tail)
    c.add(*load_register("r10", HANDLER), *load_register("r11", EVENTS), store("r10"), store("r11"))
    if read:
        c.add(take("r4"), take("r5"), *[NOP] * 8, store("r4"), store("r5"))
    c.add(*[NOP] * 8)
    return finish(c, {target: OLD})


def probe(rig: Rig, cases: list[dict]) -> tuple[np.ndarray, np.ndarray, int]:
    """``probe_program(**case)`` for each case. -> (the line at its target [n, 4] after, what the program stored [n, 4: status, events, the header
    and the word of a read], how many of the reads of the lines afterwards, by a waiting core, were lost)."""
    lines, data, lost = [], [], 0
    for i in range(0, len(cases), 32):
        part_ = cases[i:i + 32]
        out = rig.run([probe_program(**x) for x in part_], None, out_len=16, setup=[*LOOP, *CLEAN], after=BACK, cycles=1 << 14)
        data.append(out.view(np.uint32).copy())
        at = np.array([x.get("target", TARGET) for x in part_])[:, None] + 4 * np.arange(4)
        got = read_program_memory(rig, at)
        lost += int((got[:, :, 0] >> 12 & 7 != 0).sum())
        lines.append(got[:, :, 1])
    return np.concatenate(lines), np.concatenate(data), lost


PHASES = 8


@part
def fetch_lost(r: Report) -> None:
    """A control packet's access that meets a fetch of its 8 KB bank is lost: a fetch takes 16 bytes, so n of 8 accesses in code of 2n-byte bundles."""
    sizes = r.pick((2, 4, 6, 8, 10, 12, 14, 16), (2, 8, 16))
    cases = [{"size": s, "distance": d, "read": read} for read in (False, True) for s in sizes for d in range(PHASES)]
    with Rig() as rig:
        lines, data, lost_later = probe(rig, cases)
    old = np.array(words_of(OLD), np.uint32)
    n = len(cases) // 2
    r.equal("reads by a core that waits at its stream, after the code: lost", lost_later, 0)
    for k, (read, what) in enumerate(((False, "writes"), (True, "reads"))):
        d, line = data[k * n:(k + 1) * n], lines[k * n:(k + 1) * n]
        if read:
            header, word = d[:, 2], d[:, 3]
            lost = header >> 12 & 7 == 7
            r.equal("reads: the answer's packet type is 0, or 7 if lost", sorted(set((header >> 12 & 7).tolist())), [0, 7])
            r.arrays("reads: a lost read answers 0, another one the line's word", word, np.where(lost, 0, old[0]),
                     lambda i: f"code of {cases[n + i]['size']}-byte bundles, distance {cases[n + i]['distance']}")
        else:
            new = np.array(NEW, np.uint32)
            lost = (line == old).all(1)
            r.arrays("writes: the line is new, or old if lost", line, np.where(lost[:, None], old, new))
        r.arrays(f"{what} lost of 8 distances: half the bundle's bytes", lost.reshape(len(sizes), PHASES).sum(1), np.array(sizes) // 2,
                 lambda i: f"code of {sizes[i]}-byte bundles")
        r.arrays(f"{what}: the handler's SLVERR bit shows a loss", d[:, 0] & SLVERR != 0, lost)
        r.arrays(f"{what}: core events 55 and 57 show a loss", d[:, 1] & LOST_EVENTS, np.where(lost, LOST_EVENTS, 0))


@part
def short_writes(r: Report) -> None:
    """A write of 1 to 3 words uses its bank twice, 4 cycles apart, and is lost as a whole if either use meets a fetch; a write of 4 words uses it once."""
    cases = [{"size": 2, "distance": d, "words": w} for w in (4, 3, 2, 1) for d in range(r.pick(16, 8))]
    with Rig() as rig:
        lines = probe(rig, cases)[0]
    old, new = np.array(words_of(OLD), np.uint32), np.array(NEW, np.uint32)
    lost = (lines == old).all(1)
    lengths = [c["words"] for c in cases]
    whole = np.array([(line[:n] == new[:n]).all() and (line[n:] == old[n:]).all() for line, n in zip(lines, lengths, strict=True)])
    r.equal("writes that are neither lost nor whole", int((~lost & ~whole).sum()), 0)
    by = lost.reshape(4, -1)
    r.arrays("the losses repeat every 8 distances", by[:, -8:], by[:, :8], lambda k: f"writes of {(4, 3, 2, 1)[k]} words")
    for k, w in enumerate((4, 3, 2, 1)):
        at = np.flatnonzero(by[k, :8])
        if w == 4:
            r.equal("writes of 4 words lost of 8 distances in code of 2-byte bundles (one fetch in 8 cycles)", len(at), 1)
        else:
            r.equal(f"writes of {w} words lost of 8 distances (two uses)", len(at), 2)
            r.equal(f"writes of {w} words: the cycles between the lost distances", int(np.ptp(at)), 4)


# --- the other bank --------------------------------------------------------------------------------------------------------

DENSE_PACKETS = 9


def dense_program(base: int, seed: int) -> tuple[bytes, int]:
    """Code of 16-byte bundles from ``base`` that sends 9 writes of 4 words, their control headers from data memory 0x100, then the handler's
    status. -> (program, its end)."""
    rng = np.random.default_rng(seed)
    c = start(p0=DM + 0x100, r2=stream_header(0), **{f"r{16 + i}": 0x01010101 * (i + 1) for i in range(4)})
    c.add(b(I("J_lng", i=base)), *[NOP] * 5)
    c.at(base)
    for _ in range(DENSE_PACKETS):
        c.add(filled(16, I("LDA_dms_lda_pstm_nrm_imm", dst="r3", ptr="p0", imm=4)), *[idle(16)] * 8, send("r2", size=16), send("r3", size=16),
              *packet_sends(16, 4, 16), *[idle(16)] * int(rng.integers(8, 16)))
    c.add(*[idle(16)] * 24)
    end = c.pc
    c.add(*[NOP] * 60, *load_register("r10", HANDLER), store("r10"), *[NOP] * 8)
    return finish(c), end


def loop_program(size: int, target: int) -> bytes:
    """A write of 4 words and a read of the first of them, then 200 turns of a loop of ``size`` bytes, then the handler's status and the answer (header,
    word)."""
    packet = [stream_header(0), headers(target), *NEW]
    c = start(r2=200, r6=stream_header(0), r7=headers(target, words=1, read=True), **{f"r{16 + i}": w for i, w in enumerate(packet)})
    c.at(c.pc + 15 & ~15)
    c.add(*packet_sends(16, len(packet)), *packet_sends(6, 2))
    c.at(c.pc + 15 & ~15)
    body = [b(I("ADD_add_r_ri", d0="r2", s0="r2", imm=-1)), b(I("JNZ", s0="r2", i=c.pc)), *[NOP] * 5]
    c.add(*[NOP] * max(0, (size - sum(map(len, body))) // 2), *body)
    c.add(*[NOP] * 60, *load_register("r10", HANDLER), take("r4"), take("r5"), *[NOP] * 8, store("r10"), store("r4"), store("r5"), *[NOP] * 8)
    return finish(c, {target: OLD})


DENSE_BASES = (0x400, 0x800, 0x2000, 0x2800)  # two in each bank
LOOP_BYTES = (18, 20, 24, 32, 48, 64, 96, 128)


@part
def other_bank(r: Report) -> None:
    """The fetch wins its bank and leaves the other alone: 16-byte code loses every write into its own bank (0..0x1FFF or 0x2000..0x3FFF), no other."""
    free: dict[int, list[int]] = {}
    for base in DENSE_BASES:
        end = dense_program(base, 0)[1]
        lines = [0x200 * k + 0xF0 for k in range(1, 32)] + [BANK - 16, BANK]  # (and the two lines at the banks' border)
        free[base] = sorted({a for a in lines if not base - 0x100 <= a < end + 0x200})
    jobs = []
    for turn in range(r.pick(12, 1)):
        for base in DENSE_BASES:
            order = r.rng("targets", base, turn).permutation(free[base])
            jobs += [(base, order[i:i + DENSE_PACKETS], 100 * turn + i) for i in range(0, len(order) - DENSE_PACKETS + 1, DENSE_PACKETS)]
    wrong, total, status = [], 0, []
    with Rig() as rig:
        for i in range(0, len(jobs), 32):
            batch = jobs[i:i + 32]
            programs = [dense_program(base, seed)[0] for base, _, seed in batch]
            size = max(map(len, programs))
            data = np.zeros((len(batch), 0x100 + 4 * DENSE_PACKETS), np.uint8)
            for k, (_, targets, _) in enumerate(batch):
                data[k, 0x100:].view(np.uint32)[:] = [headers(int(a)) for a in targets]
            every = np.array([targets for _, targets, _ in batch])
            clear_lines(rig, every)  # (what earlier programs wrote there)
            out = rig.run([p.ljust(size, b"\0") for p in programs], data, out_len=16, setup=[*LOOP, *CLEAN], after=BACK)
            got = read_program_memory(rig, every)[:, :, 1]
            status += out.view(np.uint32)[:, 0].tolist()
            for k, (base, targets, _) in enumerate(batch):
                for a, v in zip(targets, got[k], strict=True):
                    landed, should = bool(v == 0x01010101), int(a) // BANK != base // BANK
                    total += 1
                    if landed != should:
                        wrong.append(f"code at {base:#x}, write to {int(a):#x}: {'written' if landed else 'lost'}")
        loops = [loop_program(s, 0x3000) for s in LOOP_BYTES]
        out = rig.run(loops, None, out_len=16, setup=[*LOOP, *CLEAN], after=BACK).view(np.uint32)
        line = read_program_memory(rig, np.tile(0x3000 + 4 * np.arange(4), (len(loops), 1)))[:, :, 1]
    r.count("writes in dense code: lost in the running bank, written in the other one", total, len(wrong), wrong)
    own = [any(int(a) // BANK == base // BANK for a in targets) for base, targets, _ in jobs]  # (nine random lines may all lie in the other one)
    r.arrays("the handler's SLVERR bit: set by the programs with a write into their own bank", np.array(status) & SLVERR != 0, np.array(own),
             lambda k: f"code at {jobs[k][0]:#x}")
    r.arrays("a write into the other bank behind a loop of 18 to 128 bytes", line, np.tile(np.array(NEW, np.uint32), (len(loops), 1)),
             lambda k: f"loop of {LOOP_BYTES[k]} bytes")
    r.arrays("a read of the other bank behind a loop: the handler's SLVERR bit, the answer's packet type and word",
             np.stack([out[:, 0] & SLVERR, out[:, 1] >> 12 & 7, out[:, 2]], 1), np.tile(np.array([0, 0, NEW[0]], np.uint32), (len(loops), 1)),
             lambda k: f"loop of {LOOP_BYTES[k]} bytes")


def clear_lines(rig: Rig, addresses: np.ndarray) -> None:
    """[cores, n] lines written with zeros by packets of a core that only sends and waits."""
    c = start(p0=DM, r2=stream_header(0), r16=0, r7=addresses.shape[1])
    c.at(c.pc + 15 & ~15)
    top = c.pc
    c.add(b(I("LDA_dms_lda_pstm_nrm_imm", dst="r3", ptr="p0", imm=4)), *[NOP] * 7, send("r2"), send("r3"), *[send("r16", i == 3) for i in range(4)],
          *[NOP] * 40, b(I("ADD_add_r_ri", d0="r7", s0="r7", imm=-1)), NOP, b(I("JNZ", s0="r7", i=top)), *[NOP] * 5)
    program = finish(c)
    data = np.zeros((len(addresses), 4 * addresses.shape[1]), np.uint8)
    data.view(np.uint32)[:] = [[headers(int(a)) for a in row] for row in addresses]
    rig.run([program] * len(addresses), data, out_len=16, setup=LOOP, after=BACK)


# --- the border of the banks ----------------------------------------------------------------------------------------------

def simulate(program: bytes, data: np.ndarray | None = None, *, core: int = 0, limit: int = 1 << 22) -> tuple[Core, Tile]:
    """A core's run in the simulator, the processor bus on, the stream output at the tile's own control port."""
    dm = np.zeros((1, 0x10000), np.uint8)
    if data is not None:
        dm[0, :len(data)] = data
    c = Core(program, dm, model=(t := Tile(*CORES[core], bus=True)))
    c.links = {"ms": t.port, "ss": t.port}
    linked.run([c], limit=limit)
    t.finish(int(c.clock[0]))
    return c, t


def simulate_probe(case: dict) -> bool:
    """Whether the write of ``probe_program(**case)`` is lost in the simulator."""
    t, at = simulate(probe_program(**case))[1], case["target"]
    return bytes(t.pm[at:at + 16]) == OLD


@part
def bank_edge(r: Report) -> None:
    """In code that runs over 0x2000 the fetch of the line at 0x1FF0 already occupies the second bank: the simulator's rule, checked at every distance."""
    distances = r.pick(range(64), range(32, 52))
    cases = [{"size": 16, "distance": d, "target": target, "base": 0x1C00, "tail": 60} for target in (0x1000, 0x3800) for d in distances]
    with Rig() as rig:
        lines = probe(rig, cases)[0]
    lost = (lines == np.array(words_of(OLD), np.uint32)).all(1)
    want = np.array(list(spread(simulate_probe, cases)))
    r.arrays("writes lost in dense code that crosses 0x2000, into bank 0 and bank 1", lost, want,
             lambda i: f"write to {cases[i]['target']:#x}, {cases[i]['distance']} bundles after 0x1c00")
    by = lost.reshape(2, -1)
    r.equal("at every distance the fetch holds exactly one of the two banks", int((by[0] == by[1]).sum()), 0)


# --- a core that rewrites its own code -----------------------------------------------------------------------------------

REWRITTEN = 0x1000
NEW_CODE = (movxm("r5", 2) + NOP * 8)[:16]
OLD_CODE = (movxm("r5", 1) + NOP * 8)[:16]


def rewrite_program(k: int) -> bytes:
    """A packet that writes 16 bytes of code at 0x1000, k 2-byte bundles before the core gets there; r5 (at 0x0) tells which code ran."""
    packet = [stream_header(0), headers(REWRITTEN), *words_of(NEW_CODE)]
    c = start(**{f"r{16 + i}": w for i, w in enumerate(packet)})
    sends = packet_sends(16, len(packet))
    at = REWRITTEN - 2 * k - sum(map(len, sends))
    c.add(b(I("J_lng", i=at & ~15)), *[NOP] * 5)
    c.at(at & ~15)
    c.add(*[NOP] * ((at - (at & ~15)) // 2), *sends, *[NOP] * k)
    assert c.pc == REWRITTEN
    c.chunks[REWRITTEN] = OLD_CODE
    c.at(REWRITTEN + 16)
    c.add(*[NOP] * 300, store("r5"), *[NOP] * 8)
    return finish(c)


@part
def code_ahead(r: Report) -> None:
    """A core that writes code 53 or more 2-byte bundles ahead of itself runs the new bytes, except where the write meets a fetch: every eighth."""
    ks = r.pick(range(128), range(48, 80))
    with Rig() as rig:
        batches = [[rewrite_program(k) for k in ks[i:i + 32]] for i in range(0, len(ks), 32)]
        out = [rig.run(x, None, out_len=16, setup=LOOP, after=BACK).view(np.uint32)[:, 0] for x in batches]
    want = np.array([2 if k >= 53 and k % 8 != 4 else 1 for k in ks], np.uint32)
    r.arrays("the code that ran: 1 the old, 2 the new", np.concatenate(out), want, lambda i: f"{ks[i]} bundles behind the packet")


# --- a core that waits ----------------------------------------------------------------------------------------------------

WAITS = {"stream": 3, "lock": 2, "done": 3, "none": 6}  # how many of the six packets come before the last fetch
SENT_TO = [0x1E00 + 16 * j for j in range(6)]


def waiting_program(kind: str, phase: int) -> bytes:
    """Six writes of 4 words into the bank that runs, then a stream read, a lock acquire or ``done`` in dense code (none: dense code alone)."""
    c = start(r2=stream_header(0), r11=-1, r3=0x01020304, **{f"r{16 + j}": headers(a) for j, a in enumerate(SENT_TO)})
    c.at(c.pc + 15 & ~15)
    c.add(*[idle(16)] * (20 + phase))
    for j in range(6):
        c.add(*[send(x, size=16) for x in ("r2", f"r{16 + j}", "r3", "r3", "r3")], send("r3", True, 16))
    wait = {"stream": [take("r4")], "lock": [b(I("ACQ_mLockId_imm", id=52, s1="r11"), size=128)], "done": [b(I("DONE"), size=128)], "none": []}[kind]
    c.add(*wait, *[idle(16)] * 200)
    return finish(c, dict.fromkeys(SENT_TO, OLD))


def simulate_waiting(case: tuple[str, int]) -> list[bool]:
    """Which of the six lines the simulator writes."""
    t = simulate(waiting_program(*case), limit=4000)[1]  # (the stream read waits for ever)
    return [bytes(t.pm[a:a + 4]) == (0x01020304).to_bytes(4, "little") for a in SENT_TO]


@part
def waiting(r: Report) -> None:
    """A core that waits (for a stream word, for a lock, or after done) does not fetch: packets for its own program memory bank are written then."""
    cases = [(k, p) for k in WAITS for p in range(r.pick(8, 2))]
    with Rig() as rig:
        # (lock 4 is 0: the acquire of the "lock" programs waits)
        rig.run([waiting_program(*x) for x in cases], None, out_len=16, setup=[*LOOP, (-1, 0x1F040, 0)], after=BACK)
        lines = read_program_memory(rig, np.tile(np.array(SENT_TO), (len(cases), 1)))[:, :, 1]
    written = lines == 0x01020304
    simulated = [i for i, c in enumerate(cases) if c[0] != "lock"]  # (the simulator has no lock waits in its fetches)
    want = np.array(list(spread(simulate_waiting, [cases[i] for i in simulated])))
    r.arrays("the lines written before a stream read, done or running code", written[simulated], want, lambda i: f"{cases[simulated[i]]}")
    r.arrays("the first packets meet the fetches (3 before a stream read, 2 before an acquire, 3 before done, all six in running code), the others are written",
             written, np.array([np.arange(6) >= WAITS[k] for k, _ in cases]), lambda i: f"{cases[i]}")


# --- a code page loaded behind a running loop ---------------------------------------------------------------------------------

PAGE_BYTES, PACKETS_AT, LOOPS = 0x1000, 0xC000, 60  # the packets: bank 6 of data memory
MM2S1_QUEUE, MM2S1_STATUS, BD1 = 0x1DE1C, 0x1DF14, 0x1D020
PACKET_BYTES = 3 * PAGE_BYTES // 2  # 6 words for 4
NEW_MARK, OLD_MARK = 0x600D, 0x0BAD


def page(at: int, mark: int) -> tuple[bytes, int]:
    """4 KB of code for address ``at``: it adds, then stores ``mark`` and the sum. -> (code, the sum)."""
    c = Code(at)
    n = PAGE_BYTES // 16 - 12
    c.add(movxm("r9", 0), movxm("r1", mark))
    c.at(c.pc + 15 & ~15)
    c.add(*[filled(16, I("ADD_add_r_ri", d0="r9", s0="r9", imm=1))] * n, *[NOP] * 8, store("r1"), store("r9"), *[NOP] * 8, b(I("DONE")))
    c.at(c.pc + 15 & ~15)
    c.add(b(I("J_lng", i=c.pc)), *[NOP] * 5)
    raw = c.build()[at:]
    assert len(raw) <= PAGE_BYTES
    return raw.ljust(PAGE_BYTES, b"\0"), n


def page_packets(at: int, code: bytes) -> np.ndarray:
    """The code as control packets of a line each: header, control header, 4 words."""
    lines = np.frombuffer(code, np.uint32).reshape(-1, 4)
    out = np.zeros((len(lines), 6), np.uint32)
    for i, x in enumerate(lines):
        out[i] = stream_header(0), headers(at + 16 * i), *x.tolist()
    return out.reshape(-1)


def behind_program(*, load: bool, at: int, reads: int | None) -> bytes:
    """MM2S 1 streams the packets (``load``) while 60 turns of a loop of 64 16-byte bundles run; the bundles load from data memory ``reads`` if
    given. Then the loop's two times, the DMA's and the handler's status, and a jump into the page at ``at``."""
    body = filled(16, I("LDA_dms_lda_idx_imm", dst="r3", ptr="p4", imm=0)) if reads is not None else idle(16)
    cntr = lambda d: b(I("MOV_alu_mv_mv_mv_cntr2l", dst=d))
    c = start(p2=TM + MM2S1_QUEUE, p3=TM + MM2S1_STATUS, r3=1, r2=LOOPS, p6=TM + HANDLER, p4=DM + (reads or 0))
    c.add(b(I("ST_TM_idx_imm", src="r3", ptr="p2", imm=0)) if load else NOP, *[NOP] * 8, cntr("l5"))
    c.at(c.pc + 15 & ~15)
    top = c.pc
    c.add(*[body] * 57, filled(16, I("ADD_add_r_ri", d0="r2", s0="r2", imm=-1)), filled(16, I("JNZ", s0="r2", i=top)), *[idle(16)] * 5)
    c.add(cntr("l6"), b(I("LDA_TM_idx_imm", dst="r7", ptr="p3", imm=0)), b(I("LDA_TM_idx_imm", dst="r8", ptr="p6", imm=0)), *[NOP] * 9,
          store("r10"), store("r12"), store("r7"), store("r8"), b(I("J_lng", i=at)), *[NOP] * 5)
    return c.build()


@part
def load_behind(r: Report) -> None:
    """A code page streams into the other program memory bank behind a running loop, which loses no cycle unless it uses the packets' data memory bank."""
    other, running = BANK, 0x1000  # the loop runs below 0x1000
    cases = {"into the other bank": (True, other, None), "no load": (False, other, None), "into the running bank": (True, running, None),
             "loop loads from the packets' bank": (True, other, 0xD800), "the same, no load": (False, other, 0xD800),
             "loop loads from another bank": (True, other, 0x8000), "the same, no load ": (False, other, 0x8000)}
    pages = {at: (page(at, NEW_MARK), page(at, OLD_MARK)) for at in (other, running)}
    programs, data = [], np.zeros((len(cases), PACKETS_AT + PACKET_BYTES), np.uint8)
    for k, (load, at, reads) in enumerate(cases.values()):
        (new, n), (old, _) = pages[at]
        data[k, PACKETS_AT:].view(np.uint32)[:] = page_packets(at, new)
        p = bytearray(behind_program(load=load, at=at, reads=reads).ljust(at + PAGE_BYTES, b"\0"))
        p[at:at + PAGE_BYTES] = old
        programs.append(bytes(p))
    bd = [(-1, BD1 + 4 * i, v) for i, v in enumerate([PACKETS_AT // 4 << 14 | PACKET_BYTES // 4, 0, 0, 0, 0, 1 << 25])]
    size = max(map(len, programs))
    with Rig() as rig:
        out = rig.run([p.ljust(size, b"\0") for p in programs], data, out_len=64, setup=[(-1, 0x3F00C, 0x80000002), (-1, 0x3F108, 0x80000000), *CLEAN, *bd],
                      after=[(-1, 0x3F00C, 0)]).view(np.uint32)
        # every line's first word, and the words that differ between the two pages
        differ = np.flatnonzero(np.frombuffer(pages[other][0][0], np.uint32) != np.frombuffer(pages[other][1][0], np.uint32))
        words = np.union1d(np.arange(0, PAGE_BYTES // 4, 4), differ)
        after = read_program_memory(rig, np.array([x[1] for x in cases.values()])[:, None] + 4 * words)[:, :, 1]
    names = list(cases)
    cycles = dict(zip(names, ((out[:, 1].astype(np.int64) - out[:, 0]) & 0xFFFFFFFF).tolist(), strict=True))
    # (the simulator has no DMA: what it says is the loop alone. The start of the DMA is a bundle of another size, so the loop begins at another address)
    alone = [int(np.ptp(core.dm[0, :8].view(np.uint32))) for core, _ in map(simulate, programs)]
    slowed = "loop loads from the packets' bank"
    r.arrays("cycles of 60 turns of 64 bundles: as without the DMA", np.array([v for k, v in cycles.items() if k != slowed]),
             np.array([v for k, v in zip(names, alone, strict=True) if k != slowed]), lambda i: [k for k in names if k != slowed][i])
    slower = cycles[slowed] - alone[names.index(slowed)]
    r.equal("loads from the packets' bank are slowed by the DMA's reads of them", slower > 0, True)
    r.note(f"cycles that the DMA's reads cost the loop: {slower} ({PACKET_BYTES // 32} lines of 32 bytes are read)")
    r.arrays("the DMA is done when the loop ends (its status: no task, not running, idle)", out[:, 2] & IDLE, np.zeros(len(cases), np.uint32), lambda i: names[i])
    for k, name in enumerate(names[:3]):
        load, at_, _ = cases[name]
        (new, n), (old, _) = pages[at_]
        landed = load and at_ == other
        r.equal(f"{name}: the page's words as they are after", after[k].tolist(), np.frombuffer(new if landed else old, np.uint32)[words].tolist())
        r.equal(f"{name}: the page that ran and its sum", (int(out[k, 4]), int(out[k, 5])), (NEW_MARK if landed else OLD_MARK, n))
        r.equal(f"{name}: the handler's SLVERR bit", bool(out[k, 3] & SLVERR), load and at_ == running)
