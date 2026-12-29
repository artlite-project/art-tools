"""The simulator of a core's tile (``sim/tile.py``) against the NPU: scripts of accesses over the processor bus, the control port and the plain loads and
stores, and packets to program memory against the fetch of running code.

Each core runs the interpreter of ``accesses`` with its script, on the NPU and (program, script and data memory the same) in the simulator, its stream
output connected to its own control port. Compared per entry: what ``lda.tm`` / ``lda`` returned, the answer words and their TLAST, the cycles between
the two reads of the cycle counter around the entry, and at the end the data memory lines that the script stores to. A value that the simulator does
not know (a status register, a neighbour's memory, bytes of an earlier load) is not compared. Two kinds of accesses may take a little longer on the NPU:
an ``lda.tm`` of the last core, whose timer the transaction polls, 1 or 2 cycles, and a load of a neighbour's memory, whose core uses it too, up to 4.

Writes go to data memory 0xE000.., program memory 0x3800.., the lock values and release / acquire of the own locks, the configuration registers of
events, timer and counters (restored at the end of a script), and to addresses and registers that ignore them. A script ends with filler words that
leave the control port in its idle state."""

from __future__ import annotations

import re

import numpy as np

from ...isa.tile_map import Register, tile_map
from ...npu.rig import CORES, DM, Rig
from ...sim.tile import EVENT_STATUS, TIMER_LOW, Tile
from ..accesses import END, LIST, LOOP, MAX, OUT, TM, accesses, interpreter, odd, packet, script, stream_header
from ..code import NOP, I, b, movxm
from ..report import Report, part
from ..work import spread
from .program_memory import (
    ANSWER,
    BACK,
    BUS,
    CLEAN,
    HANDLER,
    PM,
    SLVERR,
    filled,
    finish,
    idle,
    load_register,
    read_program_memory,
    rewrite_program,
    send,
    simulate,
    start,
    store,
)

PM_PATTERN_AT = 0x3800  # program memory from here on: written by the scripts, filled with a known pattern
OUT_LEN = 0x10000
CLEAR = [("w", HANDLER, 0xF), *[("w", EVENT_STATUS + 4 * w, 0xFFFFFFFF) for w in range(4)], ("w", 0x1F120, 0xFFFF), ("w", 0x1F128, 0xFFFF), ("w", BUS, 5)]
STATUS = [("r", HANDLER), ("r", BUS), ("r", 0x34204), ("r", 0x34208)]  # handler, bus, events 32..63 and 64..95
WRITABLE = (r"(PERFORMANCE_COUNTER\d+(_EVENT_VALUE)?$|PC_EVENT\d|EVENT_BROADCAST\d+$|EVENT_GROUP_.*_ENABLE$|TRACE_EVENT\d|TIMER_TRIG|COMBO_EVENT|"
            r"EDGE_DETECTION_EVENT_CONTROL|STREAM_SWITCH_EVENT_PORT_SELECTION|WATCHPOINT\d$|LOCKS_EVENT_SELECTION)")
RESETS = {"EVENT_GROUP_0_ENABLE": {0x34500: 0xFFF, 0x14500: 0x3FF}, "EVENT_GROUP_PC_ENABLE": 0x3F, "EVENT_GROUP_CORE_STALL_ENABLE": 0x1FF,
          "EVENT_GROUP_CORE_PROGRAM_FLOW_ENABLE": 0x1FFF, "EVENT_GROUP_ERRORS0_ENABLE": 0x1FFFFFF, "EVENT_GROUP_ERRORS1_ENABLE": 0x1FFFFFF,
          "EVENT_GROUP_STREAM_SWITCH_ENABLE": 0xFFFFFFFF, "EVENT_GROUP_BROADCAST_ENABLE": 0xFFFF, "EVENT_GROUP_USER_EVENT_ENABLE": 0xF,
          "EVENT_GROUP_WATCHPOINT_ENABLE": 0x3, "EVENT_GROUP_DMA_ENABLE": 0xFFFFFF, "EVENT_GROUP_LOCK_ENABLE": 0xFFFFFFFF,
          "EVENT_GROUP_MEMORY_CONFLICT_ENABLE": 0xFF, "EVENT_GROUP_ERROR_ENABLE": 0xFFFF, "TIMER_TRIG_EVENT_LOW_VALUE": 0xFFFFFFFF,
          "TIMER_TRIG_EVENT_HIGH_VALUE": 0xFFFFFFFF, "LOCKS_EVENT_SELECTION_": 0x3F}
PRIVILEGED = {0x36070: 0, 0x16010: 1, 0x60000: 0, 0x60010: 0}  # offset -> what the scripts write there
SH = stream_header(0)


def reset_of(r: Register) -> int:
    name = re.sub(r"(LOCKS_EVENT_SELECTION_)\d", r"\1", r.name)
    v = RESETS.get(name, 0)
    return v.get(r.offset, 0) if isinstance(v, dict) else v


def writable() -> list[Register]:
    return sorted({r.offset: r for r in tile_map("core").words.values() if re.match(WRITABLE, r.name)}.values(), key=lambda r: r.offset)


def image() -> bytes:
    """The interpreter, then a pattern from PM_PATTERN_AT to the end of the program memory."""
    code, _ = interpreter()
    assert len(code) <= PM_PATTERN_AT
    words = np.arange(PM_PATTERN_AT // 4, 0x4000 // 4, dtype=np.uint32) | 0x5A000000
    return code.ljust(PM_PATTERN_AT, b"\0") + words.tobytes()


def data_of(s: list[tuple]) -> np.ndarray:
    d = np.zeros(OUT + 16 * MAX, np.uint8)
    d[LIST:LIST + 16 * (MAX + 1)].view(np.uint32)[:] = script(s).reshape(-1)
    d[OUT:].view(np.uint32)[:] = 0x5A5AA5A5
    return d


# --- the two sides -----------------------------------------------------------------------------------------------------------

def on_npu(rig: Rig, scripts: list[list[tuple]]) -> np.ndarray:
    """uint8 [cores, 64 KB]: the data memory after the run."""
    code = image()
    data = np.stack([data_of(s) for s in scripts])
    need = max(sum(7 * e[1] + 100 if e[0] == "wait" else 100 for e in s) for s in scripts) + 4000
    return rig.run([code] * len(scripts), data, out_len=OUT_LEN, cycles=1 << max(14, need.bit_length()), setup=[(-1, BUS, 1), *LOOP], after=BACK)


def stored(s: list[tuple]) -> set[int]:
    """The data memory words that the script stores to by ``st``; control packets write inside these lines too."""
    return {(e[1] & 0xFFFF) for e in s if e[0] == "st" and e[1] >> 16 & 3 == 3 and e[1] & 0xFFFF >= 0xE000}


def masks(s: list[tuple], t: Tile) -> list[int]:
    """Per entry: the bits of its value that are compared (``compare`` decides for a stream read)."""
    reads = iter(t.reads)
    lines = {e[1] & 0xFFF0 for e in s if e[0] == "st" and e[1] >> 16 & 3 == 3}
    out = []
    for e in s:
        v = 0
        if e[0] == "r":
            v = next(reads)[1] if e[1] & ~3 != TIMER_LOW else 0
        elif e[0] == "lda":  # (own memory: the list of entries, or a line that the script has filled)
            side, a = e[1] >> 16 & 3, e[1] & 0xFFFF
            v = 0xFFFFFFFF if side == 3 and (a < OUT or a & 0xFFF0 in lines) else 0
        out.append(v)
    return out


def compare(job: tuple[int, list[tuple], np.ndarray, bool]) -> tuple[list[str], int]:
    """(core, script, the NPU's data memory, whether the transaction polls the core) against the simulator. -> (differences, accesses that took longer for
    one of the module's two reasons)."""
    k, s, npu, polled = job
    core, t = simulate(image(), data_of(s), core=k)
    sim = core.dm[0, :OUT_LEN]
    w, m = (x[OUT:OUT + 16 * len(s)].view(np.uint32).reshape(-1, 4) for x in (npu, sim))
    known = iter(t.port.known)
    bad, late = [], 0
    last_known = taken = False  # (before the first word, a .nb read gets what an earlier program left)

    def differ(i: int, what: str, a: int, b_: int) -> None:
        entry = tuple(hex(x) if isinstance(x, int) else x for x in s[i]) if 0 <= i < len(s) else ""
        bad.append(f"core {k}, entry {i} {entry} {what}: NPU {a:#x}, simulator {b_:#x}")

    for i, (e, vm) in enumerate(zip(s, masks(s, t), strict=True)):
        if e[0] == "ss":
            fresh = bool(m[i, 3] & 2)
            if fresh:
                last_known, taken = next(known), True
            vm = 0xFFFFFFFF if last_known else 0
            if (w[i, 3] ^ m[i, 3]) & (3 if taken else 2):
                differ(i, "stream status", int(w[i, 3]) & 3, int(m[i, 3]) & 3)
        if e[0] in ("r", "lda", "ss") and (w[i, 0] ^ m[i, 0]) & vm:
            differ(i, "value", int(w[i, 0]), int(m[i, 0]))
        a, c = int(w[i, 2]) - int(w[i, 1]) & 0xFFFFFFFF, int(m[i, 2]) - int(m[i, 1]) & 0xFFFFFFFF
        longest = 2 if polled and e[0] == "r" else 4 if e[0] == "lda" and e[1] >> 16 & 3 != 3 else 0
        if 0 < a - c <= longest:
            late += 1
        elif a != c:
            differ(i, "cycles", a, c)
    done = int(npu[END:END + 4].view(np.uint32)[0])
    if done != len(s):
        differ(-1, "entries done", done, len(s))
    for at in sorted(stored(s)):
        if (npu[at:at + 4] != sim[at:at + 4]).any():
            differ(-1, f"data memory at {at:#x}", int(npu[at:at + 4].view(np.uint32)[0]), int(sim[at:at + 4].view(np.uint32)[0]))
    return bad, late


def against_the_simulator(r: Report, dispatches: list[list[tuple[str, list[tuple]]]]) -> None:
    """Runs each dispatch's scripts on cores 0, 1, ... and compares them with the simulator. The entries of scripts of one name are counted together."""
    with Rig() as rig:
        outs = [on_npu(rig, [s for _, s in d]) for d in dispatches]
    jobs = [(k, s, out[k], k + 1 == len(d)) for d, out in zip(dispatches, outs, strict=True) for k, (_, s) in enumerate(d)]
    total: dict[str, tuple[int, list[str]]] = {}
    late = 0
    for (name, s), (bad, more) in zip([x for d in dispatches for x in d], spread(compare, jobs), strict=True):
        n, before = total.get(name, (0, []))
        total[name] = n + len(s), before + bad
        late += more
    for name, (n, bad) in total.items():
        r.count(name, n, len(bad), bad)
    r.note(f"{late} accesses took 1 to 4 cycles more than in the simulator: register reads of the polled core, loads of a neighbour's memory")


# --- entries -----------------------------------------------------------------------------------------------------------------

def even(w: int) -> int:
    """w with an even number of ones: a data word that no port takes for a header."""
    return (w & 0x7FFFFFFF) | ((w & 0x7FFFFFFF).bit_count() & 1) << 31


def control(address: int, n: int = 1, op: int = 0, back: int = 0, *, reserved: int = 0, bad: bool = False) -> int:
    return odd(address | (n - 1) << 20 | op << 22 | back << 24 | reserved << 29) ^ (bad << 31)


def words(ws: list[int], tlast: tuple = (-1,)) -> list[tuple]:
    last = {t % len(ws) for t in tlast} if ws else set()
    return [("ms", w, int(i in last)) for i, w in enumerate(ws)]


def answers(n: int, wait: int = 12) -> list[tuple]:
    return [("wait", wait), *[("ss",)] * (n + 2)]


def read(address: int, n: int = 1, *, op: int = 1, back: int = 5, header: int = SH, reserved: int = 0) -> list[tuple]:
    return [*words([header, control(address, n, op, back, reserved=reserved)]), *answers(n + 1), *STATUS, *CLEAR]


def write(address: int, data: list[int], *, op: int = 0, back: int = 5, header: int = SH) -> list[tuple]:
    return [*words([header, control(address, len(data), op, back), *data]), *answers(1 if op == 2 else 0), *STATUS, *CLEAR]


def quiet() -> list[tuple]:
    """Leaves the port in its idle state whatever it waits for: a zero word (even parity) with TLAST is data for a pending write, ends a dropped
    packet, or is a header that no packet follows."""
    return [*words([0, 0, 0, 0, 0], (0, 1, 2, 3, 4)), ("wait", 12), *[("ss",)] * 6, *CLEAR]


def request(lock: int, acquiring: int, change: int) -> int:
    return 0x40000 | lock << 10 | acquiring << 9 | (change & 0x7F) << 2


def init(rng: np.random.Generator, lines: list[int], regs: list[Register]) -> list[tuple]:
    """Known state: statuses cleared, lock values, the writable registers, the data memory lines that the script uses."""
    s = [*CLEAR, *[("w", 0x1F000 + 16 * k, int(rng.integers(0, 64))) for k in range(16)], *[("w", a, 0) for a in (0x31500, 0x31504, 0x31508, 0x11000, 0x11008)]]
    s += [("w", r.offset, int(rng.integers(0, 1 << 32)) & (0xFFFFFFFF if not r.name.startswith("EVENT_BROADCAST") else 0)) for r in regs]
    s += [("st", DM + a + 4 * i, even(int(rng.integers(0, 1 << 32)))) for a in lines for i in range(4)]
    return [*s, *quiet()]


def restore(regs: list[Register]) -> list[tuple]:
    return [*quiet(), *[("w", r.offset, reset_of(r)) for r in regs], *[("w", 0x1F000 + 16 * k, 0) for k in range(16)], *CLEAR]


# --- directed cases ------------------------------------------------------------------------------------------------------------

def directed_cases(places: int = 6) -> dict[str, list[tuple]]:
    """``places``: how many lines a bank the case with packets against the fetch reads."""
    e = 0xE000
    lines = [e, e + 16, e + 32]
    fill = [("st", DM + a + 4 * i, even(0xA000 + a + i)) for a in lines for i in range(4)]
    look = [("lda", DM + a + 4 * i) for a in lines for i in range(4)]
    good = [*write(e + 32, [even(0x77)])]
    bad = SH ^ 1 << 31

    def case(*body: list, port: bool = True) -> list[tuple]:
        s = [*CLEAR, *fill]
        for x in body:
            s += x
        return [*s, *look, *(quiet() if port else []), *(read(e, 4) if port else [])]

    def raw(*ws: tuple[int, int]) -> list[tuple]:
        """Words one by one, each with its status: (word, TLAST)."""
        return [x for w, tl in ws for x in (("ms", w, tl), ("wait", 10), *STATUS, *CLEAR, ("ss",), ("ss",))]

    return {
        "writes and reads of data memory by packet": case(
            write(e, [even(1), even(2)]), read(e, 4), read(e + 4, 4), read(e + 12, 2), write(e + 8, [even(3), even(4), even(5), even(6)])),
        "addresses that are no multiple of 4; a packet's words stay in their line": case(
            read(e + 1), read(e + 3, 2), write(e + 1, [even(9)]), write(e + 6, [even(10), even(11)]), read(e + 2, 4)),
        "operations 2 (write, answer) and 3 (read)": case(
            write(e, [even(1)], op=2), write(e + 16, [even(2), even(3), even(5), even(6)], op=2), read(e, 4, op=3), read(e + 16, 2, op=3),
            raw((SH, 0), (control(e, 1, 2, 5), 1)), raw((SH, 0), (control(e, 1, 3, 5), 0), (even(3), 1))),
        "the response header's fields and the reserved bits of the request's": case(
            *[read(e, header=odd(k << 12)) for k in range(8)], read(e, header=odd(0x0FFF8FFF)), read(e, back=31), read(e, reserved=1),
            read(e, reserved=3), read(0x34300, header=odd(1 << 12))),
        "a write that ends too early leaves the port waiting for data": case(
            raw((SH, 0), (control(e, 4), 0), (even(0x11), 0), (even(0x22), 1)), look, raw((even(0x33), 0)), look, raw((even(0x44), 1)), good),
        "two early TLASTs in one write": case(
            raw((SH, 0), (control(e, 4), 0), (even(0x11), 1), (even(0x22), 1), (even(0x33), 0), (even(0x44), 0)), good),
        "TLAST on a write's control header does not make the port wait": case(
            raw((SH, 0), (control(e, 4), 1)), good, raw((SH, 0), (control(e, 1), 1), (0x11, 0), (0x22, 0), (0x33, 1)), good),
        "words behind the announced ones are read as a new packet; the data is written when the last announced word is there": case(
            raw((SH, 0), (control(e, 1), 0), (even(0x11), 0), (0x22, 0), (0x33, 1)), good,
            raw((SH, 0), (control(e + 16, 2), 0), (even(0x55), 0), (even(0x66), 0), (SH, 0), (control(e + 8, 1), 0), (even(0x33), 1))),
        "packets of one word": case(raw((0x22, 1)), good, raw((SH, 1)), good, raw((SH, 1), (0x22, 1))),
        "a stream header of even parity": case(
            raw((bad, 0), (SH, 0), (SH, 0), (SH, 1)), good, raw((bad, 0), (control(e, 1), 0), (even(0x55), 1)), good,
            raw((SH, 0), (control(e, 1), 0), (even(0x56), 0), (0x22, 0), (SH, 1)), good, raw((bad, 1)), good),
        "a control header of even parity": case(
            raw((SH, 0), (control(e, 1, bad=True), 0), (SH, 0), (control(e + 4, 1), 0), (even(0x11), 1)),
            raw((SH, 0), (control(e, 1, bad=True), 1)), raw((SH, 0), (control(e, 2, 1, 5, bad=True), 1)), good),
        "a read that goes on after its control header": case(
            raw((SH, 0), (control(e, 2, 1, 5), 0), (even(0x99), 0), (even(0x98), 1), (even(0x97), 1)),
            raw((SH, 0), (control(e, 2, 1, 5), 0), (even(0x99), 1)), good),
        "packets to addresses without a register: packet type 7": case(
            read(0x34300), read(0x34300, 4), write(0x34300, [even(1)]), read(0x1F130, 4), read(0x44000), read(0x10000), read(0x1FFF0), read(0x50000),
            read(0x5E000), read(0x7E000), read(0x8E000), read(0x340F0 + 0x80000), read(0xF0000 + 0x340F0), write(0x34304, [even(2)], op=2),
            read(0x8E000, 4)),
        "the other words of a line that holds a register": case(
            read(0x34004), read(0x34000, 4), read(0x36064), write(0x36064, [even(5)]), read(0x3203C), read(0x1F120, 4), write(0x1F124, [even(3)]),
            read(0x1F004), write(0x1F004, [even(7)]), read(0x1F000)),
        "registers by st.tm, lda.tm and packets": case(
            write(0x340F0, [even(0x12345678)]), [("r", 0x340F0)], write(0x340F1, [even(0x99)]), [("r", 0x340F0), ("r", 0x340F4)], read(0x340F0, 2),
            write(0x340F0, [0xFFFFFFFF ^ 1, 0xFFFFFFFF ^ 1]), [("w", 0x340F0, 0xFFFFFFFF), ("w", 0x340F4, 0xFFFFFFFF)]),
        "privileged registers ignore writes of st.tm and of packets, without an error": case(
            *[[("w", a, v), ("r", BUS), *read(a)] for a, v in PRIVILEGED.items()], *[write(a, [v]) for a, v in PRIVILEGED.items()]),
        "the core's register file by packet": case(read(0x30000, 4), read(0x30E00, 4), read(0x310F0), read(0x30F00)),
        "lock values read and written over the processor bus and by packet": case(
            [("w", 0x1F030, 0x7F), ("r", 0x1F030)], read(0x1F030), write(0x1F030, [even(0x45)]), [("r", 0x1F030), ("w", 0x1F030, 0)]),
        "a lock's value reads 0 unless it is the packet's first word": case(
            [("w", 0x1F040, 0x1C), ("w", 0x1F050, 0x11)], *[read(0x1F040 + 4 * i, n) for i in range(4) for n in (2, 4)],
            write(0x1F044, [even(1), even(2), even(3), even(4)]), [("r", 0x1F040)], write(0x1F04C, [even(5), even(6)]),
            [("r", 0x1F040), ("w", 0x1F040, 0), ("w", 0x1F050, 0)]),
        "lock requests by packet; a write of LOCK_REQUEST is an error": case(
            [("w", 0x1F030, 2)], *[[*read(request(3, a, c)), ("r", 0x1F030)] for a, c in
              ((1, -1), (1, -1), (1, -1), (0, 1), (1, -1), (0, 5), (1, 5), (1, 4), (1, 0), (0, 0), (1, -64), (0, -5), (1, -64))],
            write(request(3, 1, -1), [even(0)]), write(request(3, 0, 1), [even(1)], op=2), [("r", 0x1F030)]),
        "a lock released past 63 or below 0": case(
            [("w", 0x1F030, 62)], read(request(3, 0, 5)), [("r", 0x1F030), ("r", 0x1F120), ("r", 0x1F128)], read(request(3, 1, -1)),
            read(request(3, 0, 1)), [("w", 0x1F030, 10), ("r", 0x1F030)], read(request(3, 1, -1)), [("w", 0x1F120, 8), ("r", 0x1F120)],
            read(request(3, 1, -1)), [("r", 0x1F030), ("w", 0x1F030, 1)], read(request(3, 0, -5)),
            [("r", 0x1F030), ("r", 0x1F120), ("r", 0x1F128), ("w", 0x1F128, 8), ("r", 0x1F128), ("w", 0x1F030, 0)]),
        "only a packet's first word makes a lock request": case(
            [("w", 0x1F030, 20), ("w", 0x1F040, 20)], read(request(3, 1, -1), 2), [("r", 0x1F030), ("r", 0x1F040)], read(request(3, 1, -1), 4),
            [("r", 0x1F030)], read(request(3, 1, -1) + 1), read(request(3, 1, -1) + 2), [("r", 0x1F030)], [("w", 0x1F030, 0), ("w", 0x1F040, 0)]),
        "program memory and its error injection window by packet": case(
            read(0x20000, 4), read(0x20000 + PM_PATTERN_AT, 4), read(0x24000, 4), read(0x24100, 4), read(0x25000, 2), read(0x23FF0, 4),
            read(0x27FF0, 4), read(0x28000), write(0x20000 + PM_PATTERN_AT, [even(1), even(2), even(3), even(4)]), read(0x20000 + PM_PATTERN_AT, 4),
            write(0x23FFC, [even(7)]), read(0x23FF0, 4)),
        # (the interpreter runs in bank 0: entries behind a read make it fetch while the port accesses)
        "packets to program memory while the core fetches": case(
            *[[*words([SH, control(a + 16 * j, 1, 1, 5)]), *[("r", 0x1F004)] * n, *answers(2), *STATUS, *CLEAR]
              for a in (0x20000, 0x23800) for j in range(places) for n in (0, 1, 2, 3)]),
        "the end of data memory": case([("lda", DM + 0xFFF0)], read(0xFFF0, 4), read(0x10000), read(0x1FFF0)),
        "lda.tm and st.tm where no register answers: 0, nothing written, SLVERR, event 72": case(
            [x for a in (0x34300, 0x20000, 0x0, 0xE000, 0x24000, 0x30000, 0x314B0, 0x314C0, 0x34004, 0x36064, 0x3203C, 0x1F004, 0x1F124,
                         request(3, 1, -1), 0x43FFC, 0x44000, 0x340F1, 0x340F2, -0x80000 + 0x10, -0x40000 + 0x340F0, -4)
             for x in (("r", a), *STATUS, *CLEAR, ("w", a, 0), *STATUS, *CLEAR)], port=False),
        "plain loads and stores outside of 0x40000..0x7FFFF": case(
            [x for a in (0x0, 0x10, 0x1E000, 0x2E000, 0x3E000, 0x8E000, 0xFF000, 0x4E000, 0x5E000, 0x6E000, 0x7E000, 0xBE010)
             for x in (("lda", a + (0xF000 if a < 0x10000 else 0)), *STATUS, *CLEAR)],
            [x for a in (0x3E000, 0xBE004, 0xFE008) for x in (("st", a, even(a)), *STATUS, *CLEAR)], port=False),
    }


def missing_stores(k: int) -> list[tuple]:
    """Stores to the neighbours that core k does not have (nothing is written anywhere), and the events."""
    column, row = CORES[k]
    there = {0: row > 2, 1: column > 0, 2: row < 5}
    s = [*CLEAR]
    for side, has in there.items():
        if not has:
            for a in (side << 16 | 0xE000, 0x40000 | side << 16 | 0xE000, 0x80000 | side << 16 | 0xE004):
                s += [("st", a, 0x1234), *STATUS, *CLEAR, ("lda", a), *STATUS, *CLEAR]
    return s


@part
def directed(r: Report) -> None:
    """Every rule of the control port, the processor bus and the plain accesses, a case each: the NPU does what the simulator says."""
    cases = list(directed_cases(r.pick(6, 1)).items())
    missing = "stores to neighbours that a core does not have: nothing is written, events 60 and 66"
    # (four cases to a dispatch, on the four cores of column 0)
    against_the_simulator(r, [*[cases[i:i + 4] for i in range(0, len(cases), 4)], [(missing, missing_stores(k)) for k in range(len(CORES))]])


# --- random scripts ----------------------------------------------------------------------------------------------------------

def random_script(rng: np.random.Generator, k: int, entries: int = 1250) -> list[tuple]:
    m = tile_map("core")
    regs = writable()
    documented = sorted(o for o, r in m.words.items() if "FIFO_POP" not in r.name and o not in (TIMER_LOW, 0x340FC, 0x140F8, 0x140FC))
    lines = sorted(int(x) * 16 for x in rng.choice(np.arange(0xE00, 0x1000), 6, replace=False))
    pm_lines = [0x20000 + int(x) * 16 for x in rng.choice(np.arange(PM_PATTERN_AT // 16, 0x400), 4, replace=False)]
    column, row = CORES[k]
    absent = [s for s, has in ((0, row > 2), (1, column > 0), (2, row < 5)) if not has]
    pick = lambda x: x[int(rng.integers(len(x)))]
    u32 = lambda: int(rng.integers(0, 1 << 32))
    hole = lambda: pick((int(rng.integers(0, 0x80000)) & ~3, 0x34300 + 4 * int(rng.integers(32)), 0x1F200 + 4 * int(rng.integers(64)),
                         0x32100 + 4 * int(rng.integers(64))))
    register_line = lambda: pick(regs).offset & ~15 | 4 * int(rng.integers(4))
    safe_line = lambda: pick([r.offset for r in regs if not r.name.startswith("EVENT_BROADCAST")]) & ~15 | 4 * int(rng.integers(4))
    # (no register: a write does nothing; the error injection window of the program memory is left alone)
    free = lambda a: m.register(a) is None and m.window(a) is None and not 0x30000 <= a < 0x314C0 and not 0x24000 <= a < 0x28000

    def header() -> int:
        return SH if rng.random() < 0.6 else odd(u32() & 0x7FFFFFFF)

    def read_address() -> int:
        a = any_address()
        if OUT <= a < 0x10000 and a & ~15 not in lines:
            a -= OUT  # (data memory above the list of entries: the results hold this run's cycle counts, the rest is an earlier program's)
        return a

    def any_address() -> int:
        x = rng.random()
        if x < 0.2:
            return pick(lines) + 4 * int(rng.integers(4))
        if x < 0.3:
            return pick(pm_lines) + 4 * int(rng.integers(4))
        if x < 0.34:
            return int(rng.integers(0x20000, 0x28000))
        if x < 0.56:
            return pick(documented)
        if x < 0.62:
            return register_line()
        if x < 0.72:
            return request(int(rng.integers(16)), int(rng.integers(2)), int(rng.integers(-64, 64)) if rng.random() < 0.3 else int(rng.integers(-2, 3)))
        if x < 0.82:
            return hole()
        if x < 0.86:
            return int(rng.integers(0x80000, 0x100000))
        if x < 0.92:
            return pick((0x1F000, 0x1F010, 0x1F120, 0x1F128, HANDLER, BUS, 0x34204, 0x34208))
        return int(rng.integers(0, 0x10000))

    def write_address() -> int:
        """Lines that may be written: data and program memory of the script, writable registers, lock values, no register."""
        x = rng.random()
        if x < 0.35:
            return pick(lines) + 4 * int(rng.integers(4))
        if x < 0.55:
            return pick(pm_lines) + 4 * int(rng.integers(4))
        if x < 0.75:
            return safe_line()
        if x < 0.8:
            return 0x1F000 + 4 * int(rng.integers(64))
        if x < 0.88:
            while True:
                a = hole()
                if free(a) and free(a & ~15) and free((a & ~15) + 4) and free((a & ~15) + 8) and free((a & ~15) + 12):
                    return a
        if x < 0.92:
            return 0x80000 + 0x34300 + 4 * int(rng.integers(32))
        return request(int(rng.integers(16)), int(rng.integers(2)), int(rng.integers(-2, 3)))

    def packet() -> list[tuple]:
        n = int(pick((1, 1, 2, 3, 4)))
        data = [even(u32()) for _ in range(n)]
        x = rng.random()
        if x < 0.42:
            return read(read_address(), n, op=pick((1, 1, 1, 3)), back=int(rng.integers(32)), header=header(),
                        reserved=int(rng.integers(4)) if rng.random() < 0.2 else 0)
        if x < 0.75:
            return write(write_address(), data, op=pick((0, 0, 0, 2)), back=int(rng.integers(32)), header=header())
        address = pick(lines) + 4 * int(rng.integers(4))
        h, c = header(), control(address, n, 0, 5)
        kind = int(rng.integers(8))
        if kind == 0:  # (too early: the port waits)
            sent = int(rng.integers(0, n))
            ws = [h, c, *data[:sent]] if sent else [h, c]
            rest = [even(u32()) for _ in range(n - sent)]
            later = words(rest) if sent else []
            return [*words(ws), ("wait", 12), *STATUS, *CLEAR, *later, ("wait", 12), ("ss",), *STATUS, *quiet(), *read(address & ~15, 4)]
        if kind == 1:  # (too late: the extra words have even parity, no port takes them for a header)
            extra = [even(u32()) for _ in range(int(rng.integers(1, 4)))]
            ws = [h, c, *data, *extra]
            return [*words(ws), ("wait", 16), *STATUS, *quiet(), *read(address & ~15, 4)]
        if kind == 2:  # (bad parity of the stream header or of the control header)
            which = int(rng.integers(2))
            ws = [h ^ (which == 0) << 31, c ^ (which == 1) << 31, *data]
            return [*words(ws), ("wait", 16), ("ss",), *STATUS, *quiet(), *read(address & ~15, 4)]
        if kind == 3:  # (one word)
            return [*words([odd(u32() & 0x7FFFFFFF) ^ int(rng.integers(2)) << 31]), ("wait", 12), *STATUS, *CLEAR]
        if kind == 4:  # (a read without TLAST on its header)
            ws = [h, control(address, n, pick((1, 3)), 5), *data]
            return [*words(ws), ("wait", 16), ("ss",), ("ss",), *STATUS, *quiet()]
        if kind == 5:  # (a bad stream header, then its words one at a time: when the status shows)
            out = []
            for i, w in enumerate((h ^ 1 << 31, c, *data)):
                out += [("ms", w, int(i == n + 1)), ("wait", 8), *STATUS, *CLEAR]
            return [*out, *quiet()]
        if kind == 6:  # (no data at all)
            return [*words([h, c]), ("wait", 16), *STATUS, *CLEAR]
        return [*words([h, control(address, n, 2, 5)]), ("wait", 16), ("ss",), *STATUS, *quiet()]

    def bus() -> list[tuple]:
        x = rng.random()
        if x < 0.2:
            return [("r", pick(documented))]
        if x < 0.3:
            a = hole() if rng.random() < 0.7 else int(rng.integers(-0x80000, 0x80000))
            return [("r", a), *STATUS, *CLEAR]
        if x < 0.34:
            return [("r", register_line()), *STATUS]
        if x < 0.54:
            r = pick(regs)
            v = 0 if r.name.startswith("EVENT_BROADCAST") else u32()
            return [("w", r.offset, v), ("r", r.offset)]
        if x < 0.62:
            a = write_address()
            if 0x40000 <= a < 0x80000 or a < 0x10000 or 0x20000 <= a < 0x28000:  # (the bus reaches none of these: nothing is written)
                return [("w", a, u32()), *STATUS, *CLEAR]
            a = a if a < 0x80000 else a - 0x80000
            return [("w", a, u32()), ("r", a), *STATUS, *CLEAR]
        if x < 0.66:
            a, v = pick(tuple(PRIVILEGED.items()))
            return [("w", a, v), ("r", a), *STATUS]
        if x < 0.72:
            a = 0x1F000 + 16 * int(rng.integers(16))
            return [("w", a, u32()), ("r", a)] if rng.random() < 0.5 else [("r", a)]
        if x < 0.82:
            a = pick(lines) + 4 * int(rng.integers(4))
            alias = 0x30000 | int(rng.integers(0, 4)) << 18  # (bits 17:16 choose the own memory, the ones above do not count)
            if rng.random() < 0.5:
                return [("st", alias + a, even(u32())), ("lda", DM + a), *STATUS, *CLEAR]
            return [("lda", alias + a), *STATUS, *CLEAR]
        if x < 0.86:
            return [("lda", int(rng.integers(0, 1 << 20)) & ~3), *STATUS, *CLEAR]
        if x < 0.9 and absent:
            a = int(rng.integers(0, 4)) << 18 | pick(absent) << 16 | int(rng.integers(0, 0x10000)) & ~3
            return [("st", a, u32()), *STATUS, *CLEAR]
        return [*STATUS]

    s = init(rng, lines, regs)
    end = restore(regs)
    while True:
        p = packet() if rng.random() < 0.55 else bus()
        if len(s) + len(p) + len(end) > min(entries, MAX):
            break
        s += p
    return s + end


@part
def random_scripts(r: Report) -> None:
    """Random scripts of packets, bus and plain accesses on all 32 cores: every value, answer, status, cycle count and stored word is the simulator's."""
    rounds, entries = r.pick((4, 1250), (1, 400))
    against_the_simulator(r, [[(f"round {n}", random_script(r.rng("script", n, k), k, entries)) for k in range(len(CORES))] for n in range(rounds)])


# --- what no script shows -----------------------------------------------------------------------------------------------------

@part
def privileged(r: Report) -> None:
    """Memory_Control and Module_Clock_Control of a core tile ignore writes, from the core, from control packets and from transactions."""
    memory_controls, clock = (0x16010, 0x36070), 0x60000  # (a 1 to the first two would clear the memories; of the third only the DMA's adaptive clock gate is tried)
    offsets_ = (*memory_controls, clock)
    look: list[tuple] = [("r", a) for a in offsets_]
    kept = [(DM + 0xE000 + 4 * i, 0xABCD0 + i) for i in range(4)]
    cores = len(CORES)
    with Rig() as rig:
        first = accesses(rig, [[*look, *[("st", a, v) for a, v in kept]]] * cores)
        before = first[0]["v"][:3]
        changes = [(a, before[i] ^ (0x20 if a == clock else 1)) for i, a in enumerate(offsets_)]
        by_bus = [("w", BUS, 5), *[("w", a, v) for a, v in changes], ("wait", 20), *look, ("r", BUS)]
        by_packet = [("w", HANDLER, 0xF), *[e for a, v in changes for e in packet(a, [v])], ("wait", 60), *look, ("r", HANDLER)]
        words_ = [("lda", a) for a, _ in kept]
        back = [(-1, a, v) for a, v in zip(offsets_, before, strict=True)]
        own = accesses(rig, [[*by_bus, *by_packet, *words_]] * cores, setup=LOOP, after=[*BACK, *back])
        host = accesses(rig, [[*look, *words_]] * cores, setup=[(-1, a, v) for a, v in changes], after=back)
    at_bus, at_packet = len(by_bus) - 4, len(by_bus) + len(by_packet) - 4
    r.arrays("what the three read", np.array([x["v"][:3] for x in first]), np.tile(before, (cores, 1)), lambda k: f"core {k}")
    for what, got, status in (("st.tm: the registers, the bus's SLVERR bit", [x["v"][at_bus:at_bus + 4] for x in own], SLVERR),
                              ("control packets: the registers, the handler's status", [x["v"][at_packet:at_packet + 4] for x in own], 0xF),
                              ("a transaction: the registers", [[*x["v"][:3], 0] for x in host], 0)):
        r.arrays(f"after {what}", np.array(got) & [0xFFFFFFFF] * 3 + [status], np.tile([*before, 0], (cores, 1)), lambda k: f"core {k}")
    r.arrays("data memory after all of them", np.array([[*x["v"][-4:], *y["v"][-4:]] for x, y in zip(own, host, strict=True)]),
             np.tile([v for _, v in kept] * 2, (cores, 1)), lambda k: f"core {k}")


LOCKS_OVERFLOW, LOCKS_UNDERFLOW, LOCK_3 = 0x1F120, 0x1F128, 0x1F030


def broken_lock_program(flags: int, change: int, value: int, *, repair: bool) -> bytes:
    """Releases lock 3 out of 0..63; ``repair``: a 1 to its bit of ``flags``; then an acquire. Stores the bit after the release and before the acquire, and a
    mark behind the acquire."""
    tm = lambda name, reg, pointer: b(I(name, **{"dst" if "LDA" in name else "src": reg}, ptr=pointer, imm=0))
    c = start(p2=TM + LOCK_3, p6=TM + flags, r1=change, r2=-1, r3=1 << 3, r4=value, r5=1)
    c.add(tm("ST_TM_idx_imm", "r4", "p2"), *[NOP] * 8, b(I("REL_mLockId_imm", id=48 + 3, s1="r1")), *[NOP] * 12, *load_register("r10", flags))
    c.add(*[tm("ST_TM_idx_imm", "r3", "p6"), *[NOP] * 8] if repair else [], *load_register("r11", flags), store("r10"), store("r11"))
    c.add(tm("ST_TM_idx_imm", "r5", "p2"), *[NOP] * 8, b(I("ACQ_mLockId_imm", id=48 + 3, s1="r2")), *[NOP] * 8, movxm("r12", 0x600D), NOP, store("r12"),
          *[NOP] * 8)
    return finish(c)


@part
def broken_lock(r: Report) -> None:
    """A core repairs a lock that a release has taken out of 0..63: st.tm writes a 1 to its overflow or underflow bit, and the next acquire passes."""
    cores = len(CORES)
    clear = [(-1, LOCKS_OVERFLOW, 0xFFFF), (-1, LOCKS_UNDERFLOW, 0xFFFF)]
    for flags, change, value in ((LOCKS_OVERFLOW, 10, 60), (LOCKS_UNDERFLOW, -10, 3)):
        for repair in (True, False):
            with Rig() as rig:  # (one each: the request of an acquire that waits outlives its program)
                out = rig.run([broken_lock_program(flags, change, value, repair=repair)] * cores, np.zeros((cores, 16), np.uint8), out_len=16,
                              setup=[(-1, BUS, 1), *clear], after=[*clear, (-1, LOCK_3, 0)]).view(np.uint32)
            r.arrays(f"lock 3 at {value} released by {change}, {'its bit cleared' if repair else 'nothing done'}: the bit, the bit later, the acquire passed",
                     out[:, :3], np.tile(np.array([8, 0, 0x600D] if repair else [8, 8, 0], np.uint32), (cores, 1)), lambda k: f"core {k}")


# --- program memory against the fetch ------------------------------------------------------------------------------------------

PACKETS = 48


def straight_write_program(k: int) -> bytes:
    """A write of 16 bytes at 0x1000 into straight code of 2-byte bundles, k bundles before the core is there, and three reads of the line by packet while
    the core runs on: r5, the three words and the handler's status twice."""
    at = 0x1000
    new, old = (movxm("r5", 2) + NOP * 8)[:16], (movxm("r5", 1) + NOP * 8)[:16]
    packet = [SH, odd(PM + at | 3 << 20), *np.frombuffer(new, np.uint32).tolist()]
    c = start(r6=SH, r7=odd(PM + at | 1 << 22 | ANSWER << 24), r5=9, **{f"r{16 + i}": w for i, w in enumerate(packet)})
    sends = [send(f"r{16 + i}", i == 5) for i in range(6)]
    begin = at - 2 * k - sum(map(len, sends))
    c.add(b(I("J_lng", i=begin & ~15)), *[NOP] * 5)
    c.at(begin & ~15)
    c.add(*[NOP] * ((begin - (begin & ~15)) // 2), *sends, *[NOP] * k)
    c.chunks[at] = old
    c.at(at + 16)

    def ask(dst: str) -> list[bytes]:  # (three times at different phases of the fetch)
        return [send("r6"), send("r7", True), *[NOP] * 90, b(I("MOV_nb_lda", dst="r3")), *[NOP] * 7, b(I("MOV_nb_lda", dst=dst)), *[NOP] * 9]

    c.add(*[NOP] * 200, *load_register("r8", HANDLER, "p2"), *ask("r10"), *ask("r11"), NOP, *ask("r12"), *load_register("r13", HANDLER, "p2"),
          *[store(x) for x in ("r5", "r8", "r10", "r11", "r12", "r13")], *[NOP] * 8)
    return finish(c)


def scattered_writes_program(size: int, rng: np.random.Generator, *, n: int = 4, gap: int = 0) -> tuple[bytes, int]:
    """Writes of ``n`` words (up to 48 of them, control headers from data memory 0x100) sent from code of ``size``-byte bundles, ``gap`` bundles behind
    the control header; the handler's status at the end. -> (program, packets sent)."""
    least = max(4, size)
    c = start(p0=DM + 0x100, r2=SH, **{f"r{16 + i}": 0x01010101 * (i + 1) for i in range(4)})
    c.at(c.pc + 15 & ~15)
    sent = 0
    for _ in range(PACKETS):
        sent += 1
        c.add(filled(least, I("LDA_dms_lda_pstm_nrm_imm", dst="r3", ptr="p0", imm=4)), *[idle(size)] * 8, send("r2", size=least),
              send("r3", size=least), *[idle(size)] * gap, *[send(f"r{16 + i}", i == n - 1, least) for i in range(n)],
              *[idle(size)] * int(rng.integers(6, 14)))
        if c.pc > 0x3500:
            break
    c.add(*[NOP] * 60, *load_register("r8", HANDLER, "p2"), store("r8"), *[NOP] * 8)
    assert c.pc < PM_PATTERN_AT
    return finish(c).ljust(PM_PATTERN_AT + 16 * PACKETS, b"\0"), sent


def simulate_program(job: tuple[int, bytes, np.ndarray | None]) -> tuple[np.ndarray, list[bool]]:
    """(core, program, data) -> (data memory words, which of the 48 lines from 0x3800 hold the written value)."""
    k, program, data = job
    core, t = simulate(program, data, core=k)
    written = [bytes(t.pm[PM_PATTERN_AT + 16 * j:PM_PATTERN_AT + 16 * j + 1]) == b"\x01" for j in range(PACKETS)]
    return core.dm[0, :256].view(np.uint32).copy(), written


def run_programs(rig: Rig, programs: list[bytes], data: np.ndarray | None, out_len: int) -> np.ndarray:
    return rig.run(programs, data, out_len=out_len, setup=[*LOOP, *CLEAN], after=BACK).view(np.uint32).copy()


@part
def fetch(r: Report) -> None:
    """Packets to program memory against the fetch of running code: which are lost, and what a core that rewrites its code runs, as in the simulator."""
    ahead = list(range(32, 96)) if not r.quick else list(range(48, 80))
    distances = list(range(32)) + list(range(64, 96)) if not r.quick else list(range(64, 96))
    sizes = r.pick((2, 4, 6, 8, 10, 12, 14, 16), (6, 10, 16))
    seeds = range(r.pick(4, 1))
    rewrites = [rewrite_program(k) for k in ahead]
    straight = [straight_write_program(k) for k in distances]
    scattered = [scattered_writes_program(z, r.rng("scattered", z, s)) for z in sizes for s in seeds]
    short = {n: [scattered_writes_program(z, r.rng("short", n, g, z, s), n=n, gap=g) for g in range(r.pick(4, 1)) for z in (4, 6, 8, 10)
                 for s in range(r.pick(2, 1))] for n in (1, 2, 3)}
    headers_of = lambda n: np.array([odd(PM + PM_PATTERN_AT + 16 * j | (n - 1) << 20) for j in range(PACKETS)], np.uint32).view(np.uint8)

    def with_headers(n: int, cores: int) -> np.ndarray:
        d = np.zeros((cores, 0x100 + 4 * PACKETS), np.uint8)
        d[:, 0x100:] = headers_of(n)
        return d

    npu: dict[str, list] = {"rewrite": [], "straight": []}
    lines: dict[str, np.ndarray] = {}
    npu_status: dict[str, np.ndarray] = {}
    with Rig() as rig:
        for key, programs, out_len in (("rewrite", rewrites, 16), ("straight", straight, 32)):
            for i in range(0, len(programs), 32):
                npu[key] += list(run_programs(rig, programs[i:i + 32], None, out_len))
        for key, group, n in [("scattered", scattered, 4), *[(f"short {n}", short[n], n) for n in (1, 2, 3)]]:
            npu_status[key] = run_programs(rig, [p for p, _ in group], with_headers(n, len(group)), 16)[:, 0]
            back = read_program_memory(rig, np.tile(PM_PATTERN_AT + 16 * np.arange(PACKETS), (len(group), 1)))
            lines[key] = back[:, :, 1] == 0x01010101
    jobs = [(k % 32, p, None) for programs in (rewrites, straight) for k, p in enumerate(programs)]
    jobs += [(k % 32, p, with_headers(n, 1)[0]) for group, n in ((scattered, 4), *((short[n], n) for n in (1, 2, 3))) for k, (p, _) in enumerate(group)]
    simulated = iter(spread(simulate_program, jobs))

    want = np.array([next(simulated)[0][0] for _ in rewrites])
    r.arrays("code rewritten ahead: the code that ran", np.array([x[0] for x in npu["rewrite"]]), want, lambda i: f"{ahead[i]} bundles behind the packet")
    sims = np.array([next(simulated)[0][:6] for _ in straight])
    got = np.array([x[:6] for x in npu["straight"]])
    r.arrays("a write into straight code: the code that ran and three reads of the line", got[:, [0, 2, 3, 4]], sims[:, [0, 2, 3, 4]],
             lambda i: f"{distances[i]} bundles behind the packet")
    r.arrays("a write into straight code: the handler's status", got[:, [1, 5]], sims[:, [1, 5]], lambda i: f"{distances[i]} bundles behind the packet")
    for key, group, what in (("scattered", scattered, "writes of 16 bytes into bank 1 behind code of 2 to 16 byte bundles"),
                             *((f"short {n}", short[n], f"writes of {n} words behind code of 4 to 10 byte bundles") for n in (1, 2, 3))):
        out = [next(simulated) for _ in group]
        sent = [s for _, s in group]
        written = np.concatenate([lines[key][k, :m] for k, m in enumerate(sent)])
        model = np.concatenate([np.array(x[1][:m]) for x, m in zip(out, sent, strict=True)])
        r.arrays(f"{what}: written or lost", written, model, lambda i: f"packet {i}")
        r.arrays(f"{what}: the handler's status", npu_status[key], np.array([x[0][0] for x in out]), lambda k: f"program {k}")
