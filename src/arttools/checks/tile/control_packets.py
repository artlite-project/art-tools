"""Control packets from a core to the control port (``TileControl``) of its own tile's stream switch: their format, their operations, what the port
reaches that the core's processor bus does not, its lock requests and its rate."""

from __future__ import annotations

import numpy as np

from ...isa.tile_map import tile_map
from ...npu.rig import CORES, DM, Rig, Write
from ...sim.control_flow import change_of
from ...sim.tile import Tile
from ..accesses import BUS, LOOP, accesses, odd, offsets, packet, stream_header
from ..code import COUNTER, END, NOP, STORE, Code, I, assemble, b, movx, movxm
from ..report import Report, part

STATUS = 0x3FF30  # TILE_CONTROL_PACKET_HANDLER_STATUS: 0 stream header parity, 1 control header parity, 2 SLVERR, 3 TLAST at a wrong place
PM = 0x20000
LOCK_REQUEST, LOCK_VALUES = 0x40000, 0x1F000
SPARE = 0x340F0  # Timer_Trig_Event_Low_Value (and _High_Value behind it): registers that do nothing here
R20 = 0x31140  # CORE_R20: a register that a script of accesses does not use
UNDO: list[Write] = [(-1, 0x3F000, 0), (-1, 0x3F00C, 0), (-1, 0x3F100, 0), (-1, 0x3F10C, 0)]  # the loop core -> own TileControl -> core
ROOM = 6  # words that a test reads of an answer: more than any has


def ask(n: int = ROOM) -> list[tuple]:
    """Waits for an answer and takes ``n`` words of the stream input, without blocking."""
    return [("wait", 20), *[("ss",)] * n]


def answers(out: dict, script: list[tuple]) -> list[tuple[list[int], list[int]]]:
    """Per ``ask`` of the script: the words that arrived, and which of them had TLAST."""
    found: list[tuple[list[int], list[int]]] = []
    k = 0
    while k < len(script):
        if script[k][0] != "ss":
            k += 1
            continue
        words, last = [], []
        while k < len(script) and script[k][0] == "ss":
            if out["ss"][k] & 2:  # (srSS0 bit 1: a word was there; bit 0: its TLAST)
                if out["ss"][k] & 1:
                    last.append(len(words))
                words.append(out["v"][k])
            k += 1
        found.append((words, last))
    return found


def _answer(words: list[int]) -> tuple[list[int], list[int]]:
    """An answer as ``answers`` gives it: TLAST on its last word only."""
    return words, [len(words) - 1] if words else []


def _header(core: int, back: int, kind: int = 0) -> int:
    """The stream header of the answer to core ``core``: the response id, the request's packet type (7: an error), its row and column."""
    column, row = CORES[core]
    return odd(back | kind << 12 | row << 16 | column << 21)


def _text(words: list[int]) -> str:
    return "[" + " ".join(f"{w:#x}" for w in words) + "]"


def _check(r: Report, what: str, got: list, expected: list, names: list[str]) -> None:
    wrong = [f"{n}: {_text(g[0])} (TLAST {g[1]}), expected {_text(e[0])} (TLAST {e[1]})" for n, g, e in zip(names, got, expected, strict=True) if g != e]
    r.count(what, len(expected), len(wrong), wrong)


@part
def format(r: Report) -> None:
    """A control packet is a stream header, a control header and 1 to 4 words with TLAST on the last; the answer names response id, type and tile."""
    cores, pairs = r.pick(32, 8), r.pick(48, 8)
    rng = r.rng()
    scripts: list[list[tuple]] = []
    want: list[list[tuple[list[int], list[int]]]] = []
    memory: list[list[int]] = []
    for k in range(cores):
        script: list[tuple] = []
        replies, lines = [], []
        for n in range(pairs):
            line = 0xE000 + 16 * n
            values = [int(v) for v in rng.integers(0, 1 << 32, 4)]
            data = [int(v) for v in rng.integers(0, 1 << 32, int(rng.integers(1, 5)))]
            at, read_at, count, back = int(rng.integers(4)), int(rng.integers(4)), int(rng.integers(1, 5)), int(rng.integers(32))
            kind = int(rng.integers(8))
            script += [("st", DM + line + 4 * i, v) for i, v in enumerate(values)]
            script += packet(line + 4 * at, data, ident=int(rng.integers(32)), back=int(rng.integers(32)))  # (a write has no answer)
            script += [("wait", 10)]
            words = [stream_header(int(rng.integers(32)), kind=kind), odd(line + 4 * read_at | (count - 1) << 20 | 1 << 22 | back << 24)]
            script += [("ms", words[0], 0), ("ms", words[1], 1), *ask(), *[("lda", DM + line + 4 * i) for i in range(4)]]
            for i, v in enumerate(data):  # (the address wraps inside its 16-byte line)
                values[(at + i) % 4] = v
            replies.append(_answer([_header(k, back, kind), *[values[(read_at + i) % 4] for i in range(count)]]))
            lines.append(values)
        scripts.append(script)
        want.append(replies)
        memory.append([v for values in lines for v in values])
    with Rig() as rig:
        out = accesses(rig, scripts, setup=LOOP, after=UNDO)
    r.equal("cores whose program ended", sum(o["done"] for o in out), cores)
    names = [f"core {CORES[k]}, packet pair {n}" for k in range(cores) for n in range(pairs)]
    _check(r, "answers to reads of 1 to 4 words", [a for o, s in zip(out, scripts, strict=True) for a in answers(o, s)], [a for c in want for a in c], names)
    got = [[o["v"][i] for i, e in enumerate(s) if e[0] == "lda"] for o, s in zip(out, scripts, strict=True)]
    r.arrays("data memory after writes of 1 to 4 words that wrap inside of their line", np.array(got, np.uint32), np.array(memory, np.uint32),
             lambda k: f"core {CORES[k]}")


@part
def bad_packets(r: Report) -> None:
    """A header with even parity drops its packet, and an address without a register answers with type 7; the handler's status keeps a bit of each."""
    free = next(a for a in range(0x30000, 0x80000, 16) if tile_map("core").what(a, "port") == "error")
    good = lambda address: odd(address | 0 << 20 | 0 << 22)
    header = stream_header(0)
    tests: list[tuple[str, list[tuple], int, list[int]]] = [
        ("a stream header with even parity", [("ms", header ^ 0x80000000, 0), ("ms", good(SPARE), 0), ("ms", 0x111, 1)], 1, []),
        ("a control header with even parity", [("ms", header, 0), ("ms", good(SPARE) ^ 0x80000000, 0), ("ms", 0x222, 1)], 2, []),
        ("a write to an address without a register", [*packet(free, [0x333])], 4, []),
        ("a read of an address without a register", [*packet(free, 1, op=1, back=5)], 4, [odd(5 | 7 << 12 | 2 << 16), 0])]
    scripts = []
    for _, entries, _, _ in tests:
        scripts.append([("w", SPARE, 0x5555), ("w", STATUS, 0xF), *entries, *ask(), ("r", STATUS), ("r", SPARE), *packet(SPARE, [0x1234]), ("wait", 20), ("r", SPARE)])
    with Rig() as rig:  # (each on the core of row 2 of its column)
        out = accesses(rig, [scripts[k // 4] if k % 4 == 0 else [("none",)] for k in range(4 * len(tests))], setup=LOOP, after=[*UNDO, (-1, STATUS, 0xF)])
    for k, (name, _, status, answer) in enumerate(tests):
        o, s = out[4 * k], scripts[k]
        at = [i for i, e in enumerate(s) if e[0] == "r"]
        if answer:
            answer = [odd(5 | 7 << 12 | 2 << 16 | (CORES[4 * k][0]) << 21), 0]
        r.equal(f"{name}: the answer", answers(o, s)[0], _answer(answer))
        r.equal(f"{name}: the handler's status", o["v"][at[0]], status)
        r.equal(f"{name}: nothing is written, and the port takes the next packet", [o["v"][at[1]], o["v"][at[2]]], [0x5555, 0x1234])


@part
def operations(r: Report) -> None:
    """Operation 0 writes, 1 reads, 2 writes and answers with a header alone, 3 reads if TLAST is on its control header and else does nothing."""
    cores = r.pick(32, 4)
    rng = r.rng()
    scripts, expected, registers, names = [], [], [], []
    head = stream_header(0)
    ask3 = lambda n, back: [("ms", head, 0), ("ms", odd(SPARE | (n - 1) << 20 | 3 << 22 | back << 24), 1)]
    for k in range(cores):
        script: list[tuple] = []
        replies = []
        high, value, other, back = (int(v) for v in rng.integers(0, 1 << 32, 4))
        back %= 32
        script += [("w", SPARE + 4, high)]
        # (name, the entries, the answer's words behind its header or None for none, the register afterwards)
        cases = [("operation 0", packet(SPARE, [value], back=back), None, value),
                 ("operation 1", packet(SPARE, 1, op=1, back=back), [value], value),
                 ("operation 2", packet(SPARE, [other], op=2, back=back), [], other),
                 ("operation 3, TLAST on the header, 1 word", ask3(1, back), [other], other),
                 ("operation 3, TLAST on the header, 2 words", ask3(2, back), [other, high], other),
                 ("operation 3 with a data word", [("ms", head, 0), ("ms", odd(SPARE | 3 << 22 | back << 24), 0), ("ms", value, 1)], None, other)]
        for name, entries, words, after in cases:
            script += [*entries, *ask(), ("r", SPARE)]
            replies.append(_answer([] if words is None else [_header(k, back), *words]))
            registers.append(after)
            names.append(f"core {CORES[k]}, {name}")
        scripts.append(script)
        expected += replies
    with Rig() as rig:
        out = accesses(rig, scripts, setup=LOOP, after=UNDO)
    r.equal("cores whose program ended", sum(o["done"] for o in out), cores)
    _check(r, "answers", [a for o, s in zip(out, scripts, strict=True) for a in answers(o, s)], expected, names)
    r.arrays("the register afterwards", np.array([o["v"][i] for o, s in zip(out, scripts, strict=True) for i, e in enumerate(s) if e[0] == "r"], np.uint32),
             np.array(registers, np.uint32), lambda k: names[k])


def _bank_program(address: int, data: list[int]) -> bytes:
    """Writes four words to ``address`` by a packet and reads them back into data memory: code in the first bank of program memory only."""
    head = stream_header(0)
    words = [head, odd(address | 3 << 20), *data, head, odd(address | 3 << 20 | 1 << 22 | 6 << 24)]
    ms = lambda i, last: b(I("MOV_tlast" if last else "MOV_st_mMStream_tlast_imm", src=f"r{i}"))
    c = Code(0)
    c.add(movxm("p1", DM), *[movxm(f"r{i}", w) for i, w in enumerate(words)], *[NOP] * 8)
    c.add(*[ms(i, i == 5) for i in range(6)], *[NOP] * 100, ms(6, False), ms(7, True))
    c.add(*[b(I("MOV_lda", dst=f"r{i}")) for i in range(10, 15)], *[NOP] * 8)
    c.add(*[b(I("ST_dms_sts_pstm_nrm_imm", src=f"r{i}", ptr="p1", imm=4)) for i in range(10, 15)], *[NOP] * 8, b(I("DONE")))
    c.at((c.pc + 15) & ~15)
    c.add(b(I("J_lng", i=c.pc)), *[NOP] * 5)
    return c.build()


@part
def reach(r: Report) -> None:
    """The control port reads and writes what lda.tm and st.tm cannot: data memory, program memory and the registers of the running core."""
    magic = [int(v) for v in r.rng().integers(0, 1 << 32, 9)]
    data, code, register = magic[:4], magic[4:8], magic[8]
    targets = {"data memory": 0xE000, "program memory": PM + 0x3F00, "r20 of the core": R20, "LOCK_REQUEST": LOCK_REQUEST | 1 << 9 | 0x7F << 2}  # (acquire lock 0 by 1)
    script: list[tuple] = [*packet(targets["data memory"], data), ("wait", 20), *[("lda", DM + 0xE000 + 4 * i) for i in range(4)],
                           *packet(targets["data memory"], 4, op=1, back=5), *ask(),
                           *packet(R20, [register]), ("wait", 20), *packet(R20, 1, op=1, back=7), *ask(),
                           *packet(offsets()["CORE_MODULE:CORE_PC"], 1, op=1, back=8), *ask(), ("r", STATUS)]
    bus = [("w", LOCK_VALUES, 1), *[e for at in targets.values() for e in (("w", BUS, 5), ("r", at), ("r", BUS))], ("r", LOCK_VALUES)]
    with Rig() as rig:
        out = accesses(rig, [[*script, *bus]], setup=LOOP, after=UNDO)[0]
        pm = rig.run([_bank_program(targets["program memory"], code)], np.zeros((1, 64), np.uint8), out_len=64, setup=LOOP, after=UNDO).view(np.uint32)[0]
        status = accesses(rig, [[("r", STATUS)]])[0]["v"][0]
    r.equal("the program ended", out["done"], True)
    seen = answers(out, script)
    r.equal("data memory, written by the port, read by the core", [out["v"][i] for i, e in enumerate(script) if e[0] == "lda"], data)
    r.equal("data memory, read by the port", seen[0], _answer([_header(0, 5), *data]))
    r.equal("program memory in the other bank, written and read by the port", pm[:5].tolist(), [_header(0, 6), *code])
    r.equal("r20 of the running core, written and read by the port", seen[1], _answer([_header(0, 7), register]))
    pc = seen[2][0][1:]
    r.equal("pc of the running core is an address of its program", len(pc) == 1 and 0 < pc[0] < 0x4000 and pc[0] % 2 == 0, True)
    r.equal("the handler's status: no error", [out["v"][len(script) - 1], status], [0, 0])
    for k, name in enumerate(targets):
        value, status = out["v"][len(script) + 3 * k + 2], out["v"][len(script) + 3 * k + 3]
        r.equal(f"{name} by lda.tm: what it returns and the bus's error bit", (value, status >> 2 & 1), (0, 1))
    r.equal("lock 0 after lda.tm of its acquire request: no request", out["v"][len(script) + len(bus) - 1], 1)


@part
def lock_requests(r: Report) -> None:
    """A packet's read of LOCK_REQUEST performs the lock request and answers 1 (done) or 0 (refused): a lock try that does not wait."""
    cores, tries = r.pick(32, 4), r.pick(60, 12)
    rng = r.rng()
    request = lambda lock, acquire, change: LOCK_REQUEST | lock << 10 | acquire << 9 | (change & 0x7F) << 2
    # (lock 3 at 2: two acquires of 1 succeed, a third does not, a release of 1 makes a fourth succeed, a release of 5 leaves 5)
    fixed = [(3, 1, -1), (3, 1, -1), (3, 1, -1), (3, 0, 1), (3, 1, -1), (3, 0, 5)]
    scripts, expected = [], []
    for k in range(cores):
        model = Tile()
        start = {3: 2} if k == 0 else {lock: int(rng.integers(0, 4)) for lock in range(8)}
        script: list[tuple] = []
        for lock, value in start.items():
            script.append(("w", LOCK_VALUES + 16 * lock, value))
            model.locks[lock] = value
        chosen = list(fixed) if k == 0 else []
        while len(chosen) < (len(fixed) if k == 0 else tries):
            lock, acquire = int(rng.integers(8)), int(rng.integers(2))
            change = int(rng.integers(-4, 5)) if acquire else int(rng.integers(1, 5))
            chosen.append((lock, acquire, change))
        want = []
        for lock, acquire, change in chosen:
            if not acquire and not 0 <= model.locks[lock] + change <= 63:
                change = 1 if model.locks[lock] < 63 else -1
            assert change_of(change) == change
            done = model.lock_request(request(lock, acquire, change))
            script += [*packet(request(lock, acquire, change), 1, op=1, back=5), *ask(3), ("r", LOCK_VALUES + 16 * lock)]
            want.append((_answer([_header(k, 5), done]), model.locks[lock], f"core {CORES[k]}, {'acquire' if acquire else 'release'} of lock {lock} by {change}"))
        scripts.append(script)
        expected.append(want)
    with Rig() as rig:
        out = accesses(rig, scripts, setup=LOOP, after=UNDO)
    r.equal("cores whose program ended", sum(o["done"] for o in out), cores)
    flat = [e for c in expected for e in c]
    _check(r, "answers", [a for o, s in zip(out, scripts, strict=True) for a in answers(o, s)], [e[0] for e in flat], [e[2] for e in flat])
    r.arrays("the lock's value afterwards", np.array([o["v"][i] for o, s in zip(out, scripts, strict=True) for i, e in enumerate(s) if e[0] == "r"]),
             np.array([e[1] for e in flat]), lambda k: flat[k][2])
    r.equal("core (0, 2): answers and values of the fixed sequence", [(w[0][0][1], w[1]) for w in expected[0]], [(1, 1), (1, 0), (0, 0), (1, 1), (1, 0), (1, 5)])


# --- the headers by instructions, and the time of a lock try ----------------------------------------------------------------

def _cph(address: str, words: int, op: int, ident: str, *, last: bool) -> bytes:
    return b(I("MOV_CPH_tlast" if last else "MOV_CPH_mMStream_tlast_imm", addr=address, nw=words, op=op, id=ident))


@part
def header_instructions(r: Report) -> None:
    """mov.ph and mov.cph build the two headers with their parity; a lock try on the own tile takes 23 cycles from the first word to the answer."""
    header = b(I("MOV_PH_mMStream_tlast_imm", id="r2", pcktType=0))
    st = lambda reg: b(I("ST_dms_sts_pstm_nrm_imm", src=reg, ptr="p1", imm=4))
    cntr = lambda d: b(I(COUNTER, dst=d))
    get = lambda d: b(I("MOV_lda", dst=d))
    lock = LOCK_REQUEST | 3 << 10 | 1 << 9 | 0x7F << 2  # acquire lock 3 by 1
    c = Code(0)
    c.add(movxm("lc", 0), movxm("le", 0xFFFFF), movxm("ls", 0), movxm("p1", DM), movxm("r2", 0), movxm("r3", 5), movxm("m2", SPARE), movxm("m3", 0xE000),
          movxm("m4", lock), movxm("r4", 0xCAFE), *[NOP] * 8)
    c.add(header, _cph("m2", 0, 1, "r3", last=True), get("r10"), get("r11"), *[NOP] * 8)  # a read of a register
    c.add(header, _cph("m3", 0, 0, "r2", last=False), b(I("MOV_tlast", src="r4")), *[NOP] * 30)  # a write of data memory
    c.add(header, _cph("m3", 0, 1, "r3", last=True), get("r12"), get("r13"), *[NOP] * 8)  # and its read
    c.add(cntr("l12"), header, _cph("m4", 0, 1, "r3", last=True), get("r14"), get("r15"), *[NOP] * 7, cntr("l13"), *[NOP] * 4)  # a lock try
    c.add(header, _cph("m4", 0, 1, "r3", last=True), get("r16"), get("r17"), *[NOP] * 8)  # and one that fails
    c.add(cntr("l10"), *[NOP] * 8, cntr("l11"), *[NOP] * 4)  # nothing
    c.add(*[st(f"r{i}") for i in range(10, 18)], st("r24"), st("r26"), st("r20"), st("r22"), *[NOP] * 8, b(I("DONE")))
    c.at((c.pc + 15) & ~15)
    c.add(b(I("J_lng", i=c.pc)), *[NOP] * 5)
    n = r.pick(32, 4)
    setup = [*LOOP, (-1, LOCK_VALUES + 16 * 3, 1), (-1, SPARE, 0x1234)]
    with Rig() as rig:
        out = rig.run([c.build()] * n, np.zeros((n, 64), np.uint8), out_len=64, setup=setup, after=UNDO).view(np.uint32)
    heads = np.array([_header(k, 5) for k in range(n)], np.uint32)
    where = lambda k: f"core {CORES[k]}"
    for what, at, value in (("a read of a register", 0, 0x1234), ("a write of data memory, then its read", 2, 0xCAFE),
                            ("a lock try of a lock at 1", 4, 1), ("a lock try of a lock at 0", 6, 0)):
        r.arrays(f"{what}: header and word", out[:, at:at + 2], np.stack([heads, np.full(n, value, np.uint32)], 1), where)
    low = lambda k: out[:, k].astype(np.int64)
    r.arrays("cycles of a lock try: from the counter before the first word to the answer", low(9) - low(8) - 8, np.full(n, 23), where)
    r.arrays("cycles of the same count without a packet", low(11) - low(10), np.full(n, 9), where)


@part
def data_memory_cycle(r: Report) -> None:
    """A packet's access to data memory is at the bank in the cycle of a load or store 10 bundles behind its last word: nearer ones come before it, later ones after
    it, and at 10 the bank's arbiter decides; where the packet goes first the core loses a cycle."""
    at, ds = 0x4000, range(1, 29)
    header, load, store = I("MOV_PH_mMStream_tlast_imm", id="r2", pcktType=0), I("LDA_dms_lda_idx_imm", dst="r6", ptr="p1", imm=0), I("ST_dms_sts_idx_imm", src="r5", ptr="p1", imm=0)
    begin, end = I(COUNTER, dst="l5"), I(COUNTER, dst="l6")
    head = [*[movx(k, v) for k, v in {"p0": DM, "p1": DM + at, "r2": 0, "r3": 5, "m3": at, "r4": 0xCAFE, "r5": 0xBEEF}.items()], 8]
    control = {op: I(name, addr="m3", nw=0, op=op, id="r3") for op, name in ((0, "MOV_CPH_mMStream_tlast_imm"), (1, "MOV_CPH_tlast"))}
    for what, last, access, answer, value in (("a packet that writes and a load", [control[0], [I("MOV_tlast", src="r4"), begin]], load, [], 0xCAFE),
                                              ("a packet that reads and a store", [[control[1], begin]], store, [I("MOV_lda", dst="r7"), I("MOV_lda", dst="r6"), 10], 7)):
        for turns in range(4):  # (loads before, for other states of the arbiter)
            codes = [assemble([*head, *[load] * turns, 8, header, *last, *([d - 1] if d > 1 else []), access, 44 - d, end, *answer, 8,
                               *[I(STORE, src=reg, ptr="p0", imm=4) for reg in ("r6", "r10", "r12")], *END]) for d in ds]
            with Rig() as rig:
                out = rig.run(codes, None, out_len=64, setup=[*LOOP, (-1, at, 7)], after=UNDO).view(np.uint32)
            second = out[:, 0] == value  # (the core's access came after the packet's; a packet's read finds the 7 if the store came later)
            lost = out[:, 2].astype(np.int64) - out[:, 1] - 45
            r.arrays(f"{what}, {turns} loads before: (the core's access is the second one, cycles that it loses)", np.stack([second, lost], 1),
                     np.array([(d > 10, 0) if d != 10 else (lost[9] == 1, int(second[9])) for d in ds]), lambda k: f"distance {ds[k]}")


# --- the rate ------------------------------------------------------------------------------------------------------------

RATES = {"a register": (0x31520, {1: 5, 2: 6, 4: 8}), "data memory": (0xE000, {1: 7, 2: 8, 4: 10}), "program memory": (PM + 0x3F00, {1: 12, 2: 13, 4: 11}),
         "a lock value": (0x1F050, {1: 5}), "a buffer descriptor": (0x1D120, {1: 5, 2: 6, 4: 8})}


def _rate_program(address: int, words: int) -> bytes:
    """The same packet 96 times, back to back: the cycle counter after 32 and after 96."""
    packet_words = [stream_header(0), odd(address | (words - 1) << 20), *[0x01010101 * (i + 1) for i in range(words)]]
    ms = lambda reg, last: b(I("MOV_tlast" if last else "MOV_st_mMStream_tlast_imm", src=reg))
    one = [ms(f"r{i}", i + 1 == len(packet_words)) for i in range(len(packet_words))]
    cntr = lambda d: b(I(COUNTER, dst=d))
    c = Code(0)
    c.add(movxm("lc", 0), movxm("le", 0xFFFFF), movxm("ls", 0), movxm("p1", DM), *[movxm(f"r{i}", w) for i, w in enumerate(packet_words)], *[NOP] * 8)
    c.add(cntr("l5"), *one * 32, cntr("l6"), *one * 64, cntr("l7"), *[NOP] * 400)
    c.add(*[b(I("ST_dms_sts_pstm_nrm_imm", src=f"r{reg}", ptr="p1", imm=4)) for reg in (10, 12, 14)], *[NOP] * 8, b(I("DONE")))
    c.at((c.pc + 15) & ~15)
    c.add(b(I("J_lng", i=c.pc)), *[NOP] * 5)
    return c.build()


@part
def rate(r: Report) -> None:
    """Packets in a row take 5, 6, 8 cycles to registers, 7, 8, 10 to data memory, 12, 13, 11 to program memory with 1, 2, 4 words."""
    jobs = [(name, address, words, cycles) for name, (address, table) in RATES.items() for words, cycles in table.items()]
    with Rig() as rig:
        out = rig.run([_rate_program(a, n) for _, a, n, _ in jobs], np.zeros((len(jobs), 64), np.uint8), out_len=64, setup=LOOP, after=UNDO).view(np.uint32)
    steady = (out[:, 2].astype(np.int64) - out[:, 1]) / 64
    r.arrays("cycles of a packet once the queue is full", steady, np.array([c for *_, c in jobs], float), lambda k: f"{jobs[k][0]}, {jobs[k][2]} words")
    program = {words: cycles for (name, _, words, _), cycles in zip(jobs, steady, strict=True) if name == "program memory"}
    best = max(4 * words / cycles for words, cycles in program.items())
    r.equal("the best rate of code into program memory, 1.45 bytes a cycle", round(float(best), 2), 1.45)
