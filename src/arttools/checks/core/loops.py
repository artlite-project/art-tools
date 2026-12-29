"""Programs of jumps and zero-overhead loops: random ones against the sequencing rules (``sim.control_flow``), and the loop's own corner cases.

The fetch unit reads program memory in windows of 16 bytes and, at the window of ``le``, goes back to ``ls`` and counts ``lc`` down. So the loop is not
"the program counter reaches le": what is fetched counts, also if it never runs, and a write of lc, ls or le has to come before the fetch of that window.

A program leaves a trace: a bundle stores a register that holds its number (``checks.code``), so the trace is the list of the bundles that ran."""

from __future__ import annotations

import functools
import operator
from collections import Counter

import numpy as np

from ... import isa
from ...isa import I
from ...npu.rig import CORE_LOCK, DM, Rig, Writes
from ...sim.control_flow import AGU_FILES, CONDITIONAL, REGISTER_JUMPS, TAKEN_JUMPS, Sequencer, agu_bus, fetch_next, jnzd, jump_taken
from ..code import BODY, COUNTER, EXIT, IDS, NOP, Code, b, mark, movxm, program, run_traced
from ..report import Report, part
from ..work import spread

FILL = I("MOV_alu_mv_mv_mv_scl", dst="r9", src="r9")  # a bundle of a chosen size that changes nothing


def filler(size: int) -> bytes:
    return NOP if size == 2 else isa.bundle([FILL], 8 * size)


def leave(c: Code) -> None:
    """A jump to the epilogue."""
    c.add(b(I("J_lng", i=EXIT)), *[NOP] * 5)


def compare(r: Report, what: str, names: list[str], got: list, want: list) -> bool:
    """Results of many cases that have names."""
    bad = [f"{n}: NPU {g}, expected {w}" for n, g, w in zip(names, got, want, strict=True) if g != w]
    return r.count(what, len(names), len(bad), bad)


def traced(programs: list[bytes], *, cycles: int = 1 << 12, setup: Writes | None = None) -> list[dict]:
    """``run_traced`` in one Rig, in batches that keep the Rig no longer than needed."""
    out = []
    for at in range(0, len(programs), 320):
        out += run_traced(programs[at:at + 320], cycles=cycles, setup=setup)
    return out


# --- random programs of jumps and loops -----------------------------------------------------------------------------------------------
# A program is a row of blocks of whole 16-byte windows. Its bundles leave a trace; some also jump (in delay slots too), write lc, ls or le, or move lc
# or lr into a traced register. Targets and ls are block starts (sometimes with low bits set), le the last window of a block.

LIMIT = 700  # bundles of a program in the simulator
REGS = ("lc", "ls", "le", "lr")
SIZES = (32, 48, 64, 80, 96, 112, 128)
GENERATED = {"NOP", "NOPA", "NOPB", "NOPM", "NOPS", "NOPV", "NOPX", "NOPXM", "ST_dms_sts_pstm_nrm_imm", "ST_dms_sts_idx_imm", "MOVXM", "MOVX_alu_cg",
             "MOV_alu_mv_mv_mv_cg", "MOV_alu_mv_mv_mv_scl", "ADD_NC_mv_add_ri", "DONE", "MOVA", *TAKEN_JUMPS, *CONDITIONAL}
LOADS = (I("VLDA_dmx_lda_x_idx_imm", dst="x0", ptr="p4", imm=0), I("VLDB_dmx_ldb_x_idx_imm", dst="x1", ptr="p4", imm=0))  # one bank: a stall
WAIT = I("ACQ_mLockId_imm", id=48, s1="r31")  # until the lock is 1: the transaction writes it about 1024 cycles after the start
STALLS = {"VLDA_dmx_lda_x_idx_imm", "VLDB_dmx_ldb_x_idx_imm", "ACQ_mLockId_imm"}
JUMPS = ["J_lng", "J_alumv_or", "JZ", "JNZ", "JL_lng", "JL_alumv_or", "RET", "JNZD"]


def sized(ins: list, rng: np.random.Generator) -> bytes:
    """A bundle of ``ins`` in one of the formats that holds them, the smallest more often."""
    smallest = isa.bundle(ins)
    if rng.random() < 0.5:
        return smallest
    try:
        return isa.bundle(ins, int(rng.choice([s for s in SIZES if s >= 8 * len(smallest)])))
    except ValueError:
        return smallest


def jump_of(rng: np.random.Generator, target: int) -> tuple[list, str]:
    """A jump's instruction and its name; ``target`` for the immediate forms."""
    name = str(rng.choice(JUMPS, p=[.2, .1, .14, .14, .14, .08, .1, .1]))
    cond = str(rng.choice(["r24", "r25", "r27"]))
    ins = {"J_lng": lambda: I(name, i=target), "JL_lng": lambda: I(name, i=target), "J_alumv_or": lambda: I(name, a="p2"),
           "JL_alumv_or": lambda: I(name, a="p3"), "RET": lambda: I(name), "JNZD": lambda: I(name, d0="r26", s0="r26", a="p2"),
           "JZ": lambda: I(name, s0=cond, i=target), "JNZ": lambda: I(name, s0=cond, i=target)}[name]()
    return [ins], name


def generate(rng: np.random.Generator, *, compiled: bool, wild: bool = False, traced: bool = False) -> bytes:
    """A program. ``compiled``: every block's last window is one 16-byte bundle, as compilers emit a loop's end; else any bundles. ``wild``: also
    addresses with bits above the program memory and odd ones, more jumps, movs of address registers beside register jumps, bank conflicts and a long
    wait at a lock. ``traced``: a program for the execution trace: ls and le from immediates only, and eight branches that are not taken in front of the
    end (they push the last word of the trace out)."""
    high = int(rng.integers(1, 64)) << 14 if wild and rng.random() < 0.5 else 0  # one value per program, so that le can match
    up = lambda p: high if high and rng.random() < p else 0
    density = float(rng.choice([0.0, 0.15, 0.3])) if wild else 0.0
    lengths = [int(rng.integers(1, 4)) for _ in range(int(rng.integers(5, 11)))]
    starts = [BODY + 16 * int(sum(lengths[:k])) for k in range(len(lengths) + 1)]
    ends = [BODY + 16 * int(sum(lengths[:k + 1])) - 16 for k in range(len(lengths))]  # the last window of each block

    def target(block: int) -> int:
        later = block + 1 < len(lengths) and rng.random() < 0.75
        k = int(rng.integers(block + 1, len(lengths) + 1)) if later else int(rng.integers(0, len(lengths)))
        low = int(rng.integers(0, 16)) if wild and rng.random() < 0.5 else int(rng.integers(0, 8)) * 2
        return starts[k] + (low if rng.random() < 0.08 else 0) + (up(0.8) if wild else 0)

    def loop_write(reg: str) -> list:
        v = {"lc": int(rng.choice([1, 2, 3, 4, 6])), "ls": starts[int(rng.integers(0, len(lengths)))],
             "le": ends[int(rng.integers(0, len(lengths)))] + (int(rng.integers(1, 16)) if rng.random() < 0.05 else 0)}[reg]
        if reg == "ls" and rng.random() < 0.1:
            v += int(rng.integers(1, 8)) * 2
        if wild and reg == "lc" and rng.random() < 0.1:
            v = int(rng.choice([0, 0x101, 0x10001, 0x80000001, 0xFFFFFFFF, 0x100000]))
            return [I("MOVXM", dst="lc", i=v - (1 << 32) if v >> 31 else v)]
        if wild and reg == "lc" and rng.random() < 0.2:
            return [I("MOVA", dst="lc", i=v)]
        v += up(0.8) if reg != "lc" and wild else 0
        form = rng.random()
        if form < 0.6 or (reg != "lc" and (form < 0.8 or traced)):
            return [I("MOVXM", dst=reg, i=v)]
        if reg == "lc" and form < 0.8:
            return [I("MOVX_alu_cg", dst="lc", i=v)] if form < 0.7 else [I("ADD_NC_mv_add_ri", dst="lc", s0="r28", imm=int(rng.integers(0, 3)))]
        return [I("MOV_alu_mv_mv_mv_scl", dst=reg, src={"lc": "r28", "ls": "r29", "le": "r30"}[reg])]

    loop_le = ends[int(rng.integers(0, len(lengths)))]
    c = Code()
    dense = rng.random()  # how many of a program's bundles are long
    for block, n in enumerate(lengths):
        end = starts[block] + 16 * n
        stop = end - 16 if compiled else end
        while c.pc < end:
            k, roll = int(rng.integers(1, 25)), rng.random()
            tail = compiled and c.pc == stop  # the single bundle of the last window
            if wild and (extra := rng.random()) < density + 0.08:
                k = int(rng.integers(1, 49))
                st = I("ST_dms_sts_pstm_nrm_imm", src=IDS[k - 1], ptr="p0", imm=4)
                if extra < density:
                    ins, name = jump_of(rng, target(block))
                    if name in REGISTER_JUMPS and rng.random() < 0.5:
                        src = str(rng.choice(["p2", "p3", "m1", "m2", "dj1", "dn3", "dc1", "sp", "r5", "lr", "lc"]))
                        ins.append(I("MOV_alu_mv_mv_mv_scl", dst=f"r{int(rng.integers(0, 24))}", src=src))
                    x = sized([st, *ins] if rng.random() < 0.8 or tail else ins, rng)
                elif extra < density + 0.06:
                    x = b(*LOADS, *([st] if rng.random() < 0.5 else []))
                else:
                    x = b(WAIT, st)
            elif roll < 0.10:
                ins, _ = jump_of(rng, target(block))
                st = I("ST_dms_sts_pstm_nrm_imm", src=IDS[k - 1], ptr="p0", imm=4)
                x = sized([st, *ins] if rng.random() < 0.8 or tail else ins, rng)
            elif roll < 0.17:
                x = b(*loop_write(str(rng.choice(["lc", "ls", "le"], p=[.6, .15, .25]))))
            elif roll < 0.24:
                x = b(I("MOV_alu_mv_mv_mv_scl", dst=f"r{int(rng.integers(0, 24))}", src=str(rng.choice(["lc", "lc", "lr", "ls", "le"]))))
            elif roll < 0.27:
                x = b(I("MOV_alu_mv_mv_mv_scl", dst="r27", src="lc"))
            elif roll < 0.30:
                x = b(I("MOV_alu_mv_mv_mv_scl", dst="lr", src="p3"))
            elif roll < 0.30 + 0.5 * dense:
                x = mark(k, size=int(rng.choice([96, 112, 128])))
            elif roll < 0.85:
                x = mark(k, size=int(rng.choice(SIZES[:4])))
            else:
                x = NOP
            if tail:
                if len(x) != 16:
                    x = mark(k, size=128)
                c.add(x)
            elif c.pc + len(x) > stop and c.pc < stop:
                c.add((stop - c.pc) // 2)
            elif c.pc + len(x) > end:
                c.add((end - c.pc) // 2)
            else:
                c.add(x)
    if traced:
        for _ in range(8):
            c.add(b(I("JNZ", s0="r24", i=BODY)), *[NOP] * 5)
    leave(c)
    regs = {"r24": 0, "r25": 1, "r26": int(rng.integers(1, 4)), "r27": int(rng.integers(0, 2)), "r28": int(rng.integers(1, 5)),
            "r29": starts[int(rng.integers(0, len(lengths)))] + up(0.8), "r30": loop_le + up(0.8), "p2": target(0), "p3": target(0), "srCarry": 0}
    if wild:
        regs |= {"r31": 1, "p4": DM + 0x200, "dc1": int(rng.integers(0, 1 << 20)) & ~0x3C00, "sp": int(rng.integers(0, 1 << 14)) & ~31 | high}
    lead = []
    if rng.random() < 0.8:  # most programs start inside a loop's reach
        k = int(rng.integers(0, len(lengths)))
        first = int(rng.integers(0, k + 1))
        both = up(0.8)
        lead = [movxm("ls", starts[first] + both), movxm("le", ends[k] + both), movxm("lc", int(rng.choice([2, 3, 4, 6])))]
    lead += [movxm("lr", target(0))] + [NOP] * 2
    return program(c, regs, lead=lead)


@functools.lru_cache(None)
def _decoded(raw: bytes) -> tuple[str | None, list]:
    (_, fmt, ins), = isa.decode(raw, count=1)
    return fmt, ins


def simulate(code: bytes) -> dict | None:
    """The trace and the last registers of a program on ``control_flow.Sequencer``; None if it does not reach the epilogue in ``LIMIT`` bundles.
    "jumps": how often the body ran each jump, a bank conflict, a lock wait, and a bus of two register files. "path": the addresses of the bundles."""
    seq = Sequencer(code)
    reg: dict[str, int] = {}
    trace: list[int] = []
    path: list[int] = []
    at = 0  # p0, in trace words: a jump back into the preamble sets it to the start again
    jumps: Counter = Counter()
    body = False
    for _ in range(LIMIT + 400):
        try:
            pc, raw = seq.issue()
        except AssertionError:  # no bundle: a return into the middle of one (a fetch starts at a window's start)
            return None
        if pc == EXIT and not seq.jumps:
            break
        path.append(pc)
        fmt, ins = _decoded(raw)
        if fmt is None or None in ins or any(i.name not in GENERATED and i.name not in STALLS for i in ins):
            return None  # (bytes of the middle of a bundle, decoded as something else)
        body |= pc == BODY
        new: dict[str, int] = {}
        value = lambda r: seq.regs[r] if r in REGS else reg.get(r, 0)
        bus = functools.reduce(operator.or_, map(value, agu_bus(ins)), 0)
        jumps["two register files on the bus"] += len(agu_bus(ins)) > 1 and body
        read = lambda r, bus=bus, value=value: bus if r.rstrip("0123456789") in AGU_FILES else value(r)
        for i in ins:
            name = i.name
            if name in STALLS:
                jumps["lock wait" if name.startswith("ACQ") else "bank conflict"] += body
                continue
            if name.startswith("ST_"):
                if body and i.ops["ptr"] == "p0":
                    trace[at:at + 1] = [read(i.ops["src"]) & 0xFFFFFFFF]
                    at += 1
            elif name in ("MOVXM", "MOVX_alu_cg", "MOV_alu_mv_mv_mv_cg", "MOVA"):
                new[i.ops["dst"]] = i.ops["i"] & 0xFFFFFFFF
                at = 0 if i.ops["dst"] == "p0" else at
            elif name == "MOV_alu_mv_mv_mv_scl":
                new[i.ops["dst"]] = read(i.ops["src"])
            elif name == "ADD_NC_mv_add_ri":
                new[i.ops["dst"]] = (read(i.ops["s0"]) + i.ops["imm"]) & 0xFFFFFFFF
            elif name == "JNZD":
                jumps[name] += body
                d0, carry, taken = jnzd(read(i.ops["s0"]))
                new[i.ops["d0"]], new["srCarry"] = d0, carry
                if taken:
                    seq.jump(bus)
            elif name in (*TAKEN_JUMPS, *CONDITIONAL):
                jumps[name] += body
                if jump_taken(name, read(i.ops["s0"]) if "s0" in i.ops else 0):
                    to = i.ops["i"] if "i" in i.ops else value("lr") if name == "RET" else bus
                    seq.jump(to & 0xFFFFF, link=name.startswith("JL"))
        for r, v in new.items():
            if r in REGS:
                seq.write(r, v)
            else:
                reg[r] = v & (0xFFFFF if r.startswith("p") else 0xFFFFFFFF)
        seq.retire()
        if seq.cycle > LIMIT and body:
            return None
    else:
        return None
    for _ in range(16):  # (the epilogue's reads: what is pending lands)
        seq.retire()
        seq.issue()
    return {"trace": trace, **{r: seq.regs[r] for r in REGS}, "carry": reg.get("srCarry", 0), "r": [reg.get(f"r{i}", 0) for i in range(24, 32)],
            "jumps": jumps, "path": path}


def make_programs(job: tuple[int, int, int, bool, bool]) -> list[tuple[bytes, dict]]:
    """(seed, number of the batch, programs, compiled, wild) -> programs that the simulator ends, with its results."""
    seed, k, n, compiled, wild = job
    rng = np.random.default_rng([seed, k, compiled, wild])
    out = []
    while len(out) < n:
        code = generate(rng, compiled=compiled, wild=wild)
        if (want := simulate(code)) is not None:
            out.append((code, want))
    return out


def random_programs(r: Report, *, compiled: bool, wild: bool = False) -> None:
    total = r.pick(3200, 192)
    made = [x for batch in spread(make_programs, [(r.seed, k, total // 32, compiled, wild) for k in range(32)]) for x in batch]
    wait = {}
    got = []
    with Rig() as rig:
        for at in range(0, total, 32):
            chunk = [code for code, _ in made[at:at + 32]]
            if wild:  # (the lock is 0 at the start and 1 after about 1024 cycles: every core waits there)
                wait = {"setup": [(-1, CORE_LOCK, 0)], "late": [(k, CORE_LOCK, 1) for k in range(len(chunk))]}
            got += run_traced(chunk, cycles=1 << 13, empty=0xEEEEEEEE, rig=rig, **wait)
    bad, jumps = [], Counter()
    for k, (g, (_, want)) in enumerate(zip(got, made, strict=True)):
        keys = [x for x in want if x not in ("jumps", "path") and g[x] != want[x]] + ([] if g["done"] else ["done"])
        jumps += want["jumps"]
        if keys:
            x = keys[0]
            bad.append(f"program {k}: {', '.join(keys)} differ; {x}: NPU {g[x] if x != 'trace' else g[x][:40]}, "
                       f"expected {want.get(x, True) if x != 'trace' else want[x][:40]}")
    r.count("programs: trace, lc, ls, le, lr, r24..r31, srCarry", total, len(bad), bad)
    run_ = [*JUMPS, *(["bank conflict", "lock wait", "two register files on the bus"] if wild else [])]
    missing = [x for x in run_ if not jumps[x]]
    r.count("kinds of jumps and stalls that the programs run", len(run_), len(missing), [f"none runs {x}" for x in missing])
    r.note(f"{sum(len(w['trace']) for _, w in made)} traced bundles; executed: {', '.join(f'{k} {n}' for k, n in sorted(jumps.items()) if n)}")


@part
def random_compiled(r: Report) -> None:
    """Random programs of jumps and zero-overhead loops run the bundles that the sequencing rules give, loops that end in one 16-byte bundle as compiled."""
    random_programs(r, compiled=True)


@part
def random_any(r: Report) -> None:
    """Random programs of jumps and loops follow the sequencing rules also when a loop's last window holds several bundles."""
    random_programs(r, compiled=False)


@part
def random_wild(r: Report) -> None:
    """Bank conflicts, a long lock wait, address bits above program memory, odd targets and lc of 0 change nothing in how random jumps and loops run."""
    random_programs(r, compiled=True, wild=True)
    random_programs(r, compiled=False, wild=True)


# --- the corner cases of loops ------------------------------------------------------------------------------------------------------------

LOOP = BODY + 0x100


def one_loop(*, lc: int, ls: int, le: int) -> Code:
    """A jump to LOOP with the loop registers written long before."""
    c = Code()
    c.add(movxm("lc", lc), movxm("ls", ls), movxm("le", le), *[NOP] * 60, b(I("J_lng", i=LOOP)), *[NOP] * 5)
    c.at(LOOP)
    return c


@part
def passes(r: Report) -> None:
    """A loop runs lc passes and leaves lc at 1; lc 0 means 2^32 passes; an le with low bits set does not match the fetches of an aligned loop."""
    w = LOOP
    cases = [(1, w), (2, w), (5, w), (3, w + 2), (0, w)]
    programs = []
    for lc, le in cases:
        c = one_loop(lc=lc, ls=w, le=le)
        c.add(mark(1, size=128), mark(2, size=128))
        leave(c)
        programs.append(program(c))
    out = traced(programs)
    compare(r, "trace and lc behind a loop of one window", [f"lc {lc}, le {le:#x}" for lc, le in cases[:4]], [(o["trace"], o["lc"]) for o in out[:4]],
            [([1] * (lc if le == w else 1) + [2], 1 if le == w else lc) for lc, le in cases[:4]])
    r.equal("lc 0: the loop is still running after 500 passes", (out[4]["done"], len(out[4]["trace"]) > 500), (False, True))


@part
def fetched_passes(r: Report) -> None:
    """A fetch of le's window counts a pass also if the window never runs: a jump out in the first bundle of a loop with lc 3 leaves lc 2 after one pass."""
    c = one_loop(lc=3, ls=LOOP, le=LOOP + 0x30)
    c.add(mark(1, I("J_lng", i=0x700)), *[NOP] * 5)
    c.at(0x700)
    leave(c)
    o = traced([program(c)])[0]
    r.equal("trace and lc", (o["trace"], o["lc"]), ([1], 2))
    at = 0x700
    programs, want = [], []
    for d in range(8):
        c = Code()
        c.add(b(I("J_lng", i=at)), *[NOP] * 5)
        c.at(at)
        leave(c)
        programs.append(program(c, {"ls": at, "le": at + 16 * d, "lc": 10}))
        fc, lc = at, 10
        for _ in range(6):  # (the fetch passes five windows beyond the jump's, along the loop)
            fc, lc, _ = fetch_next(fc, at, at + 16 * d, lc)
        want.append(lc)
    names = [f"a loop of {d + 1} windows" for d in range(8)]
    compare(r, "lc after a jump in the first bundle of a loop, from 10", names, [o["lc"] for o in traced(programs)], want)


@part
def low_bits(r: Report) -> None:
    """An le with low bits set matches the fetches of a stream that started at a target or an ls with the same low bits."""
    at = 0x700
    cases = ((0, 0, 0), (0, 4, 0), (4, 4, 0), (4, 0, 0), (0, 4, 4), (4, 4, 4), (4, 0, 4))
    programs, want = [], []
    for ls, le, start in cases:
        c = Code()
        c.add(b(I("J_lng", i=at + start)), *[NOP] * 5)
        c.at(at)
        c.add(mark(1, size=128), mark(2, size=128))
        leave(c)
        programs.append(program(c, {"ls": at + ls, "le": at + 16 + le, "lc": 3}))
        fc, lc, n = at + start, 3, 1
        for _ in range(8):  # two windows a pass
            fc, lc, _ = fetch_next(fc, at + ls, at + 16 + le, lc)
            fc, lc, again = fetch_next(fc, at + ls, at + 16 + le, lc)
            if not again:
                break
            n += 1
        want.append(([1, 2] * n, lc))
    out = traced(programs)
    compare(r, "trace and lc", [f"ls +{ls}, le +{le}, target +{start}" for ls, le, start in cases], [(o["trace"], o["lc"]) for o in out], want)


WRITE_AT = 0x700  # the loop's window


def writing(reg: str, *, windows: int, short: bool, conflicts: bool) -> bytes:
    """The loop of one window at WRITE_AT with lc 3, but ``reg`` gets its value in a bundle ``windows`` windows before. short: the bundles behind the
    writer are of 2 bytes, else the writer fills its window. conflicts: every bundle between has two loads of one memory bank, a stall each."""
    value = {"lc": 3, "ls": WRITE_AT, "le": WRITE_AT}
    c = Code()
    have = value | {reg: {"lc": 1, "ls": 0, "le": 0xFFFF0}[reg]}
    c.add(movxm("lc", have["lc"]), movxm("ls", have["ls"]), movxm("le", have["le"]), *[NOP] * 40, b(I("J_lng", i=0x500)), *[NOP] * 5)
    c.at(0x500)
    loads = (I("VLDA_dmx_lda_x_idx_imm", dst="x0", ptr="p4", imm=0), I("VLDB_dmx_ldb_x_idx_imm", dst="x1", ptr="p4", imm=0))
    between = b(*loads, size=128) if conflicts else filler(16)
    c.add(*[filler(16)] * ((WRITE_AT - 16 * windows - 0x500) // 16))
    c.add(*([b(I("MOVXM", dst=reg, i=value[reg])), *[NOP] * 5] if short else [isa.bundle([I("MOVXM", dst=reg, i=value[reg])], 128)]))
    c.add(*[between] * (windows - 1))
    c.add(mark(1, size=128), mark(2, size=128))
    leave(c)
    return program(c, {"p4": 0x70200})


@part
def writes_ahead(r: Report) -> None:
    """A write of lc, ls or le holds if the loop's window is 96 bytes past the writer's window, or 80 bytes past it if the next bundle ends in that window."""
    cases = [(reg, windows, short) for reg in ("lc", "ls", "le") for windows, short in ((4, False), (5, False), (6, False), (7, False), (4, True), (5, True))]
    names = [f"{reg} written {16 * w} bytes before, {'short bundles behind it' if short else 'dense code'}" for reg, w, short in cases]
    want = [w >= (5 if short else 6) for _, w, short in cases]
    for conflicts in (False, True):
        out = traced([writing(reg, windows=w, short=short, conflicts=conflicts) for reg, w, short in cases])
        compare(r, f"the loop runs 3 passes{', with bank conflicts between the writer and the loop' if conflicts else ''}", names,
                [o["trace"].count(1) == 3 for o in out], want)


T0, T1 = b(I(COUNTER, dst="l14")), b(I(COUNTER, dst="l15"))


def timed_loop(n: int, sizes: list[int]) -> bytes:
    """The cycle counter, a jump to a loop of bundles of ``sizes`` bits at 0x500 with n passes, 16 NOPs and the counter."""
    start = 0x500
    c = Code(start)
    bundles = [isa.bundle([FILL], s) for s in sizes]
    c.add(*bundles, *[NOP] * 16, T1)
    leave(c)
    pre = Code()
    pre.add(movxm("lc", n), movxm("ls", start), movxm("le", start + sum(len(x) for x in bundles[:-1])), *[NOP] * 40, T0, b(I("J_lng", i=start)), *[NOP] * 5)
    c.chunks.update(pre.chunks)
    return program(c)


@part
def cycles(r: Report) -> None:
    """Zero-overhead loops cost nothing: a loop takes as many cycles as it runs bundles, whatever their lengths."""
    cases: dict[str, tuple[bytes, int]] = {}
    for n in (1, 2, 3, 10, 100):
        cases[f"one bundle of 16 bytes, lc {n}"] = (timed_loop(n, [128]), 6 + n + 16 + 1)
    for n in (10, 100):
        for sizes in ([128, 128, 128], [32, 96, 128], [96, 128, 32, 128], [48, 80, 128]):
            cases[f"bundles of {'+'.join(str(s // 8) for s in sizes)} bytes, lc {n}"] = (timed_loop(n, sizes), 6 + len(sizes) * n + 16 + 1)
    out = traced([p for p, _ in cases.values()], cycles=1 << 14)
    compare(r, "cycles between the two reads of the counter", list(cases), [(o["r"][6] - o["r"][4]) & 0xFFFFFFFF if o["done"] else None for o in out],
            [w for _, w in cases.values()])
