"""Jumps, lock waits and done: where the program goes, what reaches memory around a stall or a halt, and what it costs. (Zero-overhead loops, and random
programs of jumps and loops: ``loops.py``.)

Most parts run programs that leave a trace: a bundle stores a register that holds its number (``checks.code``), so the trace is the list of the bundles
that ran."""

from __future__ import annotations

import functools
import operator
import re

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import AUX, PER_CORE, blank, done, put, randomize
from ...npu.harness import run, snippet_address
from ...npu.links import LOOPBACK
from ...npu.rig import CORE_LOCK, DM, Rig, Writes
from ...sim import machine
from ...sim.control_flow import CONDITIONAL, TAKEN_JUMPS, agu_bus
from ..accesses import accesses
from ..code import BODY, COUNTER, NOP, REGS_AT, Code, b, mark, movxm, program
from ..fuzz import fuzz
from ..report import Report, describe_state, part
from ..sweep import Job, sweep
from ..work import spread
from .loops import FILL, compare, filler, leave, simulate, traced

# --- the corner cases of jumps ----------------------------------------------------------------------------------------------------------

TARGET = 0x600


def forms() -> dict[str, I]:
    return {"j": I("J_lng", i=TARGET), "j p": I("J_alumv_or", a="p2"), "jl": I("JL_lng", i=TARGET), "jl p": I("JL_alumv_or", a="p2"),
            "jz": I("JZ", s0="r25", i=TARGET), "jnz": I("JNZ", s0="r24", i=TARGET), "ret": I("RET"), "jnzd": I("JNZD", d0="r26", s0="r24", a="p2")}


@part
def delay_slots(r: Report) -> None:
    """Every jump has five delay slots of any size: j, jl, jz, jnz, jnzd and ret, with an immediate and with a register target."""
    programs = []
    for name, ins in forms().items():
        c = Code()
        lr = [b(I("MOV_alu_mv_mv_mv_scl", dst="lr", src="p2")), NOP] if name == "ret" else []
        c.add(*lr, mark(1, ins), mark(2, size=128), mark(3), mark(4, size=80), mark(5), mark(6, size=96), mark(7), mark(8))
        c.at(TARGET)
        c.add(mark(20))
        leave(c)
        programs.append(program(c, {"p2": TARGET, "r24": 1, "r25": 0}))
    out = traced(programs)
    compare(r, "traces: the jump's bundle, five more, the target", list(forms()), [o["trace"] for o in out], [[1, 2, 3, 4, 5, 6, 20]] * len(programs))


@part
def conditions(r: Report) -> None:
    """jz and jnz test all 32 bits of their register; jnzd jumps if it is not 0, writes it minus 1 and sets srCarry as that subtraction does."""
    values = [0, 1, 2, 0x100, 0x10000, 0x100000, 0x80000000, 0xFFFFFFFF]
    programs = []
    for v in values:
        for ins in (I("JNZ", s0="r24", i=TARGET), I("JZ", s0="r24", i=TARGET), I("JNZD", d0="r25", s0="r24", a="p2")):
            c = Code()
            c.add(mark(1, ins), *[NOP] * 5, mark(2))
            leave(c)
            c.at(TARGET)
            c.add(mark(3))
            leave(c)
            programs.append(program(c, {"p2": TARGET, "r24": v - (1 << 32) if v >> 31 else v, "srCarry": 0}))
    out = traced(programs)
    names = [f"{v:#x}" for v in values]
    compare(r, "jnz jumps", names, [3 in out[3 * k]["trace"] for k in range(len(values))], [v != 0 for v in values])
    compare(r, "jz jumps", names, [3 in out[3 * k + 1]["trace"] for k in range(len(values))], [v == 0 for v in values])
    compare(r, "jnzd: jumps, d0, srCarry", names, [(3 in o["trace"], o["r"][1], o["carry"]) for o in out[2::3]],
            [(v != 0, (v - 1) & 0xFFFFFFFF, int(v != 0)) for v in values])


@part
def targets(r: Report) -> None:
    """A jump's target is not rounded: the fetch takes the 16-byte window (bits 4 to 13), the program counter all 20 bits, and the bytes before it run."""
    cases = [0x800, 0x801, 0x80A, 0x4800, 0x8800, 0x80800, 0xFC800]
    programs = []
    for t in cases:
        c = Code()
        c.add(b(I("JL_lng", i=t)), *[NOP] * 5)
        leave(c)
        c.at(0x800)
        c.add(mark(1), b(I("JL_lng", i=0x900)), *[NOP] * 5)
        c.at(0x900)
        c.add(mark(2))
        leave(c)
        programs.append(program(c))
    out = traced(programs)
    size = len(mark(1)) + len(b(I("JL_lng", i=0x900))) + 10  # (the lr of the jl in the target: its program counter carries the target's bits)
    compare(r, "the bundle before the target runs, and lr is off by the target's low and high bits", [f"target {t:#x}" for t in cases],
            [(o["trace"], o["lr"]) for o in out], [([1, 2], (t + size) & 0xFFFFF) for t in cases])


@part
def nested(r: Report) -> None:
    """A jump in delay slot k of another takes effect five bundles after itself: k bundles of the first target run, then the second target."""
    programs = []
    for k in range(1, 6):
        c = Code()
        slots = [mark(2 + n) for n in range(5)]
        slots[k - 1] = mark(2 + k - 1, I("J_lng", i=0x700))
        c.add(mark(1, I("J_lng", i=0x600)), *slots)
        c.at(0x600)
        c.add(*[mark(10 + n) for n in range(8)])
        c.at(0x700)
        c.add(mark(20))
        leave(c)
        programs.append(program(c))
    out = traced(programs)
    want = [[1, 2, 3, 4, 5, 6, *range(10, 10 + k), 20] for k in range(1, 6)]
    compare(r, "traces", [f"a jump in delay slot {k}" for k in range(1, 6)], [o["trace"] for o in out], want)


@part
def jl_in_delay_slot(r: Report) -> None:
    """A jl in delay slot 1 or 2 of a taken jump writes a wrong lr, in slots 3 to 5 the address after its own fifth delay slot."""
    programs, natural = [], []
    for k in range(1, 6):
        c = Code()
        slots = [mark(2 + n, size=128) for n in range(5)]
        slots[k - 1] = b(I("JL_lng", i=0x700), size=128)
        c.add(mark(1, I("J_lng", i=0x600), size=128), *slots)
        c.at(0x600)
        c.add(*[mark(10 + n, size=128) for n in range(8)])
        c.at(0x700)
        c.add(mark(20))
        leave(c)
        programs.append(program(c))
        natural.append(0x600 + 16 * k)  # (the jl's fifth delay slot is the k-th bundle of the first target)
    out = traced(programs)
    names = [f"jl in slot {k}" for k in range(1, 6)]
    compare(r, "lr as the sequencing rules give it", names, [o["lr"] for o in out], [(simulate(p) or {}).get("lr") for p in programs])
    compare(r, "lr is the address after the jl's delay slots", names, [o["lr"] == a for o, a in zip(out, natural, strict=True)], [k >= 3 for k in range(1, 6)])
    compare(r, "traces", names, [o["trace"] for o in out], [(simulate(p) or {}).get("trace") for p in programs])


@part
def link(r: Report) -> None:
    """A jl's lr is the address after its fifth delay slot: slots 1 to 3 read the old value, 4 and 5 the new; a write of lr in slot 1 or 2 is lost."""
    programs = []
    old = b(I("MOVXM", dst="lr", i=0x1230))
    for k in range(1, 6):
        c = Code()
        slots = [mark(2 + n) for n in range(5)]
        slots[k - 1] = b(I("MOV_alu_mv_mv_mv_scl", dst="r24", src="lr"))
        c.add(old, NOP, b(I("JL_lng", i=0x600)), *slots)
        c.at(0x600)
        leave(c)
        programs.append(program(c))
        c = Code()
        slots = [mark(2 + n) for n in range(5)]
        slots[k - 1] = b(I("MOVXM", dst="lr", i=0x4560))
        c.add(b(I("JL_lng", i=0x600)), *slots)
        c.at(0x600)
        leave(c)
        programs.append(program(c))
    out = traced(programs)
    reads, writes = out[0::2], out[1::2]
    names = [f"delay slot {k}" for k in range(1, 6)]
    compare(r, "a read of lr", names, [o["r"][0] for o in reads], [0x1230 if k <= 3 else reads[k - 1]["lr"] for k in range(1, 6)])
    compare(r, "a write of lr stays", names, [o["lr"] == 0x4560 for o in writes], [k >= 3 for k in range(1, 6)])
    after = len(b(I("JL_lng", i=0x600)))
    first = BODY + len(old) + len(NOP) + after + sum(len(mark(2 + n)) for n in range(5))
    r.equal("lr after a jl whose slot 5 has ended", reads[4]["lr"], first - len(mark(6)) + len(b(I("MOV_alu_mv_mv_mv_scl", dst="r24", src="lr"))))


@part
def producers(r: Report) -> None:
    """A jump sees a condition, pointer or lr written d bundles before it when d reaches the writer's latency: 1 for a mov, 4 for mov.d3, 7 for a load."""
    old, new = 0x700, 0x800
    load = lambda reg, at: I("LDA_dms_lda_idx_imm", dst=reg, ptr="p4", imm=at)
    writers = [("r24", I("MOV_alu_mv_mv_mv_scl", dst="r24", src="r27"), 1), ("r24", I("MOVX_alu_cg", dst="r24", i=0), 1), ("r24", I("MOVA", dst="r24", i=0), 1),
               ("r24", I("MOVXM", dst="r24", i=0), 1), ("r24", load("r24", 0), 7), ("r24", I("MOV_d3", dst="r24", src="r27"), 4),
               ("p2", I("MOV_alu_mv_mv_mv_scl", dst="p2", src="r29"), 1), ("p2", I("MOVXM", dst="p2", i=new), 1), ("p2", load("p2", 4), 7),
               ("p2", I("LDA_dms_lda_pstm_nrm", dst="r31", ptr="p2", mod="m1"), 1), ("p2", I("ST_dms_sts_pstm_nrm", src="r31", ptr="p2", mod="m1"), 1),
               ("lr", I("MOV_alu_mv_mv_mv_scl", dst="lr", src="r29"), 1), ("lr", I("MOVXM", dst="lr", i=new), 1), ("lr", load("lr", 4), 7)]
    readers = {"r24": [(I("JZ", s0="r24", i=new), 2), (I("JNZ", s0="r24", i=old), 3), (I("JNZD", d0="r26", s0="r24", a="p3"), 3)],
               "p2": [(I("J_alumv_or", a="p2"), 2), (I("JL_alumv_or", a="p2"), 2), (I("JNZD", d0="r26", s0="r28", a="p2"), 2)], "lr": [(I("RET"), 2)]}
    programs, names, want = [], [], []
    for reg, writer, first in writers:
        for jump, seen in readers[reg]:
            for d in range(1, 9):
                c = Code()
                c.add(b(writer), *[NOP] * (d - 1), b(jump), *[NOP] * 5, mark(3))
                leave(c)
                for at, k in ((old, 1), (new, 2)):
                    c.at(at)
                    c.add(mark(k))
                    leave(c)
                lead = [b(I("ST_dms_sts_idx_imm", src=src, ptr="p4", imm=at)) for src, at in (("r27", 0), ("r29", 4))] + [NOP] * 8
                regs = {"r24": 1, "r27": 0, "r28": 1, "r29": new, "p2": old, "p3": old, "lr": old, "p4": DM + 0x200, "m1": new - old}
                programs.append(program(c, regs, lead=lead))
                names.append(f"{isa.text(writer)}, {isa.text(jump)} {d} bundles later")
                want.append((seen, d >= first))
    out = traced(programs, cycles=1 << 10)
    compare(r, "the jump sees the new value", names, [o["trace"] == [seen] for o, (seen, _) in zip(out, want, strict=True)], [w for _, w in want])


@part
def program_memory_end(r: Report) -> None:
    """Straight code runs on from the last window of the 16 KB program memory to the first; the program counter goes on to 0x4000."""
    programs = []
    for size in (16, 12, 10):  # (12 and 10: the second bundle straddles the end)
        c = Code(0)
        c.add(b(I("JL_lng", i=BODY)), *[NOP] * 5)
        c.at(BODY)
        c.add(movxm("p5", DM + 0x100), b(I("MOV_alu_mv_mv_mv_scl", dst="r5", src="lr")), NOP, b(I("ST_dms_sts_idx_imm", src="r5", ptr="p5", imm=0)))
        c.add(b(I("J_lng", i=0x3FE0)), *[NOP] * 5)
        c.at(0x3FE0)
        c.add(filler(size), filler(size))
        programs.append((c.build() + bytes(0x4000))[:0x4000])
    with Rig() as rig:
        out = rig.run(programs, np.zeros((3, 0x200), np.uint8), out_len=0x200, cycles=1 << 10).view(np.uint32)
    compare(r, "lr of the jl at address 0, run a second time from 0x4000", [f"bundles of {s} bytes at the end" for s in (16, 12, 10)],
            [hex(int(x)) for x in out[:, 0x40]], [hex(0x4000 + len(b(I("JL_lng", i=BODY))) + 10)] * 3)


# --- the read bus of the address registers ------------------------------------------------------------------------------------------------
# Each register holds the same program address with other bits above it, which the jump's program counter, the mov's result and the stored word show.

AT_BUS = 0x700
MARKS = {"p2": 1, "p3": 2, "p4": 4, "m2": 8, "dj2": 8, "dn2": 8, "dc2": 8, "sp": 8, "m4": 16, "dj4": 16, "dn4": 16, "dc4": 16, "r5": 32, "r6": 32}
VALUE = {reg: AT_BUS | v << 14 for reg, v in MARKS.items()}


def bus_program(ins: list[I], jumps: bool, *, lead: list[bytes], tail: list[bytes]) -> bytes:
    """The bundle ``ins`` (a jump follows if it has none), at AT_BUS a jl whose lr shows the program counter, then ``tail``."""
    c = Code()
    c.add(b(*ins), *[NOP] * 5)
    if not jumps:
        c.add(b(I("J_lng", i=AT_BUS)), *[NOP] * 5)
    c.at(AT_BUS)
    c.add(b(I("JL_lng", i=0x800)), *[NOP] * 5)
    c.at(0x800)
    c.add(*tail)
    leave(c)
    return program(c, lead=lead)


def bus_of(ins: list[I]) -> int:
    return functools.reduce(operator.or_, (VALUE[reg] for reg in agu_bus(ins)), 0)


@part
def address_bus(r: Report) -> None:
    """A register jump, a mov and a store of p, m, dn, dj, dc or sp registers in one bundle all get one value: the OR of one register of each file."""
    cases = []
    for jump in (I("J_alumv_or", a="p2"), I("JL_alumv_or", a="p2"), I("JNZD", d0="r26", s0="r27", a="p2"), None):
        for move in ("MOV_alu_mv_mv_mv_scl", "MOV_d1", "MOV_d6"):
            for src in (None, "p3", "p2", "m2", "dj2", "dn2", "dc2", "sp", "r5"):
                for data in (None, "p4", "m4", "dj4", "dn4", "dc4", "m2", "r6"):
                    ins = [jump] if jump else []
                    ins += [I(move, dst="r31", src=src)] if src else []
                    ins += [I("ST_dms_sts_idx_imm", src=data, ptr="p5", imm=0)] if data else []
                    cases.append((ins, jump, src, data))
    cases = cases[::r.pick(1, 7)]
    lead = [movxm(reg, v) for reg, v in VALUE.items()] + [movxm("p5", DM + 0x200), movxm("r27", 1), movxm("r31", 0), NOP, NOP]
    tail = [b(I("LDA_dms_lda_idx_imm", dst="r30", ptr="p5", imm=0)), *[NOP] * 8]
    out = traced([bus_program(ins, bool(jump), lead=lead, tail=tail) for ins, jump, _, _ in cases], cycles=1 << 10)
    got, want = [], []
    for (ins, jump, src, data), o in zip(cases, out, strict=True):
        bus = bus_of(ins)
        w, g = [(bus if jump else AT_BUS) + len(b(I("JL_lng", i=0x800))) + 10], [o["lr"]]
        for reg, at in ((src, 7), (data, 6)):
            if reg:
                w.append(VALUE[reg] if reg[0] == "r" else bus)
                g.append(o["r"][at])
        got.append([hex(x) for x in g])
        want.append([hex(x) for x in w])
    names = ["; ".join(isa.text(i) for i in ins) or "no instruction" for ins, *_ in cases]
    compare(r, "the jump's target, the mov's result, the stored word (a store's pointer stays its own)", names, got, want)


@part
def address_bus_st_slot(r: Report) -> None:
    """A stream write of an address register takes the bus's value too; movs and the address of mov.cph are not on that bus."""
    readers = {"movs": lambda reg: I("MOVS", dst="p6", src=reg), "mov.cph": lambda reg: I("MOV_CPH_tlast", addr=reg, nw=0, op=0, id="r27"),
               **{n: lambda reg, n=n: I(n, src=reg) for n in ("MOV_tlast", "MOV_nb_tlast")},
               **{n: lambda reg, n=n: I(n, src=reg, dst="r28") for n in ("MOV_st_mMStream_tlast_reg", "MOV_nb_st_mMStream_tlast_reg")}}
    cases = []
    for what, make in readers.items():
        for jump in (I("J_alumv_or", a="p2"), None):
            for src in (None, "p3", "p2", "m2", "dj2", "dn2", "dc2", "r5"):
                for data in ("m4", "m2") if what == "mov.cph" else ("p4", "m4", "dj4", "dn4", "dc4", "m2", "p2", "r5"):
                    ins = ([jump] if jump else []) + ([I("MOV_alu_mv_mv_mv_scl", dst="r31", src=src)] if src else []) + [make(data)]
                    cases.append((ins, jump, src, data, what))
    cases = cases[::r.pick(1, 7)]
    lead = [movxm(reg, v) for reg, v in VALUE.items()] + [movxm(reg, v) for reg, v in (("r27", 0), ("r28", 1), ("r31", 0))] + [NOP, NOP]
    programs = []
    for ins, jump, _, _, what in cases:
        back = b(I("MOV_alu_mv_mv_mv_scl", dst="r30", src="p6") if what == "movs" else I("MOV_nb_lda", dst="r30"))
        programs.append(bus_program(ins, bool(jump), lead=lead, tail=[*[NOP] * 20, back, *[NOP] * 8]))
    out = traced(programs, cycles=1 << 10, setup=LOOPBACK)
    traced([programs[0]] * 32, cycles=1 << 10, setup=[(c, a, 0) for c, a, _ in LOOPBACK])
    got, want = [], []
    for (ins, jump, src, data, what), o in zip(cases, out, strict=True):
        bus = bus_of(ins)
        want.append([hex((bus if jump else AT_BUS) + len(b(I("JL_lng", i=0x800))) + 10), hex(0 if src is None else VALUE[src] if src[0] == "r" else bus),
                     hex(VALUE[data] if data[0] == "r" or what in ("movs", "mov.cph") else bus)])
        got.append([hex(o["lr"]), hex(o["r"][7]), hex(o["r"][6] & (0xFFFFF if what == "mov.cph" else 0xFFFFFFFF))])
    names = ["; ".join(isa.text(i) for i in ins) for ins, *_ in cases]
    compare(r, "the jump's target, the mov's result, what movs, mov.cph or the stream write got", names, got, want)


# --- jumps and lock instructions on whole states ------------------------------------------------------------------------------------------

LENGTH = 48  # bytes of a snippet


def state_snippet(name: str, k: int, rng: np.random.Generator) -> tuple[bytes, I, dict[str, int]]:
    """The code for place k, its instruction, and the registers it needs; "end": the address after its delay slots."""
    at = snippet_address(LENGTH, k)
    lead = -at % 16
    target = at + lead + 32  # (the jump's bundle and its five slots fill two windows)
    r = [f"r{x}" for x in rng.permutation(32)[:2]]
    p = f"p{rng.integers(0, 8)}"
    ops: dict[str, str | int] = {}
    regs: dict[str, int] = {}
    for o in isa.INS[name]["operands"]:
        if o["name"] == "i":
            ops["i"] = target
        elif o["name"] == "a":
            ops["a"], regs[p] = p, target
        elif o["name"] == "id":
            ops["id"] = 48 + int(rng.integers(0, 16))
            if o["class"] == "eR":
                regs[r[1]], ops["id"] = 48 + int(rng.integers(0, 16)) | int(rng.integers(0, 1 << 20)) << 6, r[1]
        elif o["name"] == "s2":
            ops["s2"] = "r26"
        else:
            ops[o["name"]] = r[0] if o["name"] != "d0" else str(rng.choice([r[0], r[1]]))
    if name == "RET":
        regs["lr"] = target
    ins = I(name, **ops)
    size = len(isa.bundle([ins]))
    nop = isa.program([1], pad=False)
    body = nop * (lead // 2) + isa.bundle([ins]) + nop * 4
    return body + nop * ((LENGTH - len(body)) // 2), ins, regs | {"end": at + lead + size + 10}


def state_tests(job: tuple[str, np.ndarray, int]) -> tuple[np.ndarray, list[bytes], np.ndarray]:
    """(name, states, seed) -> the states with the registers that each test's instruction needs, the tests' code, the states that have to come out."""
    name, block, seed = job
    rng = np.random.default_rng([seed, *name.encode()])
    code, want = [], []
    for t in range(len(block)):
        raw, ins, regs = state_snippet(name, t % PER_CORE, rng)
        s = block[t:t + 1]
        end = regs.pop("end")
        for reg, v in regs.items():
            put(s, reg, v)
        if "s1" in ins.ops:  # a lock: an acquire of value 0 or a release of 0, neither changes the lock, which starts at 0
            if ins.ops["s1"] != ins.ops.get("id"):
                put(s, str(ins.ops["s1"]), int(rng.integers(0, 1 << 25)) << 7)
        elif "s0" in ins.ops and rng.random() < 0.5:
            put(s, str(ins.ops["s0"]), int(rng.choice([0, 1, 0x80000000])))
        m = machine.Machine(s)
        machine.OPS[name](m, machine.Ins(ins))
        if name.startswith("JL"):
            m["lr"] = end
        code.append(raw)
        want.append(m.s)
    return block, code, np.concatenate(want)


@part
def states(r: Report) -> None:
    """Jumps and lock instructions change nothing on whole random core states but their results: lr (jl), d0 and srCarry (jnzd); acq writes no flag."""
    machine.load_all()
    names = [*TAKEN_JUMPS, *CONDITIONAL, *sorted(n for n in machine.OPS if n.startswith(("ACQ_", "REL_")))]
    tests = r.pick(512, 32)
    with Rig() as rig:  # (as the registers store them: a register keeps fewer bits than its word of the state)
        stored = run(rig, isa.program([1], pad=False) * (LENGTH // 2), randomize(blank(tests * len(names)), r.rng("states"), control=True))
    made = list(spread(state_tests, [(name, stored[n * tests:(n + 1) * tests], r.seed) for n, name in enumerate(names)]))
    with Rig() as rig:
        locks = [(-1, CORE_LOCK + 16 * k, 0) for k in range(16)]
        out = run(rig, [c for _, code, _ in made for c in code], np.concatenate([s for s, _, _ in made]), setup=locks)
    for k, (name, (before, _, want)) in enumerate(zip(names, made, strict=True)):
        o = out[k * tests:(k + 1) * tests]
        want[:, AUX:AUX + 64] = o[:, AUX:AUX + 64]
        wrong = np.flatnonzero((want != o).any(1) | ~done(o))
        r.count(name, tests, len(wrong), [describe_state(name, before[i], o[i], want[i]) for i in wrong[:2]])


# --- what jumps, locks and events cost ------------------------------------------------------------------------------------------------------

T0, T1 = b(I(COUNTER, dst="l14")), b(I(COUNTER, dst="l15"))


def timed(*middle: bytes, r26: int = 1) -> bytes:
    """The cycle counter before and after ``middle``; acquires take nothing from the lock 0 they ask (r24 = 0 waits for the value 0) or one of 40."""
    c = Code()
    c.add(movxm("r24", 0), movxm("r25", -1), movxm("r26", r26), *[NOP] * 8, T0, *middle, T1)
    leave(c)
    return program(c)


def cycles(r: Report, what: str, names: list[str], programs: list[bytes], want: list[int], *, setup: Writes | None = None) -> None:
    """Cycles from the first read of the counter to the second (r28 and r30 hold the two)."""
    out = traced(programs, cycles=1 << 14, setup=setup)
    compare(r, what, names, [(o["r"][6] - o["r"][4]) & 0xFFFFFFFF if o["done"] else None for o in out], want)


def timed_jump(kind: str, *, at: int, first: int = 0, slot: int = 0) -> bytes:
    """T0, a jump of ``kind`` to window 0x500 + at with 5 delay slots of ``slot`` bits (0: 2 bytes), at the target a first bundle of ``first`` bits
    (0: T1 itself)."""
    target = 0x500 + at
    c = Code()
    ins = {"j": I("J_lng", i=target), "j p": I("J_alumv_or", a="p2"), "jz": I("JZ", s0="r25", i=target), "jnz": I("JNZ", s0="r27", i=target), "ret": I("RET"),
           "jl": I("JL_lng", i=target), "jl p": I("JL_alumv_or", a="p2"), "jnzd": I("JNZD", d0="r27", s0="r27", a="p2")}[kind]
    lead = [b(I("MOV_alu_mv_mv_mv_scl", dst="lr", src="p2")), *[NOP] * 8] if kind == "ret" else []
    delay = isa.bundle([FILL], slot) if slot else NOP
    c.add(*lead, T0, b(ins), *[delay] * 5)
    c.at(target)
    if first:
        c.add(isa.bundle([FILL], first))
    c.add(T1)
    leave(c)
    return program(c, {"p2": target, "r25": 0, "r27": 1, "m1": 1})


@part
def cycles_of_jumps(r: Report) -> None:
    """A jump, taken or not, costs its bundle and five delay slots and nothing more; a target inside a window also costs the NOPs before it."""
    cases: dict[str, tuple[bytes, int]] = {"nothing": (timed(), 1), "6 NOPs": (timed(*[NOP] * 6), 7)}
    for kind in ("j", "j p", "jz", "jnz", "ret", "jl", "jl p", "jnzd"):
        cases[f"{kind} taken, target at a window's start"] = (timed_jump(kind, at=0), 7)
    for slot in (48, 128):
        cases[f"j, delay slots of {slot // 8} bytes"] = (timed_jump("j", at=0, slot=slot), 7)
    for at, first in ((2, 0), (10, 0), (14, 0), (8, 64), (8, 80), (14, 32), (2, 128), (12, 48), (6, 80)):
        what = f"j, target at +{at}, first bundle {f'of {first // 8} bytes' if first else 'the read of the counter'}"
        cases[what] = (timed_jump("j", at=at, first=first), 7 + bool(first) + at // 2)
    for kind, ins in (("jz", I("JZ", s0="r27", i=0x500)), ("jnz", I("JNZ", s0="r25", i=0x500)), ("jnzd", I("JNZD", d0="r25", s0="r25", a="p2"))):
        c = Code()
        c.add(T0, b(ins), *[NOP] * 5, T1)
        leave(c)
        cases[f"{kind} not taken"] = (program(c, {"p2": 0x500, "r25": 0, "r27": 1}), 7)
    cycles(r, "cycles", list(cases), [p for p, _ in cases.values()], [w for _, w in cases.values()])


@part
def cycles_of_lock_instructions(r: Report) -> None:
    """A lock instruction costs one cycle, also if the lock is free: the core stalls between the third and the fourth bundle after it; events cost nothing."""
    acq = I("ACQ_mLockId_imm", id=48, s1="r25")
    rel = I("REL_mLockId_imm", id=48, s1="r26")
    equal = I("ACQ_mLockId_imm", id=49, s1="r24")
    other = I("REL_mLockId_imm", id=50, s1="r26")
    off = I("ACQ_COND_mLockId_imm", id=48, s1="r25", s2="r26")
    gap = [None] * 3  # (closer lock instructions on the same locks disturb each other)
    cases: dict[str, tuple[bytes, int]] = {}
    # the stall cycles that lie before the second read with 2, 3 and 12 NOPs behind the last lock instruction
    for name, middle, stalls in (("acq", [acq], (0, 1, 1)), ("rel", [rel], (0, 1, 1)), ("acq of the value 0", [equal], (0, 1, 1)),
                                 ("acq.cond that is off", [off], (0, 0, 0)), ("rel, then acq of another lock", [other, acq], (1, 1, 1)),
                                 ("acq, 3 NOPs, rel", [acq, *gap, rel], (1, 2, 2)),
                                 ("acq, 3 NOPs, rel, 3 NOPs, 4 times", [acq, *gap, rel, *gap] * 4, (8, 8, 8))):
        for after, waited in zip((2, 3, 12), stalls, strict=True):
            code = [b(i) if i else NOP for i in middle] + [NOP] * after
            cases[f"{name}, {after} NOPs"] = (timed(*code, r26=int("off" not in name)), len(code) + 1 + waited)
    for name in ("EVENT_event0", "EVENT_event1", "EVENT_ERROR", "EVENT_WARNING"):
        cases[f"4 of {isa.text(I(name))}"] = (timed(*[b(I(name))] * 4), 5)
    cycles(r, "cycles", list(cases), [p for p, _ in cases.values()], [w for _, w in cases.values()], setup=[(-1, CORE_LOCK, 40), (-1, CORE_LOCK + 16, 0)])


# --- where a core stops at a lock --------------------------------------------------------------------------------------------------------

X, OUT = 0x200, 0x300  # the word that the program and the host write; what the program read
OLD, MINE, NEW = 0x11111111, 5, 0x22222222
ACQ = I("ACQ_mLockId_imm", id=48, s1="r25")


def finish(code: list[bytes]) -> bytes:
    """The code and an endless loop."""
    body = b"".join(code)
    body += NOP * (-len(body) % 16 // 2)
    body += b(I("J_lng", i=len(body))) + NOP * 5
    return body + bytes(-len(body) % 16)


def around_acq(access: I, d: int, *, store: bool) -> bytes:
    """``access`` issued d bundles before the acq (0: in the acq's bundle; -k: k bundles after it), then a store of what a load got to OUT."""
    code = [movxm("p2", DM + X), movxm("p3", DM + OUT), movxm("r25", -1), movxm("r27", MINE), movxm("r24", 0), NOP * 8]
    if d > 0:
        code += [b(access), NOP * (d - 1), b(ACQ)]
    elif d == 0:
        code += [b(access, ACQ)]
    else:
        code += [b(ACQ), NOP * (-d - 1), b(access)]
    back = I("VST_dmx_sts_x_idx_imm", src="x0", ptr="p3", imm=0) if "x0" in isa.text(access) else I("ST_dms_sts_idx_imm", src="r24", ptr="p3", imm=0)
    code += [NOP * 12] + ([] if store else [b(back)]) + [NOP * 8, b(I("DONE"))]
    return finish(code)


@part
def where_a_wait_stops(r: Report) -> None:
    """A wait at acq stops the core at the fourth bundle after it: what loads and stores in the three bundles between do happens before it has the lock."""
    cases = {"lda": I("LDA_dms_lda_idx_imm", dst="r24", ptr="p2", imm=0), "lda.u8": I("LDA_u8_idx_imm", dst="r24", ptr="p2", imm=0),
             "vlda": I("VLDA_dmx_lda_x_idx_imm", dst="x0", ptr="p2", imm=0),
             "st": I("ST_dms_sts_idx_imm", src="r27", ptr="p2", imm=0), "st.s8": I("ST_s8_idx_imm", src="r27", ptr="p2", imm=0)}
    jobs = [(name, d) for name, ins in cases.items() for d in range(-10, 12) if d or ins.slot != ACQ.slot]
    programs = [around_acq(cases[name], d, store=name.startswith("st")) for name, d in jobs]
    data = np.zeros((32, 0x400), np.uint8)
    data[:, X:X + 4] = np.array([OLD], np.uint32).view(np.uint8)
    out = []
    with Rig() as rig:
        for at in range(0, len(programs), 32):  # (the host writes NEW and releases the lock while the cores wait)
            chunk = programs[at:at + 32]
            late = [(k, X, NEW) for k in range(len(chunk))] + [(k, CORE_LOCK, 1) for k in range(len(chunk))]
            o = rig.run(chunk, data[:len(chunk)], out_len=0x400, setup=[(-1, CORE_LOCK, 0)], late=late).view(np.uint32)
            out += [(int(row[X // 4]), int(row[OUT // 4])) for row in o]
    want = {"lda": lambda d: NEW if d <= -4 else OLD, "vlda": lambda d: NEW if d <= -4 else OLD, "lda.u8": lambda d: (NEW if d <= -4 else OLD) & 0xFF,
            # a store that lands on top of the host's word went out after the wait; st.s8 puts its byte into the word that it has read
            "st": lambda d: MINE if d <= -4 else NEW, "st.s8": lambda d: NEW & ~0xFF | MINE if d <= -4 else OLD & ~0xFF | MINE if d <= 2 else NEW}
    for name in cases:
        mine = [(d, x if name.startswith("st") else got) for (n, d), (x, got) in zip(jobs, out, strict=True) if n == name]
        compare(r, f"{name}: the word {'left' if name.startswith('st') else 'read'}", [f"{d} bundles before the acq" for d, _ in mine],
                [hex(v) for _, v in mine], [hex(want[name](d)) for d, _ in mine])


STORES = {"st": ("ST_dms_sts_idx_imm", "r27", 3), "st.s8": ("ST_s8_idx_imm", "r27", -3), "st.s16": ("ST_s16_idx_imm", "r27", -3),
          "st q": ("ST_dmv_sts_q_idx_imm", "q0", 3), "vst.128": ("VST_128_dmv_sts_w_idx_imm", "wh0", 3),
          "vst w": ("VST_dmw_sts_w_idx_imm", "wh0", 3), "vst x": ("VST_dmx_sts_x_idx_imm", "x0", 3),
          "vst.pack": ("VST_PACK_dmx_sts_pack_idx_imm_packSign0", "y0", 3), "vst.conv": ("VST_CONV_bf16_fp32_dmx_sts_srs_bf_idx_imm", "cml0", 3),
          "vst.srs.2x": ("VST_SRS_2x_dm_sts_srs_cm_idx_imm_srsSign0", "cml0", 1), "vst.srs.4x": ("VST_SRS_4x_dm_sts_srs_cm_idx_imm_srsSign0", "cml0", 1),
          "vst.push": ("VST_PUSH_512", "x0", 2), "vst.flush": ("VST_FLUSH_512_normal_flush", "", 2),
          "vst.push with a conversion": ("VST_PUSH_576_CONV_bfp16ebs8_fp32", "dm0", 0),
          "vst.flush with a conversion": ("VST_FLUSH_512_CONV_normal_flush", "", 0), "rel": ("REL_mLockId_imm", "", 3)}
FIFO = {"fifo_reg_out": "sf", "fifo_reg": "sf", "ptr_out": "p2", "avail_out": "r26", "avail": "r26"}


@part
def stores_behind_a_wait(r: Report) -> None:
    """While a core waits for a lock, a rel or store already issued arrives: st up to 3 bundles after the acq, vst.srs 1, vst.push 2, converting pushes 0."""
    distances = range(-9, 8)
    jobs, programs = [], []
    for name, (ins_name, src, _) in STORES.items():
        if name == "rel":
            ins = I(ins_name, id=49, s1="r26")
        else:
            ins = I(ins_name, **{o["name"]: {"src": src, "ptr": "p2", "imm": 0, "su": "s0", **FIFO}[o["name"]] for o in isa.INS[ins_name]["operands"]})
        for d in distances:
            if d == 0 and ins.slot == ACQ.slot:
                continue
            bundles: dict[int, list[I]] = {0: [ACQ]}
            bundles.setdefault(d, []).append(ins)
            r26 = 1 if name == "rel" else -8 if "flush" in name else 0  # (a flush: 8 bytes wait, which belong at X)
            code = [movxm("p2", DM + X + (8 if "flush" in name else 0)), movxm("r25", -1), movxm("r26", r26), movxm("r27", 0x01010101), NOP * 2]
            code += [b(I("VBCST_32", dst="x0", src="r27")), NOP * 4, b(I("VMOV_alu_mv_mv_x", dst="sfl", src="x0")), NOP * 16]
            code += [b(*bundles[k]) if k in bundles else NOP for k in range(min(bundles), max(bundles) + 1)]
            jobs.append((name, d))
            programs.append(finish([*code, NOP * 30]))
    clean = finish([movxm("r25", 0), NOP * 4, b(I("REL_mLockId_imm", id=63, s1="r25")), NOP * 20])  # (ends the waits)
    data = np.full((32, 0x400), 0x55, np.uint8)
    arrived = []
    with Rig() as rig:
        for at in range(0, len(programs), 32):
            chunk = programs[at:at + 32]
            o = rig.run(chunk, data[:len(chunk)], out_len=0x400, cycles=1 << 10, setup=[(-1, CORE_LOCK, 0), (-1, CORE_LOCK + 16, 0)])
            rig.run([clean] * 32, out_len=64, cycles=1 << 9)
            locks = accesses(rig, [[("r", CORE_LOCK + 16)]] * len(chunk))
            arrived += [locks[k]["v"][0] == 1 if name == "rel" else bool((o[k][X:X + 64] != 0x55).any()) for k, (name, _) in enumerate(jobs[at:at + 32])]
    for name, (_, _, last) in STORES.items():
        mine = [(d, a) for (n, d), a in zip(jobs, arrived, strict=True) if n == name]
        compare(r, f"{name}: takes effect", [f"{d} bundles after the acq" for d, _ in mine], [a for _, a in mine], [d <= last for d, _ in mine])


@part
def results_wait(r: Report) -> None:
    """Register results stand still while the core stalls, at a lock or at a bank conflict: a loaded value arrives 7 bundles after its lda, not 7 cycles."""
    load = I("LDA_dms_lda_idx_imm", dst="r24", ptr="p2", imm=0)
    latency = next(o["cycle"] for o in isa.INS[load.name]["operands"] if o["name"] == "dst")
    loads = (I("LDA_dms_lda_idx_imm", dst="r5", ptr="p4", imm=0), I("VLDB_dmx_ldb_x_idx_imm", dst="x1", ptr="p4", imm=0))  # one bank: a stall
    stalls = {"no stall": None, "a lock wait": (ACQ,), "a bank conflict": loads}
    distances = list(range(2, 13))
    jobs, programs = [], []
    for what, stall in stalls.items():
        for k in distances:
            code = [movxm("p2", DM + X), movxm("p3", DM + OUT), movxm("p4", DM + 0x380), movxm("r24", OLD), movxm("r25", -1), NOP * 8, b(load)]
            code += [b(*stall) if stall and n == 1 else NOP for n in range(1, k)]
            code += [b(I("MOV_alu_mv_mv_mv_scl", dst="r6", src="r24")), NOP * 16, b(I("ST_dms_sts_idx_imm", src="r6", ptr="p3", imm=0)), NOP * 8, b(I("DONE"))]
            jobs.append((what, k))
            programs.append(finish(code))
    data = np.zeros((32, 0x400), np.uint8)
    data[:, X:X + 4] = np.array([NEW], np.uint32).view(np.uint8)
    out = []
    with Rig() as rig:
        for at in range(0, len(programs), 32):
            chunk = programs[at:at + 32]
            late = [(k, CORE_LOCK, 1) for k in range(len(chunk))]
            o = rig.run(chunk, data[:len(chunk)], out_len=0x400, setup=[(-1, CORE_LOCK, 0)], late=late).view(np.uint32)
            out += [int(x) for x in o[:, OUT // 4]]
    for what in stalls:
        mine = [(k, v) for (w, k), v in zip(jobs, out, strict=True) if w == what]
        compare(r, f"{what}: a mov k bundles after the lda reads the new value", [f"k = {k}" for k, _ in mine], [hex(v) for _, v in mine],
                [hex(NEW if k >= latency else OLD) for k, _ in mine])


# --- done -----------------------------------------------------------------------------------------------------------------------------------

@part
def done_bundles(r: Report) -> None:
    """After done the core issues four more bundles and halts, wherever they are (also in the delay slots of a jump)."""
    programs = []
    for first in (b(I("DONE")), mark(1, I("DONE"))):
        c = Code()
        c.add(first, *[mark(k) for k in range(2, 12)])
        programs.append(program(c))
    c = Code()
    c.add(b(I("J_lng", i=0x600)), b(I("DONE")), *[mark(k) for k in range(2, 6)])
    c.at(0x600)
    c.add(*[mark(k) for k in range(10, 16)])
    programs.append(program(c))
    out = traced(programs, cycles=1 << 10)
    compare(r, "traces", ["done alone", "done with a traced store", "done in the delay slot of a jump"], [o["trace"] for o in out],
            [[2, 3, 4, 5], [1, 2, 3, 4, 5], [2, 3, 4, 5]])


def around_done(ins: I, d: int) -> bytes:
    """A program with ``ins`` d bundles before done (0: in its bundle; -k: k bundles after it)."""
    c = Code()
    c.add(*[NOP] * 8)
    if d == 0:
        c.add(b(ins, I("DONE")))
    elif d > 0:
        c.add(b(ins), *[NOP] * (d - 1), b(I("DONE")))
    else:
        c.add(b(I("DONE")), *[NOP] * (-d - 1), b(ins))
    c.add(*[NOP] * 16)
    return program(c, {"r25": 1})


@part
def done_and_scalar_stores(r: Report) -> None:
    """st commits up to four bundles after done; st.s8 and st.s16 from one bundle before done on are lost; a rel four bundles after done still happens."""
    kinds = {"st": "ST_dms_sts_idx_imm", "st.s8": "ST_s8_idx_imm", "st.s16": "ST_s16_idx_imm"}
    cases = [(what, d) for what in kinds for d in range(-4, 5)]
    programs = [around_done(I(kinds[what], src="r25", ptr="p1", imm=0), d) for what, d in cases]
    releases = [around_done(I("REL_mLockId_imm", id=48, s1="r25"), -k) for k in range(1, 7)]
    data = np.zeros((32, REGS_AT + 64), np.uint8)
    words, locks = [], []
    with Rig() as rig:
        for at in range(0, len(programs), 32):
            chunk = programs[at:at + 32]
            words += rig.run(chunk, data[:len(chunk)], out_len=REGS_AT + 64, cycles=1 << 10).view(np.uint32)[:, REGS_AT // 4].tolist()
        rig.run(releases, data[:6], out_len=64, cycles=1 << 10, setup=[(-1, CORE_LOCK, 0)])
        locks = [o["v"][0] for o in accesses(rig, [[("r", CORE_LOCK)]] * 6)]
    compare(r, "the word is written", [f"{what} {d} bundles before done" for what, d in cases], words, [int(what == "st" or d >= 2) for what, d in cases])
    compare(r, "the lock is released", [f"rel {k} bundles after done" for k in range(1, 7)], locks, [int(k <= 4) for k in range(1, 7)])


VECTOR_STORES = {"ST_dmv_sts_q_idx_imm": "q0", "VST_128_dmv_sts_w_idx_imm": "wh0", "VST_dmw_sts_w_idx_imm": "wh0", "VST_dmx_sts_x_idx_imm": "x0",
                 "VST_SRS_4x_dm_sts_srs_cm_idx_imm_srsSign0": "cml0", "VST_SRS_2x_dm_sts_srs_cm_idx_imm_srsSign0": "cml0",
                 "VST_PACK_dmx_sts_pack_idx_imm_packSign0": "y0", "VST_CONV_bf16_fp32_dmx_sts_srs_bf_idx_imm": "cml0", "VST_PUSH_512": "x0",
                 "VST_FLUSH_512_normal_flush": "", "VST_PUSH_576_CONV_bfp16ebs8_fp32": "dm0", "VST_FLUSH_512_CONV_normal_flush": ""}


@part
def done_and_vector_stores(r: Report) -> None:
    """The last vector store that reaches memory is issued 4 bundles after done, a FIFO store 3, vst.srs 2, a FIFO store with a conversion 1."""
    fifo = {"fifo_reg_out": "sf", "fifo_reg": "sf", "ptr_out": "p2", "ptr": "p2", "avail_out": "r26", "avail": "r26"}
    lead = [b(I("VBCST_32", dst="x0", src="r25")), *[NOP] * 3, b(I("VMOV_alu_mv_mv_x", dst="sfl", src="x0")), *[NOP] * 8]
    programs, cases = [], []
    for name, src in VECTOR_STORES.items():
        flush = "FLUSH" in name  # (8 bytes wait)
        kw = {o["name"]: {"src": src, "ptr": "p1", "imm": 0, "su": "s0", **(fifo if "FLUSH" in name or "PUSH" in name else {})}[o["name"]]
              for o in isa.INS[name]["operands"]}
        for d in range(-4, 5):
            c = Code()
            st = I(name, **kw)
            c.add(*[NOP] * 8)
            if d == 0:
                c.add(b(st, I("DONE")))
            elif d > 0:
                c.add(b(st), *[NOP] * (d - 1), b(I("DONE")))
            else:
                c.add(b(I("DONE")), *[NOP] * (-d - 1), b(st))
            c.add(*[NOP] * 16)
            programs.append(program(c, {"r25": 0x01010101, "r26": -8 & 0xFFFFFFFF if flush else 0, "p2": DM + REGS_AT + 8 * flush}, lead=lead))
            cases.append((name, d))
    data = np.zeros((32, REGS_AT + 128), np.uint8)
    data[:, REGS_AT:] = 0x55
    written = []
    with Rig() as rig:
        for at in range(0, len(programs), 32):
            chunk = programs[at:at + 32]
            o = rig.run(chunk, data[:len(chunk)], out_len=REGS_AT + 128, cycles=1 << 10)
            written += [bool((o[i][REGS_AT:] != 0x55).any()) for i in range(len(chunk))]
    late = lambda name: 1 if re.search("(PUSH|FLUSH).*CONV", name) else 2 if "SRS" in name else 3 if re.search("PUSH|FLUSH", name) else 4
    compare(r, "the store reaches memory", [f"{name} {d} bundles before done" for name, d in cases], written, [-d <= late(name) for name, d in cases])


def event_states(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    return [Job(I(item[0]), fuzz(blank(256), rng))]


@part
def events_change_nothing(r: Report) -> None:
    """event #0, event #1, event.warning and event.error change no register and no memory, and the core goes on: event.error does not stop it."""
    names = ["EVENT_event0", "EVENT_event1", "EVENT_ERROR", "EVENT_WARNING"]
    sweep(r, event_states, [(n, k) for k in range(r.pick(4, 1)) for n in names], group=8)
    c = Code()
    c.add(mark(1), *[b(I(n)) for n in names], mark(2), mark(3))
    leave(c)
    o = traced([program(c)])[0]
    r.equal("a program goes on behind the four events", (o["trace"], o["done"]), ([1, 2, 3], True))
