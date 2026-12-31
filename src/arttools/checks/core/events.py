"""Which core events (the inputs of traces, performance counters and broadcasts) the instructions of a core raise.

The counts come from the core's four performance counters. The core reads them itself in a second dispatch, which needs no help of the driver: the counters
stop before it starts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import numpy as np

from ... import isa
from ...isa import I
from ...isa import transactions as txn
from ...isa.state import MARK, blank, get, put
from ...npu.harness import run
from ...npu.links import CASCADE, LOOPBACK
from ...npu.rig import CORE_LOCK, CORES, DM, TIMER_CONTROL, Rig
from ...sim import machine
from ...sim.pipeline import roles
from ..accesses import accesses, events, offsets
from ..cases import INS, RUNNABLE, Case
from ..code import COUNTER, MOVE, NOP, STORE, b, movx
from ..fuzz import fuzz
from ..report import Report, part
from ..scope import HOST_STOP, scope
from ..work import spread
from .link_timing import BODY, SAME_BANK, SETUP, TO_ONE_BANK, WAITS, Test, arranged, body, issue_cycles, laid, vectors
from .streams import IDLE
from .streams import program as whole

EVENT = events("core")
NAMED = {"memory stall": "MEMORY_STALL", "stream stall": "STREAM_STALL", "cascade stall": "CASCADE_STALL", "lock stall": "LOCK_STALL",
         "event 0": "INSTR_EVENT_0",
         "event 1": "INSTR_EVENT_1", "call": "INSTR_CALL", "return": "INSTR_RETURN", "vector": "INSTR_VECTOR", "load": "INSTR_LOAD", "store": "INSTR_STORE",
         "stream get": "INSTR_STREAM_GET", "stream put": "INSTR_STREAM_PUT", "cascade get": "INSTR_CASCADE_GET", "cascade put": "INSTR_CASCADE_PUT",
         "lock acquire": "INSTR_LOCK_ACQUIRE_REQ", "lock release": "INSTR_LOCK_RELEASE_REQ", "srs overflow": "SRS_OVERFLOW", "ups overflow": "UPS_OVERFLOW",
         "fp huge": "FP_HUGE", "int fp 0": "INT_FP_0", "fp invalid": "FP_INVALID", "fp inf": "FP_INF", "warning": "INSTR_WARNING", "error": "INSTR_ERROR",
         "sparsity overflow": "SPARSITY_OVERFLOW"}  # the names of instructions.json -> the names of tile_events.json
OTHERS = ["PM_REG_ACCESS_FAILURE", "INSTR_DECOMPRSN_ERROR", "DM_ADDRESS_OUT_OF_RANGE", "DM_ACCESS_TO_UNAVAILABLE", "LOCK_ACCESS_TO_UNAVAILABLE",
          "PROCESSOR_BUS_ERROR"]  # events that no working instruction raises
WATCHED = [*NAMED, *OTHERS]  # 32 events: 8 cores count them, 4 each
GROUPS = [tuple(WATCHED[k:k + 4]) for k in range(0, 32, 4)]
NUMBER = {**{k: EVENT[v] for k, v in NAMED.items()}, **{k: EVENT[k] for k in OTHERS}}

# the sticky flags -> the event that each of their bits raises; a bit that is missing raises none
FP_BITS = {4: "fp huge", 0: "int fp 0", 2: "fp invalid", 1: "fp inf"}  # (bit 3, "tiny", raises none)
FLAG_EVENTS = {"srFPFlags": FP_BITS, "srF2FFlags": FP_BITS, "srF2IFlags": FP_BITS, "srF2BFlags": {4: "fp huge"},
               "srFPNlf": {3: "int fp 0", 2: "fp invalid", 7: "fp inf"},
               "srFPCnvFl2Fx": {6: "fp huge", 2: "fp invalid"}, "srFPCnvFx2Fl": {}, "srSRS_of": {0: "srs overflow"}, "srUPS_of": {0: "ups overflow"},
               "srSparse_of": {0: "sparsity overflow"}, "srFifo_uf": {0: "sparsity overflow"}, "srFifo_of": {0: "sparsity overflow"}}
MASKS = {"srFPFlags": "crFPMask", "srFPNlf": "crFPNlfMask", "srFPCnvFx2Fl": "crFPCnvFx2FlMask", "srFPCnvFl2Fx": "crFPCnvFl2FxMask", "srF2IFlags": "crF2IMask",
         "srF2FFlags": "crF2FMask", "srF2BFlags": "crF2BMask"}  # the others raise their events always
FLAGGED = {e for bits in FLAG_EVENTS.values() for e in bits.values()}

REGS = offsets("CORE_MODULE")
CONTROL = [REGS[f"CORE_MODULE:PERFORMANCE_CONTROL{k}"] for k in range(2)]
COUNTERS = [REGS[f"CORE_MODULE:PERFORMANCE_COUNTER{k}"] for k in range(4)]


def counting(four: list[tuple[str, ...]]) -> list[tuple[int, int, int]]:
    """The register writes that make core k count the four events ``four[k]`` (names) from 0: a counter counts the cycles in which its event is active."""
    w = [(-1, a, 0) for a in COUNTERS]
    for k, names in enumerate(four):
        n = [NUMBER[x] for x in names]
        w += [(k, CONTROL[0], n[0] * 0x101 | n[1] * 0x1010000), (k, CONTROL[1], n[2] * 0x101 | n[3] * 0x1010000)]
    return w


def counts(rig: Rig, n: int = 32) -> np.ndarray:
    """[n, 4]: the counters of the first n cores, which each core reads itself; the counters stop before the reading program starts."""
    out = accesses(rig, [[("r", a) for a in COUNTERS]] * n, setup=[(-1, a, 0) for a in CONTROL])
    assert all(o["done"] for o in out), "a core did not read its counters"
    return np.array([o["v"] for o in out], np.int64)


# --- every instruction that works on the state of its own core ------------------------------------------------------------------------

def one_def(item: tuple[str, int]) -> tuple[str, np.ndarray, list[bytes], dict[str, int], list[str]]:
    """(name, its 16 states, their code, the events that they have to raise, flags that the simulator raises beyond the documented events)."""
    name, seed = item
    rng = np.random.default_rng([seed, *name.encode()])
    a = fuzz(blank(64 * 8), rng)
    for reg in FLAG_EVENTS:
        put(a, reg, np.zeros(len(a), np.uint32))
    for mask in MASKS.values():
        put(a, mask, np.full(len(a), 0xFFFF, np.uint32))
    states, code, total = [], [], dict.fromkeys(WATCHED, 0)
    documented = INS[name].get("events", [])
    for k in range(8):  # (8 choices of operands, two states each, at places 2 k and 2 k + 1 of a core)
        c = Case(name, rng=rng)
        s = a[64 * k:64 * (k + 1)]
        c.prepare(s)
        if name in machine.SETUP:
            machine.SETUP[name](c, s, rng)
        states.append(s[2 * k:2 * k + 2])
        code += [c.snippet(2 * k + j) for j in range(2)]
        used, after = None, None
        if "cntr" not in c.asm and not (c.sp and INS[name]["mnemonic"].startswith("padd")):  # (neither the cycle counter nor sp raises a flag)
            x = machine.Machine(s, 0, c.target - int(c.ops["imm"]) if c.sp and c.target is not None and "imm" in c.ops else None)
            machine.OPS[name](x, machine.Ins(c.ins))
            after, used = x.s[2 * k:2 * k + 2], getattr(x, "used", None)
        for e in documented:
            if e not in FLAGGED and e in total:
                total[e] += int(used[2 * k:2 * k + 2].sum()) if e == "load" and used is not None else 2
        if after is not None:
            raised: dict[str, np.ndarray] = {}
            for reg, bits in FLAG_EVENTS.items():
                if reg in map(str, c.ops.values()):  # (a move into a flag register raises nothing)
                    continue
                v = get(after, reg, np.uint32).reshape(2, -1)[:, 0]
                for bit, e in bits.items():
                    raised[e] = raised.get(e, np.zeros(2, bool)) | (v >> bit & 1).astype(bool)
            for e, m in raised.items():
                total[e] += int(m.sum())
    missing = [e for e in FLAGGED if total[e] and e not in documented]
    return name, np.concatenate(states), code, total, missing


@part
def instructions(r: Report) -> None:
    """An instruction raises the events that instructions.json lists, a flag event once for each time its flag is raised, and no other event."""
    names = [n for n in RUNNABLE if n in machine.OPS][::r.pick(1, 8)]
    made = list(spread(one_def, [(n, r.seed) for n in names]))
    nop = isa.program([1], pad=False)
    wrong, unlisted, raised = [], [], dict.fromkeys(WATCHED, 0)
    with Rig() as rig:
        for at in range(0, len(made), 3):  # 8 cores a def, the last 8 the same tests' harness with a NOP
            group = made[at:at + 3]
            states = np.concatenate([np.tile(s, (8, 1)) for _, s, *_ in group] + [np.tile(group[0][1], (8, 1))])
            code = [c for _, _, code, *_ in group for c in code * 8] + [nop] * 128
            n = len(code) // 16
            four = [GROUPS[k % 8] for k in range(n - 8)] + GROUPS
            run(rig, code, states, setup=counting(four))
            got = counts(rig, n)
            base = got[n - 8:]
            for i, (name, _, _, want, missing) in enumerate(group):
                extra = (got[8 * i:8 * i + 8] - base).reshape(-1)
                expected = np.array([want[e] for g in GROUPS for e in g])
                for e, v in zip((e for g in GROUPS for e in g), extra, strict=True):
                    raised[e] += max(int(v), 0)
                if (extra != expected).any():
                    where = [f"{e} {int(extra[j])} times, expected {int(expected[j])}"
                             for j, e in enumerate(e for g in GROUPS for e in g) if extra[j] != expected[j]]
                    wrong.append(f"{name}, 16 tests: {', '.join(where)}")
                unlisted += [f"{name} ({e})" for e in missing]
    r.count("instructions, 16 tests each", len(made), len(wrong), wrong)
    if unlisted:  # (not a difference: the counts above are the simulator's flags; the lists of instructions.json were recorded from fewer tests)
        r.note(f"{len(unlisted)} times an instruction raises a flag event that instructions.json does not list for it: {', '.join(unlisted[:4])}, ...")
    silent = [e for e in sorted(FLAGGED) if not raised[e]]
    r.count("flag events that some test raises", len(FLAGGED), len(silent), [f"no test raised {e}" for e in silent])


# --- the flags ----------------------------------------------------------------------------------------------------------------------

SPECIAL = np.array([0, 1 << 31, 0x7F800000, 0xFF800000, 0x7FC00000, 1, 0x00800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x3F800000], np.uint32)
FLAG_SETS = [("fp huge", "int fp 0", "fp invalid", "fp inf"), ("srs overflow", "ups overflow", "sparsity overflow", "memory stall")]
RAISED = {"srFPFlags": (0, 1, 2, 3, 4), "srFPNlf": (0, 1, 2, 3, 5, 7), "srFPCnvFx2Fl": (0, 5), "srFPCnvFl2Fx": (0, 2, 5, 6), "srF2IFlags": (0, 2, 3, 4),
          "srF2FFlags": (0, 1, 2, 3, 4), "srF2BFlags": (4,), "srSRS_of": (0,), "srUPS_of": (0,), "srSparse_of": (0,)}  # the bits that random operands raise


def raising() -> dict[str, list[str]]:
    """Flag register -> the instructions without a memory access that raise its flags."""
    rng = np.random.default_rng(0)
    out: dict[str, list[str]] = {reg: [] for reg in RAISED}
    for n in RUNNABLE:
        if n not in machine.OPS or "[" in INS[n]["asm"]:
            continue
        for w in roles(Case(n, rng=rng).ins)[1]:
            if w.sticky and w.reg in out:
                out[w.reg].append(n)
    return out


def one_round(item: tuple[str, int, int, list[str]]) -> tuple[np.ndarray, list[bytes]]:
    """512 states with all flags and masks off, and the code: one random instruction of the register's per core."""
    reg, k, seed, names = item
    rng = np.random.default_rng([seed, k, *reg.encode()])
    s, code = fuzz(blank(512), rng), []
    for _ in range(32):
        code += [isa.program([Case(names[int(rng.integers(len(names)))], rng=rng).ins, 19], pad=False)] * 16
    for flag in FLAG_EVENTS:
        put(s, flag, np.zeros(512, np.uint32))
    for mask in MASKS.values():
        put(s, mask, np.zeros(512, np.uint32))
    for n in range(32):
        v = get(s, f"r{n}").copy()
        q = rng.random(512) < 0.4
        v[q] = rng.choice(SPECIAL, int(q.sum()))
        put(s, f"r{n}", v)
    return s, code


@part
def flags(r: Report) -> None:
    """A core event follows the sticky flag bits after the mask: each bit raises its own, a mask of 0 none; SRS, UPS, sparsity and FIFO flags have none."""
    names = raising()
    rounds = r.pick(8, 1)
    jobs = [(reg, k, r.seed, names[reg]) for reg in RAISED for k in range(rounds)]
    made = dict(zip(((reg, k) for reg, k, *_ in jobs), spread(one_round, jobs), strict=True))
    with Rig() as rig:
        base = []  # the harness's own events: the same states with a NOP
        for watched in FLAG_SETS:
            s = made[next(iter(made))][0]
            run(rig, isa.program([1], pad=False), s, setup=counting([watched] * 32))
            base.append(counts(rig))
        for reg in RAISED:
            mask = MASKS.get(reg)
            bits = np.zeros(8, np.int64)
            wrong: dict[bool, list[str]] = {True: [], False: []}
            total = dict.fromkeys((True, False), 0)
            for k in range(rounds):
                s, code = made[reg, k]
                for on in (False, True):
                    if on and not mask:
                        continue
                    t = s.copy()
                    if on:
                        assert mask
                        put(t, mask, np.full(512, 0xFFFF, np.uint32))
                    for j, watched in enumerate(FLAG_SETS):
                        out = run(rig, code, t, setup=counting([watched] * 32))
                        got = counts(rig) - base[j]
                        for i, e in enumerate(watched):
                            want = np.zeros(512, bool)
                            for flag, m in FLAG_EVENTS.items():
                                if flag in MASKS and not (on and flag == reg):
                                    continue
                                v = get(out, flag, np.uint32).reshape(512, -1)[:, 0]
                                for bit, name in m.items():
                                    if name == e:
                                        want |= (v >> bit & 1).astype(bool)
                            want = want.reshape(32, 16).sum(1)
                            total[on] += 32
                            wrong[on] += [f"{e}, core {c} ({code[16 * c].hex()}): {int(got[c, i])} events, {int(want[c])} of its 16 tests raised the flag"
                                          for c in np.flatnonzero(got[:, i] != want)]
                        if j == 0:
                            v = get(out, reg, np.uint32).reshape(512, -1)[:, 0]
                            bits += [int((v >> b & 1).sum()) for b in range(8)]
            for on in (False, True) if mask else (False,):
                label = f"{reg}, its mask {'all ones' if on else '0'}" if mask else f"{reg}, which has no mask"
                r.count(f"{label}: events of a core's 16 tests", total[on], len(wrong[on]), wrong[on])
            missing = [b for b in RAISED[reg] if not bits[b]]
            r.count(f"{reg}: its bits {RAISED[reg]} are raised", len(RAISED[reg]), len(missing), [f"no test raised bit {b}" for b in missing])


@part
def flags_again(r: Report) -> None:
    """A flag that is already set raises its event again: an instruction gives the same events whether the flags are all 0 or all 1 before it."""
    names = raising()
    made = dict(zip(RAISED, spread(one_round, [(reg, 0, r.seed, names[reg]) for reg in RAISED]), strict=True))
    with Rig() as rig:
        for reg, (s, code) in made.items():
            if reg in MASKS:
                put(s, MASKS[reg], np.full(512, 0xFFFF, np.uint32))
            already = s.copy()
            for flag in FLAG_EVENTS:
                put(already, flag, np.full(512, (1 << machine.STORAGE[flag][0]) - 1, np.uint32))
            got = []
            for states in (s, already):
                for watched in FLAG_SETS:
                    run(rig, isa.program([1], pad=False), states, setup=counting([watched] * 32))
                    base = counts(rig)
                    run(rig, code, states, setup=counting([watched] * 32))
                    got.append(counts(rig) - base)
            first, again = np.concatenate(got[:2], 1), np.concatenate(got[2:], 1)
            r.arrays(f"{reg}: events of a core's 16 tests with every flag set before", again, first, lambda k: f"core {k}")
            r.equal(f"{reg}: some test raises an event", bool(first.any()), any(FLAG_EVENTS[reg].values()))


# --- jumps, locks, done, events, streams and cascades: one instruction in a program of its own ------------------------------------------

AT = 0x200  # where the instruction's bundle stands
AFTER = AT + 16 + 10  # the bundle after five delay slots
END_AT = 0x800
HEAD = [movx(reg, v) for reg, v in {"r0": 0, "r1": 1, "r26": 0, "r31": -1, "p1": AFTER, "p2": DM, "p3": DM + 0x4000, "lr": AFTER}.items()] + [8]
OWN = 48  # the id of the core's own lock 0, which the setup sets to 5; lock 49 (lock 1) starts at 0


def placed(body: list, at: int = 0) -> bytes:
    x = isa.program(body, pad=False)
    assert not at or len(x) <= at
    return x + isa.program([(at - len(x)) // 2], pad=False) if at else x


def alone(ins: list[I], before: list | None = None) -> bytes:
    """A program whose bundle ``ins`` (a NOP if there is none) stands at AT, then an endless loop at END_AT."""
    size = len(isa.bundle(ins)) if ins else 2
    x = placed([*HEAD, *(before or [])], AT) + (isa.bundle(ins) if ins else b"") + placed([(16 - (size if ins else 0)) // 2, 40, I("J_lng", i=END_AT), 5])
    x += placed([(END_AT - len(x)) // 2, I("J_lng", i=END_AT), 5, 4])
    return x + bytes(-len(x) % 16)


def quiet(body: list) -> bytes:
    """A program for another core."""
    x = placed([4, *body, 40, I("J_lng", i=END_AT), 5])
    x += placed([(END_AT - len(x)) // 2, I("J_lng", i=END_AT), 5, 4])
    return x + bytes(-len(x) % 16)


def per_instruction(rig: Rig, ins: list[I], *, before: list | None = None, peer: list | None = None, me: int = 0, late: bool = False,
                    words: list[int] | None = None) -> dict[str, int]:
    """Event name -> how often one run of the bundle ``ins`` raised it: 8 pairs of cores, each counting 4 of the 32 events, run it, 8 pairs the NOP in its
    place. me: which core of a pair counts (the other runs ``peer``; a cascade goes from core 1 to core 0 of a pair). late: lock 49 gets 1 after about
    1024 cycles. words: the first words of each core's data memory."""
    other = quiet(peer or [])
    programs = []
    for k in range(32):
        pair = [alone(ins if k < 16 else [], before), other] if me == 0 else [other, alone(ins if k < 16 else [], before)]
        programs.append(pair[k % 2])
    cores = [k for k in range(32) if k % 2 == me]  # (core 2 j + me of the pair j)
    setup = counting([GROUPS[cores.index(k) % 8] if k in cores else GROUPS[0] for k in range(32)])
    setup += LOOPBACK + CASCADE + [(-1, CORE_LOCK, 5), (-1, CORE_LOCK + 16, 0), *[(-1, 4 * k, w) for k, w in enumerate(words or [])]]
    rig.run(programs, None, out_len=64, cycles=1 << 12, setup=setup, late=[(-1, CORE_LOCK + 16, 1)] if late else None)
    got = counts(rig)
    pick = got[cores]
    extra = (pick[:8] - pick[8:]).reshape(-1)
    names = [e for g in GROUPS for e in g]
    return {e: int(v) for e, v in zip(names, extra, strict=True) if v}


def drain(rig: Rig) -> None:
    """What is left in the cores' loopbacks is read, and the lock of a waiting core is served."""
    rig.run([quiet([I("MOV_nb_lda", dst="r5"), 6] * 80)] * 32, None, out_len=64, cycles=1 << 11, setup=[*LOOPBACK, (-1, CORE_LOCK + 16, 1)])


def seen(r: Report, what: str, got: dict[str, int], want: Mapping[str, int | None]) -> None:
    """want: event -> its count; None: more than 1000 (a wait that does not end)."""
    ok = set(got) == set(want) and all(got[e] > 1000 if v is None else got[e] == v for e, v in want.items())
    wanted = {e: 'over 1000' if v is None else v for e, v in want.items()}
    r.count(what, 1, int(not ok), [] if ok else [f"NPU {got or 'no event'}, expected {wanted or 'no event'}"])


@part
def control(r: Report) -> None:
    """Only jl and ret count as program flow (call, return): j, jz, jnz, jnzd and done raise no event, nor acq.cond or rel.cond with bit 0 of r26 clear."""
    acq = {"id": OWN, "s1": "r31"}
    cases = [("j", I("J_lng", i=AFTER), {}), ("j p", I("J_alumv_or", a="p1"), {}), ("jz, taken", I("JZ", s0="r0", i=AFTER), {}),
             ("jz, not taken", I("JZ", s0="r1", i=AFTER), {}), ("jnz, taken", I("JNZ", s0="r1", i=AFTER), {}),
             ("jnzd, taken", I("JNZD", d0="r2", s0="r1", a="p1"), {}),
             ("jl", I("JL_lng", i=AFTER), {"call": 1}), ("jl p", I("JL_alumv_or", a="p1"), {"call": 1}),
             ("ret", I("RET"), {"return": 1}), ("done", I("DONE"), {}),
             ("acq.cond, off", I("ACQ_COND_mLockId_imm", id=OWN, s1="r31", s2="r26"), {}),
             ("rel.cond, off", I("REL_COND_mLockId_imm", id=OWN, s1="r1", s2="r26"), {}),
             ("acq, the lock is free", I("ACQ_mLockId_imm", **acq), {"lock stall": 1, "lock acquire": 1}),
             ("rel, the lock is free", I("REL_mLockId_imm", id=OWN, s1="r1"), {"lock stall": 1, "lock release": 1}),
             ("event #0", I("EVENT_event0"), {"event 0": 1}), ("event #1", I("EVENT_event1"), {"event 1": 1}),
             ("event.warning", I("EVENT_WARNING"), {"warning": 1}), ("event.error", I("EVENT_ERROR"), {"error": 1})]
    cond = {"s1": "r31", "s2": "r26"}
    wait = {"lock stall": None, "lock acquire": 1}  # (lock 49 holds 0: the request is made once, the stall goes on)
    # name, instruction, r26, events: a lock instruction with a condition is one with bit 0 of r26 set
    conditional = [("acq.cond, r26 = 3: on", I("ACQ_COND_mLockId_imm", id=OWN, **cond), 3, {"lock stall": 1, "lock acquire": 1}),
                   ("acq.cond, r26 = 2: off", I("ACQ_COND_mLockId_imm", id=OWN, **cond), 2, {}),
                   ("rel.cond, r26 = 1: on", I("REL_COND_mLockId_imm", id=OWN, s1="r1", s2="r26"), 1, {"lock stall": 1, "lock release": 1}),
                   ("acq.cond on, the lock is not free", I("ACQ_COND_mLockId_imm", id=OWN + 1, **cond), 1, wait),
                   ("acq, the lock is not free", I("ACQ_mLockId_imm", id=OWN + 1, s1="r31"), 0, wait)]
    with Rig() as rig:
        for what, ins, want in cases:
            seen(r, what, per_instruction(rig, [ins]), want)
        for what, ins, r26, want in conditional:
            seen(r, what, per_instruction(rig, [ins], before=[movx("r26", r26), 4]), want)
            drain(rig)  # (a request that waits outlives its core's reset: served here)


@part
def streams_and_cascades(r: Report) -> None:
    """A stream read or .nb write raises get or put once when issued, without a word or room too; the cascade counts the words that pass, waits are stalls."""
    send, word = I("VMOV_st_mv_mcd_x", src="x0"), [I("MOV_tlast", src="r1"), 30]
    full = [I("MOV_tlast", src="r1")] * 39
    receive = I("VMOV_lda_mv_scd_x", dst="x1")
    taken = [movx("r31", 0), 4]  # (scd[r31] takes a word only if r31 is below 4)
    streams = [("mov r, ss with a word there", I("MOV_lda", dst="r5"), word, {"stream get": 1}),
               ("mov.nb r, ss with a word there", I("MOV_nb_lda", dst="r5"), word, {"stream get": 1}),
               ("mov.nb r, ss with no word", I("MOV_nb_lda", dst="r5"), [], {"stream get": 1}),
               ("mov r, ss that waits for ever", I("MOV_lda", dst="r5"), [], {"stream get": 1, "stream stall": None}),
               ("mov ms, r", I("MOV_tlast", src="r1"), [], {"stream put": 1}), ("mov.nb ms, r", I("MOV_nb_tlast", src="r1"), [], {"stream put": 1}),
               ("mov.nb ms, r with no room", I("MOV_nb_tlast", src="r1"), full, {"stream put": 1}),
               ("mov ms, r that waits for ever", I("MOV_tlast", src="r1"), full, {"stream stall": None}),  # (no "put": the write is never issued)
               ("mov.ph ms", I("MOV_PH_tlast", id="r1", pcktType=1), [], {"stream put": 1})]
    cascades = [("vmov mcd, taken by the neighbour", send, [], [receive], 1, {"cascade put": 1}),
                ("vmov scd, a word there", receive, [], [send], 0, {"cascade get": 1}),
                ("vmov scd that waits for ever", receive, [], [], 0, {"cascade stall": None}),
                ("vmov mcd that waits for ever", send, [send, send], [], 1, {"cascade stall": None}),
                ("vadd with scd[r31]", I("VADD_vmac_cm2_add_scd", dst="dm1", acc1="dm1", acc="r0"), taken, [send], 0, {"vector": 1, "cascade get": 1}),
                ("vaddmac with scd[r31]", I("VADDMAC_vmac_cm2_add_scd_vmul_cm_core_X_X", acc1="dm1", s1="x1", s2="x2", acc="r0"), taken, [send], 0,
                 {"vector": 1, "cascade get": 1}),
                ("vadd with scd[r31], r31 over 3: nothing is read", I("VADD_vmac_cm2_add_scd", dst="dm1", acc1="dm1", acc="r0"), [], [send], 0, {"vector": 1})]
    others = [(n, I(n, dst="x1"), [], {}) for n in ("VMOV_alu_mv_mv_bus0", "VMOV_alu_mv_mv_bus1", "VMOV_alu_mv_mv_bus2", "VMOV_alu_mv_mv_zero")]
    with Rig() as rig:
        for what, ins, before, want in [*streams, *others, ("vconv.bfp16ebs16.last", I("VCONV_bfp16ebs16_last", dst="ex1"), [], {})]:
            seen(r, what, per_instruction(rig, [ins], before=before), want)
            drain(rig)
    for what, ins, before, peer, me, want in cascades:
        with Rig() as rig:  # (words in the cascade's FIFOs would reach the next case)
            seen(r, what, per_instruction(rig, [ins], before=before, peer=peer, me=me), want)


@part
def bundles(r: Report) -> None:
    """An event counts cycles, not instructions: two loads in a bundle are one "load", two vector instructions one "vector", a bank conflict a stall."""
    # (vldb.4x: the two load ports take lanes 0 and 1, and 2 and 3, so lanes 0 and 2, or 1 and 3, in one 16 KB region make one of them wait)
    one, two = I("LDA_dms_lda_idx_imm", dst="r5", ptr="p2", imm=0), I("VLDB_dmx_ldb_x_idx_imm", dst="x1", ptr="p2", imm=0)
    cases = [("one load", [one], {"load": 1}), ("two loads of one bank in a bundle", [one, two], {"load": 1, "memory stall": 1}),
             ("two loads of two banks in a bundle", [one, I("VLDB_dmx_ldb_x_idx_imm", dst="x1", ptr="p3", imm=0)], {"load": 1}),
             ("vband and vadd of accumulators in a bundle",
              [I("VBAND", d="x1", s1="x2", s2="x3"), I("VADD_vmac_cm2_add_reg", dst="dm1", acc1="dm2", acc2="dm3", acc="r0")], {"vector": 1})]
    pointers = [I("VLDA_dmx_lda_x_idx_imm", dst="x0", ptr="p2", imm=0), 8]  # (the eight lane pointers, from the words at DM)
    lookups = [("vldb.4x with lanes 0 and 2 in one region, and 1 and 3", (0, 1, 0, 1), {"load": 1, "memory stall": 1}),
               ("vldb.4x with all lanes in one region: one stall, not two", (0, 0, 0, 0), {"load": 1, "memory stall": 1}),
               ("vldb.4x with lanes 0 and 1 in one region, 2 and 3 in another", (0, 0, 1, 1), {"load": 1})]
    with Rig() as rig:
        for what, ins, want in cases:
            seen(r, what, per_instruction(rig, ins), want)
        for what, regions, want in lookups:
            words = [DM + 0x4000 * x + 0x2000 + 64 * k for k, x in enumerate(regions * 2)]
            seen(r, what, per_instruction(rig, [I("VLDB_4x16_lo", dst="wl3", src="wl0")], before=pointers, words=words), want)


# --- events that stand for a group -------------------------------------------------------------------------------------------------

STALLS, FLOW = REGS["CORE_MODULE:EVENT_GROUP_CORE_STALL_ENABLE"], REGS["CORE_MODULE:EVENT_GROUP_CORE_PROGRAM_FLOW_ENABLE"]
NUMBER |= {e: EVENT[e] for e in ("GROUP_STALL", "GROUP_PROGRAM_FLOW", "GROUP_ERRORS_0", "GROUP_ERRORS_1")}
ALL_STALLS = 0x1FF  # the reset value of STALLS: the four stalls (bits 0 to 3), DEBUG, ACTIVE, DISABLED and two of memory errors


def of_groups(rig: Rig, ins: list[I], member: str, *, peer: list | None = None, me: int = 0, stalls: int = 0xF) -> list[int]:
    """How often one run of the bundle ``ins`` raised [22, 32, ``member``], beyond a NOP in its place."""
    other = quiet(peer or [])
    pair = lambda x: [alone(x), other] if me == 0 else [other, alone(x)]
    setup = [*counting([("GROUP_STALL", "GROUP_PROGRAM_FLOW", member, "memory stall")] * 4), (-1, STALLS, stalls), *LOOPBACK, *CASCADE, (-1, CORE_LOCK, 5),
             (-1, CORE_LOCK + 16, 0)]
    rig.run([*pair(ins), *pair([])], None, out_len=64, cycles=1 << 12, setup=setup, after=[(-1, STALLS, ALL_STALLS)])
    got = counts(rig, 4)
    return (got[me] - got[2 + me])[:3].tolist()


@part
def groups(r: Report) -> None:
    """GROUP_STALL (22) is active with each of the four stalls, but by default in every cycle, as ACTIVE is one of its members; GROUP_PROGRAM_FLOW (32) comes with each
    of the events 33 to 45."""
    one, two = I("LDA_dms_lda_idx_imm", dst="r5", ptr="p2", imm=0), I("VLDB_dmx_ldb_x_idx_imm", dst="x1", ptr="p2", imm=0)
    send, receive = I("VMOV_st_mv_mcd_x", src="x0"), I("VMOV_lda_mv_scd_x", dst="x1")
    vector = I("VADD_vmac_cm2_add_reg", dst="dm1", acc1="dm2", acc2="dm3", acc="r0")
    # what, bundle, the member that is counted, times [22, 32, the member]
    cases = [("a bank conflict", [one, two], "memory stall", [1, 1, 1]), ("rel", [I("REL_mLockId_imm", id=OWN, s1="r1")], "lock stall", [1, 1, 1]),
             ("acq", [I("ACQ_mLockId_imm", id=OWN, s1="r31")], "lock acquire", [1, 1, 1]), ("event #0", [I("EVENT_event0")], "event 0", [0, 1, 1]),
             ("event #1", [I("EVENT_event1")], "event 1", [0, 1, 1]), ("jl", [I("JL_lng", i=AFTER)], "call", [0, 1, 1]), ("ret", [I("RET")], "return", [0, 1, 1]),
             ("j", [I("J_lng", i=AFTER)], "call", [0, 0, 0]), ("vadd", [vector], "vector", [0, 1, 1]), ("lda", [one], "load", [0, 1, 1]),
             ("vadd and lda, whose events come in two cycles", [vector, one], "vector", [0, 2, 1]), ("st", [I("ST_dms_sts_idx_imm", src="r5", ptr="p2", imm=0)], "store", [0, 1, 1]),
             ("mov ms, r", [I("MOV_tlast", src="r1")], "stream put", [0, 1, 1])]
    with Rig() as rig:
        for what, ins, member, want in cases:
            r.equal(f"{what}: times that 22, 32 and {member} are active", of_groups(rig, ins, member), want)
        got = of_groups(rig, [I("MOV_lda", dst="r5")], "stream stall")
        r.equal("a stream read that waits: 22 counts the cycles of the stall, 32 counts 1", (got[0] == got[2] > 1000, got[1]), (True, 1))
    for what, ins, member, peer, me, want in (("vmov scd", receive, "cascade get", [send], 0, [0, 1, 1]), ("vmov mcd", send, "cascade put", [receive], 1, [0, 1, 1])):
        with Rig() as rig:  # (words in the cascade would reach the next case)
            r.equal(f"{what}: times that 22, 32 and {member} are active", of_groups(rig, [ins], member, peer=peer, me=me), want)
    with Rig() as rig:
        got = of_groups(rig, [receive], "cascade stall")
        r.equal("a cascade receive that waits: 22 counts the cycles of the stall", got[0] == got[2] > 1000, True)
        rig.run([alone([])], None, out_len=64, cycles=1 << 12, setup=counting([("GROUP_STALL", "memory stall", "GROUP_STALL", "memory stall")]))
        now = counts(rig, 1)[0]
        r.equal("with the reset's members 22 counts all cycles of a program without a stall", (now[0] > 1000, int(now[1])), (True, 0))


@part
def stalls_that_overlap(r: Report) -> None:
    """A bank conflict during a wait is counted twice, as a memory stall in each of its cycles and as a stall of the wait; GROUP_STALL counts such a cycle once,
    so its count is the time that the core loses."""
    members = ("memory stall", "GROUP_STALL")
    setup = lambda event: [*counting([(event, *members, "lock acquire")] * 32), (-1, STALLS, 0xF)]
    tests: list[Test] = [(w, ((d, x),), ()) for w in range(9) for d in range(-3, 9) for x in (1, 2)]
    tests = [t for t in tests if body(t) is not None]
    codes = [whole([*TO_ONE_BANK, *[x or 1 for x in body(t) or []], 24]) for t in tests]
    got = []
    with Rig() as rig:
        for k in range(0, len(codes), 32):
            some = codes[k:k + 32]
            rig.run([*some, *[IDLE] * (32 - len(some))], None, out_len=64, cycles=1 << 12, setup=[*LOOPBACK, *setup("stream stall")],
                    after=[(-1, STALLS, ALL_STALLS)])
            got.append(counts(rig, len(some))[:, :3])
    # (a conflict in front of the stop delays the core, so that the word is nearer)
    want = [(w if d >= 2 else max(0, w - x), x, issue_cycles(t) - BODY) for t in tests for w, ((d, x),), _ in [t]]
    r.arrays("a stream read that waits and one conflict: cycles of the stream stall, of the memory stall, of the group", np.concatenate(got), np.array(want),
             lambda k: f"a wait of {tests[k][0]} cycles, the conflict (distance, cycles) {tests[k][1][0]}")
    for what, w in WAITS.items():
        event = "lock stall" if what == "acq" else "stream stall" if w.setup[:1] == LOOPBACK[:1] else "cascade stall"
        free = [[i for i in SAME_BANK if d or i.slot != w.ins.slot][:2] for d in range(w.stop)]
        programs, places = arranged(w, [whole([*TO_ONE_BANK, *SETUP, *w.before, 30, *laid((0, w.ins), *((d, i) for i in two)), 40]) for d, two in enumerate(free)])
        with Rig() as rig:
            rig.run(programs, vectors(), out_len=64, cycles=1 << 14, setup=[*w.setup, *setup(event)], late=w.late, after=[(-1, STALLS, ALL_STALLS)])
            got = counts(rig)[places]
        # (an access is at its bank 4 cycles after its bundle: before the core stops or after it)
        r.arrays(f"{what} waits long, a conflict of a bundle behind it: (it waits, cycles of the memory stall, of the group beyond the {event})",
                 np.stack([got[:, 0] > 500, got[:, 1], got[:, 2] - got[:, 0]], 1).astype(np.int64), np.array([[1, 1, d < w.stop - 4] for d in range(w.stop)]),
                 lambda k: f"distance {k}")


@part
def errors_of_a_missing_lock(r: Report) -> None:
    """A lock instruction for a lock whose memory module does not exist raises LOCK_ACCESS_TO_UNAVAILABLE (67) and both error groups (46, 47), once."""
    four = ("GROUP_ERRORS_0", "GROUP_ERRORS_1", "LOCK_ACCESS_TO_UNAVAILABLE", "lock release")
    south = [k for k in range(32) if k % 4 == 0]  # (below row 2 is the memory tile, which a core cannot reach)
    with Rig() as rig:
        for what, ins, requests in (("rel", I("REL_mLockId_imm", id=5, s1="r1"), 1), ("acq", I("ACQ_mLockId_imm", id=5, s1="r31"), 0)):
            rig.run([alone([ins])] * 32, None, out_len=64, cycles=1 << 12, setup=[*counting([four] * 32), *[(-1, CORE_LOCK + 16 * k, 1) for k in range(16)]])
            got = counts(rig)
            r.arrays(f"{what} of a lock south of the first row: 46, 47, 67 and the release requests", got[south], np.array([[1, 1, 1, requests]] * 8), lambda k: f"core {south[k]}")
            others = [k for k in range(32) if k not in south]
            r.arrays(f"{what} of a lock that exists: 46, 47, 67 and the release requests", got[others], np.array([[0, 0, 0, requests]] * 24), lambda k, others=others: f"core {others[k]}")


# --- the cycle in which an event is raised -------------------------------------------------------------------------------------------

TRACED = ("INSTR_EVENT_0", "INSTR_STREAM_GET", "INSTR_STREAM_PUT", "INSTR_CASCADE_GET", "INSTR_CASCADE_PUT", "INSTR_LOCK_ACQUIRE_REQ",
          "INSTR_LOCK_RELEASE_REQ")


@part
def cycles_of_events(r: Report) -> None:
    """Counted from the issue (cycle 1), lock requests, stream puts and cascade puts are raised in cycle 2, stream gets and cascade gets in cycle 6."""
    mark, nops = b(I("EVENT_event0")), NOP * 20  # (event #0 is raised in its own cycle 1)
    write, nb_write = b(I("MOV_tlast", src="r1")), b(I("MOV_nb_tlast", src="r1"))
    send, receive = b(I("VMOV_st_mv_mcd_x", src="x0")), b(I("VMOV_lda_mv_scd_x", dst="x1"))
    later = NOP * 4000  # (the neighbour has sent by then, also if the firmware paused between the two starts)
    # name, core's body, event, its cycle; the cascade goes from core 1 (the second case) to core 0 (the first)
    cases = [("vmov scd with a word there", [later, mark, receive], "INSTR_CASCADE_GET", 6),
             ("vmov mcd that does not wait", [mark, send], "INSTR_CASCADE_PUT", 2),
             ("mov r, ss with a word there", [write, nops, mark, b(I("MOV_lda", dst="r5"))], "INSTR_STREAM_GET", 6),
             ("mov.nb r, ss with no word", [mark, b(I("MOV_nb_lda", dst="r5"))], "INSTR_STREAM_GET", 6),
             ("mov ms, r", [mark, write], "INSTR_STREAM_PUT", 2),
             ("mov.nb ms, r with no room", [write * 39, nops, mark, nb_write], "INSTR_STREAM_PUT", 2),
             ("acq of a free lock", [mark, b(I("ACQ_mLockId_imm", id=OWN, s1="r9"))], "INSTR_LOCK_ACQUIRE_REQ", 2),
             ("rel", [mark, b(I("REL_mLockId_imm", id=OWN, s1="r1"))], "INSTR_LOCK_RELEASE_REQ", 2)]
    before = [[b(movx("r9", -1)), b(movx("r1", 1))]] * len(cases)  # (the program of scope keeps r24..r31)
    events_of = [EVENT[e] for e in TRACED]
    with Rig() as rig:
        out = scope(rig, [body for _, body, _, _ in cases], core_events=events_of, mem_events=[],
                    before=before, setup=[*LOOPBACK, *CASCADE, (-1, CORE_LOCK, 5)])
        drain(rig)
    for (name, _, event, cycle), o in zip(cases, out, strict=True):
        marks, got = o["core"].get(0, []), o["core"].get(TRACED.index(event), [])
        r.equal(f"{name}: {event}, cycle counted from the issue", got[-1] - marks[-1] if marks and got else None, cycle)


FLAGS_TRACED = ("INSTR_EVENT_0", "INSTR_LOAD", "UPS_OVERFLOW", "SPARSITY_OVERFLOW", "SRS_OVERFLOW", "LOCK_ACCESS_TO_UNAVAILABLE", "INSTR_LOCK_RELEASE_REQ", "LOCK_STALL")


@part
def cycles_of_flags(r: Report) -> None:
    """The overflow events of ups, srs, sparsity and the FIFOs come in the cycle in which the flag is written, the loads of the FIFO instructions in cycle 2, and the
    access to a missing lock in cycle 2 with its request."""
    fifo = {"ptr_out": "p0", "fifo_reg_out": "lf0", "pos_out": "r24", "ptr": "p0", "fifo_reg": "lf0", "pos": "r24"}
    vload = lambda d, imm: I(f"VLDA_dmx_lda_{'bm' if d[0] == 'b' else 'x'}_idx_imm", dst=d, ptr="p2", imm=imm)
    # x0, cml0 and the memory at p0 = p2 = DM hold 0x7F in each byte, q0 ones; crSat is 1, so that what does not fit is an overflow
    before = [b(movx(d, v)) for d, v in {"r9": -1, "r1": 1, "r0": 32, "p2": DM, "p0": DM, "r2": 31, "r3": 0}.items()]
    before += [NOP * 2, b(I(MOVE, dst="s0", src="r2")), b(I(MOVE, dst="s1", src="r3")), b(I(MOVE, dst="crSat", src="r1")), NOP * 3]
    before += [b(x) for x in (vload("x0", 0), vload("bmll0", 0), vload("bmlh0", 0), I("LDA_dmv_lda_q_idx_imm", dst="q0", ptr="p2", imm=0x70))] + [NOP * 10]
    # instruction, event, its cycle; the core of the first case is in the lowest row, which has no locks below
    cases: list[tuple[I, str, int]] = [(I("REL_mLockId_imm", id=5, s1="r1"), "LOCK_ACCESS_TO_UNAVAILABLE", 2)]
    for ins, event, flag in ((I("VUPS_2x_mv_ups_w2b_upsSign1", dst="bmll0", src="wh0", su="s0"), "UPS_OVERFLOW", "srUPS_of"),
                             (I("VLDA_UPS_2x_dmw_lda_ups_w2b_idx_imm_upsSign1", dst="bmll0", su="s0", ptr="p2", imm=0), "UPS_OVERFLOW", "srUPS_of"),
                             (I("VST_SRS_2x_dm_sts_srs_cm_idx_imm_srsSign1", src="cml0", su="s1", ptr="p2", imm=64), "SRS_OVERFLOW", "srSRS_of"),
                             (I("VMUL_vmul_cm_core_X_QX", dst="dm1", s1="x0", s2="qx0", acc="r0"), "SPARSITY_OVERFLOW", "srSparse_of"),
                             (I("VLDB_POP_576_normal_pop", dst="ex2", **fifo), "SPARSITY_OVERFLOW", "srFifo_uf"),
                             (I("VLDA_POP_576_normal_pop", dst="ex2", **fifo), "SPARSITY_OVERFLOW", "srFifo_uf"),
                             (I("VST_PUSH_512", src="x0"), "SPARSITY_OVERFLOW", "srFifo_of")):
        cycle = isa.cycles(ins.name, ins.ops)[f"def {flag}"][0]
        assert cycle is not None
        cases.append((ins, event, cycle))
    cases += [(I(n, **({"dst": "x2"} if "POP" in n else {}), **fifo), "INSTR_LOAD", 2) for n in
              ("VLDB_FILL_512", "VLDA_FILL_512", "VLDB_POP_512_normal_pop", "VLDA_POP_512_normal_pop")]
    data = np.zeros((len(cases), 0x200), np.uint8)
    data[:, :0x80], data[:, 0x70:0x80] = 0x7F, 0xFF
    bodies = [[b(movx("r24", 0)), b(movx("r26", -150)), NOP * 6, b(I("EVENT_event0")), b(ins), NOP * 30] for ins, _, _ in cases]
    with Rig() as rig:
        out = scope(rig, bodies, core_events=[EVENT[e] for e in FLAGS_TRACED], mem_events=[], before=[before] * len(cases), data=data, late=HOST_STOP)
    for (ins, event, cycle), o in zip(cases, out, strict=True):
        marks, got = o["core"].get(0, []), o["core"].get(FLAGS_TRACED.index(event), [])
        r.equal(f"{isa.text(ins)}: {event}, cycle counted from the issue", [t - marks[-1] for t in got] if marks else None, [cycle])


T0, T1 = isa.bundle([I(COUNTER, dst="l14")]), isa.bundle([I(COUNTER, dst="l15")])
RESULT = 0x100


def timed(before: list, waiting: list[I] | I, after: int = 8) -> bytes:
    """``before``, then the cycle counter around ``waiting`` and ``after`` empty bundles: the two words are stored at RESULT, then a mark."""
    code = [movx("p6", DM + RESULT), movx("r31", -1), movx("r1", 1), *before, 8]
    code += [I(COUNTER, dst="l14"), *(waiting if isinstance(waiting, list) else [waiting]), after, I(COUNTER, dst="l15"), 8]
    code += [I(STORE, src=reg, ptr="p6", imm=4) for reg in ("r28", "r30")]  # (l14 = r29:r28, l15 = r31:r30)
    code += [movx("r5", MARK), 1, I(STORE, src="r5", ptr="p6", imm=4), 10, I("DONE"), 16]
    x = isa.program(code, pad=False)
    return x + bytes(-len(x) % 16)


@part
def waits(r: Report) -> None:
    """A stall event is counted in every cycle that an instruction waits: at a lock, a stream and the cascade (the cycle counter measures the wait)."""
    send, receive = I("VMOV_st_mv_mcd_x", src="x0"), I("VMOV_lda_mv_scd_x", dst="x1")
    head = isa.program([movx("r20", 1000), 8], pad=False)
    head += isa.program([(-len(head) % 16) // 2], pad=False)
    # (some 10,000 cycles: the cores do not start together)
    delayed = head + isa.program([I("ADD_add_r_ri", d0="r20", s0="r20", imm=-1), 2, I("JNZ", s0="r20", i=len(head)), 6], pad=False)

    def later(body: list) -> bytes:
        """The neighbour's program: it does its part after the loop."""
        x = delayed + placed([*body, 40, I("DONE"), 16])
        return x + bytes(-len(x) % 16)
    idle = later([])
    # event, what, the core's program, its neighbour's, which core of a pair waits (the cascade goes from core 1 to core 0), bundles between the two reads
    cases = [("lock stall", "an acq until the lock is released", timed([], I("ACQ_mLockId_imm", id=OWN + 1, s1="r31")), idle, 0, 1),
             ("stream stall", "a stream read right behind the write of its word", timed([], [I("MOV_tlast", src="r1"), I("MOV_lda", dst="r5")]), idle, 0, 2),
             ("cascade stall", "a cascade receive before the neighbour sends", timed([], receive), later([send]), 0, 1),
             ("cascade stall", "8 cascade sends before the neighbour receives", timed([], [send] * 8), later([receive] * 8), 1, 8)]
    for event, what, program, neighbour, side, bundles_between in cases:
        names = [event, *[e for e in WATCHED if e != event]][:4]
        with Rig() as rig:
            setup = counting([tuple(names)] * 32) + LOOPBACK + CASCADE + [(-1, CORE_LOCK + 16, 0)]
            programs = [program if k % 2 == side else neighbour for k in range(32)]
            o = rig.run(programs, None, out_len=RESULT + 16, cycles=1 << 15, setup=setup, late=[(-1, CORE_LOCK + 16, 1)]).view(np.uint32)
            got = counts(rig)
        mine = np.arange(side, 32, 2)
        waited = (o[mine, RESULT // 4 + 1].astype(np.int64) - o[mine, RESULT // 4]) % (1 << 32) - (1 + bundles_between + 8)
        r.equal(f"{what}: cores that got to the end", int((o[mine, RESULT // 4 + 2] == MARK).sum()), 16)
        r.arrays(f"{what}: {event} events and cycles waited", got[mine, 0], waited)
        short = int(not (waited > 4).all())
        r.count(f"{what}: it waits", 1, short, [f"waited {int(waited.min())} cycles only"] if short else [])


# --- a lock of a tile that does not exist ----------------------------------------------------------------------------------------

@part
def unavailable_lock(r: Report) -> None:
    """An acq or a rel of a lock of a tile that does not exist (the west neighbour of the array's first column) raises "lock access to unavailable"."""
    west = 16  # the first id of the western neighbour's locks
    event = ("LOCK_ACCESS_TO_UNAVAILABLE", "lock stall", "lock acquire", "lock release")
    with Rig() as rig:
        for what, ins in (("acq", I("ACQ_mLockId_imm", id=west, s1="r31")), ("rel", I("REL_mLockId_imm", id=west, s1="r1"))):
            rig.run([alone([ins])] * 32, None, out_len=64, cycles=1 << 12, setup=[*counting([event] * 32), (-1, CORE_LOCK, 5)])
            r.arrays(f"{what} of a western lock: events of the unavailable lock (cores 0..3 are column 0)",
                     counts(rig)[:, 0], (np.arange(32) < 4).astype(np.int64))


# --- the cycle counter ----------------------------------------------------------------------------------------------------------------

class _FreeRunning(txn.Txn):
    """A transaction that leaves the timers of all cores but the last running."""

    FREE: ClassVar[set[int]] = {txn.tile_address(c, row, TIMER_CONTROL) for c, row in CORES[:31]}  # (the last core's timer ends the dispatch)

    def write32(self, addr: int, value: int) -> int:
        return 0 if addr in self.FREE else super().write32(addr, value)


def _until_overflow(k: int) -> bytes:
    """14 reads of the counter in as many bundles, again while the first high word equals the last."""
    head = isa.program([movx("p7", DM), 8 + k % 23], pad=False)
    head += bytes(-len(head) % 16)
    loop = [*(I(COUNTER, dst=f"l{i}") for i in range(14)), 1, I("NE", d0="r28", s0="r1", s1="r27"), I("JZ", s0="r28", i=len(head)), 5]
    code = head + isa.program([*loop, *(I(STORE, ptr="p7", src=f"r{i}", imm=4) for i in range(28)), 10, I("DONE"), 16], pad=False)
    return code + bytes(-len(code) % 16)


@part
def counter_overflow(r: Report) -> None:
    """mov l, cntr reads the two words of the 64-bit cycle counter as of one cycle, also while the low word overflows: consecutive reads differ by 1."""
    read = isa.program([I(COUNTER, dst="l0"), movx("p7", DM), 4, I(STORE, src="r0", ptr="p7", imm=4), I(STORE, src="r1", ptr="p7", imm=4), 10], pad=False)
    read += isa.program([I("J_lng", i=len(read)), 5], pad=False)
    spin = read + bytes(-len(read) % 16)
    transaction = txn.Txn
    with Rig() as rig:
        rig.run([spin] * 32, None, out_len=64)  # (every timer from 0)
        setattr(txn, "Txn", _FreeRunning)  # noqa: B010 (the Rig has no switch for this)
        try:
            cycles = 1 << 28
            for _ in range(100):  # (a timer stands while its tile is idle: dispatches bring it to 2^27 cycles before the overflow)
                now = rig.run([spin] * 32, None, out_len=64, cycles=cycles).view(np.uint32)
                left = (1 << 32) - int(now[0, 0]) - cycles  # (of core 0, at the end of this dispatch)
                if now[0, 1] or left <= 1 << 27:
                    break
                cycles = 1 << min(28, (left - (1 << 26)).bit_length() - 1)
            r.equal("the high word of the counter before the overflow", int(now[0, 1]), 0)
            o = rig.run([_until_overflow(k) for k in range(32)], None, out_len=256, cycles=1 << 28).view(np.uint32)
        finally:
            setattr(txn, "Txn", transaction)  # noqa: B010
    reads = o[:31, :28].reshape(31, 14, 2).astype(np.int64)
    values = reads[:, :, 1] << 32 | reads[:, :, 0]
    ran = reads[:, 0, 1] != reads[:, 13, 1]  # (else the core's loop saw the overflow between two of its passes)
    r.note(f"{int(ran.sum())} of 31 cores read across the overflow, the others between two passes of their loop")
    r.count("cores that read across the overflow", 1, int(not ran.any()), [] if ran.any() else ["none did"])
    r.arrays("14 reads in a row across the overflow: their steps", np.diff(values[ran], axis=1), np.ones((int(ran.sum()), 13), np.int64))
    r.equal("high words around the overflow", sorted({(int(a), int(b)) for a, b in reads[ran][:, [0, 13], 1]}), [(0, 1)])
