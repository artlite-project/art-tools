"""``lda.tm`` and ``st.tm``: a core reads and writes registers of its own tile over its processor bus, at core address 0x80000 + the register's offset.

The register of the tests is Performance_Counter0 (with Performance_Counter1 as a second one), which counts nothing while no event starts it, and
Timer_Low. The bus is off in a new hardware context, a core's reset keeps its state: the host switches it (bit 0 of Core_Processor_Bus)."""

from __future__ import annotations

import collections

import numpy as np

from ... import isa
from ...isa.state import BLOCK, PER_CORE, put
from ...npu.harness import run
from ...npu.rig import DM, Rig
from ...sim.pipeline import STORE_AT, Core, store_time
from ..accesses import BUS, TM
from ..code import COUNTER, EXIT, NOP, REGS_AT, TRACE, TRACE_WORDS, Code, I, b, movxm, program, run_traced
from ..leaves import leaves_of, random_state
from ..report import Report, part
from ..sweep import Job, judge
from ..work import spread
from .memory_order import aim, memory_state, plain

CONTROL0 = 0x31500  # Performance_Control0: 0, the counters 0 and 1 start and stop on no event
TIMER_LOW, COUNTER0, COUNTER1 = 0x340F8, 0x31520, 0x31524
ON = [(-1, BUS, 1), (-1, CONTROL0, 0)]
FORMS = [n for n in isa.INS if n.startswith(("LDA_TM_", "ST_TM_"))]
EMPTY = 0x5A5A5A5A
N = [NOP]
BROKEN = {"sp", "lc", "ls", "le", "CORE_ID"}  # as a plain operand they break the test's own code


# --- every address form, on whole states ---------------------------------------------------------------------------------

def _form_job(name: str, rng: np.random.Generator) -> Job:
    """16 tests of one choice of operands. The address is Performance_Counter0's: a store there and a load of it, one of them the tested one."""
    while True:
        ops = isa.random_ops(name, rng)
        if not BROKEN & {str(v) for k, v in ops.items() if k != "src"} and ops.get("src") != "sp":
            break
    load = name.startswith("LDA")
    s = np.concatenate([random_state(rng) for _ in range(PER_CORE)])  # (address registers of 20 bits, as they read back)
    n = len(s)
    signed = lambda: rng.integers(-(1 << 19), 1 << 19, n)
    target = TM + COUNTER0
    address = np.full(n, target, np.int64)
    mod = str(ops.get("mod", ops.get("dj", "0")))
    k = int("".join(c for c in mod.split("_")[0] if c.isdigit()))
    if name.endswith("_idx"):
        dj = signed() & -4
        put(s, f"dj{k}", dj.astype(np.int32).view(np.uint32))
        address -= dj
    elif name.endswith("_idx_imm"):
        address -= int(ops["imm"])
    elif name.endswith(("_2D", "_3D")):
        for j in [k] if name.endswith("_2D") else [k, k + 4]:  # small sizes, counters at their end: the pointer takes every step
            size = np.where(rng.random(n) < 0.8, rng.integers(0, 4, n), rng.integers(0, 1 << 20, n))
            near = np.clip(size + rng.integers(-1, 2, n), 0, (1 << 20) - 1)
            put(s, f"dn{j}", size.astype(np.uint32))
            put(s, f"dc{j}", np.where(rng.random(n) < 0.7, near, rng.integers(0, 1 << 20, n)).astype(np.uint32))
    ptr = str(ops["ptr"])
    put(s, ptr, (address & 0xFFFFF).astype(np.uint32))
    other = str(rng.choice([f"p{i}" for i in range(8) if f"p{i}" not in (ptr, str(ops.get("dst")))]))
    put(s, other, np.full(n, target, np.uint32))
    tested = I(name, **ops)
    if load:
        value = str(rng.choice([f"r{i}" for i in range(32)]))
        body = [I("ST_TM_idx_imm", src=value, ptr=other, imm=0), 8, tested]
    else:
        value = str(rng.choice([f"r{i}" for i in range(32) if f"r{i}" != str(ops["src"])]))
        body = [tested, 8, I("LDA_TM_idx_imm", dst=value, ptr=other, imm=0)]
    return Job(body, s, name)


def _form(job: tuple[str, int, int]) -> list:
    name, choices, seed = job
    rng = np.random.default_rng([seed, *name.encode()])
    jobs = [_form_job(name, rng) for _ in range(choices)]
    with Rig() as rig:
        out = run(rig, [x for j in jobs for x in j.snippets()], np.concatenate([j.states for j in jobs]), setup=ON)
    return judge(jobs, np.split(out.reshape(-1, BLOCK), len(jobs)))


@part
def address_forms(r: Report) -> None:
    """All 12 address forms of lda.tm and st.tm reach the register that their address says, and step pointers and counters as other loads and stores do."""
    for result in spread(_form, [(name, r.pick(128, 4), r.seed) for name in FORMS]):
        for name in dict.fromkeys(x[0] for x in result):
            rows = [x for x in result if x[0] == name]
            r.count(name, sum(x[1] for x in rows), sum(x[2] for x in rows), [d for x in rows for d in x[3]])


# --- programs that leave a trace of values ---------------------------------------------------------------------------------

def _st(src: str) -> bytes:
    """Appends a register to the trace."""
    return b(I("ST_dms_sts_pstm_nrm_imm", src=src, ptr="p0", imm=4))


def _cntr(dst: str) -> bytes:
    return b(I(COUNTER, dst=dst))


def _lda(dst: str, ptr: str) -> I:
    return I("LDA_TM_idx_imm", dst=dst, ptr=ptr, imm=0)


def _sta(src: str, ptr: str) -> I:
    return I("ST_TM_idx_imm", src=src, ptr=ptr, imm=0)


def _finish(c: Code) -> bytes:
    c.add(*[NOP] * 12, b(I("J_lng", i=EXIT)), *[NOP] * 5)
    return program(c)


def _timed(body: list[bytes]) -> bytes:
    """p2: Timer_Low, p3: Performance_Counter0 (it holds 0x1111), p4: data memory. r24 and r26 are the cycle counter's reads (l12, l13)."""
    c = Code()
    c.add(movxm("p2", TM + TIMER_LOW), movxm("p3", TM + COUNTER0), movxm("p4", DM + 0x3800), movxm("r24", 0), movxm("r26", 0), movxm("r8", 0x1111),
          *[movxm(f"r{9 + i}", 0x1111 * (i + 2)) for i in range(7)], *N * 8, b(_sta("r8", "p3")), *N * 9, *body)
    return _finish(c)


Outcome = tuple[tuple[int, ...], int, int]  # the trace, the cycle counter's first read, the cycles between the two


def _simulate(code: bytes) -> Outcome:
    dm = np.zeros((1, 0x10000), np.uint8)
    dm[0, TRACE:TRACE + 4 * TRACE_WORDS].view(np.uint32)[:] = EMPTY
    c = Core(code, dm)
    c.run()
    w = c.dm[0].view(np.uint32)
    z = int(np.flatnonzero(w[TRACE // 4:] == EMPTY)[0])
    first, second = int(w[REGS_AT // 4 + 5]), int(w[REGS_AT // 4 + 7])
    return tuple(w[TRACE // 4:TRACE // 4 + z].tolist()), first, second - first


def _outcomes(programs: list[bytes], *, timer: frozenset[int] = frozenset()) -> tuple[list[Outcome], list[Outcome]]:
    """What the NPU and the cycle simulator give for each program; ``timer``: the programs whose trace holds values of the timer, which count here
    from the program's first read of the cycle counter. An lda.tm takes a cycle or two more about once in 1,000: each program runs on three cores and
    the outcome of the majority counts."""
    def relative(k: int, o: Outcome) -> Outcome:
        return (tuple(v - o[1] for v in o[0]) if k in timer else o[0]), 0, o[2]
    with Rig() as rig:
        runs = run_traced([p for p in programs for _ in range(3)], rig=rig, setup=ON, empty=EMPTY)
    assert len(runs) == 3 * len(programs)
    hw = []
    for k in range(len(programs)):
        three = [relative(k, (tuple(x["trace"]), x["r"][0], x["r"][2] - x["r"][0]) if x["done"] else ((), 0, -1)) for x in runs[3 * k:3 * k + 3]]
        hw.append(collections.Counter(three).most_common(1)[0][0])
    return hw, [relative(k, o) for k, o in enumerate(spread(_simulate, programs))]


def _same(r: Report, names: list[str], hw: list[Outcome], sim: list[Outcome]) -> None:
    wrong = [f"{n}: NPU trace {[hex(v) for v in h[0]]}, {h[2]} cycles, the cycle simulator {[hex(v) for v in s[0]]}, {s[2]} cycles"
             for n, h, s in zip(names, hw, sim, strict=True) if h != s]
    r.count("as the cycle simulator", len(names), len(wrong), wrong)


@part
def timer(r: Report) -> None:
    """lda.tm of Timer_Low returns what the cycle counter reads in its bundle, plus 2: the register is read 2 cycles after mov from cntr reads it."""
    rows = (1, 2, 4, 8)
    names = [f"{k} lda.tm of Timer_Low in a row" for k in rows]
    programs = [_timed([_cntr("l12"), *[b(_lda(f"r{i}", "p2")) for i in range(k)], _cntr("l13"), *N * 9, *[_st(f"r{i}") for i in range(k)]]) for k in rows]
    hw, sim = _outcomes(programs, timer=frozenset(range(len(programs))))
    for k, name, h in zip(rows, names, hw, strict=True):  # (lda.tm i is bundle i + 1 after the first read of cntr)
        r.equal(f"{name}: the timer minus the first cntr", list(h[0]), [i + 1 + 2 for i in range(k)])
        r.equal(f"{name}: cycles from cntr to cntr", h[2], k + 1)
    _same(r, names, hw, sim)


@part
def result_latency(r: Report) -> None:
    """A register that lda.tm loads holds the old value for the bundles up to 6 cycles later and the new one from 7 on, as the documented operand cycle."""
    cycle = isa.cycles("LDA_TM_idx_imm", {"dst": "r1", "ptr": "p3", "imm": 0})["dst"][0]
    r.equal("the documented cycle of the destination", cycle, 7)
    distances = list(range(1, 10))
    names = [f"r1 read {d} bundles after lda.tm r1" for d in distances]
    programs = [_timed([movxm("r1", 7), *N * 9, b(_lda("r1", "p3")), *N * (d - 1), b(I("MOV_alu_mv_mv_mv_scl", dst="r2", src="r1")), *N * 9, _st("r2"), _st("r1")])
                for d in distances]
    hw, sim = _outcomes(programs)
    r.arrays("the value read, and the value at the end", np.array([[*h[0], 0, 0][:2] for h in hw]), np.array([[7 if d < 7 else 0x1111, 0x1111] for d in distances]),
             lambda k: names[k])
    _same(r, names, hw, sim)


@part
def order(r: Report) -> None:
    """lda.tm sees what st.tm wrote one or more bundles before it; beside the st.tm in one bundle, or before it, it sees the old value."""
    names, programs, expected = [], [], []
    for d in range(6):
        s, l = _sta("r9", "p3"), _lda("r1", "p3")
        names.append(f"lda.tm {d} bundles after st.tm")
        programs.append(_timed([*([b(s, l)] if d == 0 else [b(s), *N * (d - 1), b(l)]), *N * 9, _st("r1")]))
        expected.append(0x1111 if d == 0 else 0x2222)
        if d:
            names.append(f"lda.tm {d} bundles before st.tm")
            programs.append(_timed([b(l), *N * (d - 1), b(s), *N * 9, _st("r1")]))
            expected.append(0x1111)
    hw, sim = _outcomes(programs)
    r.arrays("the value that lda.tm reads", np.array([h[0][0] if h[0] else -1 for h in hw]), np.array(expected), lambda k: names[k])
    _same(r, names, hw, sim)


@part
def no_stall(r: Report) -> None:
    """lda.tm and st.tm take one cycle each and never hold back a core: in a row, before a vector load and beside a load or a store of data memory."""
    names, programs, cycles = [], [], []

    def add(name: str, body: list[bytes], expected: int) -> None:
        names.append(name)
        programs.append(_timed([_cntr("l12"), *body, _cntr("l13")]))
        cycles.append(expected)
    for k in (1, 2, 4, 8):
        add(f"{k} lda.tm in a row", [b(_lda(f"r{i}", "p3")) for i in range(k)], k + 1)
        add(f"{k} st.tm in a row", [b(_sta(f"r{i + 8}", "p3")) for i in range(k)], k + 1)
    vldb = I("VLDB_dmw_ldb_idx_imm", dst="wl0", ptr="p4", imm=0)
    for d in range(4):
        for what, x in (("lda.tm", _lda("r1", "p2")), ("st.tm", _sta("r9", "p3"))):
            add(f"{what} and a vldb {d} bundles later", [b(x, vldb)] if d == 0 else [b(x), *N * (d - 1), b(vldb)], d + 2)
    add("lda.tm beside a store of data memory", [b(_lda("r1", "p2"), I("ST_dms_sts_idx_imm", src="r9", ptr="p4", imm=0))], 2)
    add("st.tm beside a load of data memory", [b(_sta("r9", "p3"), I("LDA_dms_lda_idx_imm", dst="r1", ptr="p4", imm=0))], 2)
    hw, sim = _outcomes(programs)
    r.arrays("cycles from cntr to cntr", np.array([h[2] for h in hw]), np.array(cycles), lambda k: names[k])
    _same(r, names, hw, sim)


@part
def operand_cycles(r: Report) -> None:
    """lda.tm and st.tm read every address register in their first cycle and write the stepped pointer and counters in it: a move sees them a bundle later."""
    a, z = TM + COUNTER0, TM + COUNTER1
    start = {"p2": a, "m0": 0x100, "dn0": 3, "dj0": 0x40, "dc0": 1, "m4": 0x3000, "dn4": 2, "dj4": 0x500, "dc4": 1}
    mv = lambda d, s: I("MOV_alu_mv_mv_mv_scl", dst=d, src=s)
    forms: dict[str, dict] = {"idx_imm": {"imm": 0}, "idx": {"dj": "dj0"}, "pstm_nrm_imm": {"imm": 16}, "pstm_nrm": {"mod": "m0"}, "2D": {"mod": "d0"},
                              "3D": {"mod": "d0_3d"}}
    sets = {"idx": {"dj0": z - a}, "pstm_nrm": {"m0": 0x200}, "2D": {"m0": 0x200, "dn0": 1, "dj0": 0x80, "dc0": 3},
            "3D": {"m0": 0x200, "dn0": 1, "dj0": 0x80, "dc0": 3, "dn4": 1, "dj4": 0x900, "dc4": 2}}
    tests = []  # (instruction, what is moved, distance, registers at the start, the value moved in, the bundles)
    for head, end in (("LDA_TM_", {"dst": "r1"}), ("ST_TM_", {"src": "r9"})):
        for form, ops in forms.items():
            ins = I(head + form, ptr="p2", **ops, **end)
            regs = dict(start, dj0=0) if form == "idx" else start
            for reg, new in {"p2": z, **sets.get(form, {})}.items():
                low = {"dc0": 3} if form == "3D" and reg in ("dn4", "dj4", "dc4") else {"dc0": 3, "dc4": 2} if reg == "m0" and form != "pstm_nrm" else {}  # so that it counts
                for d in range(-1, 3):
                    w = mv(reg, "r20")
                    body = [b(ins, w)] if d == 0 else [b(w), *N * (d - 1), b(ins)] if d > 0 else [b(ins), *N * (-d - 1), b(w)]
                    tests.append((head + form, f"write of {reg}", d, {**regs, **low}, new, body))
            for reg in ["p2"] * (form not in ("idx", "idx_imm")) + ["dc0"] * (form in ("2D", "3D")) + ["dc4"] * (form == "3D"):
                for d in range(3):
                    m = mv("r21", reg)
                    tests.append((head + form, f"read of {reg}", d, {**regs, **({"dc0": 3} if reg == "dc4" else {})}, 0, [b(ins, m)] if d == 0 else [b(ins), *N * (d - 1), b(m)]))
    if r.quick:
        tests = [t for t in tests if t[0].endswith(("pstm_nrm", "3D")) and t[1].endswith(("p2", "dc4"))]
    programs = []
    for *_, regs, new, body in tests:
        c = Code()
        c.add(movxm("p3", a), movxm("p4", z), movxm("r8", 0x1111), movxm("r9", 0x3333), movxm("r10", 0x2222), movxm("r20", new), movxm("r21", 0), movxm("r1", 0),
              movxm("r24", 0), movxm("r26", 0), *[movxm(q, v) for q, v in regs.items()], *N * 8, b(_sta("r8", "p3")), *N * 9, b(_sta("r10", "p4")), *N * 9, *body,
              *N * 9, _st("r1"), _st("r21"), _st("p2"), _st("dc0"), _st("dc4"), b(_lda("r2", "p3")), *N * 9, b(_lda("r3", "p4")), *N * 9, _st("r2"), _st("r3"))
        programs.append(_finish(c))
    hw, sim = _outcomes(programs)
    names = [f"{name}, {what}, {d} bundles before" if d >= 0 else f"{name}, {what}, {-d} bundles behind" for name, what, d, *_ in tests]
    _same(r, names, hw, sim)
    lines: dict[tuple[str, str], list] = {}
    for (name, what, d, *_), h in zip(tests, hw, strict=True):
        lines.setdefault((name, what), []).append((d, h[0]))
    for (name, what), v in lines.items():
        change = [v[i][0] for i in range(1, len(v)) if v[i][1] != v[i - 1][1]]
        # a post-modified pointer written in the instruction's own bundle meets the step: that is a third outcome
        expected = [0, 1] if what == "write of p2" and not name.endswith(("idx", "idx_imm")) else [1]
        r.equal(f"{name}, {what}: the distances at which the outcome changes", change, expected)


@part
def bus_off(r: Report) -> None:
    """With the bus off (bit 0 of Core_Processor_Bus is 0) a core stops at lda.tm or st.tm and nothing is accessed; with the bus on it goes on."""
    def prog(*access: bytes) -> bytes:
        c = Code()
        c.add(movxm("p2", TM + TIMER_LOW), movxm("p3", TM + COUNTER0), movxm("r8", 0x2222), movxm("r1", 7), movxm("r24", 0), movxm("r26", 0), *N * 8, _st("r8"),
              _cntr("l12"), *access, _cntr("l13"), *N * 9, _st("r1"))
        return _finish(c)
    read = Code()
    read.add(movxm("p3", TM + COUNTER0), *N * 8, b(_lda("r1", "p3")), *N * 9, _st("r1"))
    counter = _finish(read)
    with Rig() as rig:
        for what, p in (("lda.tm", prog(b(_lda("r1", "p2")))), ("st.tm", prog(b(_sta("r8", "p3"))))):
            for n, on in enumerate((1, 0, 1)):
                name = f"{what}, {('first', 'then', 'again')[n]} with the bus {'on' if on else 'off'}"
                o = run_traced([p], rig=rig, setup=[(0, BUS, on), (0, CONTROL0, 0), (0, COUNTER0, 0x1234)], empty=EMPTY)[0]
                after = run_traced([counter], rig=rig, setup=[(0, BUS, 1)], empty=EMPTY)[0]
                r.equal(f"{name}: the program ends", o["done"], bool(on))
                r.equal(f"{name}: words that it stored (the mark, then r1)", len(o["trace"]), 2 if on else 1)
                r.equal(f"{name}: Performance_Counter0 afterwards", after["trace"], [0x2222 if on and what == "st.tm" else 0x1234])
                if on:
                    r.equal(f"{name}: cycles from cntr to cntr", o["r"][2] - o["r"][0], 2)
                    r.equal(f"{name}: r1 is not 7 any more" if what == "lda.tm" else f"{name}: r1 is still 7", o["trace"][-1:] != [7], what == "lda.tm")


# --- what it shares with other instructions ------------------------------------------------------------------------------------

BANK = 0x31520  # Performance_Counter0 to 3 lie in one 16-byte line: with every OR of their addresses a test stays on them
WORDS = [f"r{k}" for k in range(16, 20)]


def _place(s: np.ndarray, rng: np.random.Generator, ins: str, k: int) -> I:
    """A random form of ``ins`` with pointer and modifier k (p{k}, m{k}, d{k}) on one of the four counters."""
    ops: dict = {"ptr": f"p{k}"}
    n, step = len(s), 4 * rng.integers(0, 4, len(s))
    base = TM + BANK + 4 * rng.integers(0, 4, n)
    if ins.endswith("_idx_imm"):
        ops["imm"] = 4 * int(rng.integers(-8, 8))
        base = base - ops["imm"]
    elif ins.endswith("_idx"):
        ops["dj"] = f"dj{k}"
        dj = 4 * rng.integers(-64, 64, n)
        put(s, f"dj{k}", dj.astype(np.int32).view(np.uint32))
        base = base - dj
    elif ins.endswith("_imm"):
        ops["imm"] = 4 * int(rng.integers(-8, 8))
    else:
        ops["mod"] = {"2D": f"d{k}", "3D": f"d{k}_3d"}.get(ins[-2:], f"m{k}")
        put(s, f"m{k}", step.astype(np.uint32))
    put(s, f"p{k}", (base & 0xFFFFF).astype(np.uint32))
    return I(ins, **ops, **({"dst": "r20"} if ins.startswith("LDA") else {"src": "r21"}))


def _counters(body: list) -> list:
    """The four counters are written before ``body`` and read after it."""
    before = [I("ST_TM_idx_imm", src=w, ptr="p7", imm=4 * k) for k, w in enumerate(WORDS)]
    return [*before, 8, *body, 12, *[I("LDA_TM_idx_imm", dst=f"r{k}", ptr="p7", imm=4 * k) for k in range(4)], 8]


def _states(rng: np.random.Generator) -> np.ndarray:
    s = np.concatenate([random_state(rng) for _ in range(PER_CORE)])[:PER_CORE]
    put(s, "p7", np.full(len(s), TM + BANK, np.uint32))
    return s


def _run_jobs(jobs: list[Job]) -> list:
    with Rig() as rig:
        out = run(rig, [x for j in jobs for x in j.snippets()], np.concatenate([j.states for j in jobs]), setup=ON)
    return judge(jobs, np.split(out.reshape(-1, BLOCK), len(jobs)))


def _both(job: tuple[str, str, int, int]) -> list:
    load, store, choices, seed = job
    rng, jobs = np.random.default_rng([seed, *f"{load} {store}".encode()]), []
    for _ in range(choices):
        s = _states(rng)
        jobs.append(Job(_counters([[_place(s, rng, load, 2), _place(s, rng, store, 3)]]), s, f"{load} beside {store}"))
    return _run_jobs([*jobs, Job(_counters([]), _states(rng), f"{load} beside {store}")])  # (the host polls the last core: ``order_under_a_poll``)


@part
def one_set_of_address_lines(r: Report) -> None:
    """An lda.tm and an st.tm in one bundle both use the OR of their two addresses, offsets included: the store writes that register and the load returns its old
    value. The pointers and counters step as alone."""
    jobs = [(a, b, r.pick(31, 4), r.seed) for a in FORMS for b in FORMS if a.startswith("LDA") and b.startswith("ST")]
    for result in spread(_both, jobs):
        for label, n, bad, differences in result:
            r.count(label.split(" beside ")[1], n, bad, differences)


@part
def order_under_a_poll(r: Report) -> None:
    """While the host polls a register of the tile, an lda.tm waits now and then. If an st.tm to the same register is in its bundle, it then reads after that one:
    the new value, not the old one. ``Rig`` polls the timer of the last core that it starts, and no other core."""
    rows, row, repeats = 24, 7, 8

    def program_after(lead: int) -> bytes:  # (rows of 7 pairs, one a cycle; r8 and r9, 0x1111 and 0x2222, are stored in turn)
        body = [NOP] * (3 * lead)
        for k in range(rows):
            body += [*[b(_lda(f"r{j}", "p3"), _sta(f"r{9 - (k * row + j) % 2}", "p3")) for j in range(row)], *N * 7, *[_st(f"r{j}") for j in range(row)]]
        return _timed(body)
    fresh, other = [0, 0], [0, 0]
    old = np.array([0x1111 * (1 + k % 2) for k in range(rows * row)])
    with Rig() as rig:
        for lead in range(repeats):
            code = program_after(lead)
            for at, x in enumerate(run_traced([code, code], rig=rig, setup=ON, empty=EMPTY)):
                got = np.array(x["trace"])
                fresh[at] += int((got == 0x3333 - old).sum())
                other[at] += int(((got != old) & (got != 0x3333 - old)).sum())
    r.equal("values that are neither the old nor the new one", other, [0, 0])
    r.equal("new values on a core that is not polled", fresh[0], 0)
    r.equal(f"new values on the polled core, in {repeats * rows * row} pairs: some", fresh[1] > 0, True)


def _line(reg: str, *, store: bool = False) -> I:
    return I("VST_dmx_sts_x_idx_imm", ptr="p6", imm=0, src=reg) if store else I("VLDA_dmx_lda_x_idx_imm", ptr="p6", imm=0, dst=reg)


LATE = [n for n in isa.INS if n.startswith(("VST_", "ST_s", "ST_2D_s", "ST_3D_s")) and store_time(n) > STORE_AT]


def _late(job: tuple[str, int, int]) -> list:
    """A late store, and an st.tm or a vmov to mcd that leaves the st slot in the cycle in which the store writes. Half of the st.tm have an lda.tm in their bundle."""
    name, choices, seed = job
    rng, jobs = np.random.default_rng([seed, *name.encode()]), []
    apart = store_time(name) - STORE_AT
    for k in range(choices):
        c = plain(name, "p3", rng)
        s = memory_state([c], rng)
        aim(s, c, 256, rng)
        named = BANK - 0x100 * (k % 6 == 0)  # (the OR of this and of the lda.tm's address is BANK again)
        put(s, "p7", np.full(len(s), TM + BANK, np.uint32))
        put(s, "p5", np.full(len(s), TM + named, np.uint32))
        put(s, "crMCDEn", np.zeros(len(s), np.uint32))
        other = [I("ST_TM_idx_imm", src="r21", ptr="p5", imm=4), I("VMOV_st_mv_mcd_x", src=f"x{int(rng.integers(10))}"), I("VMOV_st_mv_mcd_bm", src=f"bm{'lh'[k & 1]}{'lh'[k >> 1 & 1]}{int(rng.integers(5))}")][k % 3]
        d = apart if k < choices - 3 else apart + (-1, 1, 2)[k % 3]  # (the last three: beside that distance)
        beside = [I("LDA_TM_idx_imm", dst="r22", ptr="p7", imm=int(rng.integers(4)) * 4), other] if named != BANK else other
        if {"p5", "p7", "r21", "r22"} & {str(v) for v in c.ops.values()} or any(leaves_of("x10") & leaves_of(v) for v in c.ops.values() if isinstance(v, str)):
            continue
        body = [c.ins, *[d - 1] * (d > 1), beside]
        put(s, "p6", np.full(len(s), DM + (named & 0xFFC0), np.uint32))  # the line of data memory that an st.tm of the counters names; it is another test's
        body = [_line("x10"), 9, _line("x8", store=True), 9, *body, 9, _line("x11"), 9, _line("x10", store=True), I("VMOV_alu_mv_mv_x", dst="x10", src="x8"), 3]
        jobs.append(Job([*_counters([])[:5], *body, 12, I("LDA_TM_idx_imm", dst="r20", ptr="p7", imm=4), 8], s, "lda.tm | st.tm" if named != BANK else "st.tm" if k % 3 == 0 else "vmov mcd"))
    return _run_jobs(jobs)


@part
def late_stores(r: Report) -> None:
    """A vst.srs, a push or a flush writes the memory 1 to 3 cycles later than an st, an st.s8 or st.s16 6 cycles later. If an st.tm leaves the st slot in that cycle, the
    store writes at the address of the st.tm in data memory: a vector store its data, a byte or halfword store the word of the st.tm, which comes the way of an st's.
    A vmov to mcd there gives a vector store its data, but not a byte or halfword store, whose word comes another way. The st.tm and the vmov, issued last, are done as
    alone. An lda.tm in the bundle of the st.tm changes the register's address, but not the one that the store gets."""
    for name, result in zip(LATE, spread(_late, [(n, r.pick(27, 9), r.seed) for n in LATE]), strict=True):
        for label, n, bad, differences in result:
            r.count(f"{label}, {'vector' if name.startswith('V') else 'byte and halfword'} stores", n, bad, differences)
