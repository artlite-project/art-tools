"""Many tests against the simulator. The NPU runs one batch at a time; the simulator, and whatever makes the tests, runs in a process per core of the processor.

    def make(item: str, rng: np.random.Generator) -> list[Job]:       # a function of the module: it runs in another process
        s = fuzz(blank(256), rng)                                     # a multiple of 16 tests; test i of a job is at place i % 16 of its core
        return [Job(I("VADD_8", d="x0", s1="x2", s2="x4"), s)]        # an instruction, a Case with its registers prepared, or bundles

    @part
    def sums(r: Report) -> None:
        sweep(r, make, ["a", "b"])                                    # after each test the whole state has to be the simulator's

Bundles are a list for ``isa.program``: instructions, lists of instructions (one bundle), numbers of empty cycles. They run in the cycle-level simulator;
an instruction or a Case is simulated alone. ``on_npu`` and ``expected`` are the two halves, for a part that compares something else."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

import numpy as np

from .. import isa
from ..isa.state import AT_V, BLOCK, DM, PER_CORE, blank, get, window
from ..npu.harness import run
from ..npu.rig import Rig
from ..sim import machine
from ..sim.pipeline import Core
from .cases import Case
from .report import Report, compare, describe_state, done
from .work import spread

COUNTER = "cntr"
Body = isa.I | Case | list


@dataclasses.dataclass
class Job:
    """``what`` runs on each row of ``states`` [n, BLOCK]. label: the name its tests are counted under (default: the instruction's)."""

    what: Body
    states: np.ndarray
    label: str = ""

    def __post_init__(self) -> None:
        n = len(self.states)
        if n % PER_CORE:  # (every job starts at place 0: the pointers in its states are for places 0, 1, ...)
            at = np.arange(n + -n % PER_CORE)
            at[n:] = at[n:] % PER_CORE if n >= PER_CORE else -1
            self.states = np.concatenate([self.states, blank(1)])[at]
        self.label = self.label or (self.what.name if isinstance(self.what, (isa.I, Case)) else "bundles")

    def snippets(self) -> list[bytes]:
        n, w = len(self.states), self.what
        if isinstance(w, Case):
            return [w.snippet(k) for k in range(n)] if w.sp else [w.snippet(0, [w.ins, second_read(w)] if COUNTER in w.asm else None)] * n
        return [isa.program([w] if isinstance(w, isa.I) else w, pad=False)] * n


def second_read(c: Case) -> isa.I:
    """The cycle counter is no part of a state: a second read one cycle later, into another register, tells its value."""
    return isa.I(c.name, dst=f"l{(int(str(c.ops['dst'])[1:]) + 5) % 16}")


def on_npu(jobs: Sequence[Job], rig: Rig | None = None) -> list[np.ndarray]:
    """The states after each job, one dispatch per 512 tests."""
    code, states = [x for j in jobs for x in j.snippets()], np.concatenate([j.states for j in jobs])
    if rig is None:
        with Rig() as rig:
            out = run(rig, code, states)
    else:
        out = run(rig, code, states)
    return np.split(out, np.cumsum([len(j.states) for j in jobs])[:-1])


def expected(job: Job, npu: np.ndarray) -> np.ndarray:
    """The simulator's states after a job. npu: the NPU's; it gives the cycle counter's value to an instruction that reads it."""
    c, s = job.what, job.states
    if isinstance(c, isa.I):
        return machine.run(c, s)
    if isinstance(c, list):
        return after_code(isa.program(c, pad=False), s, npu)
    if c.sp and isa.INS[c.name]["mnemonic"].startswith("padd"):  # (the snippet hands the new sp over in r31)
        x = machine.Machine(s)
        machine.OPS[c.name](x, machine.Ins(c.ins))
        x["r31"] = x.sp
        return x.s
    if COUNTER in c.asm:
        second = second_read(c)
        x = machine.Machine(s)
        x.cycles = get(npu, str(second.ops["dst"]), np.uint64) - np.uint64(1)
        machine.OPS[c.name](x, machine.Ins(c.ins))
        x[str(second.ops["dst"])] = x.cycles + np.uint64(1)
        return x.s
    sp = c.target - int(c.ops["imm"]) if c.sp and c.target is not None and "imm" in c.ops else None
    return machine.run(c.ins, s, 0, sp)


def simulate_code(code: bytes, s: np.ndarray, *, watch: list | None = None, banks: tuple[int, int] = (0, 0)) -> np.ndarray:
    """The states of up to 16 tests after ``code``, each at its place of the core. banks: the states of the even and the odd memory banks' arbiters at the
    start. watch: gets every memory access, (time, name, addresses, bytes)."""
    n = len(s)
    dm = np.zeros((n, 0x10000), np.uint8)
    base = window(np.arange(n)).astype(np.int64) - DM
    for k in range(n):
        dm[k, base[k]:base[k] + BLOCK] = s[k]
    c = Core(code + bytes(16), dm, state=s, banks=np.array(banks * 4))
    c.watch = watch
    c.sp = base + DM + BLOCK
    c.run(len(code))
    o = c.s.copy()
    for k in range(n):
        o[k, :AT_V] = c.dm[k, base[k]:base[k] + AT_V]
    return o


def after_code(code: bytes, s: np.ndarray, npu: np.ndarray) -> np.ndarray:
    """``simulate_code`` for any number of tests. What the arbiters' states are when a test starts is not known: of the nine possible results a test
    gets the one the NPU has, if one of them is."""
    out = np.empty_like(s)
    for i in range(0, len(s), PER_CORE):
        part, hw = s[i:i + PER_CORE], npu[i:i + PER_CORE]
        first = simulate_code(code, part)
        wrong = compare(hw, first)
        for banks in [(a, b) for a in range(3) for b in range(3)][1:]:
            if not wrong.any():
                break
            other = simulate_code(code, part, banks=banks)
            found = wrong & ~compare(hw, other)
            first[found] = other[found]
            wrong &= ~found
        out[i:i + PER_CORE] = first
    return out


Result = list[tuple[str, int, int, list[str]]]  # label, tests, different, differences


def judge(jobs: Sequence[Job], npu: Sequence[np.ndarray]) -> Result:
    out = []
    for j, h in zip(jobs, npu, strict=True):
        m = expected(j, h)
        wrong = np.flatnonzero(compare(h, m) | ~done(h))
        what = j.what.ins if isinstance(j.what, Case) else j.what if isinstance(j.what, isa.I) else text(j.what)
        out.append((j.label, len(h), len(wrong), [f"{what}: {describe_state(what, j.states[i], h[i], m[i])}" for i in wrong[:2]]))
    return out


def text(body: list) -> str:
    """Bundles as assembly."""
    one = lambda b: f"{b} cycles" if isinstance(b, int) else "{" + " | ".join(isa.text(i) for i in (b if isinstance(b, list) else [b])) + "}"
    return " ; ".join(one(b) for b in body)


def _group[T](job: tuple[Callable[[T, np.random.Generator], list[Job]], list[T], int]) -> Result:
    make, items, seed = job
    jobs = [j for x in items for j in make(x, np.random.default_rng([seed, *f"{make.__module__}.{getattr(make, '__qualname__', '')} {x}".encode()]))]
    return judge(jobs, on_npu(jobs)) if jobs else []


def sweep[T](r: Report, make: Callable[[T, np.random.Generator], list[Job]], items: Sequence[T], *, group: int = 1, workers: int | None = None) -> None:
    """make(item, rng) gives the jobs of an item, in another process; the same item gets the same random numbers in every run. group: items that share one use of
    the NPU, which costs 0.15 s (a group should have 2,000 to 16,000 tests). The results are counted by label."""
    todo = [(make, list(items[i:i + group]), r.seed) for i in range(0, len(items), group)]
    total: dict[str, list] = {}
    for part in spread(_group, todo, workers=workers):
        for label, n, bad, differences in part:
            t = total.setdefault(label, [0, 0, []])
            t[0] += n
            t[1] += bad
            t[2] += differences
    for label, (n, bad, differences) in total.items():
        r.count(label, n, bad, differences)
