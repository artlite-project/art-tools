"""The loop registers of a core that waits at a lock, read through the tile's registers: what no instruction can read, the fetch counter fc and the program
counter's own loop count lci, next to lc, ls, le and pc."""

from __future__ import annotations

from collections import Counter

import numpy as np

from ... import isa
from ...isa import I
from ...npu.rig import CORE_LOCK, STATUS, Rig
from ...sim.control_flow import Sequencer
from ..accesses import offsets
from ..code import NOP, Code, b, mark, movxm, program
from ..report import REGISTERS, Report, part
from ..work import spread

NAMES = {"pc": "CORE_PC", "fc": "CORE_FC", "ls": "CORE_LS", "le": "CORE_LE", "lc": "CORE_LC", "lci": "CORE_LCI"}
ACQ = I("ACQ_mLockId_imm", id=48, s1="r31")  # r31 = -1: takes 1 if the lock is at least 1
WAITS = 4  # bundles after the acq, at which the core stops
LIMIT = 400  # cycles of a program in the simulator
LOCK_STALL = 1 << 9  # of the core's status register


def make(rng: np.random.Generator) -> tuple[bytes, int]:
    """(program, how often its acq passes): a zero-overhead loop of 5 to 8 windows with one acq, one or two bundles in a window. Half the programs have two
    bundles in the last window (the program counter then runs apart from the fetch), half write lc in every pass, before or after the acq."""
    c = Code()
    c.add(*[mark(1, size=128)] * int(rng.integers(0, 6)))
    n, wild = int(rng.integers(5, 9)), rng.random() < 0.5
    sizes = [int(rng.choice([64, 128])) for _ in range(n)]
    body = [size for size in sizes for _ in range(128 // size)]
    at, writer = (int(k) for k in rng.choice(len(body), 2, replace=False))
    start = c.pc
    for k, size in enumerate(body):
        ins = [I("MOVX_alu_cg", dst="lc", i=int(rng.integers(1, 9)))] if k == writer and wild else [ACQ] if k == at else None
        c.add(isa.bundle(ins, size) if ins else mark(2, size=size))
    end = c.pc - 16
    c.add(*[mark(4, size=128)] * 8)
    count = int(rng.integers(1, 9))
    lead = [movxm("ls", start), movxm("le", end), movxm("lc", count), NOP, NOP]
    return program(c, {"r31": 0xFFFFFFFF}, lead=lead), int(rng.integers(0, count))


def expected(code: bytes, passes: int) -> dict[str, int] | None:
    """The registers of a core that waits at the acq after ``passes`` ones that did not, by ``control_flow.Sequencer``; None if the loop ends before."""
    seq, stop, out = Sequencer(code), None, {}
    while seq.cycle < LIMIT:
        pc, raw = seq.issue()
        for i in isa.decode(raw, count=1)[0][2]:
            assert i is not None
            if i.name in ("MOVXM", "MOVX_alu_cg") and i.ops["dst"] in seq.regs:
                seq.write(str(i.ops["dst"]), int(i.ops["i"]))
            elif i.name == "J_lng":
                seq.jump(int(i.ops["i"]))
            elif i.name == ACQ.name:
                passes -= 1
                if passes < 0 and stop is None:
                    stop = seq.cycle + WAITS
        if seq.cycle == stop:
            out = {"pc": pc, "fc": seq.fc, "ls": seq.regs["ls"], "le": seq.regs["le"], "lc": seq.regs["lc"]}
        seq.retire()
        if stop is not None and seq.cycle == stop + 2:
            written = [value for at, reg, value in seq.pc_writes if reg == "lc" and at == seq.cycle]
            return out | {"lci": (written or [seq.pc_loop["lc"]])[0]}  # (what was issued before the stop finishes during the wait)
    return None


def cases_of(job: tuple[int, int, int]) -> list[tuple[bytes, int, dict[str, int]]]:
    seed, k, n = job
    rng = np.random.default_rng([seed, k])
    out = []
    while len(out) < n:
        code, passes = make(rng)
        if (want := expected(code, passes)) is not None:
            out.append((code, passes, want))
    return out


@part(needs=REGISTERS)
def waiting_cores(r: Report) -> None:
    """pc, fc, ls, le, lc and lci of a core that waits in a loop are those of the sequencing rules: lci, the program counter's count, runs ahead of lc."""
    total = r.pick(2048, 128)
    cases = [c for batch in spread(cases_of, [(r.seed, k, total // 16) for k in range(16)]) for c in batch]
    regs = offsets("CORE_MODULE")
    idle = (b(I("DONE")) + NOP * 14)[:32]
    wrong: Counter = Counter()
    bad, apart, waiting = [], 0, 0
    with Rig() as rig:
        for at in range(0, total, 32):
            some = cases[at:at + 32]
            rig.run([c for c, _, _ in some], np.zeros((len(some), 64), np.uint8), out_len=64, cycles=1 << 12, leave=True,
                    setup=[(k, CORE_LOCK, passes) for k, (_, passes, _) in enumerate(some)])
            for k, (_, passes, want) in enumerate(some):
                got = {name: rig.reg(k, regs[f"CORE_MODULE:{reg}"]) for name, reg in NAMES.items()}
                waiting += bool(rig.reg(k, STATUS) & LOCK_STALL)
                differ = [name for name in got if got[name] != want[name]]
                wrong.update(differ)
                apart += want["lc"] != want["lci"]
                if differ:
                    bad.append(f"program {at + k} (the acq passes {passes} times): " + ", ".join(f"{x} {got[x]:#x}, expected {want[x]:#x}" for x in differ))
            rig.run([idle] * 32, None, out_len=64, setup=[(-1, CORE_LOCK, 63)])  # (a waiting request outlives the reset: served now)
    r.equal("cores that wait at the lock", waiting, total)
    r.count("waiting cores: pc, fc, ls, le, lc, lci", total, len(bad), bad)
    r.count("cores in which lci and lc differ", 1, int(not apart), [] if apart else ["none: lci is not shown to be a count of its own"])
    r.note(f"lci differs from lc in {apart} of {total} cores{'; registers that differ: ' + str(dict(wrong)) if wrong else ''}")
