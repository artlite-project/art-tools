"""Results of the simulator that were equal to the NPU's (Strix Halo) when they were written: hashes, and for one instruction of each page the bytes that changed.

    python tests/recorded.py          # writes tests/data/ again: only after ``art-tools check core/`` has found the new results equal to the NPU's"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import numpy as np

from arttools import isa
from arttools.checks.cases import RUNNABLE, Case
from arttools.checks.fuzz import fuzz
from arttools.checks.sweep import simulate_code
from arttools.isa.state import PER_CORE, blank
from arttools.sim import machine

DATA = Path(__file__).parent / "data"
CHOICES, TESTS = 4, 32


def digest(*parts: object) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else np.ascontiguousarray(p).tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
    return h.hexdigest()[:16]


@functools.lru_cache(None)
def pool() -> np.ndarray:
    """States that favour the corners of the number formats; the tests draw from them."""
    return fuzz(blank(1024), np.random.default_rng(4710))


def draw(rng: np.random.Generator, n: int) -> np.ndarray:
    return pool()[rng.choice(len(pool()), n, replace=False)]


def instruction(name: str) -> tuple[list[Case], np.ndarray, np.ndarray]:
    """Operand choices, the states before and after: [CHOICES * TESTS, BLOCK]."""
    rng = np.random.default_rng([4711, *name.encode()])
    cases, before, after = [], [], []
    for _ in range(CHOICES):
        s = draw(rng, TESTS)
        c = Case(name, rng=rng)
        c.prepare(s, 0)
        if name in machine.SETUP:
            machine.SETUP[name](c, s, rng)
        m = machine.Machine(s, 0, c.target - int(c.ops["imm"]) if c.sp and c.target is not None and "imm" in c.ops else None)
        m.cycles = np.arange(TESTS, dtype=np.uint64) + np.uint64(1 << 33)
        machine.OPS[name](m, machine.Ins(c.ins))
        cases.append(c)
        before.append(s)
        after.append(m.s)
    return cases, np.concatenate(before), np.concatenate(after)


def instructions() -> list[str]:
    machine.load_all()
    return [n for n in RUNNABLE if n in machine.OPS]


def bundles(number: int) -> tuple[bytes, np.ndarray]:
    """A random sequence of 12 bundles without memory accesses, whose results overlap in every way, and 16 states."""
    rng = np.random.default_rng([4712, number])
    names = [n for n in instructions() if "[" not in isa.INS[n]["asm"] and "cntr" not in n and "sp" not in isa.INS[n]["asm"] and not n.startswith("NOP")]
    out: list[list[isa.I]] = []
    while len(out) < 12:
        b: dict[str, isa.I] = {}
        for _ in range(int(rng.integers(1, 4))):
            c = Case(names[int(rng.integers(len(names)))], rng=rng)
            if {str(v) for v in c.ops.values()} & {"sp", "lc", "ls", "le", "lr", "CORE_ID"}:
                continue
            try:
                isa.bundle([*(i for s, i in b.items() if s != c.ins.slot), c.ins])
            except (ValueError, AssertionError):
                continue
            b[c.ins.slot] = c.ins
        if b:
            out.append(list(b.values()))
    return isa.program(out, pad=False), draw(rng, PER_CORE)


def record() -> None:
    DATA.mkdir(exist_ok=True)
    hashes, pages, at, value = {}, {}, [], []
    for name in instructions():
        cases, before, after = instruction(name)
        hashes[name] = [digest(before, *(str(c.ins) for c in cases)), digest(after)]
        if (page := isa.INS[name]["page"]) not in pages:
            pages[page] = [name, len(at)]
            changed = np.flatnonzero(before[0] != after[0])
            at.append(changed)
            value.append(after[0, changed])
    np.savez_compressed(DATA / "states.npz", first=np.cumsum([0, *map(len, at)]), at=np.concatenate(at).astype(np.uint16), value=np.concatenate(value))
    lines = [f" {json.dumps(k)}: {json.dumps(v)}" for k, v in hashes.items()]
    seq = [f"  {json.dumps([digest(code, s), digest(simulate_code(code, s))])}" for code, s in map(bundles, range(64))]
    (DATA / "recorded.json").write_text('{"instructions": {\n' + ",\n".join(lines) + '\n},\n"pages": ' + json.dumps(pages) + ',\n"bundles": [\n' + ",\n".join(seq) + "\n]}\n")


if __name__ == "__main__":
    record()
