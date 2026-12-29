"""Every instruction that works on the state of its own core alone, on complete states: whatever it changes that the simulator does not, shows.

Per instruction: random operands (registers of the operands' classes, immediates), each on random states that favour the corners of the number formats
(``fuzz``)."""

from __future__ import annotations

import numpy as np

from ...isa.state import blank
from ...sim import machine
from ..cases import RUNNABLE, Case
from ..fuzz import fuzz
from ..report import Report, part
from ..sweep import Job, sweep


def random_cases(item: tuple[str, int, int], rng: np.random.Generator) -> list[Job]:
    """(instruction, choices of operands, states for each)."""
    name, choices, tests = item
    out = []
    for s in np.split(fuzz(blank(choices * tests), rng), choices):
        c = Case(name, rng=rng)
        c.prepare(s)
        if name in machine.SETUP:
            machine.SETUP[name](c, s, rng)
        out.append(Job(c, s))
    return out


@part
def states(r: Report) -> None:
    """Registers, flags and memory after one instruction, for 768 instructions on random operands and states."""
    names = [n for n in RUNNABLE if n in machine.OPS]
    sweep(r, random_cases, [(n, r.pick(32, 4), r.pick(64, 32)) for n in names], group=r.pick(8, 32))
