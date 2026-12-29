"""Which instructions disturb each other: the ports and units that they share (the documentation, ``core/hazards.md``; the data: ``ports.json``).

    from arttools.isa import I
    from arttools.isa.ports import shared, uses
    uses(I("MUL", d0="r10", s0="r0", s1="r1"))                  # [Use("r write, loads", 2, 2, "r10")]
    shared(I("LDA_dms_lda_idx", ...), I("MUL", ...), 5)         # {"r write, loads"}: a mul issued 5 cycles behind the load lands with it

One rule holds for all of them: two instructions conflict if they use one port in one cycle, unless both use it for the same register. What the two get is the
port's own rule."""

from __future__ import annotations

import functools
from typing import NamedTuple

from . import FORMATS, INS, I
from .data import load
from .registers import kind


class Use(NamedTuple):
    port: str
    first: int  # cycles, 1: the one of the issue
    last: int
    register: str  # "": the port is used whatever the registers are


def file_of(reg: str) -> str:
    """A register's file as ``ports.json`` names it."""
    return reg if reg == "sp" else reg[:-1] if reg[:-1].endswith("Sign") else kind(reg)


@functools.lru_cache(None)
def _ports() -> dict[str, list[dict]]:
    return load("ports")


def uses(ins: I) -> list[Use]:
    """What an instruction with these registers uses."""
    out = []
    for p in _ports()[ins.name]:
        reg = str(ins.ops[p["operand"]]) if "operand" in p else p.get("register", "")
        if "files" not in p or file_of(reg) in p["files"]:
            out.append(Use(p["port"], p["cycle"], p.get("until", p["cycle"]), reg))
    return out


@functools.lru_cache(None)
def fit(a: str, b: str) -> bool:
    """Whether a bundle has room for both definitions."""
    slots = {INS[a]["slot"], INS[b]["slot"]}
    return len(slots) == 2 and any(slots <= set(f["slots"]) for f in FORMATS.values())


def shared(first: I, second: I, distance: int) -> set[str]:
    """The ports on which the two meet when ``second`` is issued ``distance`` cycles after ``first`` (0: in its bundle)."""
    if distance == 0 and not fit(first.name, second.name):
        return set()
    return {a.port for a in uses(first) for b in uses(second) if a.port == b.port and a.first <= b.last + distance and b.first + distance <= a.last
            and not (a.register and a.register == b.register)}


def longest() -> int:
    """No two instructions further apart than this meet."""
    every = [p for v in _ports().values() for p in v]
    return max(p.get("until", p["cycle"]) for p in every) - 1
