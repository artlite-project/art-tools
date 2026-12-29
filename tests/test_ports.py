"""The one rule for conflicts: from the ports of ``ports.json`` alone follow the pairs of ``hazards.json``."""

from __future__ import annotations

import collections

from arttools import isa
from arttools.checks.core import hazards, hazards_apart
from arttools.isa.data import load
from arttools.isa.ports import Use, fit, longest, shared, uses
from arttools.isa.state import SR


def _side(second: int) -> list[tuple[str, isa.I, set[str], set[str], set[str]]]:
    """The cases of the conflict sweep: (label, instruction, what it writes, what it reads, the stream, lock or tile register that it uses)."""
    sides = [hazards.side(second), *(hazards_apart.side(second, g) for g in hazards_apart.GROUPS)]
    return [(label, c.ins, w, r, set(hazards_apart.resources(c.name))) for s in sides for label, c, w, r in zip(s.labels, s.cases, s.writes, s.reads, strict=True)]


def test_ports_name_operands() -> None:
    data = load("ports")
    assert data.keys() == isa.INS.keys()
    for name, ports in data.items():
        assert {p["operand"] for p in ports if "operand" in p} <= {o["name"] for o in isa.INS[name]["operands"]}, name


def test_uses() -> None:
    mul, inv = isa.I("MUL", d0="r10", s0="r0", s1="r1"), isa.I("INV_mRx", d0="r8", s0="r2")
    assert Use("r write, loads", 2, 2, "r10") in uses(mul)
    assert shared(inv, mul, 2) == {"r write, loads"}
    assert not shared(inv, mul, 1)


def test_the_rule_gives_the_pairs() -> None:
    first, second = _side(0), _side(1)
    by: dict[str, list[tuple[int, Use]]] = collections.defaultdict(list)
    for j, (_, ins, *_) in enumerate(second):
        for u in uses(ins):
            by[u.port].append((j, u))
    found = set()
    for a, ins, writes, reads, own in first:
        for u in uses(ins):
            for j, v in by[u.port]:
                b, other, w, r, theirs = second[j]
                if (u.register and u.register == v.register) or writes & r or w & reads or (writes & w) - set(SR) or own & theirs:
                    continue  # (one register, or one instruction depends on the other)
                for d in range(max(0, u.first - v.last), u.last - v.first + 1):
                    if d or fit(ins.name, other.name):
                        found.add((a, b, d))
    table = hazards.documented()
    known = {(a, b, d) for a, b, d in table if a in {x[0] for x in first} and b in {x[0] for x in second}}
    assert max(d for *_, d in found) == max(d for *_, d in table) <= longest()
    assert not found - table.keys()
    left = known - found  # (paddxm beside FIFO forms whose kind of register no case has)
    assert all("PADDXM" in a + b and d == 0 for a, b, d in left), left
