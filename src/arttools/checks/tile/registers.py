"""Which registers of its own tile a core reaches with ``lda.tm`` and ``st.tm``, and what the others answer."""

from __future__ import annotations

from ...isa.tile_map import tile_map
from ...npu.rig import CORES, Rig
from ..accesses import BUS, accesses, offsets
from ..report import Report, part

SLVERR = 4  # Core_Processor_Bus: an access was answered with an error; a 1 clears it
LOCK_REQUEST, LOCK_VALUES, LOCKS_OVERFLOW = 0x40000, 0x1F000, 0x1F120


@part
def answers(r: Report) -> None:
    """Every documented register of a core tile read once by its core: it answers, or the bus reports an error, as the address map says."""
    todo = [(name, at) for name, at in offsets().items() if at >= 0x10000 and at != BUS]  # (below: data memory; the bus's own register is read below)
    parts = [todo[k::len(CORES)] for k in range(len(CORES))]
    with Rig() as rig:
        out = accesses(rig, [[e for _, at in p for e in (("w", BUS, SLVERR | 1), ("r", at), ("r", BUS))] for p in parts])
    r.equal("cores that got through their list", sum(o["done"] for o in out), len(CORES))
    wrong, errors = [], 0
    for p, o in zip(parts, out, strict=True):
        for k, (name, at) in enumerate(p):
            error = bool(o["v"][3 * k + 2] & SLVERR)
            errors += error
            if error != (tile_map("core").what(at, "bus") == "error"):
                wrong.append(f"{name} ({at:#07x}) {'reports an error' if error else 'answers'}")
    r.count("registers", len(todo), len(wrong), wrong)
    r.note(f"{len(todo) - errors} answer, {errors} report an error")


@part
def lock_request(r: Report) -> None:
    """A read of LOCK_REQUEST over the core's own bus makes no lock request: it returns 0 and reports an error."""
    request = lambda lock, acquire, change: LOCK_REQUEST | lock << 10 | acquire << 9 | (change & 0x7F) << 2
    tries = [(1, -1), (0, 1), (0, 5), (1, 6), (1, 0), (0, 0), (0, 63)]
    script: list[tuple] = [("w", LOCK_VALUES + 16 * 3, 2)]
    for acquire, change in tries:
        script += [("w", BUS, SLVERR | 1), ("r", request(3, acquire, change)), ("r", BUS), ("r", LOCK_VALUES + 16 * 3)]
    with Rig() as rig:
        out = accesses(rig, [[*script, ("r", LOCKS_OVERFLOW)]])[0]
    for k, (acquire, change) in enumerate(tries):
        value, bus, lock = out["v"][4 * k + 2:4 * k + 5]
        r.equal(f"{'acquire' if acquire else 'release'} of lock 3 by {change}: value, error, the lock after it", (value, bus & SLVERR, lock), (0, SLVERR, 2))
    r.equal("Locks_Overflow", out["v"][-1] & 8, 0)
