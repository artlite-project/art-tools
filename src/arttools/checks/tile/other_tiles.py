"""Control packets from a core to the control ports of its memory tile and of its shim, and their answers on the core's stream input.

Core (0, 2) sends on its one stream output: South 1 of its switch, North 1 of the memory tile, and to the shim straight on as South 1. The routes are register
writes of the dispatch, taken back before it ends; what is written back is what ``npu/design/array.pdi`` sets there."""

from __future__ import annotations

from typing import Any

import numpy as np

from ...npu.rig import Rig, Write
from ...sim.control_flow import acquire, release
from ..accesses import accesses, odd, packet
from ..report import Report, part
from .control_packets import answers, ask

MEMTILE, SHIM, CORE = (0, 1), (0, 0), 0
ENABLE = 1 << 31
BACK = 5  # the response id of the requests

# (tile, register, value, what the array configuration has there). The core's packets leave by South 1, and South 2 of its switch feeds it
FROM_CORE = [(CORE, 0x3F018, ENABLE, 0x80000012), (CORE, 0x3F100, ENABLE, 0), (CORE, 0x3F11C, ENABLE, 0), (CORE, 0x3F000, ENABLE | 7, 0),
             (MEMTILE, 0xB000C, 0, 0x8000000E), (MEMTILE, 0xB0138, ENABLE, 0x80000000), (MEMTILE, 0xB0034, ENABLE | 6, 0)]
# the memory tile's North 1 -> its TileControl; TileControl -> North 2
TO_MEMTILE = [*FROM_CORE, (MEMTILE, 0xB0018, ENABLE | 14, 0), (MEMTILE, 0xB0118, ENABLE, 0)]
# the memory tile's North 1 -> South 1 (it joins a North port with the South port of the same number only), South 2 -> North 2; the shim's North 1 -> its
# TileControl, whose answers (slot 1 of its slave port: slot 0 takes the task-complete tokens to the firmware) leave by North 2
TO_SHIM = [*FROM_CORE[:-1], (MEMTILE, 0xB0020, ENABLE | 14, 0), (MEMTILE, 0xB0124, ENABLE, 0), (MEMTILE, 0xB0034, ENABLE | 9, 0),
           (SHIM, 0x3F13C, ENABLE, 0), (SHIM, 0x3F000, ENABLE | 15, 0), (SHIM, 0x3F204, 0x051F0104, 0), (SHIM, 0x3F038, 0xC000000C, 0)]

# per tile: the value of lock i, LOCK_REQUEST, two locks that nothing of a dispatch uses, the timer, the control port's status
TILES: dict[str, dict[str, Any]] = {
    "memory tile": {"route": TO_MEMTILE, "row": 1, "values": 0xC0000, "request": 0xD0000, "locks": (40, 63), "timer": 0x940F8, "status": 0xB0F30},
    "shim": {"route": TO_SHIM, "row": 0, "values": 0x14000, "request": 0x40000, "locks": (13, 14), "timer": 0x340F8, "status": 0x3FF30}}
MEMTILE_LINE = 0x70000  # data memory of the memory tile, above its buffers
AXIMM, BLOCK_SLVERR = 0x1E020, 4  # ME_AXIMM_Config of the shim, a privileged register that is 0 after reset, and its bit SLVERR_BLOCK
SLOT0 = 0x3F200  # of the shim's TileControl slave port


def _route(entries: list[tuple]) -> tuple[list[Write], list[Write]]:
    """(register writes before the core starts, writes that take them back)."""
    return [(tile, offset, value) for tile, offset, value, _ in entries], [(tile, offset, before) for tile, offset, _, before in entries]


def _read(address: int, words: int = 1) -> list[tuple]:
    return [*packet(address, words, op=1, back=BACK), ("wait", 60), *ask(words + 1)[1:]]


def _write(address: int, data: list[int]) -> list[tuple]:
    return [*packet(address, data), ("wait", 20)]


def _header(row: int) -> int:
    return odd(BACK | row << 16)


def _run(name: str, script: list[tuple]) -> tuple[dict, list[list[int]]]:
    """The script on core (0, 2) with the route to the tile -> (what it saw, the words of each answer)."""
    setup, after = _route(TILES[name]["route"])
    with Rig() as rig:
        out = accesses(rig, [script], setup=setup, after=after)[0]
    return out, [words for words, _ in answers(out, script)]


def _locks(r: Report, name: str) -> None:
    """Random lock requests by packet against the model of a lock: the answers, and the values between them."""
    tile = TILES[name]
    rng = r.rng(name)
    values = dict.fromkeys(tile["locks"], 0)
    script: list[tuple] = []
    want: list[list[int]] = []
    what: list[str] = []
    for lock in values:  # (both are 0: the dispatch starts so, and it ends so again)
        start = int(rng.integers(2, 6))
        script += [*_read(tile["values"] + 16 * lock), *_write(tile["values"] + 16 * lock, [start]), *_read(tile["values"] + 16 * lock)]
        want += [[0], [start]]
        what += [f"lock {lock} before", f"lock {lock} written"]
        values[lock] = start
    for _ in range(r.pick(40, 8)):
        lock, acquiring = int(rng.choice(tile["locks"])), int(rng.integers(2))
        change = int(rng.integers(-4, 5)) if acquiring else int(rng.integers(1, 5))
        if not acquiring and release(values[lock], change)[1]:
            change = -1
        if acquiring:
            values[lock], done = acquire(values[lock], change)
        else:
            values[lock], done = release(values[lock], change)[0], True
        request = tile["request"] | lock << 10 | acquiring << 9 | (change & 0x7F) << 2
        script += [*_read(request), *_read(tile["values"] + 16 * lock)]
        want += [[int(done)], [values[lock]]]
        what += [f"{'acquire' if acquiring else 'release'} of lock {lock} by {change}", f"lock {lock} afterwards"]
    for lock in values:
        script += _write(tile["values"] + 16 * lock, [0])
    out, got = _run(name, script)
    r.equal(f"{name}: the program ended", out["done"], True)
    expected = [[_header(tile["row"]), *w] for w in want]
    wrong = [f"{what[k]}: {[hex(v) for v in g]}, expected {[hex(v) for v in e]}" for k, (g, e) in enumerate(zip(got, expected, strict=True)) if g != e]
    r.count(f"{name}: answers of lock requests and lock values", len(expected), len(wrong), wrong)


@part
def memory_tile(r: Report) -> None:
    """A memory tile's control port runs a core's packets: its registers, data memory, lock values and lock requests answer as on the core's tile."""
    tile = TILES["memory tile"]
    rng = r.rng()
    lines = r.pick(24, 4)
    script: list[tuple] = [*_read(tile["timer"]), *_read(tile["timer"])]
    want: list[list[int]] = []
    for n in rng.permutation(256)[:lines]:
        count, at = int(rng.integers(1, 5)), int(rng.integers(4))
        old = [int(v) for v in rng.integers(0, 1 << 32, 4)]
        new = [int(v) for v in rng.integers(0, 1 << 32, count)]
        line = MEMTILE_LINE + 16 * int(n)
        script += [*_write(line, old), *_write(line + 4 * at, new), *_read(line, 4)]
        for i, v in enumerate(new):
            old[(at + i) % 4] = v
        want.append(old)
    script += _read(tile["status"])
    out, got = _run("memory tile", script)
    r.equal("the program ended", out["done"], True)
    timers = got[:2]
    r.equal("two reads of the timer: headers", [t[:1] for t in timers], [[_header(1)]] * 2)
    r.equal("the second is later", len(timers[0]) == 2 == len(timers[1]) and 0 < timers[1][1] - timers[0][1] < 5000, True)
    r.arrays("lines of data memory written in two packets, read by a third", np.array([(g + [0] * 5)[:5] for g in got[2:-1]], np.int64),
             np.array([[_header(1), *w] for w in want], np.int64), lambda k: f"line {k}")
    r.equal("the control port's status", got[-1], [_header(1), 0])
    _locks(r, "memory tile")


@part
def shim(r: Report) -> None:
    """A shim's control port runs a core's packets too: registers and lock requests answer, and a write to a privileged register changes nothing."""
    tile = TILES["shim"]
    script = [*_read(tile["timer"]), *_read(tile["timer"]), *_read(SLOT0), *_read(AXIMM), *_write(AXIMM, [BLOCK_SLVERR]), *_read(AXIMM), *_read(tile["status"])]
    out, got = _run("shim", script)
    r.equal("the program ended", out["done"], True)
    r.equal("two reads of the timer: headers", [t[:1] for t in got[:2]], [[_header(0)]] * 2)
    r.equal("the second is later", len(got[0]) == 2 == len(got[1]) and 0 < got[1][1] - got[0][1] < 5000, True)
    slot = got[2][1] if len(got[2]) == 2 else 0
    r.equal("slot 0 of the TileControl's slave port is taken: enabled, for a packet id that is not the answers'", (slot >> 8 & 1, slot >> 24 != BACK), (1, True))
    r.equal("ME_AXIMM_Config before and after the write of SLVERR_BLOCK", got[3:5], [[_header(0), 0]] * 2)
    r.equal("the control port's status", got[5], [_header(0), 0])
    _locks(r, "shim")
