"""Streams and cascades for full-state tests, without a second array design: register writes for ``run(..., setup=...)``.

    run(rig, snippet, s, setup=LOOPBACK)      # the core's stream output comes back at its own stream input
    run(rig, snippet, s, setup=CASCADE)       # the cascade runs north to south (the reset's direction)

Loopback: the core tile's stream switch sends slave port CORE0 to the switch's FIFO0 and that to master port CORE0 (a direct
CORE0 -> CORE0 route is not a legal connection), circuit-switched. What a snippet writes with ``mov ms, ..`` it reads with
``mov .., ss`` some 20 cycles later; words left over stay for the core's next test, in order. The switch moves 64-bit
double words: a single 32-bit word without TLAST stays invisible until a second word follows, so write an even number of
words, or end with a TLAST.

Cascade: core k (column k // 4, row 2 + k % 4) reads ``scd`` from core k + 1 of its column (the row above). Test i of a batch
runs on core i // 16 % 32 at place i % 16, so test i receives what test i + 16 sent. Reads and writes block (two 512-bit words
of FIFO at each end), so the cores need no other synchronization, but every core must send as many words as its southern
neighbour reads: ``cascade(n, send, recv, both)`` gives each test the snippet of its row: the top row only sends, the bottom
row only receives (its output goes nowhere and stalls when the FIFO is full). ``crMCDEn`` and ``crSCDEn`` must be 1 in the
state: with 0 a send does nothing and a receive reads 0."""

from __future__ import annotations

import numpy as np

MASTER, SLAVE = 0x3F000, 0x3F100  # Stream_Switch_{Master,Slave}_Config_AIE_CORE0, then DMA0, DMA1, TILE_CTRL, FIFO0, ...
CORE0, FIFO0 = 0, 4
ACCUMULATOR_CONTROL = 0x36060  # bit 0: input from the north (0) or the west (1), bit 1: output to the south (0) or the east (1)
ENABLE = 1 << 31

LOOPBACK = [(-1, SLAVE + 4 * CORE0, ENABLE), (-1, MASTER + 4 * FIFO0, ENABLE | CORE0), (-1, SLAVE + 4 * FIFO0, ENABLE),
            (-1, MASTER + 4 * CORE0, ENABLE | FIFO0)]
CASCADE = [(-1, ACCUMULATOR_CONTROL, 0)]
WEST_EAST = [(-1, ACCUMULATOR_CONTROL, 3)]  # (core k reads from core k - 4, one column further west)


TOP, BOTTOM = 3, 0


def row(i: np.ndarray) -> np.ndarray:
    """0 (bottom) .. 3 (top): the row of test i's core."""
    return i // 16 % 4


def receives(i: np.ndarray) -> np.ndarray:
    """Whether test i has a northern neighbour, test i + 16."""
    return row(i) != TOP


def cascade(n: int, send: bytes, recv: bytes, both: bytes) -> list[bytes]:
    """Test i's snippet, by its row (n: a multiple of 64)."""
    assert n % 64 == 0
    return [send if r == TOP else recv if r == BOTTOM else both for r in row(np.arange(n)).tolist()]
