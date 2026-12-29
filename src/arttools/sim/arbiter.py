"""The arbiters of the data memory: which access goes first when several want one bank in the same cycle, and the stalls.

The 64 KB are eight 32-byte wide banks: ``bank(address)`` = address bits 15:14 (the region) and bit 5. An access uses
every bank its bytes touch (64 bytes: both banks of a region). Each bank serves one access per cycle; the requesters are the
lda slot (A), the ldb slot (B) and the st slot (S). A bank's arbiter has three states with a priority order each,

    0: A B S      1: S A B      2: B S A

and moves to the next state (0, 1, 2, 0, ...) in every cycle in which it serves an access, contested or not. A new
hardware context starts in state 0; a core reset changes nothing, so a program finds what the accesses of the programs before it left. While a bank still has
requests, the whole core waits: a cycle costs (the longest queue of a bank) - 1 stall cycles.

A load and a store of the same bytes that meet in one cycle therefore see each other in an order that depends on every
access before, and bank by bank: a 64-byte load can return one half from before the store and the other from after it.

``Banks`` is that: the core alone. ``SharedBank`` is one bank with all who can use it: the core, the three neighbours that see this memory, the
tile's four DMA channels and the AXI side (control packets). The core's A, B, S order is the same there, and only the core's own accesses move it.
A bundle that needs several banks waits at each with its own request, and each bank serves it once."""

from __future__ import annotations

import numpy as np

ORDER = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])  # [state][A, B, S] -> place in the queue
UNIT = {"lda": 0, "ldb": 1, "st": 2}


def bank(address: np.ndarray | int) -> np.ndarray | np.int64:
    a = np.asarray(address)
    return (a >> 14 & 3) * 2 + (a >> 5 & 1)


def touched(address: np.ndarray, nbytes: int) -> np.ndarray:
    """bool [n, 8]: the banks of an access of ``nbytes`` at ``address`` [n]."""
    n = len(address)
    t = np.zeros((n, 8), bool)
    for o in {0, *range(0, nbytes, 32), nbytes - 1}:
        t[np.arange(n), bank(address + o)] = True
    return t


class Banks:
    """The arbiters of n cores."""

    def __init__(self, n: int, state: np.ndarray | int = 0):
        self.state = np.zeros((n, 8), np.int64) + state
        self.stalls = np.zeros(n, np.int64)

    def cycle(self, want: np.ndarray) -> np.ndarray:
        """want: bool [n, 3, 8], who (A, B, S) uses which bank in this cycle. Returns int [n, 3, 8]: the turn (0 first) each
        request is served in at each bank."""
        n = len(want)
        turn = np.zeros((n, 3, 8), np.int64)
        left = want.copy()
        rounds = 0
        while left.any():
            queue = np.where(left, ORDER[self.state].transpose(0, 2, 1), 9)
            first = queue.argmin(1)  # [n, 8]
            busy = left.any(1)
            i, b = np.nonzero(busy)
            turn[i, first[i, b], b] = rounds
            left[i, first[i, b], b] = False
            self.state[i, b] = (self.state[i, b] + 1) % 3
            if rounds:
                self.stalls += busy.any(1)
            rounds += 1
        return turn


# --- all who use a bank ----------------------------------------------------------------------------------------------------------------------

GROUP = {"A": "core", "B": "core", "S": "core", "south": "sides", "north": "sides", "west": "west",
         "mm2s0": "dma", "mm2s1": "dma", "s2mm0": "dma", "s2mm1": "axi", "axi": "axi", "mm2s": "dma", "s2mm": "axi"}
ALIAS = {"mm2s": "mm2s1", "s2mm": "s2mm1"}  # (a test with one DMA loop uses channel 1)
ORDERS = (("core", "dma", "sides", "west"), ("dma", "core", "west", "sides"), ("sides", "west", "core", "dma"), ("west", "sides", "dma", "core"))
DMA: tuple[str, ...] = ("mm2s0", "mm2s1", "s2mm0")  # in state k of the group "dma" the k-th comes first, then the others in this cycle
AXI: tuple[str, ...] = ("s2mm1", "", "axi", "")  # the same for the group "axi", of four: nothing uses the two places ""


class SharedBank:
    """One bank with every requester: the core's slots A, B, S, the cores that have this tile as their ``south``, ``north`` or ``west`` neighbour,
    the tile's own DMA channels (``mm2s0``, ``mm2s1`` read, ``s2mm0``, ``s2mm1`` write, a line of up to 32 bytes an access; ``mm2s`` and ``s2mm`` are
    names for channel 1) and ``axi`` (control packets). One access a cycle. Two levels:

    - Upper: a wheel of five places that turns with every access served, whoever makes it. Its five groups are the core, ``sides``, ``west``,
      ``dma`` (mm2s0, mm2s1 and s2mm0) and ``axi`` (s2mm1 and axi). Places 0, 1, 3 and 4 have the orders ``ORDERS[0..3]``, then axi. Place 2 has axi
      first, then the order that the last turns of the wheel have moved on to: 0, 1, 2, 3 in successive turns. So it all repeats after 20 accesses.
    - Lower: an order inside each group, moved only by the accesses of the group. The core's A, B, S (three states), south and north (three
      states: south first in two of them), ``DMA`` (three states) and ``AXI`` (four states: s2mm1 first in states 0 and 3, axi in 1 and 2).

    The default states of the wheel, the core's order and ``sides`` are those that the first program of a new hardware context finds (a core reset
    does not change them); what a new context gives ``dma`` and ``axi`` is not measured. A request is here when the caller says so: a DMA channel
    whose descriptors are 2 words inside one line asks again 2 cycles after its access, a control packet's write of one word 5 cycles after the control
    port has passed its data word, and not before 7 cycles after its control header; when a channel with longer descriptors
    asks is not modelled."""

    def __init__(self, wheel: int = 8, core: int = 0, sides: int = 2, dma: int = 0, axi: int = 0):
        self.wheel, self.core, self.sides, self.dma, self.axi = wheel, core, sides, dma, axi

    def serve(self, want: set[str]) -> str:
        """Who of ``want`` gets this cycle."""
        place, turn = self.wheel % 5, self.wheel // 5
        order = (*ORDERS[(0, 1, turn, 2, 3)[place]], "axi")
        if place == 2:
            order = ("axi", *order[:4])
        self.wheel = (self.wheel + 1) % 20
        group = next(g for g in order if any(GROUP[w] == g for w in want))
        here = {ALIAS.get(w, w): w for w in want if GROUP[w] == group}
        if group == "core":
            who = min(here, key=lambda w: ORDER[self.core]["ABS".index(w)])
            self.core = (self.core + 1) % 3
        elif group == "sides":
            who = "north" if "north" in here and ("south" not in here or self.sides == 2) else "south"
            self.sides = (self.sides + 1) % 3
        elif group == "dma":
            who = next(w for w in DMA[self.dma:] + DMA[:self.dma] if w in here)
            self.dma = (self.dma + 1) % len(DMA)
        elif group == "axi":
            who = next(w for w in AXI[self.axi:] + AXI[:self.axi] if w in here)
            self.axi = (self.axi + 1) % len(AXI)
        else:
            who = group
        return here.get(who, who)
