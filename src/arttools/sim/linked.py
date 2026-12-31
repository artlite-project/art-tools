"""Cores that wait for their streams and cascades, cycle by cycle: ``pipeline.Core`` with ends of links.

    from arttools.sim.linked import Cascade, Loopback, run
    link = Cascade()
    upper, lower = Core(p, dm), Core(q, dm2)
    upper.links = {"mcd": link}                  # its vmov mcd go into the link
    lower.links = {"scd": link}                  # its receives take from it
    run([upper, lower], start=[0, 7])            # the cycle in which each core issues its first bundle
    core.links = {"ms": loop, "ss": loop}        # loop = Loopback(): the stream output comes back at the stream input

A core that waits issues nothing and no result reaches a register, so all of ``pipeline.py``'s times count only the cycles in which it
goes on; ``core.waited`` has the others. The accesses that have left the core go on to the memory, one bundle's in each cycle; a bank conflict stops them and the
core, during a wait too (``Core.access``, ``advance``; ``core/timing.md``). What a core waits for:

- A receive (``scd``) takes its word in the cycle in which it reads ``crSCDEn`` and the index: 5 after its issue (``vmov``) or 2
  (the vec slot's forms). Without a word the core stops before it issues that cycle's bundle: 4 or 1 bundles behind the receive have
  gone. With ``crSCDEn`` = 0 or an index above 3 it needs none. When one of each kind comes to it in one cycle (the vec form 3 bundles
  behind the ``vmov``), they share the unit and its word, and the vec form's index decides for both: the ``vmov`` gets the first
  bytes of the word at that quarter, whatever its own form says, and no word is taken if the index is above 3.
- A stream read takes its word 6 cycles after its issue; ``.nb`` reads get the last word again if there is none.
- A blocking stream write and a send (``mcd``, ``crMCDEn`` = 1) put their word into the link one cycle after their issue. Without room
  the core stops before the next bundle; the counter that the write's own bundle reads does not show the wait.
- When a word is to go out and another to come in before the same bundle, the one that goes out does not wait for the other, but
  while it has no room nothing is taken either.

A cascade link holds two words. A word can be taken ``Cascade.READY`` cycles after it was put in; its place is free for the next one
``Cascade.FREED`` cycles after it was taken."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from ..isa.state import get

if TYPE_CHECKING:
    from .pipeline import Core


class Cascade:
    """The link between two cores."""

    WORDS, READY, FREED = 2, 1, 1

    def __init__(self) -> None:
        self.words: deque[tuple[int, np.ndarray]] = deque()  # (from which cycle it can be taken, uint8 [n, 64])
        self.freed: deque[int] = deque()  # from which cycle the places of words that were taken can be used

    def word(self, now: int) -> np.ndarray | None:
        return self.words[0][1] if self.words and self.words[0][0] <= now else None

    def take(self, now: int) -> None:
        self.words.popleft()
        self.freed.append(now + self.FREED)

    def room(self, now: int) -> bool:
        while self.freed and self.freed[0] <= now:
            self.freed.popleft()
        return len(self.words) + len(self.freed) < self.WORDS

    def send(self, now: int, word: np.ndarray) -> None:
        self.words.append((now + self.READY, word))


class Loopback:
    """A core's stream output that comes back at its input (``arttools.npu.links.LOOPBACK``)."""

    READY = 13  # from the cycle in which a word completes a pair to the one in which a read can take it
    WORDS = 60  # (fewer than what fits: a fuller one is not modelled)

    def __init__(self) -> None:
        self.words: deque[tuple[int, tuple[np.ndarray, np.ndarray]]] = deque()  # (from which cycle, (word [n], TLAST [n]))
        self.half: tuple[np.ndarray, np.ndarray] | None = None  # a word without TLAST that waits for its partner

    def word(self, now: int) -> tuple[np.ndarray, np.ndarray] | None:
        return self.words[0][1] if self.words and self.words[0][0] <= now else None

    def take(self, now: int) -> None:
        self.words.popleft()

    def room(self, now: int) -> bool:
        assert len(self.words) < self.WORDS, "a loopback that is almost full is not modelled"
        return True

    def send(self, now: int, word: tuple[np.ndarray, np.ndarray]) -> None:
        if self.half is None and not word[1].any():
            self.half = word
            return
        for w in [self.half, word] if self.half is not None else [word]:
            self.words.append((now + self.READY, w))
        self.half = None


def _same(v: np.ndarray, what: str) -> bool:
    assert v.all() or not v.any(), f"the data sets part: {what}"
    return bool(v.any())


def serve(core: Core, now: int, *, takes: bool = True) -> bool:
    """Gives and takes (or only gives) the words that are due before the core's next bundle, as soon as the links allow; whether all of them came and went."""
    if core.due is None:
        flights = {}
        for f, what, _ in core.agenda.get(core.time, []):
            if what in ("take", "give"):
                flights.setdefault(f.link, []).append(f)
        if len(x := flights.get("scd", ())) == 2:
            first, second = sorted(x, key=lambda f: f.t)
            first.unit = second
        core.due = {link: x for link, x in flights.items() if link in ("ss", "ms") or _same(get(x[0].s, "crMCDEn") == 1 if link == "mcd" else max(x, key=lambda f: f.t).wants(), link)}
    blocked = False
    for link in sorted(core.due, key=("ms", "mcd", "ss", "scd").index):
        flights, end = core.due[link], core.links[link]
        if link in ("ms", "mcd"):
            f, = flights
            f.room, f.res = end.room(now), None
            if f.room:
                for w in f.sent():
                    end.send(now, w)
                    core.moves.append((core.time, link))
            elif f.blocks:
                blocked = True
                continue
        elif takes:
            word = end.word(now)
            if blocked or (word is None and flights[0].blocks):
                continue
            for f in flights:
                f.given, f.head, f.res = (word is not None, word), core.head, None
            if word is not None:
                end.take(now)
                core.moves.append((core.time, link))
                if isinstance(word, tuple):  # (a stream's: "ss")
                    core.head = word
        else:
            continue
        del core.due[link]
    return not core.due


def link_of(name: str) -> str | None:
    """The end of a link that a def uses: "ss", "ms" (streams), "scd", "mcd" (cascades)."""
    if name in ("MOV_lda", "MOV_nb_lda"):
        return "ss"
    if name.startswith(("MOV_PH", "MOV_CPH", "MOV_tlast", "MOV_nb_tlast", "MOV_st_mMStream", "MOV_nb_st_mMStream")):
        return "ms"
    if name.startswith("VMOV_st_mv_mcd"):
        return "mcd"
    return "scd" if "_scd" in name or name in ("VMOV_2", "VMOV_3") else None


def advance(core: Core, now: int) -> None:
    """Cycle ``now`` of a core: it issues a bundle or stands. A bank conflict of the accesses that are at the memory holds it: words go out in the conflict's
    first cycle, but the core takes a word, and issues a bundle, only in the last one."""
    if now > core.busy:
        core.busy = now + core.access()
    last = now == core.busy
    if serve(core, now, takes=last) and last:
        core.due = None
        core.step(arrived=True)


def run(cores: list[Core], start: list[int] | None = None, limit: int = 1 << 16) -> list[int]:
    """Runs all of them to the end of their ``done``; -> cores that wait for ever."""
    at = start or [0] * len(cores)
    now = min(at)
    over = lambda c: c.halt is not None and c.time > c.halt
    while (live := [k for k, c in enumerate(cores) if not over(c)]) and now < limit:
        for k in live:
            if at[k] <= now:
                advance(cores[k], now)
        now += 1
    for c in cores:
        if over(c):
            c.drain()
    return live
