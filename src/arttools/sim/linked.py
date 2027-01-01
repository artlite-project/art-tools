"""Cores that wait for their streams, cascades and locks, cycle by cycle: ``pipeline.Core`` with ends of links and a lock unit.

    from arttools.sim.linked import Cascade, Loopback, run
    link = Cascade()
    upper, lower = Core(p, dm), Core(q, dm2)
    upper.links = {"mcd": link}                  # its vmov mcd go into the link
    lower.links = {"scd": link}                  # its receives take from it
    run([upper, lower], start=[0, 7])            # the cycle in which each core issues its first bundle
    core.links = {"ms": loop, "ss": loop}        # loop = Loopback(): the stream output comes back at the stream input
    core.locks = LockUnit(Locks(values))         # its lock instructions wait (``locks.py``); cores that share locks: units of one ``Locks``, each with its own ``view``

A core that waits issues nothing and no result reaches a register, so all of ``pipeline.py``'s times count only the cycles in which it
goes on; ``core.waited`` has the others, and the cycle counter counts both. Whatever a core waits for, it is held in one way (``advance``; ``core/timing.md``):

- the accesses that have left the core go on to the memory, one bundle's in each cycle; only a bank conflict stops them, during a wait too (``Core.access``);
- a word that is to go out goes in the first of the cycles that the core stands, if there is room; a word that is to come in is taken in the last one;
- waits that overlap cost the core the cycles of the longest.

What a core waits for, besides its memory banks:

- The fourth bundle after a lock instruction (``locks.LOOKS``) waits until a lock of the same module has granted a request. All data sets of a core share its unit, so
  they must ask for the same locks.

- A receive (``scd``) takes its word in the cycle in which it reads ``crSCDEn`` and the index: 5 after its issue (``vmov``) or 2
  (the vec slot's forms). Without a word the core stops before it issues that cycle's bundle: 4 or 1 bundles behind the receive have
  gone. With ``crSCDEn`` = 0 or an index above 3 it needs none. When one of each kind comes to it in one cycle (the vec form 3 bundles
  behind the ``vmov``), they share the unit and its word, and the vec form's index decides for both: the ``vmov`` gets the first
  bytes of the word at that quarter, whatever its own form says, and no word is taken if the index is above 3.
- A stream read takes its word 6 cycles after its issue; ``.nb`` reads get the last word again if there is none.
- A blocking stream write and a send (``mcd``, ``crMCDEn`` = 1) put their word into the link one cycle after their issue. Without room
  the core stops before the next bundle; the counter that the write's own bundle reads does not show the wait.
- When several words are due before the same bundle, each that goes out goes as soon as it has room. Those that come in are taken together, when all are there and
  nothing waits for room any more: until then they keep their places in their links.

A cascade link holds two words. A word can be taken ``Cascade.READY`` cycles after it was put in; its place is free for the next one
``Cascade.FREED`` cycles after it was taken."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from ..isa.state import get
from .locks import LOOKS

if TYPE_CHECKING:
    from .locks import LockUnit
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
    """Gives the words that are due before the core's next bundle, each as soon as its link has room, and takes those that are to come in, all in the one cycle in which
    nothing else holds the core (``takes``: whatever is not a link lets it go on). -> whether all of them came and went."""
    if core.due is None:
        flights = {}
        for f, what, _ in core.agenda.get(core.time, []):
            if what in ("take", "give"):
                flights.setdefault(f.link, []).append(f)
        if len(x := flights.get("scd", ())) == 2:
            first, second = sorted(x, key=lambda f: f.t)
            first.unit = second
        core.due = {link: x for link, x in flights.items() if link in ("ss", "ms") or _same(get(x[0].s, "crMCDEn") == 1 if link == "mcd" else max(x, key=lambda f: f.t).wants(), link)}
    for link in [x for x in ("ms", "mcd") if x in core.due]:
        f, = core.due[link]
        f.room, f.res = core.links[link].room(now), None
        if f.room:
            for w in f.sent():
                core.links[link].send(now, w)
                core.moves.append((core.time, link))
        if f.room or not f.blocks:
            del core.due[link]
    words = {x: core.links[x].word(now) for x in ("ss", "scd") if x in core.due}
    if not takes or len(words) < len(core.due) or any(w is None and core.due[x][0].blocks for x, w in words.items()):
        return not core.due
    for link, word in words.items():  # (all of them at once: the core goes on)
        for f in core.due.pop(link):
            f.given, f.head, f.res = (word is not None, word), core.head, None
        if word is not None:
            core.links[link].take(now)
            core.moves.append((core.time, link))
            if isinstance(word, tuple):  # (a stream's: "ss")
                core.head = word
    return True


def link_of(name: str) -> str | None:
    """The end of a link that a def uses: "ss", "ms" (streams), "scd", "mcd" (cascades)."""
    if name in ("MOV_lda", "MOV_nb_lda"):
        return "ss"
    if name.startswith(("MOV_PH", "MOV_CPH", "MOV_tlast", "MOV_nb_tlast", "MOV_st_mMStream", "MOV_nb_st_mMStream")):
        return "ms"
    if name.startswith("VMOV_st_mv_mcd"):
        return "mcd"
    return "scd" if "_scd" in name or name in ("VMOV_2", "VMOV_3") else None


def _asked(core: Core, t: int) -> tuple[bool, int, int] | None:
    """The lock instruction of bundle ``t``."""
    q = core.requests[0].get(t)
    assert all(r.get(t) == q for r in core.requests), "the data sets part: a lock instruction"
    return q


def advance(core: Core, now: int) -> None:
    """Cycle ``now`` of a core: it issues a bundle or stands. A bank conflict of the accesses that are at the memory holds it, or a lock that has not been granted: words
    go out in the first cycle of either, but the core takes a word, and issues a bundle, only in the last one."""
    unit = core.locks
    if now > core.busy:
        core.busy = now + core.access()
    last = now == core.busy and not (unit is not None and (q := _asked(core, core.time - LOOKS)) is not None and unit.waits(q[1]))
    if serve(core, now, takes=last) and last:
        core.due, t = None, core.time
        core.step(arrived=True)
        if unit is not None and (q := _asked(core, t)) is not None:
            unit.request(now, *q)


def settle(units: list[LockUnit], now: int) -> None:
    """The end of cycle ``now`` at the locks that the cores' units ask."""
    for u in units:
        u.send(now)
    for locks in {id(u.locks): u.locks for u in units}.values():
        for sender, _, granted in locks.serve():
            sender.answer(now, granted)


def run(cores: list[Core], start: list[int] | None = None, limit: int = 1 << 16) -> list[int]:
    """Runs all of them to the end of their ``done``; -> cores that wait for ever."""
    at = start or [0] * len(cores)
    now = min(at)
    over = lambda c: c.halt is not None and c.time > c.halt
    units = [c.locks for c in cores if c.locks is not None]
    assert all(c.model is None or c.locks is None for c in cores), "a tile's lock registers do not reach the locks of a lock unit"
    while (live := [k for k, c in enumerate(cores) if not over(c)]) and now < limit:
        for u in units:  # (also those of cores that are done: what they asked stays asked)
            u.begin(now)
        for k in live:
            if at[k] <= now:
                advance(cores[k], now)
        settle(units, now)
        now += 1
    for c in cores:
        if over(c):
            c.drain()
    return live
