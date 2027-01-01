"""The lock unit of a core and the locks of a tile cycle by cycle, and when each bundle is issued: the waits for locks and for memory banks together.

    locks = Locks(values)                         # values: the locks by id (0..63); None where no module is
    times = issue_times(bundles, requests, conflicts, LockUnit(locks))
    requests[b] = (acquiring, lock id, change)    # the lock instruction of bundle b, with the signed change (``control_flow.change_of``)
    conflicts[b]                                  # the stall cycles that the accesses of bundle b need (``arbiter.py``)
    run_together([Issuer(bundles, requests, conflicts, LockUnit(locks, view), start), ...], locks)       # several cores that share locks

``Issuer`` needs no program, only its lock instructions and conflicts. ``linked.py`` runs whole programs with the same ``LockUnit``, with streams and cascades too.

A core has a sender for each of the four lock modules that it reaches (ids 0..15 south, 16..31 west, 32..47 north, 48..63 own); they know nothing of each
other. In a sender a request is a lock; the kind (acquire or release) and the change stand in one register that all its requests share, so the newest
instruction decides them for every request that has no answer yet, also for one that is on its way.

- A lock instruction puts up a request for its lock in its own cycle, except if that lock was served less than 3 cycles ago: then it is lost.
- Requests go out from 2 cycles after the last answer on: all that are up and ready, each to its lock. A lock that others ask too may answer later.
- The first cycle that brings an answer ends it for all requests that are out. If a lock grants, all of them are taken down, those that were refused or
  have no answer yet too, and the core is told. If not, all of them go out again 3 cycles later. A request that no answer takes down stays up while the core
  goes on or waits for something else, also across a reset of the core.
- A sender's wait flag is set 2 cycles after a lock instruction and cleared 5 cycles after a grant (that wins).
  Only the fourth bundle after a lock instruction looks at the flag of that instruction's sender, and waits while it is set.

So a lock instruction that is served at once costs one cycle, two lock instructions 4 bundles apart run one after the other, and closer
ones on locks of one module disturb each other.

A lock answers one request a cycle. When several masters ask for one lock in one cycle, releases go before acquires, and among those of one kind the first one
in a list of the nine masters: S2MM 0, S2MM 1, MM2S 0, MM2S 1, (nobody seen; the host?), north, own, south, west (the cores by their names in ``RING``). After every answer the last
one of the list moves to its front. A lock has two such lists, one that moves with releases and one that moves with acquires, refused ones included; here each is a place of the ring
``RING``, from which the priority goes down. The others ask again in the next cycle, and are answered as if they had come then. So an acquire
that comes in the cycle of a release sees it, one cycle later.

What the core has sent to the data memory goes on: the accesses of a bundle reach the memory 4 cycles after the bundle, also while the core waits
for a lock (the wait leaves empty places behind them). A bank conflict stops everything: the issue, and the accesses behind it with
their empty places. Register results wait with the core. So a conflict in the bundle of a lock instruction or up to 3 bundles before it hides
its cycle, and a long wait hides the conflicts of the ``acq``'s bundle and of the 3 bundles after it.

Checked by the check ``flow_locks`` (one core: 1 to 6 lock instructions, with and without bank conflicts) and
the check ``lock_masters`` (up to four cores, with lock instructions far apart and close together, and the tile's DMA)."""

from __future__ import annotations

import collections
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence

from .control_flow import acquire, release

RESEND, BETWEEN, BUSY = 3, 2, 2  # cycles: a refused request goes out again, two sends, a served lock takes no new request
TOLD, RESUME, LOOKS = 2, 5, 4  # cycles until the wait flag is set and cleared; the bundle after a lock instruction that looks at it
MEMORY = 4  # cycles from a bundle to its data memory accesses
NEVER = -(1 << 60)  # a cycle before all others (cycles can be negative: a core that starts before the one whose clock counts)
# who asks a lock: the core that has this tile as its west, south or north neighbour, the tile's own core, its DMA channels. Place 5: nobody of these
RING = {"s2mm0": 0, "west": 1, "south": 2, "own": 3, "north": 4, "mm2s1": 6, "mm2s0": 7, "s2mm1": 8}
START = 4  # the place of both rings of every lock in a new hardware context; a core reset does not move them


class Locks:
    """The locks, by id (``values`` a sequence) or by any key (a mapping), and who gets the next answer."""

    def __init__(self, values: Sequence[int | None] | Mapping[Hashable, int | None], broken: Iterable[Hashable] = ()):
        self.values: dict[Hashable, int | None] = dict(values) if isinstance(values, Mapping) else dict(enumerate(values))
        self.broken = set(broken)
        self.places: dict[Hashable, list[int]] = collections.defaultdict(lambda: [START, START])  # lock -> its places of the ring: for releases, for acquires
        self.asked: dict[Hashable, dict[str, Sender]] = {}  # lock -> the masters that ask it now

    def serve(self) -> list[tuple[Sender, Hashable, bool]]:
        """The end of a cycle: every lock that is asked answers one master. (sender, lock, granted)."""
        r = []
        for k, who in list(self.asked.items()):
            acquiring = all(u.acquiring for u in who.values())
            place = self.places[k]
            unit = who.pop(self.first(k, acquiring, [n for n, u in who.items() if u.acquiring == acquiring]))
            place[acquiring] = (place[acquiring] + 1) % 9
            if not who:
                del self.asked[k]
            r.append((unit, k, self._change(k, acquiring, unit.change)))
        return r

    def first(self, k: Hashable, acquiring: bool, names: Sequence[str]) -> str:
        """Who of these masters gets the answer."""
        return min(names, key=lambda n: (self.places[k][acquiring] - RING[n]) % 9)

    def _change(self, k: Hashable, acquiring: bool, change: int) -> bool:
        value = self.values[k]
        if value is None or k in self.broken:  # (no module there, or a release took it out of 0..63: refused for ever)
            return False
        if acquiring:
            self.values[k], granted = acquire(value, change)
            return granted
        self.values[k], broken = release(value, change)
        if broken:
            self.broken.add(k)
        return True


class Sender:
    """A core's requests to the locks of one module."""

    def __init__(self, locks: Locks):
        self.locks = locks
        self.names: dict[Hashable, str] = {}
        self.ready: dict[Hashable, int] = {}  # lock -> the cycle from which its request may go out
        self.busy: dict[Hashable, int] = {}  # lock -> the last cycle in which a new request for it is lost
        self.out: set[Hashable] = set()  # the requests that are at their locks
        self.acquiring, self.change = True, 0
        self.answers: list[bool] = []  # of the cycle ``answered``, not looked at yet
        self.answered = NEVER  # the cycle of the last answer
        self.waits = False
        self._set: set[int] = set()  # cycles in which the wait flag is set and cleared
        self._clear: set[int] = set()

    def begin(self, now: int) -> None:
        """What the last cycle's answers change, and the wait flag in this cycle."""
        if self.answers:
            granted = any(self.answers)
            for k in self.out:
                if granted:
                    del self.ready[k]
                    self.busy[k] = self.answered + BUSY
                else:
                    self.ready[k] = self.answered + RESEND
                if k in self.locks.asked:  # (it has not been its turn yet)
                    self.locks.asked[k].pop(self.names[k], None)
                    if not self.locks.asked[k]:
                        del self.locks.asked[k]
            if granted:
                self._clear.add(self.answered + RESUME)
            self.out, self.answers = set(), []
        self.waits = (self.waits or now in self._set) and now not in self._clear

    def request(self, now: int, acquiring: bool, change: int, lock: Hashable, name: str) -> None:
        self.acquiring, self.change = acquiring, change
        self._set.add(now + TOLD)
        self.names[lock] = name
        if self.busy.get(lock, NEVER) < now:
            self.ready.setdefault(lock, now)

    def send(self, now: int) -> None:
        """The end of a cycle: the requests that are up and ready go to their locks."""
        if now - self.answered < BETWEEN:
            return
        for k in [k for k, at in self.ready.items() if at <= now and k not in self.out]:
            self.out.add(k)
            there = self.locks.asked.setdefault(k, {})
            assert there.get(self.names[k], self) is self, f"two cores are {self.names[k]!r} to lock {k}: each needs a view of its own"
            there[self.names[k]] = self

    def answer(self, now: int, granted: bool) -> None:
        self.answers.append(granted)
        self.answered = now


class LockUnit:
    """A core's side. view: the lock that an id means, and the core's name in its ring (default: the id itself, "own")."""

    def __init__(self, locks: Locks, view: Callable[[int], tuple[Hashable, str]] = lambda i: (i, "own")):
        self.locks, self.view = locks, view
        self.senders = [Sender(locks) for _ in range(4)]  # south, west, north, own

    def begin(self, now: int) -> None:
        for s in self.senders:
            s.begin(now)

    def request(self, now: int, acquiring: bool, lock: int, change: int) -> None:
        self.senders[lock >> 4].request(now, acquiring, change, *self.view(lock))

    def send(self, now: int) -> None:
        for s in self.senders:
            s.send(now)

    def waits(self, lock: int) -> bool:
        """Whether the bundle that looks at a request for this lock has to wait."""
        return self.senders[lock >> 4].waits


class Issuer:
    """One core's issue: ``times`` grows by the cycle of every bundle."""

    def __init__(self, bundles: int, requests: Mapping[int, tuple[bool, int, int]], conflicts: Mapping[int, int], unit: LockUnit, start: int = 0):
        self.bundles, self.requests, self.conflicts, self.unit, self.start = bundles, requests, conflicts, unit, start
        self.times: list[int] = []
        self._line: dict[int, int] = {}  # position in the pipeline to the memory -> the bundle whose accesses are there
        self._place, self._until = -1, start - 1  # the position whose accesses run now, and the last cycle that they need

    def step(self, now: int) -> None:
        if now < self.start:
            return
        self.unit.begin(now)
        if now > self._until:
            self._place += 1
            self._until = now + (self.conflicts.get(self._line.pop(self._place), 0) if self._place in self._line else 0)
        b = len(self.times)
        if b < self.bundles and now >= self._until and not (b - LOOKS in self.requests and self.unit.waits(self.requests[b - LOOKS][1])):
            self.times.append(now)
            self._line[self._place + MEMORY] = b
            if b in self.requests:
                self.unit.request(now, *self.requests[b])


def run_together(cores: Sequence[Issuer], locks: Locks, *, others: Mapping[int, tuple[Hashable, int]] | None = None, first: int = 0, limit: int = 1000,
                 stop: Callable[[int], bool] = lambda now: False) -> None:
    """The cycles ``first`` to ``limit`` of cores that share locks, or fewer if ``stop`` says so after a cycle. others: what the host writes to the
    locks: cycle -> (lock, value)."""
    for now in range(first, limit):
        if others and now in others:
            locks.values[others[now][0]] = others[now][1]
        for c in cores:
            c.step(now)
        for c in cores:
            c.unit.send(now)
        for sender, _, granted in locks.serve():
            sender.answer(now, granted)
        if stop(now):
            return


def issue_times(bundles: int, requests: Mapping[int, tuple[bool, int, int]], conflicts: Mapping[int, int], unit: LockUnit, *,
                others: Mapping[int, tuple[int, int]] | None = None, limit: int = 1000) -> list[int]:
    """The cycle in which each bundle of one core is issued, from 0; fewer than ``bundles`` if it still waits after ``limit`` cycles."""
    c = Issuer(bundles, requests, conflicts, unit)
    run_together([c], unit.locks, others=others, limit=limit)
    return c.times
