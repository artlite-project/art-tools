"""The order of data-memory accesses inside one core: what a sequence of loads and stores does when the accesses are too close,
bit for bit. ``machine.run`` runs instructions one at a time; this module has the parts that only show between them.

An instruction accesses memory in these cycles, the issue cycle being cycle 1 (stalls hold the whole pipeline, so they do not change the picture):

    loads, and the word that a byte or halfword store reads     5
    stores of the st slot                                       5 (shift-round-saturate stores: 7)
    the write of a byte or halfword store                       11

**Banks.** ``arbiter.py``: 8 banks of 32-byte lines, one access per bank and cycle, a priority that rotates with every access
served. A byte or halfword store asks for its bank twice, as an lda-slot read and as an st-slot write.

**Byte and halfword stores.** The word and the store's data travel down the pipeline with the instruction, but its address waits
in a register that all of them share: it is loaded in cycle 8 and used in cycle 11, for the word's address *and* for the place of
the bytes inside the word. A second byte or halfword store 1 to 3 cycles later replaces the address before the first one used
it, so the first one's data go to the second one's address.

**One write port.** A store of the st slot that writes in the same cycle as a byte or halfword store shares the port with it: a 32-bit store
wins and the byte or halfword store is dropped; a wider store supplies the address (its bits 1:0 ignored) and the byte or
halfword store supplies the 4 bytes that are written, nothing else of the wider store is. The place of the bytes inside the
word comes from the byte or halfword store's address (the shared register), or from the address of a shift-round-saturate store."""

from __future__ import annotations

from dataclasses import dataclass

from . import arbiter

ORDER = arbiter.ORDER.tolist()
LDA, LDB, ST = arbiter.UNIT["lda"], arbiter.UNIT["ldb"], arbiter.UNIT["st"]  # the ports, by slot (a byte or halfword store reads through LDA and writes through ST)
READ, WRITE, WRITE_SRS, CAPTURE, WRITE_PART = 5, 5, 7, 8, 11


@dataclass
class Access:
    """A load (data None) or a store of the bundle issued at ``t``. ``size`` in bytes; the address bits below it are ignored."""

    t: int
    port: int
    address: int
    size: int
    data: bytes | None = None
    srs: bool = False
    word: bytes = b""  # (a byte or halfword store: the word it read)
    loaded: bytearray | None = None  # (a load: the result)

    @property
    def part(self) -> bool:
        return self.data is not None and self.size < 4


@dataclass
class _Request:
    port: int
    address: int  # aligned to the access
    size: int
    source: Access | None  # what receives the bytes read
    data: bytes | None = None
    only: int | None = None  # (a write that lost its data: these 4 bytes of it are written)


def bank(address: int) -> int:
    return int(arbiter.bank(address))


def run(accesses: list[Access], memory: bytearray, base: int, states: list[int]) -> int:
    """Runs the accesses on ``memory`` (its first byte at ``base``) and fills each load's ``loaded``. ``states``: the 8 arbiters' states,
    changed in place. Returns the stall cycles."""
    events: dict[int, list[tuple[str, Access]]] = {}
    for a in accesses:
        if a.part:
            for at, what in ((READ, "read"), (CAPTURE, "capture"), (WRITE_PART, "part")):
                events.setdefault(a.t + at, []).append((what, a))
        else:
            events.setdefault(a.t + (READ if a.data is None else WRITE_SRS if a.srs else WRITE), []).append(("read" if a.data is None else "write", a))
    shared = 0
    stalls = 0
    for time in sorted(events):
        now = events[time]
        for a in (a for w, a in now if w == "capture"):
            shared = a.address
        part = next((a for w, a in now if w == "part"), None)
        full = [a for w, a in now if w == "write"]
        assert len(full) < 2, "two stores of the st slot write in one cycle: not modelled"
        merged = b""
        if part is not None:
            assert part.data is not None
            w, at = bytearray(part.word), (full[0].address if full and full[0].srs else shared) & 3 & -part.size
            w[at:at + part.size] = part.data[:part.size]
            merged = bytes(w)
        todo = [_Request(LDA, a.address & -a.size, a.size, a) if a.data is None and a.port == LDA else
                _Request(a.port, a.address & -a.size, a.size, a) if a.data is None else _Request(LDA, a.address & -4, 4, a)
                for w, a in now if w == "read"]
        if full:
            a = full[0]
            if part is None or a.size == 4:
                todo.append(_Request(ST, a.address & -a.size, a.size, None, a.data))
            else:
                todo.append(_Request(ST, a.address & -a.size, a.size, None, merged, a.address & -4))
        elif part is not None:
            todo.append(_Request(ST, shared & -4, 4, None, merged))
        stalls += _serve(todo, memory, base, states)
    return stalls


def _serve(todo: list[_Request], memory: bytearray, base: int, states: list[int]) -> int:
    """One cycle's requests, bank by bank. Returns the stall cycles."""
    queues: dict[int, list[tuple[_Request, int]]] = {}
    for r in todo:
        if r.data is None:
            assert r.source is not None
            if r.source.part:
                r.source.word = b""
            else:
                r.source.loaded = bytearray(r.size)
        for o in range(0, r.size, 32):
            queues.setdefault(bank(r.address + o), []).append((r, o))
    for b, q in queues.items():
        rest = list(q)
        while rest:
            r, o = min(rest, key=lambda x: ORDER[states[b]][x[0].port])
            rest.remove((r, o))
            states[b] = (states[b] + 1) % 3
            lo, n = r.address + o - base, min(r.size, 32)
            if r.data is None:
                assert r.source is not None
                if r.source.part:
                    r.source.word = bytes(memory[lo:lo + n])
                else:
                    assert r.source.loaded is not None
                    r.source.loaded[o:o + n] = memory[lo:lo + n]
            elif r.only is None:
                memory[lo:lo + n] = r.data[o:o + n]
            elif r.address + o <= r.only < r.address + o + n:
                memory[r.only - base:r.only - base + 4] = r.data
    return max(map(len, queues.values()), default=1) - 1


__all__ = ["LDA", "LDB", "ST", "Access", "bank", "run"]
