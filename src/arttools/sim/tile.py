"""The tile around the core: what an access of the tile's address map does, the control port, program memory against the instruction fetch, the events
that errors raise.

A ``Tile`` holds the state of one core tile (registers, locks, program memory, handler and event status) for one ``pipeline.Core`` with one data set
(``Core(..., model=tile)``), whose data memory then has 256 KB: its own 64 KB and the south, west and north neighbour's. ``tile.port`` is the tile's
control port as an end of a link: ``core.links = {"ms": tile.port, "ss": tile.port}``, run with ``linked.run`` (``diagnose`` does both). Without a
model ``pipeline.py`` takes every access as one of the core's own data memory.

Measured (the check ``tile_model`` compares whole scripts of accesses with the NPU):

- ``lda.tm`` / ``st.tm``: an access that no register answers returns 0, writes nothing and sets SLVERR (also below 0x80000, unaligned, LOCK_REQUEST);
  the other words of a 16-byte line that holds a register read 0 and ignore a write without an error; privileged registers ignore writes.
- The control port: data words are written when the last announced one is there. A packet that ends too early leaves the port waiting; TLAST on the
  control header of a write does not (nothing is written). Operation 3 reads, as operation 1. Data words after the announced ones are the next packet.
  A packet with a parity error is dropped up to its TLAST; a bad stream header after a packet that ended with TLAST shows its status bit only with the
  next word. A response has the request header's packet type, or 7 after an error. A read of LOCK_REQUEST performs the request of its first word only;
  a write of it is an error. A lock's value (0x1F000 + 16 i) reads 0 unless it is the packet's first word. 0x24000..0x27FFF reads program memory.
- Program memory: an access of the port that meets a fetch of its 8 KB bank in the same cycle is lost. The fetches are those of ``control_flow.Sequencer``
  (16-byte windows, five ahead), the port's access is ``ControlPort.WRITE`` / ``READ`` cycles after it takes a packet's last word. A write of less than
  a line (1 to 3 words) uses the bank twice, ``REWRITE`` cycles apart, and all of it is lost if either access meets a fetch.

Not modelled: the data memory's arbiters for the port's and the neighbours' accesses; the locks' registers of a core that has a lock unit (``Core.locks``:
``linked.run`` refuses the two together); the order of the port's lock requests against the core's own lock instructions (``pipeline.py`` resolves those after
the run); waits for a lock in the fetch cycles; the events other than 55, 57, 60, 66 and 72; a core's wake-up after ``done`` (``pipeline.py`` ends there; the
NPU goes on one cycle after an enabling event); the 1 or 2 cycles more that an ``lda.tm`` or a load of a neighbour's memory sometimes takes on the NPU; the
memtile and the shim beyond ``TileMap``. ``dma_accesses``, ``broadcast_latency`` and ``barrier_wake`` are the measured numbers of the DMA and of the
broadcast network for other models to use."""

from __future__ import annotations

import dataclasses
from collections import deque
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np

from ..isa.tile_map import CORE_REGISTERS, DM_BYTES, PM, PM_BYTES, TM, tile_map
from .control_flow import Sequencer, acquire, change_of, release

if TYPE_CHECKING:
    from collections.abc import Callable

    from .pipeline import Core

BUS_STATUS, HANDLER_STATUS, EVENT_STATUS, TIMER_LOW = 0x32038, 0x3FF30, 0x34200, 0x340F8
LOCK_VALUE, LOCKS_OVERFLOW, LOCKS_UNDERFLOW = 0x1F000, 0x1F120, 0x1F128
SLVERR = 4  # Core_Processor_Bus
HEADER_PARITY, CONTROL_PARITY, PORT_SLVERR, TLAST_ERROR = 1, 2, 4, 8  # TILE_CONTROL_PACKET_HANDLER_STATUS
PM_REG_ACCESS_FAILURE, CONTROL_PKT_ERROR, DM_ADDRESS_OUT_OF_RANGE, DM_ACCESS_TO_UNAVAILABLE, PROCESSOR_BUS_ERROR = 55, 57, 60, 66, 72
ERROR_EVENTS = (PM_REG_ACCESS_FAILURE, CONTROL_PKT_ERROR, DM_ADDRESS_OUT_OF_RANGE, DM_ACCESS_TO_UNAVAILABLE, PROCESSOR_BUS_ERROR)
# reset values (read on tiles that no script had written) of registers that are written and read back
RESET = {"TIMER_TRIG_EVENT_LOW_VALUE": 0xFFFFFFFF, "TIMER_TRIG_EVENT_HIGH_VALUE": 0xFFFFFFFF}


@dataclasses.dataclass
class Finding:
    cycle: int
    pc: int | None
    text: str
    count: int = 1

    def __str__(self) -> str:
        at = "" if self.pc is None else f", pc {self.pc:#06x}"
        more = f"  ({self.count} times, this is the first)" if self.count > 1 else ""
        return f"cycle {self.cycle}{at}: {self.text}{more}"


class Tile:
    """One core tile's state. Registers that nothing has written have unknown values: they read 0 and are reported by ``known``."""

    def __init__(self, column: int = 0, row: int = 2, *, bus: bool = False, locks: dict[int, int] | None = None):
        """bus: whether Core_Processor_Bus is enabled at the start (off after a reset). locks: the values of the tile's own locks (0..15)."""
        self.map = tile_map("core")
        self.column, self.row = column, row
        self.neighbours = {"south": row > 2, "west": column > 0, "north": row < 5}  # (rows 2..5 are the core tiles)
        self.values: dict[int, int] = {BUS_STATUS: int(bus), HANDLER_STATUS: 0, **{EVENT_STATUS + 4 * w: 0 for w in range(4)}}
        for r in self.map.words.values():
            if r.name in RESET:
                self.values[r.offset] = RESET[r.name]
        self.locks = [(locks or {}).get(k, 0) for k in range(16)]
        self.overflow, self.underflow = 0, 0
        self.pm = bytearray(PM_BYTES)
        self.findings: list[Finding] = []
        self._found: dict[tuple, Finding] = {}
        self.cycle, self.pc = 0, None  # of what is reported now
        self.stuck = False  # an access of the bus while it is off: the core waits, and nothing here switches it on
        self.ended = True  # whether the program got to its end (``diagnose``: no wait without an end, no limit)
        self.core: Core | None = None
        self.port = ControlPort(self)
        self.issued: dict[int, tuple[int, int]] = {}  # time of issue -> (pc, cycle)
        self.fetches: dict[int, int] = {}  # cycle -> the program memory banks fetched from (a bit each)
        self.code: deque[tuple[int, int, bytes]] = deque()  # (cycle from which a fetch sees it, address in program memory, bytes) written by the port
        self.reads: list[tuple[int, int]] = []  # (value, known bits) of every lda.tm, in order
        self.timer_reads = 0
        self._watched = 0

    # --- findings ----------------------------------------------------------------------------------------------------------
    def report(self, text: str, *, cycle: int | None = None, pc: int | Literal["now"] | None = "now", same: object = None) -> None:
        """pc: "now" the bundle that is simulated, None no address (a finding of the program's end). same: what makes two findings the same one
        (default: the text); repetitions are counted."""
        at = self.pc if pc == "now" else pc
        key = (at, same if same is not None else text)
        if key in self._found:
            self._found[key].count += 1
            return
        f = Finding(self.cycle if cycle is None else cycle, at, text)
        self._found[key] = f
        self.findings.append(f)

    def event(self, number: int) -> None:
        self.values[EVENT_STATUS + 4 * (number // 32)] |= 1 << number % 32

    # --- registers ---------------------------------------------------------------------------------------------------------
    def read_register(self, offset: int) -> tuple[int, int]:
        """(value, bits of it that are known) of a register or a word of a register's line."""
        offset &= ~3
        reg = self.map.register(offset)
        if reg is None:
            return 0, 0xFFFFFFFF
        if LOCK_VALUE <= offset < LOCK_VALUE + 256:
            return (self.locks[(offset - LOCK_VALUE) // 16], 0xFFFFFFFF) if not offset & 12 else (0, 0xFFFFFFFF)
        if offset == LOCKS_OVERFLOW:
            return self.overflow, 0xFFFFFFFF
        if offset == LOCKS_UNDERFLOW:
            return self.underflow, 0xFFFFFFFF
        if EVENT_STATUS <= offset < EVENT_STATUS + 16:  # (the other events are not modelled)
            word = (offset - EVENT_STATUS) // 4
            return self.values[offset], sum(1 << e % 32 for e in ERROR_EVENTS if e // 32 == word)
        if offset in self.values:
            return self.values[offset], ~(reg.fields & ~(reg.rw | reg.wtc | reg.wo)) & 0xFFFFFFFF
        return 0, ~(reg.fields & ~reg.wo) & 0xFFFFFFFF

    def write_register(self, offset: int, value: int) -> None:
        offset &= ~3
        reg = self.map.register(offset)
        if reg is None or reg.privileged:
            return
        value &= 0xFFFFFFFF
        if LOCK_VALUE <= offset < LOCK_VALUE + 256:
            if not offset & 12:
                self.locks[(offset - LOCK_VALUE) // 16] = value & 63
        elif offset == LOCKS_OVERFLOW:
            self.overflow &= ~value
        elif offset == LOCKS_UNDERFLOW:
            self.underflow &= ~value
        elif reg.wtc:
            old = self.values.get(offset, 0) & ~(value & reg.wtc)
            self.values[offset] = old & ~reg.rw | value & reg.rw
        elif reg.rw:
            self.values[offset] = value & reg.rw

    def lock_request(self, address: int) -> int:
        """A read of LOCK_REQUEST (offset in the tile): performs the request, 1 if it succeeds."""
        k, acquiring = address >> 10 & 15, bool(address >> 9 & 1)
        change = change_of(address >> 2)
        broken = (self.overflow | self.underflow) >> k & 1
        if broken:
            return 0
        if acquiring:
            self.locks[k], granted = acquire(self.locks[k], change)
            return int(granted)
        total = self.locks[k] + change
        self.locks[k], broke = release(self.locks[k], change)
        if broke:
            if total < 0:
                self.underflow |= 1 << k
            else:
                self.overflow |= 1 << k
            self.report(f"release of {change} takes lock {k} to {total}: the lock is dead until its bit in Locks_{'Underflow' if total < 0 else 'Overflow'}"
                        " is cleared")
        return 1

    # --- the processor bus -------------------------------------------------------------------------------------------------
    def bus_access(self, offset: int, value: int | None) -> int:
        """``lda.tm`` (value None) or ``st.tm`` of core address 0x80000 + offset -> what a load returns."""
        write = value is not None
        name, address = "st.tm" if write else "lda.tm", (offset + TM) & 0xFFFFF
        if not self.values[BUS_STATUS] & 1:
            self.report(f"{name} with the processor bus off (bit 0 of Core_Processor_Bus, 0x32038): the core waits until the host switches it on. "
                        "If a transaction switches it on before the program starts: --bus, bus=True")
            self.stuck = True
            return 0
        what = self.map.what(offset, "bus", write)
        if what == "error":
            self.values[BUS_STATUS] |= SLVERR
            self.event(PROCESSOR_BUS_ERROR)
            why = ("the address is below 0x80000" + (f" (a null pointer + {address})" if address < 0x1000 else "") if offset < 0 else
                   "the address is not a multiple of 4" if offset & 3 else f"tile offset {offset:#x} is {self.map.region(offset)}")
            hint = ("; data memory is read and written with plain loads and stores at 0x70000 + offset" if 0 <= offset < DM_BYTES else
                    "; a control packet reaches it" if self.map.what(offset, "port") != "error" and offset >= 0 and not offset & 3 else "")
            self.report(f"{name} of {address:#07x}: {why}, which does not answer on the processor bus: "
                        f"{'nothing is written' if write else 'reads 0'}, SLVERR and event 72{hint}", same=(name, what, self.map.region(offset)))
            return 0
        if what == "ignored":
            reg = self.map.register(offset)
            assert reg is not None
            self.report(f"st.tm to {reg.name} ({offset:#x}): a privileged register, the write is ignored without an error")
            return 0
        if what == "line":
            self.report(f"{name} of tile offset {offset:#x}: no register, but its 16-byte line has one: "
                        f"{'ignored' if write else 'reads 0'} without an error", same=(name, what))
        if write:
            self.write_register(offset, value)
            return 0
        return self.read_register(offset)[0]

    def load(self, offset: int) -> int:
        v = self.bus_access(offset, None)
        known = 0xFFFFFFFF
        if self.values[BUS_STATUS] & 1 and self.map.what(offset, "bus") == "register":
            known = self.read_register(offset)[1]
        self.reads.append((v, known))
        return v

    def store(self, offset: int, value: int) -> None:
        self.bus_access(offset, value)

    # --- plain loads and stores --------------------------------------------------------------------------------------------
    def plain_access(self, address: int, nbytes: int, write: bool, *, cycle: int, pc: int | None) -> None:
        """A load or store of the core at ``address`` (any 20 bits)."""
        address &= 0xFFFFF
        side = ("south", "west", "north", "own")[address >> 16 & 3]
        outside = not 0x40000 <= address < 0x80000
        missing = side != "own" and not self.neighbours[side]
        if outside:
            self.event(DM_ADDRESS_OUT_OF_RANGE)
        if missing:
            self.event(DM_ACCESS_TO_UNAVAILABLE)
            if write and self.core is not None:  # (nothing is written)
                q = (address >> 16) + 1 & 3
                self.core.dm[:, q * DM_BYTES:(q + 1) * DM_BYTES] = 0
        if not (outside or missing):
            return
        what = "store" if write else "load"
        null = f" (a null pointer + {address})" if address < 0x1000 else ""
        where = f"the {side} neighbour's data memory" if side != "own" else "the own data memory"
        if missing:
            does = (f"the tile has no {side} neighbour: nothing is written" if write else
                    f"the tile has no {side} neighbour: it returns bytes of an earlier load (0 here)")
        else:
            does = f"{'wrote' if write else 'read'} {where} at {address & 0xFFFF:#06x}"
        events = " and ".join(str(e) for e, on in ((60, outside), (66, missing)) if on)
        self.report(f"{what} of {nbytes} bytes at {address:#07x}{null}: {does} (event {events})", cycle=cycle, pc=pc,
                    same=(what, side, outside, missing))

    # --- the pipeline's calls ----------------------------------------------------------------------------------------------
    def attach(self, core: Core) -> None:
        """Called by ``pipeline.Core``: from now the core's fetches and accesses are recorded."""
        assert core.n == 1, "a tile is one core: run one data set"
        self.core = core
        core.watch = []
        core.trace = [] if core.trace is None else core.trace
        core.seq.__class__ = _Recording
        seq = core.seq
        assert isinstance(seq, _Recording)
        seq.tile, seq.owner = self, seq
        self.sync()

    def sync(self) -> None:
        """The core's program memory is this tile's."""
        assert self.core is not None
        self.pm[:] = self.core.seq.pm[:PM_BYTES]

    def issue(self, t: int, pc: int, cycle: int) -> None:
        self.issued[t] = pc, cycle
        self.cycle, self.pc = cycle, pc
        self.port.advance(cycle)

    def check(self) -> None:
        """After a bundle: the plain accesses that the pipeline made."""
        assert self.core is not None
        watch = self.core.watch
        assert watch is not None
        for t, name, a, size in watch[self._watched:]:
            pc, cycle = self.issued.get(t, (self.pc, self.cycle))
            write = name.startswith(("ST", "VST"))
            self.plain_access(int(a[0]), int(size), write, cycle=cycle, pc=pc)
        self._watched = len(watch)

    def finish(self, cycle: int) -> None:
        """After the run: what the port still does, and what it is left with."""
        self.port.advance(cycle + 1000)
        p = self.port
        if p.state == "data":
            self.report(f"the program ends while the control port waits for {p.n - len(p.data)} more data words: it takes the next packets, "
                        "also a later run's, as data", cycle=cycle, pc=None)
        if p.out:
            self.report(f"{len(p.out)} words of the control port's answers were never read: they stay in the core's stream input", cycle=cycle, pc=None)


class _Recording(Sequencer):
    """``control_flow.Sequencer`` that tells the tile which bank each fetch uses."""

    tile: Tile
    owner: _Recording

    def _fetch(self) -> None:
        if self is self.owner:  # (not the copy that looks ahead for a jl's link)
            core = self.tile.core
            assert core is not None
            cycle = int(core.clock[0])
            line = self.fc & PM_BYTES - 16
            bank = min(line + 16, PM_BYTES - 1) >> 13  # (straight code that runs over 0x2000: its fetch of 0x1FF0 already keeps the second bank busy)
            self.tile.fetches[cycle] = self.tile.fetches.get(cycle, 0) | 1 << bank
            while self.tile.code and self.tile.code[0][0] <= cycle:
                _, at, data = self.tile.code.popleft()
                self.pm = self.pm[:at] + data + self.pm[at + len(data):]
        super()._fetch()


class ControlPort:
    """The tile's control port (``TileControl`` of the stream switch) as the far end of the core's stream output and input. Every word of a packet is
    taken one a cycle; after a packet's last word the port is busy for ``BUSY`` cycles, so that packets in a row cost the cycles of the
    documentation, ``tile/control-packets.md``. The access is ``WRITE`` / ``READ`` cycles after the last word, a read's first answer word can be read ``ANSWER`` cycles
    after it. In data memory the core's access of the same cycle goes first, as the bank usually decides."""

    REWRITE = 4  # cycles from the first to the second access of a program memory write of less than 4 words
    WRITE, READ, ANSWER = 12, 12, 25  # cycles after the port takes a packet's last word (ANSWER: 23 cycles for a lock try)
    FETCHED = 9  # cycles after a write of program memory from which a fetch sees it
    QUEUE = 16  # words the stream output takes before the port does (a row of packets starts within 13 cycles per 32 packets of the NPU)
    BUSY: ClassVar[dict[str, tuple[int, ...]]] = {"register": (2, 2, 2, 2), "dm": (4, 4, 4, 4), "pm": (9, 9, 9, 5)}  # after the last word, by data words

    def __init__(self, tile: Tile):
        self.tile = tile
        self.state = "header"  # "header", "control", "data", "drop"
        self.header = 0
        self.after_tlast = True  # (the last word had TLAST)
        self.late_parity = False  # (the stream header's parity error shows with the next word)
        self.op = self.n = self.address = self.id = 0
        self.headed = 0  # the cycle in which the control header was taken
        self.data: list[int] = []
        self.free = 0  # the cycle from which the next word can be taken
        self.queue: deque[int] = deque()  # the cycles in which the words that were sent are taken
        self.pending: deque[tuple[int, Callable[[int], None], int, int | None]] = deque()  # (cycle, action, cycle of the finding, pc)
        self.out: deque[tuple[int, int, int, bool]] = deque()  # (cycle from which it can be read, word, TLAST, known)
        self.known: list[bool] = []  # of every word that was read

    # --- the link ----------------------------------------------------------------------------------------------------------
    def room(self, now: int) -> bool:
        while self.queue and self.queue[0] < now:
            self.queue.popleft()
        return len(self.queue) < self.QUEUE

    def send(self, now: int, item: tuple[np.ndarray, np.ndarray]) -> None:
        word, tlast = int(item[0][0]), bool(item[1][0])
        at = max(now, self.free)
        self.free = at + 1
        self.queue.append(at)
        self._word(word, tlast, at)

    def word(self, now: int) -> tuple[np.ndarray, np.ndarray] | None:
        self.advance(now)
        if not self.out or self.out[0][0] > now:
            return None
        _, w, last, _ = self.out[0]
        return np.array([w], np.uint32), np.array([last], np.uint32)

    def take(self, now: int) -> None:
        self.known.append(self.out.popleft()[3])

    # --- time ----------------------------------------------------------------------------------------------------------------
    def advance(self, now: int) -> None:
        """Does what is due before cycle ``now`` (whose fetches are not known yet)."""
        t = self.tile
        while self.pending and self.pending[0][0] < now:
            at, action, cycle, pc = self.pending.popleft()
            keep = t.cycle, t.pc
            t.cycle, t.pc = cycle, pc
            action(at)
            t.cycle, t.pc = keep

    def _later(self, at: int, action: Callable[[int], None]) -> None:
        self.pending.append((at, action, self.tile.cycle, self.tile.pc))  # (in the order of ``at``: words are taken in order)

    def _error(self, at: int, bits: int, text: str | None) -> None:
        def raise_it(_: int) -> None:
            self.tile.values[HANDLER_STATUS] |= bits
            self.tile.event(CONTROL_PKT_ERROR)
            if text:
                self.tile.report(text)
        self._later(at, raise_it)

    # --- packets -------------------------------------------------------------------------------------------------------------
    def _word(self, w: int, tlast: bool, at: int) -> None:
        bad = not w.bit_count() & 1
        state = self.state
        if state == "drop":
            if tlast:
                self.state = "header"
        elif state == "header":
            self.header = w
            if tlast:
                self._error(at, TLAST_ERROR | (HEADER_PARITY if bad else 0),
                            f"a control packet of one word ({w:#010x}): TLAST where no packet can end" + (", and its parity is even" if bad else ""))
            else:
                self.state = "control"
                self.late_parity = bad and self.after_tlast
                if bad and not self.after_tlast:
                    self._error(at, HEADER_PARITY, f"control packet dropped: the stream header {w:#010x} has even parity")
        elif state == "control":
            self._control(w, tlast, at)
        else:
            self.data.append(w)
            if len(self.data) == self.n:
                self._write(at, tlast)
            elif tlast:
                self._error(at, TLAST_ERROR, f"control packet ended after {len(self.data)} of {self.n} data words: the port now takes the next packets "
                                             "as data")
        self.after_tlast = tlast

    def _control(self, w: int, tlast: bool, at: int) -> None:
        self.headed = at
        self.state = "header" if tlast else "drop"
        if not self.header.bit_count() & 1:
            if self.late_parity:
                self._error(at, HEADER_PARITY, f"control packet dropped: the stream header {self.header:#010x} has even parity")
            return
        if not w.bit_count() & 1:
            self._error(at, CONTROL_PARITY, f"control packet dropped: the control header {w:#010x} has even parity")
            return
        self.address, self.n, self.op, self.id = w & 0xFFFFF, (w >> 20 & 3) + 1, w >> 22 & 3, w >> 24 & 31
        if self.op & 1:  # (a read)
            if not tlast:
                self._error(at, TLAST_ERROR, f"control packet read of {self.address:#x} goes on after its control header: not answered")
                return
            self._read(at)
        elif tlast:
            self._error(at, TLAST_ERROR, f"control packet write of {self.address:#x} ends at its control header: nothing is written")
        else:
            self.state, self.data = "data", []

    def _kind(self) -> str:
        what = self.tile.map.what(self.address, "port")
        return "register" if what != "memory" else "pm" if self.address >= PM else "dm"

    def _words(self) -> list[int]:
        """The addresses of the packet's words: they stay in their 16-byte line."""
        return [self.address & ~15 | (self.address + 4 * i) & 12 for i in range(self.n)]

    def _lost(self, cycles: tuple[int, ...], address: int, what: str) -> bool:
        """Whether an access of the program memory in one of these cycles meets a fetch."""
        offset = address - PM & PM_BYTES - 1
        if not any(self.tile.fetches.get(at, 0) >> (offset >> 13) & 1 for at in cycles):
            return False
        self.tile.values[HANDLER_STATUS] |= PORT_SLVERR
        self.tile.event(PM_REG_ACCESS_FAILURE)
        self.tile.event(CONTROL_PKT_ERROR)
        self.tile.report(f"control packet {what} program memory {offset:#06x} lost: the core was fetching from the same 8 KB bank", same=("lost", what))
        return True

    def _write(self, at: int, tlast: bool) -> None:
        self.state = "header"
        if not tlast:
            self.tile.report(f"control packet write of {self.address:#x} goes on after its {self.n} data words: the rest is read as a new packet")
        words, data, op, ident, kind, header = self._words(), list(self.data), self.op, self.id, self._kind(), self.header
        first = self.address
        delay = self.WRITE
        if kind == "pm" and self.n < 4:  # (a word that comes later than right behind its header is written a cycle earlier)
            delay += self.REWRITE - (self.n == 1 and at > self.headed + 1)

        def write(now: int) -> None:
            tile, error = self.tile, False
            what = tile.map.what(first, "port", True)
            if kind == "pm":
                if first >= PM + PM_BYTES:
                    tile.report(f"control packet write of {first:#x}, the program memory's error injection window: not modelled")
                    return
                error = self._lost((now,) if len(words) == 4 else (now - self.REWRITE, now), first, "to")
                if not error:
                    for a, v in zip(words, data, strict=True):
                        tile.pm[a - PM:a - PM + 4] = v.to_bytes(4, "little")
                        tile.code.append((now + self.FETCHED, a - PM, v.to_bytes(4, "little")))
            elif what == "error":
                error = True
                tile.values[HANDLER_STATUS] |= PORT_SLVERR
                tile.event(CONTROL_PKT_ERROR)
                tile.report(f"control packet write of {first:#x}: {'LOCK_REQUEST only takes reads' if tile.map.window(first) else 'no register there'},"
                            " nothing is written (handler status bit 2, event 57)")
            elif kind == "dm":
                assert tile.core is not None
                for a, v in zip(words, data, strict=True):
                    tile.core.dm[0, a:a + 4] = np.frombuffer(v.to_bytes(4, "little"), np.uint8)
            else:
                for a, v in zip(words, data, strict=True):
                    reg = tile.map.register(a)
                    if reg is not None and reg.privileged:
                        tile.report(f"control packet write of {reg.name} ({a:#x}): a privileged register, ignored without an error")
                    tile.write_register(a, v)
            if op == 2:
                self._answer(now - delay + self.ANSWER, ident, header, error, [])

        self._later(at + delay, write)
        self.free = at + 1 + self.BUSY[kind][self.n - 1]

    def _read(self, at: int) -> None:
        words, ident, kind, header, first = self._words(), self.id, self._kind(), self.header, self.address
        self.state = "header"

        def read(now: int) -> None:
            tile, error = self.tile, False
            values, known = [0] * len(words), [True] * len(words)
            what = tile.map.what(first, "port")
            if kind == "pm":
                error = self._lost((now,), first, "read of")
                if not error:
                    values = [int.from_bytes(tile.pm[o:o + 4], "little") for o in ((a - PM) % PM_BYTES for a in words)]
            elif what == "error":
                error = True
                tile.values[HANDLER_STATUS] |= PORT_SLVERR
                tile.event(CONTROL_PKT_ERROR)
                tile.report(f"control packet read of {first:#x}: no register there (answer of packet type 7, data 0)")
            elif what == "lock":
                values[0] = tile.lock_request(first & ~3)
            elif kind == "dm":
                assert tile.core is not None
                values = [int.from_bytes(bytes(tile.core.dm[0, a:a + 4]), "little") for a in words]
            else:
                for i, a in enumerate(words):
                    if i and LOCK_VALUE <= a < LOCK_VALUE + 256:
                        continue  # (a lock's value is read by the first word of a packet only)
                    if a in CORE_REGISTERS:
                        known[i] = False
                    else:
                        v, mask = tile.read_register(a)
                        values[i], known[i] = v, mask == 0xFFFFFFFF
            self._answer(now - self.READ + self.ANSWER, ident, header, error, values, known)

        self._later(at + self.READ, read)
        self.free = at + 1 + self.BUSY[kind][self.n - 1]

    def _answer(self, at: int, ident: int, request: int, error: bool, values: list[int], known: list[bool] | None = None) -> None:
        kind = 7 if error else request >> 12 & 7
        head = ident | kind << 12 | self.tile.row << 16 | self.tile.column << 21
        head |= (1 ^ head.bit_count() & 1) << 31
        words = [head, *values]
        known = [True, *(known or [True] * len(values))]
        for i, (w, k) in enumerate(zip(words, known, strict=True)):
            self.out.append((at + i, w, int(i == len(words) - 1), k))


# --- the DMA and the broadcast network ---------------------------------------------------------------------------------------

def dma_accesses(address: int, words: int) -> tuple[list[tuple[int, int, int]], int]:
    """A buffer descriptor inside a tile: ([(cycle, address of the 32-byte line, bytes of it)], cycles). One access for each line it touches; the
    stream moves 8 bytes a cycle and the descriptor costs one cycle more. ``cycle`` is that of the line's first 8 bytes in the stream (watchpoints see
    an MM2S reading a second line that it can buffer up to 2 cycles earlier); an S2MM writes a line 11 cycles after its MM2S reads it for up to 4
    words, 13 for a whole line. Unaligned reads of 32 words and more have been seen one cycle shorter."""
    lo, hi = address & ~7, address + 4 * words
    out = []
    for line in range(address & ~31, hi, 32):
        a, b = max(line, address), min(line + 32, hi)
        out.append(((a - lo) // 8, line, b - a))
    return out, (hi - lo + 7) // 8 + 1


def broadcast_latency(source: tuple[int, int], target: tuple[int, int]) -> int:
    """Cycles a broadcast takes from tile (column, row) to tile (column, row)."""
    return 4 * abs(source[0] - target[0]) + 2 * abs(source[1] - target[1])


def barrier_wake(stops: dict[tuple[int, int], int]) -> dict[tuple[int, int], int]:
    """(column, row) -> the cycle in which a core issues its first bundle after the barrier of the documentation, ``tile/events.md``, that is the fifth one behind
    its ``done``; ``stops``: the cycles in which the cores issue their ``done``, two cores at least.

    Every core broadcasts its ACTIVE level, sees the others' and not its own, and goes on at an edge of what it sees: 8 cycles after the last ``done`` of the
    others has reached it. A core whose own ``done`` comes 3 cycles or more after that has missed the falling edge. It goes on at the rising one, 3 cycles after
    the first new bundle of another core has reached it. With 6 or fewer bundles from one ``done`` to the next the rising edge ends some core's next wait and
    the others hang."""
    way = broadcast_latency
    fall = {k: max(t + way(o, k) for o, t in stops.items() if o != k) for k in stops}
    out = {k: f + 8 for k, f in fall.items() if stops[k] <= f + 2}
    return out | {k: min(t + way(o, k) for o, t in out.items()) + 3 for k in stops if k not in out}
