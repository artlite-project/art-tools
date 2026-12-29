"""Runs hand-written core programs on the NPU: up to 32 cores a dispatch, each with a program (up to 16 KB) and data memory
of its own, and returns the cores' data memories.

    from arttools.npu.rig import Rig
    with Rig() as rig:                      # (waits until no other Rig of this user is open: keep it short, one Rig per batch of work)
        out = rig.run(programs, data, cycles=1 << 14)

- ``programs``: a list of at most 32 ``bytes`` (``arttools.isa.program``); core k is column k // 4, row 2 + k % 4. A longer
  list runs in several dispatches.
- ``data``: ``None`` or a uint8 array [len(programs), n]: written to each core's data memory at ``data_at`` before it
  starts (n a multiple of 4). A core sees its own data memory at ``DM`` = 0x70000.
- returned: uint8 [len(programs), out_len], the data memory from ``out_at`` on, read after the run.

One dispatch, a single transaction (``arttools.isa.transactions``): every core in reset -> its program written -> its data by DMA ->
every timer to 0, every core enabled -> a poll until bit log2(``cycles``) of the last enabled core's timer is set ->
every core in reset -> the data memories by DMA. Nothing waits for a core, so a program that hangs, runs away or
stalls on a lock or stream costs its own results only: no hang detection, no recovery. A program ends with ``done`` or a
jump to itself, and stores a mark if the caller wants to know that it got there.

The array configuration (``design/array.pdi``, written by ``tools/array_design.py``) has only routes: a path from each shim through its memory tile to the data
memory of the four cores of the column and back.

Data and address registers and data memory keep what the previous program left; the reset sets the control and status registers,
lr and the loop registers to their defaults (``core_reset`` in registers.json). A program sets every register it reads, and
the caller fills the memory it compares."""

from __future__ import annotations

import fcntl
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Self

import numpy as np

from ..isa import transactions as txn
from .device import Context, Device

Write = tuple[int | tuple[int, int], int, int]  # a register write: a core (-1: every core) or a tile (column, row), its address, the value
Writes = Sequence[Write]
LOCK = Path(os.environ.get("ARTTOOLS_LOCK", Path(tempfile.gettempdir()) / f"arttools-{os.getuid()}.lock"))
DESIGN = Path(__file__).parent / "design" / "array.pdi"
DM = 0x70000  # a core's own data memory in its address space
CORES = [(c, r) for c in range(8) for r in range(2, 6)]
PM, CONTROL, STATUS, TIMER_CONTROL, TIMER_LOW = 0x20000, 0x32000, 0x32004, 0x34000, 0x340F8
BD, S2MM_CTRL, MM2S_CTRL, S2MM_STATUS, MM2S_STATUS = 0x1D000, 0x1DE00, 0x1DE10, 0x1DF00, 0x1DF10
CORE_LOCK = 0x1F000
IDLE = 0x7 << 20 | 1 << 19 | 3  # (a DMA channel's status: queued tasks, running, state)
PM_BYTES, DM_BYTES = 0x4000, 0x10000
MEM_OUT = 0x40000  # the memory tile's half that collects the outputs


def _tiles(core: int | tuple[int, int], n: int) -> list[tuple[int, int]]:
    """The tiles of a register write: every core in use (-1), one core, or any tile as (column, row)."""
    return [core] if isinstance(core, tuple) else CORES[:n] if core < 0 else [CORES[core]] if core < n else []


class Rig:
    def __init__(self, lock: bool = True):
        """lock: wait for the other processes of this user that use a Rig (the file ``ARTTOOLS_LOCK``)."""
        self._lock: IO | None = None
        if lock:
            self._lock = open(LOCK, "a", encoding="ascii")  # noqa: SIM115
            fcntl.flock(self._lock, fcntl.LOCK_EX)
        self.device = Device()
        self.context = Context(self.device, DESIGN.read_bytes())
        self.inb = self.device.buffer(32 * DM_BYTES)
        self.outb = self.device.buffer(32 * DM_BYTES)
        self.dispatches = 0
        self.masters: list[list[int]] = []  # (what ``checks.scope`` found in the cores' stream switches)
        self._templates: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._common: tuple[int, bytes] | None = None

    def common(self, code: bytes, at: int) -> None:
        """Code that every core keeps at address ``at`` of its program memory over the next dispatches (until the Rig
        closes): programs then only bring what differs."""
        if self._common == (at, code):
            return
        t = txn.Txn()
        words = np.frombuffer(code, np.uint32).tolist()
        for c, r in CORES:
            t.write32(txn.tile_address(c, r, CONTROL), 2)
            t.blockwrite(txn.tile_address(c, r, PM + at), words)
        t.token_controller(0, txn.S2MM, 0)
        self._submit(t.words())
        self._common = (at, code)

    def _submit(self, words: np.ndarray) -> None:
        self.context.run(words, [self.inb, self.outb])
        self.dispatches += 1

    def run_array(self, programs: np.ndarray, data: np.ndarray, *, data_at: int = 0, out_at: int = 0, out_len: int = DM_BYTES,
                  cycles: int = 1 << 14, setup: Writes | None = None) -> np.ndarray:
        """``run`` for at most 32 programs of one length (uint8 [n, bytes]): the transaction is built once per shape and
        only its program words change, about 1 ms a dispatch. The returned array is the output buffer itself, valid
        until the next dispatch or ``close``."""
        n, size = programs.shape
        nin = data.shape[1]
        key = (n, size, nin, data_at, out_at, out_len, cycles, tuple(setup or ()))
        if key not in self._templates:
            marks = [np.concatenate([np.array([0xC0DE0000 + k], np.uint32), np.zeros(size // 4 - 1, np.uint32)]).tobytes()
                     for k in range(n)]
            w = self._build(marks, nin, data_at=data_at, out_at=out_at, out_len=out_len, cycles=cycles, setup=setup or [])
            at = np.array([np.flatnonzero(w == 0xC0DE0000 + k)[0] for k in range(n)])
            self._templates[key] = (w.copy(), (at[:, None] + np.arange(size // 4)[None]).reshape(-1))
        words, at = self._templates[key]
        words[at] = np.ascontiguousarray(programs).view(np.uint32).reshape(-1)
        self.inb.array[:n * nin].reshape(n, nin)[:] = data
        self.inb.to_device(n * nin)
        self._submit(words)
        self.outb.from_device(n * out_len)
        return self.outb.array[:n * out_len].reshape(n, out_len)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.context.close()
        self.inb.free()  # (a mapping that stays keeps the device open, and with it the context's heap: 68 MB until the process ends)
        self.outb.free()
        self.device.close()
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def reg(self, core: int, address: int) -> int:
        """A register of a core tile, read by the driver between dispatches (``Context.read_register``)."""
        return self.context.read_register(*CORES[core], address)

    def run(self, programs: list[bytes], data: np.ndarray | None = None, *, data_at: int = 0, out_at: int = 0,
            out_len: int = DM_BYTES, cycles: int = 1 << 14, setup: Writes | None = None,
            late: Writes | None = None, leave: bool = False,
            after: Writes | None = None) -> np.ndarray:
        """See the module docstring. setup: register writes (core, tile address, value) before the cores start (locks
        ...; ``core`` -1: every core, (column, row): any tile). late: the same, about 1024 cycles after the cores started. leave: the cores stay
        enabled at the end, so that ``reg`` reads the registers of a core that waits or has halted (a reset clears them). after: register writes once the
        cores are in reset again, before their memories are read (routes and channels that a test changed)."""
        n = len(programs)
        out = np.empty((n, out_len), np.uint8)
        for i in range(0, n, 32):
            out[i:i + 32] = self._dispatch(programs[i:i + 32], None if data is None else data[i:i + 32], data_at=data_at,
                                           out_at=out_at, out_len=out_len, cycles=cycles, setup=setup or [], late=late or [],
                                           leave=leave, after=after or [])
        return out

    def _dispatch(self, programs: list[bytes], data: np.ndarray | None, *, data_at: int, out_at: int, out_len: int,
                  cycles: int, setup: Writes, late: Writes, leave: bool,
                  after: Writes) -> np.ndarray:
        n, nin = len(programs), 0
        if data is not None:
            nin = data.shape[1]
            assert data.shape == (n, nin) and data.dtype == np.uint8
            self.inb.array[:n * nin].reshape(n, nin)[:] = data
            self.inb.to_device(n * nin)
        self._submit(self._build(programs, nin, data_at=data_at, out_at=out_at, out_len=out_len, cycles=cycles, setup=setup,
                                 late=late, leave=leave, after=after))
        self.outb.from_device(n * out_len)
        return self.outb.array[:n * out_len].reshape(n, out_len).copy()

    def _build(self, programs: list[bytes], nin: int, *, data_at: int, out_at: int, out_len: int, cycles: int,
               setup: Writes, late: Writes | None = None, leave: bool = False,
               after: Writes | None = None) -> np.ndarray:
        """The transaction's words."""
        n = len(programs)
        assert cycles & (cycles - 1) == 0 and 64 <= cycles <= 1 << 30
        assert out_at % 4 == 0 == out_len % 4 and 0 < out_len <= DM_BYTES - out_at
        ncol = (n + 3) // 4
        cores = CORES[:n]
        t = txn.Txn()
        A = txn.tile_address
        for (c, r), p in zip(cores, programs, strict=True):
            assert 0 < len(p) <= PM_BYTES and len(p) % 4 == 0, len(p)
            assert self._common is None or len(p) <= self._common[0], "the program overlaps the common code"
            t.write32(A(c, r, CONTROL), 2)
            t.blockwrite(A(c, r, PM), np.frombuffer(p, np.uint32).tolist())
        if nin:
            assert nin % 4 == 0 == data_at % 4 and 0 < nin <= DM_BYTES - data_at
            base = self.inb.address
            for c in range(ncol):
                k = min(4, n - 4 * c)
                for i in range(k):  # (memtile: one BD in and one out per core, lock i between them)
                    t.lock_set(c, 1, i, 0)
                    t.mem_bd(c, i, txn.mem_bd_words(addr=i * nin, nwords=nin // 4, release=(txn.mem_lock(i), 1),
                                                    next_bd=i + 1 if i + 1 < k else None))
                    b = 8 + i if i % 2 == 0 else 24 + 8 + i
                    t.mem_bd(c, b, txn.mem_bd_words(addr=i * nin, nwords=nin // 4, acquire=(txn.mem_lock(i), 1, True)))
                    self._core_task(t, c, 2 + i, data_at, nin, bd=0, queue=S2MM_CTRL + 4)
                    t.mem_push(c, txn.MM2S, i, b)
                t.mem_push(c, txn.S2MM, 0, 0)
                t.shim_task(c, txn.MM2S, 0, 0, address=base + 4 * c * nin, nbytes=k * nin)
            for c, r in cores:
                t.maskpoll32(A(c, r, S2MM_STATUS), 0, IDLE)
        for core, address, value in setup:
            for c, r in _tiles(core, n):
                t.write32(A(c, r, address), value)
        for c, r in cores:
            t.write32(A(c, r, TIMER_CONTROL), 1 << 31)
            t.write32(A(c, r, CONTROL), 1)
        c, r = cores[-1]
        if late:
            t.maskpoll32(A(c, r, TIMER_LOW), 1024, 1024)
            for core, address, value in late:
                for c1, r1 in _tiles(core, n):
                    t.write32(A(c1, r1, address), value)
        t.maskpoll32(A(c, r, TIMER_LOW), cycles, cycles)
        for c, r in cores:
            if not leave:
                t.write32(A(c, r, CONTROL), 2)
        for core, address, value in after or []:
            for c, r in _tiles(core, n):
                t.write32(A(c, r, address), value)
        base = self.outb.address
        for c in range(ncol):
            k = min(4, n - 4 * c)
            t.token_controller(c, txn.S2MM, 0)
            t.shim_task(c, txn.S2MM, 0, 1, address=base + 4 * c * out_len, nbytes=k * out_len, token=True)
            for i in range(k):
                lock = 8 + i
                t.lock_set(c, 1, lock, 0)
                b = 16 + i if i % 2 else 24 + 16 + i  # (S2MM channel 1 + i: BDs by its parity)
                t.mem_bd(c, b, txn.mem_bd_words(addr=MEM_OUT + i * out_len, nwords=out_len // 4,
                                                release=(txn.mem_lock(lock), 1)))
                t.mem_bd(c, 20 + i, txn.mem_bd_words(addr=MEM_OUT + i * out_len, nwords=out_len // 4,
                                                     acquire=(txn.mem_lock(lock), 1, True),
                                                     next_bd=21 + i if i + 1 < k else None))
                t.mem_push(c, txn.S2MM, 1 + i, b)
                self._core_task(t, c, 2 + i, out_at, out_len, bd=8, queue=MM2S_CTRL + 4)
            t.mem_push(c, txn.MM2S, 4, 20)
        t.sync(col=0, direction=txn.S2MM, channel=0, ncol=ncol)
        return t.words()

    @staticmethod
    def _core_task(t: txn.Txn, c: int, r: int, at: int, nbytes: int, *, bd: int, queue: int) -> None:
        """A core tile DMA task over its memory [at, at + nbytes): one BD per 32 KB."""
        A, k = txn.tile_address, 0
        parts = [(a, min(0x8000, at + nbytes - a)) for a in range(at, at + nbytes, 0x8000)]
        for k, (a, m) in enumerate(parts):
            nxt = 0 if k + 1 == len(parts) else (bd + k + 1) << 27 | 1 << 26
            t.blockwrite(A(c, r, BD + 32 * (bd + k)), [(a // 4) << 14 | m // 4, 0, 0, 0, 0, nxt | 1 << 25])
        t.write32(A(c, r, queue), bd)
