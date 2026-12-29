"""The NPU through the kernel's ``amdxdna`` driver: buffers of host memory, a context that owns the array, transactions. Linux only; nothing here needs
root, only the right to open ``/dev/accel/accel*`` (the group ``render`` on most distributions).

    from arttools.npu.device import Context, Device
    with Device() as device, Context(device, pdi) as context:      # pdi: an array configuration, as mlir-aie's aiecc writes it
        b = device.buffer(4096)                                    # b.array: uint8 [4096]
        b.array[:] = 1
        b.to_device()                                              # writes the processor's caches back
        context.run(words, [b])                                    # words: a transaction (arttools.isa.transactions)
        b.from_device()                                            # drops the caches' lines
        context.read_register(0, 2, 0x32004)                       # a core's status (xdna-driver's module only)

A transaction holds the final addresses of the buffers it uses (``Buffer.address``). A dispatch may last 2 seconds; then the driver resets the context, and
``run`` raises ``DispatchError``.

It works with the driver of Linux itself (tested with those of 7.0 and 7.3) and with the module of https://github.com/amd/xdna-driver. Reading registers needs the second."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import mmap
import os
import re
import struct
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Self

import numpy as np

from ..isa.tile_map import host_access

HOST = 0x80000000  # where the array's address space has the host's memory
HEAP = 64 << 20  # bytes of the context's device heap: the array configuration, instructions, command buffers
SHARED, DEVICE_HEAP, DEVICE, COMMAND = 1, 2, 3, 4  # enum amdxdna_bo_type
INVALID = (1 << 64) - 1
STATES = {1: "NEW", 2: "QUEUED", 3: "RUNNING", 4: "COMPLETED", 5: "ERROR", 6: "ABORT", 7: "SUBMITTED", 8: "TIMEOUT", 9: "NORESPONSE"}
COMPLETED, TIMEOUT = 4, 8


class DispatchError(RuntimeError):
    """A transaction did not finish. ``state``: the command's state (``STATES``); ``report``: what the firmware said about a hang."""

    def __init__(self, message: str, state: int, report: dict[str, int] | None = None):
        super().__init__(message)
        self.state, self.report = state, report


class _Struct(ctypes.Structure):
    pass


def _struct(name: str, fields: str) -> type[ctypes.Structure]:
    """A C structure from "type name, name; type name": the layouts of include/uapi/drm/amdxdna_accel.h, drm.h."""
    types = {"u64": ctypes.c_uint64, "s64": ctypes.c_int64, "u32": ctypes.c_uint32}
    out = []
    for part in fields.split(";"):
        t, names = part.split(None, 1)
        out += [(n.strip(), types[t]) for n in names.split(",")]
    return type(name, (_Struct,), {"_fields_": out})


CreateContext = _struct("CreateContext", "u64 ext, ext_flags, qos_p; u32 umq_bo, log_buf_bo, max_opc, num_tiles, mem_size, umq_doorbell, handle, syncobj_handle")
DestroyContext = _struct("DestroyContext", "u32 handle, pad")
ConfigContext = _struct("ConfigContext", "u32 handle, param_type; u64 param_val; u32 param_val_size, pad")
CreateBuffer = _struct("CreateBuffer", "u64 flags, vaddr, size; u32 type, handle")
BufferInfo = _struct("BufferInfo", "u64 ext, ext_flags; u32 handle, pad; u64 map_offset, vaddr, xdna_addr")
SyncBuffer = _struct("SyncBuffer", "u32 handle, direction; u64 offset, size")
ExecuteCommand = _struct("ExecuteCommand", "u64 ext, ext_flags; u32 hwctx, type; u64 cmd_handles, args; u32 cmd_count, arg_count; u64 seq")
GetInfo = _struct("GetInfo", "u32 param, buffer_size; u64 buffer")
GetArray = _struct("GetArray", "u32 param, element_size, num_element, pad; u64 buffer")
TileAccess = _struct("TileAccess", "u64 pid; u32 context_id, col, row, addr, size, type")
DrmVersion = _struct("DrmVersion", "u32 major, minor, patch, pad; u64 name_len, name, date_len, date, desc_len, desc")
CloseHandle = _struct("CloseHandle", "u32 handle, pad")
WaitTimeline = _struct("WaitTimeline", "u64 handles, points; s64 timeout_nsec; u32 count_handles, flags, first_signaled, pad; u64 deadline_nsec")


def _iowr(number: int, s: type[ctypes.Structure], direction: int = 3) -> int:
    return direction << 30 | ctypes.sizeof(s) << 16 | ord("d") << 8 | number


# (0x40: DRM_COMMAND_BASE)
CREATE_HWCTX, DESTROY_HWCTX, CONFIG_HWCTX = _iowr(0x40, CreateContext), _iowr(0x41, DestroyContext), _iowr(0x42, ConfigContext)
CREATE_BO, GET_BO_INFO, SYNC_BO = _iowr(0x43, CreateBuffer), _iowr(0x44, BufferInfo), _iowr(0x45, SyncBuffer)
EXEC_CMD, GET_INFO, GET_ARRAY = _iowr(0x46, ExecuteCommand), _iowr(0x47, GetInfo), _iowr(0x4A, GetArray)
VERSION, GEM_CLOSE = _iowr(0x00, DrmVersion), _iowr(0x09, CloseHandle, 1)
SYNCOBJ_DESTROY, SYNCOBJ_TIMELINE_WAIT = _iowr(0xC0, CloseHandle), _iowr(0xCA, WaitTimeline)
QUERY_AIE_METADATA, QUERY_CLOCKS, QUERY_FIRMWARE = 1, 3, 8  # enum amdxdna_drm_get_param
AIE_TILE_READ = 9  # a GET_ARRAY request of xdna-driver's module
CONFIG_CU = 0  # enum amdxdna_drm_config_hwctx_param
WAIT_FOR_SUBMIT = 2
MAP_FIXED, MAP_NORESERVE = 0x10, 0x4000  # (Linux on x86; not in the module mmap)

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def _mmap(at: int, size: int, prot: int, flags: int, fd: int, offset: int) -> int:
    p = _libc.mmap(at, size, prot, flags, fd, offset)
    if p == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), f"mmap of {size} bytes: {os.strerror(ctypes.get_errno())}")
    return p


def nodes() -> list[Path]:
    """The device nodes of the machine's NPUs."""
    return [Path("/dev/accel") / p.name for p in sorted(Path("/sys/class/accel").glob("accel*")) if (p / "device/driver").resolve().name == "amdxdna"]


class Device:
    """One open NPU. ``buffer`` allocates host memory that the array can reach."""

    def __init__(self, node: str | Path | None = None):
        found = nodes()
        if node is None and not found:
            raise FileNotFoundError("no NPU: no device under /sys/class/accel has the driver amdxdna")
        self.node = Path(node) if node is not None else found[0]
        self.fd = os.open(self.node, os.O_RDWR | os.O_CLOEXEC)
        self.sysfs = Path("/sys/class/accel") / self.node.name / "device"
        self._range = self._heap_at = 0
        self._heap: Buffer | None = None
        try:
            # the heap at a multiple of its size, as the firmware maps it
            self._range = _mmap(0, 2 * HEAP, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_NORESERVE, -1, 0)
            self._heap_at = -(-self._range // HEAP) * HEAP
            self._heap = Buffer(self, HEAP, DEVICE_HEAP, self._heap_at)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._heap is not None:
            self._heap.free()
            self._heap = None
        if self._range:
            _libc.munmap(self._range, 2 * HEAP)
            self._range = 0
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def ioctl(self, request: int, arg: ctypes.Structure) -> None:
        while True:
            try:
                fcntl.ioctl(self.fd, request, arg, True)
                return
            except InterruptedError:  # (a signal; its handler runs before the next try)
                continue

    def buffer(self, size: int) -> Buffer:
        """``size`` bytes of host memory, zero at the start."""
        return Buffer(self, size, SHARED)

    def _query(self, param: int, layout: str) -> tuple:
        raw = ctypes.create_string_buffer(struct.calcsize(layout))
        self.ioctl(GET_INFO, GetInfo(param=param, buffer_size=len(raw), buffer=ctypes.addressof(raw)))
        return struct.unpack(layout, raw.raw)

    def array(self) -> tuple[int, int, int]:
        """(columns, rows, rows of cores)."""
        q = self._query(QUERY_AIE_METADATA, "<IHHII" + "5H6x" * 3)
        return q[1], q[2], q[5]

    def clocks(self) -> tuple[int, int]:
        """(MHz of the NPU's own fabric, MHz of the array)."""
        q = self._query(QUERY_CLOCKS, "<16sII16sII")
        return q[1], q[4]

    def reads_registers(self) -> bool:
        """Whether the driver reads tiles' registers (``Context.read_register``): xdna-driver's module does."""
        t = TileAccess(pid=os.getpid(), context_id=0, size=4)  # (no context has this number: nothing is read)
        try:
            self.ioctl(GET_ARRAY, GetArray(param=AIE_TILE_READ, element_size=ctypes.sizeof(t), num_element=1, buffer=ctypes.addressof(t)))
        except OSError as e:
            return e.errno not in (errno.EOPNOTSUPP, errno.EINVAL)
        return True

    def identity(self) -> dict[str, str]:
        """What tells one NPU and its software from another; no name, path or number of this machine."""
        name = ctypes.create_string_buffer(64)
        v = DrmVersion(name_len=63, name=ctypes.addressof(name))
        self.ioctl(VERSION, v)
        read = lambda f: p.read_text().strip() if (p := self.sysfs / f).exists() else "unknown"
        columns, rows, _ = self.array()
        srcversion = Path("/sys/module/amdxdna/srcversion")
        return {"chip": read("vbnv"), "device": read("device"), "revision": read("revision"), "firmware": ".".join(map(str, self._query(QUERY_FIRMWARE, "<4I"))),
                "driver": f"{name.value.decode()} {v.major}.{v.minor}.{v.patch}", "driver_source": srcversion.read_text().strip() if srcversion.exists() else "unknown",
                "kernel": re.sub(r"[^\d.].*", "", os.uname().release), "array": f"{columns} columns, {rows} rows"}


class Buffer:
    """Memory that the array can reach: ``array`` (uint8) is what the host sees, ``address`` where the array has it. The NPU does not look into the
    processor's caches: ``to_device`` before a dispatch reads it, ``from_device`` before the host reads what a dispatch wrote."""

    def __init__(self, device: Device, size: int, kind: int, at: int = 0):
        self.device, self.size, self.kind = device, size, kind
        self._at, self.handle = 0, 0
        c = CreateBuffer(size=size, type=kind)
        device.ioctl(CREATE_BO, c)
        self.handle = c.handle
        try:
            info = BufferInfo(handle=c.handle)
            device.ioctl(GET_BO_INFO, info)
            if kind == DEVICE:  # (a range of the heap, and mapped with it)
                assert device._heap is not None
                where = device._heap_at + info.xdna_addr - device._heap.device_address
            else:
                where = self._at = _mmap(at, size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | (MAP_FIXED if at else 0), device.fd, info.map_offset)
        except BaseException:
            self.free()
            raise
        self.device_address = info.xdna_addr if info.xdna_addr != INVALID else where
        self.address = self.device_address + HOST
        self.array = np.ctypeslib.as_array((ctypes.c_uint8 * size).from_address(where))
        if kind != DEVICE_HEAP:
            self.to_device()

    def _flush(self, size: int | None, offset: int) -> None:
        """Writes the CPU's cache lines back and drops them. The driver does so for either direction, but the kernel's own one then refuses "from the device" for a buffer
        that is not a debug buffer."""
        self.device.ioctl(SYNC_BO, SyncBuffer(handle=self.handle, direction=0, offset=offset, size=self.size - offset if size is None else size))

    def to_device(self, size: int | None = None, offset: int = 0) -> None:
        self._flush(size, offset)

    def from_device(self, size: int | None = None, offset: int = 0) -> None:
        self._flush(size, offset)

    def free(self) -> None:
        """``array`` is no longer valid."""
        if self._at and self.kind != DEVICE_HEAP:
            _libc.munmap(self._at, self.size)
        if self.handle:
            self.device.ioctl(GEM_CLOSE, CloseHandle(handle=self.handle))
        self._at = self.handle = 0


class Context:
    """A context of the driver that owns the whole array, configured by ``pdi``."""

    def __init__(self, device: Device, pdi: bytes, *, instructions: int = 4 << 20):
        """instructions: bytes that the largest transaction needs."""
        self.device = device
        self.handle = self._timeline = self._pending = 0
        self._own: list[Buffer] = []
        columns, _, cores = device.array()
        qos = (ctypes.c_uint32 * 6)()
        c = CreateContext(qos_p=ctypes.addressof(qos), max_opc=2048, num_tiles=columns * cores)
        device.ioctl(CREATE_HWCTX, c)
        self.handle, self._timeline = c.handle, c.syncobj_handle
        try:
            self._pdi = self._buffer(len(pdi), DEVICE)
            self._pdi.array[:] = np.frombuffer(pdi, np.uint8)
            self._pdi.to_device()
            unit = ctypes.create_string_buffer(struct.pack("<H6xIB3x", 1, self._pdi.handle, 0))  # (one compute unit: this configuration)
            device.ioctl(CONFIG_HWCTX, ConfigContext(handle=self.handle, param_type=CONFIG_CU, param_val=ctypes.addressof(unit), param_val_size=16))
            self._instructions, self._command = self._buffer(instructions, DEVICE), self._buffer(4096, COMMAND)
        except BaseException:
            self.close()
            raise

    def _buffer(self, size: int, kind: int) -> Buffer:
        b = Buffer(self.device, size, kind)
        self._own.append(b)
        return b

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._pending:
            self._wait()
        if self.handle:
            self.device.ioctl(DESTROY_HWCTX, DestroyContext(handle=self.handle))
        if self._timeline:
            self.device.ioctl(SYNCOBJ_DESTROY, CloseHandle(handle=self._timeline))
        self.handle = self._timeline = 0
        for b in self._own:
            b.free()
        self._own = []

    def run(self, words: np.ndarray, buffers: Sequence[Buffer]) -> None:
        """Runs a transaction and waits for its end. buffers: all that it uses."""
        self.submit(words, buffers)
        self.wait()

    def submit(self, words: np.ndarray, buffers: Sequence[Buffer]) -> None:
        """Starts a transaction; one at a time. ``wait`` ends it."""
        assert not self._pending, "a transaction runs already"
        self._instructions.array[:words.nbytes].view(np.uint32)[:] = words
        self._instructions.to_device(words.nbytes)
        # an exec buffer: header, mask of compute units, the firmware's opcode 3 (run a transaction), instructions, their number, buffers
        body = struct.pack(f"<IQQI{len(buffers)}Q", 1, 3, self._instructions.device_address, words.size, *[b.device_address for b in buffers])
        w = self._command.array
        w[4:4 + len(body)] = np.frombuffer(body, np.uint8)
        w[:4].view(np.uint32)[0] = 1 | len(body) // 4 << 12 | 3 << 28  # (state NEW, length, opcode ERT_START_CU = 0, type ERT_CU)
        handles = np.array(sorted({self._instructions.handle, *(b.handle for b in buffers)}), np.uint32)
        e = ExecuteCommand(hwctx=self.handle, type=0, cmd_handles=self._command.handle, args=handles.ctypes.data, cmd_count=1, arg_count=len(handles))
        self.device.ioctl(EXEC_CMD, e)
        self._pending = e.seq or -1
        self._sequence = e.seq

    def wait(self) -> None:
        """Waits for the transaction that ``submit`` started. A signal (Ctrl-C) ends the wait, not the transaction; ``close`` waits again."""
        self._wait()
        w = self._command.array[:36].view(np.uint32)
        state = int(w[0]) & 15
        if state == COMPLETED:
            return
        report = None
        text = f"the NPU did not finish a transaction: {STATES.get(state, 'unknown')} (state {state})"
        if state == TIMEOUT:
            text += ", the driver's hang detection stopped it"
            if w[1] == 1 and w[2] == 0:
                names = ("operation", "firmware_pc", "error_type", "exception_type", "exception_pc", "module")
                report = dict(zip(names, map(int, w[3:9]), strict=True))
                text += "; the firmware's report: " + ", ".join(f"{k} {v:#x}" for k, v in report.items())
        raise DispatchError(text, state, report)

    def _wait(self) -> None:
        handle, point = ctypes.c_uint32(self._timeline), ctypes.c_uint64(self._sequence)
        w = WaitTimeline(handles=ctypes.addressof(handle), points=ctypes.addressof(point), timeout_nsec=time.monotonic_ns() + 120 * 10**9, count_handles=1,
                         flags=WAIT_FOR_SUBMIT)
        self.device.ioctl(SYNCOBJ_TIMELINE_WAIT, w)
        self._pending = 0

    def read_register(self, column: int, row: int, offset: int, *, fetches: bool | None = None) -> int:
        """A register or a word of memory of a tile, read by the firmware between or during dispatches. An address that no register answers can halt the
        firmware until the machine restarts, so only accesses that ``tile_map.host_access`` knows to be harmless are made (``fetches``: as there)."""
        verdict, why = host_access(column, row, offset, write=False, by="driver", fetches=fetches)
        if verdict != "ok":
            raise ValueError(f"not tried: {why}")
        t = TileAccess(pid=os.getpid(), context_id=self.handle, col=column, row=row, addr=offset, size=4, type=0)
        a = GetArray(param=AIE_TILE_READ, element_size=ctypes.sizeof(t), num_element=1, buffer=ctypes.addressof(t))
        try:
            self.device.ioctl(GET_ARRAY, a)
        except OSError as e:
            if e.errno in (errno.EOPNOTSUPP, errno.EINVAL):
                raise NotImplementedError("this driver does not read the tiles' registers: it needs the module of https://github.com/amd/xdna-driver") from e
            raise
        return int(t.pid) & 0xFFFFFFFF  # (the value lands in the first word of the request)
