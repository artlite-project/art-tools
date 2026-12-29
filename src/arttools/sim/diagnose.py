"""What a program, a transaction or a dispatch does wrong around the core.

    from arttools.sim.diagnose import diagnose, diagnose_transaction, explain_firmware
    core, tile = diagnose(program, dm, column=0, row=2, bus=True)
    for f in tile.findings: print(f)                          # cycle, program address, a sentence
    for op, verdict, text in diagnose_transaction(words): ... # an insts.bin or Txn.words(): bad addresses and values that hang or wedge
    explain_firmware(open("dmesg.txt").read())                # what the kernel's log says about a lost dispatch or a halted firmware"""

from __future__ import annotations

import re
import struct
from typing import TYPE_CHECKING

import numpy as np

from ..isa import transactions as txn
from ..isa.tile_map import (
    BUS_FAULT,
    COLUMNS,
    CORE_CONTROL,
    DM_BYTES,
    PM,
    PM_WINDOW,
    QUEUES,
    SHIM_BDS,
    TOKEN_CONTROLLER,
    TOKEN_PORT,
    TOKEN_ROUTE,
    TOKEN_ROUTE_VALUE,
    WINDOWS_OF_FIRMWARE,
    host_access,
    kind_of,
    split,
    tile_map,
)
from . import linked
from .locks import Locks, LockUnit
from .pipeline import Core
from .tile import Tile

if TYPE_CHECKING:
    from collections.abc import Callable


def diagnose_transaction(words: np.ndarray, *, fetches: bool | None = None) -> list[tuple[int, str, str]]:
    """(operation index, verdict, sentence) of the operations of a transaction (``insts.bin``, ``Txn.words()``) that do not do what they
    say. The index is the one that the driver's report calls TXN OP ID. Covered:

    - addresses without a register, privileged registers, program memory of a core that runs (the core is followed through the transaction's own writes
      of its control register; fetches: as in ``host_access``, for a core whose state the transaction does not show), for writes, block writes, masked
      writes, polls, address patches (they read the register too) and scratchpad updates;
    - polls of a word that always reads 0, or for a value outside their mask;
    - AxQoS 1 and 15 in shim BDs;
    - lost task-complete tokens: the shim's token route or port overwritten, a token pushed on a channel without a token controller, a sync on a
      channel that got no push with a token.

    Not covered: whether the right BD is pushed, queue overflows (``transactions.verify``), the order of locks. Other operations are named as "unknown"."""
    out: list[tuple[int, str, str]] = []
    running: dict[tuple[int, int], bool] = {}  # (column, row) -> what the transaction last wrote to the core's enable bit
    controlled, pushed = set(), set()  # (column, row, direction, channel) with a token controller; with a token pushed

    def fetching(column: int, row: int) -> bool | None:
        return fetches if fetches is not None else False if running.get((column, row)) is False else None

    def write(i: int, address: int, value: int, mask: int = 0xFFFFFFFF) -> None:
        column, row, offset = split(address)
        kind, reach = kind_of(row), fetching(column, row)
        verdict, text = host_access(column, row, offset, write=True, fetches=reach)
        if verdict == "ok" and kind == "core" and PM <= offset < PM + PM_WINDOW and running.get((column, row)) and reach is None:
            verdict, text = "lost", f"if the core runs from this bank: {host_access(column, row, offset, write=True, fetches=True)[1]}"
        if verdict != "ok":
            out.append((i, verdict, text))
        elif kind == "core" and offset == CORE_CONTROL and mask & 3:
            running[column, row] = value & 3 == 1
        elif kind == "shim" and offset in SHIM_BDS and offset % 32 == 20 and (qos := value >> 20 & 15):
            out.append((i, "wedges" if qos in (1, 15) else "unknown", f"shim BD {(offset - SHIM_BDS.start) // 32} of column {column} has AxQoS {qos}: "
                        + ("this class hangs the NPU until a reboot" if qos in (1, 15) else "8 changes nothing, the others were never tried")))
        elif kind == "shim" and offset == TOKEN_ROUTE and (TOKEN_ROUTE_VALUE & ~mask | value & mask) != TOKEN_ROUTE_VALUE:
            out.append((i, "waits", f"column {column}'s shim loses the route of its task-complete tokens (slot 0 of the TileControl slave): later syncs on it never end"))
        elif kind == "shim" and offset == TOKEN_PORT and not (0xC0000000 & ~mask | value & mask) >> 31:
            out.append((i, "waits", f"column {column}'s shim switches off its TileControl slave port: its task-complete tokens have no way out (by the register map, not tried)"))
        elif kind in QUEUES and offset + 4 in QUEUES[kind] and mask >> 8 & 0xFF:
            channel = (column, row, *QUEUES[kind][offset + 4])
            controller = value >> 8 & 0xFF
            (controlled.add if controller else controlled.discard)(channel)
            if kind == "shim" and controller and controller != TOKEN_CONTROLLER:
                out.append((i, "waits", f"column {column}'s shim DMA channel at {offset:#x} gets token controller {controller} instead of {TOKEN_CONTROLLER}: its tokens reach nobody"))
        elif kind in QUEUES and offset in QUEUES[kind] and value >> 31:
            channel = (column, row, *QUEUES[kind][offset])
            pushed.add(channel)
            if channel not in controlled:
                out.append((i, "waits", (f"a push with a token on {'S2MM' if channel[2] == 0 else 'MM2S'} {channel[3]} of column {column}, row {row}, whose token controller this "
                                        "transaction did not write: unless an earlier one did, the token is lost and its sync never ends")))

    def read(i: int, address: int, what: str = "") -> bool:
        """Whether the read is answered with the register's value."""
        column, row, offset = split(address)
        verdict, text = host_access(column, row, offset, write=False, fetches=fetching(column, row))
        if verdict != "ok":
            out.append((i, verdict, what + text))
        return verdict == "ok"
    body = np.asarray(words, np.uint32)[4:]
    for i, ((name, f), (at, op)) in enumerate(zip(txn.decode(words), txn.op_offsets(body), strict=True)):
        if name == "maskwrite32":
            if read(i, f["addr"]):
                write(i, f["addr"], f["value"], f["mask"])
        elif name == "maskpoll32" or op == 7:  # (7: aie-rt's MASKPOLL_BUSY, the same words)
            address, value, mask = (f["addr"], f["value"], f["mask"]) if f else (int(body[at + k]) for k in (2, 4, 5))
            column, row, offset = split(address)
            verdict, text = host_access(column, row, offset, write=False, fetches=fetching(column, row))
            line = kind_of(row) != "none" and column < COLUMNS and tile_map(kind_of(row)).what(offset, "host") == "line"
            if value & ~mask & 0xFFFFFFFF:
                out.append((i, "waits", f"a poll for {value:#x} under the mask {mask:#x} never ends: the value has bits outside of the mask"))
            elif value & mask and (line or verdict == "lost"):
                out.append((i, "waits", f"a poll for {value:#x} of a word that reads 0 never ends: {text}"))
            elif verdict != "ok":
                out.append((i, verdict, text))
        elif name == "write32":
            write(i, f["addr"], f["value"])
        elif name == "blockwrite":
            for k, value in enumerate(f["data"]):
                write(i, f["addr"] + 4 * k, value)
        elif name in ("patch", "update_from_scratchpad"):
            read(i, f["addr"], f"{name}: ")
        elif name == "sync":
            for c in range(f["col"], f["col"] + max(1, f["ncol"])):
                for r in range(f["row"], f["row"] + max(1, f["nrow"])):
                    if (c, r, f["direction"], f["channel"]) not in pushed:
                        out.append((i, "waits", (f"a sync on {'S2MM' if f['direction'] == 0 else 'MM2S'} {f['channel']} of column {c}, row {r}, on which this transaction pushed no task "
                                                "with a token: it ends only if the array or an earlier transaction did")))
        elif name not in ("noop", "load_pdi", "create_scratchpad"):
            out.append((i, "unknown", f"operation {name} is not checked"))
    return out


def explain_firmware(text: str) -> list[str]:
    """What the kernel's log says about a bus error: the firmware's own lines (debugfs ``fw_log_level``, ``fw_log_dump_to_dmesg``; they have the
    address), the driver's report of a lost dispatch (it has the operation), and a firmware that has halted."""
    out = []
    for m in re.finditer(r"FW_Error_Internal_Addtl_Handler Module: (\d+), Type: (\d+), Arg: (0x[0-9a-fA-F]+)", text):
        kind, address = int(m[2]), int(m[3], 16)
        by = WINDOWS_OF_FIRMWARE.get(address >> 28)
        if kind != BUS_FAULT or by is None:
            out.append(f"the firmware stopped with error type {kind}, argument {address:#x}: not a bus error of the array")
            continue
        column, row, offset = split(address)
        out.append(host_access(column, row, offset, write=False, by=by, fetches=True)[1])
    for m in re.finditer(r"TXN OP ID: (0x[0-9a-fA-F]+)[\s\S]*?Fatal error type: (0x[0-9a-fA-F]+)[\s\S]*?exception type: (0x[0-9a-fA-F]+)", text):
        if int(m[2], 16) == BUS_FAULT:
            out.append(f"operation {int(m[1], 16)} of the transaction read an address that answered with a bus error (exception {m[3]}): see diagnose_transaction")
    if re.search(r"AIE reg(?:ister)? read failed, ret -62", text) and "smu cmd 4 failed, 0xff" in text:
        out.append("a register read of the driver got no answer (ret -62) and the SMU refuses to switch the NPU off (smu cmd 4 failed, 0xff): the firmware has halted, the NPU needs a reboot"
                   + ("" if out else "; the address is only in the firmware's own log, which was not on"))
    elif "smu cmd 4 failed, 0xff" in text:
        out.append("the SMU refuses to switch the NPU off (smu cmd 4 failed, 0xff): its firmware does not sleep (halted, or it refused to suspend), the NPU needs a reboot")
    return out


def diagnose(program: bytes, dm: np.ndarray | None = None, *, column: int = 0, row: int = 2, bus: bool = False,
             locks: dict[int, int] | None = None, limit: int = 1 << 20, until: int | None = None) -> tuple[Core, Tile]:
    """Runs a program from address 0 on a fresh core of one tile, its streams connected to its own control port, until ``done``, the bundle at
    ``until``, a wait that does not end, or ``limit`` cycles. ``tile.findings`` is the list; ``core.dm[0, :0x10000]`` the data memory.
    locks: lock id as the core names it (0..15 south, 16..31 west, 32..47 north, 48..63 own) -> value at the start. No DMA and no neighbour runs:
    give the locks that they release the values that their releases add up to. After a wait that never ends (``tile.ended`` False) the findings stop
    there, but ``core``'s registers and memory are those of a run that went on."""
    data = np.zeros((1, DM_BYTES), np.uint8)
    if dm is not None:
        data[0, :len(dm)] = dm
    locks = locks or {}
    tile = Tile(column, row, bus=bus, locks={k - 48: v for k, v in locks.items() if k >= 48})
    start = list(tile.locks)
    core = Core(program, data, model=tile)
    core.links = {"ms": tile.port, "ss": tile.port}
    core.head = np.zeros(1, np.uint32), np.zeros(1, np.uint32)
    sides = [[0] * 16 if tile.neighbours[s] else [None] * 16 for s in ("south", "west", "north")]
    values = [v for side in [*sides, start] for v in side]
    for k, v in locks.items():
        if k < 48 and values[k] is not None:
            values[k] = v

    def issue_times() -> tuple[LockUnit, list[int]]:  # (the lock instructions, resolved as pipeline.py does: apart from the run)
        unit = LockUnit(Locks(list(values)))
        return unit, core.issue_times(0, unit, limit=2 * int(core.clock[0]) + 1000)  # (nobody else runs: a wait ends at once or never)

    ended = None
    try:
        ended = _run(core, limit, until, lambda: bool(core.requests[0]) and len(issue_times()[1]) < core.issued)
    except NotImplementedError as e:
        tile.report(f"not simulated: {e}")
    except (AssertionError, KeyError, ValueError) as e:
        tile.report(f"the simulation stops: {e}")
    cycle = int(core.clock[0])
    tile.ended = bool(ended)
    if ended is False and not tile.stuck:
        flights = core.due or {}
        if flights:
            link, waiting = next(iter(flights.items()))
            pc = tile.issued.get(waiting[0].t, (None, 0))[0]
            what = {"ss": "a stream read for which no word comes", "ms": "a stream write that the port never takes",
                    "scd": "a cascade receive without a sender", "mcd": "a cascade send that nobody takes"}[link]
            tile.report(f"the core waits for ever at {what}", cycle=cycle, pc=pc)
        else:
            tile.report(f"no end after {limit} cycles", cycle=cycle, pc=None)
    tile.finish(cycle)
    if core.requests[0]:
        unit, times = issue_times()
        if len(times) < core.issued:
            b = len(times) - 4  # (the fourth bundle after a lock instruction is the one that waits)
            at = sorted(tile.issued)[b] if 0 <= b < len(tile.issued) else None
            request = core.requests[0].get(at)
            name = f"{'acq' if request[0] else 'rel'} of lock {request[1]}" if request else "a lock instruction"
            pc, reached = tile.issued.get(at, (None, 0))
            # the run went on behind the wait, the NPU does not: only what came before it counts (the port is some cycles late with its packets)
            tile.findings = [f for f in tile.findings if f.pc is not None and f.cycle <= reached + (64 if f.text.startswith("control packet") and "fetching" not in f.text else 0)]
            tile.ended = False
            tile.report(f"the core waits for ever at {name}. If the DMA, a neighbour or the host gives this lock: --lock, locks= (its value with their releases)",
                        cycle=times[-1] if times else 0, pc=pc)
        elif lost := [f for f in tile.findings if "the core was fetching from the same" in f.text]:
            for f in lost:
                f.text += "; the waits at the program's locks are not in these fetch cycles: a core that waits does not fetch, and the packet is then written"
        for k in sorted(unit.locks.broken):  # ty: ignore[invalid-argument-type]
            tile.report(f"a release takes lock {k} out of 0..63: the lock is dead until its bit in Locks_Overflow or Locks_Underflow is cleared",
                        cycle=cycle, pc=None)
    return core, tile


def _run(core: Core, limit: int, until: int | None, waits: Callable[[], bool]) -> bool:
    """``linked.run`` for one core, one that also stops at ``until``, at a bus that does not answer or when ``waits`` (asked after 1K, 2K, 4K, ...
    cycles) finds a lock instruction that never goes on. -> whether the program ended."""
    now = moved = 0
    look = 1024
    tile = core.model
    assert tile is not None
    over = lambda: core.halt is not None and core.time > core.halt
    while not over() and now < limit:
        if now >= look:
            if waits():
                break
            look *= 2
        if tile.stuck or (until is not None and core.seq.pc == until and not core.seq.jumps):
            break
        if linked.serve(core, now):
            now += linked.go(core)
            moved = now
        else:
            core.waited += 1
            now += 1
            if now - moved > 10000:  # (longer than the port is ever busy)
                return False
    ended = over() or (until is not None and core.seq.pc == until)
    if ended:
        core.drain()
    return ended


def load_elf(elf: bytes) -> tuple[bytes, np.ndarray]:
    """The program memory and the 64 KB of data memory that a core's ELF (elfs_main_core_C_R/ of a design's build) loads."""
    start, size, count = struct.unpack_from("<I", elf, 28) + struct.unpack_from("<HH", elf, 42)
    pm, dm = np.zeros(1 << 14, np.uint8), np.zeros(1 << 16, np.uint8)
    end = 0
    for i in range(count):
        kind, offset, address, _, stored, _, _, _ = struct.unpack_from("<8I", elf, start + i * size)
        if kind == 1 and stored:  # (PT_LOAD)
            part = np.frombuffer(elf, np.uint8, stored, offset)
            if address < 1 << 14:
                pm[address:address + stored] = part
                end = max(end, address + stored)
            elif 0x70000 <= address < 0x80000:
                dm[address - 0x70000:][:stored] = part
            else:
                raise ValueError(f"a segment at 0x{address:x}: neither program memory nor the core's own data memory")
    return pm[:end + 15 & ~15].tobytes(), dm
