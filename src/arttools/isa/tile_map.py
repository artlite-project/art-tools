"""The address maps of the three kinds of tile (core, memtile, shim), and what an access of the host or of the core does at an address.

    from arttools.isa.tile_map import tile_map, host_access
    tile_map("core").what(0x34300, "bus")                            # "error"; also "memtile", "shim"; paths "bus", "port", "host"
    host_access(0, 2, 0x32004, write=False, by="driver")             # ("ok", "read of column 0, row 2 ...")

The rules are those of the documentation, ``tile/registers.md`` and ``tile/host-access.md``."""

from __future__ import annotations

import dataclasses
import functools

from .data import load

TM, DM = 0x80000, 0x70000
DM_BYTES, PM, PM_BYTES, PM_WINDOW = 0x10000, 0x20000, 0x4000, 0x8000  # (the window: program memory and its error injection, which reads as it)
CORE_REGISTERS = range(0x30000, 0x314C0)
MODULES = {"core": ("CORE_MODULE", "MEMORY_MODULE"), "memtile": ("MEM_TILE_MODULE",), "shim": ("PL_MODULE", "NOC_MODULE")}


@dataclasses.dataclass(frozen=True)
class Register:
    name: str
    offset: int
    bytes: int
    rw: int  # bits a write replaces
    wtc: int  # bits a 1 clears
    wo: int  # bits that read 0
    fields: int  # bits that have a field
    privileged: bool


class TileMap:
    """The address map of one kind of tile, and what an access of an offset does on a path:

    "bus"   ``lda.tm`` / ``st.tm`` (core tile only; offset = core address - 0x80000)
    "port"  a control packet
    "host"  the driver or a transaction (the same map as "port"; ``host_access`` says what an error does there)

    ``what(offset, path, write)``: "register", "memory" (data or program memory), "lock" (a lock request is performed), "line" (no register, but its
    16-byte line has one: reads 0, ignores a write), "error" (SLVERR, packet type 7), "ignored" (a privileged register's write)."""

    def __init__(self, kind: str = "core"):
        self.kind = kind
        self.words: dict[int, Register] = {}  # word offset -> register
        self.windows: list[tuple[int, int, str]] = []  # (first byte, end, name)
        for r in _registers():
            if r["module"] not in MODULES[kind]:
                continue
            name, offset, rw, wtc, wo, fields = r["name"], int(r["offset"], 16), 0, 0, 0, 0
            for f in r["fields"]:
                mask, access = (1 << f["width"]) - 1 << f["lsb"], f.get("access", r.get("access", "rw"))
                fields |= mask
                if access == "wtc":
                    wtc |= mask
                elif access == "wo":
                    wo |= mask
                elif access in ("rw", "mixed"):
                    rw |= mask
            if "kept" in r:
                rw = fields = int(r["kept"], 16)
            size = r.get("bytes", r["width"] // 8)
            reg = Register(name, offset, size, rw, wtc, wo, fields, r.get("privileged", False))
            if "bytes" in r:  # (a range of addresses that one entry stands for)
                self.windows.append((offset, offset + size, name))
            else:
                for a in range(offset, offset + size, 4):
                    self.words[a] = reg
        self.lines = {a >> 4 for a in self.words}

    def register(self, offset: int) -> Register | None:
        return self.words.get(offset & ~3)

    def window(self, offset: int) -> str | None:
        return next((name for lo, hi, name in self.windows if lo <= offset < hi), None)

    def what(self, offset: int, path: str, write: bool = False) -> str:
        assert path in ("bus", "port", "host")
        core = self.kind == "core"
        if path == "bus":
            assert core, "only a core has a processor bus"
            if offset < 0 or offset & 3 or offset >= TM or offset < DM_BYTES or PM <= offset < PM + PM_WINDOW or offset in CORE_REGISTERS:
                return "error"
        offset &= ~3  # (the port ignores the low two bits)
        window, reg = self.window(offset), self.register(offset)
        if path == "bus" and window == "LOCK_REQUEST":
            return "error"
        if core and PM + PM_BYTES <= offset < PM + PM_WINDOW:
            return "memory"  # (reads program memory; a write there has not been tried)
        if window == "LOCK_REQUEST":
            return "error" if write else "lock"
        if window:
            return "memory"
        if reg is not None:
            return "ignored" if write and reg.privileged else "register"
        return "line" if offset >> 4 in self.lines else "error"

    def region(self, offset: int) -> str:
        """A name of what is at a tile offset."""
        if offset < 0 or offset >= (TM if self.kind == "core" else 1 << 20):
            return "outside the tile's map"
        if self.kind == "core" and offset in CORE_REGISTERS:
            return "the core's register file"
        window, reg = self.window(offset), self.register(offset)
        names = {"DATAMEMORY": "data memory", "PROGRAM_MEMORY": "program memory", "LOCK_REQUEST": "LOCK_REQUEST"}
        return names[window] if window else reg.name if reg else "no register"


@functools.lru_cache(None)
def _registers() -> list[dict]:
    return load("tile_registers")


@functools.lru_cache(None)
def tile_map(kind: str) -> TileMap:
    return TileMap(kind)


# --- the host: transactions and the driver's register accesses ------------------------------------------------------------

VERDICTS = {"ok": "has the documented effect", "lost": "does nothing; at most an error event of the tile shows it",
            "waits": "a wait of the transaction never ends: the dispatch is lost to the driver's hang detection",
            "aborts": "the firmware's task gets an exception: the dispatch is lost, the driver recovers",
            "wedges": "the NPU's firmware halts: only a reboot helps", "unknown": "never tried, or not checked"}
BUS_FAULT, LOAD_ERROR = 0xC, 0xD  # the firmware's error type; Xtensa's exception cause LoadStorePIFDataErrorCause
ERROR_COLUMNS = range(4)  # a read's bus error reaches the firmware from these columns only; from 4 to 7 it gets a 0
COLUMNS, ROWS = 8, 6
WINDOWS_OF_FIRMWARE = {0x7: "transaction", 0xD: "driver"}  # bits 31:28 of the firmware's address of the array: a context's task, the management task
AXI_MM_SLAVE_ERROR = {"core": (58, 0x34204, 26), "memtile": (138, 0x94210, 10), "shim": (64, 0x34208, 0)}  # the event that a bad host access sets: number, status word, bit
SHIM_BDS = range(0x1D000, 0x1D200)
TOKEN_ROUTE, TOKEN_ROUTE_VALUE, TOKEN_PORT, TOKEN_CONTROLLER = 0x3F200, 0xF1F0135, 0x3F100, 15
QUEUES = {"shim": {0x1D204 + 8 * k: (k // 2, k % 2) for k in range(4)}, "memtile": {0xA0604 + 0x30 * d + 8 * c: (d, c) for d in range(2) for c in range(6)}}  # (direction 0 S2MM, 1 MM2S; channel)
CORE_CONTROL = 0x32000


def kind_of(row: int) -> str:
    return "shim" if row == 0 else "memtile" if row == 1 else "core" if row < ROWS else "none"


def split(address: int) -> tuple[int, int, int]:
    """(column, row, offset) of an array address, without the firmware's window (bits 31:28)."""
    address &= 0x0FFFFFFF
    return address >> 25, address >> 20 & 31, address & 0xFFFFF


def host_access(column: int, row: int, offset: int, *, write: bool, by: str = "transaction", fetches: bool | None = None) -> tuple[str, str]:
    """(verdict, sentence) of one access of the host. by: "transaction" (also the read in a maskwrite, a poll and an address patch), or "driver"
    (AIE_TILE_READ / AIE_TILE_WRITE). fetches: whether the tile's core fetches from the 8 KB program memory bank of ``offset`` meanwhile
    (None: not known; then only a read is reported). Before a read by the driver: go on only if the verdict is "ok".

    The firmware makes the access. A tile answers it with a bus error if no register is there, or if it meets a fetch of its program memory bank; a
    row above 5 answers so too. A write waits for no answer. A read's error is an exception of the firmware's processor: a context's task is lost
    with its dispatch, but the driver's accesses run in the management task, and then the firmware halts. In columns 4 to 7 no error arrives and the
    read returns 0 (the driver's reads: columns 0, 1 and 5 were tried). Columns are the array's: xdna-driver gives every context all 8."""
    assert by in ("transaction", "driver")
    kind = kind_of(row)
    if not 0 <= column < COLUMNS:
        return "unknown", f"{'write to' if write else 'read of'} column {column}: outside of the array, may hit something else"
    if kind == "none":
        what, name, sign = "error", "no tile", "nothing shows it"
    else:
        what, name = tile_map(kind).what(offset, "host", write), tile_map(kind).region(offset)
        number, status, bit = AXI_MM_SLAVE_ERROR[kind]
        sign = f"only the tile's event {number} (AXI_MM_SLAVE_ERROR, {status:#x} bit {bit}) shows it"
    where = f"column {column}, row {row} ({kind if kind != 'none' else 'there is none'}), offset {offset:#07x} ({name})"
    program = kind == "core" and PM <= offset < PM + PM_WINDOW
    if write:
        if what == "error":
            return "lost", f"write to {where}: nothing is written, {sign}"
        if program and fetches:
            return "lost", f"write to {where}: it meets the core's fetches of this bank and is lost, only the tile's events 55 (PM_REG_ACCESS_FAILURE) and 58 show it"
        if what == "line":
            return "lost", f"write to {where}: an unused word of a line that has registers, nothing is written and nothing shows it"
        return ("lost", f"write to {where}: the register is privileged and ignores it, nothing shows it") if what == "ignored" else ("ok", f"write to {where}")
    if what != "error" and not (program and fetches is not False):
        return "ok", f"read of {where}"
    why = "no register answers, the tile returns a bus error" if what == "error" else "the read is answered with a bus error when it meets an instruction fetch of its bank"
    may = "" if what == "error" or fetches else "if the core runs from this bank: "
    if column not in ERROR_COLUMNS:
        return "lost", f"read of {where}: {may}{why}, which does not reach the firmware from columns 4 to 7: the read returns 0, {sign}"
    if by == "driver":
        return "wedges", f"read of {where}: {may}{why}; the firmware's management task gets an exception and the firmware halts until a reboot"
    return "aborts", (f"read of {where}: {may}{why}; the context's task gets an exception (error type {BUS_FAULT:#x}, exception {LOAD_ERROR:#x}) and "
                      f"the dispatch ends in the driver's hang detection")
