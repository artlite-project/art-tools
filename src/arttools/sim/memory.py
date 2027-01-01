"""Plain vector loads and stores of the lda, ldb and st slots: 128 bits (into or out of the low half of a w register), 256 bits
(w registers) and 512 bits (x, bm and FIFO registers).

An access of N bytes ignores the low log2(N) bits of its address. A 128-bit load zeroes the upper half of its w register, a
128-bit store writes its lower half. Addressing is in ``addressing.py``."""

from __future__ import annotations

import re

import numpy as np

from .. import isa
from ..isa.state import MEM, get, put, window
from . import addressing, fifo
from .machine import Ins, Machine, op, setup
from .moves import _dimensions
from .moves import addresses as _scalar_addresses

PLAIN = r"(VLDA|VLDB|VST)(_128)?(_2D|_3D)?(_128)?(_(dmv|dmw|dmx)_(lda|ldb|sts)(_(w|x|bm|fifohl))?)?(_(idx|idx_imm|pstm_nrm|pstm_nrm_imm|spill))?"
NAMES = [n for n in isa.INS if re.fullmatch(PLAIN, n)]
LOADS = [n for n in NAMES if not n.startswith("VST")]
STORES = [n for n in NAMES if n.startswith("VST")]


def size_of(name: str) -> int:
    """The bytes of a plain access."""
    if "_128" in name:
        return 16
    return 32 if re.search(r"_dmw_", name) else 64


def address(m: Machine, i: Ins, size: int) -> np.ndarray:
    """The access address, the low bits that the size ignores cleared."""
    if i.name.endswith("_spill"):
        a = m.sp + i.imm
    elif i.name.endswith("_idx"):
        a = addressing.pointer(m, i.ptr) + m.get(i.dj).astype(np.int32).astype(np.int64)
    elif i.name.endswith("_idx_imm"):
        a = addressing.pointer(m, i.ptr) + i.imm
    else:
        a = addressing.pointer(m, i.ptr)
    m.raw = a & addressing.MASK  # (pipeline.py: a store that meets a part-word store uses all of it)
    return m.raw & -size


def advance(m: Machine, i: Ins) -> None:
    """The pointer (and counter) update of the post-modify, 2D and 3D forms."""
    if "_2D" in i.name:
        addressing.advance_2d(m, i.ptr, i.mod)
    elif "_3D" in i.name:
        addressing.advance_3d(m, i.ptr, i.mod)
    elif i.name.endswith("_pstm_nrm"):
        addressing.advance_1d(m, i.ptr, i.mod)
    elif i.name.endswith("_pstm_nrm_imm"):
        addressing.advance_1d(m, i.ptr, i.imm)


@op(*LOADS)
def vload(m, i):
    size = size_of(i.name)
    data = m.load(address(m, i, size), size)
    advance(m, i)
    if size == 16:
        data = np.concatenate([data, np.zeros_like(data)], axis=1)
    m[i.dst] = data


@op(*STORES)
def vstore(m, i):
    size = size_of(i.name)
    a = address(m, i, size)
    data = m.get(i.src)[:, :size]
    advance(m, i)
    m.store(a, data)


@setup(*NAMES)
def unaligned(case, s: np.ndarray, rng: np.random.Generator) -> None:
    """Addresses at every byte offset (3 tests of 4), index registers over their whole range with the sum kept in the window,
    counters around their sizes."""
    _scalar_addresses(case, s, rng)


# --- parallel lookups -----------------------------------------------------------------------------------------------------

LOOKUPS = [n for n in isa.INS if re.fullmatch(r"VLDB_4x(16|32|64)_(lo|hi)", n)]


def lookup_start(address: np.ndarray, lane: np.ndarray | np.int64, width: int) -> np.ndarray:
    """The byte address of the 8 bytes a lane of ``vldb.4x<width>`` reads: the address's 64-byte line, its upper half for the
    odd lanes, and element ``index`` of that half, the index being the address bits from bit 2, 3 or 4 up to bit 5."""
    a = address & addressing.MASK
    drop = {16: 2, 32: 3, 64: 4}[width]
    return (a & -64) + 32 * (lane & 1) + ((a & 63) >> drop) * (width // 8)


@op(*LOOKUPS)
def lookup(m, i):
    width = int(i.name.split("x")[1].split("_")[0])
    first = 4 if i.name.endswith("_hi") else 0
    lanes = m.get(i.src, np.uint32).astype(np.int64)[:, first:first + 4]
    out = np.zeros((m.n, 4, 8), np.uint8)
    for k in range(4):
        start = lookup_start(lanes[:, k], np.int64(first + k), width)
        line = m.load(lanes[:, k] & addressing.MASK & -64, 64)
        at = (start & 63)[:, None] + np.arange(8)
        out[:, k] = np.where(at < 32 * ((first + k) % 2) + 32, np.take_along_axis(line, np.minimum(at, 63), 1), 0)
    m[i.dst] = out.reshape(m.n, 32)


@setup(*LOOKUPS)
def lanes_in_window(case, s: np.ndarray, rng: np.random.Generator) -> None:
    """Lane addresses anywhere in the memory window, with random bits above the pointer's 20."""
    n = len(s)
    a = window(np.arange(n))[:, None] + rng.integers(0, MEM - 64, (n, 8))
    a = a | np.where(rng.random((n, 8)) < 0.5, rng.integers(0, 1 << 12, (n, 8)), 0) << 20
    put(s, case.ops["src"], a.astype(np.uint32))


# --- FIFO loads (fifo.py) ---------------------------------------------------------------------------------------------------

POPS = [n for n in isa.INS if re.fullmatch(r"VLD[AB]_POP_\d+_(normal_pop|fifo_1d_pop|2D|3D)", n)]
FILLS = ["VLDA_FILL_512", "VLDB_FILL_512"]


def _line(m: Machine, ptr: np.ndarray, reg: np.ndarray, size: int = 0) -> np.ndarray:
    """The line a load reads (nothing is read for a load that is not taken)."""
    m.used = fifo.taken(reg, size)
    return m.load(np.where(m.used, fifo.line_address(ptr, reg), m.base), fifo.LINE)


@op(*FILLS)
def fifo_fill(m, i):
    ptr, reg = addressing.pointer(m, i.ptr), m.get(i.pos)
    new, count = fifo.fill(m.get(i.fifo_reg), reg, ptr if m.own is None else m.own, _line(m, ptr, reg))
    m[i.fifo_reg] = new
    m[i.pos] = count


def _write_popped(m: Machine, dst: str, data: np.ndarray, width: int) -> None:
    """The popped bytes into x, ex (x and e), qx (x and q) or qex (all three)."""
    x, e, q = fifo.unpack(data, width)
    digits = re.search(r"\d+$", dst)
    assert digits, dst
    k = digits[0]
    m[f"x{k}"] = x
    if e is not None:
        m[f"el{k}"] = e[:, :4]
        m[f"eh{k}"] = e[:, 4:]
    if q is not None:
        m[f"q{k}"] = q


def _fifo_step(m: Machine, i: Ins, size: int) -> bool:
    """The pointer past ``size`` bytes (a flush: 0) and the modifier; True if a pop's form empties the FIFO."""
    if i.name.endswith("_2D"):
        addressing.advance_2d(m, i.ptr, i.mod)
    elif i.name.endswith("_3D"):
        addressing.advance_3d(m, i.ptr, i.mod)
    elif i.name.endswith(("_1d_pop", "_1d_flush")):
        addressing.advance_1d(m, i.ptr, i.mod)
    addressing.advance_1d(m, i.ptr, size)
    return not i.name.endswith("_normal_pop")


@op(*POPS)
def fifo_pop(m, i):
    width = int(i.name.split("_")[2])
    ptr, reg = addressing.pointer(m, i.ptr), m.get(i.pos)
    data, new, count, under = fifo.pop(m.get(i.fifo_reg), reg, ptr if m.own is None else m.own, _line(m, ptr, reg, width // 8), width // 8)
    flush = _fifo_step(m, i, width // 8)
    _write_popped(m, i.dst, data, width)
    m[i.fifo_reg] = new
    m[i.pos] = np.zeros_like(count) if flush else count
    m.sticky("srFifo_uf", under)


PUSHES = [f"VST_PUSH_{w}" for w in (512, 544, 576)]
FLUSHES = [n for n in isa.INS if re.fullmatch(r"VST_FLUSH_512_(normal_flush|fifo_1d_flush|2D|3D)", n)]


def _write_line(m: Machine, pointer: np.ndarray, reg: np.ndarray, data: np.ndarray, mask: np.ndarray) -> None:
    """A FIFO store: the masked bytes of one line. An empty mask writes nothing but uses the line's banks all the same: only
    ``pipeline.py`` (``m.timed``) looks at that, a full-state test keeps such an address away from its memory window."""
    m.raw = (np.asarray(pointer, np.int64) + np.asarray(reg).astype(np.int64)) & addressing.MASK
    m.store(np.where(mask.any(axis=1) | getattr(m, "timed", False), fifo.line_address(pointer, reg), m.base), data, mask)


@op(*PUSHES)
def fifo_push(m, i):
    width = int(i.name.split("_")[2])
    digits = re.search(r"\d+$", i.src)
    assert digits, i.src
    k = digits[0]
    e = np.concatenate([m.get(f"el{k}", "u1"), m.get(f"eh{k}", "u1")], axis=1) if width > 512 else None
    ptr, reg = addressing.pointer(m, i.ptr), m.get(i.avail)
    new, line, mask, after, over = fifo.push(m.get(i.fifo_reg), reg, ptr, fifo.pack(m.get(f"x{k}"), e, width))
    _write_line(m, ptr, reg, line, mask)
    addressing.advance_1d(m, i.ptr, width // 8)
    m[i.fifo_reg] = new
    m[i.avail] = after
    m["srFifo_of"] = over.astype(np.uint32)


@op(*FLUSHES)
def fifo_flush(m, i):
    ptr, reg = addressing.pointer(m, i.ptr), m.get(i.avail)
    new, line, mask, after, over = fifo.flush(m.get(i.fifo_reg), reg)
    _write_line(m, ptr, reg, line, mask)
    if not i.name.endswith("_normal_flush"):
        _fifo_step(m, i, 0)
        after = np.zeros_like(after)
    m[i.fifo_reg] = new
    m[i.avail] = after
    m["srFifo_of"] = over.astype(np.uint32)


@setup(*PUSHES, *FLUSHES)
def store_streams(case, s: np.ndarray, rng: np.random.Generator) -> None:
    """Position registers around every limit and from the whole 32 bits; ``pointer + register`` stays in the window at every
    byte offset."""
    n = len(s)
    ptr = case.ops["ptr"]
    edge = np.array([1, 2, 3, 4, 5, -1, -3, -4, -5, -59, -60, -63, -64, -65, -67, -68, -71, -72, -127, -128, -129, -183, -184, -187, -188,
                     -191, -192, -193, -255, -256, -257, 64, 128, 192, 255, 256, 320, 321, 508, 509, 511, 512, 513], np.int64)
    kind = rng.integers(0, 8, n)
    pos = np.choose(kind % 4, [np.zeros(n, np.int64), edge[rng.integers(0, len(edge), n)], -rng.integers(1, 200, n), rng.integers(-512, 512, n)])
    pos = pos + np.where(kind >= 6, rng.integers(-(1 << 21), 1 << 21, n) << 10, 0)
    pos = np.where(kind % 4 == 0, 0, pos)
    put(s, case.ops["avail"], pos.astype(np.uint32))
    off = np.where(rng.random(n) < 0.2, 0, rng.integers(0, 64, n))
    put(s, ptr, ((get(s, ptr).astype(np.int64) + off - pos) & 0xFFFFF).astype(np.uint32))
    _dimensions(case, s, rng)


@setup(*POPS, *FILLS)
def streams(case, s: np.ndarray, rng: np.random.Generator) -> None:
    """Pointers at every byte offset, positions from the whole 32 bits with most near the limits."""
    n = len(s)
    ptr = case.ops["ptr"]
    put(s, ptr, get(s, ptr) + np.where(rng.random(n) < 0.2, 0, rng.integers(0, 64, n)).astype(np.uint32))
    kind = rng.integers(0, 6, n)
    edge = np.array([0, 1, 2, 3, 4, 7, 8, 9, 63, 64, 65, 67, 68, 71, 72, 79, 80, 87, 88, 127, 128, 129, 191, 192, 193, 254, 255], np.int64)
    pos = np.choose(kind % 3, [np.zeros(n, np.int64), edge[rng.integers(0, len(edge), n)], rng.integers(0, 256, n)])
    pos = pos | np.where(kind >= 3, rng.integers(0, 1 << 24, n) << 8, 0)
    put(s, case.ops["pos"], pos.astype(np.uint32))
    put(s, ptr, ((get(s, ptr).astype(np.int64) - (pos & 0xFFF00)) & 0xFFFFF).astype(np.uint32))  # (the line stays in the window)
    _dimensions(case, s, rng)


@op("VLDB_FILLX_512")
def fifo_fillx(m, i):
    ptr, conf = addressing.pointer(m, i.ptr), m.get(i.conf_e7)  # (r30 is read twice: its mask in cycle 1, the step in cycle 7)
    cont = fifo.continues(ptr, m.get(i.conf_e1), popping=False)
    line = m.load(fifo.fillx_address(ptr, cont), fifo.LINE)
    new, side, count = fifo.fillx(m.get(i.fifo_reg), m.get("lfe"), pointer=ptr, line=line, conf=conf, cont=cont)
    m[i.fifo_reg] = new
    m["lfe"] = side
    m[i.pos] = count


@op("VLDB_POPX_512")
def fifo_popx(m, i):
    ptr, conf = addressing.pointer(m, i.ptr), m.get(i.conf_e7)
    cont = fifo.continues(ptr, m.get(i.conf_e1), popping=True)
    line = m.load(fifo.fillx_address(ptr, cont), fifo.LINE)
    x, new, side, count = fifo.popx(m.get(i.fifo_reg), m.get("lfe"), pointer=ptr, line=line, conf=conf, cont=cont)
    addressing.advance_1d(m, i.ptr, fifo.LINE)
    m[i.dst] = x
    m[i.fifo_reg] = new
    m["lfe"] = side
    m[i.pos] = count


@setup("VLDB_FILLX_512", "VLDB_POPX_512")
def two_windows(case, s: np.ndarray, rng: np.random.Generator) -> None:
    """Pointers at every byte offset, r30 with the mask at its limits, any 32 bits in the position register."""
    n = len(s)
    put(s, case.ops["pos"], rng.integers(0, 1 << 32, n, np.uint64).astype(np.uint32))
    ptr = case.ops["ptr"]
    put(s, ptr, get(s, ptr) + np.where(rng.random(n) < 0.2, 0, rng.integers(0, 64, n)).astype(np.uint32))
    conf = rng.integers(0, 1 << 32, n, np.uint64).astype(np.uint32)
    mask = np.where(rng.random(n) < 0.5, np.array([0, 1, 7, 8, 31, 63])[rng.integers(0, 6, n)], conf & 63)
    put(s, "r30", ((conf & ~np.uint32(63)) | mask.astype(np.uint32)).astype(np.uint32))
