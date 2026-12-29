"""AIE2P's vector FIFOs (sparse / unaligned load and store streams) on plain arrays, for every instruction that uses them.

Load side. The FIFO is ``lfl`` then ``lfh`` of lf0 or lf1: 128 bytes. Its position register (r24 or r25) holds in bits 7..0
the number of valid bytes, read as 0..191 or -64..-1 (values from 192 on are negative: the stream ran dry). The pointer (p0
or p1) is the address of the FIFO's byte 0. A load writes the 64-byte line that holds address ``pointer + register`` (all of
the register's 20 address bits) at FIFO position ``count``; with the whole register 0 it drops the line's bytes below the
pointer (the start of a stream). A fill loads only if ``0 <= count <= 64``. A pop of ``n`` bytes loads only if
``0 <= count <= 64 + n`` (what stays after the pop fits the FIFO): it places the line in a buffer of 192 bytes whose upper 64
start as zero, hands out the first ``n`` bytes and keeps the next 128 (zeros past the buffer's end). A load that is not taken
writes zeros instead. Positions count modulo 256; those past the kept ones (128 of a fill, 192 of a pop) are dropped.

Store side. The FIFO is ``sfl`` then ``sfh``: 128 bytes. Its position register r26 holds minus the number of bytes that wait in
it, the pointer (p2) is the address the next pushed byte has in the unaligned stream, and ``pointer + r26`` lies in the line
that the FIFO's byte 0 belongs to. The count is read from the low 9 bits of ``-r26`` as -256..255; with the whole register 0 it
is the pointer's offset in its line (the start of a stream). A push of ``n`` bytes writes them, followed by zeros up to 88
bytes, at FIFO position ``count`` without its low 2 bits. If then ``0 <= count + n - 64 <= 191``, the first 64 bytes go to the
line at ``pointer + r26``, the FIFO moves down by 64 and r26 becomes minus what is left (8 bits, signed); more than 128 bytes
left set srFifo_of, which every push writes. Otherwise nothing moves and r26 becomes 0, but the line is still written (not for a
count of -3..-1). At a stream's start the line's bytes below the pointer (without its low 2 bits) are not written. A flush is a push
of no bytes that stores only the pending bytes, rounded up to 4 and at most 64; it clears srFifo_of.

The wider pops and pushes interleave: ``LAYOUT`` says how the ``n`` bytes of the stream become x (mantissas), e (block
exponents) and q (masks)."""

from __future__ import annotations

import numpy as np

LINE = 64


def signed_count(reg: np.ndarray) -> np.ndarray:
    """The count of a load FIFO from its position register: int64 [n] in -64..191."""
    c = np.asarray(reg).astype(np.int64) & 0xFF
    return np.where(c < 192, c, c - 256)


def line_address(pointer: np.ndarray, reg: np.ndarray) -> np.ndarray:
    """The address of the line a load reads."""
    return (np.asarray(pointer, np.int64) + np.asarray(reg).astype(np.int64)) & 0xFFFFF & -LINE


def taken(reg: np.ndarray, size: int = 0) -> np.ndarray:
    """Whether a pop of ``size`` bytes (a fill: 0) loads."""
    c = signed_count(reg)
    return (c >= 0) & (c <= LINE + size)


def _skip(pointer: np.ndarray, reg: np.ndarray) -> np.ndarray:
    """The bytes a load drops from the start of its line."""
    return np.where(np.asarray(reg).astype(np.uint32) == 0, np.asarray(pointer, np.int64) & (LINE - 1), 0)


def _write(buf: np.ndarray, *, count: np.ndarray, skip: np.ndarray, data: np.ndarray, keep: int) -> None:
    """data[n, 64] without its first ``skip`` bytes, to buf[n, 256] from position ``count`` on; positions below ``keep``."""
    k = np.arange(LINE)
    pos = (count[:, None] - skip[:, None] + k) & 0xFF
    w = (k >= skip[:, None]) & (pos < keep)
    rows = np.broadcast_to(np.arange(len(buf))[:, None], pos.shape)
    buf[rows[w], pos[w]] = data[w]


def fill(fifo: np.ndarray, reg: np.ndarray, pointer: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(FIFO [n, 128], position register [n]) after a fill; ``line`` [n, 64] is at ``line_address(pointer, reg)`` (read where
    ``taken``)."""
    c, took, skip = signed_count(reg), taken(reg), _skip(pointer, reg)
    buf = np.zeros((len(c), 256), np.uint8)
    buf[:, :128] = fifo
    _write(buf, count=c, skip=skip, data=np.where(took[:, None], line, 0), keep=128)
    return buf[:, :128], np.where(took, c + LINE - skip, c) & 0xFF


def pop(fifo: np.ndarray, reg: np.ndarray, pointer: np.ndarray, line: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(bytes popped [n, size], FIFO [n, 128], position register [n], underflow [n]) of a pop of ``size`` bytes; ``line`` as in
    ``fill``. The pointer advances by ``size`` (the 1D, 2D and 3D forms add their step and then set the position to 0)."""
    c, took, skip = signed_count(reg), taken(reg, size), _skip(pointer, reg)
    buf = np.zeros((len(c), 256), np.uint8)
    buf[:, :128] = fifo
    _write(buf, count=c, skip=skip, data=np.where(took[:, None], line, 0), keep=192)
    after = c + np.where(took, LINE - skip, 0) - size
    return buf[:, :size].copy(), buf[:, size:size + 128].copy(), after & 0xFF, after < 0


# --- the wider pops ---------------------------------------------------------------------------------------------------------

# pop width in bits -> (blocks, mask bytes, exponent bytes, data bytes) of one block, in that order in the stream
LAYOUT = {512: (1, 0, 0, 64), 544: (4, 0, 1, 16), 576: (8, 0, 1, 8), 640: (8, 2, 0, 8), 704: (8, 2, 1, 8)}


def pack(x: np.ndarray, e: np.ndarray | None, width: int) -> np.ndarray:
    """The bytes [n, width / 8] a push of 512, 544 or 576 bits takes from x [n, 64] and e [n, 8]. A 544-bit push takes the
    exponent of each 16 bytes of x from the first of its two bytes of e."""
    blocks, _, ne, nx = LAYOUT[width]
    b = x.reshape(len(x), blocks, nx)
    if ne:
        assert e is not None
        b = np.concatenate([e[:, ::8 // blocks, None], b], axis=2)
    return b.reshape(len(x), width // 8)


def unpack(data: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """(x [n, 64], e [n, 8] or None, q [n, 16] or None) of the bytes a pop of ``width`` bits takes. A 544-bit pop has one
    exponent per 16 bytes of x and writes it to two bytes of e."""
    blocks, nq, ne, nx = LAYOUT[width]
    b = data.reshape(len(data), blocks, nq + ne + nx)
    x = b[:, :, nq + ne:].reshape(len(data), 64)
    q = b[:, :, :nq].reshape(len(data), 16) if nq else None
    e = None
    if ne:
        e = np.repeat(b[:, :, nq], 8 // blocks, axis=1)
    return x, e, q


# --- the sliding windows: vldb.fillx and vldb.popx -------------------------------------------------------------------------

# bits 8..6 of r30 -> where in the FIFO the 64 bytes start that fillx and popx copy to lfe: 1, 2 or 4 blocks of 8, 1, 2 or 4
# of 9, 1 or 2 of 17 bytes
SIDE = np.array([8, 16, 32, 9, 18, 36, 17, 34])


def _window(fifo: np.ndarray, conf: np.ndarray) -> np.ndarray:
    k = SIDE[(np.asarray(conf).astype(np.int64) >> 6) & 7]
    return np.take_along_axis(fifo, k[:, None] + np.arange(LINE), 1)


def continues(pointer: np.ndarray, conf: np.ndarray, *, popping: bool) -> np.ndarray:
    """Whether ``vldb.popx`` (``popping``) or ``vldb.fillx`` continues a stream or starts one: popx continues if the pointer
    has a bit of r30's mask (bits 5..0), fillx only if the pointer's bit 5 is set as well."""
    ptr = np.asarray(pointer, np.int64)
    masked = (ptr & np.asarray(conf).astype(np.int64) & (LINE - 1)) != 0
    return masked if popping else masked & ((ptr & 32) != 0)


def fillx_address(pointer: np.ndarray, cont: np.ndarray) -> np.ndarray:
    """The address of the line they read: the pointer's, or the next one in a continued stream."""
    return (np.asarray(pointer, np.int64) + np.where(cont, LINE, 0)) & 0xFFFFF & -LINE


def fillx(fifo: np.ndarray, side: np.ndarray, *, pointer: np.ndarray, line: np.ndarray, conf: np.ndarray,
          cont: np.ndarray) -> tuple[np.ndarray, ...]:
    """(FIFO [n, 128], lfe [n, 64], position register [n]) after ``vldb.fillx``, which does not read the position register.
    With ``off`` the pointer's low 6 bits and ``line`` the one at ``fillx_address``:
    starting a stream, FIFO[0:64] is the line from byte ``off`` on, followed by lfe's bytes of the same positions, and the
    count is ``64 - off``; continuing one (``cont``), the FIFO is lfe's first ``64 - off`` bytes, then the whole line, and the
    count is ``128 - off``. lfe becomes the 64 bytes of the new FIFO that ``SIDE`` selects."""
    off = (np.asarray(pointer, np.int64) & (LINE - 1))[:, None]
    j = np.arange(2 * LINE)
    start = fifo.copy()
    start[:, :LINE] = np.where(j[:LINE] < LINE - off, np.take_along_axis(line, (j[:LINE] + off) & (LINE - 1), 1), side)
    head = side[:, np.minimum(j, LINE - 1)]
    body = np.take_along_axis(line, (j - (LINE - off)) & (LINE - 1), 1)
    more = np.where(j < LINE - off, head, np.where(j < 2 * LINE - off, body, fifo))
    new = np.where(cont[:, None], more, start)
    count = LINE - off[:, 0] + np.where(cont, LINE, 0)
    return new, _window(new, conf), count & 0xFF


def popx(fifo: np.ndarray, side: np.ndarray, *, pointer: np.ndarray, line: np.ndarray, conf: np.ndarray,
         cont: np.ndarray) -> tuple[np.ndarray, ...]:
    """(x [n, 64], FIFO, lfe, position register) after ``vldb.popx``: the FIFO of a ``fillx`` with popx's own ``cont``, then a
    pop of 64 bytes (the pointer advances by 64)."""
    buf, side, count = fillx(fifo, side, pointer=pointer, line=line, conf=conf, cont=cont)
    out = np.zeros_like(buf)
    out[:, :LINE] = buf[:, LINE:]
    return buf[:, :LINE].copy(), out, side, (count.astype(np.int64) - LINE) & 0xFF


# --- the store side ---------------------------------------------------------------------------------------------------------

_PUSH = 88  # the bytes a push writes: its data, then zeros


def _store(fifo: np.ndarray, *, count: np.ndarray, data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the bytes of the line [n, 64], FIFO [n, 128], shift taken [n]) for data [n, size] pushed at ``count`` (int64, -256..255)."""
    n, size = data.shape
    buf = np.zeros((n, 352), np.uint8)
    buf[:, :128] = fifo
    block = np.zeros((n, _PUSH), np.uint8)
    block[:, :size] = data
    pos = (count & 0xFC)[:, None] + np.arange(_PUSH)
    buf[np.arange(n)[:, None], pos] = block
    left = count + size - LINE
    shift = (left >= 0) & (left < 192)
    return buf[:, :LINE].copy(), np.where(shift[:, None], buf[:, LINE:LINE + 128], buf[:, :128]), shift


def _signed9(value: np.ndarray) -> np.ndarray:
    return ((value + 256) & 0x1FF) - 256


def _after(count: np.ndarray, size: int, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(position register, overflow) after a push or flush."""
    left = count + size - LINE
    reg = np.where(shift, ((128 - left) & 0xFF) - 128, 0)
    return reg.astype(np.uint32), shift & (left > 128)


def push(fifo: np.ndarray, reg: np.ndarray, pointer: np.ndarray, data: np.ndarray) -> tuple[np.ndarray, ...]:
    """(FIFO [n, 128], line bytes [n, 64], their write mask [n, 64], position register [n], overflow [n]) of a push of data
    [n, size]. The line is at ``line_address(pointer, reg)``; the pointer advances by ``size``."""
    r = np.asarray(reg).astype(np.uint32).astype(np.int64)
    off = np.asarray(pointer, np.int64) & (LINE - 1)
    count = np.where(r == 0, off, _signed9(-r))
    stored, new, shift = _store(fifo, count=count, data=data)
    after, over = _after(count, data.shape[1], shift)
    written = shift | (r == 0) | ~np.isin(r & 0x1FF, (1, 2, 3))
    first = np.where(r == 0, off & ~3, 0)
    mask = written[:, None] & (np.arange(LINE) >= first[:, None])
    return new, stored, mask, after, over


def flush(fifo: np.ndarray, reg: np.ndarray) -> tuple[np.ndarray, ...]:
    """What ``push`` returns, for ``vst.flush``: the pending bytes go to the line. The 1D, 2D and 3D forms then set the position
    register to 0 and step the pointer; the plain one leaves the pointer."""
    c = (-np.asarray(reg).astype(np.int64)) & 0x1FF
    count = _signed9(c)
    empty = np.zeros((len(c), 0), np.uint8)
    stored, new, shift = _store(fifo, count=count, data=empty)
    after, _ = _after(count, 0, shift)
    over = np.zeros(len(c), bool)
    mask = np.arange(LINE) < np.minimum((c + 3) & 0x1FC, LINE)[:, None]
    return new, stored, mask, after, over
