"""The core's streams (``mov ms`` / ``mov .., ss``) and the plain cascade moves (``vmov mcd`` / ``vmov .., scd``).

A ``Machine`` gets the ends of its links on first use (``ports(m)``): a queue of words per test at the stream input, the
words written to the stream output, a queue of 512-bit words at the cascade input, the words sent to the cascade output.
Time is not modelled: what has been sent has arrived.

A test harness fills the queues and reads what was sent::

    p = ports(m)
    p.loopback = True                       # the stream output comes back at the stream input, as arttools.npu.links.LOOPBACK
    p.feed_cascade(words, where)            # [n, 64]: what the northern neighbour sends next
    ...run instructions...
    p.cascade_sent                          # [(words [n, 64], mask [n]), ...]
    p.stalled                               # tests in which a blocking operation found no data (the core would wait)

For instructions that take ``scd`` as an operand (``vaddmac``, ``vadd``, ...): ``receive(m, where)`` is the word they
take (``crSCDEn`` applied) and ``expand(word, quarter, nbytes)`` its place in a wider register."""

from __future__ import annotations

import numpy as np

from .machine import Ins, Machine, op

FORMS_PH = ["MOV_PH_" + f for f in ("tlast", "nb_tlast", "mMStream_tlast_imm", "mMStream_tlast_reg", "nb_mMStream_tlast_imm", "nb_mMStream_tlast_reg")]
FORMS_CPH = [f.replace("MOV_PH_", "MOV_CPH_") for f in FORMS_PH]
FORMS_MOV = ["MOV_tlast", "MOV_nb_tlast", "MOV_st_mMStream_tlast_imm", "MOV_st_mMStream_tlast_reg", "MOV_nb_st_mMStream_tlast_imm",
             "MOV_nb_st_mMStream_tlast_reg"]


class Fifo:
    """A queue per test of items of one shape."""

    def __init__(self, n: int, shape: tuple[int, ...], dtype: type):
        self.data = np.zeros((n, 4, *shape), dtype)
        self.size = np.zeros(n, np.int64)
        self.pos = np.zeros(n, np.int64)

    def push(self, v: np.ndarray, where: np.ndarray) -> None:
        while self.size.max(initial=0) >= self.data.shape[1]:
            self.data = np.concatenate([self.data, np.zeros_like(self.data)], 1)
        j = np.flatnonzero(where)
        self.data[j, self.size[j]] = np.broadcast_to(v, (len(self.size), *self.data.shape[2:]))[j]
        self.size[j] += 1

    def pop(self, where: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(items [n, ...], zeros where none was taken; the tests that took one)"""
        got = where & (self.pos < self.size)
        out = np.zeros((len(self.size), *self.data.shape[2:]), self.data.dtype)
        j = np.flatnonzero(got)
        out[j] = self.data[j, self.pos[j]]
        self.pos[j] += 1
        return out, got

    def left(self) -> np.ndarray:
        return self.size - self.pos


class Ports:
    """The ends of a batch's links."""

    def __init__(self, n: int):
        self.n = n
        self.loopback = False
        self.stream = Fifo(n, (2,), np.uint32)  # (word, TLAST) at the input port
        self.held = np.zeros(n, np.uint32)  # a word without TLAST waits in the output port for the next one
        self.holds = np.zeros(n, bool)
        self.last = np.zeros(n, np.uint32)  # what a failed .nb read returns; before the first read: what the port held before
        self.last_tlast = np.zeros(n, np.uint32)
        self.stream_sent: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (word, TLAST, accepted)
        self.room: np.ndarray | None = None  # words the stream output still takes; None: no limit
        self.cascade = Fifo(n, (64,), np.uint8)
        self.cascade_sent: list[tuple[np.ndarray, np.ndarray]] = []
        self.stalled = np.zeros(n, bool)

    def feed_stream(self, word: np.ndarray, tlast: np.ndarray | int, where: np.ndarray | None = None) -> None:
        v = np.stack([np.broadcast_to(word, (self.n,)), np.broadcast_to(tlast, (self.n,))], 1).astype(np.uint32)
        self.stream.push(v, np.ones(self.n, bool) if where is None else where)

    def feed_cascade(self, words: np.ndarray, where: np.ndarray | None = None) -> None:
        self.cascade.push(words, np.ones(self.n, bool) if where is None else where)


class Loopback:
    """The queue of one core's loopback (``arttools.npu.links.LOOPBACK``) with its capacity: what a .nb write finds when all earlier words
    have come to rest, and what a core reset leaves. Four stages, from the writer to the reader: 3 words in the output port; a
    pairing register (one word with TLAST, or two words); 31 double words in the stream switch, a lone TLAST word fills a
    whole one; 4 words in the input port, which takes a double word only when all of it fits."""

    def __init__(self) -> None:
        self.output: list[tuple[int, int]] = []  # (word, TLAST)
        self.pair: list[tuple[int, int]] = []
        self.switch: list[list[tuple[int, int]]] = []
        self.input: list[tuple[int, int]] = []
        self.last: tuple[int, int] | None = None  # the word last at the head of the input port; None: unknown

    def _settle(self) -> None:
        moved = True
        while moved:
            moved = False
            if self.switch and len(self.input) + len(self.switch[0]) <= 4:
                self.input += self.switch.pop(0)
                moved = True
            complete = len(self.pair) == 2 or (len(self.pair) == 1 and self.pair[0][1] == 1)
            if complete and len(self.switch) < 31:
                self.switch.append(self.pair)
                self.pair, complete, moved = [], False, True
            if self.output and not complete:
                self.pair = [*self.pair, self.output.pop(0)]
                moved = True
        if self.input:
            self.last = self.input[0]

    def write(self, word: int, tlast: int) -> bool:
        if len(self.output) == 3:
            return False
        self.output.append((word, tlast))
        self._settle()
        return True

    def read(self) -> tuple[tuple[int, int] | None, bool]:
        """((word, TLAST), success); a failed read returns the last word again."""
        if not self.input:
            return self.last, False
        w = self.input.pop(0)
        self._settle()
        if not self.input:
            self.last = w
        return w, True

    def reset(self) -> None:
        """A core reset: the ports and the switch's two double words next to each of them are emptied."""
        self.output, self.pair, self.input = [], [], []
        self.switch = self.switch[2:29]
        self._settle()


def ports(m: Machine) -> Ports:
    p = getattr(m, "ports", None)
    if p is None:
        p = m.ports = Ports(m.n)
    return p


def stream_in(m: Machine, *, block: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(word [n], TLAST [n], success [n]). A failed read returns the latch: the word and TLAST of the last one taken."""
    p = ports(m)
    v, got = p.stream.pop(np.ones(m.n, bool))
    p.last = np.where(got, v[:, 0], p.last)
    p.last_tlast = np.where(got, v[:, 1], p.last_tlast)
    if block:
        p.stalled |= ~got
    return p.last.copy(), p.last_tlast.copy(), got


def stream_out(m: Machine, word: np.ndarray, tlast: np.ndarray | int, *, block: bool) -> np.ndarray:
    """Whether the port took the word. In a loopback it arrives at the input, in pairs: a word without TLAST is visible
    once a second word follows it."""
    p = ports(m)
    ok = np.ones(m.n, bool) if p.room is None else p.room > 0
    if p.room is not None:
        p.room = p.room - ok
    if block:
        p.stalled |= ~ok
    word, tlast = word.astype(np.uint32), np.broadcast_to(tlast, (m.n,)).astype(np.uint32)
    p.stream_sent.append((word, tlast, ok))
    if p.loopback:
        second = ok & p.holds
        p.feed_stream(p.held, 0, second)
        p.feed_stream(word, tlast, second | (ok & (tlast == 1)))
        first = ok & ~p.holds & (tlast == 0)
        p.held = np.where(first, word, p.held)
        p.holds = (p.holds & ~ok) | first
    return ok


def cascade_in(m: Machine, where: np.ndarray | None = None) -> np.ndarray:
    """The next word [n, 64] from the cascade input in the tests of ``where``; zeros elsewhere. It waits where there is none."""
    p = ports(m)
    where = np.ones(m.n, bool) if where is None else where
    v, got = p.cascade.pop(where)
    p.stalled |= where & ~got
    return v


def cascade_out(m: Machine, v: np.ndarray, where: np.ndarray | None = None) -> None:
    ports(m).cascade_sent.append((np.ascontiguousarray(v).view(np.uint8).reshape(m.n, 64).copy(),
                                  np.ones(m.n, bool) if where is None else where))


def receive(m: Machine, where: np.ndarray | None = None) -> np.ndarray:
    """What an instruction that reads ``scd`` gets: the next word, or, with ``crSCDEn`` 0 (or outside ``where``), zeros
    and the word stays in the FIFO."""
    en = m.get("crSCDEn") == 1
    return cascade_in(m, en if where is None else en & where)


def expand(v: np.ndarray, quarter: np.ndarray | int, nbytes: int) -> np.ndarray:
    """[n, nbytes] of zeros with the 512-bit word v at byte 64 * quarter (nowhere when that is outside)."""
    q = np.broadcast_to(np.asarray(quarter, np.int64), (len(v),))
    out = np.zeros((len(v), nbytes), np.uint8)
    for k in range(nbytes // 64):
        out[q == k, 64 * k:64 * k + 64] = v[q == k]
    return out


# --- streams ----------------------------------------------------------------------------------------------------------

@op("MOV_lda", "MOV_nb_lda")
def mov_from_stream(m: Machine, i: Ins) -> None:
    word, tlast, ok = stream_in(m, block=i.name == "MOV_lda")
    m[i.dst] = word
    m["srSS0"] = ok.astype(np.uint32) << 1 | tlast


def _tlast(m: Machine, i: Ins) -> np.ndarray | int:
    if i.name.endswith("_reg"):
        return m.get(i.dst) & 1  # (r28)
    return 0 if i.name.endswith("_imm") else 1


def _send(m: Machine, i: Ins, word: np.ndarray) -> None:
    nb = "_nb" in i.name
    ok = stream_out(m, word, _tlast(m, i), block=not nb)
    m["srMS0"] = ok.astype(np.uint32)


@op(*FORMS_MOV)
def mov_to_stream(m: Machine, i: Ins) -> None:
    _send(m, i, m.get(i.src))


def _odd(word: np.ndarray) -> np.ndarray:
    """word with bit 31 set so that the number of ones is odd."""
    p = word.copy()
    for s in (16, 8, 4, 2, 1):
        p ^= p >> np.uint32(s)
    return word | ((~p & 1) << np.uint32(31))


def packet_header(ident: np.ndarray, packet_type: int, place: np.ndarray) -> np.ndarray:
    """The header word of the tile at ``place`` (the test's core: column core // 4, row 2 + core % 4)."""
    core = place // 16 % 32
    word = (ident.astype(np.uint32) & 31) | np.uint32(packet_type << 12) | ((2 + core % 4) << 16 | (core // 4) << 21).astype(np.uint32)
    return _odd(word)


def control_header(address: np.ndarray, words: int, operation: int, ident: np.ndarray) -> np.ndarray:
    word = (address.astype(np.uint32) & 0xFFFFF) | np.uint32(words << 20 | operation << 22) | ((ident.astype(np.uint32) & 31) << np.uint32(24))
    return _odd(word)


@op(*FORMS_PH)
def mov_packet_header(m: Machine, i: Ins) -> None:
    assert isinstance(i.id, str)
    _send(m, i, packet_header(m.get(i.id), int(i.pcktType), m.place))


@op(*FORMS_CPH)
def mov_control_header(m: Machine, i: Ins) -> None:
    assert isinstance(i.id, str)
    _send(m, i, control_header(m.get(i.addr), int(i.nw), int(i.op), m.get(i.id)))


# --- cascade ----------------------------------------------------------------------------------------------------------

@op("VMOV_st_mv_mcd_x", "VMOV_st_mv_mcd_bm")
def vmov_to_cascade(m: Machine, i: Ins) -> None:
    cascade_out(m, m.get(i.src), m.get("crMCDEn") == 1)


@op("VMOV_lda_mv_scd_x", "VMOV_lda_mv_scd_bm")
def vmov_from_cascade(m: Machine, i: Ins) -> None:
    m[i.dst] = receive(m)


@op("VMOV_0_mv_scd_cm", "VMOV_1_mv_scd_cm", "VMOV_0_mv_scd_dm_imm", "VMOV_1_mv_scd_dm_imm", "VMOV_2", "VMOV_3")
def vmov_part_from_cascade(m: Machine, i: Ins) -> None:
    """vmov.k: the word becomes part k of the 1024-bit (cm) or 2048-bit (dm) register, the rest becomes zero."""
    nbytes = 128 if i.dst.startswith("cm") else 256
    m[i.dst] = expand(receive(m), int(i.name.split("_")[1]), nbytes)


@op("VMOV_lda_mv_scd_dm_reg")
def vmov_indexed_from_cascade(m: Machine, i: Ins) -> None:
    index = m.get(i.c)
    v = receive(m, index < 4)
    m[i.dst] = expand(v, index, 256)


@op("VMOV_lda_mv_scd_dm_dyn")
def vmov_indexed_increment_from_cascade(m: Machine, i: Ins) -> None:
    index = m.get(i.r)
    v = receive(m, index < 4)
    m[i.dst] = expand(v, index, 256)
    m[i.r_out] = index + np.uint32(1)
