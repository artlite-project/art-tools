"""The write ports of the register files: what stays of two or more results that land in one cycle (the documentation, ``core/hazards.md``).

A result goes over a port of its file. A port has one data path and one or more banks with an address each, so two results that
share a port disturb each other even in different registers. ``port`` names a result's port, ``meet`` gives what a port writes.

Files with one bank a port (r, p, m, dn, dj, dc, and each pair of sign registers such as upsSign0 and upsSign1): only one register is written. A result issued later wins; those of one bundle
are or-ed, and the register is that of the mv or lng slot, else of the st slot, else of the lda or alu slot.

x registers: a port has two lanes and four banks (lower and upper halves of even and of odd registers). An x result drives both
lanes, a w result lane 0. Each bank keeps the address of the last instruction that writes it and takes the data that are on its
lane at the end: a register that shares no bank with the later one gets a part of the later result. The upper banks take lane 1, or
lane 0 when the last instruction that writes one of them has a w result. The el and eh parts have lanes and banks of the same kind.

Accumulators: four banks (ll, lh, hl, hh) and four lanes. A bm result drives lane 0, a cm result lanes 0 and 1, a dm result all.
The lh and hh banks take lane 1, or lane 0 when the last instruction that writes one of them has a bm result; the h half of a dm
result takes lanes 2 and 3.

FIFO registers: a bank for lfl0 and lfl1, one for lfh0 and lfh1, one each for lfe, sfl and sfh. Loads and moves share one data bus, so both
of two that meet write the later one's data; fills, pops, pushes and flushes bring their own. Each bank writes the register of its last
instruction only. The ldb slot's results have their own port, except for lfe; in one register they lose."""

from __future__ import annotations

import functools
import re

import numpy as np

from .. import isa
from ..isa.registers import kind
from ..isa.state import OFF, pieces

Port = str | tuple[int, str]  # a port's name; of a port that nothing shares: what the caller gave
VECTOR = ("x", "w", "y", "ex", "ey", "q", "qx", "qy", "qex", "qey", "el", "eh")
SLOT_ORDER = ("lda", "ldb", "alu", "vec", "st", "mv", "lng")  # (of one bundle's results on a port with one bank the last slot's register is written)


def port(name: str, slot: str, role: str, reg: str, cycle: int, own: tuple[int, str]) -> tuple[int, Port]:
    """(rank, port) of a result: in one register the lowest rank wins, and ports of one rank are or-ed. own: the name of a port that nothing shares."""
    k, load = kind(reg), slot == "lda" and cycle == 7
    if k in ("r", "l"):
        if load or name == "MOVA" or (slot == "alu" and cycle > 1):
            return 0, "r WA"
        o = next((o for o in isa.INS[name]["operands"] if o["name"] == role), None)
        return 1, "r L" if slot in ("mv", "lng") and o and len(isa.CLASSES[o["class"]]) > 1 else own
    if k in ("p", "m", "dn", "dj", "dc"):
        moves = ("MOVA", "MOVS") if k in ("m", "dn", "dj") else ("MOVA",)
        return 0, k if load or slot in ("mv", "lng") or name in moves else own
    if k in VECTOR:
        return (0, "x A") if slot in ("lda", "st") else (1, "x B") if slot == "ldb" else (1, own)
    if k in ("bm", "cm", "dm"):
        return (1, "acc V") if slot == "vec" else (0, "acc L0")
    if k in ("lf", "lf0", "lf1", "lfe", "sf"):
        return (0, "fifo") if slot != "ldb" or k == "lfe" else (1, "fifo B")
    if k[:-1].endswith("Sign"):
        return 0, k[:-1]
    if k.startswith("sr"):  # (a move names the register, an instruction that only reports its status there does not: the move wins. srCarry is an operand: it is the other way)
        return int(role.startswith("def ") != (k == "srCarry")), own
    return 0, own


@functools.lru_cache(None)
def parts(reg: str) -> tuple[tuple[str, int, int, int, int], ...]:
    """(what, number, half, place, bytes) of a vector register's parts: what is "x", "e" or "q"."""
    r = []
    for o, k in pieces(reg):
        q = next(n for n, (a, b) in OFF.items() if a <= o < a + b and re.fullmatch(r"(x|q|el|eh)\d+", n))
        digits = re.search(r"\d+", q)
        assert digits, q
        i = int(digits[0])
        w = q[0]
        size = {"x": 32, "q": 8, "e": 4}[w]
        for a in range(o, o + k, size):
            r.append((w, i, int(q[1] == "h") if w == "e" else (a - OFF[q][0]) // size, a, size))
    return tuple(r)


Result = tuple[int, str, str, np.ndarray]  # time of issue, slot, register, the state block [n, BLOCK] that holds its value
Written = list[tuple[int, int, np.ndarray]]  # place, bytes, values [n, bytes]


def meet(name: str, results: list[Result]) -> Written:
    """What a port that several results share writes. results: in the order of issue."""
    results = sorted(results, key=lambda r: (r[0], SLOT_ORDER.index(r[1])))
    if name.startswith("x"):
        return _vector(results)
    if name == "acc L0":
        return _accumulators(results)
    if name == "fifo":
        return _fifo(results)
    last = [r for r in results if r[0] == results[-1][0]]
    reg = last[-1][2]
    size = [k for _, k in pieces(reg)]
    out = []
    for i, (o, k) in enumerate(pieces(reg)):
        v = np.zeros_like(last[0][3][:, :k])
        for _, _, q, s in last:
            p = pieces(q)
            if len(p) == len(size):
                v = v | s[:, p[i][0]:p[i][0] + k]
        out.append((o, k, v))
    return out


def _vector(results: list[Result]) -> Written:
    lane: dict[tuple[str, int], np.ndarray] = {}
    single: dict[str, bool] = {}  # (the upper banks take lane 0)
    bank: dict[tuple[str, int, int], tuple[int, int, np.ndarray | None]] = {}
    for _, _, reg, s in results:
        ps = parts(reg)
        for w in {p[0] for p in ps}:
            mine = [p for p in ps if p[0] == w]
            for _, i, half, o, k in mine:
                v = s[:, o:o + k]
                lane[w, half if len(mine) > 1 else 0] = v
                bank[w, half, i % 2] = o, k, v if len(mine) > 2 else None  # (a y result has all four banks)
            if len(mine) > 1 or mine[0][2]:
                single[w] = len(mine) == 1
    return [(o, k, lane[w, 0 if single.get(w) else half] if v is None else v) for (w, half, _), (o, k, v) in bank.items()]


def _accumulators(results: list[Result]) -> Written:
    lane: dict[int, np.ndarray] = {}
    single = False  # (the lh and hh banks take lane 0)
    bank: dict[int, tuple[int, bool]] = {}  # quarter -> (place, whether the result has all four)
    for _, _, reg, s in results:
        p = [o for o, _ in pieces(reg)]
        for i, o in enumerate(p):
            lane[i] = s[:, o:o + 64]
        for o in p:
            q = (o - OFF["bmll0"][0]) // 64 % 4
            bank[q] = o, len(p) == 4
            if q % 2:
                single = len(p) == 1
    out = []
    for q, (o, whole) in bank.items():
        out.append((o, 64, lane[q] if whole and q > 1 else lane[0 if single or q % 2 == 0 else 1]))
    return out


def _fifo(results: list[Result]) -> Written:
    bus: np.ndarray
    bank: dict[int, tuple[int, int, int, list[np.ndarray | None]]] = {}  # bank -> (time of issue, place, bytes, values; None: the bus)
    for t, slot, reg, s in results:
        p = pieces(reg)
        for o, k in p:
            moved = len(p) == 1 and slot not in ("st", "ldb")
            if moved:
                bus = s[:, o:o + k]
            b = BANKS[o]
            old = bank[b][3] if b in bank and bank[b][:2] == (t, o) else []  # (a push or a fillx and a move or load of one bundle are or-ed)
            bank[b] = t, o, k, [*old, None if moved else s[:, o:o + k]]
    return [(o, k, functools.reduce(np.bitwise_or, [bus if v is None else v for v in vs])) for _, o, k, vs in bank.values()]


def x_lanes(s: np.ndarray, store: str, index: str) -> list[np.ndarray | None]:
    """The lanes (uint8 [n, 32] each) of the x file's read port that the st slot and vldb.4x's indices share, from what one bundle reads:
    the st slot's register and the index register ("" for none). A bank gives the store's register if the store reads that bank, else the
    index's. Lane 0 is the or of the lower banks that are read, lane 1 that of the upper ones; if one of the two reads a wh register, the
    upper ones are on lane 0 too. A y register's odd banks have lanes 2 and 3 to themselves."""
    mine = [p for p in parts(store) if p[0] == "x"] if store else []
    wide = len(mine) == 4
    bank: dict[tuple[int, int], int] = {}
    on, up = set(), len(mine) == 1 and mine[0][2] == 1
    for _, i, h, o, _ in parts(index) if index else ():
        bank[h, i % 2] = o
        on.add((h, i % 2))
        up |= h == 1
    for _, i, h, o, _ in mine:
        bank[h, i % 2] = o
        if not (wide and i % 2):
            on.add((h, i % 2))
    both = lambda banks: functools.reduce(np.bitwise_or, [s[:, bank[b]:bank[b] + 32] for b in banks]) if banks else None
    return [both([b for b in on if b[0] == 0 or up]), both([b for b in on if b[0]]), *([both([(h, 1)]) for h in (0, 1)] if wide else [None, None])]


def from_lanes(s: np.ndarray, reg: str, lanes: list[np.ndarray | None]) -> np.ndarray:
    """What a reader of ``reg`` gets (uint8 [n, bytes]) with these lanes; None: the register's own."""
    out, k = [], 0
    place = {p[3] for p in parts(reg) if p[0] == "x"}
    for o, size in pieces(reg):
        for a in range(o, o + size, min(32, size)):
            lane = None
            if a in place:
                lane, k = lanes[k], k + 1
            out.append(s[:, a:a + min(32, size)] if lane is None else lane)
    return np.concatenate(out, 1)


def accumulator_read(s: np.ndarray, mine: str, later: str) -> np.ndarray:
    """What an instruction of the vec slot reads of its second accumulator ``mine`` when one of the mv slot reads ``later`` in the same
    cycle. The later one's data are on lane 0, and on lane 1 too if its register is an lh or hh quarter or has two; lanes 2 and 3 give
    the h half's banks, at the later one's address where it reads them. (An x register whose vunpack meets a later reader: the same.)"""
    base = OFF["bmll0"][0]
    place = lambda r: [a for o, k in pieces(r) for a in range(o, o + k, 64)]
    his = place(later)[:2]
    odd = (his[0] - base) // 64 % 2 == 1
    out = []
    for lane, o in enumerate(place(mine)):
        if lane == 0:
            o = his[0]
        elif lane == 1:
            o = his[-1] if odd or len(his) > 1 else o
        else:
            o = next((h for h in his if (h - base) // 64 % 4 == lane), o)
        out.append(s[:, o:o + 64])
    return np.concatenate(out, 1)


BANKS = {OFF[r][0]: b for r, b in (("lfl0", 0), ("lfl1", 0), ("lfh0", 1), ("lfh1", 1), ("lfe", 2), ("sfl", 3), ("sfh", 4))}
