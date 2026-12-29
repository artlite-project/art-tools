"""Instructions as data: an encoder, a decoder and an assembly printer.

    from arttools.isa import I, bundle, program, decode, text
    code = program([I("VADD_32", d="x4", s1="x2", s2="x0"), [I("VLDB_dmw_ldb_ag_idx_imm", ...), I("NOPV")], 5, ...])

- ``I(name, **operands)``: one instruction of one slot; the names are llvm-aie's. Registers by assembly name or llvm-aie's name, immediates as integers. An
  operand tied to another follows it; an operand whose class has one register may be left out.
- ``bundle([I...])``: the bytes of the smallest format that holds the slots (``size``: a larger one, its other slots NOPs).
- ``program(items)``: a list of ``I`` (a bundle alone), lists of ``I`` (one bundle), integers (that many NOP bundles) and
  bytes, concatenated.
- ``decode(code)``: [(offset, format, [I...])]; ``text(i)``: its assembly.
- ``cycles(name, operands)``: when each operand and implicit register is read or written.
- The bits that an encoding leaves open are 0. With ISA_FILL=<seed> in the environment they are random in every word: any check then shows that they change
  nothing."""

from __future__ import annotations

import functools
import os
import random
import re
from typing import TYPE_CHECKING

from .data import load
from .registers import ASM2REG, CLASSES, CODES, IMMEDIATES, REGS, kind

if TYPE_CHECKING:
    import numpy as np

INS = load("instructions")
for _d in INS.values():
    _d["encoding"] = _d["encoding"].split()
    _d["implicit_uses"] = [i["register"] for i in _d["implicit"] if i["dir"] == "in"]
    _d["implicit_defs"] = [i["register"] for i in _d["implicit"] if i["dir"] == "out"]
_BUNDLES = load("bundles")
FORMATS = _BUNDLES["formats"]
for _f in FORMATS.values():
    _f["encoding"] = _f["encoding"].split()
FILL = random.Random(int(os.environ["ISA_FILL"])) if os.environ.get("ISA_FILL") else None
NOPS = {"lda": "NOPA", "ldb": "NOPB", "mv": "NOPM", "st": "NOPS", "vec": "NOPV", "alu": "NOPX", "lng": "NOPXM", "nop": "NOP"}


class I:  # noqa: E742 (as short as its uses are many)
    """One slot instruction with its operands."""

    __slots__ = ("extra", "name", "ops")

    def __init__(self, name: str, extra: int = 0, /, **ops: str | int):
        """extra: bits to flip in the slot's word (don't-care bits, undefined encodings)."""
        d = INS[name]
        self.name, self.extra = name, extra
        full: dict[str, str | int] = {}
        names = {o["name"] for o in d["operands"]}
        assert set(ops) <= names, f"{name}: operands {names}, not {set(ops) - names}"
        given = dict(ops)
        tied = {}
        for o in d["operands"]:
            if "tied" in o:
                tied[o["name"]] = o["tied"]
                tied[o["tied"]] = o["name"]
        for o in d["operands"]:
            n = o["name"]
            v = ops.get(n)
            if v is None and n in tied:
                v = ops.get(tied[n])
            if v is None and o["class"] in CLASSES and len(CLASSES[o["class"]]) == 1:
                v = CLASSES[o["class"]][0]
            if v is None:
                v = _implied(n, given)
            if v is None:
                raise ValueError(f"{name}: operand {n} ({o['class']}) missing")
            if o["class"] in CLASSES:
                v = ASM2REG.get(v, v)
                assert v in CLASSES[o["class"]], f"{name}: {v} is not in {o['class']} ({n})"
            full[n] = v
        self.ops = full

    @property
    def slot(self) -> str:
        return INS[self.name]["slot"]

    def word(self) -> int:
        """The slot's bits."""
        d = INS[self.name]
        fields = {}
        for o in d["operands"]:
            fields[o["name"]] = _field(o["class"], self.ops[o["name"]])
        w = 0
        for b in d["encoding"]:
            w <<= 1
            if b in "01":
                w |= b == "1"
            elif b != "x":
                m = _BIT.match(b)
                assert m, b
                w |= fields[m[1]] >> int(m[2]) & 1
            elif FILL:
                w |= FILL.getrandbits(1)
        return w ^ self.extra

    def __repr__(self) -> str:
        return text(self)


def _implied(n: str, ops: dict[str, str | int]) -> str | None:
    """An operand the encoding leaves out: the counters of a dimension register, a FIFO's registers of its pointer."""
    if n in ("dc", "dcl", "dch") and "mod" in ops:
        k = int(str(ops["mod"])[1])
        return f"dc{k + 4 * (n == 'dch')}"
    ptr = ops.get("ptr", ops.get("ptr_out"))
    if ptr is not None and n in ("ptr_out", "ptr"):
        return str(ptr)
    if ptr in ("p0", "p1"):
        k = int(str(ptr)[1])
        return {"fifo_reg": f"lf{k}", "pos": f"r{24 + k}"}.get(n.removesuffix("_out"))
    return None


_BIT = re.compile(r"(\w+)\[(\d+)\]")


def limits(cls: str) -> tuple[int, int, int]:
    """(lowest value, highest, step) of an immediate's class."""
    m = IMMEDIATES[cls]
    return m["min"], m["max"], m["step"]


@functools.cache
def _width(cls: str) -> int:
    """The bits of an immediate's field, which holds value / step in two's complement. A class whose values are all negative leaves the sign out."""
    lo, hi, step = limits(cls)
    return (max(-lo, hi + step) // step).bit_length() - (not lo < 0 <= hi)


def _field(cls: str, v: str | int) -> int:
    if cls in CLASSES:
        return CODES[cls][str(v)] or 0  # (None: the register follows from another operand)
    lo, hi, step = limits(cls)
    assert lo <= int(v) <= hi and int(v) % step == 0, f"{cls}: {v} is not one of {lo}, {lo + step}, .. {hi}"
    return int(v) // step & (1 << _width(cls)) - 1


def _immediate(cls: str, f: int) -> int:
    """A field's value back."""
    lo, hi, step = limits(cls)
    n = _width(cls)
    return (f - (1 << n) if hi < 0 or (lo < 0 and f >> n - 1 & 1) else f) * step


@functools.cache
def _format(slots: frozenset[str], size: int) -> str:
    best = None
    for n, f in FORMATS.items():
        if slots <= set(f["slots"]) and (f["bits"] == size if size else True) and (best is None or (
                f["bits"], len(f["slots"])) < (FORMATS[best]["bits"], len(FORMATS[best]["slots"]))):
            best = n
    if best is None:
        raise ValueError(f"no format of {size or 'any'} bits holds {sorted(slots)}")
    return best


@functools.cache
def _nop_word(slot: str) -> int:
    return I(NOPS[slot]).word()


def bundle(ins: list[I], size: int = 0, fmt: str | None = None) -> bytes:
    """size: in bits, 0 for the smallest. fmt: a format by its name."""
    slots = {}
    for i in ins:
        assert i.slot not in slots, f"two instructions in slot {i.slot}: {slots[i.slot]}, {i}"
        slots[i.slot] = i
    fmt = fmt or _format(frozenset(slots), size)
    f = FORMATS[fmt]
    words = {s: slots[s].word() if s in slots else _nop_word(s) for s in f["slots"]}
    return _pack(f, words)


def _pack(f: dict, words: dict[str, int]) -> bytes:
    w = 0
    for b in f["encoding"]:
        w <<= 1
        if b in "01":
            w |= b == "1"
        elif b != "x":
            m = _BIT.match(b)
            assert m, b
            w |= words[m[1]] >> int(m[2]) & 1
    return w.to_bytes(f["bits"] // 8, "little")


@functools.cache
def _nop(size: int = 16) -> bytes:
    return bundle([I("NOP")]) if size == 16 else bundle([], size)


def program(items: list, pad: bool = True) -> bytes:
    """pad: zeros (NOPs) at the end up to a multiple of 16 bytes."""
    out = bytearray()
    for x in items:
        if isinstance(x, I):
            out += bundle([x])
        elif isinstance(x, bytes | bytearray):
            out += x
        elif isinstance(x, int):
            out += _nop() * x
        else:
            out += bundle(list(x))
    if pad:
        out += bytes(-len(out) % 16)
    return bytes(out)


# --- decoding ----------------------------------------------------------------------------------------------------------

def mask(encoding: list[str] | str) -> tuple[int, int]:
    """(the bits that are fixed, their values) of an encoding or a pattern."""
    m = v = 0
    for b in encoding:
        m, v = m << 1 | (b in "01"), v << 1 | (b == "1")
    return m, v


_FMT = sorted((f["bits"], *mask(f["encoding"]), n) for n, f in FORMATS.items())
_SLOT: dict[str, list[tuple[int, int, str]]] = {}
for _n, _d in INS.items():
    _SLOT.setdefault(_d["slot"], []).append((*mask(_d["encoding"]), _n))


def _register(cls: str, f: int) -> str | None:
    return next((r for r, v in CODES[cls].items() if v == f), None)


def match_slot(slot: str, w: int) -> list[str]:
    """The instructions whose fixed bits the slot's word has, the most specific first."""
    c = [(m.bit_count(), n) for m, v, n in _SLOT[slot] if w & m == v]
    return [n for _, n in sorted(c, reverse=True)]


def decode_slot(slot: str, w: int) -> I | None:
    for n in match_slot(slot, w):
        d = INS[n]
        fields: dict[str, int] = {}
        width = len(d["encoding"])
        for k, b in enumerate(d["encoding"]):
            if b not in ("0", "1", "x"):
                m = _BIT.match(b)
                assert m, b
                fields[m[1]] = fields.get(m[1], 0) | (w >> width - 1 - k & 1) << int(m[2])
        ops, ok = {}, True
        for o in d["operands"]:
            if o["class"] in CLASSES:
                if o["name"] in fields:
                    r = _register(o["class"], fields[o["name"]])
                    if r is None:
                        ok = False
                        break
                    ops[o["name"]] = r
            else:
                ops[o["name"]] = _immediate(o["class"], fields.get(o["name"], 0))
        if ok:
            try:
                return I(n, **ops)
            except (ValueError, AssertionError):
                continue
    return None


NOTHING = "16 bytes, nothing executes"


@functools.cache
def _patterns(size: int) -> list[tuple[int, int, str]]:
    """The hardware's choice of a format among the words of a length: (mask, value, format or ``NOTHING``)."""
    return [(*mask(e["pattern"]), e["format"] or NOTHING) for e in _BUNDLES["decode"][str(size)]]


def format_of(w: int, size: int) -> str:
    """The format in which the hardware executes the ``size`` bits ``w`` (whose low bits give that length)."""
    return next(n for m, v, n in _patterns(size) if w & m == v)


def length_of(low: int) -> int:
    """The bits of a bundle by its lowest four bits."""
    return 128 if low & 1 else 48 if low & 7 == 4 else {0: 16, 8: 32, 2: 64, 10: 80, 6: 96, 14: 112}[low & 15]


def _first_format(code: bytes) -> tuple[int, int, str | None]:
    """The first format of llvm-aie that the bytes match: (bits, the word, its name)."""
    for size, m, v, n in _FMT:
        w = int.from_bytes(code[:size // 8], "little")
        if size // 8 <= len(code) and w & m == v:
            return size, w, n
    return 0, 0, None


def decode(code: bytes, count: int = 0, relaxed: bool = False) -> list[tuple[int, str | None, list[I | None]]]:
    """The bundles of ``code`` (``count``: only so many). ``relaxed``: any word, as the hardware decodes it; otherwise the first word that has no format of
    llvm-aie ends the list."""
    out, at = [], 0
    while at < len(code) and (not count or len(out) < count):
        if relaxed:
            size = length_of(code[at])
            w = int.from_bytes(code[at:at + size // 8], "little")
            n = format_of(w, size) if at + size // 8 <= len(code) else None
            if n is None or n == NOTHING:
                out.append((at, n, []))
                at += 16
                continue
        else:
            size, w, n = _first_format(code[at:at + 16])
            if n is None:
                out.append((at, None, []))
                break
        f = FORMATS[n]
        words = dict.fromkeys(f["slots"], 0)
        for k, b in enumerate(f["encoding"]):
            if b not in ("0", "1", "x"):
                mm = _BIT.match(b)
                assert mm, b
                words[mm[1]] |= (w >> size - 1 - k & 1) << int(mm[2])
        out.append((at, n, [decode_slot(s, x) for s, x in words.items()]))
        at += size // 8
    return out


def text(i: I) -> str:
    s = INS[i.name]["asm"]
    for o in sorted(INS[i.name]["operands"], key=lambda o: -len(o["name"])):
        v = i.ops[o["name"]]
        s = s.replace("${" + o["name"] + "}", "$" + o["name"])
        s = re.sub(r"\$" + o["name"] + r"\b", lambda _, v=v: REGS[v]["asm"] if isinstance(v, str) else str(v), s)
    return s


# --- timing --------------------------------------------------------------------------------------------------------------

def cycles(name: str, ops: dict[str, str | int]) -> dict[str, tuple[int | None, str]]:
    """{role: (cycle, network)}: roles are the operands' names and the implicit registers' ("def srCarry", "use crRnd"). Cycle 1 is the issue's. An input is
    read in its cycle; a result of cycle c can be read by an instruction issued c bundles later, one less if both are on the same network ("MV" or "VEC")."""
    d = INS[name]
    out = {}
    for role, e, reg in [(o["name"], o, ops.get(o["name"])) for o in d["operands"]] + [
            (("def " if i["dir"] == "out" else "use ") + i["register"], i, i["register"]) for i in d["implicit"]]:
        net = e.get("network", "")
        out[role] = e.get("cycle"), net.get(kind(str(reg)), "") if isinstance(net, dict) else net
    return out


# --- operands at random ----------------------------------------------------------------------------------------------------

def fix_implied(name: str, ops: dict[str, str | int]) -> dict[str, str | int]:
    """The operands without a field follow the ones that have one."""
    enc = {b.split("[")[0] for b in INS[name]["encoding"]}
    given = {k: v for k, v in ops.items() if k in enc}
    return {k: v if k in enc else _implied(k, given) or v for k, v in ops.items()}


def random_ops(name: str, rng: np.random.Generator) -> dict[str, str | int]:
    ops: dict[str, str | int] = {}
    for o in sorted(INS[name]["operands"], key=lambda o: "tied" in o):
        if "tied" in o:
            ops[o["name"]] = ops[o["tied"]]
        elif o["class"] in CLASSES:
            ops[o["name"]] = CLASSES[o["class"]][rng.integers(len(CLASSES[o["class"]]))]
        else:
            lo, hi, step = limits(o["class"])
            ops[o["name"]] = int(rng.integers(lo // step, hi // step + 1)) * step
    return fix_implied(name, ops)
