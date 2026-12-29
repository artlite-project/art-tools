"""The registers: names, parts, sizes, and the register classes of the instructions' operands."""

from __future__ import annotations

import functools
import re

from .data import load

REGS = load("registers")  # name -> {"asm", "bits", "parts", ...}
ASM2REG: dict[str, str] = {}
for _r, _v in REGS.items():
    ASM2REG.setdefault(_v["asm"], _r)
_CLASSES = load("classes")
CODES: dict[str, dict[str, int | None]] = {c: v["registers"] for c, v in _CLASSES.items() if "registers" in v}  # operand class -> register -> field value (None: it has no field)
CLASSES: dict[str, list[str]] = {c: list(v) for c, v in CODES.items()}
IMMEDIATES: dict[str, dict[str, int]] = {c: v["immediate"] for c, v in _CLASSES.items() if "immediate" in v}  # operand class -> {"min", "max", "step"}

KINDS = [("r", r"r\d+"), ("p", r"p\d"), ("m", r"m\d"), ("dn", r"dn\d"), ("dj", r"dj\d"), ("dc", r"dc\d"), ("s", r"s\d"), ("el", r"el\d+"), ("eh", r"eh\d+"),
         ("x", r"x\d+"), ("w", r"w.\d+"), ("bm", r"bm..\d"), ("cm", r"cm.\d"), ("dm", r"dm\d"), ("ex", r"ex\d+"), ("y", r"y\d"), ("ey", r"ey\d"),
         ("q", r"q\d"), ("qx", r"qx\d"), ("qy", r"qy\d"), ("qex", r"qex\d"), ("qey", r"qey\d"), ("l", r"l\d+"), ("d", r"d\d"), ("d3", r"d\d_3d"), ("sf", r"sf."),
         ("lf", r"lf.\d"), ("lfe", "lfe"), ("lr", "lr")]


@functools.lru_cache(None)
def kind(reg: str) -> str:
    """What the data tells apart where it depends on the register: ``kind("bmll3")`` -> "bm"."""
    return next((k for k, p in KINDS if re.fullmatch(p, reg)), reg)
