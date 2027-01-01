"""Values that stay in the data path after an instruction and that some undefined register codes read (the documentation,
``core/undocumented.md``). They are not cleared by a core reset.

mv: the read bus of the mv slot's first vector source, 512 bits. ``drive`` gives what an instruction puts on it: the low and the high
half, each new or left as it was. It is what the instruction got, not what its register holds: the OR of two registers, if a conflict on the FIFO registers' port
gave it that. ``vmov.bus`` (codes 40 to 62 in part of vmov's source field) reads it.

conv: the last result of the block-float converter of the st slot, 64 mantissas and 8 exponents: ``vconv.bfp16*`` and
``vst.push.*.conv``. ``vconv.bfp16ebs16.last`` (codes 12 to 15 of vconv.bfp16ebs16.ebs8's source field) writes it once more."""

from __future__ import annotations

import re

import numpy as np

from .. import isa
from .machine import Ins, Machine, op
from .permute import _element, _index

CONV = re.compile(r"VCONV_bfp16ebs(8|16)_(fp32|ebs8)$|VST_PUSH_5(44|76)_CONV_")  # the converter's users
UNARY = re.compile(r"(VABS_GTZ|VNEG_GTZ|VBNEG_LTZ|VEQZ)_")  # computed as 0 - s2
KEEP = re.compile(r"VMOV_alu_mv_mv_(q|q_to_w|bus.)$|VUPS")  # vector sources on other paths


def drive(m: Machine, i: Ins) -> tuple[np.ndarray | None, np.ndarray | None]:
    """uint8 [n, 32] for the low and the high half of the mv bus, None: as before."""
    d = isa.INS[i.name]
    if d["slot"] != "mv" or KEEP.match(i.name):
        return None, None
    if UNARY.match(i.name) or i.name == "VMOV_alu_mv_mv_zero":
        z = np.zeros((m.n, 32), np.uint8)
        return z, z
    if i.name in ("VEXP2", "VTANH"):  # (the bf16 of each lane: its upper 16 bits)
        return (m.get(i.src, np.uint32) >> 16).astype(np.uint16).view(np.uint8).reshape(m.n, 32), None
    if e := re.match(r"(VBCST|VBCSTSHFL|VPUSH_lo|VEXTBCSTSHFL)_(\d+)", i.name):  # (a value repeated)
        k = int(e[2]) // 8
        if e[1] == "VEXTBCSTSHFL":
            v = _element(m, i.s1, _index(m, i), k)
        else:
            v = m.get(i.s1 if e[1] == "VPUSH_lo" else i.src, np.uint32).reshape(m.n, -1).astype(np.uint32).view(np.uint8)[:, :k]
        v = np.tile(v, (1, 32 // k))
        return v, v
    src = next((getattr(i, o["name"]) for o in d["operands"] if o["dir"] == "in" and o["name"] in ("s1", "src")), None)
    if not isinstance(src, str) or src in ("sp", "CORE_ID") or (src not in isa.REGS and src not in isa.ASM2REG):
        return None, None
    first = re.sub(r"^(ex|qx|qex)(\d+)$", r"x\2", name := isa.REGS[src]["asm"] if src in isa.REGS else src)
    v = m.get(src if first == name else first)  # (src: with what its port gave)
    if v.ndim != 2 or v.shape[1] < 32:  # (a scalar)
        return None, None
    if v.shape[1] == 32:
        return v, np.zeros_like(v) if i.name == "VMOV_alu_mv_mv_w" else None
    return v[:, :32], v[:, 32:64]


@op("VMOV_alu_mv_mv_bus0", "VMOV_alu_mv_mv_bus1", "VMOV_alu_mv_mv_bus2")
def vmov_bus(m: Machine, i: Ins) -> None:
    m[i.dst] = m.bus["mv"]


@op("VMOV_alu_mv_mv_zero")
def vmov_zero(m: Machine, i: Ins) -> None:
    m[i.dst] = np.zeros((m.n, 64), np.uint8)


@op("VCONV_bfp16ebs16_last")
def vconv_last(m: Machine, i: Ins) -> None:
    m[i.dst] = m.bus["conv"]
