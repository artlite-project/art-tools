"""Floating-point conversions (the arithmetic is in ``float_formats.py``)."""

from __future__ import annotations

import numpy as np

from ..isa.state import MEM, OFF, V512
from . import float_formats as F
from .machine import Ins, Machine, TestCase, op, setup


def raise_flags(m: Machine, status: str, mask: str, flags: np.ndarray) -> None:
    m.sticky(status, F.reduce_flags(flags) & m.get(mask))


@op("VCONV_fp32_bf16_mv_ups_wbf", "VCONV_fp32_bf16_mv_ups_xbf")
def vconv_fp32_bf16(m: Machine, i: Ins) -> None:
    m[i.dst] = F.fp32_from_bf16(m.get(i.src, np.uint16))


@op("VCONV_bf16_fp32_mv_w_srs_bf", "VCONV_bf16_fp32_mv_x_srs_bf")
def vconv_bf16_fp32(m: Machine, i: Ins) -> None:
    r, flags = F.bf16_from_fp32(m.get(i.src, np.uint32), m.get("crRnd")[:, None])
    m[i.dst] = r
    raise_flags(m, "srF2FFlags", "crF2FMask", flags)


def put_bfp(m: Machine, reg: str, mant: np.ndarray, exp: np.ndarray, flags: np.ndarray) -> None:
    m[reg] = m.bus["conv"] = np.concatenate([mant.view(np.uint8), exp], axis=1)
    raise_flags(m, "srF2BFlags", "crF2BMask", flags)


@op("VCONV_bfp16ebs8_fp32", "VCONV_bfp16ebs16_fp32")
def vconv_bfp_fp32(m: Machine, i: Ins) -> None:
    block = 8 if i.name == "VCONV_bfp16ebs8_fp32" else 16
    put_bfp(m, i.dst, *F.bfp16_from_fp32(m.get(i.src, np.uint32), m.get("crRnd"), block))


@op("VCONV_bfp16ebs16_ebs8")
def vconv_ebs16_ebs8(m: Machine, i: Ins) -> None:
    src = m.get(i.src)  # [n, 72]: x, then e
    put_bfp(m, i.dst, *F.ebs16_from_ebs8(src[:, :64].view(np.int8), src[:, 64:], m.get("crRnd")))


@op("VFLOOR_s32_bf16_mv_float_to_int_w", "VFLOOR_s32_bf16_mv_float_to_int_bm")
def vfloor(m: Machine, i: Ins) -> None:
    x = m.get(i.src, np.uint16)
    if i.name == "VFLOOR_s32_bf16_mv_float_to_int_bm":
        x = x[:, 16 * i.imm:16 * i.imm + 16]
    r, flags = F.floor_s32_from_bf16(x, F.signed_shift(m.get(i.shft))[:, None])
    m[i.dst] = r
    raise_flags(m, "srF2IFlags", "crF2IMask", flags)


@op("MOV_alu_mv_alu_flt2fx")
def flt2fx(m: Machine, i: Ins) -> None:
    r, flags = F.fix_from_fp32(m.get(i.s0), F.signed_shift(m.get(i.m)))
    m[i.d0] = r
    m.sticky("srFPCnvFl2Fx", flags & m.get("crFPCnvFl2FxMask"))


@op("MOV_alu_mv_alu_fx2flt")
def fx2flt(m: Machine, i: Ins) -> None:
    r, flags = F.fp32_from_fix(m.get(i.s0), F.signed_shift(m.get(i.m)))
    m[i.d0] = r
    m.sticky("srFPCnvFx2Fl", flags & m.get("crFPCnvFx2FlMask"))


# --- random inputs that reach the corners ---------------------------------------------------------------------------------

@setup("VCONV_bf16_fp32_mv_w_srs_bf", "VCONV_bf16_fp32_mv_x_srs_bf", "VCONV_bfp16ebs8_fp32", "VCONV_bfp16ebs16_fp32")
def near_ties(case: TestCase, s: np.ndarray, rng: np.random.Generator) -> None:
    """A third of the tests: every fp32 lane of the accumulators keeps random top bits and gets low bits at or next to a
    rounding boundary (of bf16, or of a mantissa a few binades below the block's largest)."""
    hit = rng.random(len(s)) < 0.33
    for r in V512:
        if not r.startswith("bm"):
            continue
        o, k = OFF[r]
        assert o >= MEM
        v = s[hit, o:o + k].copy().view(np.uint32)
        bit = rng.integers(14, 23, v.shape)
        low = (np.uint32(1) << bit.astype(np.uint32)) + rng.integers(-1, 2, v.shape).astype(np.uint32)
        v = v & ~((np.uint32(2) << bit.astype(np.uint32)) - np.uint32(1)) | low
        s[hit, o:o + k] = v.view(np.uint8)

