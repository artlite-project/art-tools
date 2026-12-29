"""The approximate float instructions: inv, sqrt and invsqrt of a scalar (the arithmetic is in ``functions_scalar.py``), with
their converting forms (``float_formats.py``'s conversions before and after), and vexp2 and vtanh (``functions_vector.py``)."""

from __future__ import annotations

import numpy as np

from .. import isa
from . import float_formats as F
from . import functions_scalar as N
from . import functions_vector as V
from .machine import Ins, Machine, op

SCALAR = [n for n in isa.INS if n.startswith(("INV_", "INVSQRT_", "SQRT_"))]


@op(*SCALAR)
def nlf(m: Machine, i: Ins) -> None:
    x = m.get(i.s0)
    if i.name.endswith("_mOptConv"):  # fx2flt, s2: an int32 with s2 fraction bits to fp32 first
        x, flags = F.fp32_from_fix(x, F.signed_shift(m.get("s2")))
        m.sticky("srFPCnvFx2Fl", flags & m.get("crFPCnvFx2FlMask"))
    r, flags = N.FUNCTIONS[i.name.split("_")[0].lower()](x)
    m.sticky("srFPNlf", flags & m.get("crFPNlfMask"))
    if "_mOptConvDel" in i.name:  # flt2fx, s3: the fp32 result to an int32 with s3 fraction bits
        r, flags = F.fix_from_fp32(r, F.signed_shift(m.get("s3")))
        m.sticky("srFPCnvFl2Fx", flags & m.get("crFPCnvFl2FxMask"))
    m[i.d0] = r


@op("VEXP2", "VTANH")
def vector(m: Machine, i: Ins) -> None:
    m[i.dst] = (V.vexp2 if i.name == "VEXP2" else V.vtanh)(m.get(i.src, np.uint32))
