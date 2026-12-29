"""The loads and stores that convert on the way: vlda.ups, vldb.unpack, vlda.conv, vst.srs, vst.pack, vst.conv,
vst.push.conv, vst.flush.conv.

Each of the first six is the plain access of ``memory.py`` (the same addressing forms; an access of 32 or 64 bytes ignores the low
5 or 6 address bits) composed with the conversion of ``integer_formats.py`` or ``float_formats.py``, under the control registers of the plain conversion
instruction. The access is half as wide as the register (a quarter for ``4x``). A block-float push is the conversion of
``float_formats.py`` and the push of ``fifo.py``, the flush that of ``memory.py``."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np

from .. import isa
from ..isa.state import get, nbytes, put
from . import addressing, fifo, float_formats, integer_formats
from .convert_float import raise_flags
from .machine import Ins, Machine, op, setup
from .memory import _write_line, fifo_flush, store_streams
from .moves import addresses as _scalar_addresses

UPS = [n for n in isa.INS if re.match(r"VLDA_(2D_|3D_)?UPS_", n)]
UNPACK = [n for n in isa.INS if re.match(r"VLDB_(2D_|3D_)?UNPACK_", n)]
LCONV = [n for n in isa.INS if re.match(r"VLDA_(2D_|3D_)?CONV_fp32_bf16_", n)]
SRS = [n for n in isa.INS if re.match(r"VST_(2D_|3D_)?SRS_", n)]
PACK = [n for n in isa.INS if re.match(r"VST_(2D_|3D_)?PACK_", n)]
SCONV = [n for n in isa.INS if re.match(r"VST_(2D_|3D_)?CONV_bf16_fp32_", n)]


def form_of(name: str) -> str:
    """The def's name without the sign suffix: it ends in the addressing form."""
    return re.sub(r"_(ups|unpack|srs|pack)Sign[01]$", "", name)


def factor_of(name: str) -> int:
    """How many times wider the register's lanes are than the memory's (unpack, pack and the bf16 conversions: 2)."""
    return 4 if "_4x_" in name else 2


def width_of(i: Ins) -> int:
    """The bytes of the memory access, 32 or 64: the register's divided by the factor."""
    reg = i.src if i.name.startswith("VST") else i.op if "_CONV_" in i.name else i.dst
    return nbytes(str(reg)) // factor_of(i.name)


def address(m: Machine, i: Ins) -> np.ndarray:
    """The access address, the low bits that the width ignores cleared."""
    f = form_of(i.name)
    if f.endswith("_idx"):
        a = addressing.pointer(m, i.ptr) + m.get(i.dj).astype(np.int32).astype(np.int64)
    elif f.endswith("_idx_imm"):
        a = addressing.pointer(m, i.ptr) + i.imm
    else:
        a = addressing.pointer(m, i.ptr)
    m.raw = a & addressing.MASK  # (pipeline.py: a store that meets a part-word store uses all of it)
    return m.raw & -width_of(i)


def advance(m: Machine, i: Ins) -> None:
    """The pointer (and counter) update of the post-modify, 2D and 3D forms."""
    f = form_of(i.name)
    if "_2D_" in f:
        addressing.advance_2d(m, i.ptr, i.mod)
    elif "_3D_" in f:
        addressing.advance_3d(m, i.ptr, i.mod)
    elif f.endswith("_pstm_nrm"):
        addressing.advance_1d(m, i.ptr, i.mod)
    elif f.endswith("_pstm_nrm_imm"):
        addressing.advance_1d(m, i.ptr, i.imm)


@op(*UPS)
def vlda_ups(m, i):
    data = m.load(address(m, i), width_of(i))
    acc, over = integer_formats.ups_vec(data, factor=factor_of(i.name), mode=m.get("crUPSMode"), shift=m.get(i.su), sat=m.get("crSat"),
                            signed=m.get("upsSign" + i.name[-1]))
    advance(m, i)
    m[i.dst] = acc
    m.sticky("srUPS_of", over)


@op(*UNPACK)
def vldb_unpack(m, i):
    data = m.load(address(m, i), width_of(i))
    out = integer_formats.unpack_vec(data, size=m.get("crUnpackSize"), signed=m.get("unpackSign" + i.name[-1]))
    advance(m, i)
    m[i.dst] = out


@op(*LCONV)
def vlda_conv(m, i):
    data = m.load(address(m, i), width_of(i))
    advance(m, i)
    m[str(i.op)] = float_formats.fp32_from_bf16(np.ascontiguousarray(data).view(np.uint16))


@op(*SRS)
def vst_srs(m, i):
    a = address(m, i)
    out, over = integer_formats.srs_vec(m.get(i.src), factor=factor_of(i.name), mode=m.get("crSRSMode"), shift=m.get(i.su),
                            rnd=m.get("crRnd"), sat=m.get("crSat"), signed=m.get("srsSign" + i.name[-1]))
    advance(m, i)
    m.store(a, out)
    m.sticky("srSRS_of", over)


@op(*PACK)
def vst_pack(m, i):
    a = address(m, i)
    out = integer_formats.pack_vec(m.get(i.src), size=m.get("crPackSize"), sat=m.get("crSat"), signed=m.get("packSign" + i.name[-1]))
    advance(m, i)
    m.store(a, out)


@op(*SCONV)
def vst_conv(m, i):
    a = address(m, i)
    out, flags = float_formats.bf16_from_fp32(m.get(i.src, np.uint32), m.get("crRnd")[:, None])
    advance(m, i)
    m.store(a, out)
    raise_flags(m, "srF2FFlags", "crF2FMask", flags)


# --- block floats into the store FIFO (fifo.py) -----------------------------------------------------------------------------

PUSH_CONV = [n for n in isa.INS if n.startswith("VST_PUSH_") and "_CONV_" in n]
FLUSH_CONV = [n for n in isa.INS if n.startswith("VST_FLUSH_512_CONV_")]


@op(*PUSH_CONV)
def push_conv(m, i):
    """The conversion of vconv.bfp16*, then ``memory.py``'s push of the block's bytes."""
    width = int(i.name.split("_")[2])
    if i.name.endswith("_ebs8"):
        ex = m.get(i.src)  # [n, 72]: x, then e
        mant, exp, flags = float_formats.ebs16_from_ebs8(ex[:, :64].view(np.int8), ex[:, 64:], m.get("crRnd"))
    else:
        mant, exp, flags = float_formats.bfp16_from_fp32(m.get(i.src, np.uint32), m.get("crRnd"), 8 if width == 576 else 16)
    m.bus["conv"] = np.concatenate([mant.view(np.uint8), exp], axis=1)
    ptr, reg = addressing.pointer(m, i.ptr), m.get(i.avail)
    new, line, mask, after, over = fifo.push(m.get(i.fifo_reg), reg, ptr, fifo.pack(mant.view(np.uint8), exp, width))
    _write_line(m, ptr, reg, line, mask)
    addressing.advance_1d(m, i.ptr, width // 8)
    m[i.fifo_reg] = new
    m[i.avail] = after
    m["srFifo_of"] = over.astype(np.uint32)
    raise_flags(m, "srF2BFlags", "crF2BMask", flags)


op(*FLUSH_CONV)(fifo_flush)  # (vst.flush.512.conv is vst.flush.512)


# --- the tests' inputs ----------------------------------------------------------------------------------------------------

@setup(*UPS, *UNPACK, *LCONV, *SRS, *PACK, *SCONV)
def addresses(case, s: np.ndarray, rng: np.random.Generator) -> None:
    """Addresses at every byte offset (3 tests of 4), index registers over their whole range with the sum kept in the window,
    counters around their sizes; shifts that mostly leave a part of the lanes in range."""
    _scalar_addresses(SimpleNamespace(name=form_of(case.name), ops=case.ops, sp=False, target=case.target), s, rng)
    if "su" in case.ops:
        n = len(s)
        put(s, case.ops["su"], np.where(rng.random(n) < 0.5, rng.integers(0, 24, n), get(s, case.ops["su"])).astype(np.uint32))


setup(*PUSH_CONV, *FLUSH_CONV)(store_streams)
