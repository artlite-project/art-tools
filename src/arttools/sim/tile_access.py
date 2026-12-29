"""``lda.tm`` and ``st.tm``: the registers of the core's own tile, over its processor bus.

The address is 0x80000 + the register's offset in the tile's address map. What the registers are is up to the machine: ``Machine.tile``
is a dict offset -> uint32 [n], and ``pipeline.py`` adds the running timer. The bus is on (bit 0 of Core_Processor_Bus,
0x32038): with the bus off the core stops at the instruction until the host switches the bus on or resets the core.

The bus has one set of address lines: an ``lda.tm`` and an ``st.tm`` in one bundle both use the OR of their addresses (``m.tile_lines``)."""

from __future__ import annotations

import numpy as np

from .. import isa
from . import addressing
from .machine import op

TM = 0x80000
LOADS = [n for n in isa.INS if n.startswith("LDA_TM_")]
STORES = [n for n in isa.INS if n.startswith("ST_TM_")]


def address(m, i) -> np.ndarray:
    """What an instruction alone puts on the address lines."""
    p = addressing.pointer(m, i.ptr)
    if i.name.endswith("_idx"):
        p = p + m.get(i.dj).astype(np.int32).astype(np.int64)
    elif i.name.endswith("_idx_imm"):
        p = p + i.imm
    return p & addressing.MASK


def _access(m, i) -> np.ndarray:
    """The register's offset in the tile; steps the pointer and the counters."""
    p = address(m, i) if m.tile_lines is None else m.tile_lines
    if i.name.endswith(("_idx", "_idx_imm")):
        pass
    elif i.name.endswith("_2D"):
        addressing.advance_2d(m, i.ptr, i.mod)
    elif i.name.endswith("_3D"):
        addressing.advance_3d(m, i.ptr, i.mod)
    else:
        addressing.advance_1d(m, i.ptr, i.imm if i.name.endswith("_imm") else i.mod)
    return p - TM


@op(*LOADS)
def lda_tm(m, i):
    m[i.dst] = m.tile_load(_access(m, i))


@op(*STORES)
def st_tm(m, i):
    v = m.get(i.src)
    m.tile_store(_access(m, i), v)
