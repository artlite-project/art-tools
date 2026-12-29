"""Scalar moves, pointer arithmetic and the scalar loads and stores of the lda and st slots."""

from __future__ import annotations

import numpy as np

from .. import isa
from ..isa.state import get, put
from . import addressing
from .machine import op, setup


def core_id(place: np.ndarray) -> np.ndarray:
    """CORE_ID of the core that runs the test at a place (``arttools.npu.rig``: core c is column c // 4, row 2 + c % 4; 16 tests each)."""
    c = place % 512 // 16
    return (c // 4) << 16 | 2 + c % 4


MOVES = [n for n in isa.INS if n.startswith(("MOV_alu_mv_mv_mv_e_", "MOV_d")) or n in ("MOV_alu_mv_mv_mv_scl", "MOVS", "MOVX_mvx_cr_r")]
IMMEDIATES = {"MOVA": "i", "MOVXM": "i", "MOVX_alu_cg": "i", "MOV_alu_mv_mv_mv_cg": "i", "MOVX_mvx_cr_imm": "src"}


@op(*MOVES)
def mov(m, i):
    m[i.dst] = core_id(m.place) if i.src == "CORE_ID" else m.get(i.src)


@op("MOV_alu_mv_mv_mv_cntr2l")
def mov_cntr(m, i):
    """The tile's 64-bit cycle counter, which is not part of a state: the caller sets ``m.cycles`` (uint64 [n])."""
    m[i.dst] = np.broadcast_to(np.asarray(getattr(m, "cycles", 0), np.uint64), (m.n,))


@op(*IMMEDIATES)
def mov_imm(m, i):
    m[i.dst] = np.full(m.n, getattr(i, IMMEDIATES[i.name]), np.int64)


@op("ADD_NC_mv_add_rr", "ADD_NC_mv_add_ri")
def add_nc(m, i):
    b = m.get(i.s1).astype(np.int64) if i.name == "ADD_NC_mv_add_rr" else i.imm
    m[i.dst] = m.get(i.s0).astype(np.int64) + b


# --- pointer arithmetic ---------------------------------------------------------------------------------------------------

def _names(rx: str) -> list[str]:
    import re
    return [n for n in isa.INS if re.fullmatch(rx, n)]


@op(*_names(r"PADD[ABS]_pstm_nrm(_imm)?"))
def padd(m, i):
    addressing.advance_1d(m, i.ptr, i.imm if i.name.endswith("_imm") else i.mod)


@op(*_names(r"PADD[ABS]_2D"))
def padd_2d(m, i):
    addressing.advance_2d(m, i.ptr, i.mod)


@op(*_names(r"PADD[ABS]_3D"))
def padd_3d(m, i):
    addressing.advance_3d(m, i.ptr, i.mod)


@op("PADDXM_pstm_sp", "PADDXM_pstm_sp_imm")
def padd_sp(m, i):
    b = i.imm if i.name.endswith("_imm") else m.get(i.mod).astype(np.int64)
    m["sp"] = m.sp + b


# --- loads and stores -----------------------------------------------------------------------------------------------------

LOADS = _names(r"LDA_(dms_lda|dmv_lda_q|s8|u8|s16|u16)_(idx|idx_imm|pstm_nrm|pstm_nrm_imm|spill)|LDA_(2D|3D)_.*")
STORES = _names(r"ST_(dms_sts|dmv_sts_q|s8|s16)_(idx|idx_imm|pstm_nrm|pstm_nrm_imm|spill)|ST_(2D|3D)_.*")
EXTEND = {"s8": np.int8, "u8": np.uint8, "s16": np.int16, "u16": np.uint16}


def _kind(name: str) -> str:
    """s8 ... u16, s for a 32-bit scalar, q for a 128-bit register."""
    k = name.split("_")
    if k[1] in ("2D", "3D"):
        k = k[1:]
    return {"dms": "s", "dmv": "q"}.get(k[1], k[1])


def _bytes(kind: str) -> int:
    return {"s": 4, "q": 16, "s8": 1, "u8": 1, "s16": 2, "u16": 2}[kind]


def _address(m, i, size: int) -> np.ndarray:
    """The access address, the low bits that the size ignores cleared."""
    if i.name.endswith("_spill"):
        a = m.sp + i.imm
    elif i.name.endswith("_idx"):
        a = addressing.pointer(m, i.ptr) + m.get(i.dj).astype(np.int32).astype(np.int64)
    elif i.name.endswith("_idx_imm"):
        a = addressing.pointer(m, i.ptr) + i.imm
    else:
        a = addressing.pointer(m, i.ptr)
    m.raw = a & addressing.MASK  # (pipeline.py: a store that meets a part-word store uses all of it)
    return m.raw & -size


def _advance(m, i) -> None:
    if "_2D" in i.name:
        addressing.advance_2d(m, i.ptr, i.mod)
    elif "_3D" in i.name:
        addressing.advance_3d(m, i.ptr, i.mod)
    elif i.name.endswith("_pstm_nrm"):
        addressing.advance_1d(m, i.ptr, i.mod)
    elif i.name.endswith("_pstm_nrm_imm"):
        addressing.advance_1d(m, i.ptr, i.imm)


@op(*LOADS)
def load(m, i):
    kind = _kind(i.name)
    data = m.load(_address(m, i, _bytes(kind)), _bytes(kind))
    _advance(m, i)
    if kind == "q":
        m[i.dst] = data
    else:
        v = np.ascontiguousarray(data).view(EXTEND.get(kind, np.uint32))[:, 0]
        m[i.dst] = v.astype(np.int64)


@op(*STORES)
def store(m, i):
    kind = _kind(i.name)
    size = _bytes(kind)
    a = _address(m, i, size)
    v = m.get(i.src)
    data = np.ascontiguousarray(v.astype(np.uint32)[:, None] if kind != "q" else v).view(np.uint8)[:, :size]
    _advance(m, i)
    m.store(a, data)


# --- the tests' inputs ----------------------------------------------------------------------------------------------------

LIMITS = np.array([0, 1, 2, 3, 4, 7, 0x7FFFF, 0x80000, 0x80001, 0xFFFFE, 0xFFFFF], np.int64)


def _counters(case, s: np.ndarray, rng: np.random.Generator, k: int) -> None:
    """Register set k: size and counter around each other, in 3 tests of 4."""
    n = len(s)
    size = np.where(rng.random(n) < 0.7, LIMITS[rng.integers(0, len(LIMITS), n)], rng.integers(0, 1 << 20, n))
    count = (size + rng.integers(-2, 3, n)) & addressing.MASK
    keep = rng.random(n) < 0.25
    put(s, f"dn{k}", np.where(keep, get(s, f"dn{k}"), size))
    put(s, f"dc{k}", np.where(keep, get(s, f"dc{k}"), count))


def _dimensions(case, s: np.ndarray, rng: np.random.Generator) -> None:
    if "_2D" in case.name:
        _counters(case, s, rng, int(case.ops["mod"][1]))
    elif "_3D" in case.name:
        k = int(case.ops["mod"][1])
        _counters(case, s, rng, k)
        _counters(case, s, rng, k + 4)


@setup(*_names(r"PADD[ABS]_.*"))
def pointers(case, s: np.ndarray, rng: np.random.Generator) -> None:
    """Pointers anywhere in the 20 bits (nothing is accessed), many next to the wrap."""
    n = len(s)
    v = np.where(rng.random(n) < 0.3, rng.integers(-600, 600, n) & addressing.MASK, rng.integers(0, 1 << 20, n))
    put(s, case.ops["ptr"], np.where(rng.random(n) < 0.2, get(s, case.ops["ptr"]), v))
    _dimensions(case, s, rng)


@setup(*LOADS, *STORES)
def addresses(case, s: np.ndarray, rng: np.random.Generator) -> None:
    """Addresses at every byte offset (3 tests of 4), index registers over their whole range with the sum kept in the window,
    counters around their sizes."""
    n = len(s)
    off = np.where(rng.random(n) < 0.25, 0, rng.integers(0, 128, n))
    if case.sp:
        case.target = case.target + off
        return
    ptr = case.ops.get("ptr")
    a = get(s, ptr).astype(np.int64) + off
    if case.name.endswith("_idx"):
        dj = case.ops["dj"]
        old = get(s, dj).astype(np.int32).astype(np.int64)
        new = np.where(rng.random(n) < 0.5, old + rng.integers(-64, 64, n), rng.integers(-(1 << 19), 1 << 19, n))
        new = ((new + (1 << 19)) & addressing.MASK) - (1 << 19)
        a += old - new
        put(s, dj, new)
    put(s, ptr, a & addressing.MASK)
    _dimensions(case, s, rng)
