"""The accumulator instructions whose second accumulator input is the cascade: vadd, vsub, vaddmac and vaddmsc (integer,
bf16 and block floating point) with ``scd[r31]`` and ``scd[r31++]``.

Each is the register form (``mac_integer.py``, ``mac_float.py``, ``mac_bfp.py``) with a second input made of the 512-bit cascade word:

    k = r31;  take = crSCDEn and k < 4                  # all 32 bits of r31
    word = the next cascade word if take else 0         # waits for it
    acc2 = 0 (2048 bits);  if take: acc2[512 * k : 512 * k + 512] = word
    r31++: r31 = (k + 1) mod 2**32, also when nothing is taken

``second(m, i)`` gives that input; configuration, zero_acc, the negate bits and the flags act on it as on a register."""

from __future__ import annotations

import numpy as np

from .. import isa
from ..isa.state import get, put
from . import mac_integer
from . import streams as sm
from .float_sum import f32_term
from .mac_bfp import multiply_add as bfp_multiply_add
from .mac_float import bit, finish, first_acc, pair_carry
from .mac_float import products as bf16_products
from .machine import Ins, Machine, op

SCD = ("add_scd", "add_scd_incr")
INT_MAC = sorted(n for n in isa.INS if n.startswith(("VADDMAC_vmac_cm2_add_scd", "VADDMSC_vmac_cm2_add_scd")))
BF16_MAC = sorted(n for n in isa.INS if n.startswith(("VADDMAC_f_vaddmac_bf_vmac_cm2_add_scd", "VADDMSC_f_vaddmac_bf_vmac_cm2_add_scd")))
BFP_MAC = sorted(n for n in isa.INS if n.startswith(("VADDMAC_f_vaddmac_bfp_vmac_cm2_add_scd", "VADDMSC_f_vaddmac_bfp_vmac_cm2_add_scd")))
INT_ADD = [f"{o}_vmac_cm2_{s}" for o in ("VADD", "VSUB") for s in SCD]
F_ADD = [f"{o}_f_vmac_cm2_{s}" for o in ("VADD", "VSUB") for s in SCD]
DEFS = INT_MAC + BF16_MAC + BFP_MAC + INT_ADD + F_ADD


def twin(name: str) -> str:
    """The register form of a def."""
    return name.replace("cm2_add_scd_incr", "cm2_add_reg").replace("cm2_add_scd", "cm2_add_reg")


def incremented(i: Ins) -> bool:
    return i.name.endswith("_incr") or "_add_scd_incr_" in i.name


def second(m: Machine, i: Ins) -> np.ndarray:
    """The second accumulator input (uint32 [n, 64]); takes the word."""
    index = m.get(i.r if incremented(i) else i.c, np.uint32)
    word = sm.receive(m, index < 4)
    return np.ascontiguousarray(sm.expand(word, index, 256)).view(np.uint32)


def advance(m: Machine, i: Ins) -> None:
    """The r31++ of an instruction: called last, the instruction reads r31 (which may be its configuration) before."""
    if incremented(i):
        m[i.r_out] = m.get(i.r, np.uint32) + np.uint32(1)


def turned(a: np.ndarray, where: np.ndarray) -> np.ndarray:
    return np.where(where[:, None], -a, a)


def lanes(words: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """``mac_integer.accumulator`` for words that are in no register."""
    w = np.ascontiguousarray(words)
    wide = (conf & 2).astype(bool)[:, None]
    return np.where(wide, np.concatenate([w.view(np.int64), np.zeros((len(w), 32), np.int64)], 1), w.view(np.int32).astype(np.int64))


def minus(i: Ins) -> bool:
    return i.name.startswith(("VSUB", "VADDMSC"))


@op(*INT_MAC)
def vaddmac(m: Machine, i: Ins) -> None:
    conf = m.get(i.acc, np.uint32).astype(np.int64)
    x = np.zeros((m.n, 128), np.uint8)
    v = m.get(i.s1)
    x[:, :v.shape[1]] = v
    p, over = mac_integer.products(conf, x, mac_integer._operand(m, i.s2))
    a = mac_integer.accumulator(m, i.acc1, conf, shift=True)
    b = lanes(second(m, i), conf)
    r = (-p if minus(i) else p) + turned(a, conf >> 12 & 1 == 1) + turned(b, conf >> 13 & 1 == 1)
    mac_integer.write_accumulator(m, i.dst, conf, r)
    if i.s2.startswith("q"):
        m.sticky("srSparse_of", over)
    advance(m, i)


@op(*INT_ADD)
def add_sub(m: Machine, i: Ins) -> None:
    conf = m.get(i.acc, np.uint32).astype(np.int64)
    a = mac_integer.accumulator(m, i.acc1, conf, shift=True)
    b = lanes(second(m, i), conf)
    mac_integer.write_accumulator(m, i.dst, conf, turned(a, conf >> 12 & 1 == 1) + turned(b, (conf >> 13 & 1) != minus(i)))
    advance(m, i)


@op(*BF16_MAC)
def vaddmac_bf16(m: Machine, i: Ins) -> None:
    conf = m.get(i.acc)
    first = f32_term(first_acc(m, i.acc1, conf), bit(conf, 12))
    products = bf16_products(m, i, conf, minus(i))
    terms = [first, f32_term(second(m, i), bit(conf, 13)), *products]
    finish(m, i.dst, pair_carry(terms, conf), conf)
    advance(m, i)


@op(*BFP_MAC)
def vaddmac_bfp(m: Machine, i: Ins) -> None:
    bfp_multiply_add(m, i, second(m, i))
    advance(m, i)


@op(*F_ADD)
def add_sub_f(m: Machine, i: Ins) -> None:
    conf = m.get(i.acc)
    first = f32_term(first_acc(m, i.acc1, conf), bit(conf, 12))
    finish(m, i.dst, [first, f32_term(second(m, i), bit(conf, 13) ^ minus(i))], conf)
    advance(m, i)


# --- test values ------------------------------------------------------------------------------------------------------

def index_values(rng: np.random.Generator, n: int) -> np.ndarray:
    """r31: mostly a quarter of the accumulator, sometimes past it."""
    pick = rng.random(n)
    v = rng.integers(0, 4, n)
    v = np.where(pick > 0.8, rng.integers(4, 9, n), v)
    v = np.where(pick > 0.9, 1 << rng.integers(2, 32, n), v)
    return np.where(pick > 0.96, rng.integers(0, 1 << 32, n), v).astype(np.uint32)


class _Ops:
    def __init__(self, ops: dict):
        self.ops = ops


def shape_conf(name: str, ops: dict, s: np.ndarray, rng: np.random.Generator) -> None:
    """The register form's test shaping (configuration words, exponents), then crSCDEn mostly on and r31 mostly a quarter.
    Float adds have no register setup: there half the tests have few control bits and nearby exponents."""
    from .machine import SETUP
    t = twin(name)
    if t in SETUP:
        SETUP[t](_Ops(ops), s, rng)
    elif name in F_ADD:
        n = len(s)
        conf = rng.integers(0, 1 << 32, n)
        conf = np.where(rng.random(n) < 0.6, conf & 0x3407, conf)
        put(s, ops["acc"], conf.astype(np.uint32))
        near = np.flatnonzero(rng.random(n) < 0.6)
        u = s[near]
        exp = rng.integers(20, 235, (len(u), 1)) + rng.integers(-4, 5, (len(u), 64))
        v = rng.integers(0, 2, (len(u), 64)) << 31 | exp << 23 | rng.integers(0, 1 << 23, (len(u), 64)) & -(1 << rng.integers(0, 23, (len(u), 64)))
        put(u, ops["acc1"], v.astype(np.uint32))
        s[near] = u
    put(s, "crSCDEn", (rng.random(len(s)) < 0.85).astype(np.uint32))
    if ops.get("acc") != "r31":
        put(s, "r31", index_values(rng, len(s)))


def near_word(name: str, ops: dict, s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For the float defs: a cascade word [n, 64] of fp32 numbers near the first accumulator's quarter that r31 selects (its
    lanes, with a few bits changed, some negated), for half of the tests; random bytes otherwise."""
    n = len(s)
    word = rng.integers(0, 1 << 32, (n, 16), np.uint32)
    if "_f_" not in name:
        return np.ascontiguousarray(word).view(np.uint8)
    acc = get(s, ops["acc1"], np.uint32)
    quarter = np.minimum(get(s, "r31"), 3).astype(np.int64)
    a = np.take_along_axis(acc, (16 * quarter)[:, None] + np.arange(16), 1)
    a = a ^ (rng.integers(0, 2, (n, 16)) << 31).astype(np.uint32)
    a ^= (rng.integers(0, 1 << 23, (n, 16)) >> rng.integers(0, 24, (n, 16))).astype(np.uint32)
    a = (a.astype(np.int64) + (rng.integers(-3, 4, (n, 16)) << 23) & 0xFFFFFFFF).astype(np.uint32)
    special = rng.choice(np.array([0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 1, 0x80000001, 0x007FFFFF, 0x00800000, 0x7F7FFFFF], np.uint32), (n, 16))
    a = np.where(rng.random((n, 16)) < 0.03, special, a)
    word = np.where(rng.random((n, 1)) < 0.6, a, word)
    return np.ascontiguousarray(word).view(np.uint8)
