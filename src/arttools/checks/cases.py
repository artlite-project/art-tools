"""Makes any def runnable in a full-state test: operands, pointers whose accesses stay in the test's memory window, sp.

    c = Case(name, ops)          # ops: a dict of operands, or None for random ones (rng)
    c.prepare(states, k0)        # sets the registers its address needs; states[i] is test k0 + i of the batch
    c.snippet(k, body)           # the code of test k: what sp needs around ``body`` (a list for isa.program; default: the
                                 # instruction alone)

``runnable(name)``: false for what needs a neighbour or another harness: streams, cascades, locks, control flow, the
tile-register accesses (.tm), done, events and the hidden forms that read what an earlier instruction left."""

from __future__ import annotations

import re

import numpy as np

from .. import isa
from ..isa.state import BLOCK, MEM, nbytes, put, window

I, INS = isa.I, isa.INS

FLOW = {"JL_alumv_or", "JL_lng", "JNZ", "JNZD", "JZ", "J_alumv_or", "J_lng", "RET"}


def family_of_special(name: str) -> str | None:
    d = INS[name]
    asm = d["asm"]
    if name in FLOW:
        return "flow"
    if re.search(r"\bms\b|\bss\b", asm):
        return "stream"
    if re.search(r"\bscd\b|\bmcd\b", asm):
        return "cascade"
    if d["mnemonic"].startswith(("acq", "rel")):
        return "lock"
    if ".tm" in d["mnemonic"]:
        return "tm"
    if d["mnemonic"] == "done" or d["mnemonic"].startswith("event"):
        return "event"
    return None


def runnable(name: str) -> bool:
    return family_of_special(name) is None and not INS[name].get("history")


RUNNABLE = [n for n in INS if runnable(n)]


class Case:
    def __init__(self, name: str, ops: dict | None = None, rng: np.random.Generator | None = None):
        self.name = name
        self.rng = rng or np.random.default_rng(0)
        while ops is None:  # (sp and the loop registers as plain operands break the test's own code)
            ops = isa.random_ops(name, self.rng)
            ops = None if {"sp", "lc", "ls", "le", "CORE_ID"} & {str(v) for v in ops.values()} else ops
        self.ops = ops
        self.ins = I(name, **self.ops)
        self.ops = self.ins.ops
        self.asm = INS[name]["asm"]
        self.mem = bool({"mayLoad", "mayStore"} & set(INS[name]["flags"])) or (INS[name]["slot"] in ("lda", "ldb", "st") and "ptr" in self.ops)
        self.sp = "[sp" in self.asm
        self.target: np.ndarray | None = None

    def prepare(self, s: np.ndarray, k0: int = 0, *, align: int = 64) -> np.ndarray:
        n = len(s)
        w = window(k0 + np.arange(n))
        rng = self.rng
        a = w + align * rng.integers(-(-64 // align), (MEM - 256) // align, n)  # (the address it accesses)
        self.target = a
        o = self.ops
        if not self.mem:
            return s
        if self.sp:
            return s
        if self.name.startswith("VLDB_4x"):  # (addresses in the lanes of a vector)
            lanes = w[:, None] + 64 * rng.integers(0, 12, (n, 16))
            put(s, str(o["src"]), lanes.astype(np.uint32)[:, :nbytes(str(o["src"])) // 4])
            return s
        ptr = str(o.get("ptr", "p2"))
        m = re.search(r"\[(.*)", self.asm)
        assert m, self.asm
        txt = m[0]
        if ptr in ("p0", "p1") and "fifo_reg" in o:
            put(s, ptr, a)
            put(s, str(o["pos"]), rng.integers(0, 128, n))
            return s
        if ptr == "p2" and "sf" in txt:
            put(s, ptr, a)
            put(s, "r26", rng.integers(0, 128, n))
            return s
        if "$dj]" in txt:
            d = 64 * rng.integers(-32, 32, n)
            put(s, str(o["dj"]), d)  # (dj reads back sign-extended)
            a = a - d
        elif "$imm]" in txt:
            a = a - int(o["imm"])
        put(s, ptr, a & 0xFFFFF)
        return s

    @property
    def pointer(self) -> str | None:
        """The register of the memory operand's pointer."""
        if not self.mem or self.sp:
            return None
        ptr = self.ops.get("ptr")
        return str(ptr) if ptr else "p2" if "p2, sf" in self.asm else None

    def snippet(self, k: int, body: list | None = None) -> bytes:
        body = [self.ins] if body is None else body
        end = window(k) + BLOCK
        if self.sp:
            if INS[self.name]["mnemonic"].startswith("padd"):
                return isa.program([*body, 6, I("MOV_alu_mv_mv_mv_scl", dst="r31", src="sp"), 1, I("MOVXM", dst="sp", i=end)], pad=False)
            t = self.target[k % len(self.target)] if self.target is not None else window(k) + 256
            return isa.program([I("MOVXM", dst="sp", i=int(t) - int(self.ops["imm"])), 2, *body, 20, I("MOVXM", dst="sp", i=end), 1], pad=False)
        return isa.program(body, pad=False)
