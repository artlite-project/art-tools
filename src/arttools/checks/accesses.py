"""Accesses of a core to its own tile (``lda.tm`` / ``st.tm``, core address 0x80000 + tile offset), to data memory and to its streams, from a script in
its data memory; and control packets.

    with Rig() as rig:
        r = accesses(rig, [[("r", offset), ("w", offset, value), ("lda", core_address), ("wait", passes), *packet(0x1F050, [1])], ...])     # a script per core
        r[0]["v"], r[0]["cycles"], r[0]["n"], r[0]["done"]"""

from __future__ import annotations

import functools

import numpy as np

from .. import isa
from ..isa.data import load
from ..npu.rig import DM, Rig, Writes
from .code import NOP, Code, I, b, movxm

TM = 0x80000  # where a core has its tile's registers
BUS = 0x32038  # Core_Processor_Bus
LIST, OUT, END = 0x0000, 0x8000, 0x7FF0  # data memory: the script of accesses, what they returned, the count
MAX = 1500
EMPTY = 0x5A5AA5A5


@functools.lru_cache(None)
def offsets(*modules: str) -> dict[str, int]:
    """The documented registers of the modules (default: a core tile's two) -> their offsets, "CORE_MODULE:CORE_CONTROL"."""
    return {f"{r['module']}:{r['name']}": int(r["offset"], 16) for r in load("tile_registers") if r["module"] in (modules or ("CORE_MODULE", "MEMORY_MODULE"))}


@functools.lru_cache(None)
def events(module: str) -> dict[str, int]:
    """Event names -> numbers of a module: "core", "memory", "memtile" or "shim"."""
    return {name: int(k) for k, name in load("tile_events")[module].items()}


# --- a core program that runs a script of accesses from its data memory ----------------------------------------------------
# an entry: [handler address, core address, value, 0]; a result: [value read (r1), cycle counter before, after 10 bundles, srSS0 of the last ss]

KINDS = ("r", "w", "lda", "st", "none", "wait", "ms", "ss")


def _ms() -> str:
    return next(n for n, i in isa.INS.items() if i["asm"].startswith("mov  ms, $") and "r28" in i["asm"] and "nb" not in n)


@functools.lru_cache(None)
def interpreter() -> tuple[bytes, dict[str, int]]:
    """p0: the script, p1: the results, r8: the count, p5: where the count is stored after each access."""
    c = Code(0)
    lda = lambda d, p: b(I("LDA_dms_lda_pstm_nrm_imm", dst=d, ptr=p, imm=4))
    st = lambda s, p: b(I("ST_dms_sts_pstm_nrm_imm", src=s, ptr=p, imm=4))
    cntr = lambda d: b(I("MOV_alu_mv_mv_mv_cntr2l", dst=d))
    add = lambda r, k: b(I("ADD_add_r_ri", d0=r, s0=r, imm=k))
    pad = lambda: c.at((c.pc + 15) & ~15)
    c.add(movxm("lc", 0), movxm("le", 0xFFFFF), movxm("ls", 0), movxm("p0", DM + LIST), movxm("p1", DM + OUT), movxm("p5", DM + END), movxm("r8", 0), *[NOP] * 8)
    pad()
    top, tail = c.pc, 0x3000
    c.add(lda("p6", "p0"), lda("p2", "p0"), lda("r2", "p0"), lda("r3", "p0"), movxm("r1", EMPTY), *[NOP] * 8)
    c.add(b(I("J_alumv_or", a="p6")), *[NOP] * 5)
    entry: dict[str, int] = {}

    def handler(name: str, *code: bytes) -> None:
        pad()
        entry[name] = c.pc
        c.add(cntr("l12"), *code, cntr("l13"), b(I("J_lng", i=tail)), *[NOP] * 5)
    handler("r", b(I("LDA_TM_idx_imm", dst="r1", ptr="p2", imm=0)), *[NOP] * 9)
    handler("w", b(I("ST_TM_idx_imm", src="r2", ptr="p2", imm=0)), *[NOP] * 9)
    handler("lda", b(I("LDA_dms_lda_idx_imm", dst="r1", ptr="p2", imm=0)), *[NOP] * 9)
    handler("st", b(I("ST_dms_sts_idx_imm", src="r2", ptr="p2", imm=0)), *[NOP] * 9)
    handler("none", *[NOP] * 10)
    handler("ms", b(I("MOV_alu_mv_mv_mv_scl", dst="r28", src="r3")), NOP, b(I(_ms(), src="r2")), *[NOP] * 9)
    handler("ss", b(I("MOV_nb_lda", dst="r1")), *[NOP] * 9, b(I("MOV_alu_mv_mv_mv_scl", dst="r9", src="srSS0")), NOP)
    pad()  # wait: ``value`` passes of 7 cycles
    entry["wait"] = c.pc
    c.add(cntr("l12"))
    here = c.pc
    c.add(add("r2", -1), b(I("JNZ", s0="r2", i=here)), *[NOP] * 5)
    c.add(cntr("l13"), b(I("J_lng", i=tail)), *[NOP] * 5)
    assert c.pc <= tail
    c.at(tail)
    c.add(st("r1", "p1"), st("r24", "p1"), st("r26", "p1"), st("r9", "p1"), add("r8", 1), NOP, b(I("ST_dms_sts_idx_imm", src="r8", ptr="p5", imm=0)), *[NOP] * 4,
          b(I("J_lng", i=top)), *[NOP] * 5)
    pad()
    entry["end"] = c.pc
    c.add(movxm("r5", 0x444F4E45), NOP, b(I("ST_dms_sts_idx_imm", src="r5", ptr="p5", imm=4)), *[NOP] * 6, b(I("DONE")))
    pad()
    here = c.pc
    c.add(b(I("J_lng", i=here)), *[NOP] * 5)
    return c.build(), entry


def script(entries: list[tuple]) -> np.ndarray:
    """("r", offset), ("w", offset, value): lda.tm / st.tm of a tile offset; ("lda", address), ("st", address, value): the plain load and store of
    a core address; ("wait", passes of 7 cycles); ("ms", word, tlast): a word to the stream output; ("ss",): mov.nb from the stream input."""
    _, entry = interpreter()
    assert len(entries) <= MAX
    out = np.zeros((MAX + 1, 4), np.uint32)
    for i, e in enumerate(entries):
        k = e[0]
        address = e[1] + TM if k in "rw" else e[1] if k in ("lda", "st") else 0
        value = e[1] if k in ("wait", "ms") else e[2] if k in ("w", "st") else 0
        assert 0 <= address < 1 << 20
        out[i] = entry[k], address, value & 0xFFFFFFFF, e[2] if k == "ms" else 0
    out[len(entries)] = entry["end"], 0, 0, 0
    return out


def accesses(rig: Rig, scripts: list[list[tuple]], *, cycles: int = 0, setup: Writes | None = None,
             leave: bool = False, late: Writes | None = None, after: Writes | None = None) -> list[dict]:
    """Runs a script per core (at most 32). Per core: {"v": values, "cycles": per access, "n": entries it got through, "done"}."""
    code, _ = interpreter()
    data = np.zeros((len(scripts), OUT + 16 * MAX), np.uint8)
    for k, s in enumerate(scripts):
        data[k, LIST:LIST + 16 * (MAX + 1)].view(np.uint32)[:] = script(s).reshape(-1)
    data[:, OUT:].view(np.uint32)[:] = EMPTY
    need = max(sum(7 * e[1] + 60 if e[0] == "wait" else 60 for e in s) for s in scripts) + 2000
    cycles = cycles or 1 << max(14, need.bit_length())
    o = rig.run([code] * len(scripts), data, out_len=OUT + 16 * MAX, cycles=cycles, setup=[(-1, BUS, 1), *(setup or [])], leave=leave, late=late, after=after)
    out = []
    for k, s in enumerate(scripts):
        w = o[k].view(np.uint32)
        n, mark = int(w[END // 4]), int(w[END // 4 + 1])
        r = w[OUT // 4:OUT // 4 + 4 * len(s)].reshape(-1, 4)
        out.append({"v": r[:, 0].tolist(), "cycles": (r[:, 2] - r[:, 1]).tolist(), "ss": r[:, 3].tolist(), "n": n, "done": mark == 0x444F4E45})
    return out


# --- control packets ----------------------------------------------------------------------------------------------------------

def odd(w: int) -> int:
    return w | (1 ^ (w & 0x7FFFFFFF).bit_count() & 1) << 31


def stream_header(ident: int = 0, *, kind: int = 0, place: int = 0) -> int:
    """place: the sender's (column << 5 | row) << 16."""
    return odd(ident | kind << 12 | place << 16)


def packet(address: int, data: list[int] | int, *, op: int = 0, back: int = 0, ident: int = 0) -> list[tuple]:
    """The entries that send one control packet; ``data``: 1 to 4 words to write (op 0), or the number of words to read (op 1)."""
    n = data if isinstance(data, int) else len(data)
    words = [stream_header(ident), odd(address | (n - 1) << 20 | op << 22 | back << 24), *([] if isinstance(data, int) else data)]
    return [("ms", w, int(i + 1 == len(words))) for i, w in enumerate(words)]


LOOP = [(-1, 0x3F00C, 0x80000000), (-1, 0x3F000, 0x80000003), (-1, 0x3F100, 0x80000000), (-1, 0x3F10C, 0x80000000)]  # core -> own TileControl -> core
