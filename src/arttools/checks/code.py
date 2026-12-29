"""Programs for the checks: bundles at chosen addresses (``Code``), and programs that leave a trace of the bundles they run.

    code = assemble([movx("p7", DM), 8, I(COUNTER, dst="l0"), [a, b], 3, *END])   # a program from address 0: instructions, bundles, numbers of cycles
    c = Code(0); c.add(movxm("p1", DM), NOP, b(ins1, ins2)); c.at(0x400); ...; c.build()       # bundles at addresses

A traced bundle holds ``st <reg of k>, [p0], #4`` in its st slot: the registers below are preloaded with the numbers 1..48,
so the trace is the sequence of the bundles that ran. ``Code`` places bundles at chosen program addresses (gaps are 2-byte
NOPs); ``program`` puts the preamble in front and an epilogue behind that stores lc, ls, le, lr; ``run`` returns both."""

from __future__ import annotations

import functools

import numpy as np

from .. import isa
from ..isa import I
from ..npu.rig import CORES, DM, Rig, Writes

COUNTER = "MOV_alu_mv_mv_mv_cntr2l"  # mov l, cntr
STORE = "ST_dms_sts_pstm_nrm_imm"  # st r, [p], #imm
MOVE = "MOV_alu_mv_mv_mv_scl"  # mov of a scalar register
END = [10, I("DONE"), 16]  # the end of a program for ``assemble``
WAYS = {"own": (0x70000, 0, 0), "south": (0x40000, 0, -1), "west": (0x50000, -1, 0), "north": (0x60000, 0, 1)}  # address, columns, rows to the neighbour
IDS = [f"r{i}" for i in range(24)] + [f"{c}{i}" for c in ("m", "dj", "dn") for i in range(8)]  # trace ids 1..48
TRACE, REGS_AT, TRACE_WORDS = 0x1000, 0x3000, 1024
BODY, EXIT = 0x400, 0x3000  # program addresses: the test's code, the epilogue (a jump or fall-through reaches it)
NOP = isa.bundle([I("NOP")])


def movx(dst: str, value: int) -> I:
    """movxm, as an instruction."""
    return I("MOVXM", dst=dst, i=value)


def assemble(items: list) -> bytes:
    """``isa.program`` from address 0, filled up to 16 bytes."""
    code = isa.program(items, pad=False)
    return code + bytes(-len(code) % 16)


def neighbour(k: int, way: str) -> int | None:
    """The core whose memory core k reaches in that direction, None at the array's edge."""
    c, r = CORES[k]
    _, dc, dr = WAYS[way]
    return CORES.index((c + dc, r + dr)) if (c + dc, r + dr) in CORES else None


def mark(k: int, *others: I, size: int = 0) -> bytes:
    """The bundle that records k (1..48), with ``others`` in its other slots."""
    return isa.bundle([I("ST_dms_sts_pstm_nrm_imm", src=IDS[k - 1], ptr="p0", imm=4), *others], size)


@functools.lru_cache(None)
def movxm(dst: str, i: int) -> bytes:
    return isa.bundle([I("MOVXM", dst=dst, i=((i + (1 << 31)) & 0xFFFFFFFF) - (1 << 31))])


def b(*ins: I, size: int = 0) -> bytes:
    return isa.bundle(list(ins), size) if ins else NOP


class Code:
    """Bundles at program addresses. ``at(a)`` moves the cursor, ``add`` appends and returns the bundle's address."""

    def __init__(self, at: int = BODY):
        self.chunks: dict[int, bytes] = {}
        self.pc = at

    def at(self, address: int) -> None:
        self.pc = address

    def add(self, *bundles: bytes | int) -> int:
        """Bundles (bytes) or a number of 2-byte NOPs; returns the address of the first."""
        start = self.pc
        for x in bundles:
            y = NOP * x if isinstance(x, int) else x
            if y:
                self.chunks[self.pc] = y
                self.pc += len(y)
        return start

    def build(self) -> bytes:
        out = bytearray()
        for a in sorted(self.chunks):
            assert a >= len(out) and (a - len(out)) % 2 == 0, f"overlap or odd gap at {a:#x} (have {len(out):#x})"
            out += NOP * ((a - len(out)) // 2)
            out += self.chunks[a]
        out += bytes(-len(out) % 16)
        return bytes(out)


def preamble(regs: dict[str, int] | None = None) -> list[bytes]:
    """Loop registers off, the trace pointer, the id registers, ``regs``."""
    p = [movxm("lc", 0), movxm("le", 0xFFFFF), movxm("ls", 0), movxm("p0", DM + TRACE), movxm("p1", DM + REGS_AT)]
    p += [movxm(r, k + 1) for k, r in enumerate(IDS)]
    p += [movxm(r, v) for r, v in (regs or {}).items()]
    return p


def epilogue(end: str = "done") -> list[bytes]:
    """lc, ls, le, lr, r24..r31, p2 and srCarry to [p1], then the end mark 0x444F4E45."""
    st = lambda r: b(I("ST_dms_sts_pstm_nrm_imm", src=r, ptr="p1", imm=4))
    mov = lambda d, s: b(I("MOV_alu_mv_mv_mv_scl", dst=d, src=s))
    out = [NOP] * 8
    out += [mov("r0", "lc"), mov("r1", "ls"), mov("r2", "le"), mov("r3", "lr"), mov("r4", "srCarry")]
    out += [NOP] * 2
    out += [st(f"r{i}") for i in range(5)] + [st(f"r{i}") for i in range(24, 32)]
    out += [movxm("r5", 0x444F4E45), NOP, st("r5")]
    out += [NOP] * 4
    if end == "done":
        out += [b(I("DONE"))]
    return out


def program(code: Code, regs: dict[str, int] | None = None, *, lead: list[bytes] | None = None) -> bytes:
    """preamble, a jump to BODY, the code, the epilogue at EXIT (the code jumps or falls into it) and a jump to itself.
    ``lead``: bundles between the preamble and the jump."""
    c = Code(0)
    c.add(*preamble(regs), *(lead or []))
    c.add(b(I("J_lng", i=BODY)), *[NOP] * 5)
    assert c.pc <= BODY, hex(c.pc)
    c.chunks.update(code.chunks)
    c.at(EXIT)
    c.add(*epilogue())
    here = (c.pc + 15) & ~15
    c.at(here)
    c.add(b(I("J_lng", i=here)), *[NOP] * 5)
    return c.build()


def run_traced(programs: list[bytes], *, cycles: int = 1 << 14, setup: Writes | None = None,
        rig: Rig | None = None, empty: int = 0, late: Writes | None = None) -> list[dict]:
    """Per program: {"trace": [ids], "lc", "ls", "le", "lr", "carry", "r": [r24..r31], "done": bool}."""
    n = len(programs)
    data = np.zeros((n, REGS_AT + 64), np.uint8)
    data[:, TRACE:TRACE + 4 * TRACE_WORDS].view(np.uint32)[:] = empty  # the trace ends at the first word still ``empty``
    out_len = REGS_AT + 64
    out = []
    raw = []
    if rig is None:
        with Rig() as r:  # (one block: callers keep a call to a few hundred programs)
            raw = [r.run(programs[i:i + 32], data[i:i + 32], out_len=out_len, cycles=cycles, setup=setup, late=late) for i in range(0, n, 32)]
    else:
        raw = [rig.run(programs[i:i + 32], data[i:i + 32], out_len=out_len, cycles=cycles, setup=setup, late=late) for i in range(0, n, 32)]
    for o in raw:
        for row in o:
            w = row.view(np.uint32)
            t = w[TRACE // 4:TRACE // 4 + TRACE_WORDS]
            z = np.flatnonzero(t == empty)
            t = t[:z[0] if z.size else len(t)]
            g = w[REGS_AT // 4:]
            out.append({"trace": t.tolist(), "lc": int(g[0]), "ls": int(g[1]), "le": int(g[2]), "lr": int(g[3]), "carry": int(g[4]),
                        "r": g[5:13].tolist(), "done": int(g[13]) == 0x444F4E45})
    return out
