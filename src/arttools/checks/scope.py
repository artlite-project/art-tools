"""A logic analyser made of the tile's own parts: the trace units of the core and of the memory module stream their events through the tile's own switch into S2MM 0
and the tile's own data memory. No other tile and no design change is needed; MM2S 0, S2MM 1 and MM2S 1 stay free for a test.

    r = scope(rig, bodies, core_events=[...8], mem_events=[...8], setup=[...])   # bodies: per core a list of bundles (``code.b``, ``movxm``, ``NOP``)
    r[k]["core"], r[k]["mem"]: {event slot: [cycles in which it was active]}, both on the time of ``mov l, cntr``; r[k]["dm"]: the data memory

The trace memory is 0xC000..0xFFFF (banks 6 and 7): a test stays out of that region. The core starts and stops the traces itself (st.tm to EVENT_GENERATE). Event
numbers by name: ``C`` (core module) and ``M`` (memory module)."""

from __future__ import annotations

import numpy as np

from ..npu.rig import DM, Rig, Writes
from .accesses import BUS, EMPTY, TM, accesses, events
from .code import NOP, Code, I, b, movxm

C, M = events("core"), events("memory")
TRACE_AT, TRACE_BYTES = 0xC000, 0x4000
START, STOP = 124, 125  # user events 0 and 1 (both modules)
GEN_C, GEN_M = 0x34008, 0x14008
HOST_STOP = [(-1, GEN_C, STOP), (-1, GEN_M, STOP)]
MASTERS = [0x3F000 + 4 * i for i in range(23)]


def routes(rig: Rig) -> list[list[int]]:
    """What each core's stream switch masters hold (once per Rig)."""
    if not rig.masters:
        rig.masters = [x["v"] for x in accesses(rig, [[("r", a) for a in MASTERS]] * 32)]
    return rig.masters


def decode(stream: np.ndarray) -> list[tuple[int, int]]:
    """Event-time bytes -> [(cycle, mask of the 8 events)], the first cycle being the start frame's timer."""
    s, i, t, out, last, fresh = stream.tolist(), 0, 0, [], (0, 0), True
    n = len(s)

    def put(mask: int, delta: int) -> None:
        nonlocal t, last, fresh
        t += delta + (0 if fresh else 1)
        fresh = False
        out.append((t, mask))
        last = (mask, delta)
    while i < n:
        x = s[i]
        if x & 0b11111011 == 0b11110000:
            if i + 8 > n:
                break
            t, fresh = int.from_bytes(bytes(s[i + 1:i + 8]), "big"), True
            out.append((t, -1))
            i += 8
        elif x & 0b11111100 == 0b11011100:
            i += 4
        elif x < 0x80:
            put(1 << (x >> 4 & 7), x & 15)
            i += 1
        elif x >> 5 == 0b100:
            put(1 << (x >> 2 & 7), (x & 3) << 8 | s[i + 1])
            i += 2
        elif x >> 5 == 0b101:
            put(1 << (x >> 2 & 7), (x & 3) << 16 | s[i + 1] << 8 | s[i + 2])
            i += 3
        elif x >> 4 == 0b1100:
            put((x & 15) << 4 | s[i + 1] >> 4, s[i + 1] & 15)
            i += 2
        elif x >> 2 == 0b110100:
            put((x & 3) << 6 | s[i + 1] >> 2, (s[i + 1] & 3) << 8 | s[i + 2])
            i += 3
        elif x >> 2 == 0b110101:
            put((x & 3) << 6 | s[i + 1] >> 2, (s[i + 1] & 3) << 16 | s[i + 2] << 8 | s[i + 3])
            i += 4
        elif x >> 4 == 0b1110 or x >> 2 == 0b110110:
            k = x & 15 if x >> 4 == 0b1110 else (x & 3) << 8 | s[i + 1]
            for _ in range(k):
                put(*last)
            i += 1 if x >> 4 == 0b1110 else 2
        elif x in (0xFE, 0xFF):
            i += 1
        else:
            raise ValueError(f"byte {x:#x} at {i}")
    return out


def packets(raw: np.ndarray) -> dict[int, np.ndarray]:
    """The trace memory as packets of 8 words -> the byte stream of each packet id (bytes of a word from the top)."""
    w = raw.view(np.uint32).reshape(-1, 8)
    out: dict[int, list] = {}
    for p in w:
        if int(p[0]) == EMPTY:
            break
        out.setdefault(int(p[0]) & 31, []).append(p[1:].astype(">u4").view(np.uint8))
    return {k: np.concatenate(v) for k, v in out.items()}


def trace_setup(core_events: list[int], mem_events: list[int], mode: int = 0) -> list[tuple[int, int, int]]:
    ev = lambda e: [int.from_bytes(bytes(([*e, *[0] * 8])[k:k + 4]), "little") for k in (0, 4)]
    w = [(0x3F15C, 0xC0000000), (0x3F160, 0xC0000000), (0x3F370, 1 << 24 | 31 << 16 | 1 << 8), (0x3F380, 2 << 24 | 31 << 16 | 1 << 8),
         (0x340D0, STOP << 24 | START << 16 | mode), (0x340D4, 1), (0x340E0, ev(core_events)[0]), (0x340E4, ev(core_events)[1]),
         (0x140D0, STOP << 24 | START << 16), (0x140D4, 2), (0x140E0, ev(mem_events)[0]), (0x140E4, ev(mem_events)[1]),
         *[(0x1D000 + 32 * 15 + 4 * i, v) for i, v in enumerate([(TRACE_AT // 4) << 14 | TRACE_BYTES // 4, 0, 0, 0, 0, 1 << 25])]]
    return [(-1, a, v) for a, v in w]


def program(body: list[bytes], *, before: list[bytes] | None = None, idle: int = 40) -> bytes:
    """before; both traces on; the two timers read (r24.., stored at 0xBF00); body; both traces off; done."""
    c = Code(0)
    tm = lambda s, p: b(I("ST_TM_idx_imm", src=s, ptr=p, imm=0))
    c.add(movxm("lc", 0), movxm("le", 0xFFFFF), movxm("ls", 0), movxm("p6", TM + GEN_C), movxm("p7", TM + GEN_M), movxm("p5", TM + 0x140F8), movxm("r30", START), movxm("r31", STOP),
          movxm("p4", DM + 0xBF00), *(before or []), *[NOP] * 10)
    c.add(b(I("MOV_alu_mv_mv_mv_cntr2l", dst="l12")), b(I("LDA_TM_idx_imm", dst="r26", ptr="p5", imm=0)), *[NOP] * 9)
    c.add(*[b(I("ST_dms_sts_pstm_nrm_imm", src=r, ptr="p4", imm=4)) for r in ("r24", "r26")], *[NOP] * 8)
    c.add(tm("r30", "p6"), tm("r30", "p7"), *[NOP] * idle)
    for x in body:  # (a callable places its own code: jumps need addresses)
        x(c) if callable(x) else c.add(x)
    c.add(*[NOP] * idle, tm("r31", "p6"), tm("r31", "p7"), *[NOP] * 100, b(I("DONE")))
    c.at((c.pc + 15) & ~15)
    c.add(b(I("J_lng", i=c.pc)), *[NOP] * 5)
    return c.build()


def scope(rig: Rig, bodies: list[list[bytes]], *, core_events: list[int], mem_events: list[int], setup: Writes | None = None, before: list[list[bytes]] | None = None,
          data: np.ndarray | None = None, after: Writes | None = None, mode: int = 0, idle: int = 40, late: Writes | None = None) -> list[dict]:
    """See the module docstring. late: register writes about 1000 cycles after the cores' start; ``HOST_STOP`` ends the traces of cores that never get to
    their own stop."""
    ms = routes(rig)
    n = len(bodies)
    d = np.zeros((n, 0x10000), np.uint8)
    if data is not None:
        d[:, :data.shape[1]] = data
    d[:, TRACE_AT:].view(np.uint32)[:] = EMPTY
    on = [*trace_setup(core_events, mem_events, mode), (-1, BUS, 1), (-1, 0x3F004, 0xC0000008), (-1, 0x1DE04, 15), (-1, 0x14000, 1 << 31)]
    off = [(-1, 0x1DE00, 2), (-1, 0x1DE00, 0), (-1, 0x340D0, 0), (-1, 0x140D0, 0), *[(k, 0x3F004, ms[k][1]) for k in range(n)]]
    o = rig.run([program(x, before=before[k] if before else None, idle=idle) for k, x in enumerate(bodies)], d, setup=[*on, *(setup or [])], late=late,
                after=[*off, *(after or [])])
    out = []
    for k in range(n):
        p = packets(o[k, TRACE_AT:])
        c0, m0 = (int(v) for v in o[k, 0xBF00:0xBF08].view(np.uint32))
        r = {"dm": o[k], "offset": m0 - c0 - 3, "raw": p}  # (the lda.tm is one bundle later and reads 2 cycles later than cntr)
        for name, i in (("core", 1), ("mem", 2)):
            seen: dict[int, list[int]] = {}
            for t, mask in decode(p[i]) if i in p and not mode else []:
                for e in range(8):
                    if mask >= 0 and mask >> e & 1:
                        seen.setdefault(e, []).append(t - (r["offset"] if name == "mem" else 0))
            r[name] = seen
        out.append(r)
    return out
