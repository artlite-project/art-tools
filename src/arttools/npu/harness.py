"""Tests of a core's whole state: each test loads every register from data memory, runs a snippet of code, and stores everything back in place. The
simulator then predicts the state after; whatever else the snippet changed shows too.

    from arttools.isa.state import blank, randomize, put, get, done
    from arttools.npu.harness import run
    s = blank(n); randomize(s, rng)            # ``arttools.isa.state``: a block of 4096 bytes per test
    out = run(rig, snippets, s)                # snippets: a list of n bytes (isa.program(..., pad=False)), or one for all
    done(out)                                  # which tests got to the end

16 tests per core, 512 per dispatch (about 1.5 ms). sp is the block's end during a test (a snippet that changes it moves it to another register and
restores it from ``window(k) + BLOCK``). ``SETTLE`` NOPs follow the snippet before the state is stored."""

from __future__ import annotations

import numpy as np

from .. import isa
from ..isa import I
from ..isa.state import AUX, BLOCK, DM, MARK, OFF, PER_CORE, SCALARS, SPECIALS, V512, blank
from .rig import Rig, Writes

SETTLE = 20
_NOPB = isa.program([1], pad=False)

# --- the code around a snippet -------------------------------------------------------------------------------------------

def _load_code() -> bytes:
    """Everything but lr, from [sp - BLOCK + offset]."""
    code: list = []
    sp = [r for r in SPECIALS if r != "lr"]
    lat = 7
    slots: list[list[I]] = [[] for _ in range(len(sp) + lat)]
    for i, r in enumerate(sp):
        t = f"r{i % 32}"
        slots[i].append(I("LDA_dms_lda_spill", dst=t, imm=OFF[r][0] - BLOCK))
        slots[i + lat].append(I("MOV_alu_mv_mv_mv_scl", dst=r, src=t))
    code += [b or 1 for b in slots]
    code += [I("LDA_dms_lda_spill", dst=r, imm=OFF[r][0] - BLOCK) for r in SCALARS]
    code += [I("LDA_dmv_lda_q_spill", dst=f"q{i}", imm=OFF[f"q{i}"][0] - BLOCK) for i in range(4)]
    code += [I("VLDA_dmx_lda_x_spill", dst=r, imm=OFF[r][0] - BLOCK) for r in V512[:12]]
    code += [I("VLDA_dmx_lda_bm_spill", dst=r, imm=OFF[r][0] - BLOCK) for r in V512[12:32]]
    code += [I("VLDA_dmx_lda_fifohl_spill", dst=r, imm=OFF[r][0] - BLOCK) for r in V512[32:]]
    return isa.program([*code, I("RET"), 5])


def _save_code() -> bytes:
    code: list = [I("ST_dms_sts_spill", src=r, imm=OFF[r][0] - BLOCK) for r in SCALARS]
    code += [I("ST_dmv_sts_q_spill", src=f"q{i}", imm=OFF[f"q{i}"][0] - BLOCK) for i in range(4)]
    code += [I("VST_dmx_sts_x_spill", src=r, imm=OFF[r][0] - BLOCK) for r in V512[:12]]
    code += [I("VST_dmx_sts_bm_spill", src=r, imm=OFF[r][0] - BLOCK) for r in V512[12:32]]
    code += [I("VST_dmx_sts_fifohl_spill", src=r, imm=OFF[r][0] - BLOCK) for r in V512[32:]]
    sp = [r for r in SPECIALS if r != "lr"]
    lat = 3
    slots: list[list[I]] = [[] for _ in range(len(sp) + lat)]
    for i, r in enumerate(sp):
        slots[i].append(I("MOV_alu_mv_mv_mv_scl", dst=f"r{i % 32}", src=r))
        slots[i + lat].append(I("ST_dms_sts_spill", src=f"r{i % 32}", imm=OFF[r][0] - BLOCK))
    code += [b or 1 for b in slots]
    return isa.program([*code, I("MOVX_alu_cg", dst="r0", i=MARK), 3, I("ST_dms_sts_spill", src="r0", imm=AUX - BLOCK), I("RET"), 5])


LOAD, SAVE = _load_code(), _save_code()
COMMON = LOAD + SAVE
COMMON_AT = 0x4000 - len(COMMON)  # (the end of program memory)


def _align(b: bytes, mod: int = 16) -> bytes:
    """NOPs in front of b up to a multiple of 16."""
    return _NOPB * (-len(b) % mod // 2) + b


def _sites(length: int, settle: int) -> tuple[np.ndarray, int]:
    """The code of a core's 16 tests with room for snippets of ``length`` bytes: [16, bytes], the snippet's offset."""
    out = []
    pre = 0
    for k in range(PER_CORE):
        a = _align(isa.program([I("MOVXM", dst="sp", i=DM + BLOCK * (k + 1)), I("JL_lng", i=COMMON_AT), 5], pad=False))
        b = isa.program([I("LDA_dms_lda_spill", dst="lr", imm=OFF["lr"][0] - BLOCK), 8], pad=False)
        pre = len(a) + len(b)
        c = isa.program([settle, I("ST_dms_sts_spill", src="lr", imm=OFF["lr"][0] - BLOCK),
                         I("JL_lng", i=COMMON_AT + len(LOAD)), 5], pad=False)
        body = _NOPB * (-(pre + length + len(c)) % 16 // 2) + c
        out.append(np.frombuffer(a + b + _NOPB * (length // 2) + body, np.uint8))
    return np.stack(out), pre


def run(rig: Rig, snippets: list[bytes] | bytes | np.ndarray, states: np.ndarray, *, settle: int = SETTLE, cycles: int = 1 << 14,
        setup: Writes | None = None) -> np.ndarray:
    """The states after each test. snippets: one per test, or one for all (or a uint8 [n, bytes] array); an even number of bytes, any alignment (code
    that needs 16-byte alignment: pad the snippet's start by hand, see ``snippet_address``)."""
    n = len(states)
    one = isinstance(snippets, bytes)
    arr = snippets if isinstance(snippets, np.ndarray) else None  # (uint8 [n, bytes], NOPs at the end)
    length = len(snippets) if one else arr.shape[1] if arr is not None else max(map(len, snippets))
    sites, pre = _sites(length, settle)
    assert sites.shape[1] * PER_CORE + 32 <= COMMON_AT, f"snippets of {length} bytes do not fit"
    if one:
        sites = sites.copy()
        sites[:, pre:pre + length] = np.frombuffer(snippets, np.uint8)
    out = np.empty_like(states)
    per = 32 * PER_CORE
    tail = np.frombuffer(_tail(sites.shape[1] * PER_CORE), np.uint8)
    rig.common(COMMON, COMMON_AT)
    for i in range(0, n, per):
        m = min(per, n - i)
        nc = -(-m // PER_CORE)
        code = np.broadcast_to(sites, (nc, *sites.shape)).copy()
        if not one:
            flat = code.reshape(nc * PER_CORE, -1)
            if arr is not None:
                flat[:m, pre:pre + length] = arr[i:i + m]
            for k in range(m if arr is None else 0):
                b = snippets[i + k]
                flat[k, pre:pre + len(b)] = np.frombuffer(b, np.uint8)
        progs = np.concatenate([code.reshape(nc, -1), np.broadcast_to(tail, (nc, len(tail)))], axis=1)
        d = states[i:i + m]
        if m % PER_CORE:
            d = np.concatenate([d, blank(nc * PER_CORE - m)])
        d = d.reshape(nc, -1).copy()
        d.reshape(nc * PER_CORE, BLOCK)[:, AUX:AUX + 4] = 0
        o = rig.run_array(progs, d, out_len=PER_CORE * BLOCK, cycles=cycles, setup=setup)
        out[i:i + m] = o.reshape(-1, BLOCK)[:m]
    return out


def _tail(at: int) -> bytes:
    """An endless loop."""
    return isa.program([I("J_lng", i=at), 5])


def snippet_address(length: int, k: int, settle: int = SETTLE) -> int:
    """The program address of test k's snippet when the batch's longest snippet has ``length`` bytes."""
    sites, pre = _sites(length, settle)
    return sites.shape[1] * (k % PER_CORE) + pre
