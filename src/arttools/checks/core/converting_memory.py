"""The loads and stores that convert on the way: vlda.ups, vldb.unpack, vlda.conv, vst.srs, vst.pack, vst.conv, and the block-float pushes and flushes of
the store FIFO (vst.push.conv, vst.flush.conv).

The grids compare every definition with the simulator over its control and data values, the loops compare the converting form with conversion and load or
store on the core itself, over billions of lanes."""

from __future__ import annotations

import functools
import re
from collections.abc import Callable

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import DM, MEM, blank, done, get, nbytes, put, window
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import convert_integer, fifo, float_formats, machine
from ...sim import memory_converting as V
from ..cases import Case
from ..fuzz import fuzz, values
from ..report import Report, compare, part
from ..sweep import Job, sweep
from .float_conversions import OUT, add, aligned, const, dispatch, finish, mov, set_, st

# --- grids over control and data values ----------------------------------------------------------------------------------------


def _prepared(name: str, n: int, rng: np.random.Generator) -> tuple[Case, np.ndarray]:
    """Random states with the pointers and counters of a definition's tests."""
    s = fuzz(blank(n), rng)
    c = Case(name, rng=rng)
    c.prepare(s, 0)
    machine.SETUP[name](c, s, rng)
    return c, s


def _u32(v: np.ndarray) -> np.ndarray:
    return np.asarray(v).astype(np.int64).astype(np.uint32)


def _grid(*sizes: int) -> list[np.ndarray]:
    return [a.reshape(-1) for a in np.meshgrid(*[np.arange(k) for k in sizes], indexing="ij")]


def _place(c: Case, s: np.ndarray, data: np.ndarray) -> None:
    """data [n, bytes] at the address that each test's load reads."""
    m = machine.Machine(s)
    at = V.address(m, machine.Ins(c.ins)) - m.base
    assert ((at >= 0) & (at + data.shape[1] <= MEM)).all()
    np.put_along_axis(s, at[:, None] + np.arange(data.shape[1]), data, 1)


def _other_sign(name: str, reg: str, sign: np.ndarray) -> dict[str, np.ndarray]:
    """The sign register of the definition and, with the opposite value, the other one."""
    k = int(name[-1])
    return {f"{reg}{k}": sign, f"{reg}{1 - k}": 1 - sign}


def _set(s: np.ndarray, regs: dict[str, np.ndarray]) -> None:
    for reg, v in regs.items():
        put(s, reg, _u32(v))


def _srs_states(name: str, stride: int, rng: np.random.Generator) -> tuple[Case, np.ndarray]:
    shift, rnd, sat, sign, mode = (x[::stride] for x in _grid(64, 16, 4, 2, 2))
    c, s = _prepared(name, len(shift), rng)
    _set(s, {"crRnd": rnd, "crSat": sat, **_other_sign(name, "srsSign", sign), "crSRSMode": mode, "srSRS_of": 0 * sign, str(c.ops["su"]): shift})
    src = str(c.ops["src"])
    size, factor = nbytes(src), V.factor_of(name)
    amount = np.where(shift < 60, shift, shift - 64)
    data = np.empty((len(s), size), np.uint8)
    for m, acc_bits in enumerate((32, 64)):
        w = mode == m
        lanes = convert_integer.corner_acc(rng, amount[w], factor, acc_bits, size * 8 // acc_bits)
        data[w] = np.ascontiguousarray(lanes.astype(np.int32 if acc_bits == 32 else np.int64)).view(np.uint8)
    put(s, src, data)
    return c, s


def _ups_states(name: str, stride: int, rng: np.random.Generator) -> tuple[Case, np.ndarray]:
    shift, sat, sign, mode, _ = (x[::stride] for x in _grid(64, 4, 2, 2, 16))
    c, s = _prepared(name, len(shift), rng)
    _set(s, {"crSat": sat, **_other_sign(name, "upsSign", sign), "crUPSMode": mode, "srUPS_of": 0 * sign, str(c.ops["su"]): shift})
    size = V.width_of(machine.Ins(c.ins))
    data = np.empty((len(s), size), np.uint8)
    for m, acc_bits in enumerate((32, 64)):
        w = mode == m
        bits = acc_bits // V.factor_of(name)
        lanes = size * 8 // bits
        room = np.minimum(shift[w], acc_bits - 1)[:, None]
        hi = (np.int64((1 << 63) - 1) >> (64 - acc_bits)) >> room
        edge = np.where(rng.random((int(w.sum()), lanes)) < 0.5, hi, -hi - 1) + rng.integers(-2, 3, (int(w.sum()), lanes))
        v = np.where(rng.random(edge.shape) < 0.5, edge, rng.integers(-1, 2, edge.shape))
        v = np.where(rng.random(edge.shape) < 0.2, rng.integers(-(1 << bits), 1 << bits, edge.shape), v)
        data[w] = np.ascontiguousarray(v & (1 << bits) - 1).astype({8: np.uint8, 16: np.uint16, 32: np.uint32}[bits]).view(np.uint8)
    _place(c, s, data)
    return c, s


def _unpack_states(name: str, stride: int, rng: np.random.Generator) -> tuple[Case, np.ndarray]:
    size, sign, start = (x[::stride] for x in _grid(2, 2, 256))
    c, s = _prepared(name, len(size), rng)
    _set(s, {"crUnpackSize": size, **_other_sign(name, "unpackSign", sign)})
    _place(c, s, ((start[:, None] + np.arange(V.width_of(machine.Ins(c.ins)))) & 255).astype(np.uint8))
    return c, s


def _pack_states(name: str, stride: int, rng: np.random.Generator) -> tuple[Case, np.ndarray]:
    lanes = nbytes(str(Case(name, rng=np.random.default_rng(1)).ops["src"])) // 2
    sat, sign, size, first = (x[::stride] for x in _grid(4, 2, 2, 65536 // lanes))
    c, s = _prepared(name, len(sat), rng)
    _set(s, {"crSat": sat, **_other_sign(name, "packSign", sign), "crPackSize": size})
    put(s, str(c.ops["src"]), (first[:, None] * lanes + np.arange(lanes)).astype(np.uint16).view(np.uint8))
    return c, s


def _load_bf16_states(name: str, stride: int, rng: np.random.Generator) -> tuple[Case, np.ndarray]:
    lanes = nbytes(str(Case(name, rng=np.random.default_rng(1)).ops["op"])) // 4
    first = np.arange(0, 65536 // lanes, stride)
    c, s = _prepared(name, -(-len(first) // 16) * 16, rng)
    first = np.resize(first, len(s))
    _place(c, s, (first[:, None] * lanes + np.arange(lanes)).astype(np.uint16).view(np.uint8))
    return c, s


def _store_bf16_states(name: str, stride: int, rng: np.random.Generator) -> tuple[Case, np.ndarray]:
    lanes = nbytes(str(Case(name, rng=np.random.default_rng(1)).ops["src"])) // 4
    rnd, first = (x[::stride] for x in _grid(16, 65536 // lanes))
    c, s = _prepared(name, len(rnd), rng)
    _set(s, {"crRnd": rnd, "srF2FFlags": 0 * rnd})
    high = first[:, None] * lanes + np.arange(lanes)
    low = np.array([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF])[(high + rnd[:, None] + high // 7) % 6]
    put(s, str(c.ops["src"]), np.ascontiguousarray(high << 16 | low).astype(np.uint32).view(np.uint8))
    return c, s


def _fifo_states(name: str, stride: int, rng: np.random.Generator) -> tuple[Case, np.ndarray]:
    pos, off = (x[::stride] for x in _grid(513, 64))
    c, s = _prepared(name, len(pos), rng)
    pos = np.where(pos == 512, 0, np.where(pos == 0, 512, pos))  # (512 has the low 9 bits of 0 without being the whole register 0)
    reg = np.where(pos >= 256, pos - 512, pos)
    reg = np.where(pos == 512, 512, reg)
    _set(s, {"r26": reg, "p2": (window(np.arange(len(s))) + 384 + off - reg) & 0xFFFFF, "crRnd": (pos + off) % 16, "srF2BFlags": 0 * pos})
    return c, s


GRIDS: dict[str, tuple[Callable[[str, int, np.random.Generator], tuple[Case, np.ndarray]], list[str]]] = {
    "srs": (_srs_states, V.SRS), "ups": (_ups_states, V.UPS), "unpack": (_unpack_states, V.UNPACK), "pack": (_pack_states, V.PACK),
    "load_bf16": (_load_bf16_states, V.LCONV), "store_bf16": (_store_bf16_states, V.SCONV), "fifo": (_fifo_states, V.PUSH_CONV + V.FLUSH_CONV)}


def _grid_jobs(item: tuple[str, str, int], rng: np.random.Generator) -> list[Job]:
    kind, name, stride = item
    c, s = GRIDS[kind][0](name, stride, rng)
    return [Job(c.ins, s, name)]


def _sweep_grid(r: Report, kind: str, quick_stride: int, group: int) -> None:
    sweep(r, _grid_jobs, [(kind, n, r.pick(1, quick_stride)) for n in GRIDS[kind][1]], group=r.pick(group, 4 * group))


@part
def store_srs(r: Report) -> None:
    """vst.srs in all 48 forms stores what vsrs gives: all 64 shifts x 16 crRnd x 4 crSat x both signs and lane widths, at limits and ties."""
    _sweep_grid(r, "srs", 41, 4)


@part
def load_ups(r: Report) -> None:
    """vlda.ups in all 48 forms loads what vups gives: all 64 shifts x 4 crSat x both signs and lane widths, at the accumulator's limits."""
    _sweep_grid(r, "ups", 41, 4)


@part
def load_unpack(r: Report) -> None:
    """vldb.unpack in all 24 forms loads what vunpack gives: both sizes and signs, every byte value in every byte of the access."""
    _sweep_grid(r, "unpack", 7, 8)


@part
def store_pack(r: Report) -> None:
    """vst.pack in all 24 forms stores what vpack gives: every 16-bit value x 4 crSat x both signs and sizes."""
    _sweep_grid(r, "pack", 37, 4)


@part
def load_bf16(r: Report) -> None:
    """vlda.conv.fp32.bf16 in all 12 forms loads what vconv gives, for every bf16 value."""
    _sweep_grid(r, "load_bf16", 17, 12)


@part
def store_bf16(r: Report) -> None:
    """vst.conv.bf16.fp32 in all 12 forms stores what vconv gives, in all 16 crRnd modes on every high half of an fp32."""
    _sweep_grid(r, "store_bf16", 37, 2)


@part
def block_float_fifo(r: Report) -> None:
    """vst.push.conv and vst.flush.conv work for every value of r26's low 9 bits at every byte offset of the pointer."""
    _sweep_grid(r, "fifo", 31, 2)


def _limit_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    """For the FIFO forms: r26 with single high bits over low ones at the limits, p2 up to 140 bytes below 2^20 and accesses reached from there.
    For the others: pointers around 0 with index and modifier registers at their ends."""
    name, tests = item
    if name in V.PUSH_CONV + V.FLUSH_CONV:
        out = []
        for k in range(8):
            c, s = _prepared(name, 2 * tests, rng)
            n = len(s)
            at = window(np.arange(n)) + rng.integers(64, 700, n)
            if k % 2:
                low = rng.choice([0, 0, 0, 1, 2, 3, 4, 5, 64, 128, 192, 255, 256, 320, 384, 448, 507, 508, 511], n)
                pos = low | 1 << rng.integers(9, 32, n) | np.where(rng.random(n) < 0.3, 1 << rng.integers(9, 32, n), 0)
                p = at - pos
            else:
                p = (1 << 20) - rng.integers(1, 141, n)
                pos = at - p + (rng.integers(0, 2, n) << 20)
            _set(s, {"r26": pos, "p2": p & 0xFFFFF})
            out.append(Job(c.ins, s, f"{name}, r26 and p2 at their limits"))
        return out
    c, s = _prepared(name, tests, rng)
    n = len(s)
    mod = c.ops.get("mod")
    if V.form_of(name).endswith("_idx"):
        p = rng.integers(-200, 200, n)
        _set(s, {str(c.ops["ptr"]): p & 0xFFFFF, str(c.ops["dj"]): ((window(np.arange(n)) + rng.integers(0, 700, n) - p + (1 << 19)) & 0xFFFFF) - (1 << 19)})
    elif isinstance(mod, str):
        k = int(mod[1])
        for reg in [f"m{k}"] if mod[0] == "m" else [f"m{k}", f"dj{k}", *([f"dj{k + 4}"] if "_3D_" in name else [])]:
            put(s, reg, _u32(rng.choice([-(1 << 19), (1 << 19) - 1, -1, 1, 0x90000 - (1 << 20), 0x8FFFF - (1 << 20)], n)))
    else:
        return []
    return [Job(c.ins, s, "indices and modifiers at their ends")]


@part
def address_limits(r: Report) -> None:
    """The converting loads and stores wrap addresses at 2^20 as the plain ones do, and take the high bits of r26 into account."""
    names = V.PUSH_CONV + V.FLUSH_CONV + V.UPS + V.UNPACK + V.LCONV + V.SRS + V.PACK + V.SCONV
    sweep(r, _limit_jobs, [(n, r.pick(256, 32)) for n in names[::r.pick(1, 3)]], group=r.pick(8, 16))


# --- the access: its width and alignment ------------------------------------------------------------------------------------------

# (definition, the access's bytes, the destination of a load)
ACCESSES = (("VLDA_UPS_2x_dmw_lda_ups_w2b_idx_imm_upsSign0", 32, "bmll0"), ("VLDA_UPS_4x_dmx_lda_ups_x2d_idx_imm_upsSign0", 64, "dm0"),
            ("VLDB_UNPACK_dmw_ldb_unpack_idx_imm_unpackSign0", 32, "x0"), ("VLDB_UNPACK_dmx_ldb_unpack_idx_imm_unpackSign0", 64, "y2"),
            ("VLDA_CONV_fp32_bf16_dmw_lda_ups_bf_idx_imm", 32, "bmll0"), ("VLDA_CONV_fp32_bf16_dmx_lda_ups_bf_idx_imm", 64, "cml0"),
            ("VST_SRS_2x_dmw_sts_srs_bm_idx_imm_srsSign0", 32, ""), ("VST_SRS_2x_dm_sts_srs_cm_idx_imm_srsSign0", 64, ""),
            ("VST_PACK_dmw_sts_pack_idx_imm_packSign0", 32, ""), ("VST_PACK_dmx_sts_pack_idx_imm_packSign0", 64, ""),
            ("VST_CONV_bf16_fp32_dmw_sts_srs_bf_idx_imm", 32, ""), ("VST_CONV_bf16_fp32_dmx_sts_srs_bf_idx_imm", 64, ""))


def _access(name: str, register: str = "") -> I:
    """The idx_imm form at [p3] with the shift in s1. register: the destination of a load, the source of a store (default: any)."""
    c = Case(name, rng=np.random.default_rng(3))
    ops = dict(c.ops) | {"ptr": "p3", "imm": 0} | ({"su": "s1"} if "su" in c.ops else {})
    if register:
        ops[next(k for k in ("op", "dst", "src") if k in ops)] = register
    return I(name, **ops)


@part
def access_width(r: Report) -> None:
    """A converting load or store moves 32 or 64 bytes, the register's width over the lane ratio, and ignores the address bits below that."""
    rng = r.rng()
    with Rig() as rig:
        for name, width, dst in ACCESSES:
            ins = _access(name, dst)
            code = isa.program([ins], pad=False)
            off = np.arange(64)
            s = fuzz(blank(64), rng, ("bits",))
            s[:, :MEM] = np.tile(np.arange(MEM) % 251 + 1, (64, 1))
            if not dst:
                s[:, :MEM] = 0xEE
                other = s.copy()
                other[:, :MEM] = 0x11
            put(s, "s1", const(64, 0))
            _set(s, {"crSat": 0 * off, "crRnd": 0 * off, "crUPSMode": 0 * off, "crSRSMode": 0 * off, "crUnpackSize": 0 * off + 1,
                     "crPackSize": 0 * off + 1})
            put(s, "p3", _u32(window(off) + 256 + off))
            aligned_at = s.copy()
            put(aligned_at, "p3", _u32(window(off) + 256 + (off & -width)))
            if not dst:
                put(other, "p3", _u32(window(off) + 256 + off))
                for reg in ("s1", "crSat", "crRnd", "crUPSMode", "crSRSMode", "crUnpackSize", "crPackSize"):
                    put(other, reg, get(s, reg))
                aligned_at = other
            out = run(rig, code, np.concatenate([s, aligned_at]))
            a, b = out[:64], out[64:]
            if dst:
                r.arrays(f"{name}: at byte offset t the load gives what it gives at t & -{width}", get(a, dst), get(b, dst), lambda i: f"offset {i}")
                before = s.copy()
                before[:, :MEM] = np.roll(before[:, :MEM], 64, axis=1)  # (other bytes everywhere: the access must see them all)
                changed = run(rig, code, before)
                r.equal(f"{name}: the load depends on the memory", bool((get(changed, dst) != get(a, dst)).any()), True)
            else:
                written = (a[:, :MEM] != 0xEE) | (b[:, :MEM] != 0x11)  # (two fills: a stored byte may equal one)
                first = written.argmax(1)
                last = MEM - 1 - written[:, ::-1].argmax(1)
                r.arrays(f"{name}: first byte written, in the window", first, 256 + (off & -width), lambda i: f"offset {i}")
                r.arrays(f"{name}: last byte written", last, 256 + (off & -width) + width - 1, lambda i: f"offset {i}")


# --- the converting form against conversion and load or store, in loops on the cores -------------------------------------------------

BLOCKS, SIZE = 128, 256  # a core's data: blocks of 256 bytes from DM on
SCRATCH = DM + 0xD000
BM = ("ll", "lh", "hl", "hh")
FIFO = {"fifo_reg": "sf", "ptr": "p2", "avail": "r26"}
Form = tuple[str, Callable[..., bytes], int]  # name, code(control, configs), control states


def _vld(dst: str, ptr: str, step: int = 64) -> I:
    kind = "dmw_lda_w" if dst[0] == "w" else "dmx_lda_bm" if dst[0] == "b" else "dmx_lda_x"
    return I(f"VLDA_{kind}_pstm_nrm_imm", dst=dst, ptr=ptr, imm=step)


def _program(*, configs: int, setup: list, body: list, blocks: int = BLOCKS) -> bytes:
    """configs times: ``setup`` (r20: the configuration's number), then ``body`` per block (p0: the data; p4: the scratch line). The body ors its
    differences into x9 and r8, which are the result."""
    head = aligned([set_("p1", DM + OUT), set_("p4", SCRATCH), set_("r20", 0), set_("r25", configs), set_("r0", 0), set_("r8", 0),
                    set_("r9", 31), set_("r18", -4), set_("r19", -10), set_("r21", -12), set_("r22", -13), 2, mov("crF2FMask", "r9"), mov("crF2BMask", "r9"),
                    I("VSUB_32", d="x9", s1="x9", s2="x9"), 2])
    outer = aligned([set_("p0", DM), set_("r24", blocks), *setup, 4])
    at = len(head) + len(outer)
    inner = aligned([*body, add("r24", -1), 1, I("JNZ", s0="r24", i=at), 5])
    tail = aligned([add("r20", 1), add("r25", -1), 1, I("JNZ", s0="r25", i=len(head)), 5])
    end = aligned([I("VST_dmx_sts_x_pstm_nrm_imm", src="x9", ptr="p1", imm=64), st("r8", "p1"), st("r25", "p1"), 4])
    b = head + outer + inner + tail + end
    return b + finish(len(b))


def _shifted(dst: str, by: str) -> I:
    return I("LSHL", d0=dst, s0="r20", s1=by)


def _flagged(status: str, reg: str, ins: list) -> list:
    """The instructions with the status register cleared before and read into ``reg`` after."""
    return [mov(status, "r0"), 1, *ins, 9, mov(reg, status), 1]


def _differ(a: str, b: str) -> list:
    return [I("VSUB_32", d=a, s1=a, s2=b), 1, I("VBOR", d="x9", s1="x9", s2=a), 1]


FLAGS = [I("XOR", d0="r5", s0="r5", s1="r6"), 1, I("OR", d0="r8", s0="r8", s1="r5"), 1]
LOAD_DM = [_vld(f"bm{h}0", "p0") for h in BM] + [8]


def _loader(ptr: str, dst: str, w: int) -> list:
    """A plain load of w bytes into the low part of an x register (the rest 0)."""
    return [I("VSUB_32", d=dst, s1=dst, s2=dst), 2, _vld(dst if w == 64 else "wl" + dst[1:], ptr, 0), 8]


def _srs_forms() -> list[Form]:
    out = []
    for fused, plain, src, w in (("VST_SRS_2x_dmw_sts_srs_bm_idx_imm", "VSRS_2x_mv_w_srs_bm", "bmll", 32),
                                 ("VST_SRS_2x_dm_sts_srs_cm_idx_imm", "VSRS_2x_mv_x_srs_cm", "cml", 64),
                                 ("VST_SRS_4x_dm_sts_srs_cm_idx_imm", "VSRS_4x_mv_w_srs_cm", "cml", 32),
                                 ("VST_SRS_4x_dmx_sts_srs_dm_idx_imm", "VSRS_4x_mv_x_srs_dm", "dm", 64)):
        for k in "01":
            def code(control: bool, configs: int, *, fused: str = fused, plain: str = plain, src: str = src, w: int = w, k: str = k) -> bytes:
                sign = f"srsSign{k}"
                setup = [mov("crRnd", "r20"), _shifted("r1", "r18"), _shifted("r2", "r19"), _shifted("r3", "r21"), _shifted("r4", "r22"), 1,
                         mov("s0", "r1"), mov("crSat", "r2"), mov(sign, "r3"), mov("crSRSMode", "r4"), add("r1", 1), 1, mov("s1", "r1")]
                dst = "x2" if w == 64 else "wl2"
                body = [*LOAD_DM, *_flagged("srSRS_of", "r5", [I(f"{fused}_{sign}", src=src + "0", su="s0", ptr="p4", imm=0)]),
                        I("VSUB_32", d="x2", s1="x2", s2="x2"), 2,
                        *_flagged("srSRS_of", "r6", [I(f"{plain}_{sign}", dst=dst, src=src + "0", su="s1" if control else "s0")]),
                        *_loader("p4", "x3", w), *_differ("x2", "x3"), *FLAGS]
                return _program(configs=configs, setup=setup, body=body)
            out.append((f"{fused}_srsSign{k}", code, 1 << 14))
    return out


def _ups_forms() -> list[Form]:
    out = []
    for fused, plain, dst, w in (("VLDA_UPS_2x_dmw_lda_ups_w2b_idx_imm", "VUPS_2x_mv_ups_w2b", "bmll", 32),
                                 ("VLDA_UPS_2x_dmx_lda_ups_x2c_idx_imm", "VUPS_2x_mv_ups_x2c", "cml", 64),
                                 ("VLDA_UPS_4x_dmw_lda_ups_w2c_idx_imm", "VUPS_4x_mv_ups_w2c", "cml", 32),
                                 ("VLDA_UPS_4x_dmx_lda_ups_x2d_idx_imm", "VUPS_4x_mv_ups_x2d", "dm", 64)):
        parts = {"bmll": 1, "cml": 2, "dm": 4}[dst]
        for k in "01":
            def code(control: bool, configs: int, *, fused: str = fused, plain: str = plain, dst: str = dst, w: int = w, k: str = k,
                     parts: int = parts) -> bytes:
                sign = f"upsSign{k}"
                setup = [set_("r23", -6), set_("r17", -8), set_("r16", -9), 1, mov("s0", "r20"), _shifted("r2", "r23"), _shifted("r3", "r17"),
                         _shifted("r4", "r16"), add("r20", 1), 1, mov("s1", "r20"), add("r20", -1), mov("crSat", "r2"), mov(sign, "r3"), mov("crUPSMode", "r4")]
                body = [*_flagged("srUPS_of", "r5", [I(f"{fused}_{sign}", dst=dst + "0", su="s0", ptr="p0", imm=0)]), *_loader("p0", "x1", w),
                        *_flagged("srUPS_of", "r6", [I(f"{plain}_{sign}", dst=dst + "1", src="x1" if w == 64 else "wl1", su="s1" if control else "s0")])]
                for h in BM[:parts]:
                    body += [I("VMOV_alu_mv_mv_x", dst="x2", src=f"bm{h}0"), I("VMOV_alu_mv_mv_x", dst="x3", src=f"bm{h}1"), 2, *_differ("x2", "x3")]
                body += [I("PADDA_pstm_nrm_imm", ptr="p0", imm=64), *FLAGS]
                return _program(configs=configs, setup=setup, body=body, blocks=4 * BLOCKS)
            out.append((f"{fused}_upsSign{k}", code, 1 << 10))
    return out


def _pack_forms() -> list[Form]:
    out = []
    for fused, plain, w in (("VST_PACK_dmw_sts_pack_idx_imm", "VPACK_mv_pack_w", 32), ("VST_PACK_dmx_sts_pack_idx_imm", "VPACK_mv_pack_x", 64)):
        for k in "01":
            def code(control: bool, configs: int, *, fused: str = fused, plain: str = plain, w: int = w, k: str = k) -> bytes:
                sign = f"packSign{k}"
                setup = [set_("r23", -2), set_("r17", -3), 1, _shifted("r3", "r23"), _shifted("r4", "r17"), 1, mov("crSat", "r20"), mov(sign, "r3"),
                         mov("crPackSize", "r4")]
                src = "x4" if w == 32 else "y2"
                body = [_vld("x4", "p0"), _vld("x5", "p0"), 8, I(f"{fused}_{sign}", src=src, ptr="p4", imm=0), I("VSUB_32", d="x2", s1="x2", s2="x2"), 2,
                        I(f"{plain}_{sign}", dst="x2" if w == 64 else "wl2", src={"x4": "x5", "y2": "y3"}[src] if control else src), 3,
                        *_loader("p4", "x3", w), *_differ("x2", "x3")]
                return _program(configs=configs, setup=setup, body=body, blocks=2 * BLOCKS)
            out.append((f"{fused}_packSign{k}", code, 16))
    return out


def _unpack_forms() -> list[Form]:
    out = []
    for fused, plain, w in (("VLDB_UNPACK_dmw_ldb_unpack_idx_imm", "VUNPACK_mv_unpack_w", 32),
                            ("VLDB_UNPACK_dmx_ldb_unpack_idx_imm", "VUNPACK_mv_unpack_x", 64)):
        for k in "01":
            def code(control: bool, configs: int, *, fused: str = fused, plain: str = plain, w: int = w, k: str = k) -> bytes:
                sign = f"unpackSign{k}"
                setup = [set_("r23", -1), 1, _shifted("r3", "r23"), 1, mov("crUnpackSize", "r20"), mov(sign, "r3")]
                a, b = ("x4", "x6") if w == 32 else ("y2", "y3")
                body = [I(f"{fused}_{sign}", dst=a, ptr="p0", imm=0), 8, *_loader("p0", "x1", w),
                        I(f"{plain}_{sign}", dst=b, src=("x8" if w == 64 else "wl8") if control else ("x1" if w == 64 else "wl1")), 9,
                        *_differ("x4", "x6"), *(_differ("x5", "x7") if w == 64 else []), I("PADDA_pstm_nrm_imm", ptr="p0", imm=64)]
                return _program(configs=configs, setup=setup, body=body, blocks=4 * BLOCKS)
            out.append((f"{fused}_unpackSign{k}", code, 4))
    return out


def _move_e(dst: str, src: str) -> I:
    return I(f"MOV_alu_mv_mv_mv_e_mv_r_to_{dst[:2]}", dst=dst, src=src)


def _push_code(name: str, control: bool, configs: int) -> bytes:
    """A stream of 8 pushes in successive bundles from start offset 4 * (r20 >> 4 & 15), rounding r20 & 15, closed by three flushes, written once by the
    fused form and once by conversion and plain push; then 704 bytes compared. A block is five dm (or ex) of data."""
    ebs8 = name.endswith("_ebs8")
    width = name.split("_")[2]
    conv = "VCONV_bfp16ebs16_ebs8" if ebs8 else f"VCONV_bfp16ebs{8 if width == '576' else 16}_fp32"
    srcs = [f"ex{k}" for k in (4, 5, 6)] if ebs8 else ["dm0", "dm1", "dm2"]
    order = [srcs[k % 3] for k in range(8)]
    a, b = SCRATCH, SCRATCH + 0x400
    load = []
    if ebs8:
        for k in (4, 5, 6):
            load += [_vld(f"x{k}", "p0"), I("LDA_dms_lda_pstm_nrm_imm", dst="r1", ptr="p0", imm=4), I("LDA_dms_lda_pstm_nrm_imm", dst="r2", ptr="p0", imm=4),
                     I("PADDA_pstm_nrm_imm", ptr="p0", imm=64), 8, _move_e(f"el{k}", "r1"), _move_e(f"eh{k}", "r2"), 1]
    else:
        load = [_vld(f"bm{h}{k}", "p0") for k in range(3) for h in BM]
    clear = [set_("p5", SCRATCH), 1, I("VSUB_32", d="x1", s1="x1", s2="x1"), 1, *[I("VST_dmx_sts_x_pstm_nrm_imm", src="x1", ptr="p5", imm=64)] * 32]
    start = lambda at: [set_("r4", at), 1, I("ADD_alu_r_rr", d0="r4", s0="r4", s1="r3"), 1, mov("p2", "r4"), set_("r26", 0), mov("srF2BFlags", "r0"), 1]
    fused = [I(name, src=s, **FIFO) for s in order] + [I("VST_FLUSH_512_CONV_normal_flush", **FIFO)] * 3
    plain: list = []
    for j, s in enumerate(order):
        plain += [I(conv, dst="ex2", src=srcs[0] if control and j == 4 else s), 3, I(f"VST_PUSH_{width}", src="ex2", **FIFO), 1]
    plain += [I("VST_FLUSH_512_normal_flush", **FIFO)] * 3
    setup = [set_("r17", 15), _shifted("r3", "r18"), 1, I("AND", d0="r3", s0="r3", s1="r17"), 1, I("ADD_alu_r_rr", d0="r3", s0="r3", s1="r3"), 1,
             I("ADD_alu_r_rr", d0="r3", s0="r3", s1="r3"), mov("crRnd", "r20")]
    body = [*load, 8, *clear, *start(a), *fused, 5, mov("r5", "srF2BFlags"), *start(b), *plain, 5, mov("r6", "srF2BFlags"), 4, set_("p5", a), set_("p6", b), 1]
    for _ in range(11):
        body += [_vld("x2", "p5"), _vld("x3", "p6"), 8, *_differ("x2", "x3")]
    return _program(configs=configs, setup=setup, body=[*body, *FLAGS], blocks=BLOCKS * 4 // (6 if ebs8 else 12))


def _push_forms() -> list[Form]:
    return [(n, lambda control, configs, n=n: _push_code(n, control, configs), 256)
            for n in ("VST_PUSH_576_CONV_bfp16ebs8_fp32", "VST_PUSH_544_CONV_bfp16ebs16_fp32", "VST_PUSH_544_CONV_bfp16ebs16_ebs8")]


KINDS = ("i8", "i16", "i32", "i64", "bits")


def _memory(rng: np.random.Generator, kinds: tuple[str, ...] = KINDS) -> np.ndarray:
    """uint8 [32, BLOCKS * SIZE]: every line of a kind of its own."""
    n = 32 * BLOCKS * SIZE // 64
    which = rng.integers(0, len(kinds), n)
    out = np.empty((n, 64), np.uint8)
    for k, kind in enumerate(kinds):
        out[which == k] = values(rng, kind, int((which == k).sum()), 64)
    return out.reshape(32, -1)


def _cores_that_differ(rig: Rig, code: bytes, data: np.ndarray, cycles: int) -> np.ndarray:
    o = dispatch(rig, code, data, words=18, cycles=cycles)
    assert (o[:, 17] == 0).all()
    return np.flatnonzero((o[:, :17] != 0).any(1))


def _compare_forms(r: Report, forms: list[Form], *, kinds: tuple[str, ...] = KINDS) -> None:
    """Each form: a control program with a wrong operand in the plain part, which has to differ on every core, then rounds of new data."""
    rng = r.rng()
    rounds = r.pick(4, 1)
    for name, code, all_configs in forms:
        configs = r.pick(all_configs, min(all_configs, 1 << 9))
        cycles = r.pick(1 << 28, 1 << 25)
        with Rig() as rig:
            control = _cores_that_differ(rig, code(True, configs), _memory(rng, kinds), cycles)
            r.equal(f"{name}: cores on which the control's wrong operand shows", len(control), 32)
            program = code(False, configs)
            differ = [_cores_that_differ(rig, program, _memory(rng, kinds), cycles) for _ in range(rounds)]
        r.count(f"{name}: {configs} control states x 32 KB a core", 32 * rounds, sum(map(len, differ)),
                [f"round {k}, cores {d[:8].tolist()}" for k, d in enumerate(differ) if len(d)])


@part
def loops_srs(r: Report) -> None:
    """vst.srs is vsrs and a store, results and srSRS_of, in all 16384 control states on 4 MB of accumulator lanes each."""
    _compare_forms(r, _srs_forms())


@part
def loops_ups(r: Report) -> None:
    """vlda.ups is a load and vups, results and srUPS_of, in all 1024 control states on blocks of integers of all magnitudes."""
    _compare_forms(r, _ups_forms())


@part
def loops_pack(r: Report) -> None:
    """vst.pack is vpack and a store in all control states, on blocks of integers of all magnitudes."""
    _compare_forms(r, _pack_forms())


@part
def loops_unpack(r: Report) -> None:
    """vldb.unpack is a load and vunpack in all control states, on blocks of integers of all magnitudes."""
    _compare_forms(r, _unpack_forms())


@part
def loops_push(r: Report) -> None:
    """Streams of vst.push.conv leave the memory and srF2BFlags that conversion and plain pushes leave, in all 16 crRnd modes and 16 starts."""
    _compare_forms(r, _push_forms(), kinds=("fp32", "fp32", "bits", "i8"))


def _sconv_code(name: str, plain: str, *, rnd: int, steps: int, control: bool = False) -> bytes:
    """Data: the first inputs of 32 lanes (x4, x5) and the increment (x6). ``steps`` steps of 16 or 32 inputs; the control rounds up in the plain
    conversion."""
    w = 64 if "dmx" in name else 32
    src, dst, back = ("cml0", "x2", "x3") if w == 64 else ("bmll0", "wl2", "wl3")
    x2b = lambda b, x: I("VMOV_alu_mv_mv_x", dst=b, src=x)
    cr = lambda v: I("MOVX_mvx_cr_imm", dst="crRnd", src=v)
    setup = [_vld("x4", "p0"), _vld("x5", "p0"), _vld("x6", "p0"), 8, I("VSUB_32", d="x2", s1="x2", s2="x2"), I("VSUB_32", d="x3", s1="x3", s2="x3")]
    body = [cr(rnd), x2b("bmll0", "x4"), x2b("bmlh0", "x5"), mov("srF2FFlags", "r0"), 1, I(name, src=src, ptr="p4", imm=0), 1, mov("r5", "srF2FFlags"),
            [mov("srF2FFlags", "r0"), cr(1 if control else rnd)], 1, I(plain, dst=dst, src=src), _vld(back, "p4", 0), mov("r6", "srF2FFlags"),
            I("VADD_32", d="x4", s1="x4", s2="x6"), I("VADD_32", d="x5", s1="x5", s2="x6"), 4, *_differ("x2", "x3"), *FLAGS]
    return _program(configs=1, setup=setup, body=body, blocks=steps)


@part
def store_bf16_all(r: Report) -> None:
    """vst.conv.bf16.fp32 is vconv and a store, results and srF2FFlags, on all 2^32 inputs in all 16 rounding modes."""
    modes = r.pick(range(16), (0, 12))
    bits = r.pick(27, 16)  # inputs of a core, as a power of two
    for name, plain, lanes in (("VST_CONV_bf16_fp32_dmw_sts_srs_bf_idx_imm", "VCONV_bf16_fp32_mv_w_srs_bf", 16),
                               ("VST_CONV_bf16_fp32_dmx_sts_srs_bf_idx_imm", "VCONV_bf16_fp32_mv_x_srs_bf", 32)):
        first = (np.arange(32, dtype=np.uint32)[:, None] << np.uint32(bits)) + np.arange(32, dtype=np.uint32)
        data = np.concatenate([first, np.full((32, 16), lanes, np.uint32)], 1).view(np.uint8)
        with Rig() as rig:
            control = _cores_that_differ(rig, _sconv_code(name, plain, rnd=0, steps=(1 << 16) // lanes, control=True), data, 1 << 24)
        r.equal(f"{name}: cores on which the control's other rounding shows", len(control), 32)
        for at in range(0, len(modes), 4):
            with Rig() as rig:  # (4 modes share it)
                for rnd in modes[at:at + 4]:
                    d = _cores_that_differ(rig, _sconv_code(name, plain, rnd=rnd, steps=(1 << bits) // lanes), data, r.pick(1 << 29, 1 << 20))
                    r.count(f"{name}, crRnd {rnd}: 2^{bits} inputs a core", 32, len(d), [f"cores {d[:8].tolist()}"] if len(d) else [])


# --- block-float streams ------------------------------------------------------------------------------------------------------

PUSHES = {(576, "fp32"): "VST_PUSH_576_CONV_bfp16ebs8_fp32", (544, "fp32"): "VST_PUSH_544_CONV_bfp16ebs16_fp32",
          (544, "ebs8"): "VST_PUSH_544_CONV_bfp16ebs16_ebs8"}
POP = {"fifo_reg": "lf0", "ptr": "p0", "pos": "r24"}
FLUSH_CONV = "VST_FLUSH_512_CONV_normal_flush"


def _converted(s: np.ndarray, src: str, width: int) -> tuple[np.ndarray, np.ndarray]:
    """(mantissa bytes [n, 64], exponent bytes) that the simulator's conversion of a source register gives."""
    if src.startswith("dm"):
        mant, exp, _ = float_formats.bfp16_from_fp32(get(s, src, np.uint32), get(s, "crRnd"), 8 if width == 576 else 16)
    else:
        x = get(s, src)
        mant, exp, _ = float_formats.ebs16_from_ebs8(x[:, :64].view(np.int8), x[:, 64:], get(s, "crRnd"))
    return mant.view(np.uint8), exp


STREAM_BLOCKS = 9


def _stream(r: Report, width: int, source: str, *, period: int, rng: np.random.Generator) -> None:
    """Pushes from all 64 start offsets, a flush after every ``period`` pushes and two at the end; then the blocks popped."""
    n = 64
    s = fuzz(blank(n), rng, ("fp32",))
    off = np.arange(n)
    start = window(off) + 64 + off
    _set(s, {"p2": start, "r26": 0 * off, "crRnd": 0 * off + 12})
    sources = [f"dm{k}" for k in range(5)] if source == "fp32" else [f"ex{k}" for k in range(1, 12, 2)]
    used = [sources[k % len(sources)] for k in range(STREAM_BLOCKS)]
    flush = I(FLUSH_CONV, **FIFO)
    code: list = []
    for k, src in enumerate(used):
        code += [I(PUSHES[width, source], src=src, **FIFO)]
        if (k + 1) % period == 0:
            code += [flush]
    code += [flush, flush, 8]
    blocks = [_converted(s, src, width) for src in used]
    every = 8 if width == 576 else 16
    with Rig() as rig:
        o = run(rig, isa.program(code, pad=False), s)
        back = o.copy()
        put(back, "p0", _u32(start & ~3))
        put(back, "r24", _u32(0 * off))
        popped = []
        fill = I("VLDA_FILL_512", **POP)
        for first in range(0, STREAM_BLOCKS, 6):  # (six pops a run: ex0, ex2 ... ex10)
            pops: list = [fill, 8] if first == 0 else []
            here = list(range(first, min(first + 6, STREAM_BLOCKS)))
            for j, k in enumerate(here):
                if k % every == 0:
                    pops += [fill, 8]
                pops += [I(f"VLDA_POP_{width}_normal_pop", dst=f"ex{2 * j}", **POP), 8]
            back = run(rig, isa.program(pops, pad=False), back)
            popped += [get(back, f"ex{2 * j}").copy() for j in range(len(here))]
    want = s[:, :MEM].copy()
    size = STREAM_BLOCKS * width // 8
    data = np.concatenate([fifo.pack(m, e, width) for m, e in blocks], axis=1)
    for t in range(n):
        a = 64 + (t & ~3)
        want[t, a:a + size] = data[t]
        if t & 3:
            want[t, a + size:a + size + 4] = 0
    what = f"{width} bits from {source}, a flush every {period}"
    r.arrays(f"{what}: memory from start offsets 0..63", o[:, :MEM], want, lambda t: f"start offset {t}")
    r.equal(f"{what}: all tests ran, srFifo_of", [int(done(o).sum()), int(get(o, 'srFifo_of').sum())], [n, 0])
    got = np.concatenate([p[:, :64] for p in popped], 1), np.concatenate([p[:, 64:] for p in popped], 1)
    r.arrays(f"{what}: mantissas read back", got[0], np.concatenate([m for m, _ in blocks], 1), lambda t: f"start offset {t}")
    r.arrays(f"{what}: exponents read back", got[1], np.concatenate([e for _, e in blocks], 1), lambda t: f"start offset {t}")


@part
def streams(r: Report) -> None:
    """A block-float stream starts at a multiple of 4 (lower bits are dropped) and then writes zeros to the word after it; it reads back."""
    rng = r.rng()
    for width, source in ((576, "fp32"), (544, "fp32"), (544, "ebs8")):
        for period in r.pick((1, 8), (8,)):
            _stream(r, width, source, period=period, rng=rng)


LONG, OUT_AT, BACK_AT = 128, 0x8000, 0xA800


@functools.cache
def _long_pieces(width: int) -> tuple[bytes, ...]:
    """The repeated parts of a long stream's program, assembled once: a block's loads and push, the flush, the fill, a pop with its three stores."""
    push = I(PUSHES[width, "fp32"], src="dm0", **FIFO)
    pop = I(f"VLDA_POP_{width}_normal_pop", dst="ex0", **POP)
    stores = [I("VST_dmx_sts_x_pstm_nrm_imm", src="x0", ptr="p4", imm=64), I("MOV_alu_mv_mv_mv_e_mv_el_to_r", dst="r1", src="el0"),
              I("MOV_alu_mv_mv_mv_e_mv_eh_to_r", dst="r2", src="eh0"), 1, st("r1", "p5"), st("r2", "p5")]
    pieces = ([*[_vld(f"bm{h}0", "p3") for h in BM], 6, push], [I(FLUSH_CONV, **FIFO)], [I("VLDA_FILL_512", **POP), 8], [pop, 8, *stores])
    return tuple(isa.program(x, pad=False) for x in pieces)


def _long_code(width: int, period: int, start: int) -> bytes:
    """Writes LONG blocks, the conversions of 256 bytes of data each, at OUT_AT + start with a flush after every ``period`` pushes and two at the end;
    reads them back with a fill before the first pop of every ``period`` and stores x, el, eh of each at BACK_AT."""
    push, flush, fill, pop = _long_pieces(width)
    code: list = [set_("p3", DM), set_("p2", DM + OUT_AT + start), set_("r26", 0), set_("r1", 12), 1, mov("crRnd", "r1"), 1]
    for k in range(LONG):
        code += [push, *([flush] if (k + 1) % period == 0 else [])]
    code += [flush, flush, 8, set_("p0", DM + OUT_AT + start), set_("r24", 0), set_("p4", DM + BACK_AT), set_("p5", DM + BACK_AT + 64 * LONG), 1, fill]
    for k in range(LONG):
        code += [*([fill] if k % period == 0 else []), pop]
    b = aligned(code)
    return b + aligned([I("J_lng", i=len(b)), 5])


@part
def long_streams(r: Report) -> None:
    """A block-float stream needs a flush every 8th push of 576 bits and every 16th of 544: with longer periods, data is lost."""
    data = _memory(np.random.default_rng([r.seed, 3]), ("fp32",))[:, :256 * LONG]
    periods = {576: r.pick(range(1, 18), (1, 8, 9)), 544: r.pick(range(1, 34), (1, 16, 17))}
    jobs = [(width, p, 4 * k) for width, ps in periods.items() for p in ps for k in range(16)]
    codes = [_long_code(*j) for j in jobs]
    out_len = BACK_AT - OUT_AT + 72 * LONG
    outs: list[np.ndarray] = []
    with Rig() as rig:
        for first in range(0, len(jobs), 32):
            batch = codes[first:first + 32]
            length = max(map(len, batch))
            progs = np.stack([np.frombuffer(c + isa.program([(length - len(c)) // 2], pad=False), np.uint8) for c in batch])
            init = np.concatenate([data[:len(batch)], np.full((len(batch), BACK_AT - OUT_AT), 0xEE, np.uint8)], 1)
            outs += list(rig.run_array(progs, init, out_at=OUT_AT, out_len=out_len, cycles=1 << 17).copy())
    converted: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}  # (width, the core's data) -> mantissas, exponents
    wrong: dict[tuple[int, int], int] = {}
    for c, (width, period, start) in enumerate(jobs):
        core = c % 32
        if (width, core) not in converted:
            mant, exp, _ = float_formats.bfp16_from_fp32(data[core].view(np.uint32).reshape(LONG, 64), 12, 8 if width == 576 else 16)
            converted[width, core] = mant.view(np.uint8).reshape(LONG, 64), exp
        m, exp = converted[width, core]
        want = np.full(BACK_AT - OUT_AT, 0xEE, np.uint8)
        want[start:start + LONG * width // 8] = fifo.pack(m, exp, width).reshape(-1)
        out, back = outs[c], outs[c][BACK_AT - OUT_AT:]
        bad = (out[:BACK_AT - OUT_AT] != want).any() or (back[:64 * LONG] != m.reshape(-1)).any() or (back[64 * LONG:] != exp.reshape(-1)).any()
        wrong[width, period] = wrong.get((width, period), 0) + int(bad)
    for width, most in ((576, 8), (544, 16)):
        lossy = [p for p in periods[width] if wrong[width, p]]
        r.equal(f"{width} bits: flush periods that lose data at some of the 16 aligned starts", lossy, [p for p in periods[width] if p > most])
    r.equal("periods 9 (576 bits) and 17 (544): wrong streams of the 32", wrong[576, 9] + wrong[544, 17], 22)


def _push_state(offsets: np.ndarray, rng: np.random.Generator, *, at: int) -> np.ndarray:
    """An empty FIFO, memory of 0xEE, the stream starting at byte ``at + offsets`` of the window; dm0 has no byte 0xEE after conversion."""
    n = len(offsets)
    s = fuzz(blank(n), rng, ("bits",))
    s[:, :MEM] = 0xEE
    _set(s, {"p2": window(np.arange(n)) + at + offsets, "r26": 0 * offsets, "crRnd": 0 * offsets + 12})
    put(s, "dm0", np.full((n, 256), 0x3F, np.uint8))
    return s


@part
def push_fill(r: Report) -> None:
    """A push writes at most one 64-byte line but takes 68 or 72 bytes, so that the FIFO fills by 4 or 8 bytes a push."""
    for width in (576, 544):
        size = width // 8
        most = 8 if width == 576 else 12  # (lines that fit in the window)
        push = I(PUSHES[width, "fp32"], src="dm0", **FIFO)
        s = _push_state(np.zeros(16, np.int64), r.rng(), at=0)
        with Rig() as rig:
            out = [run(rig, isa.program([*[push] * k, 8], pad=False), s) for k in range(1, most + 1)]
        written = [int((o[0, :MEM] != 0xEE).sum()) for o in out]
        r.equal(f"{width} bits: bytes in memory after 1..{most} pushes", written, [64 * k for k in range(1, most + 1)])
        r.equal(f"{width} bits: bytes that wait in the FIFO", [k * size - w for k, w in enumerate(written, 1)], [k * (size - 64) for k in range(1, most + 1)])


def _seeking(form: str) -> I:
    """vst.flush.512.conv with a seek of the given form (fifo_1d_flush, 2D, 3D)."""
    name = f"VST_FLUSH_512_CONV_{form}"
    return I(name, **(dict(Case(name, rng=np.random.default_rng(1)).ops) | FIFO))


@part
def seeking_flush(r: Report) -> None:
    """A seeking flush writes at most 64 bytes and sets r26 to 0: a 576-bit push from line offset 60 loses 4 bytes unless a plain flush comes first."""
    offsets = 4 * np.arange(16)
    programs: list[tuple[int, str, np.ndarray, list]] = []
    for width in (576, 544):
        size = width // 8
        push = I(PUSHES[width, "fp32"], src="dm0", **FIFO)
        flush = I(FLUSH_CONV, **FIFO)
        for form in ("fifo_1d_flush", "2D", "3D"):
            seek = _seeking(form)
            s = _push_state(offsets, r.rng(form), at=128)
            for reg in (f"{c}{i}" for c in ("m", "dn", "dj", "dc") for i in range(8)):
                put(s, reg, const(16, 0 if reg.startswith("dc") else 4))
            programs.append((width, form, s, [[push, seek, 8], [push, flush, seek, 8]]))
    with Rig() as rig:
        ran = [(width, form, *[run(rig, isa.program(code, pad=False), s) for code in codes]) for width, form, s, codes in programs]
    for width, form, alone, both in ran:
        size = width // 8
        got = [(o[:, :MEM] != 0xEE).sum(1) for o in (alone, both)]
        r.arrays(f"{width} bits, {form}: bytes in memory per line offset", got[0], np.minimum(size, 128 - offsets), lambda i: f"line offset {4 * i}")
        r.arrays(f"{width} bits, {form}, a plain flush first", got[1], np.full(16, size), lambda i: f"line offset {4 * i}")
        r.equal(f"{width} bits, {form}: r26 after the seeking flush", get(alone, "r26").tolist(), [0] * 16)


FIFO_OPS = {"push.576.conv": ("VST_PUSH_576_CONV_bfp16ebs8_fp32", "dm0"), "push.544.conv": ("VST_PUSH_544_CONV_bfp16ebs16_fp32", "dm1"),
            "push.544.conv.ebs8": ("VST_PUSH_544_CONV_bfp16ebs16_ebs8", "ex1"), "flush.conv": (FLUSH_CONV, ""), "push.512": ("VST_PUSH_512", "x3"),
            "push.576": ("VST_PUSH_576", "ex2"), "flush": ("VST_FLUSH_512_normal_flush", "")}


def _fifo_op(key: str) -> I:
    name, src = FIFO_OPS[key]
    return I(name, **({"src": src} if src else {}), **FIFO)


def _order_states(rng: np.random.Generator) -> np.ndarray:
    n = 256
    s = fuzz(blank(n), rng)
    put(s, "p2", _u32(window(np.arange(n)) + 256 + 4 * rng.integers(0, 16, n)))
    put(s, "r26", _u32(np.where(rng.random(n) < 0.3, 0, -rng.integers(1, 120, n))))
    return s


def _order(rig: Rig, pairs: list[tuple[str, str]], s: np.ndarray, distances: range) -> list[list[np.ndarray]]:
    return [[run(rig, isa.program([_fifo_op(a), *([d - 1] if d > 1 else []), _fifo_op(b)], pad=False), s) for d in distances] for a, b in pairs]


@part
def fifo_order(r: Report) -> None:
    """Pushes and flushes are in order at any distance, but a plain one 1 or 2 bundles after a .conv one reads the FIFO of before that one."""
    s = _order_states(r.rng())
    distances = range(1, 7)
    names = r.pick(list(FIFO_OPS), ["push.576.conv", "flush.conv", "push.576", "flush"])
    pairs = [(a, b) for a in names for b in names]
    with Rig() as rig:
        out = _order(rig, pairs, s, distances)
    for (a, b), row in zip(pairs, out, strict=True):
        m = machine.run([_fifo_op(a), _fifo_op(b)], s)
        late = "conv" in a and "conv" not in b
        for d, o in zip(distances, row, strict=True):
            wrong = compare(o, m) | ~done(o)
            if late and d <= 2:
                r.equal(f"{a} then {b} at distance {d}: tests differ from the order of the instructions", bool(wrong.any()), True)
            else:
                r.count(f"{a} then {b} at distance {d}", len(s), int(wrong.sum()), [f"test {i}" for i in np.flatnonzero(wrong)[:2]])


@part
def flush_conv_is_flush(r: Report) -> None:
    """vst.flush.512.conv does what vst.flush.512 does; it exists to follow a .conv push, which a plain flush 1 or 2 bundles later would miss."""
    s = _order_states(r.rng())
    push = _fifo_op("push.576.conv")
    with Rig() as rig:
        alone = [run(rig, isa.program([_fifo_op(k), 8], pad=False), s) for k in ("flush.conv", "flush")]
        after = {k: run(rig, isa.program([push, _fifo_op(k), 8], pad=False), s) for k in ("flush.conv", "flush")}
        late = run(rig, isa.program([push, 3, _fifo_op("flush"), 8], pad=False), s)
    r.count("alone, the two flushes leave the same state", len(s), int(compare(alone[0], alone[1]).sum()))
    r.count("flush.conv right after a push does what flush does 4 bundles after it", len(s), int(compare(after["flush.conv"], late).sum()))
    r.equal("flush right after the push does not", bool(compare(after["flush"], late).any()), True)


# --- the cycles of the reads and writes ----------------------------------------------------------------------------------------

N = 32
OFFSETS = range(-8, 4)  # a move into an input, that many cycles before the instruction
DISTANCES = range(1, 11)


def _timed() -> dict[str, tuple[I, list[str], list[str]]]:
    """name -> (instruction, input registers, result registers); r26, sf and p2 are both."""
    push_in, push_out = ["p2", "r26", "sfl", "sfh", "crRnd", "crF2BMask"], ["p2", "r26", "sfl", "sfh", "srF2BFlags", "srFifo_of"]
    out = {n: (I(n, src="ex1" if n.endswith("ebs8") and "544" in n else "dm0", **FIFO),
               [*push_in, "x1" if n.endswith("ebs16_ebs8") else "bmll0"], push_out) for n in V.PUSH_CONV}
    for n in ("VST_PUSH_544", "VST_PUSH_576"):
        out[n] = (I(n, src="ex2", **FIFO), ["p2", "r26", "sfl", "sfh", "x2"], ["p2", "r26", "sfl", "sfh", "srFifo_of"])
    for n in (FLUSH_CONV, "VST_FLUSH_512_normal_flush"):
        out[n] = (I(n, **FIFO), ["p2", "r26", "sfl", "sfh"], ["r26", "sfl", "sfh", "srFifo_of"])
    for n in ("VST_FLUSH_512_CONV_fifo_1d_flush", "VST_FLUSH_512_fifo_1d_flush"):
        out[n] = (I(n, mod="m3", **FIFO), ["p2", "r26", "m3"], ["p2", "r26"])
    for n in isa.INS:
        if re.match(r"VST_(SRS|PACK|CONV)_.*_idx_imm|VLDA_UPS_.*_idx_imm|VLDB_UNPACK_.*_idx_imm", n):
            d = isa.INS[n]
            out[n] = (_access(n), [*(["s1"] if re.search("SRS|UPS", n) else []), *d["implicit_uses"]], list(d["implicit_defs"]))
    return out


def _mover(dst: str, src: str) -> I:
    return I("VMOV_alu_mv_mv_x", dst=dst, src=src) if nbytes(dst) == 64 else mov(dst, src)


def _around(w: I, i: I, o: int) -> bytes:
    """w, o cycles before i (0: in its bundle, negative: after)."""
    if o == 0:
        return isa.program([[w, i]], pad=False)
    a, b = (w, i) if o > 0 else (i, w)
    return isa.program([a, abs(o) - 1, b] if abs(o) > 1 else [a, b], pad=False)


def _later(ins: I, d: int, w: I) -> bytes:
    """w, d cycles after ins."""
    return isa.program([ins, *([d - 1] if d > 1 else []), w], pad=False)


def _timing_states(ins: I, rng: np.random.Generator) -> np.ndarray:
    s = fuzz(blank(N), rng, ("fp32", "i16") if "fp32" in ins.name else ("i32", "i64", "i16"))
    w = window(np.arange(N))
    if "fifo_reg" in ins.ops:
        _set(s, {"p2": w + 256 + 4 * rng.integers(0, 16, N), "r26": -rng.integers(40, 100, N), "m3": 4 * rng.integers(1, 9, N)})
    else:
        put(s, "p3", _u32(w + 256))
    for reg in ("srF2BFlags", "srF2FFlags", "srSRS_of", "srUPS_of"):
        put(s, reg, const(N, 0))
    put(s, "srFifo_of", const(N, 1))  # (a push or flush that does not overflow writes 0)
    for reg in ("crF2BMask", "crF2FMask"):
        put(s, reg, const(N, 31))
    return s


def _changed(s: np.ndarray, reg: str, rng: np.random.Generator) -> np.ndarray:
    """The register's new value: another valid one."""
    old = get(s, reg)
    if nbytes(reg) == 64:
        return np.roll(old, 1, 0) ^ np.uint8(1)
    if reg == "p2":
        return old + np.uint32(64)
    if reg == "r26":
        return _u32(-(((-old.astype(np.int32)) - 40 + rng.integers(1, 60, len(s))) % 60 + 40))
    if reg == "m3":
        return old + np.uint32(32)
    if reg.startswith("crF2"):
        return const(len(s), 0)
    bits = machine.STORAGE[reg][0]
    return _u32(old.astype(np.int64) + rng.integers(1, 1 << bits, len(s)) & (1 << bits) - 1)


def _role(cycles: dict, ins: I, reg: str, read: bool) -> int | None:
    """The documented cycle of a register's read or write."""
    role = next((q for q in cycles if q.split(" ")[-1] == reg and read == q.startswith("use")), None)
    role = role or next((q for q, x in ins.ops.items() if x == reg or (reg in ("sfl", "sfh") and x == "sf") or (reg in ("bmll0", "x1", "x2") and q == "src")),
                        None)
    if role and not read and role + "_out" in cycles:
        role += "_out"
    return cycles[role][0] if role else None


Rows = dict[tuple[str, str], list[tuple[int, int, int, int]]]  # (what, register) -> (offset or distance, tests that tell, those with old, with new)


Program = tuple[str, str, int, bytes, np.ndarray]  # what, register, offset or distance, the code, the states


def _programs(name: str, ins: I, inputs: list[str], results: list[str], rng: np.random.Generator) -> list[Program]:
    """Per register, on states where its old and new values give different results. ``in``: a move into an input at each offset; ``out``: a move from a
    result at each distance; ``clear``: a move of the other value into a status flag; ``mem``: a load of the stored line; ``over``: a store to it."""
    s = _timing_states(ins, rng)
    jobs: list[Program] = []
    for reg in inputs:
        a = s.copy()
        temp = "x9" if nbytes(reg) == 64 else "r9"
        put(a, temp, _changed(s, reg, rng))
        jobs += [("in", reg, o, _around(_mover(reg, temp), ins, o), a) for o in OFFSETS if o or isa.INS[name]["slot"] == "st"]
    for reg in results:
        temp = "x9" if nbytes(reg) == 64 else "r10"
        jobs += [("out", reg, d, _later(ins, d, _mover(temp, reg)), s) for d in DISTANCES]
        if reg.startswith("sr"):
            other = s.copy()
            put(other, "r9", const(N, int(reg == "srFifo_of")))
            jobs += [("clear", reg, d, _later(ins, d, mov(reg, "r9")), other) for d in DISTANCES]
    if isa.INS[name]["slot"] == "st":
        at = fifo.line_address(get(s, "p2"), get(s, "r26").astype(np.int32)) if "fifo_reg" in ins.ops else get(s, "p3")
        s = s.copy()
        put(s, "p6", _u32(np.asarray(at, np.int64) & -64))
        jobs += [("mem", "line", d, _later(ins, d, I("VLDA_dmx_lda_x_idx_imm", dst="x9", ptr="p6", imm=0)), s) for d in DISTANCES]
        jobs += [("over", "line", d, _later(ins, d, I("VST_dmx_sts_x_idx_imm", src="x8", ptr="p6", imm=0)), s) for d in DISTANCES]
    return jobs


def _rows(ins: I, results: list[str], jobs: list[Program], o: np.ndarray) -> Rows:
    """Which of the tests that can tell show the old value and which the new one, per program."""
    flat = lambda z, q: get(z, q).reshape(N, -1).view(np.uint8) if nbytes(q) > 4 else get(z, q)[:, None].view(np.uint8)
    rows: Rows = {}
    for k, (kind, reg, d, _, a) in enumerate(jobs):
        h = o[k * N:(k + 1) * N]
        if kind == "in":
            b = a.copy()
            put(b, reg, get(a, "x9" if nbytes(reg) == 64 else "r9"))
            regs = [q for q in (*results, *(str(v) for f, v in ins.ops.items() if f in ("dst", "op"))) if q != reg]
            see = lambda z: np.concatenate([z[:, :MEM], *[flat(z, q) for q in regs]], 1)  # noqa: B023
            x, y, z = see(h), see(machine.run(ins, a)), see(machine.run(ins, b))
        elif kind in ("mem", "over"):
            i = get(a, "p6").astype(np.int64)[:, None] - window(np.arange(N))[:, None] + np.arange(64)
            line = lambda z: np.take_along_axis(z, i, 1)  # noqa: B023
            after = line(machine.run(ins, a))
            x, y, z = (get(h, "x9"), line(a), after) if kind == "mem" else (line(h), after, get(a, "x8"))
        elif kind == "out":
            temp = "x9" if nbytes(reg) == 64 else "r10"
            x, y, z = get(h, temp).reshape(N, -1), get(a, reg).reshape(N, -1), get(machine.run(ins, a), reg).reshape(N, -1)
        else:
            x, y, z = get(h, reg).reshape(N, -1), get(machine.run(ins, a), reg).reshape(N, -1), get(a, "r9").reshape(N, -1)
        tell = (y != z).any(1)
        rows.setdefault((kind, reg), []).append((d, int(tell.sum()), int(((x == y).all(1) & tell).sum()), int(((x == z).all(1) & tell).sum())))
    return rows


def _first_new(v: list[tuple[int, int, int, int]]) -> int | None:
    """The smallest offset or distance at which every test that tells has the new value."""
    return min((d for d, tells, _, new in v if tells and new == tells), default=None)


def _measured(r: Report, pattern: str) -> list[tuple[str, I, Rows]]:
    """The programs of the definitions that match, all run in one use of the NPU."""
    todo = [(name, ins, results, _programs(name, ins, inputs, results, r.rng(name)))
            for name, (ins, inputs, results) in _timed().items() if re.match(pattern, name)]
    every = [j for *_, jobs in todo for j in jobs]
    code, states = [j[3] for j in every for _ in range(N)], np.concatenate([j[4] for j in every])
    with Rig() as rig:
        o = run(rig, code, states)
    assert done(o).all()
    ends = np.cumsum([N * len(jobs) for *_, jobs in todo])[:-1]
    return [(name, ins, _rows(ins, results, jobs, part_of)) for (name, ins, results, jobs), part_of in zip(todo, np.split(o, ends), strict=True)]


def _check_reads(r: Report, measured: list[tuple[str, I, Rows]]) -> None:
    for name, ins, rows in measured:
        cycles = isa.cycles(name, ins.ops)
        for (kind, reg), v in rows.items():
            if kind != "in":
                continue
            documented = _role(cycles, ins, reg, True)
            assert documented is not None, (name, reg)
            latency = 2 if nbytes(reg) == 64 else 1  # (of the move)
            expected = latency - documented + 1  # the last move that counts is this many cycles before
            got = _first_new(v)
            ok = got == expected and all(old == tells if d < expected else new == tells for d, tells, old, new in v)
            r.count(f"{name}: {reg} read in cycle {documented}", 1, int(not ok),
                    [] if ok else [f"the new value counts from a move {got} cycles before (offset, tests, old, new: {v})"])


@part
def store_reads(r: Report) -> None:
    """The converting stores and pushes read in the documented cycles: the FIFO in cycle 4 (plain pushes 2), crRnd of a push in 2, its mask in 3."""
    _check_reads(r, _measured(r, r.pick(r"VST_", r"VST_(PUSH|FLUSH|SRS_2x_dmw|CONV_.*_dmw)")))


@part
def load_reads(r: Report) -> None:
    """vlda.ups and vldb.unpack read their registers when the data arrives: a mode moved in up to 5 bundles later (crUPSMode: 6) still applies."""
    _check_reads(r, _measured(r, r.pick(r"VLD[AB]_", r"VLDA_UPS_2x_dmw|VLDB_UNPACK_dmw")))


@part
def result_cycles(r: Report) -> None:
    """Every register and flag that a converting load or store writes lands in the documented cycle; a move into a flag then or later wins."""
    for name, ins, rows in _measured(r, r.pick(r"V", r"VST_PUSH|VLDA_UPS_2x_dmw|VST_SRS_2x_dmw")):
        cycles = isa.cycles(name, ins.ops)
        for (kind, reg), v in rows.items():
            if kind not in ("out", "clear"):
                continue
            documented = _role(cycles, ins, reg, False)
            assert documented is not None, (name, reg)
            expected = documented if kind == "out" else max(documented - 1, 1)
            got = _first_new(v)
            ok = got == expected and all(old == tells if d < expected else new == tells for d, tells, old, new in v)
            what = f"{name}: {reg} written in cycle {documented}" if kind == "out" else f"{name}: a move into {reg} from distance {expected} stays"
            r.count(what, 1, int(not ok), [] if ok else [f"from distance {got} (distance, tests, old, new: {v})"])


def _stored_at(name: str, ins: I) -> int:
    """The distance from which a load sees the stored line: the FIFO's write cycle, or one less than the cycle of the separate conversion's result."""
    if "fifo_reg" in ins.ops:
        return isa.cycles(name, ins.ops)["fifo_reg_out"][0] or 0
    separate = "VSRS_2x_mv_w_srs_bm_srsSign0" if "_SRS_" in name else "VPACK_mv_pack_w_packSign0" if "_PACK_" in name else "VCONV_bf16_fp32_mv_w_srs_bf"
    return (isa.cycles(separate, {})["dst"][0] or 0) - 1


@part
def stored_bytes(r: Report) -> None:
    """A load sees a converting store's bytes from the FIFO's write cycle on (vst.srs 3, vst.pack and vst.conv 1); a later store then wins."""
    for name, ins, rows in _measured(r, r.pick(r"VST_", r"VST_(PUSH|SRS_2x_dmw|PACK_dmw|CONV_.*_dmw)")):
        expected = _stored_at(name, ins)
        v = rows["mem", "line"]
        ok = all(new == tells for d, tells, _, new in v if d >= expected) and (expected == 1 or not all(new == tells for d, tells, _, new in v if d == 1))
        r.count(f"{name}: a load sees the line from distance {expected}", 1, int(not ok), [] if ok else [f"(distance, tests, old, new: {v})"])
        v = rows["over", "line"]
        ok = all(new == tells for d, tells, _, new in v if d >= expected)
        r.count(f"{name}: a store to the line {expected} bundles later or more wins", 1, int(not ok), [] if ok else [f"(distance, tests, old, new: {v})"])


def _earliest(rig: Rig, candidates: list[tuple[int, list]], s: np.ndarray, expected: np.ndarray) -> int | None:
    """The smallest total distance of the candidates (total, program) after which x9 is as expected on every state."""
    n = len(s)
    o = run(rig, [isa.program(p, pad=False) for _, p in candidates for _ in range(n)], np.concatenate([s] * len(candidates)))
    good = [t for k, (t, _) in enumerate(candidates) if (get(o[k * n:(k + 1) * n], "x9") == expected).all()]
    return min(good, default=None)


def _saved() -> list[tuple[str, I, I, I | None, int]]:
    """(what, the fused instruction, the first and the second of the two, the cycles the fused one saves)."""
    load = lambda reg: I(f"VLDA_{'dmw_lda_w' if reg[0] == 'w' else 'dmx_lda_x'}_idx_imm", dst=reg, ptr="p3", imm=0)
    store = lambda reg: I("VST_dmw_sts_w_idx_imm", src=reg, ptr="p3", imm=0)
    return [
        ("vlda.ups", _access("VLDA_UPS_2x_dmw_lda_ups_w2b_idx_imm_upsSign0", "bmll0"), load("wl1"),
         I("VUPS_2x_mv_ups_w2b_upsSign0", dst="bmll0", src="wl1", su="s1"), 1),
        ("vldb.unpack", _access("VLDB_UNPACK_dmw_ldb_unpack_idx_imm_unpackSign0", "x0"), load("wl1"),
         I("VUNPACK_mv_unpack_w_unpackSign0", dst="x0", src="wl1"), 1),
        ("vlda.conv", _access("VLDA_CONV_fp32_bf16_dmw_lda_ups_bf_idx_imm", "bmll0"), load("wl1"),
         I("VCONV_fp32_bf16_mv_ups_wbf", dst="bmll0", src="wl1"), 2),
        ("vst.srs", _access("VST_SRS_2x_dmw_sts_srs_bm_idx_imm_srsSign0", "bmll0"), I("VSRS_2x_mv_w_srs_bm_srsSign0", dst="wl2", src="bmll0", su="s1"),
         store("wl2"), 2),
        ("vst.pack", _access("VST_PACK_dmw_sts_pack_idx_imm_packSign0", "x0"), I("VPACK_mv_pack_w_packSign0", dst="wl2", src="x0"), store("wl2"), 2),
        ("vst.conv", _access("VST_CONV_bf16_fp32_dmw_sts_srs_bf_idx_imm", "bmll0"), I("VCONV_bf16_fp32_mv_w_srs_bf", dst="wl2", src="bmll0"),
         store("wl2"), 2),
        ("vst.push.conv", I("VST_PUSH_576_CONV_bfp16ebs8_fp32", src="dm0", **FIFO), I("VCONV_bfp16ebs8_fp32", dst="ex2", src="dm0"),
         I("VST_PUSH_576", src="ex2", **FIFO), 2)]


@part
def fused_saves(r: Report) -> None:
    """Against conversion and load or store, the fused form saves a cycle for vlda.ups and vldb.unpack, two for vlda.conv and every store."""
    for what, fused, first, second, saved in _saved():
        rng = r.rng(what)
        s = fuzz(blank(16), rng, ("fp32",) if "conv" in what else ("i16",))
        w = window(np.arange(16))
        stores = what.startswith("vst")
        _set(s, {"p3": w + 256, "p2": w + 256, "p6": w + 256, "r26": 0 * w, "s1": 0 * w + 3, "crRnd": 0 * w + 12, "crSat": 0 * w + 1,
                 "crUPSMode": 0 * w, "crSRSMode": 0 * w, "crUnpackSize": 0 * w + 1, "crPackSize": 0 * w + 1})
        s[:, 256:512] = 0
        if not stores:
            s[:, 256:320] = rng.integers(1, 255, (16, 64))
        loaded = str(fused.ops.get("op", fused.ops.get("dst")))
        read = I("VLDA_dmx_lda_x_idx_imm", dst="x9", ptr="p6", imm=0) if stores else I("VMOV_alu_mv_mv_x", dst="x9", src=loaded)
        final = machine.run([fused, read], s)
        expected = get(final, "x9")
        assert (expected != get(s, "x9")).any()
        gap = lambda d: [d - 1] if d > 1 else []
        with Rig() as rig:
            one = _earliest(rig, [(d, [fused, *gap(d), read]) for d in range(1, 13)], s, expected)
            two = _earliest(rig, [(a + b, [first, *gap(a), second, *gap(b), read]) for a in range(1, 11) for b in range(1, 11)], s, expected)
        r.note(f"{what}: the result is there after {one} cycles, with two instructions after {two}")
        r.equal(f"{what}: cycles that the fused form saves", None if one is None or two is None else two - one, saved)
