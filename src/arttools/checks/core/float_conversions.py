"""The floating-point conversions: vconv between fp32 and bf16 and into block floating point, vfloor, mov .flt2fx and mov .fx2flt.

A vector conversion's flags are the OR over its lanes, so the parts that look at flags give a whole vector one value. The conversions with 32-bit inputs are
also run over all their inputs, as loops on the cores that hash or compare their results."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import DM, blank, done, get, nbytes, put
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import float_formats as F
from ...sim import machine
from ..report import Report, compare, describe_state, part
from ..sweep import Job, on_npu, sweep
from ..work import spread

Test = tuple[str, list, np.ndarray]  # label, the program (instructions and numbers of empty cycles), the states
Make = Callable[[tuple, np.random.Generator], list[Test]]

# --- programs of several conversions (also used by converting_memory) ------------------------------------------------------


def describe_program(body: list, before: np.ndarray, got: np.ndarray, expected: np.ndarray) -> str:
    """The first instruction whose destination differs, and the registers that do."""
    ins = [x for x in body if isinstance(x, I)]
    a, b = got[None], expected[None]
    dst = lambda i: str(i.ops.get("dst", i.ops.get("d0", "")))
    wrong = next((i for i in ins if dst(i) and (get(a, dst(i)) != get(b, dst(i))).any()), ins[0])
    return f"{wrong}: {describe_state(wrong, before, got, expected)}"


def _group(job: tuple[Make, list, int]) -> list[tuple[str, int, int, list[str]]]:
    make, items, seed = job
    tests = [t for x in items for t in make(x, np.random.default_rng([seed, *f"{getattr(make, '__name__', '')} {x}".encode()]))]
    jobs = [Job(body, s, label) for label, body, s in tests]
    out = []
    for (label, body, _), j, h in zip(tests, jobs, on_npu(jobs), strict=True):
        m = machine.run([x for x in body if isinstance(x, I)], j.states)  # (the empty cycles wait for what the instructions do one after the other)
        wrong = np.flatnonzero(compare(h, m) | ~done(h))
        out.append((label, len(h), len(wrong), [describe_program(body, j.states[i], h[i], m[i]) for i in wrong[:2]]))
    return out


def add_up(r: Report, results: list) -> None:
    """Counts the (label, tests, different, differences) of many processes by label."""
    total: dict[str, list] = {}
    for result in results:
        for label, n, bad, differences in result:
            t = total.setdefault(label, [0, 0, []])
            t[0] += n
            t[1] += bad
            t[2] += differences
    for label, (n, bad, differences) in total.items():
        r.count(label, n, bad, differences)


def programs(r: Report, make: Make, items: list, *, group: int = 1) -> None:
    """``checks.sweep.sweep`` for programs of instructions that the simulator runs one after the other. make(item, rng): (label, program, states)."""
    add_up(r, list(spread(_group, [(make, items[i:i + group], r.seed) for i in range(0, len(items), group)])))


# --- loops on the cores (also used by converting_memory) -------------------------------------------------------------------

K = 0x01000193  # the weights of a hash are its powers
OUT = 0xE000  # where a core's results start in its data memory
END_MARK = 0x600D


def aligned(items: list) -> bytes:
    """A program's bytes, filled with NOPs to a multiple of 16."""
    b = isa.program(items, pad=False)
    return b + isa.program([-len(b) % 16 // 2], pad=False) if len(b) % 16 else b


def mov(dst: str, src: str) -> I:
    return I("MOV_alu_mv_mv_mv_scl", dst=dst, src=src)


def set_(dst: str, v: int) -> I:
    return I("MOVXM", dst=dst, i=v)


def add(dst: str, imm: int) -> I:
    return I("ADD_NC_mv_add_ri", dst=dst, s0=dst, imm=imm)


def lda(dst: str, ptr: str) -> I:
    return I("LDA_dms_lda_pstm_nrm_imm", dst=dst, ptr=ptr, imm=4)


def st(src: str, ptr: str) -> I:
    return I("ST_dms_sts_pstm_nrm_imm", src=src, ptr=ptr, imm=4)


def finish(at: int) -> bytes:
    """The end mark behind the results (p1), then an endless loop. at: the program's length."""
    b = aligned([set_("r0", END_MARK), st("r0", "p1")])
    return b + aligned([I("J_lng", i=at + len(b)), 5])


def dispatch(rig: Rig, code: bytes, data: np.ndarray, *, words: int, cycles: int) -> np.ndarray:
    """One program on 32 cores with data [32, bytes] -> the words [32, words] that each left at ``OUT``."""
    out = rig.run_array(np.tile(np.frombuffer(code, np.uint8), (32, 1)), data, out_at=OUT, out_len=4 * words + 4, cycles=cycles).copy().view(np.uint32)
    if (out[:, words] != END_MARK).any():
        raise RuntimeError(f"cores {np.flatnonzero(out[:, words] != END_MARK).tolist()} did not finish")
    return out[:, :words]


# --- fp32 and bf16 ----------------------------------------------------------------------------------------------------------

LOW16 = np.array([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF], np.uint32)
ALL16 = np.arange(65536, dtype=np.uint32).astype(np.uint16)
ROUNDING_MODES = 16
NARROW_W, NARROW_X = "VCONV_bf16_fp32_mv_w_srs_bf", "VCONV_bf16_fp32_mv_x_srs_bf"
WIDEN = ("VCONV_fp32_bf16_mv_ups_wbf", "VCONV_fp32_bf16_mv_ups_xbf")


def states(**regs: np.ndarray) -> np.ndarray:
    """States with the given registers, [n, ...] each."""
    s = blank(len(next(iter(regs.values()))))
    for reg, v in regs.items():
        put(s, reg, np.asarray(v))
    return s


def const(n: int, v: int) -> np.ndarray:
    return np.full(n, v, np.uint32)


def _widen(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    name, stride = item
    values = ALL16[::stride]
    if name == WIDEN[0]:
        return [Job(I(name, dst="bmll0", src="wl0"), states(wl0=np.resize(values, (-(-len(values) // 16), 16))))]
    return [Job(I(name, dst="cml0", src="x0"), states(x0=np.resize(values, (-(-len(values) // 32), 32))))]


@part
def widen(r: Report) -> None:
    """vconv.fp32.bf16 puts every bf16 value's bits above 16 zeros: denormals and NaN payloads are kept."""
    sweep(r, _widen, [(n, r.pick(1, 7)) for n in WIDEN], group=2)


def _halves(rng: np.random.Generator, stride: int) -> np.ndarray:
    """fp32: every ``stride``-th high half with each of the low halves around the rounding boundary."""
    return (np.arange(0, 65536, stride, dtype=np.uint32)[:, None] << 16 | LOW16).reshape(-1)


def _narrow_x(item: tuple[int, int], rng: np.random.Generator) -> list[Job]:
    rnd, stride = item
    v = _halves(rng, stride)
    v = np.resize(v, (-(-len(v) // 32), 32))
    return [Job(I(NARROW_X, dst="x0", src="cml0"), states(cml0=v, crRnd=const(len(v), rnd), crF2FMask=const(len(v), 31)), NARROW_X)]


def _narrow_w(item: tuple[int, int], rng: np.random.Generator) -> list[Job]:
    """One value in all 16 lanes: the flags of that value. Exponents 0, 1, 254 and 255, where the flags differ."""
    rnd, stride = item
    hi = np.arange(65536, dtype=np.uint32)
    hi = hi[np.isin(hi >> 7 & 0xFF, [0, 1, 254, 255])][::stride]
    v = (hi[:, None] << 16 | LOW16).reshape(-1)
    return [Job(I(NARROW_W, dst="wl0", src="bmll0"),
                states(bmll0=np.repeat(v[:, None], 16, axis=1), crRnd=const(len(v), rnd), crF2FMask=const(len(v), 31)), NARROW_W)]


@part
def narrow(r: Report) -> None:
    """vconv.bf16.fp32 gives every high half with the low halves at the rounding boundary as the 16 crRnd modes say, with its flags."""
    sweep(r, _narrow_x, [(rnd, r.pick(1, 41)) for rnd in range(ROUNDING_MODES)], group=r.pick(1, 16))
    sweep(r, _narrow_w, [(rnd, r.pick(1, 7)) for rnd in range(ROUNDING_MODES)], group=r.pick(2, 16))


PAIRS = 2048  # low halves per core


def _classes_code() -> bytes:
    """Data: the increment of the high halves (64 bytes), the lanes' high halves (128 bytes), crRnd, then PAIRS pairs of low halves L, R.
    Per pair, 2048 steps of 32 high halves compare results and flags of L and R; out: the ORs of the differences (x9, r8) and r25."""
    head = aligned([set_("p0", DM), set_("p1", DM + OUT), set_("r25", PAIRS),
                    I("VLDA_dmx_lda_x_pstm_nrm_imm", dst="x8", ptr="p0", imm=64), I("VLDA_dmx_lda_x_pstm_nrm_imm", dst="x10", ptr="p0", imm=64),
                    I("VLDA_dmx_lda_x_pstm_nrm_imm", dst="x11", ptr="p0", imm=64), lda("r1", "p0"), 8, mov("crRnd", "r1"),
                    set_("r2", 31), 1, mov("crF2FMask", "r2"), set_("r0", 0), set_("r8", 0), I("VSUB_16", d="x9", s1="x8", s2="x8"), 2])
    outer = aligned([lda("r3", "p0"), lda("r4", "p0"), set_("r24", 2048), 7, I("VBCST_32", dst="x6", src="r3"), I("VBCST_32", dst="x7", src="r4"), 2,
                     I("VADD_32", d="x0", s1="x10", s2="x6"), I("VADD_32", d="x1", s1="x11", s2="x6"), I("VADD_32", d="x2", s1="x10", s2="x7"),
                     I("VADD_32", d="x3", s1="x11", s2="x7"), 2])
    x2b = lambda b, x: I("VMOV_alu_mv_mv_x", dst=b, src=x)
    at = len(head) + len(outer)
    inner = aligned([x2b("bmll0", "x0"), x2b("bmlh0", "x1"), x2b("bmll1", "x2"), x2b("bmlh1", "x3"), mov("srF2FFlags", "r0"), 1,
                     I(NARROW_X, dst="x4", src="cml0"), 2, mov("r5", "srF2FFlags"), mov("srF2FFlags", "r0"), 1,
                     I(NARROW_X, dst="x5", src="cml1"), 2, mov("r6", "srF2FFlags"),
                     [I("VSUB_16", d="x4", s1="x4", s2="x5")], [I("XOR", d0="r5", s0="r5", s1="r6")],
                     [I("OR", d0="r8", s0="r8", s1="r5"), I("VBOR", d="x9", s1="x9", s2="x4")],
                     add("r24", -1), *[I("VADD_32", d=f"x{k}", s1=f"x{k}", s2="x8") for k in range(3)],
                     [I("JNZ", s0="r24", i=at)], I("VADD_32", d="x3", s1="x3", s2="x8"), 4])
    tail = aligned([add("r25", -1), 1, I("JNZ", s0="r25", i=len(head)), 5])
    end = aligned([I("VST_dmx_sts_x_pstm_nrm_imm", src="x9", ptr="p1", imm=64), st("r8", "p1"), st("r25", "p1"), 4])
    b = head + outer + inner + tail + end
    return b + finish(len(b))


def _low_class(v: np.ndarray) -> np.ndarray:
    """The member of a low half's class that ``narrow`` checks: 0, below the half, the half, above it."""
    return np.select([v == 0, v < 0x8000, v == 0x8000], [0, 1, 0x8000], 0x8001)


@part
def narrow_all(r: Report) -> None:
    """vconv.bf16.fp32 rounds by the low half's class only (0, below, at, above the half), results and flags, on all 2^32 inputs in every mode."""
    code = _classes_code()
    data = np.zeros((32, 196 + 8 * PAIRS), np.uint8)
    data[:, :64] = np.full(16, 32 << 16, np.uint32).view(np.uint8)
    data[:, 64:192] = (np.arange(32, dtype=np.uint32) << 16).view(np.uint8)
    low = np.arange(65536).reshape(32, PAIRS)
    wrong_at = 0x9000  # (the control: a pair whose representative is of another class)
    modes = r.pick(range(ROUNDING_MODES), (0, 12))
    for rnd in modes:
        with Rig() as rig:
            for control in (True, False):
                rep = _low_class(low)
                if control:
                    rep = np.where(low == wrong_at, 0, rep)
                data[:, 192:196] = np.full(1, rnd, np.uint32).view(np.uint8)
                data[:, 196:] = np.stack([low, rep], -1).astype(np.uint32).reshape(32, -1).view(np.uint8)
                out = dispatch(rig, code, data, words=18, cycles=1 << 28)
                assert (out[:, 17] == 0).all()
                differ = (out[:, :17] != 0).any(1)
                if control:
                    r.equal(f"crRnd {rnd}: cores that see the control's one wrong representative", np.flatnonzero(differ).tolist(), [wrong_at // PAIRS])
                else:
                    cores = np.flatnonzero(differ)
                    r.count(f"crRnd {rnd}: low halves {rnd} against their class", 32, len(cores),
                            [f"low halves {k * PAIRS:#06x}..{(k + 1) * PAIRS - 1:#06x}" for k in cores[:4]])


# --- vfloor ------------------------------------------------------------------------------------------------------------------

FLOOR_W, FLOOR_BM = "VFLOOR_s32_bf16_mv_float_to_int_w", "VFLOOR_s32_bf16_mv_float_to_int_bm"


def _floor(item: tuple[int, int], rng: np.random.Generator) -> list[Job]:
    """All inputs at a value of the shift register, in both source forms."""
    shift, stride = item
    values = ALL16[::stride]
    w, b = np.resize(values, (-(-len(values) // 16), 16)), np.resize(values, (-(-len(values) // 32), 32))
    out = [Job(I(FLOOR_W, dst="x2", src="wl0", shft="s0"), states(wl0=w, s0=const(len(w), shift), crF2IMask=const(len(w), 31)), FLOOR_W)]
    for half in (0, 1):
        out.append(Job(I(FLOOR_BM, dst="x2", src="bmll0", imm=half, shft="s0"),
                       states(bmll0=b, s0=const(len(b), shift), crF2IMask=const(len(b), 31)), FLOOR_BM))
    return out


@part
def floor(r: Report) -> None:
    """vfloor gives floor(x * 2^shift) as int32 for every bf16 value at all 64 values of the shift register, from either source form."""
    sweep(r, _floor, [(sh, r.pick(1, 37)) for sh in range(64)], group=r.pick(8, 64))


def _floor_flags(item: tuple[int, int], rng: np.random.Generator) -> list[Test]:
    """8 vfloors, each with one value in all lanes, each one's flags moved away and cleared."""
    shift, stride = item
    values = ALL16[::stride]
    values = np.resize(values, (-(-len(values) // 8), 8))
    body = []
    s = states(s0=const(len(values), shift), crF2IMask=const(len(values), 31))
    for k in range(8):
        src = f"w{'lh'[k % 2]}{8 + k // 2}"
        put(s, src, np.repeat(values[:, k:k + 1], 16, axis=1))
        body += [I(FLOOR_W, dst=f"x{k}", src=src, shft="s0"), 2, mov(f"r{k}", "srF2IFlags"), mov("srF2IFlags", "r31"), 1]
    return [(FLOOR_W, body, s)]


@part
def floor_flags(r: Report) -> None:
    """vfloor's flags are right for every bf16 value at all 64 values of the shift register."""
    programs(r, _floor_flags, [(sh, r.pick(1, 37)) for sh in r.pick(range(64), (0, 7, 31, 32, 49, 63))], group=r.pick(4, 3))


# --- the scalar conversions -------------------------------------------------------------------------------------------------

FIX, FX = "MOV_alu_mv_alu_flt2fx", "MOV_alu_mv_alu_fx2flt"


def _patterns(width: int) -> np.ndarray:
    """Low-bit patterns below ``width`` bits that meet every rounding position: 0, all ones, and for every bit k the values 2^k - 1, 2^k, 2^k + 1,
    3 * 2^k, 3 * 2^k +- 1."""
    p = {0, (1 << width) - 1}
    for k in range(width):
        p |= {x & (1 << width) - 1 for x in ((1 << k) - 1, 1 << k, (1 << k) + 1, 3 << k, (3 << k) - 1, (3 << k) + 1)}
    return np.array(sorted(p), np.uint32)


def _fix_values() -> np.ndarray:
    """Every exponent and sign with the fraction patterns."""
    return (np.arange(512, dtype=np.uint32)[:, None] << 23 | _patterns(23)).reshape(-1)


def _fx_values() -> np.ndarray:
    """Every bit length with the patterns below it, both signs."""
    vals = {0, -(1 << 31)}
    for top in range(31):
        low = _patterns(top) if top else np.zeros(1, np.uint32)
        for x in low.tolist():
            vals |= {1 << top | x, -(1 << top | x)}
    return (np.array(sorted(vals), np.int64) & 0xFFFFFFFF).astype(np.uint32)


def _scalar(item: tuple[str, int, int], rng: np.random.Generator) -> list[Test]:
    """10 conversions a test, each one's flags moved away and cleared."""
    name, shift, stride = item
    reg, mask, status = ("s3", "crFPCnvFl2FxMask", "srFPCnvFl2Fx") if name == FIX else ("s2", "crFPCnvFx2FlMask", "srFPCnvFx2Fl")
    values = (_fix_values() if name == FIX else _fx_values())[::stride]
    values = np.resize(values, (-(-len(values) // 10), 10))
    s = states(**{reg: const(len(values), shift), mask: const(len(values), 255)})
    body = []
    for k in range(10):
        put(s, f"r{k}", values[:, k])
        body += [I(name, d0=f"r{10 + k}", s0=f"r{k}", m=reg), mov(f"r{20 + k}", status), mov(status, "r31"), 1]
    return [(name, body, s)]


@part
def to_int(r: Report) -> None:
    """mov .flt2fx is right for every exponent and sign with fractions at every rounding position, at all 64 values of its shift register."""
    programs(r, _scalar, [(FIX, sh, r.pick(1, 17)) for sh in r.pick(range(64), range(0, 64, 9))], group=r.pick(8, 8))


@part
def to_float(r: Report) -> None:
    """mov .fx2flt is right for every bit length of an int32 with the patterns below it, at all 64 values of its shift register."""
    programs(r, _scalar, [(FX, sh, r.pick(1, 7)) for sh in r.pick(range(64), range(0, 64, 9))], group=r.pick(16, 8))


def _scalar_code(name: str, blocks: int) -> bytes:
    """Data: per block the first value and the shift. Results: per block the hash of the results and of the flags over its 2^23 values, the sum of
    value i times K^(2^23 - 1 - i)."""
    shift, mask, status = ("s3", "crFPCnvFl2FxMask", "srFPCnvFl2Fx") if name == FIX else ("s2", "crFPCnvFx2FlMask", "srFPCnvFx2Fl")
    head = aligned([set_("p0", DM), set_("p1", DM + OUT), set_("r25", blocks), set_("r7", K), set_("r6", 255), set_("r0", 0), 1, mov(mask, "r6")])
    outer = aligned([lda("r2", "p0"), lda("r3", "p0"), set_("r24", (1 << 23) - 1), set_("r4", 0), set_("r5", 0), set_("r8", 1), 5, mov(shift, "r3"),
                     mov(status, "r0"), 1])
    at = len(head) + len(outer)
    inner = aligned([I("JNZ", s0="r24", i=at), [I(name, d0="r1", s0="r2"), add("r24", -1)], mov("r3", status),
                     [I("MAC", d0="r4", s0="r1", s1="r8"), mov(status, "r0")], [I("MAC", d0="r5", s0="r3", s1="r8"), add("r2", 1)],
                     I("MUL", d0="r8", s0="r8", s1="r7")])
    tail = aligned([2, st("r4", "p1"), st("r5", "p1"), add("r25", -1), 1, I("JNZ", s0="r25", i=len(head)), 5])
    b = head + outer + inner + tail
    return b + finish(len(b))


def _powers(n: int) -> np.ndarray:
    """K^0 .. K^(n - 1) mod 2^32."""
    w = np.full(n, K, np.uint32)
    w[0] = 1
    return np.multiply.accumulate(w)


def _ieee(name: str, x: np.ndarray) -> np.ndarray:
    """The results at shift 0 in IEEE arithmetic (numpy): fp32 bits rounded to the nearest int32, halves to even, saturated, NaN to 2^31 - 1; or
    int32 to the nearest fp32."""
    if name == FIX:
        with np.errstate(invalid="ignore"):
            v = x.view(np.float32).astype(np.float64)
            out = np.where(np.isnan(v), 2**31 - 1, np.clip(np.rint(v), -(2**31), 2**31 - 1))
        return out.astype(np.int64).astype(np.uint32)
    return x.view(np.int32).astype(np.float32).view(np.uint32)


def _hashes(job: tuple[str, int, int]) -> tuple[int, int, int]:
    """The hashes (the sum of value i times K^i) of the results and flags of block k (the values k << 23 ..) at a shift, and the sum of the weights of
    the non-zero inputs. At shift 0 the results are IEEE's; the flags, and all of another shift, are the simulator's."""
    name, k, sh = job
    size = 1 << 15
    w0 = _powers(size)
    h = np.zeros(3, np.uint32)
    for i in range(0, 1 << 23, size):
        x = np.arange(size, dtype=np.uint32) + np.uint32((k << 23) + i)
        out, flags = (F.fix_from_fp32 if name == FIX else F.fp32_from_fix)(x, np.array(sh, np.int64))
        out = _ieee(name, x) if sh == 0 else out.view(np.uint32)
        w = w0 * np.uint32(pow(K, i, 1 << 32))
        h += np.array([(out * w).sum(dtype=np.uint32), (flags * w).sum(dtype=np.uint32), w[x != 0].sum(dtype=np.uint32)])
    return int(h[0]), int(h[1]), int(h[2])


def _moved(k: int, sh: int) -> int:
    """flt2fx: the block (sign and exponent) that at shift 0 gives the results of block k at shift sh."""
    e = k & 255
    return k if e in (0, 255) else k & 256 | min(max(e + sh, 1), 254)


def _at_shift(name: str, h0: dict[int, tuple[int, int, int]], k: int, sh: int) -> tuple[int, int]:
    """The hashes of block k at shift sh from those at shift 0: flt2fx moves the exponent, fx2flt lowers every non-zero result's exponent field."""
    if name == FIX:
        return h0[_moved(k, sh)][:2]
    return (h0[k][0] - (sh << 23) * h0[k][2]) & 0xFFFFFFFF, h0[k][1]


# (block, shift register) whose hashes the simulator computes at the shift itself
OWN_SHIFT = ((0, -32), (1, 31), (0x4F + 128, 17), (150, -7), (130, 5), (0x99, -20), (511, 31), (255, -32))


def _all_scalar(r: Report, name: str) -> None:
    shifts = r.pick(list(range(64)), [0, 32, 5])
    blocks = r.pick(8, 1)
    some_exponents = range(17, 255, 17)  # (14 of them)
    every = r.pick(list(range(512)), [0, 255, 256, 511, *some_exponents, *(256 + e for e in some_exponents)][:8])
    source = _moved if name == FIX else (lambda k, sh: k)  # the block whose hashes at shift 0 give those of block k at sh
    some = [(name, k, sh) for k, sh in OWN_SHIFT[:r.pick(8, 2)]]
    needed = sorted({source(k, (reg ^ 32) - 32) for k in every for reg in shifts} | {source(k, sh) for _, k, sh in some})
    h0 = dict(zip(needed, spread(_hashes, [(name, k, 0) for k in needed]), strict=True))
    for (_, k, sh), h in zip(some, spread(_hashes, some), strict=True):
        r.equal(f"block {k:#x} at shift {sh}: the simulator follows shift 0's rule", h[:2], _at_shift(name, h0, k, sh))
    code = _scalar_code(name, blocks)
    cycles = r.pick(1 << 29, 1 << 26)
    every = np.resize(every, -(-len(every) // (32 * blocks)) * 32 * blocks).tolist()  # (every core needs its blocks)
    got: list[np.ndarray] = []
    for at in range(0, len(shifts), 8):
        with Rig() as rig:  # (8 shifts share it: about 5 s of dispatches, nothing else in between)
            for reg in shifts[at:at + 8]:
                rows = []
                for first in range(0, len(every), 32 * blocks):
                    k = np.array(every[first:first + 32 * blocks], np.uint32)
                    data = np.stack([k << np.uint32(23), np.full_like(k, reg)], -1).reshape(32, -1).view(np.uint8)
                    rows.append(dispatch(rig, code, data, words=2 * blocks, cycles=cycles).reshape(-1, 2))
                got.append(np.concatenate(rows))
    for reg, o in zip(shifts, got, strict=True):
        sh = (reg ^ 32) - 32
        want = np.array([_at_shift(name, h0, k, sh) for k in every], np.uint32)
        r.arrays(f"shift {sh}: hashes of results and flags over 2^23 inputs", o, want,
                 lambda i: f"inputs {every[i] << 23:#010x}..{(every[i] << 23) + (1 << 23) - 1:#010x}")


@part
def to_int_all(r: Report) -> None:
    """mov .flt2fx is right on all 2^32 inputs at all 64 shifts, and at shift 0 it is IEEE's rounding to the nearest int32, halves to even."""
    _all_scalar(r, FIX)


@part
def to_float_all(r: Report) -> None:
    """mov .fx2flt is right on all 2^32 inputs at all 64 shifts, and at shift 0 it is bit for bit IEEE's int32 to fp32 (LLVM's sitofp)."""
    _all_scalar(r, FX)


# --- fp32 into block floating point -----------------------------------------------------------------------------------------

BFP8, BFP16, EBS = "VCONV_bfp16ebs8_fp32", "VCONV_bfp16ebs16_fp32", "VCONV_bfp16ebs16_ebs8"


def _bfp_blocks(rng: np.random.Generator) -> np.ndarray:
    """[n, 64] fp32 bits: blocks whose second half of the lanes is 0..30, 40, 64, 128 or 253 binades below the block's exponent with every bit pattern
    at the rounding position; blocks whose largest values are at and next to the mantissa overflow, at every exponent; and blocks of zeros, denormals,
    infinities and NaNs, mixed."""
    fr = []
    for d in [*range(31), 40, 64, 128, 253]:  # low significand bits for a shift of 17 + d: around the guard bit and the sticky bits
        g = min(17 + d - 1, 22)
        base = [0, 1, (1 << g) - 1, 1 << g, (1 << g) + 1, 3 << g, (3 << g) - 1, (3 << g) + 1, 0x7FFFFF, 0x7FFFFF & -(2 << g)]
        fr += [(d, x & 0x7FFFFF) for x in base]
    fr = np.array(fr, np.int64)  # [m, 2]: (d, fraction)
    rows = []
    for e in np.array([1, 2, 3, 23, 100, 127, 200, 253, 254, 255], np.int64):
        k = -(-len(fr) // 32)
        pick = np.resize(fr, (k * 32, 2)).reshape(k, 32, 2)
        for sign in (0, 1, 2):  # (positive, negative, random)
            v = np.zeros((k, 64), np.int64)
            sg = rng.integers(0, 2, (k, 64)) if sign == 2 else np.full((k, 64), sign)
            v[:, 0::2] = e << 23 | rng.integers(0, 1 << 22, (k, 32))  # (the anchors: in every block of 8)
            v[:, 1::2] = np.maximum(e - pick[..., 0], 0) << 23 | pick[..., 1]
            rows.append((v | sg << 31).astype(np.uint32))
    # the overflow of a mantissa: fractions around 127.0, 127.5 and 128.0 mantissa units
    near = np.array([0x7C0000, 0x7DFFFF, 0x7E0000, 0x7E0001, 0x7EFFFF, 0x7F0000, 0x7F0001, 0x7FFFFF, 0x7BFFFF, 0, 0x400000], np.uint32)
    e = np.arange(256, dtype=np.uint32)
    for s0 in (0, 1):
        for s1 in (0, 1):
            for f0 in near:
                v = np.zeros((256, 64), np.uint32)
                v[:] = e[:, None] << 23
                v[:, 0::4] = (np.uint32(s0) << 31 | e << 23 | f0)[:, None]
                v[:, 1::4] = (np.uint32(s1) << 31 | e << 23 | 0x7FFFFF)[:, None]
                v[:, 2::4] = (np.uint32(s0) << 31 | e << 23 | rng.integers(0, 1 << 23))[:, None]
                v[:, 3::4] = (np.maximum(e, 1) - 1)[:, None] << 23 | near[rng.integers(0, len(near), (256, 16))]
                rows.append(v)
                w = v.copy()  # only one value of the block is large
                w[:, 1:] = (np.maximum(e, 9) - 8)[:, None] << 23 | rng.integers(0, 1 << 23, (256, 63)).astype(np.uint32)
                rows.append(w)
    special = np.array([0, 0x80000000, 1, 0x80000001, 0x7FFFFF, 0x807FFFFF, 0x800000, 0x80800000, 0x3F800000, 0xBF800000,
                        0x7F800000, 0xFF800000, 0x7F800001, 0xFF800001, 0x7FC00000, 0xFFFFFFFF, 0x7FFFFFFF, 0x7F7FFFFF, 0xFF7FFFFF], np.uint32)
    for k in (1, 2, 3, 6, len(special)):
        pool = np.stack([rng.choice(special, k, replace=False) for _ in range(2048)])
        rows.append(np.take_along_axis(pool, rng.integers(0, k, (2048, 64)), 1))
    return np.concatenate(rows)


def _bfp(item: tuple[str, int, int], rng: np.random.Generator) -> list[Job]:
    name, rnd, stride = item
    v = _bfp_blocks(np.random.default_rng([1, *name.encode()]))[::stride]
    return [Job(I(name, dst="ex0", src="dm0"), states(dm0=v, crRnd=const(len(v), rnd), crF2BMask=const(len(v), 31)), name)]


@part
def block_floats(r: Report) -> None:
    """vconv into block floating point is right in all 16 modes on blocks with values at every distance below the largest and on special values."""
    sweep(r, _bfp, [(n, rnd, r.pick(1, 61)) for n in (BFP8, BFP16) for rnd in range(ROUNDING_MODES)], group=r.pick(1, 16))


JOBS = 8  # the same data that many times in one core: a hash that depends on what the run before left would differ
STEPS = -(-(1 << 23) // 56)
ANCHOR = 0x3F800000
INC = np.where(np.arange(16) % 8 == 0, 0, 56).astype(np.uint32)


def _fraction_lanes(d: int, sign: int) -> np.ndarray:
    """The first step: lane 0 of every 8 is 1.0, the others take successive fractions at exponent 127 - d."""
    v = np.full(64, ANCHOR, np.uint32)
    v[np.arange(64) % 8 != 0] = (sign << 31 | (127 - d) << 23) + np.arange(56)
    return v


def _fraction_code(name: str, *, jobs: int, steps: int) -> bytes:
    """Data: the increment (64 bytes), then per job 256 bytes of lanes and 64 with crRnd. Results per job: 16 words of mantissa hashes (bytes,
    h = 3 h + m), the hashes (sums of value times K^step) of el, of eh and of the flags."""
    head = aligned([set_("p0", DM), set_("p1", DM + OUT), set_("r25", jobs), set_("r7", K), set_("r6", 31), set_("r0", 0), 1, mov("crF2BMask", "r6"),
                    I("VLDA_dmx_lda_x_pstm_nrm_imm", dst="x8", ptr="p0", imm=64), 8])
    outer = aligned([*[I("VLDA_dmx_lda_x_pstm_nrm_imm", dst=f"x{k}", ptr="p0", imm=64) for k in range(4)],
                     *[lda("r3", "p0")] * 16, set_("r24", steps), 7, mov("crRnd", "r3"),
                     I("VSUB_8", d="x9", s1="x9", s2="x9"), set_("r10", 0), set_("r11", 0), set_("r12", 0), set_("r8", 1), mov("srF2BFlags", "r0"), 2])
    at = len(head) + len(outer)
    inner = aligned([*[I("VMOV_alu_mv_mv_x", dst=f"bm{h}0", src=f"x{k}") for k, h in enumerate(("ll", "lh", "hl", "hh"))], 1,
                     I(name, dst="ex4", src="dm0"), *[I("VADD_32", d=f"x{k}", s1=f"x{k}", s2="x8") for k in range(4)],
                     I("VADD_8", d="x5", s1="x9", s2="x9"), I("VADD_8", d="x4", s1="x4", s2="x9"),
                     mov("r4", "srF2BFlags"), mov("srF2BFlags", "r0"), I("VADD_8", d="x9", s1="x4", s2="x5"),
                     I("MOV_alu_mv_mv_mv_e_mv_el_to_r", dst="r1", src="el4"), I("MOV_alu_mv_mv_mv_e_mv_eh_to_r", dst="r2", src="eh4"),
                     I("MAC", d0="r12", s0="r4", s1="r8"), I("MAC", d0="r10", s0="r1", s1="r8"), I("MAC", d0="r11", s0="r2", s1="r8"),
                     [I("MUL", d0="r8", s0="r8", s1="r7"), add("r24", -1)], I("JNZ", s0="r24", i=at), 5])
    tail = aligned([I("VST_dmx_sts_x_pstm_nrm_imm", src="x9", ptr="p1", imm=64), *[st(f"r{k}", "p1") for k in (10, 11, 12)], *[st("r0", "p1")] * 13,
                    add("r25", -1), 1, I("JNZ", s0="r25", i=len(head)), 5])
    b = head + outer + inner + tail
    return b + finish(len(b))


def _fraction_hashes(job: tuple[int, int, int, int, int]) -> np.ndarray:
    """What ``_fraction_code`` gives with the simulator's arithmetic."""
    block, d, sign, rnd, steps = job
    h, he = np.zeros(64, np.uint8), np.zeros(3, np.uint32)
    first = _fraction_lanes(d, sign)
    inc = np.tile(INC, 4)
    size = 1 << 12
    for i in range(0, steps, size):
        k = np.arange(i, min(i + size, steps), dtype=np.uint32)
        m, e, f = F.bfp16_from_fp32(first + k[:, None] * inc, rnd, block)
        n = len(k)
        w3 = np.array([pow(3, n - 1 - j, 256) for j in range(n)], np.uint8)
        h = h * np.uint8(pow(3, n, 256)) + (m.view(np.uint8) * w3[:, None]).sum(0, dtype=np.uint8)
        wk = _powers(n) * np.uint32(pow(K, i, 1 << 32))
        cols = np.concatenate([e.copy().view(np.uint32), F.reduce_flags(f)[:, None].astype(np.uint32)], 1)
        he = he + (cols * wk[:, None]).sum(0, dtype=np.uint32)
    return np.concatenate([h.view(np.uint32), he])


def _all_fractions(r: Report, block: int) -> None:
    below = r.pick(range(10), (0, 8))
    jobs, steps, modes = r.pick(JOBS, 1), r.pick(STEPS, STEPS >> 6), ROUNDING_MODES
    cases = [(block, d, sign, rnd) for d in below for sign in (0, 1) for rnd in range(modes)]
    want = np.stack(list(spread(_fraction_hashes, [(*c, steps) for c in cases]))).reshape(len(below), 2 * modes, 19)
    code = _fraction_code(f"VCONV_bfp16ebs{block}_fp32", jobs=jobs, steps=steps)
    out = []
    with Rig() as rig:
        for d in below:
            data = np.zeros((32, 64 + jobs * 320), np.uint8)
            data[:, :64] = INC.view(np.uint8)
            for c, (sign, rnd) in enumerate((sign, rnd) for sign in (0, 1) for rnd in range(modes)):
                row = np.concatenate([_fraction_lanes(d, sign), np.full(16, rnd, np.uint32)])
                data[c, 64:] = np.tile(row, jobs).view(np.uint8)
            out.append(dispatch(rig, code, data, words=32 * jobs, cycles=1 << 27).reshape(32, jobs, 32)[:, :, :19])
    for d, got, expected in zip(below, out, want, strict=True):
        r.arrays(f"bfp16ebs{block}, {d} binades below: hashes of mantissas, exponents and flags", got, np.repeat(expected[:, None], jobs, axis=1),
                 lambda i, d=d: f"sign {i // modes}, crRnd {i % modes}, fractions at exponent {127 - d}")


@part
def block_fractions_8(r: Report) -> None:
    """vconv.bfp16ebs8.fp32 rounds all 2^23 fractions right, 0 to 9 binades below the block's largest value, both signs, all 16 modes."""
    _all_fractions(r, 8)


@part
def block_fractions_16(r: Report) -> None:
    """vconv.bfp16ebs16.fp32 rounds all 2^23 fractions right, 0 to 9 binades below the block's largest value, both signs, all 16 modes."""
    _all_fractions(r, 16)


# --- bfp16ebs8 into ebs16 -------------------------------------------------------------------------------------------------------

def _ebs_values(rng: np.random.Generator) -> np.ndarray:
    """[n, 72] (mantissas, exponent bytes): every mantissa at every exponent difference in either half (the larger exponent 255 and the difference
    itself), and every pair of exponents."""
    allm = np.arange(256, dtype=np.uint16).astype(np.uint8).reshape(32, 8)
    d = np.arange(256)
    m, e = [], []
    for low_first in (0, 1):
        for top in (np.full(256, 255), d):
            k = len(d) * len(allm)  # one (difference, 8 mantissas) per block pair
            dd, tt = np.repeat(d, len(allm)), np.repeat(top, len(allm))
            low = np.tile(allm, (len(d), 1))
            mm = rng.integers(0, 256, (k, 2, 8), np.uint8)
            mm[:, 0 if low_first else 1] = low
            ee = np.zeros((k, 2), np.uint8)
            ee[:, 0 if low_first else 1] = tt - dd
            ee[:, 1 if low_first else 0] = tt
            m.append(mm.reshape(-1, 64))  # 4 pairs per test
            e.append(ee.reshape(-1, 8))
    pairs = np.stack(np.meshgrid(d, d, indexing="ij"), -1).reshape(-1, 8).astype(np.uint8)
    pm = rng.integers(0, 256, (len(pairs), 64), np.uint8)
    pm[::3, :32] = 0
    return np.concatenate([np.concatenate([*m, pm]), np.concatenate([*e, pairs])], axis=1)


def _ebs(item: tuple[int, int], rng: np.random.Generator) -> list[Job]:
    rnd, stride = item
    x = _ebs_values(np.random.default_rng(2))[::stride]
    return [Job(I(EBS, dst="ex2", src="ex0"), states(ex0=x, crRnd=const(len(x), rnd), crF2BMask=const(len(x), 31)), EBS)]


@part
def ebs8_to_ebs16(r: Report) -> None:
    """vconv.bfp16ebs16.ebs8 shifts each half by its distance from the larger exponent, rounding as crRnd says, at every exponent pair."""
    sweep(r, _ebs, [(rnd, r.pick(1, 31)) for rnd in range(ROUNDING_MODES)], group=r.pick(4, 16))


# --- masks and sticky flags ----------------------------------------------------------------------------------------------------

F32 = np.array([0, 0x3F800000, 0x7F7FFFFF, 1, 0x7FC00000, 0xFF800000, 0xCF000001, 0x3FC00000], np.uint32)
BF = np.array([0, 0x3F80, 0x7F00, 1, 0x7FC0, 0xFF80, 0xCF01, 0x3FC0], np.uint16)


def _vector_cases(rng: np.random.Generator, n: int) -> list[tuple[I, dict, str, str]]:
    """(instruction, registers [n, ...] that raise flags, mask register, status register) of every vector conversion with flags."""
    pick = rng.integers(0, 8, (n, 64))
    big = np.where(pick[:, :1] < 4, F32[pick], F32[pick % 4])
    ex = np.concatenate([np.ones((n, 64), np.uint8), np.where(pick[:, :8] < 2, 255, 100).astype(np.uint8)], axis=1)
    return [(I(NARROW_W, dst="wl0", src="bmll0"), {"bmll0": F32[pick[:, :16]]}, "crF2FMask", "srF2FFlags"),
            (I(NARROW_X, dst="x0", src="cml0"), {"cml0": F32[pick[:, :32]]}, "crF2FMask", "srF2FFlags"),
            (I(FLOOR_W, dst="x2", src="wl0", shft="s0"), {"wl0": BF[pick[:, :16]], "s0": const(n, 3)}, "crF2IMask", "srF2IFlags"),
            (I(FLOOR_BM, dst="x2", src="bmll0", imm=1, shft="s0"), {"bmll0": BF[pick[:, :32]], "s0": const(n, 3)}, "crF2IMask", "srF2IFlags"),
            (I(BFP8, dst="ex0", src="dm0"), {"dm0": big}, "crF2BMask", "srF2BFlags"),
            (I(BFP16, dst="ex0", src="dm0"), {"dm0": big}, "crF2BMask", "srF2BFlags"),
            (I(EBS, dst="ex2", src="ex0"), {"ex0": ex}, "crF2BMask", "srF2BFlags")]


def _mask_jobs(item: int, rng: np.random.Generator) -> list[Job]:
    """Every mask with every old value of the status register on inputs that raise every flag."""
    if item == 0:
        k = np.arange(1024, dtype=np.uint32)
        return [Job(ins, states(**regs, **{mask: k & 31, status: k >> 5}), ins.name) for ins, regs, mask, status in _vector_cases(rng, 1024)]
    name, reg, mask, status = ((FIX, "s3", "crFPCnvFl2FxMask", "srFPCnvFl2Fx"), (FX, "s2", "crFPCnvFx2FlMask", "srFPCnvFx2Fl"))[item - 1]
    k = np.arange(65536, dtype=np.uint32)
    v = F32[rng.integers(0, 8, 65536)]
    v = v if name == FIX else np.where(v == 0, 0, v + 1)
    return [Job(I(name, d0="r1", s0="r2", m=reg), states(r2=v, **{reg: const(65536, 0), mask: k & 255, status: k >> 8}), name)]


@part
def masks(r: Report) -> None:
    """Every mask with every old value of the status register: what a conversion leaves in it is the old value or'ed with its masked flags."""
    sweep(r, _mask_jobs, [0, 1, 2], group=1)


@part
def mask_gates(r: Report) -> None:
    """A conversion's mask register only gates which flags reach its status register: the results do not depend on it."""
    n = r.pick(4096, 512)
    rng = r.rng()
    cases = _vector_cases(rng, n)
    for name, reg, mask, status in ((FIX, "s3", "crFPCnvFl2FxMask", "srFPCnvFl2Fx"), (FX, "s2", "crFPCnvFx2FlMask", "srFPCnvFx2Fl")):
        v = np.where(rng.random(n) < 0.5, F32[rng.integers(0, 8, n)], rng.integers(0, 1 << 32, n))
        cases.append((I(name, d0="r1", s0="r2", m=reg), {"r2": v.astype(np.uint32), reg: const(n, 0)}, mask, status))
    jobs = []
    other = []
    for ins, regs, mask, _ in cases:
        m = rng.integers(0, 256 if "Cnv" in mask else 32, n).astype(np.uint32)
        other.append(m)
        jobs += [Job(ins, states(**regs, **{mask: const(n, 255 if "Cnv" in mask else 31)})), Job(ins, states(**regs, **{mask: m}))]
    out = on_npu(jobs)
    for k, (ins, _, mask, status) in enumerate(cases):
        full, masked = out[2 * k], out[2 * k + 1]
        m = other[k]
        r.arrays(f"{ins.name}: flags under a random {mask}", get(masked, status), get(full, status) & m)
        dst = str(ins.ops.get("dst", ins.ops.get("d0")))
        r.arrays(f"{ins.name}: results under a random {mask}", get(masked, dst), get(full, dst))


# --- facts with expected values of their own ----------------------------------------------------------------------------------

ZERO, INF, NAN, TINY, OVER, INEXACT, SATURATED = 1, 2, 4, 8, 16, 32, 64  # the flags of the status registers


def _narrow_one(rig: Rig, values: np.ndarray, *, rnd: int) -> tuple[np.ndarray, np.ndarray]:
    """vconv.bf16.fp32 of fp32 bits [n], each in all 16 lanes of a test of its own, with all flags enabled -> (bf16 bits [n], flags [n])."""
    n = len(values)
    s = states(bmll0=np.repeat(values[:, None].astype(np.uint32), 16, axis=1), crRnd=const(n, rnd), crF2FMask=const(n, 31))
    o = run(rig, isa.program([I(NARROW_W, dst="wl0", src="bmll0")], pad=False), s)
    assert done(o).all()
    return get(o, "wl0", np.uint16)[:, 0].copy(), get(o, "srF2FFlags").copy()


def _floor_one(rig: Rig, values: np.ndarray, *, shift: int = 0, rnd: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """vfloor of bf16 bits [n], each in all lanes of a test of its own -> (int32 [n], flags [n])."""
    n = len(values)
    s = states(wl0=np.repeat(values[:, None].astype(np.uint16), 16, axis=1), s0=const(n, shift), crRnd=const(n, rnd), crF2IMask=const(n, 31))
    o = run(rig, isa.program([I(FLOOR_W, dst="x2", src="wl0", shft="s0")], pad=False), s)
    assert done(o).all()
    return get(o, "x2", np.int32)[:, 0].copy(), get(o, "srF2IFlags").copy()


def _scalar_one(rig: Rig, name: str, values: np.ndarray, *, shift: int | np.ndarray = 0, rnd: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """mov .flt2fx or .fx2flt of 32-bit values [n] -> (results [n], flags [n])."""
    reg, mask, status = ("s3", "crFPCnvFl2FxMask", "srFPCnvFl2Fx") if name == FIX else ("s2", "crFPCnvFx2FlMask", "srFPCnvFx2Fl")
    n = len(values)
    s = states(r2=values.astype(np.uint32), **{reg: np.broadcast_to(np.asarray(shift), n).astype(np.uint32), mask: const(n, 255), "crRnd": const(n, rnd)})
    o = run(rig, isa.program([I(name, d0="r1", s0="r2", m=reg)], pad=False), s)
    assert done(o).all()
    return get(o, "r1").copy(), get(o, status).copy()


def _bfp_one(rig: Rig, values: np.ndarray, *, rnd: int, block: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """vconv into block floating point of fp32 bits [n, 64] -> (int8 mantissas [n, 64], exponent bytes [n, 8], flags [n])."""
    n = len(values)
    s = states(dm0=values.astype(np.uint32), crRnd=const(n, rnd), crF2BMask=const(n, 31))
    o = run(rig, isa.program([I(BFP8 if block == 8 else BFP16, dst="ex0", src="dm0")], pad=False), s)
    assert done(o).all()
    ex = get(o, "ex0")
    return ex[:, :64].view(np.int8).copy(), ex[:, 64:].copy(), get(o, "srF2BFlags").copy()


def _bits(x: float) -> int:
    return int(np.float32(x).view(np.uint32))


@part
def flag_bits(r: Report) -> None:
    """Flags: 1 zero, 2 infinity (vconv.bf16 only), 4 NaN, 8 non-zero to zero, 16 overflow or saturation; scalar: 1, 4, 32 inexact, 64 saturated."""
    with Rig() as rig:
        inf, nan = 0x7F800000, 0x7FC00000
        for what, v, flags in (("zero", 0, ZERO), ("infinity", inf, INF), ("-infinity", inf | 1 << 31, INF), ("NaN", nan, NAN),
                               ("a tiny value", 1, ZERO | TINY), ("the largest fp32", 0x7F7FFFFF, INF | OVER), ("an inexact value", 0x3F800001, 0),
                               ("1.0", _bits(1), 0)):
            _, got = _narrow_one(rig, np.array([v] * 16), rnd=12)
            r.equal(f"vconv.bf16.fp32 of {what}: flags", got.tolist(), [flags] * 16)
        for what, v, flags in (("zero", 0, ZERO), ("infinity", 0x7F80, OVER), ("-infinity", 0xFF80, OVER), ("NaN", 0x7FC0, NAN), ("a denormal", 1, ZERO | TINY),
                               ("2^127", 0x7F00, OVER), ("1.5", 0x3FC0, 0), ("-1.5", 0xBFC0, 0)):
            _, got = _floor_one(rig, np.array([v] * 16))
            r.equal(f"vfloor of {what}: flags", got.tolist(), [flags] * 16)
        for what, v, flags in (("zero", 0, ZERO), ("NaN", nan, NAN), ("0.5", _bits(0.5), ZERO | INEXACT), ("1.5", _bits(1.5), INEXACT),
                               ("1.0", _bits(1), 0), ("the largest fp32", 0x7F7FFFFF, SATURATED), ("infinity", inf, INEXACT | SATURATED),
                               ("-infinity", inf | 1 << 31, INEXACT | SATURATED), ("a denormal", 1, ZERO | INEXACT)):
            _, got = _scalar_one(rig, FIX, np.array([v] * 16))
            r.equal(f"mov .flt2fx of {what}: flags", got.tolist(), [flags] * 16)
        for what, v, flags in (("0", 0, ZERO), ("2^31 - 1", 0x7FFFFFFF, INEXACT), ("5", 5, 0)):
            _, got = _scalar_one(rig, FX, np.array([v] * 16))
            r.equal(f"mov .fx2flt of {what}: flags", got.tolist(), [flags] * 16)
        for what, v, flags in (("1.1", _bits(1.1), 0), ("NaN", nan, OVER), ("infinity", inf, OVER), ("a denormal", 1, 0), ("zero", 0, 0)):
            _, _, got = _bfp_one(rig, np.full((16, 64), v), rnd=12)
            r.equal(f"vconv into block floats of {what}: flags", got.tolist(), [flags] * 16)


@part
def block_float_flags(r: Report) -> None:
    """crF2BMask and srF2BFlags keep 5 bits; the conversions into block floating point raise only bit 4, finite inputs included (2^127 * 1.999999)."""
    with Rig() as rig:
        s = states(dm0=np.zeros((16, 64), np.uint32), crF2BMask=const(16, 0xFFFFFFFF), srF2BFlags=const(16, 0xFFFFFFFF))
        o = run(rig, isa.program([I(BFP8, dst="ex0", src="dm0")], pad=False), s)
        r.equal("crF2BMask written with all ones", get(o, "crF2BMask").tolist(), [31] * 16)
        r.equal("srF2BFlags written with all ones", get(o, "srF2BFlags").tolist(), [31] * 16)
        v = _bfp_blocks(np.random.default_rng([2, r.seed]))[::r.pick(1, 17)]
        v = v[:len(v) // 16 * 16]
        seen = 0
        for rnd in range(16):
            _, _, flags = _bfp_one(rig, v, rnd=rnd)
            seen |= int(np.bitwise_or.reduce(flags))
        r.equal("all flags over blocks of every kind and all modes", seen, OVER)
        big = np.zeros((16, 64), np.uint32)
        big[:, 0] = 254 << 23 | 0x7FFFFF  # the mantissa 127.999999 of exponent 254 rounds to 128: exponent 255
        _, e, flags = _bfp_one(rig, big, rnd=12)
        r.equal("a finite value of exponent 254 that rounds up: flags", flags.tolist(), [OVER] * 16)
        r.equal("... and its exponent byte", e[:, 0].tolist(), [255] * 16)


def _rounded(value: int, shift: int, rnd: int) -> int:
    """value / 2^shift as crRnd says, in Python's integers."""
    q, f = divmod(value, 1 << shift)
    half = 1 << shift - 1
    if rnd < 8:
        up = (False, True, value < 0, value > 0, q % 2 == 1, q % 2 == 0, q % 2 == 1, q % 2 == 0)[rnd]
        return q + (f != 0 and up)
    tie = {8: False, 9: True, 10: value < 0, 11: value > 0, 12: q % 2 == 1, 13: q % 2 == 0, 14: q % 2 == 1, 15: q % 2 == 0}[rnd]
    return q + (f > half or (f == half and tie))


@part
def rounding(r: Report) -> None:
    """The 16 crRnd modes of vconv: 4 and 6 send an inexact value to its even neighbour, 5 and 7 to its odd one, 14 and 15 repeat 12 and 13."""
    rng = r.rng()
    n = r.pick(1024, 128)
    # fp32 to bf16: the low 16 bits are rounded off; every relation of them to the half, both parities and signs
    mag = (rng.integers(1, 250, n) << 23 | rng.integers(0, 128, n) << 16 | rng.choice([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0x1234, 0xC000], n))
    sign = rng.integers(0, 2, n)
    values = mag | sign << 31
    # block floats: a block of 1.0 and values k + j / 8 sixty-fourths, so that their mantissas are (k + j / 8) rounded
    eighths = rng.integers(-126 * 8, 126 * 8, (n // 16, 64))
    eighths[:, ::8] = 64 * 8
    blocks = (eighths / (8 * 64)).astype(np.float32).view(np.uint32)
    with Rig() as rig:
        for rnd in range(16):
            got, _ = _narrow_one(rig, values, rnd=rnd)
            want = [s << 15 | abs(_rounded(-int(m) if s else int(m), 16, rnd)) for m, s in zip(mag.tolist(), sign.tolist(), strict=True)]
            r.arrays(f"vconv.bf16.fp32, crRnd {rnd}", got, np.array(want, np.uint16), lambda i: f"fp32 {values[i]:#010x}")
            m, e, _ = _bfp_one(rig, blocks, rnd=rnd)
            want = np.array([[_rounded(v, 3, rnd) for v in row] for row in eighths.tolist()], np.int8)
            r.arrays(f"vconv into block floats, crRnd {rnd}: mantissas", m, want, lambda i: f"64 * values {(eighths[i][:8] / 8).tolist()} ...")
            r.arrays(f"vconv into block floats, crRnd {rnd}: exponents", e, np.full((len(blocks), 8), 127, np.uint8))


@part
def denormals(r: Report) -> None:
    """vconv between bf16 and fp32 and vfloor keep denormals; vconv into block floats flushes them to zero in every mode; mov .flt2fx flushes, inexact."""
    with Rig() as rig:
        wide = np.array([1, 0x8001, 0x7F, 0x807F] * 4, np.uint16)[:, None].repeat(16, 1)
        s = states(wl0=wide)
        o = run(rig, isa.program([I(WIDEN[0], dst="bmll0", src="wl0")], pad=False), s)
        r.arrays("bf16 denormals to fp32", get(o, "bmll0", np.uint32), wide.astype(np.uint32) << 16)
        got, _ = _narrow_one(rig, np.array([0x00010000, 0x80010000, 0x007F0000, 0x00800000 - 0x10000] * 4), rnd=12)
        r.arrays("fp32 denormals to bf16 keep their value", got, np.array([1, 0x8001, 0x7F, 0x7F] * 4, np.uint16))
        values, _ = _floor_one(rig, np.array([0x8001, 0x807F, 1, 0x7F] * 4, np.uint16), shift=0)
        r.arrays("vfloor of a denormal: -1 if negative, else 0", values, np.array([-1, -1, 0, 0] * 4, np.int32))
        for rnd in range(16):
            m, _, _ = _bfp_one(rig, np.tile(np.array([_bits(1), 0x80000001, 1, 0x807FFFFF] * 16, np.uint32), (16, 1)), rnd=rnd)
            r.equal(f"vconv into block floats, crRnd {rnd}: a denormal's mantissa (no -1 in floor)", m[0, 1:4].tolist(), [0, 0, 0])
        out, flags = _scalar_one(rig, FIX, np.array([1, 0x807FFFFF] * 8))
        r.equal("mov .flt2fx of denormals: zero", out.tolist(), [0] * 16)
        r.equal("mov .flt2fx of denormals: zero and inexact", flags.tolist(), [ZERO | INEXACT] * 16)


@part
def block_float_specials(r: Report) -> None:
    """Block floats have no infinity or NaN: exponent 255 is read as a number. The exponent byte saturates at 255, the mantissas keep exponent 256."""
    with Rig() as rig:
        for what, v, mantissa in (("infinity", 0x7F800000, 64), ("-infinity", 0xFF800000, -64), ("a NaN of fraction 0.5", 0x7FC00000, 96),
                                  ("a NaN of fraction 0.25", 0x7FA00000, 80)):
            m, e, _ = _bfp_one(rig, np.full((16, 64), v, np.uint32), rnd=12)
            r.equal(f"{what} read as a number: mantissa", m[0, :2].tolist(), [mantissa] * 2)
            r.equal(f"{what} read as a number: exponent byte", e[0, :2].tolist(), [255] * 2)
        # 1.999999... * 2^128 rounds to 128 * 2^1: exponent 256 does not fit
        m, e, flags = _bfp_one(rig, np.full((16, 64), 0x7FFFFFFF, np.uint32), rnd=12)
        r.equal("a block that needs exponent 256: exponent byte", e[0].tolist(), [255] * 8)
        r.equal("... mantissas of exponent 256, so that the block reads as half its values", m[0].tolist(), [64] * 64)
        r.equal("... flags", flags.tolist(), [OVER] * 16)


@part
def block_float_exponent(r: Report) -> None:
    """A positive mantissa that rounds to 128 raises the block's exponent and the block is rounded again from the fp32 inputs; -128 stays."""
    with Rig() as rig:
        v = np.full((16, 64), _bits(2.6 / 64), np.uint32)  # mantissa 2.6 at exponent 127 (3), 1.3 at 128 (1; from the mantissa 3: 2)
        v[:, ::8] = 0x3FFFFFFF  # 127.999999 at exponent 127: rounds to 128
        m, e, _ = _bfp_one(rig, v, rnd=12)
        r.equal("a block with a mantissa 127.999999: its exponent", e[0].tolist(), [128] * 8)
        r.equal("... its mantissa, rounded at the new exponent", m[0, :2].tolist(), [64, 1])
        v[:, ::8] = 0xBFFFFFFF  # -127.999999
        m, e, _ = _bfp_one(rig, v, rnd=12)
        r.equal("a block with a mantissa -127.999999: its exponent", e[0].tolist(), [127] * 8)
        r.equal("... its mantissas", m[0, :2].tolist(), [-128, 3])
        small = np.full((16, 64), _bits(2.0 ** -125), np.uint32)
        for block in (8, 16):
            m, e, _ = _bfp_one(rig, small, rnd=12, block=block)
            r.equal(f"a block whose largest value is 2^-125 (ebs{block}): exponent byte", e[0].tolist(), [2] * 8)
            r.equal(f"... mantissa (ebs{block})", m[0].tolist(), [64] * 64)


@part
def nan_narrowing(r: Report) -> None:
    """An fp32 NaN narrows to bf16 by cutting its payload to 7 bits, without rounding; a cut payload of 0 becomes 1. In every mode."""
    values = np.array([0x7F800001, 0x7F80FFFF, 0x7F810000, 0x7FC0FFFF, 0x7FFFFFFF, 0xFFC18000, 0xFF800001, 0x7FD5AAAA] * 2, np.uint32)
    want = np.array([0x7F81, 0x7F81, 0x7F81, 0x7FC0, 0x7FFF, 0xFFC1, 0xFF81, 0x7FD5] * 2, np.uint16)
    with Rig() as rig:
        for rnd in range(16):
            got, flags = _narrow_one(rig, values, rnd=rnd)
            r.arrays(f"crRnd {rnd}: NaNs", got, want, lambda i: f"fp32 {values[i]:#010x}")
            r.equal(f"crRnd {rnd}: flags", flags.tolist(), [NAN] * 16)


@part
def fixed_modes(r: Report) -> None:
    """mov .flt2fx and .fx2flt round to nearest even, and vfloor floors, whatever crRnd says."""
    rng = r.rng()
    n = r.pick(1024, 128)
    x = (rng.integers(-(1 << 20), 1 << 20, n) / 4).astype(np.float32)  # many ties
    big = rng.integers(-(1 << 31), 1 << 31, n)
    big = np.where(rng.random(n) < 0.5, big, (big & ~0xFF) | 0x80).astype(np.int64)  # many ties
    bf = rng.integers(0, 65536, n).astype(np.uint16)
    bf = np.where(bf & 0x7F80 == 0x7F80, bf & 0x3FFF, bf).astype(np.uint16)
    with Rig() as rig:
        for rnd in range(16):
            out, _ = _scalar_one(rig, FIX, x.view(np.uint32), rnd=rnd)
            r.arrays(f"mov .flt2fx, crRnd {rnd}", out.view(np.int32), np.rint(x).astype(np.int32), lambda i: f"{x[i]}")
            out, _ = _scalar_one(rig, FX, big.astype(np.uint32), rnd=rnd)
            r.arrays(f"mov .fx2flt, crRnd {rnd}", out, big.astype(np.int32).astype(np.float32).view(np.uint32), lambda i: f"{big[i]}")
            got, _ = _floor_one(rig, bf, shift=3, rnd=rnd)
            exact = (bf.astype(np.uint32) << 16).view(np.float32).astype(np.float64) * 8
            r.arrays(f"vfloor, crRnd {rnd}", got, np.clip(np.floor(exact), -(2**31), 2**31 - 1).astype(np.int32), lambda i: f"bf16 {bf[i]:#06x}")


@part
def casts(r: Report) -> None:
    """One instruction each: sitofp, (float)v * 2^-k (mov .fx2flt, s2 = k), lrint(x * 2^k) (mov .flt2fx, s3 = k); fptosi truncates and is none."""
    rng = r.rng()
    n = r.pick(65536, 2048)
    v = (rng.integers(-(1 << 31), 1 << 31, n) >> rng.integers(0, 32, n)).astype(np.int32)
    x = (rng.integers(-(1 << 30), 1 << 30, n).astype(np.float32) * (2.0 ** -rng.integers(0, 24, n)).astype(np.float32)).astype(np.float32)
    k = rng.integers(-32, 32, n)
    with Rig() as rig:
        out, _ = _scalar_one(rig, FX, v.view(np.uint32))
        r.arrays("sitofp is mov .fx2flt with s2 = 0", out, v.astype(np.float32).view(np.uint32), lambda i: f"{v[i]}")
        out, _ = _scalar_one(rig, FX, v.view(np.uint32), shift=k & 63)
        r.arrays("(float)v * 2^-k is mov .fx2flt with s2 = k", out, (v.astype(np.float32) * np.float32(2.0) ** -k).astype(np.float32).view(np.uint32),
                 lambda i: f"{v[i]}, k {k[i]}")
        out, _ = _scalar_one(rig, FIX, x.view(np.uint32))
        r.arrays("lrint(x) is mov .flt2fx with s3 = 0 (below 2^31)", out.view(np.int32), np.rint(x).astype(np.int32), lambda i: f"{x[i]}")
        k2 = rng.integers(-32, 32, n)
        scaled = np.rint(x.astype(np.float64) * 2.0 ** k2)
        fits = np.abs(scaled) < 2**31
        out, _ = _scalar_one(rig, FIX, x.view(np.uint32), shift=k2 & 63)
        r.arrays("lrint(x * 2^k) is mov .flt2fx with s3 = k", np.where(fits, out.view(np.int32), 0), np.where(fits, scaled, 0).astype(np.int32),
                 lambda i: f"{x[i]}, k {k2[i]}")
        halves = np.tile(np.array([1.5, -1.5, 2.5, -0.75], np.float32), 4)
        out, _ = _scalar_one(rig, FIX, halves.view(np.uint32))
        r.equal("mov .flt2fx of 1.5, -1.5, 2.5, -0.75 rounds (fptosi gives 1, -1, 2, 0)", out.view(np.int32)[:4].tolist(), [2, -2, 2, -1])


@part
def ebs_without_normalising(r: Report) -> None:
    """vconv.bfp16ebs16.ebs8 never normalises, and takes the larger of the two exponents even when the half that has it is all zero."""
    with Rig() as rig:
        for what, halves, exps, want, exp in (("small mantissas", (1, -3), (100, 100), (1, -3), 100),
                                             ("a zero half with the larger exponent", (0, 100), (200, 100), (0, 0), 200),
                                             ("a zero half with the larger exponent, 3 binades", (64, 0), (100, 103), (8, 0), 103)):
            x = np.zeros((16, 72), np.uint8)
            x[:, :64] = np.tile(np.repeat(np.array(halves, np.int8), 8), 4).view(np.uint8)
            x[:, 64:] = np.tile(np.array(exps, np.uint8), 4)
            o = run(rig, isa.program([I(EBS, dst="ex2", src="ex0")], pad=False), states(ex0=x, crRnd=const(16, 12)))
            got = get(o, "ex2")
            r.equal(f"{what}: mantissas", got[0, :16].view(np.int8).tolist(), [want[0]] * 8 + [want[1]] * 8)
            r.equal(f"{what}: exponents", got[0, 64:66].tolist(), [exp] * 2)


# --- the cycles of the mask registers and the flags ---------------------------------------------------------------------------

QNAN = 0x7FC00000
# values and the flags they raise, of five inputs
NARROWS = [(QNAN, 4), (0x7F800000, 2), (0, 1), (0x7F7FFFFF, 18), (1, 9)]
FLOORS = [(0x7FC07FC0, 4), (0x7F807F80, 16), (0, 1), (0x00010001, 9), (0x3F803F80, 0)]
BLOCKS = [(0x3F800000, 0), (0, 0), (QNAN, 16), (0x3F800000, 0), (0, 0)]
EBLOCKS = [(0x01010101, 0), (0, 0), (0xFFFFFFFF, 16), (0x02020202, 0), (0, 0)]
FIXES = [(QNAN, 4), (0x3F000000, 33), (0x7F7FFFFF, 64), (0, 1), (0x3F800000, 0)]
FXES = [(0, 1), (0x7FFFFFFF, 32), (5, 0), (0, 1), (3, 0)]
# def: the operands but the source, the source operand, five source registers, the inputs, mask and status register
TIMED = {
    NARROW_W: ({"dst": "wl0"}, "src", [f"bmll{k}" for k in range(5)], NARROWS, "crF2FMask", "srF2FFlags"),
    NARROW_X: ({"dst": "x0"}, "src", [f"cml{k}" for k in range(5)], NARROWS, "crF2FMask", "srF2FFlags"),
    BFP8: ({"dst": "ex0"}, "src", [f"dm{k}" for k in range(5)], BLOCKS, "crF2BMask", "srF2BFlags"),
    BFP16: ({"dst": "ex0"}, "src", [f"dm{k}" for k in range(5)], BLOCKS, "crF2BMask", "srF2BFlags"),
    EBS: ({"dst": "ex0"}, "src", [f"ex{k + 2}" for k in range(5)], EBLOCKS, "crF2BMask", "srF2BFlags"),
    FLOOR_W: ({"dst": "x0", "shft": "s0"}, "src", [f"wl{k + 2}" for k in range(5)], FLOORS, "crF2IMask", "srF2IFlags"),
    FLOOR_BM: ({"dst": "x0", "shft": "s0", "imm": 1}, "src", [f"bmll{k}" for k in range(5)], FLOORS, "crF2IMask", "srF2IFlags"),
    FIX: ({"d0": "r1"}, "s0", [f"r{k + 10}" for k in range(5)], FIXES, "crFPCnvFl2FxMask", "srFPCnvFl2Fx"),
    FX: ({"d0": "r1"}, "s0", [f"r{k + 10}" for k in range(5)], FXES, "crFPCnvFx2FlMask", "srFPCnvFx2Fl"),
}
OTHER = 8  # a bit that the first flag of no list above has
OFFSETS = list(range(-5, 5))  # a move, that many cycles before the conversion
DISTANCES = list(range(1, 12))


def _before(w: I, i: I, o: int) -> list:
    """w, o cycles before i (0: in its bundle, negative: after)."""
    if o == 0:
        return [[w, i]]
    a, b = (w, i) if o > 0 else (i, w)
    return [a, abs(o) - 1, b] if abs(o) > 1 else [a, b]


def _timing(rig: Rig, name: str) -> tuple[list[int], list[int], list[int], list[int]]:
    """On an input that raises a flag: (1) the status after a move into the mask register at each offset, the mask 0 before; (2) what a move from the
    status register at each distance sees; (3) the status after a move of ``OTHER`` into it at each offset; (4) the instruction on the five inputs in five
    successive cycles, and what a move at each distance after the first sees."""
    ops, src, regs, inputs, mask, status = TIMED[name]
    ins = [I(name, **ops, **{src: reg}) for reg in regs]
    one = next(k for k, (_, f) in enumerate(inputs) if f)
    code = [isa.program(_before(mov(mask, "r5"), ins[one], o), pad=False) for o in OFFSETS]
    code += [isa.program([ins[one], *([d - 1] if d > 1 else []), mov("r6", status)], pad=False) for d in DISTANCES]
    code += [isa.program(_before(mov(status, "r7"), ins[one], o), pad=False) for o in OFFSETS]
    for d in DISTANCES:
        seq: list = [[i] for i in ins] + [[] for _ in range(8)]
        seq[d] = [*seq[d], mov("r6", status)]
        code.append(isa.program([b if b else 1 for b in seq], pad=False))
    na, nb = len(OFFSETS), len(DISTANCES)
    s = blank(len(code))
    for reg, (v, _) in zip(regs, inputs, strict=True):
        put(s, reg, np.full((len(s), nbytes(reg) // 4), v, np.uint32))
    put(s, "r5", 255)
    put(s, "r7", OTHER)
    put(s, "crRnd", 12)
    m = np.full(len(s), 255)
    m[:na] = 0
    put(s, mask, m & (255 if "Cnv" in mask else 31))
    o = run(rig, code, s)
    assert done(o).all()
    end, r6 = get(o, status), get(o, "r6")
    a, b, c = end[:na], r6[na:na + nb], end[na + nb:2 * na + nb]
    return a.tolist(), b.tolist(), c.tolist(), r6[len(s) - nb:].tolist()


def _measured(r: Report) -> list[tuple[str, int, int, int, tuple[list[int], list[int], list[int], list[int]]]]:
    """Per def: (name, the documented cycle of the mask's read, of the status register's write, the flag, what ``_timing`` gives)."""
    out = []
    with Rig() as rig:
        for name in TIMED:
            ops, src, regs, inputs, mask, status = TIMED[name]
            documented = isa.cycles(name, I(name, **ops, **{src: regs[0]}).ops)
            read, write = documented["use " + mask][0], documented["def " + status][0]
            assert read is not None and write is not None
            out.append((name, read, write, next(f for _, f in inputs if f), _timing(rig, name)))
    return out


@part
def mask_reads(r: Report) -> None:
    """A conversion reads its mask register in cycle 1 (vconv.bf16.fp32, mov .flt2fx, .fx2flt), 2 (vfloor) or 3 (into block floats)."""
    for name, read, _, flag, (masked, _, _, _) in _measured(r):
        want = [flag * (o >= 2 - read) for o in OFFSETS]  # (a move writes at the end of its first cycle)
        r.equal(f"{name}: flags after a move into the mask {OFFSETS[0]}..{OFFSETS[-1]} cycles before (read in cycle {read})", masked, want)


@part
def flag_cycles(r: Report) -> None:
    """A conversion writes its status register in cycle 2 (vconv.bf16.fp32), 3 (vfloor and into block floats) or 1 (mov .flt2fx, .fx2flt)."""
    for name, _, write, flag, (_, seen, _, _) in _measured(r):
        r.equal(f"{name}: flags that a move from the status register sees at distance {DISTANCES[0]}..{DISTANCES[-1]} (written in cycle {write})",
                seen, [flag * (d >= write) for d in DISTANCES])


@part
def flags_lost_to_a_move(r: Report) -> None:
    """A move into a status register that lands in the cycle of a conversion's flags wins: the flags are lost."""
    for name, _, write, flag, (_, _, after, _) in _measured(r):
        r.equal(f"{name}: status after a move of 8 into it {OFFSETS[0]}..{OFFSETS[-1]} cycles before (flags land in cycle {write})", after,
                [OTHER | flag * (o > 1 - write) for o in OFFSETS])


@part
def flags_accumulate(r: Report) -> None:
    """Conversions in successive cycles each add their flags, and a move sees those of the ones that have written by then."""
    for name, _, write, _, (_, _, _, seen) in _measured(r):
        inputs = TIMED[name][3]
        want = [int(np.bitwise_or.reduce([f for _, f in inputs[:max(0, min(5, d - write + 1))]] or [0])) for d in DISTANCES]
        r.equal(f"{name}: what a move sees at distance {DISTANCES[0]}..{DISTANCES[-1]} after the first of five", seen, want)
