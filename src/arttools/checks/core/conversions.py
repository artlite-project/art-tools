"""The integer conversions between vector and accumulator lanes: shift-round-saturate (vsrs), upshift (vups), vpack and vunpack.

Every test compares the whole state of a core after it. Most programs hold several conversions of one kind, from and to different registers under the same
control registers: a test then carries 5 to 8 times the lanes."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import blank, done, get, nbytes, put
from ...npu.harness import run
from ...npu.rig import Rig
from ...sim import convert_integer, integer_formats, machine
from ..report import Report, compare, describe_state, part
from ..sweep import Job, on_npu
from ..work import spread

SRS, UPS, PACK, UNPACK = convert_integer.SRS, convert_integer.UPS, convert_integer.PACK, convert_integer.UNPACK
ITEM = 1 << 15  # tests that one process makes, runs and judges at a time
CONTROLS = {"VSRS": ("crSRSMode", "srsSign", "crSat", "crRnd"), "VUPS": ("crUPSMode", "upsSign", "crSat"), "VPAC": ("crPackSize", "packSign", "crSat"),
            "VUNP": ("crUnpackSize", "unpackSign")}
ROUNDING_MODES = 16

Test = tuple[str, list, np.ndarray]  # label, the program (instructions and numbers of empty cycles), the states
Make = Callable[[tuple, np.random.Generator], list[Test]]


def _simulated(body: list, s: np.ndarray) -> np.ndarray:
    """The instructions of a program without dependencies that the empty cycles do not wait for, one after the other."""
    return machine.run([x for x in body if isinstance(x, I)], s)


def _describe(body: list, before: np.ndarray, got: np.ndarray, expected: np.ndarray) -> str:
    """The first instruction whose destination differs, and the registers that do."""
    ins = [x for x in body if isinstance(x, I)]
    a, b = got[None], expected[None]
    wrong = next((i for i in ins if "dst" in i.ops and (get(a, str(i.ops["dst"])) != get(b, str(i.ops["dst"]))).any()), ins[0])
    return f"{wrong}: {describe_state(wrong, before, got, expected)}"


def _group(job: tuple[Make, list, int]) -> list[tuple[str, int, int, list[str]]]:
    make, items, seed = job
    tests = [t for x in items for t in make(x, np.random.default_rng([seed, *f"{getattr(make, '__name__', '')} {x}".encode()]))]
    jobs = [Job(body, s, label) for label, body, s in tests]
    out = []
    for (label, body, _), j, h in zip(tests, jobs, on_npu(jobs), strict=True):
        m = _simulated(body, j.states)
        wrong = np.flatnonzero(compare(h, m) | ~done(h))
        out.append((label, len(h), len(wrong), [_describe(body, j.states[i], h[i], m[i]) for i in wrong[:2]]))
    return out


def _sweep(r: Report, make: Make, items: list, *, group: int = 1) -> None:
    """``make(item, rng)`` gives the tests of an item; items run in processes of their own, ``group`` of them sharing one use of the NPU."""
    todo = [(make, items[i:i + group], r.seed) for i in range(0, len(items), group)]
    total: dict[str, list] = {}
    for result in spread(_group, todo):
        for label, n, bad, differences in result:
            t = total.setdefault(label, [0, 0, []])
            t[0] += n
            t[1] += bad
            t[2] += differences
    for label, (n, bad, differences) in total.items():
        r.count(label, n, bad, differences)


# --- operands and values --------------------------------------------------------------------------------------------------

def _packed(name: str) -> list[I]:
    """Up to 8 instructions of a def, each with a source and a destination of its own (and one shift register)."""
    classes = {o["name"]: isa.CLASSES[o["class"]] for o in isa.INS[name]["operands"]}
    k = min(8, len(classes["src"]), len(classes["dst"]))
    return [I(name, **{key: "s0" if key == "su" else regs[i] for key, regs in classes.items()}) for i in range(k)]


def _factor(name: str) -> int:
    return 2 if "_2x_" in name else 4


def _background(n: int, rng: np.random.Generator) -> np.ndarray:
    """States with random vector and accumulator registers, so that a lane that an instruction leaves alone shows."""
    s = blank(n)
    s[:, :3392] = rng.integers(0, 256, (1, 3392), np.uint8)
    return s


def _put(s: np.ndarray, **regs: np.ndarray) -> None:
    for reg, v in regs.items():
        put(s, reg, np.asarray(v).astype(np.uint32))


def _grid(*sizes: int) -> list[np.ndarray]:
    return [a.reshape(-1) for a in np.meshgrid(*[np.arange(k) for k in sizes], indexing="ij")]


def _around_powers(bits: int) -> np.ndarray:
    """The bit patterns within 2 of 2**k and -2**k for every k below ``bits`` (at most 32)."""
    p = np.array([1 << k for k in range(bits)], np.int64)
    v = np.concatenate([sign * p + d for sign in (1, -1) for d in (-2, -1, 0, 1, 2)])
    return np.unique(v & (1 << bits) - 1)


def _spread_values(values: np.ndarray, lanes: int) -> np.ndarray:
    """[chunks, lanes], every value at least once."""
    chunks = -(-len(values) // lanes)
    return np.resize(values, chunks * lanes).reshape(chunks, lanes)


def _fill(s: np.ndarray, body: list[I], values: np.ndarray, bits: int) -> None:
    """values [n, lanes of all sources] -> the source registers of the instructions."""
    for ins, v in zip(body, np.split(values, len(body), axis=1), strict=True):
        put(s, str(ins.ops["src"]), integer_formats.to_bytes(v, bits))


# --- the shifts of vsrs and vups over the control registers ---------------------------------------------------------------

def _srs_grid(item: tuple[str, int], rng: np.random.Generator) -> list[Test]:
    name, stride = item
    body = _packed(name)
    each = 2 * -(-8 // len(body))  # tests of a configuration, half of them with each sign
    mode, shift, rnd, sat = (np.repeat(x[::stride], each) for x in _grid(2, 64, ROUNDING_MODES, 4))
    n = len(mode)
    s = _background(n, rng)
    src = str(body[0].ops["src"])
    for acc_bits in (32, 64):
        k = mode == (acc_bits == 64)
        sub, lanes = s[k], nbytes(src) * 8 // acc_bits
        for ins in body:
            v = convert_integer.corner_acc(rng, shift[k], _factor(name), acc_bits, lanes)
            put(sub, str(ins.ops["src"]), integer_formats.to_bytes(v, acc_bits))
        s[k] = sub
    _put(s, s0=shift, crRnd=rnd, crSat=sat, crSRSMode=mode)
    _put(s, **{"srsSign" + name[-1]: np.arange(n) % each >= each // 2})
    return [(name, body, s)]


@part
def srs(r: Report) -> None:
    """vsrs gives every accumulator lane as its shift, rounding mode, saturation and sign say, in both lane widths."""
    _sweep(r, _srs_grid, [(n, r.pick(1, 17)) for n in SRS], group=r.pick(1, 2))


def _srs_powers(item: tuple[str, int], rng: np.random.Generator) -> list[Test]:
    name, stride = item
    body = _packed(name)
    src = str(body[0].ops["src"])
    out = []
    for mode, acc_bits in enumerate((32, 64)):
        p = np.uint64(1) << np.arange(acc_bits, dtype=np.uint64)
        v = np.concatenate([x + np.uint64(d & 2**64 - 1) for x in (p, np.uint64(0) - p) for d in (-2, -1, 0, 1, 2)])
        values = np.unique(v.view(np.int64) if acc_bits == 64 else v.view(np.int64) << 32 >> 32)
        chunks = _spread_values(values, len(body) * nbytes(src) * 8 // acc_bits)
        shift, rnd, sat, sign = (x[::stride] for x in _grid(64, ROUNDING_MODES, 4, 2))
        cfg, chunk = (x.reshape(-1) for x in np.meshgrid(np.arange(len(shift)), np.arange(len(chunks)), indexing="ij"))
        s = _background(len(cfg), rng)
        _fill(s, body, chunks[chunk], acc_bits)
        _put(s, s0=shift[cfg], crRnd=rnd[cfg], crSat=sat[cfg], crSRSMode=np.full(len(cfg), mode))
        _put(s, **{"srsSign" + name[-1]: sign[cfg]})
        out.append((name, body, s))
    return out


@part
def srs_powers(r: Report) -> None:
    """vsrs is right for the accumulator values within 2 of every power of two and its negative, at all 64 shifts."""
    _sweep(r, _srs_powers, [(n, r.pick(1, 37)) for n in SRS], group=r.pick(1, 2))


def _ups_values(name: str, mode: int) -> tuple[np.ndarray, int]:
    """The inputs of a def in a lane width of the accumulator, and the bits of an input lane."""
    bits = (32 << mode) // _factor(name)
    return (np.arange(1 << bits, dtype=np.int64) if bits <= 16 else _around_powers(bits)), bits


def _ups_grid(item: tuple[str, int, int, int], rng: np.random.Generator) -> list[Test]:
    name, mode, start, stride = item
    body = _packed(name)
    values, bits = _ups_values(name, mode)
    chunks = _spread_values(values, len(body) * nbytes(str(body[0].ops["src"])) * 8 // bits)
    shift, sat, sign = (x[::stride] for x in _grid(64, 4, 2))
    j = np.arange(start, min(start + ITEM, len(chunks) * len(shift)))
    cfg, chunk = j // len(chunks), j % len(chunks)
    s = _background(len(j), rng)
    _fill(s, body, chunks[chunk], bits)
    _put(s, s0=shift[cfg], crSat=sat[cfg], crUPSMode=np.full(len(j), mode))
    _put(s, **{"upsSign" + name[-1]: sign[cfg]})
    return [(name, body, s)]


@part
def ups(r: Report) -> None:
    """vups shifts every 8- and 16-bit value, and 32-bit ones near every power of two, by all 64 shifts, with each saturation and sign."""
    stride = r.pick(1, 41)
    items = []
    for name in UPS:
        body = _packed(name)
        for mode in (0, 1):
            values, bits = _ups_values(name, mode)
            chunks = -(-len(values) // (len(body) * nbytes(str(body[0].ops["src"])) * 8 // bits))
            items += [(name, mode, at, stride) for at in range(0, chunks * len(range(0, 512, stride)), ITEM)]
    _sweep(r, _ups_grid, items, group=r.pick(1, 4))


def _random_shifts(item: tuple[str, int], rng: np.random.Generator) -> list[Test]:
    name, tests = item
    body = _packed(name)
    srs_def = name.startswith("VSRS")
    s = _background(tests, rng)
    for ins in body:
        reg = str(ins.ops["src"])
        if srs_def:  # (lanes of all magnitudes)
            wide = rng.integers(-(1 << 63), (1 << 63) - 1, (tests, nbytes(reg) // 8))
            narrow = rng.integers(-(1 << 31), 1 << 31, (tests, nbytes(reg) // 4)) >> rng.integers(0, 32, (tests, nbytes(reg) // 4))
            which = rng.random(tests) < 0.5
            v = integer_formats.to_bytes(narrow, 32)
            v[which] = integer_formats.to_bytes(wide >> rng.integers(0, 64, wide.shape), 64)[which]
        else:
            v = rng.integers(0, 256, (tests, nbytes(reg)), np.uint8)
        put(s, reg, v)
    regs = {"s0": 64, "crRnd": 16, "crSat": 4} if srs_def else {"s0": 64, "crSat": 4}
    regs |= {"crSRSMode" if srs_def else "crUPSMode": 2, ("srsSign" if srs_def else "upsSign") + name[-1]: 2, "srSRS_of" if srs_def else "srUPS_of": 2}
    _put(s, **{k: rng.integers(0, v, tests) for k, v in regs.items()})
    return [(name, body, s)]


@part
def random_shifts(r: Report) -> None:
    """vsrs and vups agree with the simulator on random lanes with every control register and the old flag random."""
    _sweep(r, _random_shifts, [(n, r.pick(ITEM, 2048)) for n in SRS + UPS for _ in range(r.pick(3, 1))], group=r.pick(1, 8))


# --- vpack and vunpack ----------------------------------------------------------------------------------------------------

def _operands(name: str) -> I:
    """One instruction with a source that its destination does not overlap."""
    classes = {o["name"]: isa.CLASSES[o["class"]] for o in isa.INS[name]["operands"]}
    dst = classes["dst"][0]
    src = next(x for x in classes["src"][4:] if x != dst)
    return I(name, dst=dst, src=src)


def _pack(item: tuple[str, int], rng: np.random.Generator) -> list[Test]:
    name, rotations = item
    ins = _operands(name)
    src, sign = str(ins.ops["src"]), "packSign" + name[-1]
    out = []
    for size, bits in ((0, 8), (1, 16)):
        lanes = nbytes(src) * 8 // bits
        for shift_by in (0, 1, lanes // 2 - 1) if bits == 16 else range(0, lanes, max(1, lanes // rotations)):
            chunks = _spread_values(np.roll(np.resize(np.arange(1 << bits), max(1 << bits, lanes)), shift_by), lanes)
            sat, sg = _grid(4, 2)
            cfg, chunk = (x.reshape(-1) for x in np.meshgrid(np.arange(8), np.arange(len(chunks)), indexing="ij"))
            s = _background(len(cfg), rng)
            _fill(s, [ins], chunks[chunk], bits)
            _put(s, crSat=sat[cfg], crPackSize=np.full(len(cfg), size), **{sign: sg[cfg]})
            out.append((name, [ins], s))
    return out


@part
def pack(r: Report) -> None:
    """vpack gives every 8- and 16-bit input value as crPackSize, crSat and the sign say, at different lane positions."""
    _sweep(r, _pack, [(n, r.pick(16, 1)) for n in PACK], group=r.pick(1, 4))


def _unpack(item: tuple[str, int], rng: np.random.Generator) -> list[Test]:
    name, most = item
    ins = _operands(name)
    src, sign = str(ins.ops["src"]), "unpackSign" + name[-1]
    out = []
    for size, bits in ((0, 4), (1, 8)):
        lanes = nbytes(src) * 8 // bits
        for shift_by in range(min(most, 1 << bits if bits == 4 else 32)):
            chunks = _spread_values(np.roll(np.resize(np.arange(1 << bits), max(1 << bits, lanes)), shift_by), lanes)
            n = -(-2 * len(chunks) // 16) * 16
            j = np.arange(n)
            s = _background(n, rng)
            _fill(s, [ins], chunks[(j // 2) % len(chunks)], bits)
            _put(s, crUnpackSize=np.full(n, size), **{sign: j % 2})
            out.append((name, [ins], s))
    return out


@part
def unpack(r: Report) -> None:
    """vunpack extends every 4- and 8-bit value with its sign or with zeros, at every lane position."""
    _sweep(r, _unpack, [(n, r.pick(32, 2)) for n in UNPACK], group=4)


# --- the status flags, one lane at a time ---------------------------------------------------------------------------------

def _mov(dst: str, src: str) -> I:
    return I("MOV_alu_mv_mv_mv_scl", dst=dst, src=src)


def _flag_of(name: str) -> str:
    return "srSRS_of" if name.startswith("VSRS") else "srUPS_of"


def _each_flag(body: list[I]) -> list:
    """The instructions one after the other, each one's status flag moved into a register of its own (r0, r1, ...) and cleared."""
    flag = _flag_of(body[0].name)
    cycle = isa.cycles(body[0].name, body[0].ops)["def " + flag][0]
    assert cycle is not None
    return [x for i, ins in enumerate(body) for x in (ins, *([cycle - 1] if cycle > 1 else []), _mov(f"r{i}", flag), _mov(flag, "r31"), 1)]


def _one_lane(s: np.ndarray, body: list[I], values: np.ndarray, bits: int, rng: np.random.Generator) -> None:
    """values [n, instructions]: in each source one random lane has the value, the others are 0."""
    n = len(s)
    for i, ins in enumerate(body):
        src = str(ins.ops["src"])
        a = np.zeros((n, nbytes(src) * 8 // bits), np.int64)
        a[np.arange(n), rng.integers(0, a.shape[1], n)] = values[:, i]
        put(s, src, integer_formats.to_bytes(a, bits))


def _srs_flags(item: tuple[str, int], rng: np.random.Generator) -> list[Test]:
    name, stride = item
    body = _packed(name)
    each = -(-32 // len(body))  # 32 values per configuration, one per instruction
    mode, shift, rnd, sat, sign = (np.repeat(x[::stride], each) for x in _grid(2, 64, ROUNDING_MODES, 4, 2))
    n = len(mode)
    s = _background(n, rng)
    for acc_bits in (32, 64):
        k = mode == (acc_bits == 64)
        sub = s[k]
        v = np.stack([convert_integer.corner_acc(rng, shift[k], _factor(name), acc_bits, 1)[:, 0] for _ in body], 1)
        _one_lane(sub, body, v, acc_bits, rng)
        s[k] = sub
    _put(s, s0=shift, crRnd=rnd, crSat=sat, crSRSMode=mode, **{"srsSign" + name[-1]: sign})
    return [(name, _each_flag(body), s)]


@part
def srs_flags(r: Report) -> None:
    """vsrs raises srSRS_of exactly for a lane that the output cannot hold, under every shift, rounding, saturation and sign."""
    _sweep(r, _srs_flags, [(n, r.pick(1, 101)) for n in SRS], group=r.pick(1, 4))


def _ups_flags(item: tuple[str, int, int], rng: np.random.Generator) -> list[Test]:
    name, mode, stride = item
    body = _packed(name)
    bits = (32 << mode) // _factor(name)
    values = np.arange(256, dtype=np.int64) if bits == 8 else _around_powers(bits)
    chunks = _spread_values(values, len(body))
    shift, sat, sign = (x[::stride] for x in _grid(64, 4, 2))
    cfg, chunk = (x.reshape(-1) for x in np.meshgrid(np.arange(len(shift)), np.arange(len(chunks)), indexing="ij"))
    s = _background(len(cfg), rng)
    _one_lane(s, body, chunks[chunk], bits, rng)
    _put(s, s0=shift[cfg], crSat=sat[cfg], crUPSMode=np.full(len(cfg), mode), **{"upsSign" + name[-1]: sign[cfg]})
    return [(name, _each_flag(body), s)]


@part
def ups_flags(r: Report) -> None:
    """vups raises srUPS_of exactly for a lane that the accumulator lane cannot hold, but for -1 shifted to the sign bit."""
    _sweep(r, _ups_flags, [(n, mode, r.pick(1, 41)) for n in UPS for mode in (0, 1)], group=r.pick(1, 8))


# --- facts with expected values of their own ------------------------------------------------------------------------------

def _rounded(value: int, shift: int, rnd: int) -> int:
    """value / 2**shift as crRnd says, in Python's integers."""
    q, f = divmod(value, 1 << shift)
    half = 1 << shift - 1
    if rnd < 8:
        up = (False, True, value < 0, value > 0, q % 2 == 1, q % 2 == 0, q % 2 == 1, q % 2 == 0)[rnd]
        return q + (f != 0 and up)
    tie = {8: False, 9: True, 10: value < 0, 11: value > 0, 12: q % 2 == 1, 13: q % 2 == 0, 14: q % 2 == 1, 15: q % 2 == 0}[rnd]
    return q + (f > half or (f == half and tie))


def _clamp(v: int, lo: int, hi: int) -> int:
    return min(max(v, lo), hi)


def _one(rig: Rig, ins: I, s: np.ndarray) -> np.ndarray:
    o = run(rig, isa.program([ins], pad=False), s)
    assert done(o).all()
    return o


def _srs(rig: Rig, acc: np.ndarray, *, acc_bits: int, regs: dict[str, int | np.ndarray], factor: int = 2,
         sign: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """vsrs.2x or .4x into wl2 on the NPU. acc [tests, lanes of bmll0 or cml0] -> (the lanes, signed or not as ``sign`` says; srSRS_of; s0)."""
    name, src = ("VSRS_2x_mv_w_srs_bm_srsSign0", "bmll0") if factor == 2 else ("VSRS_4x_mv_w_srs_cm_srsSign0", "cml0")
    ins = I(name, dst="wl2", src=src, su="s0")
    s = blank(len(acc))
    put(s, str(ins.ops["src"]), integer_formats.to_bytes(acc, acc_bits))
    for reg, v in {"crSRSMode": int(acc_bits == 64), "srsSign0": sign, **regs}.items():
        put(s, reg, np.broadcast_to(np.asarray(v), (len(s),)).astype(np.int64).astype(np.uint32))
    o = _one(rig, ins, s)
    out = integer_formats.lanes(get(o, "wl2"), acc_bits // factor)
    if sign:
        out = integer_formats.unpack(out, signed=1, bits=acc_bits // factor)
    return out, get(o, "srSRS_of"), get(o, "s0")


@part
def rounding(r: Report) -> None:
    """vsrs has 16 rounding modes; the reserved crRnd 4 and 6 send an inexact value to its even neighbour, 5 and 7 to its odd one."""
    with Rig() as rig:
        for acc_bits in (32, 64):
            lanes = 512 // acc_bits
            base = [q * 16 + f for q in range(-6, 6) for f in range(16)]
            base += [(q << r.pick(20, 4)) * 16 + f for q in (-3, -1, 1, 3) for f in range(16)] if acc_bits == 64 else []
            values = _spread_values(np.array(base, np.int64), lanes)
            limit = 1 << acc_bits // 2 - 1
            for rnd in range(ROUNDING_MODES):
                got, _, _ = _srs(rig, values, acc_bits=acc_bits, regs={"s0": 4, "crRnd": rnd, "crSat": 1})
                want = [[_clamp(_rounded(int(v), 4, rnd), -limit, limit - 1) for v in row] for row in values]
                r.arrays(f"acc{acc_bits}, crRnd {rnd}: value / 16", got, np.array(want), lambda i, v=values: f"lanes {v[i].tolist()}")


@part
def left_shifts(r: Report) -> None:
    """The shift of vsrs is -4 to 59: an s register keeps 6 bits, and 60 to 63 shift left by 4 to 1, exactly, with saturation and the flag."""
    edge = [1, -1, 3, 1000, 2047, 2048, -2048, -2049, 4095, -4096, 16383, 16384, -16385, 30000, 1 << 20, -(1 << 31)]
    values = np.concatenate([np.array(edge)[None], r.rng("values").integers(-(1 << 31), 1 << 31, (r.pick(511, 15), 16)) >> r.rng("shifts").integers(0, 32, 16)])
    with Rig() as rig:
        for s in (60, 61, 62, 63, -4, -3, -2, -1):
            k = 64 - (s & 63)
            for sat in (0, 1):
                got, flag, kept = _srs(rig, values, acc_bits=32, regs={"s0": s, "crRnd": 0, "crSat": sat})
                exact = values.astype(object) * (1 << k)
                want = np.array([[_clamp(v, -32768, 32767) if sat else (v + 32768) % 65536 - 32768 for v in row] for row in exact])
                over = np.array([any(not -32768 <= v <= 32767 for v in row) for row in exact], np.int64)
                r.arrays(f"s {s}, crSat {sat}: lanes shifted left by {k}", got, want, lambda i: f"lanes {values[i].tolist()}")
                r.arrays(f"s {s}, crSat {sat}: srSRS_of from the true value", flag.astype(np.int64), over)
                r.equal(f"s {s}: the value that s0 keeps", int(kept[0]), s & 63)
        got, flag, kept = _srs(rig, values, acc_bits=32, regs={"s0": -5, "crRnd": 0, "crSat": 1})
        r.equal("s -5: the value that s0 keeps", int(kept[0]), 59)
        r.arrays("s -5: a shift right by 59", got, np.where(values < 0, -1, 0), lambda i: f"lanes {values[i].tolist()}")


@part
def flag_ends(r: Report) -> None:
    """srSRS_of compares the rounded value with the upper limit, but the value before rounding with the lower one."""
    # (value in quarters, the crRnd modes, the sign of the output, flag, result: None where it is not the point)
    cases = [("-0.25 flags an unsigned result", -1, 0, range(16), 1),
             ("-32768.25 flags a signed result (ceil)", -32768 * 4 - 1, 1, (1,), 1),
             ("32767.25, rounded down, does not flag", 32767 * 4 + 1, 1, (0, 2, 8, 12), 0),
             ("32767.25, rounded up, flags", 32767 * 4 + 1, 1, (1, 3), 1),
             ("-32768, exact, does not flag", -32768 * 4, 1, range(16), 0)]
    with Rig() as rig:
        for what, value, sign, modes, flag in cases:
            for rnd in modes:
                acc = np.zeros((16, 16), np.int64)
                acc[np.arange(16), np.arange(16)] = value
                got, flags, _ = _srs(rig, acc, acc_bits=32, regs={"s0": 2, "crRnd": rnd, "crSat": 1}, sign=sign)
                r.equal(f"{what}, crRnd {rnd}: srSRS_of", flags.tolist(), [flag] * 16)
                lo, hi = (-32768, 32767) if sign else (0, 65535)
                r.equal(f"{what}, crRnd {rnd}: result", got[0, 0].item(), _clamp(_rounded(value, 2, rnd), lo, hi))
        # one vsrs to an unsigned type tells whether any lane is negative or too large
        rng = r.rng("range")
        n = r.pick(4096, 256)
        acc = rng.integers(0, 256, (n, 32))
        at = rng.integers(0, 32, n)
        outside = rng.integers(0, 2, n)
        wrong = np.where(rng.random(n) < 0.5, rng.integers(-1000, 0, n), rng.integers(256, 1 << 30, n))
        acc[np.arange(n), at] = np.where(outside, wrong, acc[np.arange(n), at])
        _, flags, _ = _srs(rig, acc, acc_bits=32, regs={"s0": 0, "crRnd": 0, "crSat": 1}, factor=4, sign=0)
        r.arrays("srSRS_of of vsrs.4x to unsigned 8 bits: some lane is outside 0..255", flags.astype(np.int64), outside.astype(np.int64))


@part
def lanes_are_signed(r: Report) -> None:
    """The accumulator lanes of vsrs are signed whatever the sign bit says: it only chooses the range of the result."""
    values = r.rng().integers(-70000, 70000, (r.pick(256, 16), 16))
    with Rig() as rig:
        for sign, lo, hi in ((0, 0, 65535), (1, -32768, 32767)):
            for sat in (0, 1):
                got, flag, _ = _srs(rig, values, acc_bits=32, regs={"s0": 0, "crRnd": 0, "crSat": sat}, sign=sign)
                want = np.clip(values, lo, hi) if sat else (values - lo) % 65536 + lo
                r.arrays(f"sign {sign}, crSat {sat}", got, want, lambda i: f"lanes {values[i].tolist()}")
                r.arrays(f"sign {sign}, crSat {sat}: srSRS_of", flag.astype(np.int64), ((values < lo) | (values > hi)).any(1).astype(np.int64))


@part
def saturation_mode_2(r: Report) -> None:
    """crSat 2 is symmetric saturation in vsrs, no saturation in a pack of signed lanes and saturation in a pack of unsigned ones."""
    values = np.tile(np.array([-32769, -32768, -32767, 32767, 32768, -100000, 100000, -129, -128, -127, 127, 128, 255, 256, -1, 0]), (16, 1))
    clamp = {0: lambda v: (v + 32768) % 65536 - 32768, 1: lambda v: np.clip(v, -32768, 32767), 2: lambda v: np.clip(v, -32767, 32767),
             3: lambda v: np.clip(v, -32767, 32767)}
    with Rig() as rig:
        for sat, f in clamp.items():
            got, _, _ = _srs(rig, values, acc_bits=32, regs={"s0": 0, "crRnd": 0, "crSat": sat})
            r.arrays(f"vsrs, crSat {sat}", got, f(values))
        ins = I("VPACK_mv_pack_x_packSign0", dst="x2", src="y2")
        lanes = integer_formats.to_bytes(np.resize(np.array([-32768, -129, -128, -127, -1, 0, 127, 128, 255, 256, 32767]), (16, 64)), 16)
        want = {(1, 0): lambda v: (v + 128) % 256 - 128, (1, 1): lambda v: np.clip(v, -128, 127), (1, 2): lambda v: (v + 128) % 256 - 128,
                (1, 3): lambda v: np.clip(v, -127, 127), (0, 0): lambda v: v % 256, (0, 1): lambda v: np.clip(v % 65536, 0, 255),
                (0, 2): lambda v: np.clip(v % 65536, 0, 255), (0, 3): lambda v: np.clip(v % 65536, 0, 255)}
        signed = integer_formats.unpack(integer_formats.lanes(lanes, 16), signed=1, bits=16)
        for (sign, sat), f in want.items():
            s = blank(16)
            put(s, "y2", lanes)
            _put(s, crSat=np.full(16, sat), crPackSize=np.full(16, 1), packSign0=np.full(16, sign))
            o = _one(rig, ins, s)
            out = integer_formats.unpack(integer_formats.lanes(get(o, "x2"), 8), signed=sign, bits=8)
            r.arrays(f"vpack of {'signed' if sign else 'unsigned'} 16-bit lanes, crSat {sat}", out, f(signed))


def _ups(rig: Rig, values: np.ndarray, *, mode: int, shift: int, sat: int, sign: int) -> tuple[np.ndarray, np.ndarray]:
    """vups.2x on the NPU: 16- or 32-bit lanes of wl2 into 32- or 64-bit lanes of bmll0 -> (the lanes as int64, srUPS_of)."""
    s = blank(len(values))
    put(s, "wl2", integer_formats.to_bytes(values, 16 << mode))
    _put(s, s0=np.full(len(s), shift), crSat=np.full(len(s), sat), crUPSMode=np.full(len(s), mode), upsSign0=np.full(len(s), sign))
    o = _one(rig, I("VUPS_2x_mv_ups_w2b_upsSign0", dst="bmll0", src="wl2", su="s0"), s)
    out = integer_formats.lanes(get(o, "bmll0"), 32 << mode)
    return (out.astype(np.int32).astype(np.int64) if not mode else out), get(o, "srUPS_of")


@part
def ups_range(r: Report) -> None:
    """vups shifts left by 0 to 63 without a wrap of the shift; it saturates to the full signed range of the accumulator lane, never symmetrically."""
    with Rig() as rig:
        for mode, acc_bits in enumerate((32, 64)):
            bits, lanes = acc_bits // 2, 256 // (acc_bits // 2)
            half = 1 << bits - 1
            values = _spread_values(np.array([0, 1, 2, 3, -1, -2, -3, half - 1, -half, 1000, -1000, half // 2]), lanes)
            top = (1 << acc_bits - 1) - 1
            for sign in (0, 1):
                v = values if sign else values & (1 << bits) - 1
                for shift in (0, bits - 1, bits, acc_bits - 2, 60, 61, 62, 63):
                    for sat in (0, 1, 2, 3):
                        got, _ = _ups(rig, values, mode=mode, shift=shift, sat=sat, sign=sign)
                        exact = v.astype(object) * (1 << shift)
                        want = [[_clamp(x, -top - 1, top) if sat else (x + top + 1) % (2 * top + 2) - top - 1 for x in row] for row in exact]
                        what = f"{bits}-bit lanes, sign {sign}, shift {shift}, crSat {sat}"
                        r.arrays(what, got, np.array(want, np.int64), lambda i, v=v: f"lanes {v[i].tolist()}")


@part
def ups_flag_of_minus_one(r: Report) -> None:
    """srUPS_of is set for -1 shifted by the accumulator lane's width less 1, whose result fits exactly; -2 one place less does not set it."""
    with Rig() as rig:
        for mode, acc_bits in enumerate((32, 64)):
            lanes = 256 // (acc_bits // 2)
            low = -(1 << acc_bits - 1)
            for value, shift, flag, result in ((-1, acc_bits - 1, 1, low), (-2, acc_bits - 2, 0, low), (-1, acc_bits - 2, 0, low // 2),
                                               (1, acc_bits - 2, 0, -(low // 2)), (1, acc_bits - 1, 1, -low - 1), (-3, acc_bits - 2, 1, low)):
                values = np.zeros((16, lanes), np.int64)
                values[np.arange(16), np.arange(16) % lanes] = value
                got, flags = _ups(rig, values, mode=mode, shift=shift, sat=1, sign=1)
                r.equal(f"acc{acc_bits}: {value} shifted by {shift}: srUPS_of", flags.tolist(), [flag] * 16)
                r.equal(f"acc{acc_bits}: {value} shifted by {shift}: result", got[0, 0].item(), result)


# --- when the registers are read and written ------------------------------------------------------------------------------

def _around(w: I, ins: I, k: int) -> list:
    """w issued k bundles after ins (negative: before, 0: in its bundle)."""
    if k < 0:
        return [w, *([-k - 1] if k < -1 else []), ins]
    return [[w, ins]] if k == 0 else [ins, *([k - 1] if k > 1 else []), w]


DISTANCES = range(-2, 9)


def _controls(item: tuple[str, int], rng: np.random.Generator) -> list[tuple[str, int, int, list[str]]]:
    """A move into each register that the instruction reads, at every distance, against the simulator with the old and the new value."""
    name, n = item
    prefix = name[:4]
    ins = _operands(name) if prefix in ("VPAC", "VUNP") else _packed(name)[0]
    base = blank(n)
    base[:, :3392] = rng.integers(0, 256, (n, 3392), np.uint8)
    regs = [r + name[-1] if r.endswith("Sign") else r for r in CONTROLS[prefix]]
    if "su" in ins.ops:
        put(base, "s0", (rng.integers(4, 64, n) if prefix == "VUPS" else rng.integers(4, 30, n)).astype(np.uint32))
    documented = isa.cycles(name, ins.ops)
    movers: dict[str, tuple[int, int]] = {}  # register -> (the cycle of its read, the cycle of the move's result)
    for reg in regs:
        movers[reg] = documented["use " + reg][0] or 0, 1
    if prefix == "VUNP":
        src = str(ins.ops["src"])
        move = isa.cycles("VMOV_alu_mv_mv_x", {"dst": "x0", "src": "x8"})["dst"][0]
        movers[src] = documented["src"][0] or 0, move or 0
    states = []
    for reg in movers:
        s = base.copy()
        for q in regs:
            put(s, q, rng.integers(0, 2, n).astype(np.uint32))
        new = s.copy()
        if reg in regs:
            put(s, reg, np.zeros(n, np.uint32))
            put(new, reg, np.ones(n, np.uint32))
            mv = I("MOVX_mvx_cr_imm", dst=reg, src=1)
        else:  # (the source: a move of another whole vector register over the one it is in)
            x = "x" + reg.lstrip("wlhx")
            put(s, "x11", rng.integers(0, 256, (n, 64), np.uint8))
            new = s.copy()
            put(new, x, get(s, "x11"))
            mv = I("VMOV_alu_mv_mv_x", dst=x, src="x11")
        sims = []
        for z in (s, new):
            m = machine.run(ins, z)
            if reg in regs:
                put(m, reg, np.ones(n, np.uint32))
            else:
                put(m, "x" + reg.lstrip("wlhx"), get(s, "x11"))
            sims.append(m)
        assert (sims[0] != sims[1]).any(), f"{reg} does not show"
        states.append((reg, s, sims, mv))
    jobs = [Job(_around(mv, ins, k), s, f"{reg} {k}") for reg, s, _, mv in states for k in DISTANCES]
    npu = iter(on_npu(jobs))
    out = []
    for reg, s, sims, _ in states:
        read, lands = movers[reg]
        last = read - 1 - lands
        for k in DISTANCES:
            h, m = next(npu), sims[k <= last]
            wrong = np.flatnonzero(compare(h, m) | ~done(h))
            what = f"{name}: {reg} (read in cycle {read}), a move {k} bundles after"
            out.append((name, n, len(wrong), [f"{what}: {describe_state(ins, s[i], h[i], m[i])}" for i in wrong[:1]]))
    return out


def _collect(r: Report, results: list) -> None:
    total: dict[str, list] = {}
    for result in results:
        for label, n, bad, differences in result:
            t = total.setdefault(label, [0, 0, []])
            t[0] += n
            t[1] += bad
            t[2] += differences
    for label, (n, bad, differences) in total.items():
        r.count(label, n, bad, differences)


def _controls_job(job: tuple[tuple[str, int], int]) -> list:
    item, seed = job
    return _controls(item, np.random.default_rng([seed, *f"controls {item[0]}".encode()]))


@part
def reads(r: Report) -> None:
    """The control registers are read in cycle 1, but crUPSMode in cycle 2 and vunpack's registers and source in cycle 7."""
    _collect(r, list(spread(_controls_job, [((n, r.pick(256, 64)), r.seed) for n in SRS + UPS + PACK + UNPACK])))


def _flag_moves(job: tuple[tuple[str, int], int]) -> list:
    """A move to the status register at every distance from the instruction."""
    (name, n), seed = job
    rng = np.random.default_rng([seed, *f"flag moves {name}".encode()])
    ins = _packed(name)[0]
    flag = _flag_of(name)
    lands = isa.cycles(name, ins.ops)["def " + flag][0] or 0
    s = _background(n, rng)
    some = np.arange(n) % 2 == 1  # (these do not overflow)
    s[some, :3392] = 0
    put(s, "s0", rng.integers(0, 12, n).astype(np.uint32) if flag == "srSRS_of" else np.full(n, 63, np.uint32))
    put(s, flag, rng.integers(0, 2, n).astype(np.uint32))
    put(s, "r5", rng.integers(0, 2, n).astype(np.uint32))
    r5 = get(s, "r5") & 1
    clear = s.copy()
    put(clear, flag, np.zeros(n, np.uint32))
    m = machine.run(ins, clear)
    raised = get(m, flag).astype(np.uint32)
    assert raised.min() == 0 and raised.max() == 1
    mv = _mov(flag, "r5")
    distances = [k for k in range(-3, 9) if k or flag != "srUPS_of"]  # (both are in the mv slot)
    npu = on_npu([Job(_around(mv, ins, k), s, str(k)) for k in distances])
    out = []
    for k, h in zip(distances, npu, strict=True):
        want = m.copy()
        put(want, flag, r5 if k + 1 >= lands else r5 | raised)
        wrong = np.flatnonzero(compare(h, want) | ~done(h))
        what = f"{name}: a move to {flag} {k} bundles after (the flag lands in cycle {lands})"
        out.append((name, n, len(wrong), [f"{what}: {describe_state(ins, s[i], h[i], want[i])}" for i in wrong[:1]]))
    return out


@part
def flag_moves(r: Report) -> None:
    """A status flag is ORed into its register in the cycle of the result: a move that writes it earlier stays, a later one replaces it."""
    _collect(r, list(spread(_flag_moves, [((n, r.pick(256, 64)), r.seed) for n in SRS + UPS])))


# --- narrowing in two steps -----------------------------------------------------------------------------------------------

def _narrow(rig: Rig, acc: np.ndarray, *, shift: int, rnd: int) -> np.ndarray:
    got, _, _ = _srs(rig, acc, acc_bits=32, regs={"s0": shift, "crRnd": rnd, "crSat": 1})
    return got


@part
def two_steps(r: Report) -> None:
    """Narrowing by 12 bits in steps of 10 and 2 rounds like one step if the first rounds to odd (crRnd 5 or 7), not if it rounds to nearest."""
    rng = r.rng()
    size = (r.pick(65536, 4096), 16)
    a = rng.integers(-(1 << 26), 1 << 26, size) >> rng.integers(0, 12, size)
    near = (a >> 12 << 12) + 2048 + rng.integers(-3, 4, size)
    a = np.where(rng.random(size) < 0.5, near, a)
    fits = np.abs(a >> 10) < 32767  # (the first step must not saturate)
    with Rig() as rig:
        one = _narrow(rig, a, shift=12, rnd=12)
        want = np.clip(integer_formats.round_shift(a, 12, 12), -32768, 32767)
        r.arrays("one step of 12 bits, to even", np.where(fits, one, 0), np.where(fits, want, 0), lambda i: f"lanes {a[i].tolist()}")
        for rnd in (0, 12, 5, 7):
            two = _narrow(rig, _narrow(rig, a, shift=10, rnd=rnd), shift=2, rnd=12)
            wrong = int(((two != one) & fits).sum())
            share = 100 * wrong / int(fits.sum())
            r.note(f"first step with crRnd {rnd}: {wrong} of {int(fits.sum())} lanes differ from the single step ({share:.1f}%)")
            if rnd in (5, 7):
                r.arrays(f"first step with crRnd {rnd} (to odd)", np.where(fits, two, 0), np.where(fits, one, 0), lambda i: f"lanes {a[i].tolist()}")
            elif rnd == 12:
                r.equal("first step with crRnd 12 (to even): percent of lanes that differ, to 25..31", 25 <= share <= 31, True)
            else:
                r.equal(f"first step with crRnd {rnd} (floor): some lanes differ", wrong > 0, True)
