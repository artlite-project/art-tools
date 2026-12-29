"""The accumulator instructions whose second input is the cascade: vadd, vsub, vaddmac and vaddmsc with ``scd[r31]`` and ``scd[r31++]``.

On whole states a test is two cores: the northern (or western) neighbour sends a word, the other runs the instruction and, where that takes nothing,
receives the word afterwards; both are compared. The timed parts send the words 0x11111111, 0x22222222, ... and say which word a result holds. A distance
d means: the second thing is d bundles behind the first (0: in its bundle, negative: in front)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import DM, OFF, blank, done, get, nbytes, put
from ...npu.harness import run
from ...npu.links import CASCADE, WEST_EAST, row
from ...npu.rig import Rig
from ...sim import mac_cascade as cm
from ...sim import mac_integer, machine
from ...sim import streams as sm
from ..cases import RUNNABLE
from ..cases import Case as Prepared
from ..code import movx
from ..conflicts import fits
from ..fuzz import BF16, fuzz
from ..leaves import leaves_of
from ..report import Report, compare, part
from ..sweep import Result
from .link_timing import count, cycle, first, nops, placed
from .streams import (
    ENABLE,
    HEAD,
    INDICES,
    SEND_X0,
    TAKE_X11,
    Case,
    at,
    collect,
    judged,
    mv,
    on_npu,
    pairs,
    program,
    random_ins,
    receive,
    receiver_programs,
    send,
    sim_cascade,
    store,
)

DEFS = cm.DEFS
FLOAT = [n for n in DEFS if "_f_" in n]
ADDS = cm.INT_ADD + cm.F_ADD


# --- whole states ------------------------------------------------------------------------------------------------------

def _receiving(n: int) -> np.ndarray:
    return np.flatnonzero(row(np.arange(n)) % 2 == 0)


def send_words(name: str, ins: I, s: np.ndarray, rng: np.random.Generator) -> None:
    """The neighbours' words in their x0: for the float forms often near the accumulator."""
    subject = _receiving(len(s))
    peer = s[subject + 16]
    put(peer, "x0", cm.near_word(name, ins.ops, s[subject], rng))
    put(peer, "crMCDEn", 1)
    s[subject + 16] = peer


def pair_states(name: str, ins: I, tests: int, rng: np.random.Generator, kinds: tuple[str, ...] | None = None) -> np.ndarray:
    """States of one operand choice with at least ``tests`` receiving tests, shaped for the instruction; the senders hold the words."""
    n = -(-2 * tests // 64) * 64
    s = fuzz(blank(n), rng, kinds)
    subject = _receiving(n)
    t = s[subject]
    cm.shape_conf(name, ins.ops, t, rng)
    s[subject] = t
    send_words(name, ins, s, rng)
    return s


def pair_programs(ins: I, s: np.ndarray) -> list[list]:
    programs: list[list] = [SEND_X0] * len(s)
    mine = _receiving(len(s))
    for t, q in zip(mine.tolist(), receiver_programs(ins, s[mine]), strict=True):
        programs[t] = q
    return programs


def run_pairs(cases: list[tuple[I, np.ndarray]], *, west: bool = False, programs: list[list] | None = None) -> list[Case]:
    """Per case (NPU states, simulated states, mask of the tests that differ). programs: by test, for all cases."""
    programs = programs or [p for ins, s in cases for p in pair_programs(ins, s)]
    states = np.concatenate([s for _, s in cases])
    hw = on_npu(programs, states, WEST_EAST if west else CASCADE)
    out, first_ = [], 0
    for _, s in cases:
        end = first_ + len(s)
        sim = sim_cascade(programs[first_:end], states[first_:end], first_)
        out.append((hw[first_:end], sim, compare(hw[first_:end], sim) | ~done(hw[first_:end])))
        first_ = end
    return out


def _random(job: tuple[str, int, int, int, bool]) -> Result:
    """(instruction, choices of operands, receiving tests of each, seed, west)."""
    name, choices, tests, seed, west = job
    rng = np.random.default_rng([seed, int(west), *name.encode()])
    out: Result = []
    for first_ in range(0, choices, 16):  # (16 operand choices at a time: the states of 64 would take 0.3 GB)
        cases = []
        for _ in range(min(16, choices - first_)):
            ins = random_ins(name, rng)
            cases.append((ins, pair_states(name, ins, tests, rng)))
        out += judged(name, cases, run_pairs(cases, west=west), ", west to east" if west else "")
    return out


@part
def states(r: Report) -> None:
    """The 64 accumulator instructions that take scd are their register forms with the cascade word in a quarter of zeros as the second accumulator."""
    collect(r, _random, [(n, r.pick(64, 4), r.pick(256, 64), r.seed, False) for n in DEFS])


@part
def west_to_east(r: Report) -> None:
    """They give the same when the cascade runs west to east."""
    collect(r, _random, [(n, r.pick(32, 8), r.pick(256, 64), r.seed, True) for n in DEFS])


# --- directed tests ----------------------------------------------------------------------------------------------------

def plain_ops(name: str, **kw: str) -> I:
    """An operand choice with fixed registers that the directed tests set themselves."""
    ops = {o["name"]: kw.get(o["name"], isa.CLASSES[o["class"]][0]) for o in isa.INS[name]["operands"]}
    if "acc" in ops:
        ops["acc"] = kw.get("acc", "r5")
    return I(name, **ops)


Cases = list[tuple[I, np.ndarray]]


def _indices(name: str, rng: np.random.Generator, quick: bool) -> Cases:
    """r31 = 0..8, every single bit, bit | 2, ~0, each with crSCDEn on and off, in every amode."""
    ins = plain_ops(name)
    s = pair_states(name, ins, len(INDICES) * (2 if quick else 8), rng)
    subject = _receiving(len(s))
    t = s[subject]
    k = np.arange(len(t))
    put(t, "r31", np.array(INDICES, np.uint32)[k % len(INDICES)])
    put(t, "crSCDEn", (k // len(INDICES) % 2 == 0).astype(np.uint32))
    s[subject] = t
    send_words(name, ins, s, rng)
    return [(ins, s)]


def configurations(name: str, rng: np.random.Generator) -> np.ndarray:
    """Every mode field (bits 1-7) bare and with each other bit alone, then with random other bits; the adds read the amode and the accumulator bits only:
    all their combinations."""
    mode = np.arange(128, dtype=np.uint32) << 1
    bits = np.array([0, 1, *(1 << b for b in (8, 9, 10, 11, 12, 13)), *(1 << b for b in range(16, 24))], np.uint32)
    if name in ADDS:
        mode = np.arange(4, dtype=np.uint32) << 1
        bits = np.array([sum(1 << b for j, b in enumerate((0, 10, 11, 12, 13)) if k >> j & 1) for k in range(32)], np.uint32)
    bare = (mode[:, None] | bits[None]).reshape(-1)
    mixed = np.tile(mode, 16) | (rng.integers(0, 1 << 32, 16 * len(mode), np.uint32) & ~np.uint32(0xFE))
    return np.concatenate([bare, mixed])


def _modes(name: str, rng: np.random.Generator, quick: bool) -> Cases:
    """Every configuration of ``configurations``, with the word taken, accumulators at random and at the lanes' limits."""
    conf = configurations(name, rng)[::4 if quick else 1]
    ins = plain_ops(name)
    cases = []
    for first_ in range(0, len(conf), 2048):
        c = conf[first_:first_ + 2048]
        s = pair_states(name, ins, len(c), rng, ("bits",) if name not in FLOAT else None)
        subject = _receiving(len(s))
        t = s[subject]
        m = len(t)
        put(t, "r5", np.resize(c, m))
        put(t, "r31", rng.integers(0, 4, m).astype(np.uint32))
        put(t, "crSCDEn", 1)
        if name not in FLOAT:  # (half of the accumulators at the lanes' limits)
            limits = np.array([0, 1, 0xFFFFFFFF, 0x7FFFFFFF, 0x80000000, 0x8000, 0xFFFF, 0x10000], np.uint32)
            u = t[:m // 2]
            put(u, str(ins.ops["acc1"]), limits[rng.integers(0, len(limits), (m // 2, 64))])
            t[:m // 2] = u
        s[subject] = t
        send_words(name, ins, s, rng)
        cases.append((ins, s))
    return cases


SPECIAL = np.array([0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000, 0x00FFFFFF, 0x34000000, 0x3F800000, 0x3F800001,
                    0xBF800000, 0x3FFFFFFF, 0x4B800000, 0xCB800001, 0x71800000, 0x7F000000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
                    0x7F800001, 0x7FC00000, 0xFFC00000, 0x7FFFFFFF, 0x33800000, 0x00000002, 0x40490FDB, 0x8B000000, 0x0C000000, 0xF3000001], np.uint32)


def _specials(name: str, rng: np.random.Generator, quick: bool) -> Cases:
    """All pairs of 32 special fp32 values as (accumulator lane, cascade lane), in the four amodes with every setting of zero_acc and the two negations; a
    multiplying instruction has zero operands."""
    ins = plain_ops(name)
    a, b = (v.reshape(-1) for v in np.meshgrid(SPECIAL, SPECIAL))
    count_ = len(a)
    confs = [amode << 1 | z | n1 << 12 | n2 << 13 for amode in range(4) for z in (0, 1) for n1 in (0, 1) for n2 in (0, 1)]
    cases = []
    for conf in confs[::5 if quick else 1]:
        s = pair_states(name, ins, count_ // 16, rng)
        subject = _receiving(len(s))
        t = s[subject]
        m = len(t)
        j = (np.arange(m)[:, None] * 16 + np.arange(16)) % count_  # (the pairs of test k)
        quarter = rng.integers(0, 4, m)
        acc = get(t, str(ins.ops["acc1"]), np.uint32).copy()
        np.put_along_axis(acc, quarter[:, None] * 16 + np.arange(16), a[j], 1)
        put(t, str(ins.ops["acc1"]), acc)
        for o in ("s1", "s2"):
            if o in ins.ops:
                put(t, str(ins.ops[o]), np.zeros((m, nbytes(str(ins.ops[o]))), np.uint8))
        for reg, v in (("r5", conf), ("crSCDEn", 1), ("crFPMask", 31), ("srFPFlags", 0)):
            put(t, reg, v)
        put(t, "r31", quarter.astype(np.uint32))
        s[subject] = t
        peer = s[subject + 16]
        put(peer, "x0", np.ascontiguousarray(b[j]).view(np.uint8))
        s[subject + 16] = peer
        cases.append((ins, s))
    return cases


def _registers(name: str, rng: np.random.Generator, quick: bool) -> Cases:
    """Every accumulator register in every accumulator operand, and every register of the vector operands."""
    ops = {o["name"]: o for o in isa.INS[name]["operands"]}
    lists = {k: isa.CLASSES[ops[k]["class"]] for k in ("acc1", "dst", "s1", "s2") if k in ops}
    tied = "dst" in ops and ops["dst"].get("tied") == "acc1"
    if tied:
        del lists["dst"]
    combos: list[dict] = [{"acc1": a, "dst": d} for a in lists["acc1"] for d in lists["dst"]] if "dst" in lists else [{"acc1": a} for a in lists["acc1"]]
    for k, other in (("s1", "s2"), ("s2", "s1")):
        if k in lists:
            combos += [{k: v, other: lists[other][j % len(lists[other])]} for j, v in enumerate(lists[k])]
    cases = []
    for c in combos[::3 if quick else 1]:
        ins = plain_ops(name, **c)
        if tied:
            ins = I(name, **{**ins.ops, "dst": ins.ops["acc1"]})
        cases.append((ins, pair_states(name, ins, 32, rng)))
    return cases


def _one_register(name: str, rng: np.random.Generator, quick: bool) -> Cases:
    """r31 as the configuration and the index at once: 0..15 and random values. (Random operand choices give r31 a mode, which is no quarter.)"""
    ins = plain_ops(name, acc="r31")
    s = pair_states(name, ins, 256 if quick else 1024, rng)
    subject = _receiving(len(s))
    t = s[subject]
    k = np.arange(len(t))
    put(t, "r31", np.where(k % 4 == 3, get(t, "r31"), k // 4 % 16).astype(np.uint32))
    s[subject] = t
    send_words(name, ins, s, rng)
    return [(ins, s)]


def _triples(name: str, rng: np.random.Generator, quick: bool) -> Cases:
    """Float multiply-adds: accumulator, cascade word and product of one lane of near magnitudes, a part of them cancelling, and special values in all
    three places; the configuration has the mode of the intrinsics or its neighbours."""
    bf16 = name in cm.BF16_MAC
    ins = plain_ops(name)
    s = pair_states(name, ins, 512 if quick else 4096, rng)
    subject = _receiving(len(s))
    t = s[subject]
    m = len(t)
    if bf16:
        for reg in (str(ins.ops["s1"]), str(ins.ops["s2"])):
            k = nbytes(reg) // 2
            v = rng.integers(0, 2, (m, k)) << 15 | rng.integers(120, 135, (m, 1)) + rng.integers(-3, 4, (m, k)) << 7 | rng.integers(0, 128, (m, k))
            put(t, reg, np.where(rng.random((m, k)) < 0.05, rng.choice(BF16, (m, k)), v).astype(np.uint16))
    mode = np.where(np.arange(m) % 4 == 3, rng.choice(np.array(sorted(mac_integer.MODES)), m), 0x3C if bf16 else 0x0C)
    control = rng.integers(0, 1 << 32, m) & 0xFF3C00 | (np.arange(m) % 8 == 5)
    conf = (mode | 0x300 | np.where(rng.random(m) < 0.5, control & 0x3800, control)).astype(np.uint32)
    for reg, v in (("r5", conf), ("r31", rng.integers(0, 4, m).astype(np.uint32)), ("crSCDEn", 1), ("crFPMask", 31), ("srFPFlags", 0)):
        put(t, reg, v)
    # the product alone (in the simulator: zero_acc, no word), then an accumulator around it and a word around what is missing
    probe = t.copy()
    put(probe, "r5", conf & ~np.uint32(0x3400) | 1)
    put(probe, "crSCDEn", 0)
    dst = str(ins.ops["dst"])
    product = get(machine.run(ins, probe), dst, np.uint32).copy()

    def around(v: np.ndarray, where: tuple[int, int]) -> np.ndarray:
        e = rng.integers(-2, 3, where) * (rng.random(where) < 0.5) << 23
        w = (v.astype(np.int64) ^ rng.integers(0, 2, where) << 31) + e + (rng.integers(-(1 << 22), 1 << 22, where) >> rng.integers(0, 23, where))
        return np.where(rng.random(where) < 0.05, rng.choice(SPECIAL, where), w & 0xFFFFFFFF).astype(np.uint32)
    put(t, str(ins.ops["acc1"]), around(product, (m, 64)))
    probe = t.copy()
    put(probe, "crSCDEn", 0)
    partial = get(machine.run(ins, probe), dst, np.uint32).copy()
    lanes = get(t, "r31").astype(np.int64)[:, None] * 16 + np.arange(16)
    s[subject] = t
    peer = s[subject + 16]
    near = np.take_along_axis(np.where(rng.random((m, 1)) < 0.5, partial, product), lanes, 1)
    put(peer, "x0", np.ascontiguousarray(around(near, (m, 16))).view(np.uint8))
    s[subject + 16] = peer
    return [(ins, s)]


DIRECTED: dict[str, Callable[[str, np.random.Generator, bool], Cases]] = {
    f.__name__[1:]: f for f in (_indices, _modes, _specials, _registers, _one_register, _triples)}


def _directed(job: tuple[str, str, bool, int]) -> Result:
    what, name, quick, seed = job
    rng = np.random.default_rng([seed, *what.encode(), *name.encode()])
    cases = DIRECTED[what](name, rng, quick)
    out: Result = []
    for i in range(0, len(cases), 16):
        out += judged(name, cases[i:i + 16], run_pairs(cases[i:i + 16]), f", {what}")
    return out


def _sweep(r: Report, what: str, names: list[str]) -> None:
    collect(r, _directed, [(what, n, r.quick, r.seed) for n in names])


@part
def indices(r: Report) -> None:
    """The word goes to the quarter r31 for r31 = 0..3 alone, all 32 bits counting, and only with crSCDEn on."""
    _sweep(r, "indices", DEFS)


@part
def modes(r: Report) -> None:
    """Every configuration word acts on the cascade word as on a second accumulator register: all mode fields, each control bit."""
    _sweep(r, "modes", DEFS)


@part
def registers(r: Report) -> None:
    """Every accumulator and vector register works in every operand of these instructions."""
    _sweep(r, "registers", DEFS)


@part
def one_register(r: Report) -> None:
    """r31 can be the configuration and the index of one instruction."""
    _sweep(r, "one_register", DEFS)


@part
def special_values(r: Report) -> None:
    """The float forms treat special fp32 values in the accumulator and the cascade word as the register forms do, in every amode and negation."""
    _sweep(r, "specials", FLOAT)


@part
def near_magnitudes(r: Report) -> None:
    """The float multiply-adds round accumulator, cascade word and product of near or cancelling magnitudes as the register forms do."""
    _sweep(r, "triples", cm.BF16_MAC + cm.BFP_MAC)


FREE = [n for n in DEFS if "x" in isa.INS[n]["encoding"]]  # with bits that the encoding leaves open


def _dont_care(job: tuple[str, int]) -> Result:
    name, seed = job
    rng = np.random.default_rng([seed, *b"dont care", *name.encode()])
    ins = plain_ops(name)
    encoding = isa.INS[name]["encoding"]
    free = [len(encoding) - 1 - k for k, b in enumerate(encoding) if b == "x"]
    s = pair_states(name, ins, 128, rng)
    programs = pair_programs(ins, s)
    for j, t in enumerate(_receiving(len(s)).tolist()):  # (each bit alone, then random combinations)
        flips = rng.integers(0, 2, len(free)) if j >= len(free) else np.arange(len(free)) == j
        other = I(name, sum(1 << b for b, f in zip(free, flips.tolist(), strict=True) if f), **ins.ops)
        programs[t] = [other, *programs[t][1:]]
    cases = [(ins, s)]
    return judged(name, cases, run_pairs(cases, programs=programs), ", other bits in the free places")


@part
def free_bits(r: Report) -> None:
    """The bits that the encoding of these instructions leaves open do nothing, each alone and in random combinations."""
    collect(r, _dont_care, [(n, r.seed) for n in FREE[::r.pick(1, 4)]])


@part
def absent_part(r: Report) -> None:
    """To the unit the absent part of the second accumulator is a register of zeros: vsub.f in the 64-bit accumulate mode changes the upper lanes."""
    rng = r.rng("absent")
    n = 256
    for conf, what in ((0, "32-bit accumulate"), (2, "64-bit accumulate"), (4, "amode 2"), (6, "amode 3")):
        fused = I("VSUB_f_vmac_cm2_add_scd", dst="dm1", acc1="dm2", c="r31", acc="r5")
        reg = I("VSUB_f_vmac_cm2_add_reg", dst="dm1", acc1="dm2", acc2="dm3", acc="r5")
        s = fuzz(blank(n), rng)
        acc = (rng.integers(0, 2, (n, 64)) << 31 | rng.integers(100, 150, (n, 64)) << 23 | rng.integers(0, 1 << 23, (n, 64))).astype(np.uint32)
        for name, v in (("dm2", acc), ("r5", conf), ("crSCDEn", 1), ("dm3", np.zeros((n, 256), np.uint8))):
            put(s, name, v)
        put(s, "r31", (4 + rng.integers(0, 1 << 20, n)).astype(np.uint32))  # (no quarter: no word)
        with Rig() as rig:
            a = run(rig, isa.program([fused], pad=False), s, setup=CASCADE)
            b = run(rig, isa.program([reg], pad=False), s)
        r.states(fused, s, a, b)
        changed = get(a, "dm1", np.uint32) != acc
        r.equal(f"{what}: lower lanes of acc1 - 0 that differ from acc1, and whether upper ones do",
                (int(changed[:, 0::2].sum()), bool(changed[:, 1::2].any())),
                (0, bool(conf & 2)))


# --- next to every other instruction -----------------------------------------------------------------------------------

FORMS = [*cm.INT_ADD[:2], *cm.F_ADD[:2], *[f"VADDMAC_{c}_vmac_cm2_add_scd{i}_{t}".replace("__", "_")
                                            for c, t in (("", "vmul_cm_core_X_X"), ("", "vmul_cm_core_Y_QY"), ("f_vaddmac_bf", "vmul_bf_core_Y_Y"),
                                                         ("f_vaddmac_bfp", "vmul_bfp_core_EX_QEY")) for i in ("", "_incr")]]
DISTANCES = range(-7, 9)  # of the other instruction behind the cascade one: a test each, the 16 tests of a core
COLLIDING = ("VEXP2", "VTANH", "VMOV_alu_mv_mv_x", "VMOV_alu_mv_mv_cm")  # read a bm or cm register where the register forms read their second accumulator
SCALAR_PORTS = ("ADD_NC", "MOVXM", "MOV_alu_mv_mv_mv_scl", "MOV_alu_mv_mv_mv_e_", "MOV_d", "VEXTRACT", "VLT", "VGE", "VEQZ", "VST_PUSH_5", "VMAX_LT",
                "SEL_", "ACQ", "VINSERT", "VBCST")  # they read or write a scalar register
CLOSED = leaves_of("dm4") | {"r31", "crSCDEn"}  # what the two forms use differently
OTHERS = [n for n in RUNNABLE if not n.startswith(("PADDXM", "MOV_alu_mv_mv_mv_cntr"))]


def _named(ins: I) -> list[str]:
    d = isa.INS[ins.name]
    return [str(v) for v in ins.ops.values() if isinstance(v, str)] + d["implicit_uses"] + d["implicit_defs"]


def _leaves(ins: I) -> set[str]:
    return {x for reg in _named(ins) for x in leaves_of(reg)}


def _other(name: str, f: I, rng: np.random.Generator) -> Prepared | None:
    """The other instruction, in two of three cases with a register of ``f``."""
    want, c = rng.random() < 0.67, None
    for _ in range(100):
        x = Prepared(name, rng=rng)
        if not ({"lc", "ls", "le", "lr", "CORE_ID"} & set(_named(x.ins)) or _leaves(x.ins) & CLOSED):
            c = x
            if not want or _leaves(x.ins) & _leaves(f):
                break
    return c


def _fused(name: str, rng: np.random.Generator) -> tuple[I, I]:
    """A cascade instruction and its register form with acc2 = dm4; neither uses dm4 or r31 otherwise."""
    while True:
        ins = random_ins(name, rng)
        if ins.ops["acc"] != "r31" and "dm4" not in (ins.ops["acc1"], ins.ops["dst"]):
            break
    ops = {k: v for k, v in ins.ops.items() if k not in ("c", "r", "r_out")}
    return ins, I(cm.twin(name), **ops, acc2="dm4")


def _body(f: I, x: I, d: int) -> list | None:
    if d == 0:
        return [[f, x]] if fits(f.name, x.name) else None
    a, b = (f, x) if d > 0 else (x, f)
    return [a, *at(abs(d), b)]


def beside(groups: list[tuple[str, str]], rng: np.random.Generator) -> tuple[list[tuple[I, I, Prepared]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each group (cascade instruction, other one) at every distance, as the cascade form and as the register form with the word in dm4. -> the cases, the
    states of both [16 x cases], which tests run."""
    cases = []
    for form, name in groups:
        f, t = _fused(form, rng)
        x = _other(name, f, rng)
        if x is not None:
            cases.append((f, t, x))
    m = 16 * len(cases)
    s = fuzz(blank(m), rng)
    words = np.empty((m, 64), np.uint8)
    fused_code, twin_code, live = [], [], np.zeros(m, bool)
    idle = isa.program([1], pad=False)
    for j, (f, t, x) in enumerate(cases):
        z = s[16 * j:16 * j + 16]
        cm.shape_conf(f.name, f.ops, z, rng)
        put(z, "crSCDEn", 1)
        put(z, "r31", rng.integers(0, 4, 16).astype(np.uint32))
        x.prepare(z)
        words[16 * j:16 * j + 16] = cm.near_word(f.name, f.ops, z, rng)
        put(z, "dm4", sm.expand(words[16 * j:16 * j + 16], get(z, "r31"), 256))
        for k, d in enumerate(DISTANCES):
            a, b = _body(f, x.ins, d), _body(t, x.ins, d)
            live[16 * j + k] = a is not None and b is not None
            fused_code.append(x.snippet(k, a) if a else x.snippet(k, [f]))
            twin_code.append(x.snippet(k, b) if a and b else idle)
    n = -(-m // 32) * 64  # (the receivers are rows 0 and 2)
    subject = _receiving(n)[:m]
    big = blank(n)
    put(big, "crSCDEn", 1)
    put(big, "crMCDEn", 1)
    big[subject] = s
    sender = big[subject + 16]
    put(sender, "x0", words)
    big[subject + 16] = sender
    send_, take = isa.program(SEND_X0, pad=False), isa.program(TAKE_X11, pad=False)
    code = [send_ if k % 2 else take for k in row(np.arange(n)).tolist()]
    for t_, c in zip(subject.tolist(), fused_code, strict=True):
        code[t_] = c
    with Rig() as rig:
        h = run(rig, code, big, setup=CASCADE, cycles=1 << 15)[subject]
        w = run(rig, twin_code, s, cycles=1 << 15)
    put(w, "r31", get(w, "r31") + np.repeat([int(cm.incremented(machine.Ins(f))) for f, _, _ in cases], 16).astype(np.uint32))
    return cases, h, w, live, s


def _differing(h: np.ndarray, w: np.ndarray) -> str:
    return ",".join([reg for reg, (o, k) in OFF.items() if (h[o:o + k] != w[o:o + k]).any() and not reg.startswith(("w", "ql", "qh"))][:4])


def _beside(job: tuple[str, list[tuple[str, str]], int, int]) -> Result:
    """(label, groups, seed, number of the job)."""
    label, groups, seed, number = job
    rng = np.random.default_rng([seed, number, *label.encode()])
    cases, h, w, live, _ = beside(groups, rng)
    allowed = np.zeros(len(h), bool)
    for j, (_, _, x) in enumerate(cases):
        if x.name in COLLIDING and str(x.ins.ops.get("src", x.ins.ops.get("s1", ""))).startswith(("bm", "cm")):
            allowed[16 * j + DISTANCES.index(3)] = True
    bad = ((h != w).any(1) & live & ~allowed) | ~done(h) | (~done(w) & live)
    differences = []
    for k in np.flatnonzero(bad)[:2].tolist():
        f, _, x = cases[k // 16]
        differences.append(f"{f} | {x.ins} at distance {DISTANCES[k % 16]}: {_differing(h[k], w[k]) if done(h[k:k + 1])[0] else 'no end'}")
    return [(label, int(live.sum()), int(bad.sum()), differences)]


def _jobs(label: str, groups: list[tuple[str, str]], seed: int, size: int = 256) -> list[tuple[str, list[tuple[str, str]], int, int]]:
    return [(label, groups[i:i + size], seed, i // size) for i in range(0, len(groups), size)]


@part
def beside_every_instruction(r: Report) -> None:
    """Next to any other instruction, 7 bundles in front to 8 behind, the cascade forms leave what their register forms with the word in dm4 leave."""
    groups = [(f, n) for n in OTHERS[::r.pick(1, 12)] for f in FORMS]
    collect(r, _beside, _jobs("states beside another instruction, against the register form", groups, r.seed))


@part
def scalar_ports(r: Report) -> None:
    """Reading or writing a scalar register beside a cascade accumulator instruction is no conflict, also with r31++ and in its bundle."""
    groups = [(f, n) for n in OTHERS if n.startswith(SCALAR_PORTS) for f in FORMS]
    jobs = [j for seed in range(r.pick(6, 1)) for j in _jobs(f"seed {seed}: states beside an instruction with a scalar register", groups, 100 * r.seed + seed)]
    collect(r, _beside, jobs)


@part
def register_form_port(r: Report) -> None:
    """A vexp2, vtanh or vmov of a bm or cm register 3 bundles behind the register form spoils its result; the cascade form is not disturbed."""
    rng = r.rng("port")
    cases, programs, states_ = [], [], []
    for name in ("VEXP2", "VTANH", "VMOV_alu_mv_mv_x", "VMOV_alu_mv_mv_cm"):
        for form in FORMS[::r.pick(1, 3)]:
            f, t = _fused(form, rng)
            while True:
                x = Prepared(name, rng=rng)
                if str(x.ins.ops["src"]).startswith(("bm", "cm")) and not (_leaves(x.ins) & (CLOSED | _leaves(f))):
                    break
            s = pair_states(form, f, 32, rng)
            subject = _receiving(len(s))
            z = s[subject]
            put(z, "crSCDEn", 1)
            put(z, "r31", rng.integers(0, 4, len(z)).astype(np.uint32))
            s[subject] = z
            y = z.copy()
            put(y, "dm4", sm.expand(get(s[subject + 16], "x0"), get(y, "r31"), 256))
            p: list[list] = [SEND_X0] * len(s)
            for k in subject.tolist():
                p[k] = [f, 2, x.ins]
            cases.append((name, f, t, x.ins, y))
            programs += p
            states_.append(s)
    hw = on_npu(programs, np.concatenate(states_), CASCADE)
    sim = sim_cascade(programs, np.concatenate(states_))
    with Rig() as rig:
        together = [run(rig, isa.program([t, 2, x], pad=False), y) for _, _, t, x, y in cases]
        alone = [run(rig, isa.program([t, 8], pad=False), y) for _, _, t, _, y in cases]
    first_, got = 0, {}
    for (name, f, _, _, y), s, w, a in zip(cases, states_, together, alone, strict=True):
        mine = first_ + _receiving(len(s))
        first_ += len(s)
        dst = str(f.ops["dst"])
        right, spoilt, tests = got.get(name, (0, 0, 0))
        right += int((~compare(hw[mine], sim[mine]) & done(hw[mine])).sum())
        spoilt += int((get(w, dst) != get(a, dst)).reshape(len(y), -1).any(1).sum())
        got[name] = right, spoilt, tests + len(y)
    for name, (right, spoilt, tests) in got.items():
        r.equal(f"{name} 3 bundles behind: tests with the cascade form as the simulator", right, tests)
        r.equal(f"{name} 3 bundles behind: the register form's result is another one than alone in nearly every test", spoilt > tests * 3 // 4, True)
        r.note(f"{name}: {spoilt} of {tests}")


# --- when they read and write ------------------------------------------------------------------------------------------

WORD = 0x11111111
OUT = 0x200  # the receiver's results: a uint32 index in its data memory (byte 0x800)
ZERO = [*[I("VCLR", dst=f"dm{k}") for k in (1, 2, 3)], 6, *[I("VMOV_alu_mv_mv_x", dst=f"x{k}", src="bmll1") for k in range(4)], 6]


def add(dst: str = "dm1", acc1: str = "dm2", acc: str = "r5") -> I:
    return I("VADD_vmac_cm2_add_scd", dst=dst, acc1=acc1, c="r31", acc=acc)


def add_incr(dst: str = "dm1", acc1: str = "dm2") -> I:
    return I("VADD_vmac_cm2_add_scd_incr", dst=dst, r_out="r31", acc1=acc1, r="r31", acc="r5")


KINDS = {"vadd": "VADD_vmac_cm2_add_scd", "vadd r31++": "VADD_vmac_cm2_add_scd_incr", "vadd.f": "VADD_f_vmac_cm2_add_scd",
         "vaddmac": "VADDMAC_vmac_cm2_add_scd_vmul_cm_core_X_X", "vaddmsc, qy": "VADDMSC_vmac_cm2_add_scd_vmul_cm_core_Y_QY",
         "vaddmac.f bf16": "VADDMAC_f_vaddmac_bf_vmac_cm2_add_scd_vmul_bf_core_Y_Y",
         "vaddmac.f bf16 r31++": "VADDMAC_f_vaddmac_bf_vmac_cm2_add_scd_incr_vmul_bf_core_X_X",
         "vaddmac.f bfp": "VADDMAC_f_vaddmac_bfp_vmac_cm2_add_scd_vmul_bfp_core_EY_QEX",
         "vaddmsc.f bfp r31++": "VADDMSC_f_vaddmac_bfp_vmac_cm2_add_scd_incr_vmul_bfp_core_EX_EX"}


def _make(kind: str, dst: str = "dm1") -> I:
    """A cascade instruction of each kind, with zeros for its other inputs after ``ZERO``."""
    name = KINDS[kind]
    ops: dict[str, str | int] = {o["name"]: isa.CLASSES[o["class"]][0] for o in isa.INS[name]["operands"]}
    ops |= {"dst": dst, "acc1": dst if "s1" in ops else "dm2", "acc": "r5"}
    ops |= {k: "r31" for k in ("c", "r", "r_out") if k in ops}
    for k, word in zip(("s1", "s2"), name.split("_")[-2:], strict=True):
        if k in ops:  # (s1 and s2: two registers of the class that the name ends with)
            ops[k] = f"{word.lower()}{0 if k == 's1' else 2 if word in ('X', 'EX', 'QEX') else 1}"
    return I(name, **ops)


def _keep(reg: str, k: int) -> I:
    """Stores a 512-bit register as result k (16 words from OUT + 16 k)."""
    return I("VST_dmx_sts_bm_idx_imm" if reg.startswith("bm") else "VST_dmx_sts_x_idx_imm", src=reg, ptr="p1", imm=64 * k)


def _receiver(body: list, *, wait: int = 3000) -> bytes:
    """r31 = 0, r5 = 0 (an add of 32-bit lanes), r3 = 1, r0 = 0, dm2 = 0, p1 at the results."""
    return program([*ENABLE, *HEAD, movx("p1", DM + 4 * OUT), movx("r0", 0), movx("r3", 1), movx("r31", 0), movx("r5", 0), I("VCLR", dst="dm2"),
                    *nops(wait), 8, *body, 8])


def _sender(n: int = 4, *, wait: int = 0, apart: int = 0) -> bytes:
    load = [movx("p1", DM), 8, *[I("VLDA_dmx_lda_x_idx_imm", dst=f"x{k}", ptr="p1", imm=64 * k) for k in range(4)], 10]
    return program([*ENABLE, *load, *nops(wait), *[x for k in range(n) for x in (send(f"x{k % 4}"), *nops(apart))], 20])


def _timed(receivers: list[bytes], sender: bytes | None = None) -> np.ndarray:
    """-> uint32 [n, 1024] of the receivers' data memories."""
    n = len(receivers)
    data = np.zeros((2 * n, 1024), np.uint8)
    for k in range(4):
        data[1::2, 64 * k:64 * k + 64] = 0x11 * (k + 1)
    return pairs(receivers, [sender or _sender()] * n, data)[0]


def _word(v: np.ndarray | int) -> int | str:
    """Which word a result holds (its first lane): 0 for none."""
    return int(v) // WORD if int(v) % WORD == 0 else hex(int(v))


def _lead(ins: I) -> int:
    """How many cycles earlier than a vmov from scd ``ins`` takes its word."""
    return cycle("VMOV_lda_mv_scd_x", "use crSCDEn", dst="x5") - cycle(ins.name, "use crSCDEn", **ins.ops)


def _order_body(ins: I, d: int) -> list:
    """``ins``, a vmov x at distance d, the next receive; their words are results 0, 1, 2."""
    return [*placed(ins, receive("x5"), d), 30, receive("x7"), 20, _keep("bmll1", 0), _keep("x5", 1), _keep("x7", 2)]


def _order(ins: I, d: int) -> tuple[int, int, int]:
    """(the word of ``ins``, of a vmov at distance d behind it, of the next receive)."""
    lead = _lead(ins)
    return (1, 2, 3) if d > -lead else (1, 1, 2) if d == -lead else (2, 1, 3)


@part
def word_order(r: Report) -> None:
    """A vmov 1 or 2 bundles in front of a cascade accumulator gets the second word, 3 in front shares the first, 4 or more keeps program order."""
    ds = range(-6, 8)
    for what, wait, sender in (("words waiting", 3000, _sender()), ("words 200 cycles apart", 0, _sender(apart=200))):
        out = _timed([_receiver(_order_body(add(), d), wait=wait) for d in ds], sender)
        got = [tuple(_word(v[OUT + 16 * k]) for k in range(3)) for v in out]
        r.equal(f"{what}: words of (vadd, vmov at distance -6..7, next receive)", got, [_order(add(), d) for d in ds])
    ds = range(1, 8)
    out = _timed([_receiver([add(), *at(d, add("dm3")), 30, receive("x7"), 20, _keep("bmll1", 0), _keep("bmll3", 1), _keep("x7", 2)]) for d in ds])
    r.equal("two vadds at distance 1..7: their words and the next receive's", [tuple(_word(v[OUT + 16 * k]) for k in range(3)) for v in out],
            [(1, 2, 3)] * len(ds))


@part
def shared_word(r: Report) -> None:
    """A cascade word can be used twice only by a vmov and an accumulator instruction 3 bundles behind it, words waiting or not."""
    for what, plain, out in (("vmov x", receive("x5"), "x5"), ("vmov.0 dm", I("VMOV_0_mv_scd_dm_imm", dst="dm3"), "bmll3"),
                             ("vmov dm, scd, r31", I("VMOV_lda_mv_scd_dm_reg", dst="dm3", c="r31"), "bmll3")):
        for when, wait, sender in (("words waiting", 3000, _sender()), ("nothing sent yet", 0, _sender(wait=3000))):
            v = _timed([_receiver([plain, *at(3, add()), 30, receive("x7"), 20, _keep("bmll1", 0), _keep(out, 1), _keep("x7", 2)], wait=wait)], sender)[0]
            r.equal(f"{what} 3 bundles in front of vadd, {when}: words of the vadd, the vmov, the next receive",
                    tuple(_word(v[OUT + 16 * k]) for k in range(3)), (1, 1, 2))
    v = _timed([_receiver([receive("x5"), *at(3, add()), *at(3, add("dm3")), 30, receive("x7"), 20, _keep("bmll1", 0), _keep("x5", 1), _keep("bmll3", 2),
                           _keep("x7", 3)])])[0]
    r.equal("vmov x, 3 later vadd, 3 later vadd: words of (vmov, vadd, vadd, next)", tuple(_word(v[OUT + 16 * k]) for k in (1, 0, 2, 3)), (1, 1, 2, 3))


@part
def shared_index(r: Report) -> None:
    """For a shared word the accumulator instruction's index decides: the word goes to that quarter of 2048 bits, and the vmov gets the first bytes of those."""
    forms = {"vmov x": (receive("x5"), ["x5"]), "vmov bm": (I("VMOV_lda_mv_scd_bm", dst="bmll2"), ["bmll2"]),
             "vmov.1 cm": (I("VMOV_1_mv_scd_cm", dst="cml3"), ["bmll3", "bmlh3"]),
             "vmov.1 dm": (I("VMOV_1_mv_scd_dm_imm", dst="dm3"), ["bmll3", "bmlh3", "bmhl3", "bmhh3"]),
             "vmov dm, scd, r31": (I("VMOV_lda_mv_scd_dm_reg", dst="dm3", c="r31"), ["bmll3", "bmlh3", "bmhl3", "bmhh3"])}
    ks = range(6)
    quarters = ["bmll1", "bmlh1", "bmhl1", "bmhh1"]
    for what, (plain, parts_) in forms.items():
        keep = quarters + parts_ + ["x7"]
        more = [movx("p1", DM + 4 * OUT + 512), 8, *[_keep(q, i) for i, q in enumerate(keep[8:])]] if len(keep) > 8 else []  # (imm reaches 8 results)
        out = _timed([_receiver([movx("r31", k), 8, plain, *at(3, add()), 30, receive("x7"), 20, *[_keep(q, i) for i, q in enumerate(keep[:8])],
                                 *more]) for k in ks])
        got = [tuple(_word(v[OUT + 16 * i]) for i in range(4 + len(parts_) + 1)) for v in out]
        want = []
        for k in ks:
            value = [int(i == k) for i in range(4)]
            want.append((*value, *value[:len(parts_)], *([2] if k < 4 else [1])))
        r.equal(f"{what} 3 in front of vadd with r31 = 0..5: the sum's quarters, the vmov's parts, the next receive", got, want)


@part
def stall_between(r: Report) -> None:
    """A pipeline stall does not separate a vmov and a cascade accumulator instruction behind it: the whole pipeline stops."""
    load = [I("VLDA_dmx_lda_x_idx_imm", dst="x8", ptr="p2", imm=0), I("VLDB_dmx_ldb_x_idx_imm", dst="x9", ptr="p2", imm=0)]
    base, n = 8, 24
    places = range(-7, 9)
    for d in (2, 3, 4):
        for busy in (False, True):
            programs = []
            for place in places:
                slots: list[list[I]] = [[] for _ in range(n)]
                slots[base].append(receive("x5"))
                slots[base + d].append(add())
                if busy:
                    k = base + place
                    slots[k] += [i for i in load if not (i.slot == "lda" and any(j.slot == "lda" for j in slots[k]))]
                programs.append(_receiver([movx("p2", DM), 8, count("l5"), *[b or 1 for b in slots], count("l6"), 30, receive("x7"), 20,
                                           I("ST_dms_sts_idx_imm", src="r10", ptr="p1", imm=0), I("ST_dms_sts_idx_imm", src="r12", ptr="p1", imm=4),
                                           _keep("bmll1", 1), _keep("x5", 2), _keep("x7", 3)]))
            out = _timed(programs)
            got = [(_word(v[OUT + 16]), _word(v[OUT + 32]), _word(v[OUT + 48])) for v in out]
            lost = [int(v[OUT + 1]) - int(v[OUT]) - n - 1 for v in out]
            words = _order(add(), -d)
            what = "two colliding loads at -7..8" if busy else "no loads"
            r.equal(f"vmov {d} in front of vadd, {what}: words of (vadd, vmov, next)", got, [words] * len(places))
            # (where the vmov's own bundle is, its lda slot is taken and only one load goes: no collision)
            r.equal(f"vmov {d} in front of vadd, {what}: cycles lost", lost, [int(busy and place != 0) for place in places])


@part
def operand_cycles(r: Report) -> None:
    """These instructions read r31 and crSCDEn 1 cycle after their issue and take their word 3 cycles earlier than vmov, which reads them 4 cycles after."""
    written = cycle("MOV_alu_mv_mv_mv_scl", "dst", dst="r31", src="r3")
    ds, ks = range(-6, 7), range(1, 7)
    programs, waits = [], []
    for kind in KINDS:
        ins = _make(kind)
        programs += [_receiver([*ZERO, *_order_body(ins, d)]) for d in ds]
        programs += [_receiver([*ZERO, *placed(ins, mv("r31", "r3"), d), 20, _keep("bmll1", 0), _keep("bmlh1", 1)]) for d in ds]
        programs += [_receiver([*ZERO, *placed(ins, mv("crSCDEn", "r0"), d), 20, _keep("bmll1", 0)]) for d in ds]
        waits += [_receiver([*ZERO, count("l5"), ins, *at(k, count("l6")), 12, store("r10", "p1"), store("r12", "p1")], wait=0) for k in ks]
    out = _timed(programs).reshape(len(KINDS), 3, len(ds), -1)
    waited = _timed(waits, _sender(1, wait=4000)).reshape(len(KINDS), len(ks), -1)
    for kind, (words, index, enable), w in zip(KINDS, out, waited, strict=True):
        ins = _make(kind)
        operand = "r" if "r" in ins.ops else "c"
        r.equal(f"{kind}: words of (it, a vmov at distance -6..6, the next receive)", [tuple(_word(v[OUT + 16 * k]) for k in range(3)) for v in words],
                [_order(ins, d) for d in ds])
        r.equal(f"{kind}: the distances at which a write of r31 counts", [d for d, v in zip(ds, index, strict=True) if v[OUT + 16]],
                [d for d in ds if d <= cycle(ins.name, operand, **ins.ops) - 1 - written])
        r.equal(f"{kind}: the distances at which clearing crSCDEn counts", [d for d, v in zip(ds, enable, strict=True) if not v[OUT]],
                [d for d in ds if d <= cycle(ins.name, "use crSCDEn", **ins.ops) - 1 - written])
        r.equal(f"{kind}: the core waits in front of the bundle at distance", first(ks, [int(v[OUT + 1]) - int(v[OUT]) > 100 for v in w]),
                cycle(ins.name, "use crSCDEn", **ins.ops))


@part
def results(r: Report) -> None:
    """The sum is in the destination from cycle 6, one cycle earlier for another integer accumulation, and srFPFlags from cycle 7."""
    ks = range(1, 13)
    ins = add()
    float_ = I("VADD_f_vmac_cm2_add_scd", dst="dm1", acc1="dm2", c="r31", acc="r5")
    for what, f in (("vadd", ins), ("vadd.f", float_)):
        dst = cycle(f.name, "dst", **f.ops)
        network = isa.cycles(f.name, f.ops)["dst"][1]
        out = _timed([_receiver([I("VCLR", dst="dm1"), 8, f, *at(k, _keep("bmll1", 0)), 20]) for k in ks])
        r.equal(f"{what}: a vst of the destination stores the sum from distance", first(ks, [v[OUT] == WORD for v in out]),
                dst - cycle("VST_dmx_sts_bm_idx_imm", "src", src="bmll1", ptr="p1", imm=0) + 1)
        reg = I("VADD_vmac_cm2_add_reg" if what == "vadd" else "VADD_f_vmac_cm2_add_reg", dst="dm3", acc1="dm1", acc2="dm2", acc="r5")
        read_at, read_network = isa.cycles(reg.name, reg.ops)["acc1"]
        out = _timed([_receiver([I("VCLR", dst="dm1"), 8, f, *at(k, reg), 20, _keep("bmll3", 0)]) for k in ks])
        r.equal(f"{what}: an add that reads the destination gets the sum from distance", first(ks, [v[OUT] == WORD for v in out]),
                dst - (read_at or 0) + 1 - (network != "" and network == read_network))
    second = I("VADD_vmac_cm2_add_scd", dst="dm3", acc1="dm1", c="r31", acc="r5")
    out = _timed([_receiver([I("VCLR", dst="dm1"), 8, ins, *at(k, second), 20, _keep("bmll3", 0)]) for k in ks])
    r.equal("a second vadd with scd adds word 2 to word 1 from distance", first(ks, [v[OUT] == 3 * WORD for v in out]),
            cycle(ins.name, "dst", **ins.ops) - cycle(second.name, "acc1", **second.ops))
    out = _timed([_receiver([movx("r6", 0xFFFF), mv("crFPMask", "r6"), movx("r7", 0), mv("srFPFlags", "r7"), 8, float_, *at(k, mv("r6", "srFPFlags")), 20,
                             I("ST_dms_sts_idx_imm", src="r6", ptr="p1", imm=0)]) for k in ks])
    r.equal("vadd.f: srFPFlags (the zero lanes) from distance", first(ks, [v[OUT] != 0 for v in out]), cycle(float_.name, "def srFPFlags", **float_.ops))


@part
def one_register_cycles(r: Report) -> None:
    """When r31 is configuration and index of one instruction they are read in different cycles: a mov into r31 in its bundle changes the index alone."""
    ds = range(-3, 4)
    out = _timed([_receiver([I("VMOV_3", dst="dm2"), 10, mv("r31", "r3"), 8, *placed(add(acc="r31"), mv("r31", "r0"), d), 20,
                             _keep("bmll1", 0), _keep("bmlh1", 1), _keep("bmhh1", 2)]) for d in ds])
    ins = add(acc="r31")
    written = cycle("MOV_alu_mv_mv_mv_scl", "dst", dst="r31", src="r0")
    r.equal("r31 = 1, a mov r31, 0 at distance -3..3: (configuration used, index used)", [(int(v[OUT + 32] == 0), int(v[OUT + 16] != 0)) for v in out],
            [(int(d > cycle(ins.name, "acc", **ins.ops) - 1 - written), int(d > cycle(ins.name, "c", **ins.ops) - 1 - written)) for d in ds])


@part
def index_chain(r: Report) -> None:
    """r31++ forwards to the next receive of either kind: whichever takes its word first counts first, and for a shared word r31 counts once."""
    ks = range(1, 8)
    out = _timed([_receiver([add_incr(), *at(k, mv("r6", "r31")), 20, I("ST_dms_sts_idx_imm", src="r6", ptr="p1", imm=0)]) for k in ks])
    r.equal("vadd r31++: a mov of r31 at distance 1..7 reads", [int(v[OUT]) for v in out],
            [int(k >= cycle(add_incr().name, "r_out", **add_incr().ops)) for k in ks])
    out = _timed([_receiver([add_incr(), *at(k, add_incr("dm3")), 20, _keep("bmll1", 0), _keep("bmlh3", 1), _keep("bmll3", 2)]) for k in ks])
    r.equal("a second vadd r31++ at distance 1..7: (its word in quarter 1, in quarter 0)", [(_word(v[OUT + 16]), _word(v[OUT + 32])) for v in out],
            [(2, 0)] * len(ks))
    plain = I("VMOV_lda_mv_scd_dm_dyn", dst="dm3", r_out="r31", r="r31")
    out = _timed([_receiver([plain, *at(k, add()), 20, _keep("bmll1", 0), _keep("bmlh1", 1)]) for k in range(1, 9)])
    lead = _lead(add())
    r.equal("vmov r31++, vadd scd[r31] at distance 1..8: (the vadd's word, its quarter)",
            [(_word(max(v[OUT], v[OUT + 16])), int(v[OUT + 16] != 0)) for v in out],
            [(1, 0) if k <= lead else (2, 1) for k in range(1, 9)])
    ds = range(-2, 7)
    save = [20, I("ST_dms_sts_idx_imm", src="r31", ptr="p1", imm=-32),
            *[_keep(f"bm{q}{k}", j + 4 * h) for h, k in enumerate((3, 1)) for j, q in enumerate(("ll", "lh", "hl", "hh"))]]

    def place(v: np.ndarray, start: int) -> tuple:
        """(word, quarter) of a dm register among the results."""
        return next(((_word(v[OUT + 16 * (start + j)]), j) for j in range(4) if v[OUT + 16 * (start + j)]), (0, 0))
    out = _timed([_receiver([*placed(plain, add_incr(), d), *save]) for d in ds])
    want = [((2, 1), (1, 0), 2) if d < lead else ((1, 0), (1, 0), 1) if d == lead else ((1, 0), (2, 1), 2) for d in ds]
    r.equal("vmov r31++ and vadd r31++ at distance -2..6: (the vmov's word and quarter, the vadd's, r31)",
            [(place(v, 0), place(v, 4), int(v[OUT - 8])) for v in out], want)


@part
def index_written(r: Report) -> None:
    """A write of r31 that lands with a cascade accumulator's r31++, one bundle behind it, leaves the OR of both in r31."""
    values = [(0, 6), (1, 5), (2, 4), (3, 8)]
    ds = range(-1, 4)
    out = _timed([_receiver([movx("r31", a), movx("r6", b), 8, *placed(add_incr(), mv("r31", "r6"), d), 20,
                             I("ST_dms_sts_idx_imm", src="r31", ptr="p1", imm=0)])
                  for d in ds for a, b in values]).reshape(len(ds), len(values), -1)
    # (the index is read and r31++ lands after the instruction's cycle 2; a mov's value lands 1 cycle after its issue)
    lands = cycle(add_incr().name, "r_out", **add_incr().ops)
    for d, v in zip(ds, out, strict=True):
        want = [b + 1 if d < lands - 1 else a + 1 | b if d == lands - 1 else b for a, b in values]
        r.equal(f"r31 = a, vadd r31++, mov r31, b at distance {d}: r31", [int(x[OUT]) for x in v], want)


@part
def index_loop(r: Report) -> None:
    """In a loop of scd[r31++] accumulators a mov r31 counts for a receive of its own bundle and must be 2 or more behind the last r31++."""
    ms, next_at = range(10), 8
    receivers = []
    for m in ms:
        slots: list[list[I]] = [[] for _ in range(12)]
        slots[0].append(add_incr())
        slots[next_at].append(add_incr("dm3"))
        slots[m].append(mv("r31", "r0"))
        receivers.append(_receiver([movx("r31", 3), 8, *[s or 1 for s in slots], 20,
                                    *[_keep(f"bm{q}{k}", j + 4 * h) for h, k in enumerate((1, 3)) for j, q in enumerate(("ll", "lh", "hl", "hh"))]]))
    out = _timed(receivers)

    def quarter(v: np.ndarray, start: int) -> int | None:
        return next((j for j in range(4) if v[OUT + 16 * (start + j)]), None)
    r.equal("r31 = 3, a mov of 0 at distance 0..9 behind the first of two r31++ 8 apart: (quarter of the first, of the second)",
            [(quarter(v, 0), quarter(v, 4)) for v in out], [(0, 1) if m == 0 else (3, None) if m in (1, next_at + 1) else (3, 0) for m in ms])


@part
def waiting(r: Report) -> None:
    """A cascade accumulator instruction waits only for a word it takes: with r31 above 3 or crSCDEn 0 it runs on an empty link."""
    for kind in ("vadd", "vadd r31++", "vaddmac.f bf16"):
        out = _timed([_receiver([movx("r31", v), 8, count("l5"), _make(kind), 12, count("l6"), 12, store("r10", "p1"), store("r12", "p1")], wait=0)
                      for v in (4, 7, -1 << 31)], _sender(1, wait=4000))
        r.equal(f"{kind} with r31 = 4, 7, 2^31 and nothing sent: cycles for 14 bundles", [int(v[OUT + 1]) - int(v[OUT]) for v in out], [14] * 3)
    v = _timed([_receiver([mv("crSCDEn", "r0"), 8, count("l5"), add(), 8, count("l6"), 12, store("r10", "p1"), store("r12", "p1"), _keep("bmll1", 1)], wait=0)],
               _sender(1, wait=3000))[0]
    r.equal("vadd with crSCDEn = 0 and nothing sent: cycles for 10 bundles, its word", (int(v[OUT + 1]) - int(v[OUT]), _word(v[OUT + 16])), (10, 0))


@part
def rate(r: Report) -> None:
    """Cascade accumulator instructions take one word per bundle."""
    n = 16
    sender = program([*ENABLE, *HEAD, *nops(100), *[send()] * (2 * n), 20])
    v = _timed([_receiver([count("l5"), *[add()] * n, count("l6"), 12, store("r10", "p1"), store("r12", "p1"), *[receive("x5")] * n, 20])], sender)[0]
    r.equal(f"cycles between counter reads around {n} of them in {n} bundles, on a link that is kept full", int(v[OUT + 1]) - int(v[OUT]), n + 1)
