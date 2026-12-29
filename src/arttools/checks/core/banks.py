"""The eight banks of a tile's data memory and the accesses of its own core: who waits for whom, in which order they are served, and in which cycle an
instruction uses its bank."""

from __future__ import annotations

import functools
import itertools
import re

import numpy as np

from ... import isa
from ...isa import I
from ...npu.rig import DM, Rig
from ...sim import machine
from ...sim.pipeline import Core
from ..cases import Case
from ..code import COUNTER, END, assemble, movx
from ..conflicts import conflict, fits
from ..leaves import leaves_of
from ..report import Report, part
from ..work import spread

LAST = 12  # bundles between the two accesses of a pair
TAIL = 24  # bundles behind the first access of a unit that its second counter read waits
QUIET = 26  # cycles between the two counter reads of a unit without any stall
AT = 0x78800  # where the accesses of a unit go: region 2 (the results are at the start of the data memory)
SHIFTS = [0, 32, 64, 0x4000, 0x8020]  # of the second address against the first
EVERY = {  # one instruction for each kind of access -> its bytes
    "LDA_s8_idx_imm": 1, "LDA_u16_idx_imm": 2, "LDA_dms_lda_idx_imm": 4, "LDA_dmv_lda_q_idx_imm": 16, "VLDA_128_dmv_lda_w_idx_imm": 16,
    "VLDA_dmw_lda_w_idx_imm": 32, "VLDA_dmx_lda_x_idx_imm": 64, "VLDA_dmx_lda_bm_idx_imm": 64, "VLDA_dmx_lda_fifohl_idx_imm": 64,
    "VLDA_UPS_2x_dmw_lda_ups_w2b_idx_imm_upsSign0": 32, "VLDA_UPS_4x_dmx_lda_ups_x2d_idx_imm_upsSign0": 64,
    "VLDA_CONV_fp32_bf16_dmx_lda_ups_bf_idx_imm": 64, "VLDB_128_idx_imm": 16, "VLDB_dmw_ldb_idx_imm": 32, "VLDB_dmx_ldb_x_idx_imm": 64,
    "VLDB_UNPACK_dmx_ldb_unpack_idx_imm_unpackSign0": 64, "VLDB_4x16_lo": 64, "VLDB_4x16_hi": 64, "VLDB_4x32_lo": 64, "VLDB_4x32_hi": 64,
    "VLDB_4x64_lo": 64, "VLDB_4x64_hi": 64, "VLDA_FILL_512": 64, "VLDB_FILL_512": 64, "VLDA_POP_512_normal_pop": 64, "VLDB_POP_512_normal_pop": 64,
    "VLDA_POP_576_normal_pop": 64, "ST_s8_idx_imm": 1, "ST_s16_idx_imm": 2, "ST_dms_sts_idx_imm": 4, "ST_dmv_sts_q_idx_imm": 16,
    "VST_128_dmv_sts_w_idx_imm": 16, "VST_dmw_sts_w_idx_imm": 32, "VST_dmx_sts_x_idx_imm": 64, "VST_dmx_sts_bm_idx_imm": 64,
    "VST_dmx_sts_fifohl_idx_imm": 64, "VST_PACK_dmx_sts_pack_idx_imm_packSign0": 32, "VST_SRS_2x_dmw_sts_srs_bm_idx_imm_srsSign0": 32,
    "VST_SRS_4x_dm_sts_srs_cm_idx_imm_srsSign0": 32, "VST_CONV_bf16_fp32_dmx_sts_srs_bf_idx_imm": 64, "VST_PUSH_512": 64, "VST_FLUSH_512_normal_flush": 64,
    "VST_FLUSH_512_CONV_normal_flush": 64}
ORDERS = ("ABS", "SAB", "BSA")  # the three states of a bank's arbiter: who of the lda slot, the ldb slot and the st slot goes first
LDA, LDB = "VLDA_dmw_lda_w_idx_imm", "VLDB_dmw_ldb_idx_imm"


def banks_of(address: int, nbytes: int) -> set[int]:
    """The banks that an access uses: address bits 15:14 (the 16 KB region) and bit 5."""
    return {(a >> 14 & 3) * 2 + (a >> 5 & 1) for a in range(address, address + nbytes)}


def stalls_of(requests: list[tuple[str, int]]) -> int:
    """The stall cycles of a bundle whose requests are (port, bank): each bank serves one a cycle."""
    served = [b for _, b in set(requests)]
    return max((served.count(b) - 1 for b in served), default=0)


# --- units: stalls of a few bundles between two reads of the cycle counter -----------------------------------------------------------------------

def unit(setup: list, body: list, distance: int = 0) -> list:
    """The code of one measurement: ``body`` (1 + distance bundles) between two reads of the counter; their difference goes to [p7]."""
    return [*setup, 8, I(COUNTER, dst="l0"), *body, TAIL - distance, I(COUNTER, dst="l1"), 2, I("SUB", d0="r2", s0="r2", s1="r0"), 1,
            I("ST_dms_sts_pstm_nrm_imm", ptr="p7", src="r2", imm=4), 8]


def stalls(units: list[list], data: np.ndarray | None = None) -> np.ndarray:
    """The cycles of each unit beyond its bundles. data: [bytes] of every core's memory, from 0x1000 on."""
    head, tail = isa.program([movx("p7", DM), 4], pad=False), isa.program(END, pad=False)
    programs, count, code, n = [], [], head, 0
    for u in units:
        c = isa.program(u, pad=False)
        if len(code) + len(c) + len(tail) > 0x3F00 or n == 1000:
            programs.append(code + tail)
            count.append(n)
            code, n = head, 0
        code, n = code + c, n + 1
    programs.append(code + tail)
    count.append(n)
    programs = [p + bytes(-len(p) % 16) for p in programs]
    with Rig() as rig:
        out = rig.run(programs, None if data is None else np.broadcast_to(data, (len(programs), len(data))), data_at=0x1000, out_len=4000, cycles=1 << 14)
    cycles = np.concatenate([out.view(np.uint32)[k, :n] for k, n in enumerate(count)]).astype(np.int64)
    return cycles - QUIET


def accesses(size: int, port: str, rng: np.random.Generator, store_from: int = 0x1000) -> tuple[isa.I, int]:
    """A load or store of ``size`` bytes of a port, and an address for it: few places, so that accesses often meet."""
    names = {"A": {1: "LDA_s8_idx_imm", 2: "LDA_u16_idx_imm", 4: "LDA_dms_lda_idx_imm", 16: "LDA_dmv_lda_q_idx_imm", 32: LDA, 64: "VLDA_dmx_lda_x_idx_imm"},
             "B": {16: "VLDB_128_idx_imm", 32: LDB, 64: "VLDB_dmx_ldb_x_idx_imm"},
             "S": {4: "ST_dms_sts_idx_imm", 16: "ST_dmv_sts_q_idx_imm", 32: "VST_dmw_sts_w_idx_imm", 64: "VST_dmx_sts_x_idx_imm"}}
    name = names[port][size]
    pointer = {"A": "p1", "B": "p2", "S": "p3"}[port]
    ops = {o["name"]: pointer if o["name"] == "ptr" else 0 for o in isa.INS[name]["operands"]}
    register = {"A": {1: "r4", 2: "r4", 4: "r4", 16: "q0", 32: "wl4", 64: "x4"}, "B": {16: "wl5", 32: "wl5", 64: "x5"},
                "S": {4: "r6", 16: "q1", 32: "wl6", 64: "x7"}}[port][size]
    ops["src" if port == "S" else "dst"] = register
    region = int(rng.integers(4))
    low = store_from if port == "S" and region == 0 else 0x800
    address = region * 0x4000 + low + 32 * int(rng.integers(8)) + int(rng.integers(32))
    return I(name, **ops), DM + address // size * size


@part
def requests(r: Report) -> None:
    """A bank of the data memory is 32 bytes wide and picked by address bits 15:14 and 5; an access uses every bank its bytes touch. A bank serves one request
    of the core's slots a cycle, and the core waits for the longest queue of a bank: (requests of it) - 1 cycles."""
    rng = r.rng()
    sizes = {"A": (1, 2, 4, 16, 32, 64), "B": (16, 32, 64), "S": (4, 16, 32, 64)}
    units, want, texts = [], [], []
    for _ in range(r.pick(6000, 600)):
        ports = sorted(rng.choice(list("ABS"), int(rng.integers(1, 4)), replace=False), key="ABS".index)
        setup, body, req = [], [], []
        for p in ports:
            size = int(rng.choice(sizes[p]))
            ins, address = accesses(size, str(p), rng, store_from=0x2000)
            setup.append(movx(str(ins.ops["ptr"]), address))
            body.append(ins)
            req += [(str(p), b) for b in banks_of(address, size)]
        try:
            isa.bundle(body)
        except ValueError:
            continue
        units.append(unit(setup, [body]))
        want.append(stalls_of(req))
        texts.append(", ".join(f"{p} {i.name} at {int(s.ops['i']):#x}" for p, i, s in zip(ports, body, setup, strict=True)))
    r.arrays("stall cycles of a bundle with one to three accesses", stalls(units), np.array(want), lambda k: texts[k])


# --- every pair of accesses against the simulator --------------------------------------------------------------------------------------------------

def operands(name: str, rng: np.random.Generator, avoid: set[str]) -> Case | None:
    """Random operands away from ``avoid`` and from the registers of the measuring code; None if there are none (two pushes)."""
    own = avoid | {"r0", "r1", "r2", "r3", "p7", "sp"}
    for _ in range(300):
        c = Case(name, rng=rng)
        if "imm" in c.ops:
            c.ops["imm"] = 0
            c.ins = I(c.name, **c.ops)
        regs = set().union(*(leaves_of(str(v)) for v in c.ops.values() if isinstance(v, str)), set(), isa.INS[name]["implicit_defs"], isa.INS[name]["implicit_uses"])
        if not regs & own:
            c.regs = regs  # ty: ignore[missing-attribute]
            return c
    return None


def setup_of(c: Case, address: int) -> list:
    """What a unit does before it for the access of ``c``: an empty FIFO, the address in the pointer or in the lanes."""
    out: list = [movx(str(v), 0) for k, v in c.ops.items() if k in ("pos", "avail")]
    if c.name.startswith("VLDB_4x"):
        return [*out, movx("r3", address), 1, I("VBCST_32", dst="x" + re.sub(r"\D+", "", str(c.ops["src"])), src="r3")]
    return [*out, movx(str(c.pointer), address)]


def pair(a: Case | None, b: Case | None, distance: int, shift: int) -> list | None:
    """The unit of two accesses, ``distance`` bundles apart (0: in one); None if the two do not fit in a bundle."""
    setup = [x for c, at in ((a, AT), (b, DM | (AT + shift) & 0xFFFF)) if c is not None for x in setup_of(c, at)]
    first, second = (a.ins if a else 1), (b.ins if b else 1)
    if distance == 0:
        both = [x for x in (first, second) if isinstance(x, isa.I)]
        if len(both) == 2:
            if both[0].slot == both[1].slot:
                return None
            try:
                isa.bundle(both)
            except ValueError:
                return None
        return unit(setup, [both or 1])
    return unit(setup, [first, *([distance - 1] if distance > 1 else []), second], distance)


def simulated(units: list[list]) -> list[int]:
    """The stalls the simulator counts up to the second read of the counter (which it leaves out, with what follows)."""
    machine.load_all()
    out = []
    for u in units:
        first, second = (j for j, x in enumerate(u) if isinstance(x, isa.I) and x.name == COUNTER)
        code = isa.program([*u[:first], 1, *u[first + 1:second]], pad=False)
        c = Core(code + bytes(16), np.zeros((1, 0x10000), np.uint8))
        c.run(len(code))
        out.append(int(c.stalls[0]))
    return out


def shares_port(a: Case, b: Case) -> bool:
    """A vldb.4x reads its lanes' addresses through the port of the st slot's vector data, so a vector store cannot share its bundle."""
    return any(x.name.startswith("VLDB_4x") and str(y.ops.get("src", "")).startswith(("w", "x", "y")) for x, y in ((a, b), (b, a)))


def every_pair(r: Report, stores_first: bool) -> None:
    rng = r.rng("pairs", int(stores_first))
    kinds = list(EVERY)
    is_store = lambda n: "ST_" in n[:4]
    firsts = [n for n in kinds if is_store(n) == stores_first]
    todo = list(itertools.product(firsts, kinds))
    if r.quick:
        todo = [todo[i] for i in rng.choice(len(todo), 60, replace=False)]
    units, meta = [], []
    for n in sorted({x for p in todo for x in p}):  # (alone: distance 1, the second access absent)
        c = operands(n, rng, set())
        assert c is not None
        units.append(pair(c, None, 1, 0))
        meta.append((n, "alone", 1, 0))
    for a, b in todo:
        ca = operands(a, rng, set())
        assert ca is not None
        cb = operands(b, rng, ca.regs)  # ty: ignore[missing-attribute]
        if cb is None:
            continue
        for shift, d in itertools.product(SHIFTS, range(LAST + 1)):
            if conflict(a, b, d) or (d == 0 and shares_port(ca, cb)):
                continue
            u = pair(ca, cb, d, shift)
            if u is not None:
                units.append(u)
                meta.append((a, b, d, shift))
    got = stalls(units)
    model = np.array([x for part in spread(simulated, [units[k:k + 500] for k in range(0, len(units), 500)]) for x in part])
    name = lambda k: f"{meta[k][0]}, then {meta[k][1]} {meta[k][2]} bundles later, the address {meta[k][3]:#x} above"
    what = "stall cycles of two accesses, a store first" if stores_first else "stall cycles of two accesses, a load first"
    r.arrays(what, got, model, name)


@part
def load_pairs(r: Report) -> None:
    """A load and any other access of the core, both orders, 0 to 12 bundles and five address distances apart, cost the stall cycles of the banks' model."""
    every_pair(r, False)


@part
def store_pairs(r: Report) -> None:
    """A store and any other access of the core, both orders, 0 to 12 bundles and five address distances apart, cost the stall cycles of the banks' model."""
    every_pair(r, True)


# --- in which cycle an instruction uses its bank ---------------------------------------------------------------------------------------------------

def uses_at(name: str) -> set[int]:
    """The cycles of its bundle's own cycle 1 on in which an instruction uses the bank."""
    if re.match(r"ST_s(8|16)", name):
        return {5, 11}  # (it reads the word, then writes it)
    if re.match(r"VST.*(PUSH|FLUSH).*CONV", name):
        return {8}
    if re.match(r"VST_SRS", name):
        return {7}
    if re.match(r"VST.*(PUSH|FLUSH)", name):
        return {6}
    return {5}


@part
def times(r: Report) -> None:
    """Counting its bundle as cycle 1, a load uses its bank in cycle 5; a store in 5, a push or flush in 6, vst.srs in 7, a push or flush with a conversion
    in 8; a store of 8 or 16 bits in cycle 5 and again in 11."""
    rng = r.rng()
    units, meta = [], []
    for n in EVERY:
        first = operands(n, rng, set())
        assert first is not None
        probe = LDB if isa.INS[n]["slot"] == "lda" else LDA  # (a load uses the bank in cycle 5, so it meets an access in cycle 5 + d when d bundles later)
        second = operands(probe, rng, first.regs)  # ty: ignore[missing-attribute]
        assert second is not None
        for d in range(0 if fits(n, probe) and not n.startswith("VLDB_4x") else 1, 9):
            u = pair(first, second, d, 0)
            if u is not None:
                units.append(u)
                meta.append((n, d))
    got = stalls(units)
    # (all lanes of a vldb.4x have one address here: lanes 0 and 2, and 1 and 3, meet in a bank)
    want = np.array([int(d + 5 in uses_at(n)) + int(n.startswith("VLDB_4x")) for n, d in meta])
    r.arrays("stall cycles of an access and a load of its bank 0 to 8 bundles later", got, want, lambda k: f"{meta[k][0]}, the load {meta[k][1]} bundles later")


@part
def counter_gap(r: Report) -> None:
    """A load uses its bank in cycle 5 of its bundle, so the stall of the loads in bundle i shows between the cycle counter reads of bundles i + 3 and i + 4."""
    cases = [(i, loads) for i in range(7) for loads in (2, 3)]
    lda, ldb = I(LDA, dst="wl4", ptr="p1", imm=0), I(LDB, dst="wl5", ptr="p2", imm=0)
    store = I("VST_dmw_sts_w_idx_imm", src="wl6", ptr="p3", imm=0)
    programs = []
    for i, loads in cases:
        body = [[I(COUNTER, dst=f"l{j}"), *([lda, ldb, *([store] if loads == 3 else [])] if j == i else [])] for j in range(12)]
        code = [movx("p1", AT), movx("p2", AT), movx("p3", AT), movx("p7", DM), 8, *body, 12,
                *[I("ST_dms_sts_pstm_nrm_imm", ptr="p7", src=f"r{2 * j}", imm=4) for j in range(12)], *END]
        programs.append(assemble(code))
    with Rig() as rig:
        out = rig.run(programs, None, out_len=64, cycles=1 << 11).view(np.uint32).astype(np.int64)[:, :12]
    want = np.array([[loads - 1 + 1 if k == i + 3 else 1 for k in range(11)] for i, loads in cases])
    r.arrays("cycles between the counter reads of 12 bundles, one of them with two or three accesses of one bank", np.diff(out), want,
             lambda k: f"bundle {cases[k][0]} with {cases[k][1]} accesses")


# --- the order in which a bank serves the slots ---------------------------------------------------------------------------------------------------

def serve(want: list[str], state: int) -> tuple[list[str], int]:
    """The order in which the slots of ``want`` are served by a bank whose arbiter is in ``state``, and its state after: one a cycle, each cycle in the
    order of the state it then has."""
    left, out = list(want), []
    while left:
        who = min(left, key=ORDERS[state].index)
        left.remove(who)
        out.append(who)
        state = (state + 1) % 3
    return out, state


PROBES, ALONE = 8, 6  # probes of a sequence, at most this many accesses of the bank between two of them
RESULTS_A, RESULTS_B = 0x400, 0x800  # in the data memory
BANK, OTHER = 0x8800, 0x8820  # the probed bank and another one


def sequence(rng: np.random.Generator, wide: bool) -> tuple[list, list[dict]]:
    """A program of ``PROBES`` bundles in which loads and a store of one address meet (wide: 64 bytes, both banks of a region), with other accesses
    between them, and for each probe what the arbiter's states have to do with it: the number of accesses of each bank before it."""
    store = I("VST_dmx_sts_x_idx_imm", src="x6", ptr="p1", imm=0) if wide else I("ST_dms_sts_idx_imm", src="r20", ptr="p1", imm=0)
    loads = [I("VLDA_dmx_lda_x_idx_imm", dst="x4", ptr="p1", imm=0)] if wide else [I("LDA_dms_lda_idx_imm", dst="r8", ptr="p1", imm=0),
                                                                                   I(LDB, dst="wl4", ptr="p1", imm=0)]
    code: list = [movx("p1", DM + BANK), movx("p2", DM + OTHER), movx("p7", DM + RESULTS_A), movx("p6", DM + RESULTS_B), movx("r20", 0), 4]
    probes = []
    moved = [0, 0]
    lone = lambda p: I(LDA, dst="wl5", ptr=p, imm=0)
    for k in range(PROBES):
        for _ in range(int(rng.integers(0, ALONE))):
            pick = int(rng.integers(4 if wide else 3))
            if pick == 0:
                code += [lone("p1")]
                moved[0] += 1
            elif pick == 1:
                code += [lone("p2")]
                moved[1] += int(wide)
            elif pick == 2:
                code += [int(rng.integers(1, 6))]  # (cycles without any access)
            else:
                code += [[lone("p1"), I(LDB, dst="wh5", ptr="p2", imm=0)]]
                moved = [m + 1 for m in moved]
        code += [6]
        if wide:
            code += [movx("r21", k + 1), 1, I("VBCST_32", dst="x6", src="r21"), 3, [*loads, store], 10,
                     I("VST_dmx_sts_x_pstm_nrm_imm", src="x4", ptr="p6", imm=64)]
        else:
            code += [movx("r20", k + 1), 1, [*loads, store], 10, I("ST_dms_sts_pstm_nrm_imm", src="r8", ptr="p7", imm=4),
                     I("VST_dmw_sts_w_pstm_nrm_imm", src="wl4", ptr="p6", imm=32)]
        probes.append({"moved": list(moved)})
        moved = [m + (2 if wide else 3) for m in moved]
    return [*code, *END], probes


def read(out: np.ndarray, wide: bool) -> np.ndarray:
    """The numbers (0: the memory before; k: stored by probe k - 1) that the loads of each probe returned: [PROBES, 2]."""
    w = out.view(np.uint32)
    if wide:
        x = w[RESULTS_B // 4:RESULTS_B // 4 + 16 * PROBES].reshape(PROBES, 16)
        return np.stack([x[:, 0], x[:, 8]], 1).astype(np.int64)
    return np.stack([w[RESULTS_A // 4:RESULTS_A // 4 + PROBES], w[RESULTS_B // 4:RESULTS_B // 4 + 8 * PROBES:8]], 1).astype(np.int64)


def predicted(probes: list[dict], start: tuple[int, int], wide: bool) -> np.ndarray:
    """What the probes return when the two banks' arbiters start in the states ``start``."""
    out = []
    for k, p in enumerate(probes):
        row = []
        for bank in (0, 1) if wide else (0,):
            order, _ = serve(["A", "S"] if wide else ["A", "B", "S"], (start[bank] + p["moved"][bank]) % 3)
            row += [k + 1 if order.index("S") < order.index(x) else k for x in ("A" if wide else "AB")]
        out.append(row)
    return np.array(out)


def arbiter_part(r: Report, wide: bool) -> None:
    rng = r.rng("wide" if wide else "narrow")
    n = r.pick(256, 64)
    made = [sequence(rng, wide) for _ in range(n)]
    programs = [assemble(c) for c, _ in made]
    with Rig() as rig:
        out = rig.run(programs, np.zeros((n, 64), np.uint8), data_at=BANK, out_len=0x1000, cycles=1 << 13)
    got, want = [], []
    mixed = 0
    for k, (_, probes) in enumerate(made):
        seen = read(out[k], wide)
        options = [predicted(probes, start, wide) for start in itertools.product(range(3), range(3) if wide else [0])]
        got.append(seen)
        want.append(max(options, key=lambda o: (o == seen).sum()))
        mixed += int(wide and (seen[:, 0] != seen[:, 1]).any())
    name = "a 64-byte load and store of one address: the probe that stored what each half returns" if wide else (
        "an lda, a vldb and a store of one word: the probe that stored what each of the two loads returns")
    r.arrays(name, np.array(got), np.array(want), lambda k: f"sequence {k}")
    if wide:
        r.count("sequences in which a probe returns one half from before the store and the other from after it", 1, int(mixed == 0),
                [] if mixed else ["no probe returned two halves of different age"])


@part
def arbiter(r: Report) -> None:
    """A bank's arbiter has three states, with the orders lda ldb st, st lda ldb and ldb st lda, and moves to the next with every access it serves. So a load and
    a store that meet give the old or the new value by turns; idle cycles and other banks do not move it."""
    arbiter_part(r, False)


@part
def halves(r: Report) -> None:
    """Each bank decides for itself: a 64-byte load that meets a 64-byte store of its address can return one half from before the store and the other from after
    it."""
    arbiter_part(r, True)


# --- vldb.4x ---------------------------------------------------------------------------------------------------------------------------------------

TABLE = 0x1000  # the lane addresses in the data memory


def lookup_requests(addresses: np.ndarray, hi: bool) -> list[tuple[str, int]]:
    """The requests of a vldb.4x with these 8 addresses: lanes 0 and 1 through port A, 2 and 3 through B; lane k reads half k & 1 of its line."""
    lanes = addresses[4:] if hi else addresses[:4]
    return [("AB"[k // 2], (int(a) >> 14 & 3) * 2 + k % 2) for k, a in enumerate(lanes)]


@part
def lookups(r: Report) -> None:
    """vldb.4x uses both load ports, and each lane one bank: even lanes the first half of their line, odd lanes the second half. So lanes 0 and 2, or 1 and 3,
    in one 16 KB region cost a stall, and no other pair does."""
    rng = r.rng()
    combos = list(itertools.product(range(4), repeat=4))
    n = r.pick(len(combos) * 4, 64)
    order = rng.choice(len(combos), n, replace=False) if r.quick else np.arange(n) % len(combos)
    kinds = [(w, h) for w in (16, 32, 64) for h in ("lo", "hi")]
    units, want, texts = [], [], []
    tables = np.zeros((n, 8), np.int64)
    for k, regions in enumerate(combos[int(i)] for i in order):
        width, half = kinds[k % len(kinds)]
        at = DM + np.array(regions) * 0x4000 + 0x800 + 64 * rng.integers(0, 16, 4) + 4 * rng.integers(0, 16, 4)
        other = DM + 0x4000 * rng.integers(0, 4, 4) + 0x800 + 4 * rng.integers(0, 16, 4)
        tables[k] = np.concatenate([other, at] if half == "hi" else [at, other])
        units.append(unit([movx("p6", DM + TABLE + 32 * (k % 128)), I("VLDA_dmw_lda_w_idx_imm", dst="wl8", ptr="p6", imm=0), 8],
                          [I(f"VLDB_4x{width}_{half}", dst="wl4", src="wl8")]))
        want.append(stalls_of(lookup_requests(tables[k], half == "hi")))
        texts.append(f"vldb.4x{width}.{half}, lanes in the regions {regions}")
    got = np.concatenate([stalls(units[i:i + 128], data=np.ascontiguousarray(tables[i:i + 128], np.uint32).view(np.uint8).reshape(-1))
                          for i in range(0, n, 128)])
    r.arrays("stall cycles of a vldb.4x", got, np.array(want), lambda k: texts[k])


LANES = 8  # probes of a sequence of the ports' test
LANE_TABLE = BANK - 0x200  # the addresses of the lanes, in one transfer with the probed words


def ports_sequence(rng: np.random.Generator, half: int) -> tuple[list, list[int], list[int]]:
    """Probes of one bank by a vldb.4x64 and a store, where the lanes ``half`` and 2 + ``half`` both read the stored word. (code, the lanes' addresses, the
    accesses of the bank before each probe)."""
    word = DM + BANK + 32 * half  # the first word that those two lanes read: half k & 1 of their line
    elsewhere = DM + 0x4000 + 0x800 + 32 * (1 - half)
    code: list = [movx("p1", word), movx("p6", DM + RESULTS_B), movx("p2", DM + LANE_TABLE), I("VLDA_dmw_lda_w_idx_imm", dst="wl8", ptr="p2", imm=0), 6]
    moved, before = 0, []
    for k in range(LANES):
        for _ in range(int(rng.integers(0, ALONE))):
            if rng.random() < 0.7:
                code += [I(LDA, dst="wl5", ptr="p1", imm=0)]
                moved += 1
            else:
                code += [int(rng.integers(1, 6))]
        code += [movx("r20", k + 1), 6, [I("VLDB_4x64_lo", dst="wl4", src="wl8"), I("ST_dms_sts_idx_imm", src="r20", ptr="p1", imm=0)], 12,
                 I("VST_dmw_sts_w_pstm_nrm_imm", src="wl4", ptr="p6", imm=32)]
        before.append(moved)
        moved += 3
    return [*code, *END], [DM + BANK if k % 2 == half else elsewhere for k in range(4)], before


@part
def lookup_ports(r: Report) -> None:
    """vldb.4x looks up lanes 0 and 1 through the lda slot's port and lanes 2 and 3 through the ldb slot's: with a store to their bank in the same bundle each lane
    is served in the order of its port."""
    rng = r.rng()
    n = r.pick(128, 32)
    made = [ports_sequence(rng, k % 2) for k in range(n)]
    data = np.zeros((n, BANK + 64 - LANE_TABLE), np.uint8)
    for k, (_, lanes, _) in enumerate(made):
        data[k, :16].view(np.uint32)[:] = lanes
    with Rig() as rig:
        out = rig.run([assemble(c) for c, _, _ in made], data, data_at=LANE_TABLE, out_len=0x1000, cycles=1 << 13)
    got, want = [], []
    for k, (_, _, before) in enumerate(made):
        words = out[k].view(np.uint32)[RESULTS_B // 4:RESULTS_B // 4 + 8 * LANES].reshape(LANES, 8).astype(np.int64)
        seen = np.stack([words[:, 2 * (k % 2)], words[:, 4 + 2 * (k % 2)]], 1)  # (lane j of a vldb.4x64 is the j-th 8 bytes of the register)
        options = []
        for start in range(3):
            row = []
            for i, m in enumerate(before):
                order, _ = serve(["A", "B", "S"], (start + m) % 3)
                row.append([i + 1 if order.index("S") < order.index(x) else i for x in "AB"])
            options.append(np.array(row))
        got.append(seen)
        want.append(max(options, key=lambda o: (o == seen).sum()))
    r.arrays("a vldb.4x64 and a store of the word that two of its lanes read: the probe that stored what each of the two returns", np.array(got), np.array(want),
             lambda k: f"sequence {k}, lanes {k % 2} and {2 + k % 2}")


# --- the vector FIFOs ------------------------------------------------------------------------------------------------------------------------------

FIFO_AT = 0x74800  # the pointer of a FIFO test: region 1
REGISTERS_TESTED = [*range(256), 256, 257, 300, 384, 448, 511, 512, -4, -64, -100]
FIFO_NAMES = [n for n in isa.INS if n.startswith(("VLDA_FILL", "VLDB_FILL", "VLDA_POP", "VLDB_POP", "VST_PUSH", "VST_FLUSH")) and not n.endswith(("_2D", "_3D"))]


def count_of(name: str, register: int) -> bool:
    """Whether a fill or pop loads, by its position register: the count is the register's low 8 bits, of which 192..255 are negative."""
    if name.startswith(("VLDB_FILLX", "VLDB_POPX")):
        return True
    c = register & 0xFF
    c = c if c < 192 else c - 256
    pop = {"512": 64, "544": 68, "576": 72, "640": 80, "704": 88}
    size = pop[name.split("_")[2]] if "_POP_" in name else 0
    return 0 <= c <= 64 + size


def store_delay(name: str) -> int:
    return min(uses_at(name)) - 5 if name.startswith("VST") else 0


def fifo_unit(c: Case, register: int, region: int) -> list:
    """A FIFO instruction with ``register`` as its position, and a 64-byte load or store of ``region`` in the cycle in which it uses the bank."""
    d = store_delay(c.name)
    other = I("VLDB_dmx_ldb_x_idx_imm" if isa.INS[c.name]["slot"] != "ldb" else "VLDA_dmx_lda_x_idx_imm", dst="x11", ptr="p6", imm=0)
    position = str(c.ops.get("pos") or c.ops.get("avail"))
    setup = [movx(str(c.pointer), FIFO_AT), movx(position, register), movx("r30", 0), movx("p6", DM | region << 14 | 0x800)]
    body = [[c.ins, other]] if d == 0 else [c.ins, *([d - 1] if d > 1 else []), other]
    return unit(setup, body, d)


@functools.lru_cache(None)
def fifo_cases(stores: bool) -> list[Case]:
    rng = np.random.default_rng(0)
    out = []
    for n in FIFO_NAMES:
        if n.startswith("VST") != stores:
            continue
        c = operands(n, rng, {"x11", "p6", "wl11", "wh11"} | (set() if "X_" in n else {"r30"}))
        assert c is not None
        try:
            isa.program(fifo_unit(c, 0, 1), pad=False)
        except (ValueError, AssertionError):
            continue
        out.append(c)
    return out


def fifo_part(r: Report, stores: bool) -> None:
    rng = r.rng("fifo", int(stores))
    units, meta = [], []
    for c in fifo_cases(stores):
        regs = REGISTERS_TESTED
        if r.quick:
            regs = [0, 4, 63, 64, 65, 68, 72, 128, 132, 136, 144, 152, 156, 191, 192, 255, 256, 300, 448, -4, *rng.integers(0, 512, 4).tolist()]
        for register in regs:
            # the line of a load is at pointer + register, so the other access is put into its region (a negative register stays in region 1)
            region = ((FIFO_AT + register & 0xFFFFF) >> 14 & 3) if not stores else 1
            for other, meets in ((region, True), (region ^ 2, False)):
                units.append(fifo_unit(c, int(register), other))
                meta.append((c.name, int(register), meets))
    got = stalls(units)
    want = np.array([int(meets and (stores or count_of(name, register))) for name, register, meets in meta])
    what = "stall cycles beside a load of the same region, or of another one" if not stores else (
        "stall cycles beside a load of the region of the FIFO's line, or of another one")
    r.arrays(what, got, want, lambda k: f"{meta[k][0]} with the position register {meta[k][1]:#x}" + ("" if meta[k][2] else ", other region"))


@part
def fifo_loads(r: Report) -> None:
    """A FIFO fill uses the data memory for a count of 0 to 64, a pop of n bytes for 0 to 64 + n (the count: the low 8 bits of the position register, 192 to
    255 negative), vldb.fillx and vldb.popx always."""
    fifo_part(r, False)


@part
def fifo_stores(r: Report) -> None:
    """Every push and every flush of a store FIFO uses the banks of its line, also when it writes nothing (a push that does not complete a line, a flush of an
    empty FIFO)."""
    fifo_part(r, True)
