"""The order of a core's loads and stores that are close to each other: which of two accesses of one address comes first at each distance, and what stores
that meet in the store pipeline leave."""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Iterator

import numpy as np

from ... import isa
from ...isa import I
from ...isa.state import AUX, BLOCK, OFF, PER_CORE, SR, blank, nbytes, put, randomize, window
from ...sim.pipeline import store_time
from ..cases import Case
from ..fuzz import fuzz
from ..leaves import canonical, leaves_of
from ..report import Report, part
from ..sweep import Job, Result, judge, on_npu, sweep
from ..work import spread

DISTANCES = range(10)  # cycles from the first access to the second one; 0: one bundle
ACCESSES = {  # definition -> bytes of its access
    "LDA_s8_idx_imm": 1, "LDA_u16_idx_imm": 2, "LDA_dms_lda_idx_imm": 4, "LDA_dmv_lda_q_idx_imm": 16, "VLDA_128_dmv_lda_w_idx_imm": 16,
    "VLDA_dmw_lda_w_idx_imm": 32, "VLDA_dmx_lda_x_idx_imm": 64, "VLDA_dmx_lda_bm_idx_imm": 64, "VLDA_dmx_lda_fifohl_idx_imm": 64,
    "VLDA_UPS_2x_dmw_lda_ups_w2b_idx_imm_upsSign0": 32, "VLDA_UPS_4x_dmx_lda_ups_x2d_idx_imm_upsSign0": 64,
    "VLDA_CONV_fp32_bf16_dmx_lda_ups_bf_idx_imm": 64, "VLDB_128_idx_imm": 16, "VLDB_dmw_ldb_idx_imm": 32, "VLDB_dmx_ldb_x_idx_imm": 64,
    "VLDB_UNPACK_dmx_ldb_unpack_idx_imm_unpackSign0": 64, "VLDB_4x32_lo": 64, "VLDA_FILL_512": 64, "VLDB_FILL_512": 64,
    "VLDA_POP_512_normal_pop": 64, "VLDB_POP_512_normal_pop": 64, "VLDA_POP_576_normal_pop": 64,
    "ST_s8_idx_imm": 1, "ST_s16_idx_imm": 2, "ST_dms_sts_idx_imm": 4, "ST_dmv_sts_q_idx_imm": 16, "VST_128_dmv_sts_w_idx_imm": 16,
    "VST_dmw_sts_w_idx_imm": 32, "VST_dmx_sts_x_idx_imm": 64, "VST_dmx_sts_bm_idx_imm": 64, "VST_dmx_sts_fifohl_idx_imm": 64,
    "VST_PACK_dmx_sts_pack_idx_imm_packSign0": 32, "VST_SRS_2x_dmw_sts_srs_bm_idx_imm_srsSign0": 32, "VST_SRS_4x_dm_sts_srs_cm_idx_imm_srsSign0": 32,
    "VST_CONV_bf16_fp32_dmx_sts_srs_bf_idx_imm": 64, "VST_PUSH_512": 64, "VST_FLUSH_512_normal_flush": 64, "VST_FLUSH_512_CONV_normal_flush": 64}

KEEP = np.ones(BLOCK, bool)  # what two orders are compared on: everything but the harness's line and the status flags
KEEP[AUX:AUX + 64] = False
for _r in SR:
    KEEP[OFF[_r][0]:OFF[_r][0] + 4] = False


def is_store(name: str) -> bool:
    return "ST_" in name[:4]


def is_part(name: str) -> bool:
    return bool(re.match(r"ST_s(8|16)_", name))


def stage(name: str) -> str:
    """The kind of a store of the st slot, by the cycle in which it writes."""
    if "SRS" in name:
        return "vst.srs"
    if "PUSH" in name or "FLUSH" in name:
        return "vst.push.conv or vst.flush.conv" if "CONV" in name else "vst.push or vst.flush"
    return "st, vst, vst.pack or vst.conv.bf16"


def documented(a: str, b: str, off: int) -> tuple[str, int]:
    """(the row of the documentation's table, the distance from which ``b`` at ``off`` bytes behind ``a`` is in program order)."""
    if not is_store(a):
        return ("any load, then st.s8 or st.s16", 0) if is_part(b) else ("any load, then a store of the st slot", 1)
    if not is_part(a):
        k = stage(a)
        return f"{k}, then any access", {"st, vst, vst.pack or vst.conv.bf16": 1, "vst.push or vst.flush": 2, "vst.srs": 3}.get(k, 4)
    first = "st.s8 or st.s16, then "
    if not is_store(b):
        return (first + "a load of its bytes", 7) if off < ACCESSES[a] else (first + "a load of other bytes", 0)
    if is_part(b):
        if not off and ACCESSES[b] >= ACCESSES[a]:
            return first + "a byte or halfword store over all of its bytes", 1
        return (first + "a byte or halfword store to the same word", 7) if off < 4 else (first + "a byte or halfword store to another word", 4)
    k = stage(b)
    return f"{first}{k}", {"st, vst, vst.pack or vst.conv.bf16": 7, "vst.push or vst.flush": 6}.get(k, 5)


def offsets(a: str, b: str) -> list[int]:
    """The byte offsets of the second address from the first one."""
    sa, sb = ACCESSES[a], ACCESSES[b]
    if min(sa, sb) >= 4:
        return sorted({0, sb if sb < sa else 0})
    return sorted({k for k in (0, 1, 2, 3, 4, 8, 16, 32) if k % sb == 0})


def _leaves(c: Case, way: str) -> set[str]:
    d = isa.INS[c.name]
    regs = [str(c.ops[o["name"]]) for o in d["operands"] if isinstance(c.ops[o["name"]], str) and (o["dir"] == "out") == (way == "w")]
    return set().union(*(leaves_of(x) for x in [*regs, *d["implicit_defs" if way == "w" else "implicit_uses"]] if x not in SR))


def _pair(a: str, b: str, off: int, rng: np.random.Generator) -> tuple[Case, Case, np.ndarray] | None:
    """Two cases that share no register, ``b``'s address ``off`` bytes behind ``a``'s, and 16 random states for them."""
    for _ in range(300):
        x, y = Case(a, rng=rng), Case(b, rng=rng)
        for c in (x, y):
            if "imm" in c.ops:
                c.ops["imm"] = 0
                c.ins = I(c.name, **c.ops)
        wa, wb, ra, rb = _leaves(x, "w"), _leaves(y, "w"), _leaves(x, "r"), _leaves(y, "r")
        # (not lr: the simulator has one for all 16 tests)
        if wa & (rb | wb) or wb & ra or (x.pointer and x.pointer == y.pointer) or "lr" in wa | wb:
            continue
        lanes = [c.name.startswith("VLDB_4x") for c in (x, y)]
        address = [str(c.ops["src"]) if k else str(c.pointer) for c, k in zip((x, y), lanes, strict=True)]
        data = [str(v) for c, k in zip((x, y), lanes, strict=True) for n, v in c.ops.items()
                if isinstance(v, str) and n not in ("ptr", "ptr_out") and not (n == "src" and k)]
        stored = set().union(*(leaves_of(v) for v in data))
        if any(leaves_of(q) & stored for q in address) or any(v[0] == "p" for v in data):
            continue  # (a stored pointer: its value depends on the test's place)
        break
    else:
        return None
    s = randomize(blank(PER_CORE), rng)
    for r, (o, _) in OFF.items():
        if re.fullmatch(r"(p|m|dn|dj|dc)\d", r):
            s[:, o + 2] &= 0xF
            s[:, o + 3] = 0
    canonical(s)
    x.prepare(s, 0)
    y.prepare(s, 0)
    at = window(np.arange(PER_CORE)).astype(np.int64) + 384
    for k, where, to in zip(lanes, address, (at, at + off), strict=True):
        put(s, where, np.repeat(to[:, None], 8, 1).astype(np.uint32) if k else to.astype(np.uint32))
    return x, y, s


def _index_port(x: Case, y: Case) -> bool:
    """Whether ``x`` is a vldb.4x and ``y`` a store of a vector register: in one bundle they share a read port, the lookup then reads at other addresses."""
    return x.name.startswith("VLDB_4x") and is_store(y.name) and re.match(r"[xwy]", str(y.ops.get("src", ""))) is not None


def _fifo_port(x: Case, y: Case, d: int) -> bool:
    """Whether ``x`` is a fill or pop of the lda slot and ``y`` a store of a FIFO register 6 cycles later: they share the FIFO registers' read port, which is
    no matter of memory order (``core/hazards:pop_and_fifo_reads``)."""
    return d == 6 and bool(re.match(r"VLDA_(FILL|POP)", x.name)) and str(y.ops.get("src", "")).startswith("lf")


def _bodies(x: Case, y: Case) -> list[list | None]:
    """The two orders far apart, then every distance."""
    out: list[list | None] = [[x.ins, 30, y.ins], [y.ins, 30, x.ins]]
    for d in DISTANCES:
        body: list | None = [x.ins, *([d - 1] if d > 1 else []), y.ins] if d else [[x.ins, y.ins]]
        if not d:
            try:
                isa.program(body, pad=False)
            except (ValueError, AssertionError):  # (both in one slot, or no format that holds both)
                body = None
            if _index_port(x, y) or _index_port(y, x):
                body = None
        out.append(body)
    return out


def _ordered(item: tuple[list[tuple[str, str, int]], int]) -> Result:
    """For cells (first, second, offset): the NPU at each distance against the two orders apart and against the simulator."""
    cells, seed = item
    found: list[tuple[str, str, int, list[list | None], np.ndarray]] = []
    ports: list[set[int]] = []  # per cell: the distances at which the two also meet on a register port
    for a, b, off in cells:
        p = _pair(a, b, off, np.random.default_rng([seed, off, *f"{a} {b}".encode()]))
        if p:
            found.append((a, b, off, _bodies(p[0], p[1]), p[2]))
            ports.append({d for d in DISTANCES if _fifo_port(p[0], p[1], d)})
    jobs = [Job(body, s, "as the simulator has it") for *_, bodies, s in found for body in bodies if body is not None]
    out = iter(on_npu(jobs))
    npu = [[None if body is None else next(out) for body in bodies] for *_, bodies, _ in found]
    result = judge(jobs, [o for runs in npu for o in runs if o is not None])
    for (a, b, off, bodies, _), runs, shared in zip(found, npu, ports, strict=True):
        row, safe = documented(a, b, off)
        ab, ba = runs[0], runs[1]
        assert ab is not None and ba is not None
        for d, (body, o) in enumerate(zip(bodies[2:], runs[2:], strict=True)):
            if body is None or o is None or d in shared:
                continue
            text = f"{isa.text(body[0][0] if d == 0 else body[0])} ; {d}: {isa.text(body[0][1] if d == 0 else body[-1])}, {off} bytes apart"
            late = ((o != ab) & KEEP).any(1)
            if d >= safe:
                result.append((f"{row}: in order from {safe}", PER_CORE, int(late.sum()), [text] if late.any() else []))
            elif d == safe - 1:
                result.append((f"below: {row}", PER_CORE, int(late.sum()), []))
            if stage(a) == "vst.srs" and is_store(a) and stage(b).startswith("st,") and is_store(b) and not is_part(b) and not off and d == 1:
                older = ((o != ba) & KEEP).any(1)
                result.append(("a plain store one cycle after a vst.srs to its address is written first: the data of the vst.srs stay", PER_CORE,
                               int(older.sum()), [text] if older.any() else []))
    return result


@part
def program_order(r: Report) -> None:
    """Two accesses of one address happen in program order from a distance that the first one's kind sets; one cycle below it they meet in one memory
    cycle.

    Every pair of a load or store with a store, and of a store with a load, at 0 to 9 cycles and several offsets: from the documented distance on, the
    result is that of the two far apart; one cycle below, some test is not; and every test is what the cycle-level simulator says."""
    cells = [(a, b, off) for a, b in itertools.product(ACCESSES, repeat=2) if is_store(a) or is_store(b) for off in offsets(a, b)]
    if r.quick:
        cells = [cells[i] for i in r.rng("cells").choice(len(cells), len(cells) // 8, replace=False)]
    total = _count(r, spread(_ordered, [(cells[i:i + 16], r.seed) for i in range(0, len(cells), 16)]))
    for label, (n, bad, _) in total.items():
        if label.startswith("below: "):
            r.note(f"{label}: {bad} of {n} tests out of order")
            r.equal(f"{label.removeprefix('below: ')}: one cycle below that distance, some test is out of order", bad > 0, True)


# --- stores that meet in the store pipeline ------------------------------------------------------------------------------

STORES = [n for n, d in isa.INS.items() if d["slot"] == "st" and "mayStore" in d["flags"] and "_TM_" not in n and "[sp" not in d["asm"]]
# the positions of the store FIFO, the counts at their limits among them
COUNTS = np.array([0, *range(-8, 0), -13, -16, -31, -32, -33, *range(-68, -58), -72, -90, -127, -128, -129, -190, -192, -200, -255, -256, -257,
                   *range(1, 6), 60, 64, 65, 128, 192, 200, 255])
W = window(np.arange(PER_CORE)).astype(np.int64)


def fifo(name: str) -> bool:
    return "PUSH" in name or "FLUSH" in name


def plain(name: str, pointer: str, rng: np.random.Generator) -> Case:
    """A case whose only address is ``pointer`` (offsets 0: the pointer says where the store goes); pushes and flushes use p2."""
    for _ in range(50):
        ops = isa.random_ops(name, rng) | {"ptr": "p2" if fifo(name) else pointer}
        if "_idx_imm" in name:
            ops["imm"] = 0
        if str(ops.get("src")) in ("p2", "p3", "p4", "p5", "p6", "r5", "r6", "r26") or any(str(v) in ("p4", "p6") for k, v in ops.items() if k != "ptr"):
            continue
        try:
            return Case(name, ops, rng)
        except (ValueError, AssertionError):
            continue
    raise ValueError(name)


def memory_state(cases: list[Case], rng: np.random.Generator) -> np.ndarray:
    """Pointers in the middle of the window, modifiers of a few lines, the positions of the FIFOs those of a running stream or 0."""
    s = fuzz(blank(PER_CORE), rng)
    for i in range(8):
        low = int(rng.choice([0, 0, 0, 4, 16, 32])) * int(rng.integers(0, 2)) + int(rng.integers(0, 64)) * int(rng.random() < 0.15)
        put(s, f"p{i}", W + 64 * int(rng.integers(3, 9)) + low)
        for c in ("m", "dj", "dn", "dc"):
            v = 64 * int(rng.integers(0, 4) if c in ("dn", "dc") else rng.integers(-2, 3))
            put(s, f"{c}{i}", v & 0xFFFFFFFF)
    for reg, low, high in (("r24", -64, 192), ("r25", -64, 192), ("r26", -128, 1)):
        put(s, reg, (rng.integers(low, high, PER_CORE) * (rng.random(PER_CORE) < 0.7)).astype(np.int32).view(np.uint32))
    for c in cases:
        if c.name.startswith("VLDB_4x"):
            reg = str(c.ops["src"])
            lanes = W[:, None] + 64 * rng.integers(0, 12, (PER_CORE, 16)) + 4 * rng.integers(0, 16, (PER_CORE, 16)) * int(rng.integers(0, 2))
            put(s, reg, lanes.astype(np.uint32)[:, :nbytes(reg) // 4])
    return s


def aim(s: np.ndarray, c: Case, lo: int, rng: np.random.Generator) -> None:
    """Points the store at a random byte of the 64 from ``lo`` of the window."""
    a = W + lo + rng.integers(0, 64, PER_CORE)
    p = str(c.ops["ptr"])
    if fifo(c.name):
        count = COUNTS[rng.integers(0, len(COUNTS), PER_CORE)]
        put(s, "r26", (count & 0xFFFFFFFF).astype(np.uint32))
        a = a - count
    if "dj" in c.ops:
        o = rng.integers(-300, 300, PER_CORE)
        put(s, str(c.ops["dj"]), (o & 0xFFFFFFFF).astype(np.uint32))
        a = a - o
    put(s, p, (a & 0xFFFFF).astype(np.uint32))


def part_word(size: int, pointer: str, src: str) -> I:
    return I(f"ST_s{size}_idx_imm", ptr=pointer, imm=0, src=src)


def bundles(at: dict[int, list[I]]) -> list:
    """Cycle -> its instructions."""
    return [at.get(k, 1) for k in range(max(at) + 1)]


def _pair_jobs(item: tuple[str, int], rng: np.random.Generator) -> list[Job]:
    name, d = item
    c = plain(name, "p5", rng)
    s = memory_state([c], rng)
    aim(s, c, 448, rng)
    put(s, "p4", W + 256 + rng.integers(0, 64, PER_CORE))
    return [Job(bundles({0: [part_word(8 << d % 2, "p4", "r5")], d: [c.ins]}), s, "a byte or halfword store, then a store of the st slot")]


def _triple_jobs(item: tuple[int, int, str], rng: np.random.Generator) -> list[Job]:
    d1, d2, name = item
    c = plain(name, "p3", rng)
    s = memory_state([c], rng)
    aim(s, c, 512, rng)
    put(s, "p4", W + 128 + rng.integers(0, 64, PER_CORE))
    put(s, "p6", W + 320 + rng.integers(0, 64, PER_CORE))
    at: dict[int, list[I]] = {0: [part_word(8 << d2 % 2, "p4", "r5")]}
    at.setdefault(d1, []).append(part_word(8 << d1 % 2, "p6", "r6"))
    at.setdefault(d2, []).append(c.ins)
    return [Job(bundles(at), s, "two byte or halfword stores 1 to 4 cycles apart, and a store of the st slot")]


def _meet_jobs(item: tuple[str, str], rng: np.random.Generator) -> list[Job]:
    a, b = item
    ca, cb = plain(a, "p3", rng), plain(b, "p5", rng)
    used = lambda c: {str(v) for k, v in c.ops.items() if k != "src"}
    if used(ca) & used(cb):
        return []
    s = memory_state([ca, cb], rng)
    aim(s, ca, 256, rng)
    aim(s, cb, 576, rng)
    return [Job(bundles({0: [ca.ins], store_time(a) - store_time(b): [cb.ins]}), s, "two stores of the st slot in one write cycle")]


def _crowd_jobs(item: tuple[tuple[int, ...], int], rng: np.random.Generator) -> list[Job]:
    times, _ = item
    by = {k: [n for n in STORES if store_time(n) == k] for k in times}
    cs = [plain(str(rng.choice(by[k])), p, rng) for k, p in zip(times, ("p3", "p5", "p1", "p7"), strict=False)]
    used = [{str(v) for k, v in c.ops.items() if k != "src"} for c in cs]
    if any(x & y and not (fifo(cs[i].name) and fifo(cs[j].name)) for i, x in enumerate(used) for j, y in enumerate(used[:i])):
        return []
    s = memory_state(cs, rng)
    for i, c in enumerate(cs):
        if not (fifo(c.name) and any(fifo(x.name) for x in cs[:i])):  # (the second one goes on from the first one's position)
            aim(s, c, 448 if fifo(c.name) else (0, 128, 640, 768)[i], rng)
    return [Job(bundles({times[0] - k: [c.ins] for k, c in zip(times, cs, strict=True)}), s, "three or four stores of the st slot in one write cycle")]


def _count(r: Report, results: Iterable[Result], skip: str = "below: ") -> dict[str, list]:
    """Adds up by label, counts all but those that begin with ``skip``; returns the sums."""
    total: dict[str, list] = {}
    for result in results:
        for label, n, bad, texts in result:
            t = total.setdefault(label, [0, 0, []])
            t[0] += n
            t[1] += bad
            t[2] += texts
    for label, (n, bad, texts) in total.items():
        if not label.startswith(skip):
            r.count(label, n, bad, texts)
    return total


def _meeting(rng: np.random.Generator, share: float) -> Iterator[tuple[str, str]]:
    """Late stores against faster ones: a share of all pairs, more of those whose late one is a push or flush."""
    for a in STORES:
        for b in STORES:
            if store_time(a) > max(5, store_time(b)) and not (fifo(a) and fifo(b)) and rng.random() <= share * (0.5 if fifo(a) else 0.15):
                yield a, b


@part
def part_word_and_st_slot(r: Report) -> None:
    """A byte or halfword store and a store of the st slot destroy one another where they write in one cycle or meet in the late address stage.

    st.s8 or st.s16, then every store of the st slot 1 to 12 cycles later, at any byte address, against the cycle-level simulator."""
    items = list(itertools.product(STORES, range(1, 13)))
    sweep(r, _pair_jobs, items[::r.pick(1, 8)], group=64)


@part
def two_part_words_and_one(r: Report) -> None:
    """Two byte or halfword stores 1 to 3 cycles apart share the address register, and a store of the st slot beside them meets either of them.

    Two of them 1 to 4 cycles apart and every kind of store of the st slot 0 to 11 cycles after the first, against the cycle-level simulator."""
    kinds = [n for n in STORES if n.endswith(("_idx_imm", "_normal_flush")) or n.startswith("VST_PUSH")]
    items = [(d1, d2, n) for d1 in range(1, 5) for d2 in range(12) for n in kinds]
    sweep(r, _triple_jobs, items[::r.pick(1, 8)], group=64)


@part
def stores_in_one_write_cycle(r: Report) -> None:
    """Of the stores of the st slot that write in one cycle the one issued last is stored, a 64-byte one as 32 bytes beside a lost narrower one.

    Every kind of late store against faster ones, and three or four in one cycle, pointers at every byte offset and FIFO positions at their limits,
    against the cycle-level simulator."""
    pairs = list(_meeting(r.rng("meet"), r.pick(1.0, 0.15)))
    sweep(r, _meet_jobs, pairs, group=64)
    crowd = [(times, k) for times in ((8, 7, 6), (8, 7, 5), (8, 6, 5), (7, 6, 5), (8, 7, 6, 5)) for k in range(r.pick(200, 24))]
    sweep(r, _crowd_jobs, crowd, group=64)
