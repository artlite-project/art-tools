"""A core's four data memories (its own and those of the south, west and north neighbour tiles), and two cores on one bank."""

from __future__ import annotations

import itertools

import numpy as np

from ... import isa
from ...isa import I
from ...npu.rig import CORES, DM, Rig
from ..code import COUNTER, END, WAYS, assemble, movx, neighbour
from ..report import Report, part
from .events import counting, counts

IDLE = assemble([1, *END])
BUNDLES = 256  # accesses of a straight measurement
# who uses the memory of one tile: the place of the core relative to it, the window in which it sees the memory
PARTIES = {"own": (0, 0, "own"), "south": (0, 1, "south"), "north": (0, -1, "north"), "west": (1, 0, "west")}
PASS, PASSES = 120, 64  # accesses of a pass of the loop, passes


def pairs(way: str) -> list[tuple[int, int]]:
    """Disjoint (core, its neighbour in that direction)."""
    out, busy = [], set()
    for k in range(len(CORES)):
        n = neighbour(k, way)
        if n is not None and not {k, n} & busy:
            out.append((k, n))
            busy |= {k, n}
    return out


def only(programs: dict[int, bytes]) -> list[bytes]:
    return [programs.get(k, IDLE) for k in range(len(CORES))]


@part
def windows(r: Report) -> None:
    """A core reaches the south neighbour's data memory at 0x40000, the west one's at 0x50000, the north one's at 0x60000 and its own at 0x70000; a load
    returns its data as soon from a neighbour's memory as from the own one, and costs no stall."""
    rng = r.rng()
    reads = r.pick(16, 4)
    delays = (6, 7, 8)  # cycles from the load to the instruction that takes its result
    words = rng.integers(1, 1 << 32, (len(CORES), 0x2000), np.uint64).astype(np.uint32)  # in every core's regions 1 and 2
    with Rig() as rig:
        for way, (base, _, _) in WAYS.items():
            use = [(k, k) for k in range(len(CORES))] if way == "own" else pairs(way)
            programs, at = {}, {}
            for k, _ in use:
                code: list = [movx("p7", DM)]
                at[k] = rng.integers(0, 0x2000, (reads, len(delays)))
                for i, j in itertools.product(range(reads), range(len(delays))):
                    d = delays[j]
                    code += [movx("p0", base + 0x4000 + 4 * int(at[k][i, j])), movx("r4", 0), 8, I(COUNTER, dst="l0"), I("LDA_dms_lda_idx_imm", dst="r4", ptr="p0", imm=0),
                             d - 1, I("MOV_alu_mv_mv_mv_scl", dst="r5", src="r4"), 20 - d, I(COUNTER, dst="l1"), 2, I("SUB", d0="r2", s0="r2", s1="r0"), 1,
                             I("ST_dms_sts_pstm_nrm_imm", ptr="p7", src="r5", imm=4), I("ST_dms_sts_pstm_nrm_imm", ptr="p7", src="r2", imm=4), 8]
                programs[k] = assemble([*code, *END])
            out = rig.run(only(programs), words.view(np.uint8), data_at=0x4000, out_len=8 * reads * len(delays), cycles=1 << 14).view(np.uint32)
            got = np.array([out[k] for k, _ in use]).reshape(len(use), reads, len(delays), 2)
            owned = np.array([words[n][at[k]] for k, n in use])
            r.arrays(f"{way}: the value 6, 7 and 8 cycles after the load (0: not there yet)", got[..., 0], np.where(np.array(delays) >= 7, owned, 0),
                     lambda i, use=use: f"core {use[i][0]} {CORES[use[i][0]]}")
            # the reads of the counter are 22 bundles apart, so any more is a stall
            r.arrays(f"{way}: cycles of a load", got[..., 1], np.full(got[..., 1].shape, 22), lambda i, use=use: f"core {use[i][0]} {CORES[use[i][0]]}")
        for way, (base, _, _) in WAYS.items():
            use = [(k, k) for k in range(len(CORES))] if way == "own" else pairs(way)
            values = rng.integers(1, 1 << 31, len(CORES))
            programs = {k: assemble([movx("p0", base + 0xC000 + 4 * k), movx("r4", int(values[k])), 4, I("ST_dms_sts_idx_imm", src="r4", ptr="p0", imm=0), *END])
                        for k, _ in use}
            zero = np.zeros((len(CORES), 4 * len(CORES)), np.uint8)
            out = rig.run(only(programs), zero, data_at=0xC000, out_at=0xC000, out_len=4 * len(CORES), cycles=1 << 11).view(np.uint32)
            want = np.zeros((len(CORES), len(CORES)), np.uint32)
            for k, n in use:
                want[n, k] = values[k]
            r.arrays(f"{way}: every core's memory after the stores through this window", out, want, lambda i: f"the memory of core {i} {CORES[i]}")


def run_loads(rig: Rig, programs: dict[int, bytes], cycles: int = 1 << 12) -> np.ndarray:
    """The word that each core's program leaves at the start of its memory: its stall cycles."""
    return rig.run(only(programs), np.zeros((len(CORES), 16), np.uint8), out_len=16, cycles=cycles).view(np.int32)[:, 0]


def timed(body: list, pointers: dict[str, int], bundles: int) -> bytes:
    """``bundles`` times ``body`` between two reads of the counter; the word at the start of the data memory gets the stall cycles."""
    head = [movx(p, a) for p, a in pointers.items()]
    return assemble([movx("p7", DM), *head, 8, I(COUNTER, dst="l0"), *[body] * bundles, 12, I(COUNTER, dst="l1"), 2, I("SUB", d0="r2", s0="r2", s1="r0"),
                     I("MOVXM", dst="r3", i=bundles + 13), 2, I("SUB", d0="r2", s0="r2", s1="r3"), 2, I("ST_dms_sts_idx_imm", src="r2", ptr="p7", imm=0), *END])


@part
def ports(r: Report) -> None:
    """A core has one port into each neighbour's memory: two loads into one neighbour's memory in a bundle cost a stall cycle, also when they use different
    16 KB regions or different banks. A load from a neighbour's memory beside one from the own memory, or beside one from another neighbour's, costs none."""
    n = r.pick(BUNDLES, 64)
    lda = lambda d, p: I("VLDA_dmx_lda_x_idx_imm", dst=d, ptr=p, imm=0)
    ldb = lambda d, p: I("VLDB_dmx_ldb_x_idx_imm", dst=d, ptr=p, imm=0)
    a32, b32 = I("VLDA_dmw_lda_w_idx_imm", dst="wl4", ptr="p0", imm=0), I("VLDB_dmw_ldb_idx_imm", dst="wl5", ptr="p1", imm=0)
    both = [lda("x4", "p0"), ldb("x5", "p1")]
    with Rig() as rig:
        for way in ("south", "west", "north"):
            base = WAYS[way][0]
            cases = {"two loads of 64 bytes into its memory, in two regions": (both, {"p0": base + 0x4000, "p1": base + 0xC000}, n),
                     "two loads of 32 bytes into two banks of one region": ([a32, b32], {"p0": base + 0x4000, "p1": base + 0x4020}, n),
                     "one load into its memory, one from the own memory": (both, {"p0": base + 0x4000, "p1": DM + 0xC000}, 0),
                     "one load into its memory": ([lda("x4", "p0")], {"p0": base + 0x4000}, 0)}
            for what, (body, pointers, stalls) in cases.items():
                use = pairs(way)
                got = run_loads(rig, {k: timed(body, pointers, n) for k, _ in use})
                r.arrays(f"{way}, {what}: stall cycles of {n} bundles", np.array([got[k] for k, _ in use]), np.full(len(use), stalls), lambda i, use=use: f"core {use[i][0]}")
        others = [(a, b) for a, b in (("south", "north"), ("south", "west"), ("north", "west"))]
        for a, b in others:
            use = [k for k in range(len(CORES)) if neighbour(k, a) is not None and neighbour(k, b) is not None]
            pick = [k for k in use if CORES[k][1] in (3, 4)][::4] or use[:1]  # (far enough apart that no two share a memory)
            got = run_loads(rig, {k: timed(both, {"p0": WAYS[a][0] + 0x4000, "p1": WAYS[b][0] + 0xC000}, n) for k in pick})
            r.arrays(f"one load into the {a} neighbour's memory, one into the {b} one's: stall cycles", got[pick], np.zeros(len(pick), np.int32), lambda i, p=pick: f"core {p[i]}")
        own = run_loads(rig, {k: timed(both, {"p0": DM + 0x4000, "p1": DM + 0xC000}, n) for k in range(len(CORES))})
        r.arrays(f"two loads from two regions of the own memory: stall cycles of {n} bundles", own, np.zeros(len(CORES), np.int32), lambda i: f"core {i}")


@part
def load_beside_store(r: Report) -> None:
    """A load and a store of one bundle into the same neighbour's memory cost a stall cycle only if they use one bank, as in the own memory: the store does not need
    the port of the loads."""
    n = r.pick(BUNDLES, 64)
    wide = [I("VLDA_dmx_lda_x_idx_imm", dst="x4", ptr="p0", imm=0), I("VST_dmx_sts_x_idx_imm", src="x0", ptr="p1", imm=0)]
    narrow = [I("VLDA_dmw_lda_w_idx_imm", dst="wl4", ptr="p0", imm=0), I("VST_dmw_sts_w_idx_imm", src="wl0", ptr="p1", imm=0)]
    three = [*wide, I("VLDB_dmx_ldb_x_idx_imm", dst="x5", ptr="p2", imm=0)]
    with Rig() as rig:
        for way, (base, _, _) in WAYS.items():
            use = [(k, k) for k in range(len(CORES))] if way == "own" else pairs(way)
            cases = {"64 bytes each, in two regions": (wide, (0x4000, 0xC000), 0), "64 bytes each, in one region": (wide, (0x4000, 0x4040), n),
                     "32 bytes each, in the two banks of a region": (narrow, (0x4000, 0x4020), 0), "32 bytes each, in one bank": (narrow, (0x4000, 0x4040), n),
                     "two loads and a store in three regions": (three, (0x4000, 0xC000, 0x8000), 0 if way == "own" else n)}
            for what, (body, offsets, stalls) in cases.items():
                got = run_loads(rig, {k: timed(body, {f"p{i}": base + a for i, a in enumerate(offsets)}, n) for k, _ in use})
                r.arrays(f"{way}, a load and a store, {what}: stall cycles of {n} bundles", np.array([got[k] for k, _ in use]), np.full(len(use), stalls),
                         lambda i, use=use: f"core {use[i][0]}")


FILL = {"ptr_out": "p0", "fifo_reg_out": "lf0", "pos_out": "r24", "ptr": "p0", "fifo_reg": "lf0", "pos": "r24"}


@part
def fifo_addresses(r: Report) -> None:
    """The loads and stores of the FIFOs use bits 17:0 of their pointer as all others do: outside of 0x40000..0x7FFFF they work on the memory that these name, and
    each access raises event 60."""
    start, line, words = 0x28, 0x4000, 124  # a stream that begins inside of a line
    data = r.rng().integers(1, 256, (len(CORES), 0x5000), np.uint8)
    data[:, :line] = 0
    vst = lambda src, imm: I("VST_dmx_sts_x_idx_imm", src=src, ptr="p7", imm=imm)
    load = lambda dst, imm: I("VLDA_dmx_lda_x_idx_imm", dst=dst, ptr="p3", imm=imm)
    with Rig() as rig:
        for top, (way, (base, _, _)) in itertools.product((1, 0, 2, 3), WAYS.items()):  # (bits 19:18 of the address)
            use = [(k, k if way == "own" else n) for k in range(len(CORES)) if (n := neighbour(k, way) if way != "own" else k) is not None]
            at = top << 18 | base & 0x30000
            codes = {f"v{slot.lower()}.fill and .pop": assemble([movx("p7", DM), movx("p0", at + line + start), movx("r24", 0), 8, I(f"V{slot}_FILL_512", **FILL),
                                                               *[I(f"V{slot}_POP_512_normal_pop", dst=x, **FILL) for x in ("x1", "x2")], 10, vst("x1", 0), vst("x2", 64),
                                                               *END]) for slot in ("LDA", "LDB")}
            codes["vst.push and .flush"] = assemble([movx("p3", DM + line), movx("p2", at + start), movx("r26", 0), 8, load("x1", 0), load("x2", 64), 10,
                                                     *[I("VST_PUSH_512", src=x) for x in ("x1", "x2")], I("VST_FLUSH_512_normal_flush"), *END])
            for what, code in codes.items():
                out = rig.run(only({k: code for k, _ in use}), data, out_len=0x100, cycles=1 << 12, setup=counting([("DM_ADDRESS_OUT_OF_RANGE", "load", "store", "event 0")] * 32))
                times = counts(rig)[[k for k, _ in use], 0]
                loads = what[1] == "l"
                got = np.stack([out[k, :words] if loads else out[n, start:start + words] for k, n in use])
                want = np.stack([data[n, line + start:line + start + words] if loads else data[k, line:line + words] for k, n in use])
                r.arrays(f"{what} from {at:#x} on ({way}): the bytes of the stream", got, want, lambda i, use=use: f"core {use[i][0]}")
                r.arrays(f"{what} from {at:#x} on ({way}): events 60 of its three accesses", times, np.full(len(use), 0 if top == 1 else 3), lambda i, use=use: f"core {use[i][0]}")


@part
def regions(r: Report) -> None:
    """Two cores that use different 16 KB regions of one data memory do not disturb each other; in one region they take turns."""
    with Rig() as rig:
        for way in ("south", "west", "north"):
            use = pairs(way)
            for theirs in (2, 1):  # the region of the memory's own core; the other one reads region 1
                programs = {}
                for x, y in use:
                    programs[x], programs[y] = hammer(way, 1, wide=True), hammer("own", theirs, wide=True)
                out = meet(rig, programs)
                times = np.array([[out[k, 32] - out[k, 24] for k in pair] for pair in use])
                want = np.full_like(times, 8 * PASS * (1 if theirs == 2 else 2))
                r.arrays(f"cycles of {8 * PASS} loads of each, one core at its {way} neighbour's region 1 and that core at its own region {theirs}", times, want,
                         lambda i, use=use: f"cores {use[i]}")


def hammer(way: str, region: int, *, wide: bool = False) -> bytes:
    """``PASSES`` passes of ``PASS`` loads of 32 bytes (one bank; wide: 64 bytes, both of a region) through a window; each pass reads the cycle counter and
    stores what it read."""
    load = I("VLDA_dmx_lda_x_idx_imm", dst="x4", ptr="p0", imm=0) if wide else I("VLDA_dmw_lda_w_idx_imm", dst="wl4", ptr="p0", imm=0)
    body: list = [[load] for _ in range(PASS)]
    body[0].append(I(COUNTER, dst="l0"))
    body[4].append(I("ST_dms_sts_pstm_nrm_imm", ptr="p7", src="r0", imm=4))
    body[PASS - 6].append(I("JNZD", d0="r24", s0="r24", a="p6"))

    def head(at: int) -> bytes:
        return assemble([movx("p0", WAYS[way][0] + 0x4000 * region), movx("p7", DM), movx("r24", PASSES - 1), movx("p6", at), 8])

    code = head(len(head(0))) + isa.program([*body, *END], pad=False)
    return code + bytes(-len(code) % 16)


def meet(rig: Rig, programs: dict[int, bytes]) -> np.ndarray:
    """The cycle counter in each of a core's passes of ``hammer``: int64 [32, PASSES]."""
    return rig.run(only(programs), np.zeros((len(CORES), 4 * PASSES), np.uint8), out_len=4 * PASSES, cycles=1 << 15).view(np.uint32).astype(np.int64)


@part
def turns(r: Report) -> None:
    """Two cores that use one bank in every cycle take turns and each gets half the cycles, except the pair that sees that memory as its south and as its north
    neighbour's: the first of these two gets two of three cycles, the second one."""
    with Rig() as rig:
        for a, b in itertools.combinations(PARTIES, 2):
            groups, busy = [], set()
            for c, row in CORES:
                cells = [(c + PARTIES[p][0], row + PARTIES[p][1]) for p in (a, b)]
                if all(x in CORES for x in cells) and (c, row) not in busy and not busy & set(cells):
                    busy |= {(c, row), *cells}
                    groups.append([CORES.index(x) for x in cells])
            out = meet(rig, {k: hammer(PARTIES[p][2], 1) for g in groups for k, p in zip(g, (a, b), strict=True)})
            sides = {a, b} == {"south", "north"}
            # the passes whose time is taken: the slower core of the unfair pair looks earlier, while the faster one still runs
            last = [24 if sides and p == "north" else 32 for p in (a, b)]
            times = np.array([[out[k, z] - out[k, z - 8] for k, z in zip(g, last, strict=True)] for g in groups])
            want = np.array([8 * PASS * 3 // 2 if sides and p == "south" else 8 * PASS * 3 if sides else 8 * PASS * 2 for p in (a, b)])
            r.arrays(f"cycles of {8 * PASS} loads of each, {a} and {b} core at one bank", times, np.broadcast_to(want, times.shape), lambda i, g=groups: f"cores {g[i]}")
