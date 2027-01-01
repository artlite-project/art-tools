"""Instructions that meet in one port or unit, in the cycle-level simulator, where each part of what they share has a rule of its own. The NPU (Strix Halo) gives the same:
``art-tools check tile_access:late_stores address_unit collisions link_timing``."""

from __future__ import annotations

import numpy as np
import pytest

from arttools import isa
from arttools.checks.code import END, movx
from arttools.checks.core.link_timing import BODY, HELD, LESS, NEVER_THERE, ONE, PLACE, SETUP, Test, issue_cycles, laid, looped
from arttools.checks.core.streams import ENABLE, HEAD, at, mv, program, read, read_nb, receive, send, store, write_last, write_nb
from arttools.checks.fuzz import fuzz
from arttools.checks.sweep import simulate_code
from arttools.isa import I
from arttools.isa.state import DM, PER_CORE, blank, get, put, window
from arttools.sim import linked
from arttools.sim.moves import core_id
from arttools.sim.pipeline import Core
from arttools.sim.tile import Tile

COUNTER_0 = 0x31520  # Performance_Counter0: a register for st.tm
N = np.arange(PER_CORE)


def states() -> tuple[np.ndarray, np.ndarray]:
    """16 random states and the places of their blocks."""
    return fuzz(blank(PER_CORE), np.random.default_rng(1)), window(N).astype(np.int64)


def after(body: list, s: np.ndarray) -> np.ndarray:
    return simulate_code(isa.program(body, pad=False), s)


@pytest.mark.parametrize(("other", "place", "value"), [
    (I("ST_TM_idx_imm", src="r2", ptr="p3", imm=0), COUNTER_0 & 0xFFFF, 0x00000022),  # the address and the word of the st.tm, which are on the lines that an st uses
    (I("VMOV_st_mv_mcd_x", src="x0"), PLACE, 0x44556611),  # a vector has another path than the word of an st.s8
])
def test_a_byte_store_beside(other: I, place: int, value: int) -> None:
    """6 bundles behind an st.s8 the instruction leaves the st slot in the cycle in which the byte store writes."""
    old = 0x44556677  # (the word that the byte store reads at its own address)
    program = [I("MOVXM", dst="r4", i=old), movx("p4", DM + PLACE), 2, I("ST_dms_sts_idx_imm", src="r4", ptr="p4", imm=0), 9, movx("r1", 0x11), movx("r2", 0x22),
               movx("r15", 0), 1, mv("crMCDEn", "r15"), I("MOVXM", dst="p3", i=0x80000 + COUNTER_0), 2,
               *laid((0, I("ST_s8_idx_imm", src="r1", ptr="p4", imm=0)), (6, other)), 20, *END]
    memory = looped(isa.program(program))
    assert memory[place // 4] == value
    assert memory[PLACE // 4] == (value if place == PLACE else old)


def test_a_move_of_sp_beside_a_store_of_m() -> None:
    """Both get what the one read bus of the address registers carries, the OR."""
    s, w = states()
    put(s, "p0", (w + 256).astype(np.uint32))
    put(s, "m2", np.full(PER_CORE, 0x2A, np.uint32))
    o = after([mv("r22", "sp"), 1, [I("MOV_alu_mv_mv_mv_scl", dst="r21", src="sp"), I("ST_dms_sts_idx_imm", src="m2", ptr="p0", imm=0)], 8], s)
    own = get(o, "r22", np.uint32)
    assert (get(o, "r21", np.uint32) == own | 0x2A).all()
    assert (o[:, 256:260].copy().view(np.uint32)[:, 0] == own | 0x2A).all()


def test_a_register_jump_beside_a_store_of_p() -> None:
    """One register of a file is on the bus, the jump's: the store writes it."""
    s, w = states()
    put(s, "p0", (w + 256).astype(np.uint32))
    lead = [I("MOVXM", dst="p1", i=0x40), I("MOVXM", dst="p2", i=0x12345), 2]
    at = len(isa.program([*lead, [I("J_alumv_or", a="p1"), I("ST_dms_sts_idx_imm", src="p2", ptr="p0", imm=0)]], pad=False))
    assert at < 0x40
    o = after([*lead, [I("J_alumv_or", a="p1"), I("ST_dms_sts_idx_imm", src="p2", ptr="p0", imm=0)], (0x40 - at) // 2 + 8], s)
    assert (o[:, 256:260].copy().view(np.uint32)[:, 0] == 0x40).all()


@pytest.mark.parametrize("core", [0, 5])
def test_core_id(core: int) -> None:
    """A mov of CORE_ID on the pipeline gives the core's column and row."""
    c = Core(isa.program([mv("r1", "CORE_ID"), 2, *END]), np.zeros((1, 0x10000), np.uint8))
    c.place = np.array([PER_CORE * core])
    tile = Core(c.program, c.dm, model=Tile(core // 4, 2 + core % 4))
    for x in (c, tile):
        for _ in range(4):
            x.step()
        assert get(x.s, "r1", np.uint32)[0] == core_id(c.place)[0] == (core // 4 << 16 | 2 + core % 4)


@pytest.mark.parametrize("low", [0, 20])
def test_a_stream_starts_at_the_place_of_its_own_pointer(low: int) -> None:
    """Beside a paddxm a fill reads the line of p | sp, and drops the bytes below p & 63, not those below (p | sp) & 63."""
    s, w = states()
    put(s, "p0", (w + 256 + 12).astype(np.uint32))
    put(s, "r24", np.zeros(PER_CORE, np.uint32))
    put(s, "r21", (w + 512 + low).astype(np.uint32))
    fill = I("VLDA_FILL_512", **isa.random_ops("VLDA_FILL_512", np.random.default_rng(0)) | {"ptr": "p0", "fifo_reg": "lf0", "pos": "r24"})
    o = after([mv("r22", "sp"), 1, mv("sp", "r21"), 3, [fill, I("PADDXM_pstm_sp_imm", imm=64)], 8, mv("sp", "r22")], s)
    line = np.stack([s[i, (w[i] + 256 + 12 | w[i] + 512 + low) - w[i] & ~63:][:64] for i in N])
    assert (get(o, "r24", np.uint32) == 64 - 12).all()
    assert (get(o, "lf0", np.uint8)[:, :52] == line[:, 12:]).all()


@pytest.mark.parametrize("header", [I("MOV_PH_tlast", id="r2", pcktType=1), I("MOV_CPH_tlast", addr="m1", nw=0, op=0, id="r2"), write_last("r2")])
def test_a_byte_store_and_a_header(header: I) -> None:
    """The st slot has one read port for its r operand, whatever that is called."""
    stored = lambda d: looped(isa.program([*SETUP, movx("r1", 0x11), movx("r2", 0x22), movx("p4", DM + PLACE), 8,
                                           *laid((0, I("ST_s8_idx_imm", src="r1", ptr="p4", imm=0)), (d, header)), 20, *END])).view(np.uint8)[PLACE]
    assert [stored(d) for d in (5, 6, 7)] == [0x11, 0x22, 0x11]


@pytest.mark.parametrize(("reg", "ins", "last", "own"), [("srMS0", write_nb("r1"), 2, 1), ("srSS0", read_nb("r4"), 7, 3)])
def test_a_move_beats_the_status(reg: str, ins: I, last: int, own: int) -> None:
    """A mov of 0 into the status register of a link, 1 to 9 bundles behind the instruction: from the cycle of the status on, it stays."""
    left = [int(looped(isa.program([*SETUP, movx("p7", DM), movx("r7", 0), 8, write_last("r1"), 20, ins, *at(d, mv(reg, "r7")), 14, mv("r5", reg), 2, store("r5", "p7"), 20, *END]))[0])
            for d in range(1, 10)]
    assert left == [0 if d >= last else own for d in range(1, 10)]


def test_the_vector_bus_keeps_what_it_carried() -> None:
    s, w = states()
    put(s, "p3", (w + 256).astype(np.uint32))
    o = after([[I("VST_dmx_sts_fifohl_idx_imm", src="lfl0", ptr="p3", imm=0), I("VMOV_alu_mv_mv_x", dst="x6", src="sfl")], I("VMOV_alu_mv_mv_bus0", dst="x0"), 8], s)
    both = get(s, "lfl0", np.uint8) | get(s, "sfl", np.uint8)
    assert (get(o, "x6", np.uint8) == both).all()
    assert (get(o, "x0", np.uint8) == both).all()


ACQ, REL = "ACQ_mLockId_imm", "REL_mLockId_imm"
REFUSED = ((0, I(ACQ, id=48, s1=NEVER_THERE)), (2, I(REL, id=49, s1=ONE)))  # waits until the rel's change goes out for both
TESTS: dict[Test, int] = {
    (0, (), ((0, I(ACQ, id=48, s1=LESS)),)): 1,
    (3, (), ((2, I(ACQ, id=48, s1=LESS)),)): 3,  # the stall cycle of a free lock falls into the wait for the word
    (0, ((1, 2),), ((1, I(REL, id=48, s1=ONE)),)): 2,  # and into that of a conflict
    (0, (), REFUSED): 3, (2, (), REFUSED): 3, (4, (), REFUSED): 4,
    (0, ((1, 2),), REFUSED): 3, (0, ((4, 2),), REFUSED): 5, (4, ((4, 2),), REFUSED): 6,  # a conflict inside of the wait, at its end, and at the end of a longer one
}


@pytest.mark.parametrize("test", TESTS)
def test_one_hold(test: Test) -> None:
    """A read whose word is late, conflicts and lock instructions: the cycles that the core stands, where they overlap once."""
    assert issue_cycles(test, locks=HELD) - BODY == TESTS[test]


def two(lower: list, upper: list, limit: int = 4000) -> tuple[Core, list[int], int]:
    """(the lower core of a cascade, which cores wait for ever, the words left in the cascade)."""
    link, cores = linked.Cascade(), [Core(program(x), np.zeros((1, 1 << 16), np.uint8)) for x in (lower, upper)]
    for c, end in zip(cores, ("scd", "mcd"), strict=True):
        c.links = {**dict.fromkeys(("ms", "ss"), linked.Loopback()), end: link}
    return cores[0], linked.run(cores, limit=limit), len(link.words)


@pytest.mark.parametrize(("d", "left"), [(-2, 0), (-1, 0), (1, 1), (2, 1)])
def test_words_come_in_together(d: int, left: int) -> None:
    """A receive d bundles behind a stream read that waits for ever. At 1 both words are due before one bundle, and the cascade's stays in its link."""
    pair = [read("r9"), *at(d, receive())] if d > 0 else [receive(), *at(-d, read("r9"))]
    _, waits, words = two([*ENABLE, *pair, 20], [*ENABLE, send(), 20])
    assert (waits, words) == ([0], left)


@pytest.mark.parametrize(("d", "word"), [(2, 0x77), (1, 0x200)])
def test_a_read_that_does_not_block_looks_at_the_end_of_a_wait(d: int, word: int) -> None:
    """A mov.nb d bundles in front of a receive that waits; the stream word comes during the wait."""
    read_ = [write_last("r1"), 30, read("r8"), 20, mv("r9", "r7"), 2, write_last("r2"), read_nb("r9"), *at(d, receive()), 20, store("r9"), 8]
    core, waits, _ = two([*ENABLE, *HEAD, movx("r7", 0x77), 8, *read_], [*ENABLE, 1000, send(), 20])
    assert not waits
    got = int(core.dm[0, :4].copy().view(np.uint32)[0])
    assert got == (word if word == 0x200 else 0x100)  # (without a word it gives the last one again)
