"""A core that waits for a word while its accesses meet in a memory bank: numbers that the NPU (Strix Halo) gave (``art-tools check link_timing``)."""

import numpy as np
import pytest

from arttools import isa
from arttools.checks.code import END, movx
from arttools.checks.core.link_timing import BODY, ON_THE_WAY, PLACE, SETUP, issue_cycles, laid, looped, read
from arttools.checks.core.streams import write_last
from arttools.isa import I
from arttools.isa.state import DM

# (cycles that the read waits, cycles of the conflict) -> {the bundle of the conflict, counted from the read: cycles that the program loses}
LOST = {(1, 2): {-3: 2, -1: 2, 1: 2, 2: 2, 3: 3, 4: 3, 8: 3}, (3, 1): {-3: 3, 0: 3, 1: 3, 2: 3, 3: 3, 4: 3, 5: 4, 6: 4, 8: 4},
        (4, 2): {-3: 4, -1: 4, 1: 4, 2: 4, 3: 4, 4: 4, 5: 5, 6: 6, 8: 6}}


@pytest.mark.parametrize(("wait", "cycles"), LOST)
def test_a_conflict_during_a_wait(wait: int, cycles: int) -> None:
    expected = LOST[wait, cycles]
    assert {d: issue_cycles((wait, ((d, cycles),), ())) - BODY for d in expected} == expected


@pytest.mark.parametrize(("behind", "arrives"), [(3, True), (4, False), (5, False)])
def test_a_byte_store_and_a_push_around_a_wait(behind: int, arrives: bool) -> None:
    """4 bundles apart they meet in the late address stage, 5 apart in the write cycle, wherever the core waits between them."""
    byte = I("ST_s8_idx_imm", src="r1", ptr="p5", imm=0)
    for at in range(1, 13):  # (behind the read, which waits before the sixth bundle)
        stores = laid((0, read("r9")), (at, byte), (at + behind, ON_THE_WAY["vst.push"]))
        memory = looped(isa.program([*SETUP, movx("p5", DM + PLACE + 0x40), 8, write_last("r1"), *stores, 20, *END])).view(np.uint8)
        assert (memory[PLACE + 0x40] == 3) == arrives, at
