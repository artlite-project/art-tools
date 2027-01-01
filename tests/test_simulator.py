"""The simulator against its recorded results, which were the NPU's (``recorded.py``)."""

import json

import numpy as np
import pytest
from recorded import DATA, bundles, digest, instruction, instructions

from arttools import isa
from arttools.checks.report import describe_state
from arttools.checks.sweep import simulate_code
from arttools.isa.state import get, put
from arttools.sim import tile
from arttools.sim.pipeline import Core

RECORDED = json.loads((DATA / "recorded.json").read_text())
STATES = np.load(DATA / "states.npz")
OTHER_NUMBERS = "this version of numpy draws other random numbers: the test's input is not the recorded one"


@pytest.mark.parametrize("name", instructions())
def test_instruction(name: str) -> None:
    cases, before, after = instruction(name)
    given, result = RECORDED["instructions"][name]
    assert digest(before, *(str(c.ins) for c in cases)) == given, OTHER_NUMBERS
    assert digest(after) == result


@pytest.mark.parametrize("page", RECORDED["pages"])
def test_state(page: str) -> None:
    """One instruction of each page, with the bytes it changes: says what is different."""
    name, k = RECORDED["pages"][page]
    cases, before, after = instruction(name)
    expected = before[0].copy()
    a, b = STATES["first"][k:k + 2]
    expected[STATES["at"][a:b]] = STATES["value"][a:b]
    assert (after[0] == expected).all(), describe_state(cases[0].ins, before[0], after[0], expected)


def test_all_instructions_are_recorded() -> None:
    assert list(RECORDED["instructions"]) == instructions()


@pytest.mark.parametrize("number", range(len(RECORDED["bundles"])))
def test_bundles(number: int) -> None:
    """Random bundles in the cycle-level simulator: early reads, results that meet, forwarding."""
    code, states = bundles(number)
    given, result = RECORDED["bundles"][number]
    assert digest(code, states) == given, OTHER_NUMBERS
    assert digest(simulate_code(code, states)) == result


def test_barrier() -> None:
    """Three cores of one barrier, the last one behind the falling edge: the figure of the documentation's ``tile/events.md``."""
    assert tile.barrier_wake({(0, 2): 101, (0, 3): 50, (1, 2): 60}) == {(0, 3): 111, (1, 2): 113, (0, 2): 116}
    assert tile.barrier_wake({(0, 2): 104, (0, 3): 100}) == {(0, 2): 110, (0, 3): 114}  # both see the falling edge
    assert tile.barrier_wake({(0, 2): 105, (0, 3): 100}) == {(0, 3): 115, (0, 2): 120}  # one cycle later: the first one sees the rising edge


def test_a_core_starts_out_of_its_reset() -> None:
    """Without a state of the caller the control registers hold what a reset leaves (``registers.json``): the two forms of a comparison differ in their sign, as
    compiled code expects."""
    signs = {"vaddSign0": 0, "vaddSign1": 1}
    code = isa.program([[isa.I(f"VMAX_LT_8_{sign}", d=f"x{2 + 2 * v}", cmp="l8", s1="x0", s2="x1")] for sign, v in signs.items()] + [4])
    core = Core(code, np.zeros((1, 1 << 16), np.uint8))
    assert {r: int(get(core.s, r)[0]) for r in (*signs, "srsSign1", "crFPMask", "crSCDEn", "crMCDEn", "crRnd", "crSat", "le")} == {
        **signs, "srsSign1": 1, "crFPMask": 0x1F, "crSCDEn": 1, "crMCDEn": 1, "crRnd": 0, "crSat": 0, "le": 0xFFFFF}
    put(core.s, "x0", np.full((1, 64), 0xFF, np.uint8))  # (255, or -1)
    put(core.s, "x1", np.full((1, 64), 1, np.uint8))
    core.run(until=len(code))
    assert (get(core.s, "x2") == 0xFF).all()
    assert (get(core.s, "x4") == 1).all()
