"""The simulator against its recorded results, which were the NPU's (``recorded.py``)."""

import json

import numpy as np
import pytest
from recorded import DATA, bundles, digest, instruction, instructions

from arttools.checks.report import describe_state
from arttools.checks.sweep import simulate_code
from arttools.sim import tile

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
