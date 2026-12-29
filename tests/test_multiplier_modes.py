"""The closed forms of the documentation's page of vmul (which products each lane adds, which bit negates them) give every entry of ``multiplier_modes.json``."""

from collections.abc import Callable

import pytest

from arttools.isa.data import load

Pairs = list[tuple[int, int]]
MODES = load("multiplier_modes")


def matrix(s: int, c: int) -> Callable[[int], Pairs]:
    """r x s x c, both operands and the result row-major."""
    return lambda k: [(s * (k // c) + i, c * i + k % c) for i in range(s)]


def matrix_t(s: int, c: int, used: int | None = None) -> Callable[[int], Pairs]:
    """r x s x c with the second operand column by column; used: how many of the c columns have products."""
    return lambda k: [(s * (k // c) + i, s * (k % c) + i) for i in range(s)] if k % c < (used or c) else []


def elementwise(lanes: int, terms: int, step: int = 1) -> Callable[[int], Pairs]:
    return lambda k: [(step * k + lanes * i, step * k + lanes * i) for i in range(terms)]


def convolution(taps: int, channels: int = 1) -> Callable[[int], Pairs]:
    return lambda k: [(k + channels * i, channels * i + k % channels) for i in range(taps)]


def cplx(halves: tuple[int, ...]) -> Callable[[int], Pairs]:
    return lambda k: [z for h in halves for z in ((h + k // 2 * 2, h + k), (h + k // 2 * 2 + 1, h + k // 2 * 2 + 1 - k % 2))]


FORMS: dict[tuple[int, int, int], Callable[[int], Pairs]] = {
    (0, 0, 0): matrix(16, 16), (0, 1, 0): matrix(8, 8), (0, 1, 1): elementwise(64, 2), (0, 1, 2): convolution(8, 8), (0, 1, 4): convolution(8),
    (0, 1, 6): matrix(8, 16), (0, 2, 0): matrix(4, 8), (0, 3, 0): matrix(2, 8), (0, 3, 1): elementwise(64, 1), (1, 0, 0): matrix(2, 8),
    (0, 2, 1): lambda k: [(16 * (k // 16) + 4 * s + k % 4, 16 * s + k % 16) for s in range(4)],
    (1, 0, 1): cplx((0,)), (1, 2, 0): matrix(8, 8), (1, 2, 2): matrix_t(16, 8), (2, 3, 1): elementwise(64, 1, 2),
    (0, 0, 1): lambda k: [(32 * (k // 16) + s, 64 * (k % 16 // 2) + 2 * s + k % 2) for s in range(32)] if k % 16 < 8 else [],
    (0, 1, 5): matrix_t(16, 8), (0, 1, 7): matrix_t(16, 16, 8)}
for _b in (1, 3):
    FORMS |= {(1, _b, 0): matrix(4, 8), (1, _b, 1): convolution(4, 8), (1, _b, 2): elementwise(32, 2), (1, _b, 3): convolution(4),
              (1, _b, 4): cplx((0, 32)), (1, _b, 5): matrix_t(8, 8)}
for _b in (0, 1, 2):
    FORMS |= {(2, _b, 0): matrix_t(8, 8), (2, _b, 6): matrix_t(8, 16), (2, _b, 5): matrix_t(16, 8), (2, _b, 7): matrix_t(16, 16, 8)}


def negated_by(m: dict, *, amode: int, lane: int, s: int) -> tuple[int, ...]:
    """g of the lane's product s (configuration bit 16 + g negates it); two of them where a product is cut in two."""
    p, x, y = lane & 1, m["x"], m["y"]
    if m["split"] == "y4":
        return 4 * p, 4 * p + 1
    if m["sparse"]:
        return tuple(negated_by({**m, "sparse": 0}, amode=amode, lane=lane, s=2 * (s // 4) + k)[0] for k in (0, 1))
    if x == 32:
        return 4 * p + s, 4 * p + 2 + s
    if amode == 1:
        return (4 * p + (s if y == 16 else s >> 1),)
    if x == 8:
        return (4 * p + (2 * (s & 1) + (s >> 2) if y == 8 else 2 * (s >> 1 & 1) + (s >> 3)),)
    return (2 * (lane & 3) + (s >> 1 if y == 8 else s),)


def test_every_mode_has_a_form() -> None:
    assert {tuple(map(int, k.split(","))) for k in MODES} == set(FORMS)


@pytest.mark.parametrize("key", MODES)
def test_mode(key: str) -> None:
    a, b, v = map(int, key.split(","))
    m = MODES[key]
    for lane, terms in enumerate(m["terms"]):
        terms = sorted(terms)
        assert [(x, y) for x, y, *_ in terms] == FORMS[a, b, v](lane), lane
        assert [tuple(g) for _, _, *g in terms] == [negated_by(m, amode=a, lane=lane, s=s) for s in range(len(terms))], lane
