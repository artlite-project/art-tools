"""What a check tells: ``part`` marks its functions, ``Report`` collects their results.

    from arttools.checks.report import Report, part

    @part
    def rounding(r: Report) -> None:
        \"\"\"One line: what the part shows.\"\"\"
        n = r.pick(4096, 256)                              # the number of tests: all of them, or a few with --quick
        r.states(ins, before, npu, simulated)              # whole states of a core (arttools.isa.state), one test per row
        r.arrays("vexp2, every bf16", got, expected)       # results by test
        r.equal("words a link holds", got, 2)              # one value
        r.count("random programs", total, differing, ["seed 7: ..."])  # counted elsewhere

    @part(needs=REGISTERS)                                 # reads registers through the driver: xdna-driver's module only
    @part(speed=True)                                      # r.speed("a read of 64 bytes", cycles, 480, "cycles"): shown beside Strix Halo's, no verdict"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import overload

import numpy as np

from .. import isa
from ..isa.state import AUX, OFF, SPECIALS, diff, done, get

REGISTERS = "registers"  # the driver reads registers of tiles
NEEDS = {REGISTERS: "this driver does not read the tiles' registers (the module of https://github.com/amd/xdna-driver does)"}
SHOWN = 8  # differences a part describes; the rest is counted


@dataclasses.dataclass(frozen=True)
class Part:
    """A marked function. ``name``: "core/conversions:rounding"."""

    name: str
    run: Callable[[Report], None]
    speed: bool
    needs: str | None

    @property
    def summary(self) -> str:
        """The first paragraph of its docstring: what it shows."""
        return " ".join((self.run.__doc__ or "").strip().split("\n\n")[0].split())


@overload
def part(f: Callable[[Report], None], /) -> Callable[[Report], None]: ...
@overload
def part(*, speed: bool = ..., needs: str | None = ...) -> Callable[[Callable[[Report], None]], Callable[[Report], None]]: ...
def part(f: Callable[[Report], None] | None = None, /, *, speed: bool = False, needs: str | None = None) -> Callable:
    """Marks a function as a part of its module's check. speed: it only measures. needs: what it cannot run without (``NEEDS``)."""
    assert needs is None or needs in NEEDS

    def mark(g: Callable[[Report], None]) -> Callable[[Report], None]:
        PARTS.setdefault(g.__module__, []).append(Part(f"{'/'.join(g.__module__.split('.')[-2:])}:{getattr(g, '__name__', '?')}", g, speed, needs))
        return g
    return mark(f) if f is not None else mark


PARTS: dict[str, list[Part]] = {}  # module -> its parts, in the order of the file


@dataclasses.dataclass
class Report:
    """The result of one part, which it fills."""

    quick: bool = False
    seed: int = 0  # added to the parts' own seeds: other random tests
    verbose: bool = False
    tests: int = 0
    different: int = 0
    differences: list[str] = dataclasses.field(default_factory=list)
    speeds: list[dict] = dataclasses.field(default_factory=list)
    notes: list[str] = dataclasses.field(default_factory=list)

    def pick[T](self, full: T, quick: T) -> T:
        """The size of a test: ``full``, or ``quick`` with --quick."""
        return quick if self.quick else full

    def rng(self, *key: int | str) -> np.random.Generator:
        """A generator of its own for each key: the same tests in every run, others with another --seed."""
        return np.random.default_rng([self.seed, *(b for k in key for b in (k.encode() if isinstance(k, str) else [k]))])

    def note(self, text: str) -> None:
        """A line for whoever reads the output; not part of the verdict."""
        self.notes.append(text)
        if self.verbose:
            print(f"    {text}", flush=True)

    def count(self, what: str, tests: int, different: int = 0, differences: Sequence[str] = ()) -> bool:
        """``tests`` results, ``different`` of them not as expected. True if all are."""
        self.tests += tests
        self.different += different
        if different:
            self.differences += [f"{what}: {d}" for d in differences][:max(0, SHOWN - len(self.differences))]
        if different and not differences and len(self.differences) < SHOWN:
            self.differences.append(f"{what}: {different} of {tests}")
        if self.verbose:
            print(f"    {what}: {tests} tests, {f'{different} DIFFERENT' if different else 'equal'}", flush=True)
        return not different

    def equal(self, what: str, got: object, expected: object) -> bool:
        """One result."""
        same = bool(np.array_equal(np.asarray(got), np.asarray(expected))) if isinstance(got, np.ndarray) or isinstance(expected, np.ndarray) else got == expected
        return self.count(what, 1, int(not same), [] if same else [f"NPU {_text(got)}, expected {_text(expected)}"])

    def arrays(self, what: str, got: np.ndarray, expected: np.ndarray, describe: Callable[[int], str] | None = None) -> bool:
        """Results by test (the first axis). describe(i): test i's inputs."""
        got, expected = np.asarray(got), np.asarray(expected)
        assert got.shape == expected.shape, (what, got.shape, expected.shape)
        wrong = np.flatnonzero((got != expected).reshape(len(got), -1).any(1))
        texts = [f"{describe(int(i)) if describe else f'test {i}'}: NPU {_text(got[i])}, expected {_text(expected[i])}" for i in wrong[:SHOWN]]
        return self.count(what, len(got), len(wrong), texts)

    def states(self, ins: isa.I | str, before: np.ndarray, got: np.ndarray, expected: np.ndarray) -> bool:
        """Whole states of a core after a snippet (``npu.harness.run``) against ``expected``, one test per row. ``ins`` names the snippet."""
        wrong = np.flatnonzero(compare(got, expected) | ~done(got))
        return self.count(str(ins), len(got), len(wrong), [describe_state(ins, before[i], got[i], expected[i]) for i in wrong[:2]])

    def speed(self, what: str, value: float, strix_halo: float | None, unit: str) -> None:
        """A measured speed; ``strix_halo``: the same on a Ryzen AI Max+ 395."""
        self.speeds.append({"what": what, "value": round(float(value), 3), "strix_halo": strix_halo, "unit": unit})

    @property
    def verdict(self) -> str:
        """"different", "equal", or "measured" (speeds only)."""
        if self.different:
            return "different"
        if self.tests:
            return "equal"
        return "measured" if self.speeds else "nothing tested"


def compare(got: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Which tests' states differ, but for the line that the harness uses itself."""
    a, b = got.copy(), expected.copy()
    a[:, AUX:AUX + 64] = b[:, AUX:AUX + 64] = 0
    return (a != b).any(1)


def describe_state(ins: isa.I | str, before: np.ndarray, got: np.ndarray, expected: np.ndarray) -> str:
    """The registers and bytes in which two states [BLOCK] differ, with the instruction's inputs."""
    s, h, m = before[None], got[None], expected[None]
    if not done(h)[0]:
        return "the test's code did not get to its end"
    out = []
    for name in list(diff(m, h))[:4]:
        if name == "mem":
            at = np.flatnonzero(m[0, :832] != h[0, :832])
            out.append(f"memory at {at[:8].tolist()} ({len(at)} bytes): NPU {h[0, at[:8]].tolist()}, expected {m[0, at[:8]].tolist()}")
            continue
        words = [get(z, name, np.uint32 if OFF[name][1] >= 4 else np.uint8).reshape(-1) for z in (h, m, s)]
        at = np.flatnonzero(words[0] != words[1])[:4]
        hw, sim, old = (" ".join(hex(int(x)) for x in w[at]) for w in words)
        out.append(f"{name} (words {at.tolist()}): NPU {hw}, expected {sim}, before {old}")
    if isinstance(ins, isa.I):
        for name in [o["name"] for o in isa.INS[ins.name]["operands"] if o["dir"] == "in" and isinstance(ins.ops[o["name"]], str)][:4]:
            v = get(s, str(ins.ops[name]), np.uint8).reshape(-1)
            out.append(f"{name} = {ins.ops[name]}: {' '.join(hex(int(x)) for x in (v.view(np.uint32) if v.size > 4 else [int.from_bytes(v.tobytes(), 'little')])[:8])}")
        special = {r: int(get(s, r)[0]) for r in SPECIALS[:-4]}
        out.append("state: " + ", ".join(f"{k} {v:#x}" for k, v in special.items() if v))
    return "; ".join(out)


def _text(v: object) -> str:
    if isinstance(v, np.ndarray) and v.ndim:
        flat = v.reshape(-1)
        return " ".join(_text(x) for x in flat[:8]) + (f" ... ({flat.size})" if flat.size > 8 else "")
    if isinstance(v, (np.integer, int)) and not isinstance(v, bool):
        return str(int(v)) if -10000 < int(v) < 10000 else hex(int(v))
    return str(v)
