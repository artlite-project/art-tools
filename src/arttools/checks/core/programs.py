"""Whole kernels as Peano compiles them, with software pipelines, zero-overhead loops, FIFO loads and every vector unit: the data memory they leave and
the cycles they take, on the NPU and in the cycle-level simulator. ``checks/programs/README.md`` says where their machine code comes from."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...npu.rig import Rig
from ...sim.pipeline import Core
from ..report import Report, part
from ..work import spread

KERNELS = Path(__file__).parent.parent / "programs" / "kernels.npz"  # per kernel: <name>.code, .end, .constants
# offsets in data memory: random inputs, the kernel's constants, the cycle counter before and after the call, the mark of the end
INPUTS, CONSTANTS, CLOCK, MARK = 0x4000, 0xC000, 0xFFF0, 0xFFFC
Kernel = tuple[bytes, int, np.ndarray]  # its program, the address of the endless loop after it, its constants


def kernels() -> dict[str, Kernel]:
    with np.load(KERNELS, allow_pickle=False) as z:
        return {n: (z[f"{n}.code"].tobytes(), int(z[f"{n}.end"]), z[f"{n}.constants"]) for n in [k.removesuffix(".code") for k in z.files if k.endswith(".code")]}


def data_memory(rng: np.random.Generator, sets: int, constants: np.ndarray) -> np.ndarray:
    """Inputs of random bits, and in half of the sets bf16 / fp32 values of moderate size."""
    d = rng.integers(0, 256, (sets, INPUTS), np.uint8)
    f = (rng.standard_normal((sets, INPUTS // 4)) * np.exp2(rng.integers(-6, 7, (sets, INPUTS // 4)))).astype(np.float32)
    d[sets // 2:] = f.view(np.uint8).reshape(sets, -1)[sets // 2:]
    dm = np.zeros((sets, 0x10000), np.uint8)
    dm[:, :INPUTS] = d
    dm[:, CONSTANTS:CONSTANTS + constants.size] = constants
    return dm


def simulate(job: tuple[bytes, int, np.ndarray]) -> tuple[np.ndarray, str]:
    """The data memory after one set of inputs; what stopped the simulator, if something did."""
    code, end, dm = job
    try:
        return Core(code, dm[None]).run(end).dm[0], ""
    except (NotImplementedError, AssertionError) as e:
        return dm, f"{type(e).__name__} {e}"


def take_cycles(dm: np.ndarray) -> np.ndarray:
    """The cycles between the two reads of the counter; its values are then removed from the memory, which keeps the rest comparable."""
    c = dm[:, CLOCK:CLOCK + 8].copy().view(np.uint32).astype(np.int64)
    dm[:, CLOCK:CLOCK + 8] = 0
    return (c[:, 1] - c[:, 0]) & 0xFFFFFFFF


@part
def compiled_kernels(r: Report) -> None:
    """44 kernels compiled by Peano leave the same 64 KB of data memory after the same number of cycles on the NPU as in the cycle-level simulator."""
    sets = r.pick(16, 2)
    todo = kernels()
    inputs = {n: data_memory(r.rng(n), sets, c) for n, (_, _, c) in todo.items()}
    simulated = spread(simulate, [(code, end, dm) for n, (code, end, _) in todo.items() for dm in inputs[n]])
    with Rig() as rig:
        outs = {n: rig.run([code] * sets, inputs[n], cycles=1 << 18) for n, (code, _, _) in todo.items()}
    results = iter(list(simulated))
    ended, memory, cycles = [], [], []
    for n, npu in outs.items():
        model, stopped = zip(*(next(results) for _ in range(sets)), strict=True)
        model = np.stack(model)
        ended += [f"{n}, inputs {k}: the program did not get to its end" for k in np.flatnonzero(npu[:, MARK:MARK + 4].copy().view(np.uint32)[:, 0] != 0x600D)]
        taken, expected = take_cycles(npu), take_cycles(model)
        for k in range(sets):
            at = np.flatnonzero(npu[k] != model[k])
            if stopped[k]:
                memory.append(f"{n}, inputs {k}: the simulator stops: {stopped[k]}")
                continue
            if at.size:
                memory.append(f"{n}, inputs {k}: {at.size} bytes differ, from {at[0]:#x}: NPU {npu[k, at[:4]].tolist()}, expected {model[k, at[:4]].tolist()}")
            if taken[k] != expected[k]:
                cycles.append(f"{n}, inputs {k}: NPU {taken[k]} cycles, expected {expected[k]}")
    total = len(todo) * sets
    r.count("kernels that get to their end", total, len(ended), ended[:4])
    r.count("data memory after a kernel", total, len(memory), memory[:4])
    r.count("cycles of a kernel", total, len(cycles), cycles[:4])
