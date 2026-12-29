"""What a core can set up in its own tile while it runs: its stream switch, its buffer descriptors and the queues of its DMA channels."""

from __future__ import annotations

import numpy as np

from ...npu.rig import CORES, DM, Rig
from ..accesses import BUS, accesses
from ..report import Report, part
from ..scope import MASTERS, routes

SOURCE, DEST, WORDS = 0xE000, 0xF000, 64  # data memory that the script of accesses does not use
BD, S2MM0_QUEUE, MM2S0_QUEUE = 0x1D000, 0x1DE04, 0x1DE14
DMA0 = 1  # master port 1 (to S2MM 0) and slave port 1 (from MM2S 0)
RESET = [(-1, control, v) for control in (0x1DE00, 0x1DE10) for v in (2, 0)]  # S2MM 0 and MM2S 0: the harness uses them again


def _descriptor(k: int, at: int, words: int) -> list[tuple]:
    values = [(at // 4) << 14 | words, 0, 0, 0, 0, 1 << 25]  # (bit 25: valid)
    return [("w", BD + 32 * k + 4 * i, v) for i, v in enumerate(values)]


def _script(masters: list[int], data: np.ndarray) -> list[tuple]:
    """Fills the source and zeroes the destination; connects MM2S 0 to S2MM 0 and nothing else; a descriptor each, one task each; waits; puts the
    switch back; reads the destination, the master ports and the bus's status."""
    taken = [(a, v) for a, v in zip(MASTERS, masters, strict=True) if v >> 31 and v & 0x7F == DMA0]  # (ports that MM2S 0 fed before)
    return [*[("st", DM + SOURCE + 4 * i, int(v)) for i, v in enumerate(data)], *[("st", DM + DEST + 4 * i, 0) for i in range(WORDS)], ("w", BUS, 5),
            *[("w", a, 0) for a, _ in taken], ("w", MASTERS[DMA0], 1 << 31 | DMA0), *_descriptor(4, SOURCE, WORDS), *_descriptor(5, DEST, WORDS),
            ("w", S2MM0_QUEUE, 5), ("w", MM2S0_QUEUE, 4), ("wait", 200),
            ("w", MASTERS[DMA0], masters[DMA0]), *[("w", a, v) for a, v in taken],
            *[("lda", DM + DEST + 4 * i) for i in range(WORDS)], *[("r", a) for a in MASTERS], ("r", BUS)]


@part
def own_dma(r: Report) -> None:
    """A core routes its MM2S 0 to its own S2MM 0, writes two descriptors, starts both channels, gets its copy, and puts the switch back."""
    cores, rounds = r.pick(len(CORES), 4), r.pick(4, 1)
    rng = r.rng()
    with Rig() as rig:
        before = routes(rig)[:cores]
        for n in range(rounds):
            data = rng.integers(1, 1 << 32, (cores, WORDS), np.uint32)
            scripts = [_script(m, d) for m, d in zip(before, data, strict=True)]
            restore = [(k, a, m[i]) for k, m in enumerate(before) for i, a in enumerate(MASTERS)]  # (also if a program does not get there)
            out = accesses(rig, scripts, after=[*RESET, *restore])
            at = [len(s) - WORDS - len(MASTERS) - 1 for s in scripts]
            name = f"round {n}"
            r.equal(f"{name}: cores whose program ended", sum(o["done"] for o in out), cores)
            r.arrays(f"{name}: the copy, by core", np.array([o["v"][i:i + WORDS] for o, i in zip(out, at, strict=True)], np.uint32), data, lambda k: f"core {k}")
            r.arrays(f"{name}: the master ports afterwards, by core", np.array([o["v"][i + WORDS:i + WORDS + len(MASTERS)] for o, i in zip(out, at, strict=True)]),
                     np.array(before), lambda k: f"core {k}")
            r.arrays(f"{name}: Core_Processor_Bus at the end (on, no access refused)", np.array([o["v"][-1] for o in out]), np.ones(cores, np.int64), lambda k: f"core {k}")
