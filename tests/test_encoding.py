"""Words and texts: every instruction with random operands goes through the encoder, the decoder and the disassembler."""

import numpy as np
import pytest

from arttools import isa


@pytest.mark.parametrize("name", list(isa.INS))
def test_round_trip(name: str) -> None:
    rng = np.random.default_rng([7, *name.encode()])
    for _ in range(4):
        i = isa.I(name, **isa.random_ops(name, rng))
        code = isa.bundle([i])
        (at, fmt, found), = isa.decode(code)
        assert at == 0 and fmt is not None and isa.FORMATS[fmt]["bits"] == 8 * len(code)
        same = [x for x in found if x is not None and x.slot == i.slot]
        assert len(same) == 1 and same[0].word() == i.word(), (i, found)
        assert isa.text(same[0]) == isa.text(i) or isa.INS[name].get("hidden") or isa.INS[same[0].name].get("hidden"), "one word, two texts"


def test_bundles_of_every_format() -> None:
    rng = np.random.default_rng(8)
    by_slot: dict[str, list[str]] = {}
    for n, d in isa.INS.items():
        by_slot.setdefault(d["slot"], []).append(n)
    for fmt, f in isa.FORMATS.items():
        for _ in range(20):
            ins = [isa.I(n, **isa.random_ops(n, rng)) for n in (by_slot[s][int(rng.integers(len(by_slot[s])))] for s in f["slots"] if s in by_slot)]
            if not ins:
                continue
            code = isa.bundle(ins, fmt=fmt)
            assert 8 * len(code) == f["bits"]
            (_, found_format, found), = isa.decode(code)
            assert found_format is not None and {x.slot: x.word() for x in found if x is not None}.items() >= {x.slot: x.word() for x in ins}.items()


def test_decoder_takes_every_word() -> None:
    """Any 16 bytes: ``relaxed`` finds bundles as the hardware does, without it the list ends at the first word that has no format."""
    rng = np.random.default_rng(9)
    for _ in range(500):
        b = rng.integers(0, 256, 16, np.uint8).tobytes()
        assert isa.decode(b, relaxed=True)
        isa.decode(b)


def test_registers() -> None:
    assert isa.kind("bmll3") == "bm" and isa.kind("x11") == "x"
    assert all(isa.ASM2REG[v["asm"]] for v in isa.REGS.values())
