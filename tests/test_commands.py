"""The commands on small files, and the frame of ``art-tools check`` without an NPU."""

import json
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from arttools import isa
from arttools.checks import runner
from arttools.checks.code import NOP, b
from arttools.checks.report import PARTS, REGISTERS, Part, Report, part
from arttools.cli import main
from arttools.isa import I
from arttools.isa import transactions as txn
from arttools.npu.device import Context

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "arttools"
CODE = isa.program([I("MOVXM", dst="p1", i=0x70100), I("MOVXM", dst="r8", i=77), 1, I("ST_dms_sts_idx_imm", src="r8", ptr="p1", imm=0), 12, I("DONE"), 8])


def elf(code: bytes, data: bytes) -> bytes:
    """A core's ELF with two segments: program memory from 0, data memory from 0x70000."""
    head = b"\x7fELF" + bytes(24) + struct.pack("<I", 52) + bytes(10) + struct.pack("<HH", 32, 2)
    head += bytes(52 - len(head))
    at = 52 + 64
    return head + struct.pack("<8I", 1, at, 0, 0, len(code), len(code), 5, 16) + struct.pack("<8I", 1, at + len(code), 0x70000, 0, len(data), len(data), 6, 16) + code + data


def test_decode(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert main(["decode", CODE.hex()]) == 0
    out = capsys.readouterr().out
    assert "movxm r8, #77" in out and "done" in out
    (tmp_path / "core.elf").write_bytes(elf(CODE, b"\1\2\3\4"))
    assert main(["decode", str(tmp_path / "core.elf")]) == 0
    assert capsys.readouterr().out == out
    with pytest.raises(SystemExit):
        main(["decode", "no such file"])


def test_sim(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    (tmp_path / "core.elf").write_bytes(elf(CODE, b"\1\2\3\4"))
    assert main(["sim", str(tmp_path / "core.elf"), "--out", str(tmp_path / "dm.bin")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("ended after") and " r8 0000004d" in out
    dm = np.fromfile(tmp_path / "dm.bin", np.uint8)
    assert len(dm) == 1 << 16 and dm[:4].tolist() == [1, 2, 3, 4] and dm[0x100] == 77


def test_diagnose(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    (tmp_path / "core.elf").write_bytes(elf(CODE, b"\0" * 4))
    assert main(["diagnose", str(tmp_path / "core.elf")]) == 0
    assert "0 findings" in capsys.readouterr().out
    null = isa.program([b(I("MOVXM", dst="p1", i=0x24)), NOP, b(I("ST_dms_sts_idx_imm", src="r8", ptr="p1", imm=0)), 12, I("DONE"), 8])
    (tmp_path / "null.bin").write_bytes(null)
    assert main(["diagnose", str(tmp_path / "null.bin"), "--row", "3"]) == 1
    assert "null pointer" in capsys.readouterr().out
    t = txn.Txn()
    t.write32(txn.tile_address(1, 2, 0x38004), 1)
    t.words().tofile(tmp_path / "insts.bin")
    assert main(["diagnose", str(tmp_path / "insts.bin")]) == 1
    assert "lost" in capsys.readouterr().out
    (tmp_path / "log.txt").write_text("amdxdna: ready\n")
    assert main(["diagnose", str(tmp_path / "log.txt")]) == 0


def test_every_part_says_what_it_shows() -> None:
    todo = runner.parts()
    assert len({p.name for p in todo}) == len(todo)
    for p in todo:
        assert re.search(r"\w.*[.)]$", p.summary), f"{p.name}: the first paragraph of its docstring is a sentence that says what it shows"


def test_no_private_names() -> None:
    """Nothing in the package names a path of a machine or a project that the reader does not have."""
    for path in [*PACKAGE.rglob("*.py"), *PACKAGE.rglob("*.md")]:
        text = path.read_text()
        for word in ("Artlite", "artlite.", "/home/", "/src/", "sweeps/", "db/measured", "findings/"):
            assert word not in text.replace("artlite-project", ""), f"{path.relative_to(PACKAGE)}: {word}"


def one_part(f: object, **kw: object) -> Part:
    before = len(PARTS.get(__name__, []))
    part(**kw)(f)  # ty: ignore
    return PARTS[__name__][before]


def run(p: Part, **have: bool) -> dict:
    return runner.run_part(p, have={REGISTERS: False, **have}, quick=True, seed=0, verbose=False)


def test_verdicts() -> None:
    def equal(r: Report) -> None:
        r.equal("a value", 2, 2)
        r.arrays("values", np.arange(5), np.arange(5))

    def different(r: Report) -> None:
        r.arrays("values", np.arange(5), np.array([0, 1, 7, 3, 4]), lambda k: f"input {k}")

    def nothing(r: Report) -> None:
        pass

    def fails(r: Report) -> None:
        raise RuntimeError("cannot open /home/somebody/file")

    def speed(r: Report) -> None:
        r.speed("a read", 500.4, 480, "cycles")

    assert run(one_part(equal)) == {"part": "tests/test_commands:equal", "verdict": "equal", "tests": 6, "different": 0, "seconds": 0.0} | {"part": run(one_part(equal))["part"]}
    e = run(one_part(different))
    assert e["verdict"] == "different" and e["different"] == 1 and e["differences"] == ["values: input 2: NPU 2, expected 7"]
    assert run(one_part(nothing))["verdict"] == "nothing tested"
    e = run(one_part(fails))
    assert e["verdict"] == "failed" and "somebody" not in json.dumps(e)
    e = run(one_part(speed, speed=True))
    assert e["verdict"] == "measured" and e["speeds"] == [{"what": "a read", "value": 500.4, "strix_halo": 480, "unit": "cycles"}]
    e = run(one_part(equal, needs=REGISTERS))
    assert e["verdict"] == "skipped" and "xdna-driver" in e["reason"]
    assert run(one_part(equal, needs=REGISTERS), registers=True)["verdict"] == "equal"


def test_check_without_an_npu(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "nodes", list)
    assert main(["check", "core/bundles"]) == 2
    assert "no NPU" in capsys.readouterr().out
    assert main(["check", "--list", "core/bundles"]) == 0
    assert "core/bundles:lengths" in capsys.readouterr().out
    assert main(["check", "no such part"]) == 2


def test_a_register_that_halts_the_firmware_is_never_read() -> None:
    """The refusal comes before the driver is asked: no NPU is needed to see it."""
    context = object.__new__(Context)
    for column, row, offset in ((1, 2, 0x38004), (0, 6, 0x32004), (2, 3, 0x20100)):
        with pytest.raises((ValueError, PermissionError)):
            context.read_register(column, row, offset)
