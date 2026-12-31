"""What ``art-tools diagnose`` finds: one small transaction, program or log for each rule."""

from collections.abc import Callable

import numpy as np
import pytest

from arttools import isa
from arttools.checks.code import NOP, b, movxm
from arttools.isa import I
from arttools.isa import transactions as txn
from arttools.sim.diagnose import diagnose, diagnose_transaction, explain_firmware

A, HOLE = txn.tile_address, 0x38004  # (an offset where no tile has a register)


def push(t: txn.Txn, *, controller: bool = True, sync: bool = True, control: int = 0x1D200, row: int = 0) -> None:
    if controller:
        t.maskwrite32(A(0, row, control), 0xF00 if row == 0 else 26 << 8, 0xFF00)
    t.write32(A(0, row, control + 4), 1 << 31)
    if sync:
        t.sync(col=0, direction=txn.S2MM, channel=0, row=row)


def core(t: txn.Txn, enable: int, then: Callable[[], object]) -> None:
    t.write32(A(2, 2, 0x32000), enable)
    then()


# name -> (builds the transaction, the verdicts in order)
CASES: dict[str, tuple[Callable[[txn.Txn], object], list[str]]] = {
    "read of a hole, column 1": (lambda t: t.maskpoll32(A(1, 2, HOLE), 0, 0), ["aborts"]),
    "read of a hole, column 5": (lambda t: t.maskpoll32(A(5, 2, HOLE), 0, 0), ["lost"]),
    "poll of a hole for 1, column 5": (lambda t: t.maskpoll32(A(5, 2, HOLE), 1, 1), ["waits"]),
    "poll of an unused word for 1": (lambda t: t.maskpoll32(A(0, 2, 0x1F004), 1, 1), ["waits"]),
    "poll of an unused word for 0": (lambda t: t.maskpoll32(A(0, 2, 0x1F004), 0, 1), []),
    "poll for a value outside the mask": (lambda t: t.maskpoll32(A(0, 2, 0x340F8), 3, 1), ["waits"]),
    "write to a hole": (lambda t: t.write32(A(1, 2, HOLE), 1), ["lost"]),
    "write to row 6": (lambda t: t.write32(A(1, 6, 0x32000), 1), ["lost"]),
    "read of row 6, column 1": (lambda t: t.maskpoll32(A(1, 6, 0x32004), 0, 0), ["aborts"]),
    "read of row 31, column 5": (lambda t: t.maskpoll32(A(5, 31, 0x32004), 0, 0), ["lost"]),
    "patch of a shim BD": (lambda t: t._add([0x81, 48, 0, 0, 0, 0, A(1, 0, 0x1D124), 0, 0, 0, 0, 0]), []),
    "patch of a hole, column 1": (lambda t: t._add([0x81, 48, 0, 0, 0, 0, A(1, 0, 0x38000), 0, 0, 0, 0, 0]), ["aborts"]),
    "patch of a hole, column 5": (lambda t: t._add([0x81, 48, 0, 0, 0, 0, A(5, 0, 0x38000), 0, 0, 0, 0, 0]), ["lost"]),
    "scratchpad update of a hole": (lambda t: t._add([12 | 1 << 16, 0, A(0, 2, HOLE)]), ["aborts"]),
    "maskpoll_busy of a hole": (lambda t: t._add([7, 0, A(0, 2, HOLE), 0, 0, 0, 28]), ["aborts"]),
    "an operation that is not checked": (lambda t: t._add([0x82, 16, 1, A(0, 2, HOLE)]), ["unknown"]),
    "program memory read, core unknown": (lambda t: t.maskpoll32(A(2, 3, 0x20100), 0, 0), ["aborts"]),
    "program memory read, core in reset": (lambda t: core(t, 2, lambda: t.maskpoll32(A(2, 2, 0x20100), 0, 0)), []),
    "program loaded, core unknown": (lambda t: t.blockwrite(A(2, 3, 0x20100), [0] * 4), []),
    "program written, core enabled": (lambda t: core(t, 1, lambda: t.write32(A(2, 2, 0x20100), 0)), ["lost"]),
    "privileged register": (lambda t: t.write32(A(2, 2, 0x36070), 1), ["lost"]),
    "AxQoS 1": (lambda t: t.write32(A(0, 0, 0x1D014), 1 << 20), ["wedges"]),
    "token route, a bit that is set": (lambda t: t.maskwrite32(A(0, 0, 0x3F200), 0x100, 0x100), []),
    "token route overwritten": (lambda t: t.write32(A(0, 0, 0x3F200), 0x1F0100), ["waits"]),
    "token port off": (lambda t: t.write32(A(0, 0, 0x3F100), 0), ["waits"]),
    "push with a token and its sync": (push, []),
    "the same on the memory tile": (lambda t: push(t, control=0xA0600, row=1, sync=False), []),
    "push without a token controller": (lambda t: push(t, controller=False), ["waits"]),
    "sync without a push": (lambda t: t.sync(col=0, direction=txn.S2MM, channel=0), ["waits"]),
}


@pytest.mark.parametrize("name", CASES)
def test_transaction(name: str) -> None:
    build, verdicts = CASES[name]
    t = txn.Txn()
    build(t)
    found = diagnose_transaction(t.words())
    assert [v for _, v, _ in found] == verdicts, found


def program(*bundles: bytes) -> bytes:
    code = b"".join(bundles) + NOP * 60 + isa.program([I("DONE"), 8], pad=False)
    return code + bytes(-len(code) % 16)


def store(address: int) -> bytes:
    return program(movxm("p1", address), movxm("r8", 1), NOP, b(I("ST_dms_sts_idx_imm", src="r8", ptr="p1", imm=0)))


@pytest.mark.parametrize(("address", "finding"), [
    (0x70100, ""),  # its own memory
    (0x40100, ""),  # the core below it
    (0x24, "a null pointer + 36"),
    (0x80000 + 0x34000, "wrote the own data memory at 0x4000"),  # (st, not st.tm)
])
def test_store(address: int, finding: str) -> None:
    core_, tile = diagnose(store(address), row=3, limit=1000)
    assert tile.ended and [finding in f.text for f in tile.findings] == [True] * bool(finding), tile.findings
    if address == 0x70100:
        assert core_.dm[0, 0x100:0x104].view(np.uint32)[0] == 1


def test_a_wait_that_never_ends() -> None:
    acquire = program(movxm("r0", 1), NOP, b(I("ACQ_mLockId_imm", id=48, s1="r0")))
    _, tile = diagnose(acquire, limit=2000)
    assert not tile.ended and "waits for ever at acq of lock 48" in tile.findings[0].text
    _, tile = diagnose(acquire, locks={48: 1}, limit=2000)
    assert tile.ended and not tile.findings


@pytest.mark.parametrize("behind", range(1, 6))
def test_a_bad_store_behind_a_wait_that_never_ends(behind: int) -> None:
    """The core stops before the sixth bundle; the stores of the bundles before it still go to memory."""
    write = b(I("ST_dms_sts_idx_imm", src="r8", ptr="p1", imm=0))
    _, tile = diagnose(program(movxm("p1", 0x24), movxm("r8", 1), *[NOP] * 8, b(I("MOV_lda", dst="r9")), *[NOP] * (behind - 1), write), limit=2000)
    assert not tile.ended and any("a null pointer + 36" in f.text for f in tile.findings), tile.findings


def test_firmware_log() -> None:
    line = "[FW LOG] [1] [ERR] [MGMNT]: ********** FW_Error_Internal_Addtl_Handler Module: 1, Type: 12, Arg: "
    halted, = explain_firmware(line + "0x72238004")
    assert "0x38004" in halted
    lost = "*ERROR* AIE reg read failed, ret -62\n*ERROR* smu cmd 4 failed, 0xff\n"
    said, = explain_firmware(lost)
    assert "needs a reboot" in said
    assert explain_firmware("amdxdna: Initialized amdxdna_accel_driver") == []

