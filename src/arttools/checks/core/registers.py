"""What a register keeps of a value written to it, and what a core reset and a new hardware context leave in the registers and the data memory.

``registers.json`` gives each register's bits, how it extends them (``extended``), its value after a reset (``core_reset``, or "kept") and in a new context
(``new_context``)."""

from __future__ import annotations

import numpy as np

from ... import isa
from ...isa import I
from ...isa.registers import REGS
from ...isa.state import BLOCK, DM, MARK, OFF, PER_CORE, SCALARS, SPECIALS, V512, blank, get, put, randomize, window
from ...npu.harness import COMMON, COMMON_AT, LOAD, run
from ...npu.rig import DM_BYTES, Rig
from ..report import Report, part

REGISTERS = [*V512, "q0", "q1", "q2", "q3", *SCALARS, *SPECIALS]
NOP = isa.program([1], pad=False)
IDLE = isa.program([I("DONE"), 14])


def read_value(reg: str, written: np.ndarray) -> np.ndarray:
    """What a scalar register reads as after a write of the 32-bit words."""
    bits, how = REGS[reg]["bits"], REGS[reg].get("extended")
    if how is None:
        assert bits >= 32, reg
        return written
    low = written & np.uint32((1 << bits) - 1)
    sign = (low >> np.uint32(bits - 1)) & 1 if how == "sign" else np.zeros_like(low)
    return low | sign * np.uint32((1 << 32) - (1 << bits))


def states(rng: np.random.Generator, n: int) -> np.ndarray:
    """Random bits in every register; le is no program address (odd in every other test, past the program memory in the rest), so that no loop triggers."""
    s = randomize(blank(n), rng, control=True)
    for reg in ("lr", "lc", "ls", "le"):
        put(s, reg, rng.integers(0, 1 << 32, n, np.uint64).astype(np.uint32))
    le = get(s, "le").copy()
    le[::2] |= 1
    le[1::2] |= 0x4000
    put(s, "le", le)
    return s


@part
def read_back(r: Report) -> None:
    """A register keeps its low bits of a value written to it and reads the rest as zeros, or as copies of the top bit (m and dj)."""
    s = states(r.rng(), r.pick(4096, 512))
    with Rig() as rig:
        out = run(rig, NOP, s)
    for reg in REGISTERS:
        o, n = OFF[reg]
        if n != 4:
            r.arrays(f"{reg} read back", out[:, o:o + n], s[:, o:o + n], lambda i, reg=reg: f"{reg}, state {i}")
            continue
        written = get(s, reg)
        r.arrays(f"{reg} read back", get(out, reg), read_value(reg, written), lambda i, reg=reg, v=written: f"{reg} = {int(v[i]):#x}")


@part
def stack_pointer(r: Report) -> None:
    """sp keeps the low 20 bits of a value moved into it, the lowest 5 among them, and reads the rest as zeros."""
    s = states(r.rng(), r.pick(1024, 64))
    move = [I("MOV_alu_mv_mv_mv_scl", dst="sp", src="r0"), 8, I("MOV_alu_mv_mv_mv_scl", dst="r1", src="sp"), 8]
    code = [isa.program([*move, I("MOVXM", dst="sp", i=window(k) + BLOCK), 4], pad=False) for k in range(len(s))]
    with Rig() as rig:
        out = run(rig, code, s)
    written = get(s, "r0")
    r.arrays("sp read back", get(out, "r1"), written & np.uint32((1 << REGS["sp"]["bits"]) - 1), lambda i: f"sp = {int(written[i]):#x}")


# --- what survives ---------------------------------------------------------------------------------------------------------


def fill(rig: Rig, rng: np.random.Generator) -> np.ndarray:
    """Random registers in the 32 cores -> [32, BLOCK]: what each core holds, but sp and lr."""
    out = run(rig, NOP, states(rng, 32 * PER_CORE)).reshape(32, PER_CORE, BLOCK)[:, -1].copy()  # (the last test's state stays in the core)
    for i, reg in enumerate(x for x in SPECIALS if x != "lr"):  # (the code that stores the state moves these through r0 .. r31)
        put(out, f"r{i % 32}", get(out, reg))
    put(out, "r0", MARK)
    return out


def looped(head: list) -> bytes:
    """A program of these instructions that then stays where it is; what follows them starts at a multiple of 16 bytes (a call returns there)."""
    a = isa.program(head, pad=False)
    a = NOP * (-len(a) % 16 // 2) + a
    return a + isa.program([I("J_lng", i=len(a)), 5])


def read(rig: Rig) -> np.ndarray:
    """[32, BLOCK]: the registers of cores that only store them (but sp and lr, which the call of the code that stores changes)."""
    code = looped([I("MOVXM", dst="sp", i=DM + BLOCK), I("JL_lng", i=COMMON_AT + len(LOAD)), 5])
    rig.common(COMMON, COMMON_AT)
    return rig.run([code] * 32, np.zeros((32, BLOCK), np.uint8), out_len=BLOCK)


def pointers(rig: Rig, values: np.ndarray | None) -> np.ndarray:
    """sp and lr [32, 2] of each core, written first with values [32, 2] if given."""
    mov, store = "MOV_alu_mv_mv_mv_scl", "ST_dms_sts_idx_imm"
    codes = []
    for k in range(32):
        head = [] if values is None else [I("MOVXM", dst="sp", i=int(values[k, 0])), I("MOVXM", dst="lr", i=int(values[k, 1])), 4]
        codes.append(looped([*head, I(mov, dst="r0", src="sp"), I(mov, dst="r1", src="lr"), I("MOVXM", dst="p0", i=DM), 4,
                             I(store, src="r0", ptr="p0", imm=0), I(store, src="r1", ptr="p0", imm=4), 4]))
    return rig.run(codes, np.zeros((32, 64), np.uint8), out_len=64).view(np.uint32)[:, :2].copy()


def pointer_values(rng: np.random.Generator) -> np.ndarray:
    """[32, 2]: an sp (a multiple of 32) and an lr for each core, not 0."""
    return rng.integers(1, 1 << 19, (32, 2)).astype(np.uint32) & np.array([0xFFFE0, 0xFFFFF], np.uint32) | np.array([0x20, 1], np.uint32)


def registers_are(r: Report, field: str, before: np.ndarray, after: np.ndarray, skip: tuple[str, ...]) -> None:
    """Every register of the 32 cores [32, BLOCK] against its value of ``field`` in the data."""
    cores, bad, different = 0, [], 0
    for reg in REGISTERS:
        if reg in skip or reg == "lr":
            continue
        want = REGS[reg].get(field)
        assert want is not None, (reg, field)
        o, n = OFF[reg]
        expected = before[:, o:o + n] if want == "kept" else np.frombuffer(int(want).to_bytes(n, "little"), np.uint8)[None].repeat(32, 0)
        wrong = (after[:, o:o + n] != expected).any(1)
        cores += 32
        different += int(wrong.sum())
        if wrong.any():
            k = int(wrong.argmax())
            got, held = (int.from_bytes(x[:8].tobytes(), "little") for x in (after[k, o:o + n], expected[k]))
            bad.append(f"{reg} of core {k} reads {got:#x}, expected " + (f"what it held, {held:#x}" if want == "kept" else f"{int(want):#x}"))
    r.count("registers of 32 cores", cores, different, bad)


@part
def core_reset(r: Report) -> None:
    """A core reset sets the float masks, crSCDEn, crMCDEn and the ..Sign1 registers to ones, le to 0xFFFFF and the other control and status registers, lc, ls
    and lr to 0; sp, the data and address registers and the data memory keep what the last program left."""
    rng = r.rng()
    values = pointer_values(rng)
    data = rng.integers(1, 256, (32, DM_BYTES), np.uint8)
    with Rig() as rig:
        before = fill(rig, rng)
        after = read(rig)
        pointers(rig, values)
        sp_lr = pointers(rig, None)
        rig.run([IDLE] * 32, data, out_len=64)
        memory = rig.run([IDLE] * 32)
    registers_are(r, "core_reset", before, after, ())
    r.arrays("sp after a reset", sp_lr[:, 0], values[:, 0] if REGS["sp"]["core_reset"] == "kept" else np.zeros(32, np.uint32), lambda k: f"core {k}")
    lr = np.full(32, REGS["lr"]["core_reset"], np.uint32)
    r.arrays("lr after a reset", sp_lr[:, 1], lr, lambda k: f"core {k}, lr was {int(values[k, 1]):#x}")
    r.arrays("data memory after a reset", memory, data, lambda k: f"core {k}")


@part
def new_context(r: Report) -> None:
    """A new hardware context clears the data registers, the address registers and the data memory to 0, before the array's start program runs."""
    rng = r.rng()
    values = pointer_values(rng)
    with Rig() as rig:
        before = fill(rig, rng)
        rig.run([IDLE] * 32, rng.integers(1, 256, (32, DM_BYTES), np.uint8), out_len=64)
        pointers(rig, values)
    with Rig() as rig:
        memory = rig.run([IDLE] * 32)
        after = read(rig)
        sp_lr = pointers(rig, None)
    registers_are(r, "new_context", before, after, ("p7",))  # (the start program writes p7, sp and one byte of data memory)
    r.arrays("lr in a new context", sp_lr[:, 1], np.full(32, REGS["lr"]["new_context"], np.uint32), lambda k: f"core {k}")
    left = (memory != 0).sum(1)
    bad = [f"core {k}: {int(left[k])} bytes are not 0" for k in np.flatnonzero(left > 1)]
    r.count("cores whose data memory is 0 but for one byte", 32, len(bad), bad)
