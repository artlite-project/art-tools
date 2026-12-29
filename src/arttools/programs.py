"""The commands ``art-tools decode``, ``sim`` and ``diagnose``: what a file of machine code or a transaction holds and does."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

from . import isa
from .isa.state import OFF, SCALARS
from .sim.diagnose import diagnose as run_diagnosis
from .sim.diagnose import diagnose_transaction, explain_firmware, load_elf

PM_BYTES = 0x4000


def _elf_code(elf: bytes) -> list[tuple[int, bytes]]:
    """(address, bytes) of an ELF's executable segments."""
    start, size, count = struct.unpack_from("<I", elf, 28) + struct.unpack_from("<HH", elf, 42)
    out = []
    for i in range(count):
        kind, offset, address, _, stored, _, flags, _ = struct.unpack_from("<8I", elf, start + i * size)
        if kind == 1 and stored and flags & 1:
            out.append((address, elf[offset:offset + stored]))
    return out


def load_program(path: Path) -> tuple[bytes, np.ndarray]:
    """Program memory from address 0 on and data memory, of an ELF or of a file of raw code."""
    raw = path.read_bytes()
    if raw[:4] == b"\x7fELF":
        return load_elf(raw)
    if len(raw) > PM_BYTES:
        raise SystemExit(f"{path}: {len(raw)} bytes do not fit the {PM_BYTES} bytes of program memory")
    return raw + bytes(-len(raw) % 16), np.zeros(1 << 16, np.uint8)


def decode(a: argparse.Namespace) -> int:
    path = Path(a.code)
    if path.is_file():
        raw = path.read_bytes()
        parts = _elf_code(raw) if raw[:4] == b"\x7fELF" else [(a.at, raw)]
    else:
        try:
            parts = [(a.at, bytes.fromhex(a.code.replace("0x", "")))]
        except ValueError:
            raise SystemExit(f"{a.code}: neither a file nor bytes in hexadecimal") from None
    unknown = 0
    for base, code in parts:
        for at, name, ins in isa.decode(code):
            if name is None:
                unknown += 1
                print(f"{base + at:6x}: {code[at:at + 16].hex(' ')}  no known format; the rest is not decoded")
                continue
            size = isa.FORMATS[name]["bits"] // 8
            texts = [isa.text(i) if i is not None else "?" for i in ins]
            print(f"{base + at:6x}: {code[at:at + size].hex(' '):48}{'; '.join(texts)}")
    return int(bool(unknown))


def sim(a: argparse.Namespace) -> int:
    program, dm = load_program(a.program)
    if a.data is not None:
        given = np.fromfile(a.data, np.uint8)[:1 << 16]
        dm[:len(given)] = given
    core, tile = run_diagnosis(program, dm, limit=a.limit, until=a.until)
    print(f"{'ended' if tile.ended else 'did not end'} after {int(core.clock[0])} cycles: {core.issued} bundles, {int(core.stalls[0])} cycles waited for memory banks")
    values = {r: int(core.s[0, OFF[r][0]:OFF[r][0] + 4].view(np.uint32)[0]) for r in SCALARS if r[0] in "rp" and r[1:].isdigit()}
    names = list(values)
    for k in range(0, len(names), 8):
        print("  ".join(f"{r:>3} {values[r]:08x}" for r in names[k:k + 8]))
    print(f" sp {int(core.sp[0]):08x}")
    if tile.findings:
        n = len(tile.findings)
        print(f"{n} finding{'s' * (n > 1)}: art-tools diagnose {a.program}")
    if a.out is not None:
        core.dm[0, :1 << 16].tofile(a.out)
    return int(not tile.ended)


def diagnose(a: argparse.Namespace) -> int:
    raw = a.file.read_bytes()
    if raw[:4] != b"\x7fELF" and len(raw) >= 16 and len(raw) % 4 == 0 and int.from_bytes(raw[12:16], "little") == len(raw):  # (a transaction's header holds its size)
        found = diagnose_transaction(np.frombuffer(raw, np.uint32))
        for op, verdict, text in found:
            print(f"operation {op}: {verdict}: {text}")
        print(f"{len(found)} findings")
        return int(bool(found))
    if raw[:4] != b"\x7fELF" and b"amdxdna" in raw:
        found = explain_firmware(raw.decode(errors="replace"))
        print("\n".join(found) or "nothing about a lost dispatch or a halted firmware")
        return int(bool(found))
    program, dm = load_program(a.file)
    locks = {int(k, 0): int(v, 0) for k, v in (s.split("=") for s in a.lock)}
    _, tile = run_diagnosis(program, dm, column=a.column, row=a.row, bus=a.bus, locks=locks, limit=a.limit, until=a.until)
    for f in tile.findings:
        print(f)
    print(f"{len(tile.findings)} findings" + ("" if tile.ended else "; the program did not end"))
    return int(bool(tile.findings))
