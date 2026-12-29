"""The command ``art-tools``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="art-tools", description="Tools for AMD's AIE2P, the core of the Ryzen AI NPUs.")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("decode", help="show the bundles of machine code: an ELF of a core, a file of raw code, or bytes in hexadecimal")
    d.add_argument("code", help="a file, or bytes such as 00000000 or 'c0 03'")
    d.add_argument("--at", type=lambda x: int(x, 0), default=0, help="the program address of the first byte (raw code only)")
    s = sub.add_parser("sim", help="run a core's ELF or raw code in the simulator: cycles, stalls, registers at the end")
    s.add_argument("program", type=Path)
    s.add_argument("--data", type=Path, help="the data memory's first bytes (default: the ELF's data)")
    s.add_argument("--out", type=Path, help="write the data memory at the end to this file")
    s.add_argument("--until", type=lambda x: int(x, 0), help="stop before the bundle at this address (default: `done`, or a jump to itself)")
    s.add_argument("--limit", type=int, default=1_000_000, help="give up after so many cycles (default: %(default)s)")
    g = sub.add_parser("diagnose", help="find what the hardware answers with an error or never finishes: in a core's ELF, a transaction (insts.bin) or a kernel log")
    g.add_argument("file", type=Path)
    g.add_argument("--limit", type=int, default=1_000_000, help="cycles to simulate (default: %(default)s)")
    g.add_argument("--until", type=lambda x: int(x, 0), help="stop before the bundle at this program address")
    g.add_argument("--lock", action="append", default=[], metavar="ID=VALUE", help="a lock's value at the start, by the id that the core uses (48 to 63: its own)")
    g.add_argument("--column", type=int, default=0)
    g.add_argument("--row", type=int, default=2)
    g.add_argument("--bus", action="store_true", help="the core's processor bus is on (bit 0 of Core_Processor_Bus)")
    from .checks import runner
    runner.add_arguments(sub.add_parser("check", help="compare this machine's NPU with the documentation and the simulator"))
    a = p.parse_args(argv)
    if a.command == "check":
        return runner.main(a)
    from . import programs
    return getattr(programs, a.command)(a)


if __name__ == "__main__":
    sys.exit(main())
