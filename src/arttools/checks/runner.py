"""Runs the checks and writes what they found: ``art-tools check``."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata
import json
import pkgutil
import re
import sys
import time
import traceback
from pathlib import Path

from ..isa.data import DIGEST
from ..npu.device import Device, DispatchError, nodes
from ..sim import machine
from . import core, tile, timers
from .report import NEEDS, PARTS, Part, Report


def parts() -> list[Part]:
    """All parts of all checks."""
    out = []
    for package in (core, tile):
        for m in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
            importlib.import_module(m.name)
            out += PARTS.get(m.name, [])
    return out


def capabilities() -> dict[str, bool]:
    """Which of ``NEEDS`` this machine has."""
    with Device() as d:
        return {"registers": d.reads_registers()}


def run_part(p: Part, *, have: dict[str, bool], quick: bool, seed: int, verbose: bool) -> dict:
    """The part's entry of the report."""
    out: dict = {"part": p.name}
    if p.needs is not None and not have[p.needs]:
        return {**out, "verdict": "skipped", "reason": NEEDS[p.needs]}
    r = Report(quick=quick, seed=seed, verbose=verbose)
    t = time.monotonic()
    try:
        p.run(r)
        out["verdict"] = r.verdict
    except KeyboardInterrupt:
        raise
    except Exception as e:
        traceback.print_exc()
        text = str(e)
        out |= {"verdict": "failed", "reason": type(e).__name__ + ("" if "/" in text and not isinstance(e, DispatchError) else f": {text}")}  # (no paths of this machine)
    out |= {"tests": r.tests, "different": r.different, "seconds": round(time.monotonic() - t, 1)}
    if r.differences:
        out["differences"] = r.differences
    if r.speeds:
        out["speeds"] = r.speeds
    return out


def line(e: dict) -> str:
    """One line of output for an entry of the report."""
    verdict = {"different": "DIFFERENT", "failed": "FAILED", "nothing tested": "NOTHING TESTED"}.get(e["verdict"], e["verdict"])
    text = f"{verdict:10} {e['part']}"
    if e.get("tests"):
        text += f"   {e['tests']:,} tests" + (f", {e['different']:,} different" if e["different"] else "")
    if "seconds" in e:
        text += f", {e['seconds']:.0f} s" if e["seconds"] >= 1 else ""
    for d in e.get("differences", []):
        text += f"\n             {d}"
    for s in e.get("speeds", []):
        text += f"\n             {s['what']}: {s['value']:g} {s['unit']}" + (f" (Strix Halo: {s['strix_halo']:g})" if s["strix_halo"] is not None else "")
    return text + (f"\n             {e['reason']}" if "reason" in e else "")


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("name", nargs="*", help='regular expressions of the parts to run, such as "conversions" or "tile/" (default: all)')
    p.add_argument("--quick", action="store_true", help="fewer tests of each kind: minutes instead of the full time")
    p.add_argument("--list", action="store_true", help="show the parts and what they show, run nothing")
    p.add_argument("--json", type=Path, metavar="FILE", help="write the results to a file, to attach to an issue")
    p.add_argument("--seed", type=int, default=0, help="other random tests (default: 0)")
    p.add_argument("--verbose", action="store_true", help="show the results inside of each part")


def main(a: argparse.Namespace) -> int:
    todo = [p for p in parts() if not a.name or any(re.search(x, p.name) for x in a.name)]
    if not todo:
        print("no part has such a name: art-tools check --list")
        return 2
    if a.list:
        for p in todo:
            print(f"{p.name}\n    {p.summary}" + (" (a speed)" if p.speed else "") + (" (needs xdna-driver's module)" if p.needs else ""))
        return 0
    if not nodes():
        print("no NPU found: the kernel has no device with the driver amdxdna")
        return 2
    machine.load_all()
    have = capabilities()
    with Device() as d:
        npu = d.identity()
    with contextlib.suppress(OSError, DispatchError):  # (both follow the power mode)
        npu |= {"clock of the array": f"{timers.clock()} MHz", "cycles between two cores' starts": str(timers.pace())}
    report = {"art_tools": importlib.metadata.version("art-tools"), "data": DIGEST, "quick": a.quick, "seed": a.seed, "npu": npu, "parts": []}
    print(", ".join(f"{k} {v}" for k, v in report["npu"].items()), flush=True)
    start = time.monotonic()
    try:
        for p in todo:
            if a.verbose or sys.stdout.isatty():
                print(f"           {p.name} ...", end="\n" if a.verbose else "\r", flush=True)
            e = run_part(p, have=have, quick=a.quick, seed=a.seed, verbose=a.verbose)
            report["parts"].append(e)
            print(("\033[K" if sys.stdout.isatty() else "") + line(e), flush=True)
    except KeyboardInterrupt:
        print("\nstopped")
    report["seconds"] = round(time.monotonic() - start)
    verdicts = [e["verdict"] for e in report["parts"]]
    print(f"{len(verdicts)} of {len(todo)} parts in {report['seconds']} s: " + ", ".join(f"{verdicts.count(v)} {v}" for v in sorted(set(verdicts))))
    if a.json:
        a.json.write_text(json.dumps(report, indent=1) + "\n")
        print(f"written to {a.json}")
    return int(any(v in ("different", "failed", "nothing tested") for v in verdicts))
