"""Copies the data of the documentation repository into the package and records where it came from.

    python tools/sync_data.py ../isa            # copy
    python tools/sync_data.py ../isa --check    # exit code 1 if the copy is not that checkout's data

The copy is never edited here: a correction goes to https://github.com/artlite-project/isa first. ``tests/test_data.py`` compares the files with
the recorded hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "src/arttools/isa/data"


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    a.add_argument("isa", type=Path, help="a checkout of the documentation repository")
    a.add_argument("--check", action="store_true", help="compare only")
    args = a.parse_args()
    git = lambda *x: subprocess.run(["git", "-C", str(args.isa), *x], capture_output=True, text=True, check=True).stdout.strip()
    files = sorted((args.isa / "data/aie2p").glob("*.json"))
    assert files, f"no data in {args.isa}"
    hashes = {f"aie2p/{f.name}": hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    source = HERE / "SOURCE.json"
    if args.check:
        have = json.loads(source.read_text())["files"]
        off = sorted(k for k in have.keys() | hashes.keys() if have.get(k) != hashes.get(k))
        print("the same" if not off else f"different: {', '.join(off)}")
        return int(bool(off))
    assert not git("status", "--porcelain", "data"), "the checkout has uncommitted changes of its data"
    (HERE / "aie2p").mkdir(parents=True, exist_ok=True)
    for old in (HERE / "aie2p").glob("*.json"):
        old.unlink()
    for f in files:
        (HERE / "aie2p" / f.name).write_bytes(f.read_bytes())
    source.write_text(json.dumps({"repository": "https://github.com/artlite-project/isa", "commit": git("rev-parse", "HEAD"), "files": hashes}, indent=1) + "\n")
    print(f"{len(files)} files of {git('rev-parse', '--short', 'HEAD')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
