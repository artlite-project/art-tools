"""Writes ``src/arttools/npu/design/array.pdi``, the array configuration of ``arttools.npu.rig``. Needed only when the routes change; the file is in the
repository because its tools (mlir-aie and llvm-aie, about 1 GB) are not needed for anything else here.

    python tools/array_design.py --aiecc /path/to/aiecc --peano /path/to/llvm-aie

Every core tile (8 x 4) gets a DMA path from and to its shim through the memory tile:

    shim MM2S 0 -> memtile S2MM 0            memtile MM2S i -> core row 2 + i S2MM 0        (i = 0 .. 3)
    core row 2 + i MM2S 0 -> memtile S2MM 1 + i            memtile MM2S 4 -> shim S2MM 0

No buffer descriptor and no core program belongs to it: the rig writes both in each dispatch's transaction."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

DESIGN = Path(__file__).resolve().parents[1] / "src" / "arttools" / "npu" / "design" / "array.pdi"
COLS, ROWS = range(8), range(2, 6)


def mlir() -> str:
    out = ["module {", "  aie.device(npu2) @rig {"]
    for c in COLS:
        for r in range(6):
            out.append(f"    %t{c}_{r} = aie.tile({c}, {r})")
    for c in COLS:
        out.append(f"    aie.flow(%t{c}_0, DMA : 0, %t{c}_1, DMA : 0)")
        for i, r in enumerate(ROWS):
            out.append(f"    aie.flow(%t{c}_1, DMA : {i}, %t{c}_{r}, DMA : 0)")
            out.append(f"    aie.flow(%t{c}_{r}, DMA : 0, %t{c}_1, DMA : {1 + i})")
        out.append(f"    aie.flow(%t{c}_1, DMA : 4, %t{c}_0, DMA : 0)")
        for r in ROWS:
            out.append(f"    %c{c}_{r} = aie.core(%t{c}_{r}) {{ aie.end }}")
    out += ["    aie.runtime_sequence(%a: memref<1024xi32>, %b: memref<1024xi32>) {",
            "      %addr = arith.constant 0x1F020 : i32", "      %zero = arith.constant 0 : i32",
            "      aiex.npu.write32(%addr, %zero) {column = 0 : i32, row = 2 : i32} : i32, i32",
            "    }", "  }", "}"]
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Compiles the rig's array configuration.")
    p.add_argument("--aiecc", required=True, help="mlir-aie's compiler driver")
    p.add_argument("--peano", required=True, help="the directory of llvm-aie")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "design.mlir").write_text(mlir())
        subprocess.run([a.aiecc, "--unified", f"--peano={a.peano}", "--get-pdi", "--get-npu-insts", "--pdi-name=array.pdi", "design.mlir"], cwd=d, check=True)
        shutil.copy(Path(d) / "array.pdi", DESIGN)
    print(DESIGN)


if __name__ == "__main__":
    main()
