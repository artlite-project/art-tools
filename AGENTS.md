# art-tools

Tools for AIE2P, the vector core of AMD's Ryzen AI NPUs: a simulator exact to bit and cycle, a disassembler, a diagnosis, and checks against a real NPU.
Python >= 3.12 and numpy, nothing else.

## Layers (`tests/test_layers.py` keeps them)

| package | may import | holds |
|---|---|---|
| `arttools.isa` | - | instructions, registers, encoder and decoder, state of a core as bytes, the tiles' address map, transactions |
| `arttools.npu` | `isa` | `device.py`: the driver's ioctls; `rig.py`, `harness.py`: small programs on all 32 cores; `links.py`: programs that talk to each other |
| `arttools.sim` | `isa` | functions of the instructions, `pipeline.py` (one core), `linked.py` (cores with streams and cascades), `tile.py`, `diagnose.py` |
| `arttools.checks` | all | `core/`, `tile/`: a module per subject, its `@part` functions are what `art-tools check` runs |

## Commands

```bash
pip install -e '.[dev]'
ruff check . && ty check && pytest           # seconds, no NPU
git config core.hooksPath .githooks          # once: the same before every push, with the newest packages, as CI has them
art-tools check --list
art-tools check core/timing                  # one module on the NPU
art-tools check --quick                      # every module, fewer tests
```

## Rules

- **`src/arttools/isa/data` is a copy.** Correct data in https://github.com/artlite-project/isa, then `python tools/sync_data.py <isa checkout>`. What instructions do is described
  there too; comments here name its pages ("`core/memory.md`") instead of repeating them.
- The simulator is the expectation of the checks. A change of `sim/` passes the tests (recorded results of the hardware) and the checks of its subject on an NPU.
- **Registers are read through the driver only where `isa.tile_map.host_access` knows it to be harmless**: a read of another address can stop the NPU's firmware until a reboot. A transaction may touch
  more, it only loses its dispatch.
- A dispatch takes far less than 2 seconds: after that the driver resets the context. AxQoS of a shim's buffer descriptor stays 0: other values have hung the NPU.
- One NPU job at a time: runs of one user wait for each other (a lock file, `ARTTOOLS_LOCK`).
- A check says what the hardware does in one sentence, compares numbers and never adapts its expectation to the chip that it runs on: another chip's answer is a result, not an error.
- Reports hold no names, paths or addresses of the computer.
- Annotated types, lines up to 160 columns, comments in the present tense: what the code does and why.
