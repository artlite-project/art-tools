# art-tools

Tools for AIE2P, the vector core of the NPU in AMD's Ryzen AI processors (Strix Point, Strix Halo, Krackan):

- a **simulator** of the core, exact to the bit and to the cycle on everything it was compared with,
- a **disassembler** and an encoder for all 901 forms of the instruction set,
- a **diagnosis** of programs, transactions and kernel logs: what the hardware answers with an error, or never finishes,
- **checks** that compare the NPU of your computer with the [documentation of the instruction set](https://artlite-project.github.io/isa/).

Python 3.12 and numpy are all they need. Only the checks need an NPU.

```bash
pip install git+https://github.com/artlite-project/art-tools
```

## On the command line

```bash
art-tools decode core_0_2.elf          # the bundles of a core's program: address, bytes, instructions
art-tools decode "c0 03"               # or of some bytes
art-tools sim core_0_2.elf             # runs it: cycles, waits for memory banks, registers at the end
art-tools diagnose core_0_2.elf        # what it does wrong: a lock that nobody releases, a load outside of memory
art-tools diagnose insts.bin           # the same for a transaction, the program of the array's controller
art-tools check --quick                # compares your NPU with the documentation
```

## Checking your NPU

The documentation and the simulator were measured on one chip, a Ryzen AI Max+ 395 (Strix Halo). **Strix Point and Krackan have not been tested**, and an edition of the core may well
differ: a more precise `vtanh`, another latency, another rounding. One difference is known: on Krackan the integer multiplier's mode `0,0,0` (int8 x int4) gives
[other results](https://artlite-project.github.io/isa/aie2p/instructions/vmul/#modes-that-no-intrinsic-uses) than the simulator, which computes what Strix Halo does. `art-tools check` finds out:

```bash
art-tools check --list                 # the parts and the fact that each one shows
art-tools check --quick                # fewer tests of each kind: 5 to 9 minutes on a Strix Halo
art-tools check --json report.json     # all tests: 45 minutes
```

Please attach `report.json` to an issue, whatever it says; "equal" on a chip that nobody tested is news. It holds the name of the chip, the versions of firmware and driver and the
results, and no names, paths or addresses of your computer.

What it needs: Linux with the `amdxdna` driver (the kernel's own, tested with those of Linux 7.0 and 7.3, or the module of [xdna-driver](https://github.com/amd/xdna-driver), tested with 0.19)
and the right to open `/dev/accel/accel0`, usually the group `render`. The kernel's own driver does not read tile registers, so two parts are skipped there. Any power mode will do. It does
not need root, XRT or a compiler. Close other programs that use the NPU, and leave the GPU idle: heavy load on both at once has
reset a Strix Halo.

Every dispatch is far below the 2 seconds after which the driver resets a context. Reads of tile registers through the driver can stop the NPU's firmware until a reboot
if the address belongs to no register; the client refuses every address that is not on its list.

## As a library

```python
import numpy as np
from arttools import isa
from arttools.sim.pipeline import Core

code = isa.program([
    [isa.I("LDA_dms_lda_idx_imm", dst="r0", ptr="p0", imm=0)],   # lda r0, [p0, #0]
    [isa.I("ADD_add_r_ri", d0="r1", s0="r0", imm=1)],            # add r1, r0, #1: too early, r0 still has its old value
    [], [], [], [], [],
    [isa.I("ADD_add_r_ri", d0="r2", s0="r0", imm=1)],            # add r2, r0, #1: seven cycles after the load, its result is there
])
memory = np.zeros((3, 1 << 16), np.uint8)                        # three data sets, 64 KB each: they run side by side
memory[:, 0] = 10, 20, 30
core = Core(code, memory).run(until=len(code))
print(isa.state.get(core.s, "r1", np.uint32))                    # [1 1 1]
print(isa.state.get(core.s, "r2", np.uint32))                    # [11 21 31]
```

| package | imports | holds |
|---|---|---|
| `arttools.isa` | - | instructions, registers, encoder and decoder, the ports that instructions share, the tiles' address map, transactions |
| `arttools.npu` | `isa` | a client for the driver, and a rig that runs small programs on all 32 cores |
| `arttools.sim` | `isa` | what each instruction computes, pipeline, memory banks, locks, streams, cascades, the tile |
| `arttools.checks` | all | the comparison with the hardware |

`arttools/isa/data` is a copy of the data of [artlite-project/isa](https://github.com/artlite-project/isa); a correction belongs there.

## Licence

Apache-2.0 WITH LLVM-exception. [NOTICE](NOTICE) names the works whose data or code is included.
