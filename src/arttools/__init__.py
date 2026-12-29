"""Tools for AMD's AIE2P, the core of the NPUs in Ryzen AI processors (Strix Point, Strix Halo, Krackan).

    arttools.isa      instructions, registers, the tile's address map, transactions: imports nothing else of the package
    arttools.npu      runs programs on the NPU (Linux): imports isa
    arttools.sim      the simulator: imports isa
    arttools.checks   compares the NPU with the simulator and the data: imports the other three"""
