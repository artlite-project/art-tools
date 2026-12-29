"""The reserved size code 3 of the vector add / compare unit (the documentation, ``core/undocumented.md``). The adder splits its carries at 16 bits; the
per-byte select takes byte 0 of every 32 bits from a constant 0, byte 1 from the 16-bit comparison, bytes 2 and 3 from the
32-bit one: what a one-hot size decoder with no output set gives each multiplexer."""

import re

import numpy as np

from .machine import op


def flag(a: np.ndarray, b: np.ndarray, sign: np.ndarray) -> np.ndarray:
    """uint8 [n, 64] a, b -> bool [n, 64]: a < b as size code 3 selects it; sign [n]: signed comparison."""
    def lt(u: type, s: type) -> np.ndarray:
        k = np.dtype(u).itemsize
        return np.repeat(np.where(sign[:, None] != 0, a.view(s) < b.view(s), a.view(u) < b.view(u)), k, 1)
    h, w = lt(np.uint16, np.int16), lt(np.uint32, np.int32)
    lane = np.arange(64) % 4
    return np.where(lane == 0, False, np.where(lane == 1, h, w))


NAMES = [f"{n}_sz3_vaddSign{s}" for n in ("VABS_GTZ", "VSUB_LT", "VSUB_GE", "VMAXDIFF_LT", "VMIN_GE", "VMAX_LT") for s in "01"]


@op("VSEL_sz3", "VADDSUB_sz3", "VBNEG_LTZ_sz3", "VNEG_GTZ_sz3", *NAMES)
def size3(m, i):
    b = m.get(i.s2, np.uint8)
    a = m.get(i.s1, np.uint8) if hasattr(i, "s1") else np.zeros_like(b)
    kind = re.sub(r"_sz3.*", "", i.name)
    sign = m.get(f"vaddSign{i.name[-1]}") if "vaddSign" in i.name else np.zeros(m.n)
    diff = (a.view(np.uint16) - b.view(np.uint16)).view(np.uint8)
    lt = flag(a, b, sign)
    m[i.d] = {"VSEL": lambda: a, "VADDSUB": lambda: (a.view(np.uint16) + b.view(np.uint16)).view(np.uint8),
              "VBNEG_LTZ": lambda: ~b, "VNEG_GTZ": lambda: diff, "VSUB_LT": lambda: diff, "VSUB_GE": lambda: diff,
              "VMAXDIFF_LT": lambda: np.where(lt, 0, diff), "VMIN_GE": lambda: np.where(lt | (LANE0), a, b),
              "VMAX_LT": lambda: np.where(lt, b, a), "VABS_GTZ": lambda: np.where(lt, b, diff)}[kind]()


LANE0 = np.arange(64) % 4 == 0
