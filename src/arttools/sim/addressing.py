"""AIE2P's address generation, shared by the scalar loads and stores and by the vector ones.

A pointer is 20 bits and every sum wraps modulo 2**20. A post-modify form accesses memory at the old pointer and then
advances it by a modifier (``m`` register or immediate, in bytes). The 2D and 3D forms choose the modifier by counters:

    2D, one register set k (the asm's dk = mk, dnk, djk, dck):
        if dck < dnk:  ptr += djk;  dck += 1          # a step inside the dimension
        else:          ptr += mk;   dck = 0           # the dimension's end
    3D, the sets k and j = k + 4:
        if dck < dnk:    ptr += djk;  dck += 1
        elif dcj < dnj:  ptr += djj;  dck = 0;  dcj += 1
        else:            ptr += mk;   dck = dcj = 0   # (mj is not used)

``dn`` holds a dimension's size minus one; size and counter are compared as unsigned 20-bit numbers.
``next_2d`` and ``next_3d`` are the pure rules on arrays; ``advance_1d``, ``advance_2d`` and ``advance_3d`` apply them to
a ``machine.Machine``. An instruction computes its access address from the old pointer, then calls one of these, then writes
its loaded value."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .machine import Machine

MASK = 0xFFFFF  # (a pointer and a counter: 20 bits)


def next_2d(ptr: np.ndarray, *, mod: np.ndarray, size: np.ndarray, stride: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pointer, counter) after a 2D step; all int64 [n], size and count as their unsigned 20 bits."""
    inside = count < size
    return (ptr + np.where(inside, stride, mod)) & MASK, np.where(inside, count + 1, 0)


def next_3d(ptr: np.ndarray, *, mod: np.ndarray, size: np.ndarray, stride: np.ndarray, count: np.ndarray, size2: np.ndarray,
            stride2: np.ndarray, count2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pointer, inner counter, outer counter) after a 3D step; sizes and counters as their unsigned 20 bits."""
    inside = count < size
    inside2 = ~inside & (count2 < size2)
    step = np.where(inside, stride, np.where(inside2, stride2, mod))
    c1 = np.where(inside, count + 1, 0)
    c2 = np.where(inside, count2, np.where(inside2, count2 + 1, 0))
    return (ptr + step) & MASK, c1, c2


def _get(m: Machine, reg: str) -> np.ndarray:
    return m.get(reg).astype(np.int64)


def pointer(m: Machine, ptr: str) -> np.ndarray:
    return _get(m, ptr) & MASK


def advance_1d(m: Machine, ptr: str, mod: str | int) -> None:
    """ptr += mod: a modifier register's name or an immediate in bytes."""
    m[ptr] = (pointer(m, ptr) + (_get(m, mod) if isinstance(mod, str) else mod)) & MASK


def advance_2d(m: Machine, ptr: str, d: str) -> None:
    """d: the set's name ("d0" .. "d7")."""
    k = int(d[1])
    p, c = next_2d(pointer(m, ptr), mod=_get(m, f"m{k}"), size=_get(m, f"dn{k}") & MASK, stride=_get(m, f"dj{k}"), count=_get(m, f"dc{k}") & MASK)
    m[ptr] = p
    m[f"dc{k}"] = c


def advance_3d(m: Machine, ptr: str, d: str) -> None:
    """d: the pair's name ("d0_3d" .. "d3_3d": the sets k and k + 4)."""
    k = int(d[1])
    j = k + 4
    p, c1, c2 = next_3d(pointer(m, ptr), mod=_get(m, f"m{k}"), size=_get(m, f"dn{k}") & MASK, stride=_get(m, f"dj{k}"), count=_get(m, f"dc{k}") & MASK,
                        size2=_get(m, f"dn{j}") & MASK, stride2=_get(m, f"dj{j}"), count2=_get(m, f"dc{j}") & MASK)
    m[ptr] = p
    m[f"dc{k}"] = c1
    m[f"dc{j}"] = c2
