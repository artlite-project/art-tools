"""Simulation in many processes: a part keeps the NPU for one batch at a time and simulates on all cores of the processor meanwhile."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from ..sim import machine


def spread[T, U](f: Callable[[T], U], jobs: Iterable[T], *, workers: int | None = None) -> Iterator[U]:
    """``map(f, jobs)`` over processes that have the simulator loaded; f and the jobs are pickled, so f is a function of a module."""
    jobs = list(jobs)
    n = min(workers or os.cpu_count() or 1, len(jobs))
    if n <= 1:
        machine.load_all()
        yield from map(f, jobs)
        return
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # (a process per core of the processor; numpy's own threads would only get in their way)
    context = get_context("forkserver")
    context.set_forkserver_preload(["arttools.checks.cases", "arttools.checks.fuzz", "arttools.npu.harness", "arttools.sim.pipeline"])
    with ProcessPoolExecutor(n, mp_context=context, initializer=machine.load_all) as pool:
        yield from pool.map(f, jobs)
