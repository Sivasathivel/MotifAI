"""Sizing of the embedder and of vector search from the host's CPUs (MEMCHG-1, MEMCHG-4).

The numbers come from measurements of the bundled embedder on one host (8 CPUs, arm64): its
throughput stops growing at 2-4 concurrent queries, and more ONNX threads than about half the
CPUs lose throughput to oversubscription (8 threads on 8 CPUs ran at half the speed of 3-4).
So the budget is the CPU permits (the CPUs minus the reserve, section 10.3), less whatever the
host was already busy with when the run started:

* ``threads = clamp(available // 2, 1, 4)`` ONNX threads for the embedder;
* ``slots   = max(2, available // threads)`` vector searches at once, shared by every store.

The load deduction is a margin, not a guarantee: it is the 1-minute load average at launch,
skipped where it does not exist (Windows) or does not describe this process's CPUs (a cgroup
CPU quota), and never more than half of the permits.  Waiting searches are bounded by
``vector_timeout``, so a busy host costs a fallback to keywords, not a failure.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

from motif_ai.runtime.resources import Resources, cpu_permits


def launch_load(resources: Resources, permits: int) -> int:
    """CPUs already busy at launch (whole CPUs, at most half the permits), 0 when unknown."""
    if resources.cpu_quota is not None:
        return 0                    # host load says nothing about a CPU-limited container
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):
        return 0
    return max(0, min(int(round(load)), permits // 2))


def embedder_threads(available: int) -> int:
    return max(1, min(4, available // 2))


def vector_slots(available: int, threads: int) -> int:
    return max(2, available // max(1, threads))


def cpu_permit_count(resources: Resources, cpu_reserve="auto", *, setting="auto",
                     load: Optional[int] = None) -> Optional[int]:
    """How many turns may do CPU work at once: the CPU permits less the CPUs busy at launch
    (never below 1); an explicit number wins; ``"off"`` is ``None`` (no limit)."""
    if setting == "off":
        return None
    if setting != "auto":
        return int(setting)
    permits = cpu_permits(resources.cpu_eff, cpu_reserve)
    busy = launch_load(resources, permits) if load is None else load
    return max(1, permits - busy)


def plan(resources: Resources, cpu_reserve="auto", *, threads="auto", slots="auto",
         load: Optional[int] = None) -> Tuple[int, int, int]:
    """``(embedder threads, vector slots, busy CPUs deducted)``; an explicit ``threads`` or
    ``slots`` wins over the computed value."""
    permits = cpu_permits(resources.cpu_eff, cpu_reserve)
    busy = launch_load(resources, permits) if load is None else load
    available = max(1, permits - busy)
    n_threads = embedder_threads(available) if threads == "auto" else int(threads)
    n_slots = vector_slots(available, n_threads) if slots == "auto" else int(slots)
    return n_threads, n_slots, busy
