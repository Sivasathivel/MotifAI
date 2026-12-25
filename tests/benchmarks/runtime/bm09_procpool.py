"""BM-09 process pool: is a CPU-bound service callable a real bottleneck on threads?

Measurement only: nothing of the runtime is involved.  A pure-Python callable (``burn``: a fixed
amount of work, about 50 ms of CPU on one core; it is counted in work, not in wall time, so threads
that share the GIL really slow each other) is run ``CPUS`` at a time on a thread pool and on a spawn-context process pool
(workers started and warmed before timing; the cost of starting them is reported apart).  Three
scenarios, each reported for ``threads`` and ``processes``:

* ``batch``: wall time of ``CPUS`` concurrent callables (what a loop of service calls costs);
* ``payload``: the same with a 1 MiB argument and result (what the pickling costs);
* ``starve``: the latency of short I/O-like waits (``IO_S`` of sleep, as an agent waiting for a
  model does) in this process while ``CPUS`` callables run in the background (what a CPU-bound
  service does to every other turn of the process).

Reported per repetition and as the median; ``speedup`` is threads / processes.  No gate until a
baseline exists (spec 19).
"""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any, Dict, List

from tests.benchmarks.runtime import harness as h

UNIT = 20_000            # loop iterations of one unit of work (about 1.2 ms on an Apple M-series core)
UNITS = 40               # one callable is UNITS units: about 50 ms of CPU
IO_S = 0.02
PAYLOAD = 1 << 20


def burn(units: int = UNITS, data: bytes = b"") -> bytes:
    """A fixed amount of pure-Python CPU work (holds the GIL the whole time)."""
    n = 0
    for _ in range(units):
        for i in range(UNIT):
            n += i * i
    return data


def serial_s() -> float:
    """One callable on one core, for the record."""
    started = time.perf_counter()
    burn()
    return time.perf_counter() - started


def _cpus() -> int:
    return max(2, min(8, os.cpu_count() or 2))


class _OwnPool:
    """The runtime's pool (``motif_ai.runtime.procpool``), driven the way the runtime drives it: a
    calling thread per call.  Only ``submit``, ``map`` and ``shutdown`` (what the benchmark uses)."""

    def __init__(self, workers: int) -> None:
        from motif_ai.runtime.procpool import ProcessPool
        self._pool = ProcessPool(workers, grace_s=5)
        self._threads = ThreadPoolExecutor(workers * 4)

    def submit(self, fn, *args):
        return self._threads.submit(self._pool.run, "bm09", fn, args, {})

    def map(self, fn, items):
        return [f.result() for f in [self.submit(fn, i) for i in items]]

    def shutdown(self) -> None:
        self._threads.shutdown()
        self._pool.close()


def _pool(kind: str, workers: int):
    if kind == "threads":
        return ThreadPoolExecutor(workers)
    if kind == "own":
        return _OwnPool(workers)
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


def per_call_ms(kind: str, calls: int = 300) -> float:
    """Round trip of a no-work call on a warm single-worker pool: the fixed cost per dispatch."""
    pool = _pool(kind, 1)
    try:
        _warm(pool, 1)
        started = time.perf_counter()
        for _ in range(calls):
            pool.submit(burn, 0, b"").result()
        return (time.perf_counter() - started) * 1000 / calls
    finally:
        pool.shutdown()


def _warm(pool, workers: int) -> float:
    started = time.perf_counter()
    list(pool.map(burn, [0] * (workers * 2)))
    return time.perf_counter() - started


def _batch(pool, workers: int, data: bytes) -> float:
    started = time.perf_counter()
    futures = [pool.submit(burn, UNITS, data) for _ in range(workers)]
    for f in futures:
        f.result()
    return time.perf_counter() - started


def _starve(pool, workers: int, probes: int) -> List[float]:
    """Delay beyond IO_S of ``probes`` waits made in this process while ``workers`` callables
    run back to back in the pool."""
    stop = threading.Event()

    def feeder() -> None:
        while not stop.is_set():
            pool.submit(burn, UNITS, b"").result()
    feeders = [threading.Thread(target=feeder) for _ in range(workers)]
    for t in feeders:
        t.start()
    time.sleep(0.1)
    out: List[float] = []
    for _ in range(probes):
        started = time.perf_counter()
        time.sleep(IO_S)
        out.append(time.perf_counter() - started - IO_S)
    stop.set()
    for t in feeders:
        t.join()
    return out


def _one(kind: str, reps_inner: int, probes: int) -> Dict[str, Any]:
    workers = _cpus()
    pool = _pool(kind, workers)
    try:
        start_cost = _warm(pool, workers)
        batch = [_batch(pool, workers, b"") for _ in range(reps_inner)]
        data = os.urandom(PAYLOAD)
        payload = [_batch(pool, workers, data) for _ in range(reps_inner)]
        starve = _starve(pool, workers, probes)
    finally:
        pool.shutdown()
    return {"start_s": start_cost, "batch": batch, "payload": payload, "starve": starve,
            "workers": workers}


def run(reps: int = 5, quick: bool = False) -> Dict[str, Any]:
    inner, probes = (3, 10) if quick else (10, 40)
    runs = h.interleave({k: (lambda k=k: _one(k, inner, probes)) for k in ("threads", "processes", "own")},
                        reps)
    variants: Dict[str, Any] = {}
    for kind, items in runs.items():
        variants[kind] = {
            "workers": items[0]["workers"],
            "start_s_per_rep": [r["start_s"] for r in items],
            "batch": h.summarize_ms([x for r in items for x in r["batch"]]),
            "batch_p50_ms_per_rep": [h.percentile([x * 1000 for x in r["batch"]], 50) for r in items],
            "payload": h.summarize_ms([x for r in items for x in r["payload"]]),
            "payload_p50_ms_per_rep": [h.percentile([x * 1000 for x in r["payload"]], 50) for r in items],
            "io_delay": h.summarize_ms([x for r in items for x in r["starve"]]),
            "io_delay_p50_ms_per_rep": [h.percentile([x * 1000 for x in r["starve"]], 50) for r in items],
        }
    t, p, o = variants["threads"], variants["processes"], variants["own"]
    percall = {k: h.median([per_call_ms(k) for _ in range(3 if quick else 5)]) for k in ("processes", "own")}
    ratio = lambda a, b: h.median([x / y for x, y in zip(a, b)])           # noqa: E731
    summary = {
        "BM-09 batch p50, threads": {"value": h.median(t["batch_p50_ms_per_rep"]), "unit": "ms", "gate": None},
        "BM-09 batch p50, processes": {"value": h.median(p["batch_p50_ms_per_rep"]), "unit": "ms", "gate": None},
        "BM-09 batch speedup (threads/processes)": {
            "value": ratio(t["batch_p50_ms_per_rep"], p["batch_p50_ms_per_rep"]), "unit": "x", "gate": None},
        "BM-09 1 MiB payload speedup": {
            "value": ratio(t["payload_p50_ms_per_rep"], p["payload_p50_ms_per_rep"]), "unit": "x", "gate": None},
        "BM-09 other turns' extra delay p50, threads": {
            "value": h.median(t["io_delay_p50_ms_per_rep"]), "unit": "ms", "gate": None},
        "BM-09 other turns' extra delay p50, processes": {
            "value": h.median(p["io_delay_p50_ms_per_rep"]), "unit": "ms", "gate": None},
        "BM-09 batch p50, own pool": {"value": h.median(o["batch_p50_ms_per_rep"]), "unit": "ms", "gate": None},
        "BM-09 batch, own pool vs executor": {
            "value": ratio(o["batch_p50_ms_per_rep"], p["batch_p50_ms_per_rep"]), "unit": "x", "gate": None},
        "BM-09 1 MiB payload, own pool vs executor": {
            "value": ratio(o["payload_p50_ms_per_rep"], p["payload_p50_ms_per_rep"]), "unit": "x", "gate": None},
        "BM-09 other turns' extra delay p50, own pool": {
            "value": h.median(o["io_delay_p50_ms_per_rep"]), "unit": "ms", "gate": None},
        "BM-09 per-call round trip, executor": {"value": percall["processes"], "unit": "ms", "gate": None},
        "BM-09 per-call round trip, own pool": {"value": percall["own"], "unit": "ms", "gate": None},
        "BM-09 pool start and warm-up, own pool": {
            "value": h.median(o["start_s_per_rep"]) * 1000, "unit": "ms", "gate": None},
        "BM-09 pool start and warm-up, processes": {
            "value": h.median(p["start_s_per_rep"]) * 1000, "unit": "ms", "gate": None}}
    return h.make_result("BM-09", "Process pool: CPU-bound callables on threads and on processes",
                         {"cpus_used": t["workers"], "units": UNITS, "unit_iterations": UNIT, "serial_s": serial_s(), "io_s": IO_S,
                          "payload_bytes": PAYLOAD, "reps": reps, "inner": inner, "probes": probes,
                          "gate": "none until a baseline exists"}, variants, summary)
