"""BM-03 I/O concurrency: N agents answering in parallel, memory off (baseline for NFR-PERF-03
and the ``send_async`` cap, BUG-1).

Each of N agents of one workflow is asked once, all at the same time, by a model that takes
``latency`` seconds.  Ideal wall time is ``latency``; ``ratio`` is wall / ideal.  Variants:
``threads`` (one thread per agent calling ``send``) and ``send_async`` (``asyncio.gather``).  The
runtime column is empty until milestone M2.
"""

from __future__ import annotations

import asyncio
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import AgentNode, Workflow

LATENCY_S = 0.2


def _build(n: int) -> Workflow:
    wf = Workflow("bm03", memory=None)
    for i in range(n):
        AgentNode(wf, f"A{i}", role="r", llm=fixed_latency_llm(LATENCY_S))
    return wf


def _threads(n: int) -> dict:
    wf = _build(n)
    wf.send("A0", "warm up")
    with h.Probe() as probe, ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(lambda i: wf.send(f"A{i}", "q"), range(n)))
    wf.close_sync()
    return {"wall_s": probe.wall, "cpu_s": probe.cpu}


def _async(n: int) -> dict:
    wf = _build(n)
    wf.send("A0", "warm up")

    async def main():
        await asyncio.gather(*(wf.send_async(f"A{i}", "q") for i in range(n)))

    with h.Probe() as probe:
        asyncio.run(main())
    wf.close_sync()
    return {"wall_s": probe.wall, "cpu_s": probe.cpu}


def run(reps: int = 5, quick: bool = False) -> dict:
    sizes = [1, 4, 24, 48] if quick else [1, 2, 4, 8, 16, 24, 32, 48, 64, 128]
    variants, summary = {}, {}
    with h.scratch_data_dir():
        for n in sizes:
            runs = h.interleave({"threads": lambda n=n: _threads(n),
                                 "send_async": lambda n=n: _async(n)}, reps)
            for name, items in runs.items():
                walls = [r["wall_s"] for r in items]
                ratio = h.median(walls) / LATENCY_S
                variants.setdefault(name, {})[str(n)] = {
                    "wall_s_per_rep": walls, "wall_ms": h.summarize_ms(walls),
                    "ratio_to_ideal": ratio, "cpu_s_per_rep": [r["cpu_s"] for r in items]}
                summary[f"BM-03 {name} N={n} ratio to ideal"] = {
                    "value": ratio, "unit": "x", "gate": None}
                summary[f"BM-03 {name} N={n} wall p50"] = {
                    "value": h.median(walls) * 1000.0, "unit": "ms", "gate": "p50"}
    return h.make_result("BM-03", "I/O concurrency, memory off",
                         {"agents": sizes, "model_latency_s": LATENCY_S, "reps": reps},
                         variants, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
