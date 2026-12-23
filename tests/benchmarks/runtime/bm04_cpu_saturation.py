"""BM-04 CPU saturation: many agents of one workflow taking turns with memory on.

Real embedding model.  N agents each take ``turns`` turns at the same time (one thread per
agent); the model answers after a short fixed time so memory work dominates.  Reported per N:
throughput, turn latency, the highest number of ``prepare`` calls running at once (callers inside it, and those
doing work, i.e. past the CPU permit) against the
CPUs the process may use (``cpu_eff``), and how often vector search was skipped because all
query slots were busy (the silent keyword-only fallback that MEMCHG-1 replaces; there is no
counter for it in the SDK, so this wraps ``_start_vector_query`` of the store, in the
benchmark only).
"""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import AgentNode, MaintenanceConfig, MemoryConfig, Workflow

MODEL_S = 0.02


class _Gauge:
    """Counts concurrent entries and the peak."""

    def __init__(self):
        self.lock, self.now, self.peak = threading.Lock(), 0, 0

    def enter(self):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)

    def leave(self):
        with self.lock:
            self.now -= 1


def _one_run(n: int, turns: int) -> dict:
    config = MemoryConfig(durable=False, maintenance=MaintenanceConfig(enabled=False))
    wf = Workflow("bm04", memory=config)
    for i in range(n):
        AgentNode(wf, f"A{i}", role="r", llm=fixed_latency_llm(MODEL_S, with_state=True))
    store = wf.memory_store
    gauge, working, skipped = _Gauge(), _Gauge(), {"count": 0, "queries": 0}
    original_query = store._start_vector_query

    def counting_query(*args, **kwargs):
        skipped["queries"] += 1
        result = original_query(*args, **kwargs)
        if result is None:                       # an embedder exists, so None means "busy"
            skipped["count"] += 1
        return result
    store._start_vector_query = counting_query

    for i in range(n):
        memory = wf.agent_states[f"A{i}"].memory
        original_prepare = memory.prepare

        def prepare(*a, _orig=original_prepare, **k):
            gauge.enter()
            try:
                return _orig(*a, **k)
            finally:
                gauge.leave()
        memory.prepare = prepare

        original_inner = memory._prepare            # inside the CPU permit, when there is one

        def inner(*a, _orig=original_inner, **k):
            working.enter()
            try:
                return _orig(*a, **k)
            finally:
                working.leave()
        memory._prepare = inner

    for i in range(n):                           # one turn each, before timing: model, tables
        wf.send(f"A{i}", "warm up the store")

    latencies, lock = [], threading.Lock()

    def agent(i: int) -> None:
        for t in range(turns):
            start = time.perf_counter()
            wf.send(f"A{i}", f"turn {t}: what is known about tariffs on item {i}-{t}?")
            with lock:
                latencies.append(time.perf_counter() - start)

    with h.Probe() as probe, ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(agent, range(n)))
    store.flush()
    fallbacks = store.vector_fallbacks()         # busy, too slow or failed: every keyword-only answer
    wf.close_sync()
    return {"vector_fallbacks": fallbacks, "wall_s": probe.wall, "cpu_s": probe.cpu, "latencies": latencies,
            "peak_prepare": gauge.peak, "peak_working": working.peak, "vector_skipped": skipped["count"],
            "vector_queries": skipped["queries"], "rss_bytes": probe.rss}


def run(reps: int = 5, quick: bool = False) -> dict:
    from motif_ai.core.embedding import default_embedder
    from motif_ai.runtime.resources import discover
    default_embedder()
    cpu_eff = discover().cpu_eff
    sizes = [1, 4] if quick else sorted({1, 2, 4, 8, 16, max(2, cpu_eff * 2)})
    turns = 3 if quick else 10
    variants, summary = {}, {}
    with h.scratch_data_dir():
        for n in sizes:
            items = h.interleave({"baseline": lambda n=n: _one_run(n, turns)}, reps)["baseline"]
            total = n * turns
            throughput = [total / r["wall_s"] for r in items]
            lat = h.summarize_ms([x for r in items for x in r["latencies"]])
            variants.setdefault("baseline", {})[str(n)] = {
                "turns_per_s_per_rep": throughput, "turn_latency": lat,
                "cpu_s_per_rep": [r["cpu_s"] for r in items],
                "cpu_utilisation_per_rep": [r["cpu_s"] / r["wall_s"] for r in items],
                "peak_concurrent_prepare": max(r["peak_prepare"] for r in items),
                "peak_prepare_working": max(r["peak_working"] for r in items),
                "vector_skipped_per_rep": [r["vector_skipped"] for r in items],
                "vector_queries_per_rep": [r["vector_queries"] for r in items],
                "vector_fallbacks_per_rep": [r["vector_fallbacks"] for r in items],
                "peak_rss_bytes": max(r["rss_bytes"] for r in items)}
            summary[f"BM-04 N={n} throughput"] = {"value": h.median(throughput),
                                                  "unit": "turns/s", "gate": None}
            summary[f"BM-04 N={n} turn p50"] = {"value": lat["p50_ms"], "unit": "ms", "gate": None}
            summary[f"BM-04 N={n} peak concurrent prepare"] = {
                "value": float(max(r["peak_prepare"] for r in items)), "unit": f"of {cpu_eff} cpu",
                "gate": None}
            summary[f"BM-04 N={n} peak prepare doing work"] = {
                "value": float(max(r["peak_working"] for r in items)), "unit": f"of {cpu_eff} cpu",
                "gate": None}
            summary[f"BM-04 N={n} vector searches skipped (median)"] = {
                "value": h.median([r["vector_skipped"] for r in items]), "unit": "count",
                "gate": None}
            summary[f"BM-04 N={n} vector fallbacks (median)"] = {
                "value": h.median([r["vector_fallbacks"] for r in items]), "unit": "count",
                "gate": None}
    return h.make_result("BM-04", "CPU saturation, memory on",
                         {"agents": sizes, "turns_per_agent": turns, "model_latency_s": MODEL_S,
                          "cpu_eff": cpu_eff, "reps": reps}, variants, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
