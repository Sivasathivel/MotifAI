"""BM-02 turn overhead: memory on, concurrency 1 (baseline for NFR-PERF-02).

Real default embedding model (``motif-ai-model-bge-small``).  Two variants run interleaved: a
durable store (file database and journal) and an in-memory store (``durable=False``).  The
model answers instantly, so the numbers are the memory cost of a turn.  Maintenance is off so a
background compaction cannot land in a sample.
"""

from __future__ import annotations

import sys

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import AgentNode, MaintenanceConfig, MemoryConfig, Workflow

TOPICS = ["tariffs on steel", "the shipping schedule", "a quarterly budget review",
          "customer refund policy", "vendor contract renewal", "the warehouse inventory"]


def _one_run(durable: bool, ops: int) -> dict:
    config = MemoryConfig(durable=durable, maintenance=MaintenanceConfig(enabled=False))
    wf = Workflow("bm02", memory=config)
    AgentNode(wf, "A", role="r", llm=fixed_latency_llm(0.0, with_state=True))
    wf.memory_store                                  # open the store before timing the first turn
    with h.Probe() as probe:
        latencies = h.time_ops(
            lambda i: wf.send("A", f"turn {i}: what do we know about {TOPICS[i % len(TOPICS)]}?"),
            ops)
    wf.memory_store.flush()
    wf.close_sync()
    return {"latencies": latencies, "cpu_s": probe.cpu, "threads": probe.threads,
            "rss_bytes": probe.rss}


def run(reps: int = 5, quick: bool = False) -> dict:
    from motif_ai.core.embedding import default_embedder
    default_embedder()                               # load the model once, outside every sample
    ops = 40 if quick else 150
    with h.scratch_data_dir():
        runs = h.interleave({"durable": lambda: _one_run(True, ops),
                             "in_memory": lambda: _one_run(False, ops)}, reps)
    variants, summary = {}, {}
    for name, items in runs.items():
        split = [h.cold_warm(r["latencies"]) for r in items]
        warm = h.summarize_ms([x for r in items for x in r["latencies"][h.WARM_AFTER:]])
        variants[name] = {"cold_ms_per_rep": [s["cold_ms"] for s in split], "warm": warm,
                          "cpu_s_per_rep": [r["cpu_s"] for r in items],
                          "peak_rss_bytes": max(r["rss_bytes"] for r in items),
                          "threads": max(r["threads"] for r in items)}
        summary[f"BM-02 {name} warm p50"] = {"value": warm["p50_ms"], "unit": "ms", "gate": "p50"}
        summary[f"BM-02 {name} warm p95"] = {"value": warm["p95_ms"], "unit": "ms", "gate": "p95"}
    return h.make_result("BM-02", "Turn overhead, memory on, concurrency 1",
                         {"ops_per_rep": ops, "reps": reps, "model_latency_s": 0.0,
                          "maintenance": "off"}, variants, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
