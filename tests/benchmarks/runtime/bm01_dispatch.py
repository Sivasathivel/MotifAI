"""BM-01 dispatch overhead: memory off, trivial op (baseline for NFR-PERF-01).

Measures the SDK's own per-``send()`` cost with a model that answers instantly, so what is left
is the framework.  The runtime column is empty until milestone M2.
"""

from __future__ import annotations

import sys

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import AgentNode, Workflow


def _one_run(ops: int) -> dict:
    wf = Workflow("bm01", memory=None)
    AgentNode(wf, "A", role="r", llm=fixed_latency_llm(0.0))
    with h.Probe() as probe:
        latencies = h.time_ops(lambda i: wf.send("A", f"question {i}"), ops)
    wf.close_sync()
    return {"latencies": latencies, "cpu_s": probe.cpu, "wall_s": probe.wall,
            "threads": probe.threads, "rss_bytes": probe.rss}


def run(reps: int = 5, quick: bool = False) -> dict:
    ops = 60 if quick else 400
    with h.scratch_data_dir():
        runs = h.interleave({"baseline": lambda: _one_run(ops)}, reps)["baseline"]
    split = [h.cold_warm(r["latencies"]) for r in runs]
    warm_all = [x for r in runs for x in r["latencies"][h.WARM_AFTER:]]
    warm = h.summarize_ms(warm_all)
    variants = {"baseline": {
        "cold_ms_per_rep": [s["cold_ms"] for s in split],
        "warm": warm,
        "cpu_s_per_rep": [r["cpu_s"] for r in runs],
        "peak_rss_bytes": max(r["rss_bytes"] for r in runs),
        "threads": max(r["threads"] for r in runs)}}
    summary = {
        "BM-01 baseline warm p50": {"value": warm["p50_ms"], "unit": "ms", "gate": "p50"},
        "BM-01 baseline warm p95": {"value": warm["p95_ms"], "unit": "ms", "gate": "p95"},
        "BM-01 baseline cold median": {"value": h.median([s["cold_ms"] for s in split]),
                                       "unit": "ms", "gate": None}}
    return h.make_result("BM-01", "Dispatch overhead, memory off, trivial op",
                         {"ops_per_rep": ops, "reps": reps, "model_latency_s": 0.0},
                         variants, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
