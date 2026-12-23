"""BM-06 provenance cost: capture off, refs and full (NFR-PERF-05: full adds <= 0.5 ms p50 per turn).

Memory on, an in-memory store, the real default embedding model, and an instant model, so the
numbers are the memory cost of a turn plus the cost of recording it.  Recording is a
``ProvenanceRecorder`` on a run store in the scratch folder, as ``motif-ai run`` installs it; the
writer thread runs while the next turns do, so its competition for the interpreter is in the
numbers.  Nothing is cut: the largest input is recorded whole, as it is in a real run.

The cost of a capture mode is, per repetition, the warm p50 of that mode minus the warm p50 of
``off`` measured in the same repetition (variants alternate, so the machine drifts the same way
under both); the figure reported is the median of those differences.  Three operations are
measured (``send``, ``send_async``, a service call) at three input sizes, and ``send`` once more
with a 50 ms model (``send_50ms``, short input only).  The gate (NFR-PERF-05, decided by the
project owner) is ``send_50ms``: a turn that waits for its model, as real ones do, leaves the CPU
free for the writer thread.  With an instant model nothing is free and the writer's work is
paid in full; that case is reported, with its noise, but not gated.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from typing import Any, Callable, Dict, List

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import AgentNode, MaintenanceConfig, MemoryConfig, ServiceNode, Workflow

LIMIT_MS = 0.5                                       # NFR-PERF-05
CAPTURES = ("off", "refs", "full")
SIZES = {"short": 120, "8KB": 8 * 1024, "64KB": 64 * 1024}      # characters of one input
OPERATIONS = ("send", "send_async", "service", "send_50ms")
MODEL_LATENCY_S = {"send_50ms": 0.05}              # the others answer at once
TOPICS = ["tariffs on steel", "the shipping schedule", "a quarterly budget review",
          "customer refund policy", "vendor contract renewal", "the warehouse inventory"]


def _text(i: int, size: int) -> str:
    head = f"turn {i}: what do we know about {TOPICS[i % len(TOPICS)]}? "
    return (head + "detail " * (size // 7 + 1))[:max(size, len(head))]


class _Recording:
    """A recorder on a run store of its own, or nothing (``off``)."""

    def __init__(self, capture: str, folder: str, tag: str) -> None:
        self.recorder = self.store = None
        if capture == "off":
            return
        from motif_ai.runtime.provenance import ProvenanceRecorder
        from motif_ai.runtime.redact import build_redactor
        from motif_ai.runtime.runstore import RunStore
        self.store = RunStore(os.path.join(folder, f"{tag}.db"))
        self.store.begin_run(run_id=tag, application_id="bm06", argv=["bm06"], code_hash=None,
                             config={}, host={})
        self.recorder = ProvenanceRecorder(self.store, tag, build_redactor(), capture)
        self.recorder.install()

    def finish(self) -> Dict[str, Any]:
        """Let the writer finish (outside the timed turns) and report what it did."""
        if self.recorder is None:
            return {"dropped": 0, "degraded": 0, "failed_records": 0, "complete": True}
        self.recorder.close(timeout=60)
        summary = self.recorder.summary()
        self.store.close()
        return {k: summary[k] for k in ("dropped", "degraded", "failed_records", "complete")}


_counter = [0]


def _one_run(operation: str, capture: str, size: int, ops: int, folder: str) -> Dict[str, Any]:
    _counter[0] += 1
    recording = _Recording(capture, folder, f"{operation}-{capture}-{_counter[0]}")
    try:
        with h.Probe() as probe:
            if operation == "service":
                wf = Workflow("bm06", memory=None)
                ServiceNode(wf, "echo", lambda text: text)
                latencies = h.time_ops(lambda i: wf.call("echo", _text(i, size)), ops)
            else:
                config = MemoryConfig(durable=False, maintenance=MaintenanceConfig(enabled=False))
                wf = Workflow("bm06", memory=config)
                AgentNode(wf, "A", role="r", llm=fixed_latency_llm(
                    MODEL_LATENCY_S.get(operation, 0.0), with_state=True))
                wf.memory_store                      # open the store before timing the first turn
                if operation.startswith("send") and operation != "send_async":
                    latencies = h.time_ops(lambda i: wf.send("A", _text(i, size)), ops)
                else:
                    async def go() -> List[float]:
                        out = []
                        for i in range(ops):
                            start = time.perf_counter()
                            await wf.send_async("A", _text(i, size))
                            out.append(time.perf_counter() - start)
                        return out
                    latencies = asyncio.run(go())
                wf.memory_store.flush()
            wf.close_sync()
    finally:
        recorded = recording.finish()
    return {"latencies": latencies, "cpu_s": probe.cpu, "rss_bytes": probe.rss,
            "recorder": recorded}


def _warm_p50(latencies: List[float]) -> float:
    return h.percentile([x * 1000.0 for x in latencies[h.WARM_AFTER:]], 50)


def run(reps: int = 5, quick: bool = False) -> Dict[str, Any]:
    from motif_ai.core.embedding import default_embedder
    default_embedder()                               # load the model once, outside every sample
    ops = 40 if quick else 100
    sizes = {"short": SIZES["short"]} if quick else SIZES
    def sizes_of(op):                                # the 50 ms model: short input only
        return {"short": sizes["short"]} if op in MODEL_LATENCY_S else sizes
    cases = {f"{op}/{capture}/{label}": (op, capture, chars)
             for op in OPERATIONS for label, chars in sizes_of(op).items() for capture in CAPTURES}
    with h.scratch_data_dir() as folder:
        runs = h.interleave({name: (lambda c=case: _one_run(*c, ops, folder))
                             for name, case in cases.items()}, reps)
    variants: Dict[str, Any] = {}
    for name, items in runs.items():
        warm = h.summarize_ms([x for r in items for x in r["latencies"][h.WARM_AFTER:]])
        variants[name] = {
            "warm": warm, "cold_ms_per_rep": [r["latencies"][0] * 1000.0 for r in items],
            "warm_p50_ms_per_rep": [_warm_p50(r["latencies"]) for r in items],
            "cpu_s_per_rep": [r["cpu_s"] for r in items],
            "peak_rss_bytes": max(r["rss_bytes"] for r in items),
            "recorder": {k: sum(int(r["recorder"][k]) for r in items)
                         for k in ("dropped", "degraded", "failed_records")}
            | {"complete_every_rep": all(r["recorder"]["complete"] for r in items)}}
    summary: Dict[str, Dict[str, Any]] = {}
    deltas: Dict[str, Any] = {}
    for op in OPERATIONS:
        for label in sizes_of(op):
            off = variants[f"{op}/off/{label}"]["warm_p50_ms_per_rep"]
            for capture in ("refs", "full"):
                per_rep = [a - b for a, b in zip(variants[f"{op}/{capture}/{label}"]
                                                 ["warm_p50_ms_per_rep"], off)]
                name = f"BM-06 {op} {label} {capture} cost p50"
                deltas[name] = {"per_rep_ms": per_rep, "spread_ms": max(per_rep) - min(per_rep)}
                gated = (op, label, capture) == ("send_50ms", "short", "full")
                entry: Dict[str, Any] = {"value": h.median(per_rep), "unit": "ms",
                                         "gate": "max" if gated else None}
                if gated:
                    entry["limit"] = LIMIT_MS
                summary[name] = entry
    for op in OPERATIONS:                            # the usual metric, for the baseline check
        summary[f"BM-06 {op} short full warm p50"] = {
            "value": variants[f"{op}/full/short"]["warm"]["p50_ms"], "unit": "ms", "gate": "p50"}
    return h.make_result("BM-06", "Provenance cost: capture off, refs, full",
                         {"ops_per_rep": ops, "reps": reps, "model_latency_s": {"default": 0.0, **MODEL_LATENCY_S},
                          "maintenance": "off", "store": "in-memory", "limit_ms": LIMIT_MS,
                          "input_chars": sizes, "gate": "send_50ms short full - off, median of reps"},
                         {**variants, "cost_per_rep": deltas}, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
