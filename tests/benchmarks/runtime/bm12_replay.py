"""BM-12 recorded replay: start-up and per-op latency (FR-REP-02).

A run of N ``send`` calls and N service calls is recorded as ``motif-ai run`` records it
(capture full), then replayed from that record in this process.  Measured:

* ``init`` - building the replayer (checking the record and indexing its ops) for N ops, in ms;
* ``replayed send`` and ``replayed service`` - warm per-call latency, answered from the record
  (the input is redacted, matched and the reply read from the store), against the same call live
  with an instant model (``live send``).  The model and tool answer at once, so a replay is
  *faster* than a live call only when the live one waits; the number to watch is the absolute
  cost of an answer from the record.

The gates are set after a baseline (spec 19).
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import AgentNode, ServiceNode, Workflow
from motif_ai.core.replay_hook import configure_replayer


def _workload(wf, node, n: int, kind: str = "send") -> List[float]:
    if kind == "send":
        return h.time_ops(lambda i: wf.send("A", f"question number {i} about tariffs"), n)
    return h.time_ops(lambda i: node.execute(wf, f"item {i}", flag=True), n)


def _build():
    wf = Workflow("bm12", memory=None)
    AgentNode(wf, "A", role="r", llm=fixed_latency_llm(0.0))
    node = ServiceNode(wf, "echo", lambda text, flag=False: {"text": text, "flag": flag})
    return wf, node


def _record(folder: str, n: int, tag: str):
    from motif_ai.runtime.provenance import ProvenanceRecorder
    from motif_ai.runtime.redact import build_redactor
    from motif_ai.runtime.runstore import RunStore
    store = RunStore(os.path.join(folder, f"{tag}.db"))
    store.begin_run(run_id=tag, application_id="bm12", argv=["bm12"], code_hash=None,
                    config={}, host={})
    recorder = ProvenanceRecorder(store, tag, build_redactor(), "full")
    recorder.install()
    wf, node = _build()
    try:
        _workload(wf, node, n)
        _workload(wf, node, n, kind="service")
    finally:
        wf.close_sync()
        recorder.close(timeout=120)
        recorder.uninstall()
    store.finish_run(tag, "completed", 0)
    store.flush(60)
    return store, store._query("SELECT * FROM runs WHERE run_id=?", (tag,))[0]


def _one(n: int, folder: str, tag: str) -> Dict[str, Any]:
    from motif_ai.runtime.redact import build_redactor
    from motif_ai.runtime.replay import Replayer
    live_wf, live_node = _build()
    live = _workload(live_wf, live_node, n)
    live_wf.close_sync()
    store, run = _record(folder, n, tag)
    try:
        import time
        start = time.perf_counter()
        replayer = Replayer(store, run, build_redactor())
        init = time.perf_counter() - start
        configure_replayer(replayer)
        wf, node = _build()
        try:
            sends = _workload(wf, node, n)
            services = _workload(wf, node, n, kind="service")
        finally:
            configure_replayer(None)
            wf.close_sync()
        divergence = replayer.finish("completed", 0)
        assert divergence is None, divergence
    finally:
        store.close()
    return {"init_s": init, "send": sends, "service": services, "live": live}


def run(reps: int = 5, quick: bool = False) -> Dict[str, Any]:
    sizes = (50, 400) if quick else (100, 1000, 5000)
    with h.scratch_data_dir() as folder:
        counter = [0]

        def make(n: int):
            def go():
                counter[0] += 1
                return _one(n, folder, f"bm12-{n}-{counter[0]}")
            return go
        runs = h.interleave({f"n={n}": make(n) for n in sizes}, reps)
    variants: Dict[str, Any] = {}
    summary: Dict[str, Dict[str, Any]] = {}
    for name, items in runs.items():
        n = int(name.split("=")[1])
        warm = lambda key: h.summarize_ms([x for r in items for x in r[key][h.WARM_AFTER:]])  # noqa: E731
        variants[name] = {"init_ms_per_rep": [r["init_s"] * 1000.0 for r in items],
                          "replayed_send": warm("send"), "replayed_service": warm("service"),
                          "live_send": warm("live"), "recorded_ops": 2 * n}
        summary[f"BM-12 init {n} ops"] = {"value": h.median([r["init_s"] * 1000.0 for r in items]),
                                          "unit": "ms", "gate": None}
        summary[f"BM-12 replayed send warm p50 (n={n})"] = {
            "value": variants[name]["replayed_send"]["p50_ms"], "unit": "ms", "gate": "p50"}
        summary[f"BM-12 replayed service warm p50 (n={n})"] = {
            "value": variants[name]["replayed_service"]["p50_ms"], "unit": "ms", "gate": "p50"}
    return h.make_result("BM-12", "Recorded replay: start-up and per-op latency",
                         {"reps": reps, "sizes": list(sizes), "model": "instant",
                          "memory": "off", "gate": "none until a baseline exists"},
                         variants, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
