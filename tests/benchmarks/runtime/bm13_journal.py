"""BM-13 run journal: the per-op cost of FR-RSM-02 with fsync ``never`` and ``op`` (NFR-PERF-07).

An agent without memory and an instant model, a service call, and a turn with a 50 ms model, each
recorded by a ``ProvenanceRecorder`` as ``motif-ai run`` does, with the journal off, ``never`` and
``op``.  The cost of a journal is, per repetition, the warm p50 with it minus the warm p50 without
it (variants alternate), and the figure is the median of those differences.  The spec's target is
0.1 ms p50 per op with ``never``; no gate is set until a baseline exists (spec 19).  ``op`` syncs
every line to disk and is reported, not judged.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import AgentNode, ServiceNode, Workflow

LIMIT_MS = 0.1                                       # NFR-PERF-07
MODES = ("off", "never", "op")
OPERATIONS = ("send", "service")
_counter = [0]


def _one_run(operation: str, mode: str, ops: int, folder: str) -> Dict[str, Any]:
    from motif_ai.runtime.provenance import ProvenanceRecorder
    from motif_ai.runtime.redact import build_redactor
    from motif_ai.runtime.runjournal import RunJournal
    from motif_ai.runtime.runstore import RunStore
    _counter[0] += 1
    tag = f"{operation}-{mode}-{_counter[0]}"
    store = RunStore(os.path.join(folder, f"{tag}.db"))
    store.begin_run(run_id=tag, application_id="bm13", argv=["bm13"], code_hash=None,
                    config={}, host={})
    journal = None if mode == "off" else RunJournal(store.journal_path(tag), tag, mode)
    recorder = ProvenanceRecorder(store, tag, build_redactor(), "full", journal)
    recorder.install()
    wf = Workflow("bm13", memory=None)
    try:
        if operation == "service":
            ServiceNode(wf, "echo", lambda text: text)
            latencies = h.time_ops(lambda i: wf.call("echo", f"item {i} of the batch"), ops)
        else:
            AgentNode(wf, "A", role="r", llm=fixed_latency_llm(0.0))
            latencies = h.time_ops(lambda i: wf.send("A", f"question number {i} about tariffs"), ops)
    finally:
        wf.close_sync()
        recorder.close(timeout=60)
        recorder.uninstall()
        if journal is not None:
            journal.remove()
        store.close()
    return {"latencies": latencies}


def run(reps: int = 5, quick: bool = False) -> Dict[str, Any]:
    ops = 100 if quick else 400
    cases = {f"{op}/{mode}": (op, mode) for op in OPERATIONS for mode in MODES}
    with h.scratch_data_dir() as folder:
        runs = h.interleave({name: (lambda c=case: _one_run(*c, ops, folder))
                             for name, case in cases.items()}, reps)
    variants: Dict[str, Any] = {}
    for name, items in runs.items():
        variants[name] = {
            "warm": h.summarize_ms([x for r in items for x in r["latencies"][h.WARM_AFTER:]]),
            "warm_p50_ms_per_rep": [h.percentile([x * 1000 for x in r["latencies"][h.WARM_AFTER:]],
                                                 50) for r in items]}
    summary: Dict[str, Dict[str, Any]] = {}
    for op in OPERATIONS:
        off = variants[f"{op}/off"]["warm_p50_ms_per_rep"]
        for mode in ("never", "op"):
            per_rep = [a - b for a, b in zip(variants[f"{op}/{mode}"]["warm_p50_ms_per_rep"], off)]
            summary[f"BM-13 {op} journal fsync={mode} cost p50"] = {
                "value": h.median(per_rep), "unit": "ms", "gate": None}
        summary[f"BM-13 {op} journal fsync=never warm p50"] = {
            "value": variants[f"{op}/never"]["warm"]["p50_ms"], "unit": "ms", "gate": "p50"}
    return h.make_result("BM-13", "Run journal: per-op cost, fsync never and op",
                         {"ops_per_rep": ops, "reps": reps, "model": "instant", "memory": "off",
                          "limit_ms": LIMIT_MS, "gate": "none until a baseline exists"},
                         variants, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
