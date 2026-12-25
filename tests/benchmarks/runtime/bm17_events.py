"""BM-17 event stream: what recording and subscribing to events cost a turn.

An agent without memory and an instant model, a ``send`` per operation, recorded by a
``ProvenanceRecorder`` with a journal: with the event stream off (``off``: no run store sink, no
subscriber), kept in the run store (``store``: about eight events per turn) and kept plus one
subscriber (``subscriber``).  The cost is, per repetition, the warm p50 of the variant minus that of
``off``; the figure is the median.  No gate until a baseline exists (spec 19).
"""

from __future__ import annotations

import os
from typing import Any, Dict

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import AgentNode, Workflow, events

_counter = [0]
VARIANTS = ("off", "store", "subscriber")


def _one_run(variant: str, ops: int, folder: str) -> Dict[str, Any]:
    from motif_ai.runtime.provenance import ProvenanceRecorder
    from motif_ai.runtime.redact import build_redactor
    from motif_ai.runtime.runjournal import RunJournal
    from motif_ai.runtime.runstore import RunStore
    _counter[0] += 1
    tag = f"bm17-{_counter[0]}"
    store = RunStore(os.path.join(folder, f"{tag}.db"))
    store.begin_run(run_id=tag, application_id="bm17", argv=["bm17"], code_hash=None,
                    config={}, host={})
    journal = RunJournal(store.journal_path(tag), tag, "never")
    recorder = ProvenanceRecorder(store, tag, build_redactor(), "full", journal)
    recorder.install()
    sub = None
    if variant != "off":
        events.begin_run(tag, recorder.record_event)
        if variant == "subscriber":
            sub = events.subscribe(lambda event: None)
    wf = Workflow("bm17", memory=None)
    try:
        AgentNode(wf, "A", role="r", llm=fixed_latency_llm(0.0))
        latencies = h.time_ops(lambda i: wf.send("A", f"question number {i} about tariffs"), ops)
    finally:
        wf.close_sync()
        if sub is not None:
            sub.close()
        events.end_run()
        recorder.close(timeout=60)
        recorder.uninstall()
        journal.remove()
        store.close()
    return {"latencies": latencies}


def run(reps: int = 5, quick: bool = False) -> Dict[str, Any]:
    ops = 100 if quick else 400
    with h.scratch_data_dir() as folder:
        runs = h.interleave({v: (lambda v=v: _one_run(v, ops, folder)) for v in VARIANTS}, reps)
    variants: Dict[str, Any] = {}
    for name, items in runs.items():
        variants[name] = {
            "warm": h.summarize_ms([x for r in items for x in r["latencies"][h.WARM_AFTER:]]),
            "warm_p50_ms_per_rep": [h.percentile([x * 1000 for x in r["latencies"][h.WARM_AFTER:]], 50)
                                    for r in items]}
    base = variants["off"]["warm_p50_ms_per_rep"]
    summary: Dict[str, Dict[str, Any]] = {
        "BM-17 recorded send, events off, warm p50": {"value": variants["off"]["warm"]["p50_ms"],
                                                      "unit": "ms", "gate": None}}
    for name in ("store", "subscriber"):
        diff = [a - b for a, b in zip(variants[name]["warm_p50_ms_per_rep"], base)]
        summary[f"BM-17 events ({name}) cost p50"] = {"value": h.median(diff), "unit": "ms",
                                                      "gate": None}
    return h.make_result("BM-17", "Event stream: cost per turn of recording and subscribing",
                         {"ops_per_rep": ops, "reps": reps, "model": "instant", "memory": "off",
                          "gate": "none until a baseline exists"}, variants, summary)
