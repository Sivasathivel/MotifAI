"""BM-15 guardrails: what declaring them costs a turn.

An agent without memory and an instant model, a ``send`` per operation, with no guardrail
(``none``), with one input and one output guardrail that allow (``plain``: no runtime), and the same
recorded by a ``ProvenanceRecorder`` with a journal (``recorded``: each guard run is an op, and since
M6c-2 so is the model call, because a turn that can suspend records it; its cost is in this figure).  The
cost is, per repetition, the warm p50 with guardrails minus the warm p50 without; the figure is the
median.  ``unselected`` has launch-declared pause points (M6c-3) that name another agent: what an
agent no selector names pays.  ``none`` also shows what an agent that declares nothing pays (the same as before
guardrails existed, within noise).  No gate until a baseline exists (spec 19).
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import Allow, AgentNode, Workflow

_counter = [0]
VARIANTS = ("none", "plain", "recorded", "unselected")


def _allow(ctx):
    return Allow()


def _one_run(variant: str, ops: int, folder: str) -> Dict[str, Any]:
    spec = None if variant == "none" else {"input_guardrails": [_allow], "output_guardrails": [_allow]}
    recorder = journal = store = None
    if variant == "recorded":
        from motif_ai.runtime.provenance import ProvenanceRecorder
        from motif_ai.runtime.redact import build_redactor
        from motif_ai.runtime.runjournal import RunJournal
        from motif_ai.runtime.runstore import RunStore
        _counter[0] += 1
        tag = f"bm15-{_counter[0]}"
        store = RunStore(os.path.join(folder, f"{tag}.db"))
        store.begin_run(run_id=tag, application_id="bm15", argv=["bm15"], code_hash=None,
                        config={}, host={})
        journal = RunJournal(store.journal_path(tag), tag, "never")
        recorder = ProvenanceRecorder(store, tag, build_redactor(), "full", journal)
        recorder.install()
    if variant == "unselected":                 # points declared at launch, none for this agent
        from motif_ai.core import pauses
        pauses.configure(before=["bm15:Other"], approve=["bm15:Other:tool"])
    wf = Workflow("bm15", memory=None)
    try:
        AgentNode(wf, "A", role="r", llm=fixed_latency_llm(0.0), guardrails=spec)
        latencies = h.time_ops(lambda i: wf.send("A", f"question number {i} about tariffs"), ops)
    finally:
        if variant == "unselected":
            from motif_ai.core import pauses
            pauses.configure()
        wf.close_sync()
        if recorder is not None:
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
    base = variants["none"]["warm_p50_ms_per_rep"]
    summary: Dict[str, Dict[str, Any]] = {
        "BM-15 send, no guardrail, warm p50": {"value": variants["none"]["warm"]["p50_ms"],
                                               "unit": "ms", "gate": None}}
    for name in ("plain", "recorded", "unselected"):
        diff = [a - b for a, b in zip(variants[name]["warm_p50_ms_per_rep"], base)]
        summary[f"BM-15 two guardrails ({name}) cost p50"] = {"value": h.median(diff), "unit": "ms",
                                                              "gate": None}
    return h.make_result("BM-15", "Guardrails: cost per turn of an input and an output guardrail",
                         {"ops_per_rep": ops, "reps": reps, "model": "instant", "memory": "off",
                          "gate": "none until a baseline exists"}, variants, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
