"""BM-18 policy: what an active policy costs a turn.

An agent without memory and an instant model, a ``send`` per operation, with no policy (``none``)
and with a policy that never refuses anything (``policy``: limits far above use, one denied tool
that is never called), so every check runs and every turn is counted.  The cost is, per repetition,
the warm p50 with the policy minus the warm p50 without; the figure is the median.  ``none`` is
what every application without a policy pays: one module-level read per check.  No gate until a
baseline exists (spec 19).
"""

from __future__ import annotations

from typing import Any, Dict

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import AgentNode, Workflow
from motif_ai.core import policy

VARIANTS = ("none", "policy")


def _one_run(variant: str, ops: int) -> Dict[str, Any]:
    if variant == "policy":
        policy.configure(policy.parse({"max_turns": 10 ** 9, "max_tokens": 10 ** 12,
                                       "deny_tools": ["never"]}, "bm18"))
    wf = Workflow("bm18", memory=None)
    try:
        AgentNode(wf, "A", role="r", llm=fixed_latency_llm(0.0))
        latencies = h.time_ops(lambda i: wf.send("A", f"question number {i} about tariffs"), ops)
    finally:
        wf.close_sync()
        policy.configure()
    return {"latencies": latencies}


def run(reps: int = 5, quick: bool = False) -> Dict[str, Any]:
    ops = 100 if quick else 400
    runs = h.interleave({v: (lambda v=v: _one_run(v, ops)) for v in VARIANTS}, reps)
    variants: Dict[str, Any] = {}
    for name, items in runs.items():
        variants[name] = {
            "warm": h.summarize_ms([x for r in items for x in r["latencies"][h.WARM_AFTER:]]),
            "warm_p50_ms_per_rep": [h.percentile([x * 1000 for x in r["latencies"][h.WARM_AFTER:]], 50)
                                    for r in items]}
    diff = [a - b for a, b in zip(variants["policy"]["warm_p50_ms_per_rep"],
                                  variants["none"]["warm_p50_ms_per_rep"])]
    summary = {"BM-18 send, no policy, warm p50": {"value": variants["none"]["warm"]["p50_ms"],
                                                   "unit": "ms", "gate": None},
               "BM-18 policy cost p50": {"value": h.median(diff), "unit": "ms", "gate": None}}
    return h.make_result("BM-18", "Policy: cost per turn of an active policy",
                         {"ops_per_rep": ops, "reps": reps, "model": "instant", "memory": "off",
                          "gate": "none until a baseline exists"}, variants, summary)
