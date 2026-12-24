"""BM-05 Inference coverage and speed-up: how much of an application the runtime overlaps (S1, S2).

Part 1, coverage (static, no model): for the examples and the corpus (the programs of the
differential suite), the managed calls that start early (S1) or sit in a loop whose iterations may
overlap (S2), as a share of all managed calls.  Reported per file and in total; the share for
``examples`` has a floor.

Part 2, speed-up: a customer-ops-shaped batch (the loop of ``examples/customer_ops_url.py``: a
formatter service, a router, a desk chosen by the router, an optional risk review, a QA
reviewer, reductions into ``self.state`` and a list) over deterministic stand-in models that take
``latency`` seconds.  The same source runs as plain Python and as the runtime runs it
(transformer, ``rt``, iterations at the same time).  Reported: wall time, speed-up, and whether
the results and the state reductions are identical.  The speed-up at the full batch size has a
floor (M4b acceptance: at least 1.5x).
"""

from __future__ import annotations

import glob
import os
import re
import sys
import textwrap

from tests.benchmarks.runtime import harness as h
from motif_ai import AgentNode, CustomLLM, ServiceNode, Workflow
from motif_ai.core.agent_fifo import agent_fifo_settings, configure_agent_fifo
from motif_ai.runtime import rt
from motif_ai.runtime.analysis import analyse_file, analyse_source
from motif_ai.runtime.transform import transform_source

LATENCY_S = 0.05
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COVERAGE_FLOOR_PERCENT = 50.0
CORPUS_PROGRAMS = 100
SPEEDUP_FLOOR = 1.5

PROGRAM = textwrap.dedent('''
    def process_batch(wf, state, cases):
        results = []
        for index, case in enumerate(cases, start=1):
            case_summary = wf.call("formatter", case)
            route = wf.send("Router", case_summary).content.strip().lower()
            if route == "billing":
                owner = "BillingDesk"
            elif route == "technical":
                owner = "TechnicalDesk"
            elif route == "logistics":
                owner = "LogisticsDesk"
            else:
                owner = "RetentionDesk"
            draft = wf.send(owner, f"case#{index} {case_summary}").content
            if "risk" in case:
                draft = wf.send("RiskLead", f"risk review for {owner}: {draft}").content
                state["escalations"] = state["escalations"] + [index]
            final = wf.send("QAReviewer", f"customer-ready response for {owner}: {draft}").content
            if "chat" in case or "follow-up" in final.lower():
                state["follow_ups"] = state["follow_ups"] + [index]
            results.append(final)
        return results
''')
KINDS = ("billing", "technical", "logistics", "retention", "billing risk", "technical chat")


def _llm(name: str, latency: float) -> CustomLLM:
    def generate(prompt, context=None, **kwargs):
        import time
        time.sleep(latency)
        text = context[-1].content if context else str(prompt)
        if name == "Router":
            for kind in ("billing", "technical", "logistics"):
                if kind in text:
                    return kind
            return "other"
        return f"{name} answered"
    return CustomLLM(generate)


def _workflow(latency: float) -> Workflow:
    wf = Workflow("bm05", memory=None)
    for name in ("Router", "BillingDesk", "TechnicalDesk", "LogisticsDesk", "RetentionDesk",
                 "RiskLead", "QAReviewer"):
        AgentNode(wf, name, role="r", llm=_llm(name, latency))
    ServiceNode(wf, "formatter", lambda case: f"case {case}")
    return wf


def _batch(size: int):
    return [f"{KINDS[i % len(KINDS)]} #{i}" for i in range(size)]


def _one_run(size: int, runtime: bool) -> dict:
    wf = _workflow(LATENCY_S)
    state = {"escalations": [], "follow_ups": []}
    old = agent_fifo_settings()
    namespace: dict = {}
    if runtime:
        result = transform_source(PROGRAM, "bm05.py")
        assert result.loops == 1, result.loop_errors
        exec(result.compile(), namespace)
        configure_agent_fifo(True)
        rt.configure(True, 8, True)
    else:
        exec(compile(PROGRAM, "bm05.py", "exec"), namespace)
        configure_agent_fifo(False)
    try:
        for name in ("Router", "QAReviewer"):              # one turn each, before timing
            wf.send(name, "warm up")
        with h.Probe() as probe:
            results = namespace["process_batch"](wf, state, _batch(size))
    finally:
        rt.configure(False)
        configure_agent_fifo(old["enabled"], old["timeout_s"], old["on_timeout"])
        wf.close_sync()
    return {"wall_s": probe.wall, "cpu_s": probe.cpu, "result": (results, state)}


def _generated(kind: str) -> list:
    """The sources of ``CORPUS_PROGRAMS`` programs of the differential generator (the same ones
    every time), or none if Hypothesis is not installed."""
    try:
        from hypothesis import HealthCheck, given, settings
        from tests.differential.diff_programs import loop_programs, programs
    except ImportError:
        return []
    found: list = []
    strategy = loop_programs(fail=False) if kind == "loops" else programs(fail=False)

    @settings(max_examples=CORPUS_PROGRAMS, derandomize=True, database=None, deadline=None,
              suppress_health_check=list(HealthCheck))
    @given(strategy)
    def collect(program):
        found.append(program.source)
    collect()
    return found


def _measure(reports: dict) -> dict:
    total = early = looped = 0
    per_file = {}
    for name, report in reports.items():
        sites = report.sites()
        e = sum(1 for s in sites if s.deferred)
        l = sum(len(lp.sites) for f in report.functions for lp in f.loops if lp.eligible)
        per_file[name] = {"sites": len(sites), "early": e, "in_loops": l}
        total, early, looped = total + len(sites), early + e, looped + l
    return {"files": len(reports), "sites": total, "early": early, "in_loops": looped,
            "percent": 100.0 * (early + looped) / total if total else 0.0,
            "per_file": per_file}


def _coverage() -> dict:
    examples = {os.path.relpath(p, ROOT): analyse_file(p)
                for p in sorted(glob.glob(os.path.join(ROOT, "examples", "*.py")))}
    out = {"examples": _measure(examples)}
    for kind in ("straight-line programs", "loop programs"):
        sources = _generated("loops" if kind.startswith("loop") else "straight")
        out[f"generated {kind}"] = _measure(
            {f"p{i}": analyse_source(src, f"p{i}.py") for i, src in enumerate(sources)})
    return out


def run(reps: int = 5, quick: bool = False) -> dict:
    sizes = [4] if quick else [2, 4, 6, 8]
    gate_size = sizes[-1]
    variants, summary = {}, {}
    coverage = _coverage()
    variants["coverage"] = coverage
    for name, entry in coverage.items():
        summary[f"BM-05 coverage {name} % overlapped"] = {
            "value": entry["percent"], "unit": "%",
            "gate": "min" if name == "examples" else None,
            **({"limit": COVERAGE_FLOOR_PERCENT} if name == "examples" else {})}
    with h.scratch_data_dir():
        for size in sizes:
            runs = h.interleave({"plain": lambda s=size: _one_run(s, False),
                                 "runtime": lambda s=size: _one_run(s, True)}, reps)
            identical = all(a["result"] == b["result"]
                            for a, b in zip(runs["plain"], runs["runtime"]))
            medians = {}
            for name, items in runs.items():
                walls = [r["wall_s"] for r in items]
                medians[name] = h.median(walls)
                variants.setdefault(name, {})[str(size)] = {
                    "wall_s_per_rep": walls, "wall_ms": h.summarize_ms(walls),
                    "cpu_s_per_rep": [r["cpu_s"] for r in items]}
                summary[f"BM-05 customer-ops {name} cases={size} wall p50"] = {
                    "value": medians[name] * 1000.0, "unit": "ms", "gate": None}
            speedup = medians["plain"] / medians["runtime"]
            variants.setdefault("comparison", {})[str(size)] = {"speedup": speedup,
                                                                "identical": identical}
            gated = size == gate_size
            summary[f"BM-05 customer-ops cases={size} speed-up"] = {
                "value": speedup, "unit": "x", "gate": "min" if gated else None,
                **({"limit": SPEEDUP_FLOOR} if gated else {})}
            summary[f"BM-05 customer-ops cases={size} identical results"] = {
                "value": 1.0 if identical else 0.0, "unit": "1=yes", "gate": None}
    return h.make_result("BM-05", "Inference coverage and speed-up",
                         {"cases": sizes, "model_latency_s": LATENCY_S, "reps": reps,
                          "coverage_floor_percent": COVERAGE_FLOOR_PERCENT,
                          "speedup_floor": SPEEDUP_FLOOR}, variants, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
