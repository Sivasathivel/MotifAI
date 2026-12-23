"""BM-07 transformation cost: analysing, rewriting and compiling application modules of 200 to
5,000 lines (NFR-PERF-06: transform and compile of a 2,000-line module in at most 50 ms), and
loading one from the compile cache.

The modules are generated: functions of about 18 lines that mix managed calls (some started
early, some left where they are), plain code, a loop, a ``try`` and a ``return``, as in the
examples.  Stages, each timed for the whole module: ``compile`` (Python's own compile of the
source, the floor), ``analyse``, ``transform`` (parse, analyse, rewrite), ``transform+compile``
(what a cold import pays; the gated figure) and ``cache load`` (what a warm import pays).  The
figure of a stage is the median of the repetitions.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Callable, Dict, List

from tests.benchmarks.runtime import harness as h
from motif_ai.runtime.analysis import analyse_source
from motif_ai.runtime.importhook import Compiler
from motif_ai.runtime.transform import transform_source

LIMIT_MS = 50.0                               # NFR-PERF-06, for GATED_LINES
GATED_LINES = 2000
SIZES = (200, 1000, 2000, 5000)

FUNCTION = '''
def handle_{k}(wf, case, log):
    """Handle case {k}."""
    summary = wf.send("Router", f"route {{case}}").content
    detail = wf.send("Desk", summary).content
    note = wf.call("audit", detail)
    if detail.startswith("x"):
        log.append(note)
    for item in case.items():
        log.append(item)
    total = len(summary) + len(detail)
    try:
        wf.send("QA", detail)
    except Exception as exc:
        log.append(str(exc))
    reply = wf.send("Writer", summary, refs=["Desk"]).content
    log.append(reply)
    return summary, detail, total
'''


def make_module(lines: int) -> str:
    """About ``lines`` lines of application code."""
    per = FUNCTION.count("\n")
    return "".join(FUNCTION.format(k=k) for k in range(max(1, lines // per))).lstrip("\n")


def _median_ms(fn: Callable[[], Any], count: int) -> float:
    samples = []
    for _ in range(count):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return h.median(samples)


def _stages(source: str, count: int, cache_dir: str) -> Dict[str, float]:
    compiler = Compiler(cache_dir)
    path = os.path.join(cache_dir, "module.py")
    data = source.encode()
    compiler.code_for(path, data)                              # fill the cache
    return {
        "compile": _median_ms(lambda: compile(source, "m.py", "exec", dont_inherit=True), count),
        "analyse": _median_ms(lambda: analyse_source(source, "m.py"), count),
        "transform": _median_ms(lambda: transform_source(source, "m.py"), count),
        "transform+compile": _median_ms(
            lambda: transform_source(source, "m.py").compile(), count),
        "cache load": _median_ms(lambda: Compiler(cache_dir).code_for(path, data), count),
    }


def run(reps: int = 5, quick: bool = False) -> Dict[str, Any]:
    count = 6 if quick else 15                                   # runs of a stage in one rep
    modules = {size: make_module(size) for size in SIZES}
    with h.scratch_data_dir() as folder:
        variants = {f"{size}": (lambda s=modules[size], i=i: _stages(
            s, count, os.path.join(folder, f"cache-{i}"))) for i, size in enumerate(SIZES)}
        runs = h.interleave(variants, reps)
    stages = ["compile", "analyse", "transform", "transform+compile", "cache load"]
    out: Dict[str, Any] = {}
    summary: Dict[str, Dict[str, Any]] = {}
    for size in SIZES:
        reps_of = runs[str(size)]
        actual = modules[size].count("\n")
        out[str(size)] = {"lines": actual, **{
            stage: {"p50_ms": h.median([r[stage] for r in reps_of]),
                    "per_rep_ms": [r[stage] for r in reps_of]} for stage in stages}}
        for stage in stages:
            value = h.median([r[stage] for r in reps_of])
            gated = size == GATED_LINES and stage == "transform+compile"
            entry: Dict[str, Any] = {"value": value, "unit": "ms",
                                     "gate": "max" if gated else "p50"}
            if gated:
                entry["limit"] = LIMIT_MS
            summary[f"BM-07 {stage} {size} lines p50"] = entry
    return h.make_result(
        "BM-07", "Transformation cost: analyse, rewrite and compile a module",
        {"reps": reps, "runs_per_rep": count, "sizes_lines": list(SIZES), "limit_ms": LIMIT_MS,
         "gate": f"transform+compile of a {GATED_LINES}-line module, median of reps"},
        out, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
