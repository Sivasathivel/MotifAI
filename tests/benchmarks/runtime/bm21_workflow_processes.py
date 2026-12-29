"""BM-21 workflow groups: W workflows in one process against one process per workflow.

The question behind "workflow-group processes" and "communication-aware placement" (spec M8e): when an
application runs several workflows with memory, does putting each in its own process buy enough to justify the
runtime placing them there (inter-process calls, one store and one set of events per process)?

Each workflow has ``AGENTS`` agents with memory (the real embedding model, as BM-04), one thread per agent, each
taking ``TURNS`` turns against a model that answers after ``MODEL_S``.  Variants, each in fresh worker
processes that build and warm their workflows, wait for a common start signal and then run:

* ``one_process``: one worker holds all W workflows;
* ``process_each``: W workers, one workflow each, started together.

Reported per W: throughput (turns/s over the slowest worker's run) and the gain of ``process_each`` over
``one_process``.  Nothing crosses between workflows here, so this is the most favourable case for processes: if
the gain is small, placement cannot pay for itself.  No gate until a baseline exists (spec 19).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

from tests.benchmarks.runtime import harness as h

AGENTS, TURNS, MODEL_S = 4, 8, 0.02


def _worker(workflows: int) -> None:
    """Build and warm ``workflows`` workflows, say ready, wait for ``go``, run, print the timings."""
    from motif_ai import AgentNode, MaintenanceConfig, MemoryConfig, Workflow
    from motif_ai.core.embedding import default_embedder
    from tests.benchmarks.runtime.models import fixed_latency_llm
    default_embedder()
    built = []
    for w in range(workflows):
        wf = Workflow(f"bm21w{w}", memory=MemoryConfig(durable=False, maintenance=MaintenanceConfig(enabled=False)))
        for a in range(AGENTS):
            AgentNode(wf, f"A{a}", role="r", llm=fixed_latency_llm(MODEL_S, with_state=True))
            wf.send(f"A{a}", "warm up the store")
        built.append(wf)
    print("ready", flush=True)
    sys.stdin.readline()
    jobs = [(wf, a) for wf in built for a in range(AGENTS)]

    def agent(job) -> None:
        wf, a = job
        for t in range(TURNS):
            wf.send(f"A{a}", f"turn {t}: what is known about tariffs on item {a}-{t}?")
    with h.Probe() as probe, ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        list(pool.map(agent, jobs))
    print(json.dumps({"wall_s": probe.wall, "cpu_s": probe.cpu, "rss": probe.rss}), flush=True)
    for wf in built:
        wf.close_sync()


def _run_group(processes: int, workflows_each: int) -> Dict[str, Any]:
    procs: List[subprocess.Popen] = [subprocess.Popen(
        [sys.executable, "-m", "tests.benchmarks.runtime.bm21_workflow_processes", "--worker", str(workflows_each)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(processes)]
    try:
        for p in procs:
            assert p.stdout.readline().strip() == "ready"
        start = time.perf_counter()
        for p in procs:
            p.stdin.write("go\n")
            p.stdin.flush()
        results = [json.loads(p.stdout.readline()) for p in procs]
        wall = time.perf_counter() - start
    finally:
        for p in procs:
            try:
                p.stdin.close()
            except OSError:
                pass
            p.wait(timeout=60)
    return {"wall_s": wall, "cpu_s": sum(r["cpu_s"] for r in results),
            "rss_mb": sum(r["rss"] for r in results) / 1e6}


def run(reps: int = 5, quick: bool = False) -> dict:
    sizes = [1, 2] if quick else [1, 2, 4, 8]
    variants: Dict[str, Any] = {}
    summary: Dict[str, Any] = {}
    for w in sizes:
        runs = h.interleave({"one_process": lambda w=w: _run_group(1, w),
                             "process_each": lambda w=w: _run_group(w, 1)}, reps)
        total = w * AGENTS * TURNS
        through = {}
        for name, items in runs.items():
            walls = [r["wall_s"] for r in items]
            through[name] = h.median([total / x for x in walls])
            variants.setdefault(name, {})[str(w)] = {
                "turns_per_s_per_rep": [total / x for x in walls], "wall_ms": h.summarize_ms(walls),
                "cpu_s_per_rep": [r["cpu_s"] for r in items], "rss_mb_per_rep": [r["rss_mb"] for r in items]}
            summary[f"BM-21 {name} W={w} throughput"] = {"value": through[name], "unit": "turns/s", "gate": None}
            summary[f"BM-21 {name} W={w} memory"] = {
                "value": h.median([r["rss_mb"] for r in items]), "unit": "MB", "gate": None}
        summary[f"BM-21 W={w} gain of a process each"] = {
            "value": through["process_each"] / through["one_process"], "unit": "x", "gate": None}
    return h.make_result("BM-21", "workflow groups: one process or one process per workflow",
                         {"workflows": sizes, "agents_per_workflow": AGENTS, "turns": TURNS,
                          "model_s": MODEL_S, "reps": reps}, variants, summary)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        _worker(int(sys.argv[2]))
        sys.exit(0)
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
