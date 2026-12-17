"""BM-10 memory contention: 1-32 agents on one store, by durability setting (X5).

One workflow, N agents, one thread each taking ``turns`` turns at once, against a file store.
Three configurations run interleaved: ``journal_off`` (file database, no journal),
``journal_on`` (journal, fsync never) and ``journal_fsync`` (journal, fsync on every commit;
fsync has no meaning without a journal, so there is no 'fsync without journal' case).  Vectors
are off (``require_vectors=False``) so that store contention, not the embedding model, is what
varies.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import AgentNode, MaintenanceConfig, MemoryConfig, MemoryStore, Workflow

MODEL_S = 0.0
CONFIGS = {
    "journal_off": {"journal": False, "fsync": "never"},
    "journal_on": {"journal": True, "fsync": "never"},
    "journal_fsync": {"journal": True, "fsync": "commit"},
}


def _one_run(folder: str, name: str, n: int, turns: int, serial: int) -> dict:
    setting = CONFIGS[name]
    path = os.path.join(folder, f"bm10-{name}-{n}-{serial}.db")
    store = MemoryStore(path, require_vectors=False, journal=setting["journal"],
                        fsync=setting["fsync"])
    config = MemoryConfig(store=store, require_vectors=False,
                          maintenance=MaintenanceConfig(enabled=False))
    wf = Workflow(f"bm10-{name}-{n}-{serial}", memory=config)
    for i in range(n):
        AgentNode(wf, f"A{i}", role="r", llm=fixed_latency_llm(MODEL_S, with_state=True))
    for i in range(n):
        wf.send(f"A{i}", "warm up")
    latencies, lock = [], threading.Lock()

    def agent(i: int) -> None:
        for t in range(turns):
            start = time.perf_counter()
            wf.send(f"A{i}", f"turn {t} of agent {i}: record the shipping update")
            with lock:
                latencies.append(time.perf_counter() - start)

    with h.Probe() as probe, ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(agent, range(n)))
    store.flush()
    wf.close_sync()
    store.close()
    return {"wall_s": probe.wall, "cpu_s": probe.cpu, "latencies": latencies}


def run(reps: int = 5, quick: bool = False) -> dict:
    sizes = [1, 4] if quick else [1, 2, 4, 8, 16, 32]
    turns = 5 if quick else 20
    variants, summary, serial = {}, {}, [0]
    with h.scratch_data_dir() as folder:
        for n in sizes:
            def make(name, n=n):
                def go():
                    serial[0] += 1
                    return _one_run(folder, name, n, turns, serial[0])
                return go
            runs = h.interleave({name: make(name) for name in CONFIGS}, reps)
            for name, items in runs.items():
                throughput = [n * turns / r["wall_s"] for r in items]
                lat = h.summarize_ms([x for r in items for x in r["latencies"]])
                variants.setdefault(name, {})[str(n)] = {
                    "turns_per_s_per_rep": throughput, "turn_latency": lat,
                    "cpu_s_per_rep": [r["cpu_s"] for r in items]}
                summary[f"BM-10 {name} N={n} throughput"] = {
                    "value": h.median(throughput), "unit": "turns/s", "gate": None}
                summary[f"BM-10 {name} N={n} turn p95"] = {
                    "value": lat["p95_ms"], "unit": "ms", "gate": None}
    return h.make_result("BM-10", "Memory contention, agents per store",
                         {"agents": sizes, "turns_per_agent": turns, "model_latency_s": MODEL_S,
                          "reps": reps, "configs": CONFIGS}, variants, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
