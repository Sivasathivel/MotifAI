"""BM-14 resume and nondeterminism: what FR-RSM-01/04 cost (NFR-PERF-08).

Two things are measured.

* **Time to the first live op** of a resume, against the number of recorded ops (10, 100, 1,000):
  reading the journal, building the resumer and answering every recorded service call, up to the
  first call that runs for real.  The application's own start-up is not in it.  NFR-PERF-08: at most
  1 s for 1,000 recorded ops.
* **The cost of recording a clock call** made by application code (``time.time()``): warm p50 with
  recording on (``record``), answering from a record (``answer``) and without the runtime (``off``),
  and the difference.

No gate is set until a baseline exists (spec 19).
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict

from tests.benchmarks.runtime import harness as h
from motif_ai import ServiceNode, Workflow

LIMIT_S = 1.0                                        # NFR-PERF-08, for 1,000 ops
SIZES = (10, 100, 1000)
_counter = [0]


def _prepare(folder: str, ops: int):
    """A run that recorded ``ops`` service calls and was then interrupted, journal kept."""
    from motif_ai.runtime.provenance import ProvenanceRecorder
    from motif_ai.runtime.redact import build_redactor
    from motif_ai.runtime.runjournal import RunJournal
    from motif_ai.runtime.runstore import RunStore
    _counter[0] += 1
    tag = f"resume-{ops}-{_counter[0]}"
    store = RunStore(os.path.join(folder, f"{tag}.db"))
    store.begin_run(run_id=tag, application_id="bm14", argv=["bm14"], code_hash=None,
                    config={}, host={})
    journal = RunJournal(store.journal_path(tag), tag, "never")
    recorder = ProvenanceRecorder(store, tag, build_redactor(), "full", journal)
    recorder.install()
    wf = Workflow("bm14", memory=None)
    try:
        ServiceNode(wf, "echo", lambda text: text)
        for i in range(ops):
            wf.call("echo", f"item {i} of the batch")
    finally:
        wf.close_sync()
        recorder.close(timeout=60)
        recorder.uninstall()
        journal.close("interrupted")
    store.finish_run(tag, "interrupted", 130, None)
    return store, tag


def _first_live(store, tag: str, ops: int) -> float:
    from motif_ai.core.replay_hook import configure_replayer
    from motif_ai.runtime.redact import build_redactor
    from motif_ai.runtime.replay import LivePlan, Resumer
    from motif_ai.runtime.runjournal import read_journal
    row = store._query("SELECT * FROM runs WHERE run_id=?", (tag,))[0]
    started = time.perf_counter()
    journal = read_journal(store.journal_path(tag))
    replayer = Resumer(store, row, build_redactor(), journal, LivePlan())
    configure_replayer(replayer)
    wf = Workflow("bm14", memory=None)
    try:
        ServiceNode(wf, "echo", lambda text: text)
        for i in range(ops):
            wf.call("echo", f"item {i} of the batch")        # answered from the journal
        wf.call("echo", "the first live call")
        return time.perf_counter() - started
    finally:
        configure_replayer(None)
        wf.close_sync()


def _clock_cost(mode: str, calls: int) -> Dict[str, Any]:
    from motif_ai.runtime import nondet
    answers = None
    if mode != "off":
        recorder = nondet.NondetState(cap=10 ** 9)
        nondet.install(recorder)
        try:
            for _ in range(calls):
                time.time()
        finally:
            nondet.uninstall()
        answers = nondet.answers_from_blob(recorder.blob() or "[]") if mode == "answer" else None
    state = None if mode == "off" else nondet.NondetState(cap=10 ** 9, answers=answers)
    if state is not None:
        nondet.install(state)
    try:
        latencies = h.time_ops(lambda i: time.time(), calls)
    finally:
        if state is not None:
            nondet.uninstall()
    return {"latencies": latencies}


def run(reps: int = 5, quick: bool = False) -> Dict[str, Any]:
    sizes = (10, 100) if quick else SIZES
    calls = 2000 if quick else 20000
    variants: Dict[str, Any] = {}
    summary: Dict[str, Dict[str, Any]] = {}
    with h.scratch_data_dir() as folder:
        for ops in sizes:
            times = []
            for _ in range(reps):
                store, tag = _prepare(folder, ops)
                try:
                    times.append(_first_live(store, tag, ops))
                finally:
                    store.close()
            variants[f"resume/{ops}"] = {"first_live_s": times}
            summary[f"BM-14 resume to first live op, {ops} recorded ops"] = {
                "value": h.median(times) * 1000, "unit": "ms",
                "gate": None}
    clock = h.interleave({m: (lambda m=m: _clock_cost(m, calls)) for m in ("off", "record", "answer")},
                         reps)
    medians = {}
    for mode, items in clock.items():
        medians[mode] = h.median([h.percentile([x * 1000 for x in r["latencies"][h.WARM_AFTER:]], 50)
                                  for r in items])
        variants[f"clock/{mode}"] = {"warm_p50_ms": medians[mode]}
    for mode in ("record", "answer"):
        summary[f"BM-14 time.time() in app code, {mode} cost p50"] = {
            "value": medians[mode] - medians["off"], "unit": "ms", "gate": None}
    return h.make_result("BM-14", "Resume to first live op; cost of recording a clock call",
                         {"sizes": list(sizes), "reps": reps, "clock_calls": calls,
                          "limit_s_for_1000_ops": LIMIT_S, "gate": "none until a baseline exists"},
                         variants, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
