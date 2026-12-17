"""Runtime baseline benchmarks (MOTIF-RUNTIME-SPEC-001 section 19, milestone M0).

They measure the SDK as it is (no runtime yet); the ``runtime`` column of every result is empty
until milestone M2.  They measure, they do not assert, so pytest does not collect them.

====== ==================================================== ===========================
ID     What                                                 Spec target it baselines
====== ==================================================== ===========================
BM-01  per-``send()`` overhead, memory off                  NFR-PERF-01
BM-02  per-``send()`` overhead, memory on, one agent        NFR-PERF-02
BM-03  N agents answering at once, threads vs send_async    NFR-PERF-03, BUG-1
BM-04  memory-on agents saturating the CPUs                 NFR-PERF-04, MEMCHG-1
BM-10  agents per store, journal and fsync settings         X5
====== ==================================================== ===========================

Run one:  python3 -m tests.benchmarks.runtime.bm01_dispatch [--reps 5] [--quick] [--out DIR]
Run all:  python3 -m tests.benchmarks.runtime.run_all [--reps 5] [--quick] [--out DIR]
Compare:  python3 -m tests.benchmarks.runtime.compare BASELINE.json NEW.json

Method: models are deterministic stand-ins (``CustomLLM`` with a fixed delay), embeddings are the
real bundled model, each run uses a throw-away data folder, cold and warm are separate, variants
run interleaved.  Quote no number without its result file: it carries the commit, Python,
dependency versions and the host description.

Results go to ``tests/benchmarks/results/`` (git-ignored).  A result worth keeping as the
reference for a host is copied by hand into ``tests/benchmarks/baselines/`` and committed.
"""
