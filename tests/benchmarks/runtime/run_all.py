"""Run BM-01, BM-02, BM-03, BM-04, BM-05, BM-06, BM-07, BM-08, BM-09, BM-10, BM-12, BM-13, BM-14, BM-15, BM-16, BM-17, BM-18, BM-19, BM-20 and BM-21 in order and write one file per benchmark plus an
index file that lists them.

    python3 -m tests.benchmarks.runtime.run_all [--reps 5] [--quick] [--out DIR] [--only BM-01 BM-03]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from tests.benchmarks.runtime import (bm01_dispatch, bm02_turn, bm03_io_concurrency,
                                bm04_cpu_saturation, bm05_inference, bm06_provenance, bm07_transform, bm08_episode_rounds, bm09_procpool, bm10_memory_contention, bm12_replay, bm13_journal, bm14_resume, bm15_guardrails, bm16_providers, bm17_events, bm18_policy, bm19_serve, bm20_async_io, bm21_workflow_processes, harness as h)

SUITE = {"BM-01": bm01_dispatch, "BM-02": bm02_turn, "BM-03": bm03_io_concurrency,
         "BM-04": bm04_cpu_saturation, "BM-05": bm05_inference, "BM-06": bm06_provenance, "BM-07": bm07_transform, "BM-08": bm08_episode_rounds, "BM-09": bm09_procpool, "BM-10": bm10_memory_contention, "BM-12": bm12_replay, "BM-13": bm13_journal, "BM-14": bm14_resume, "BM-15": bm15_guardrails, "BM-16": bm16_providers, "BM-17": bm17_events, "BM-18": bm18_policy, "BM-19": bm19_serve, "BM-20": bm20_async_io, "BM-21": bm21_workflow_processes}


def main() -> int:
    parser = h.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=sorted(SUITE), metavar="BM",
                        help="run only these benchmarks")
    args = parser.parse_args()
    if args.reps < 1:
        print("--reps must be at least 1", file=sys.stderr)
        return 2
    h.apply_env_tuning()
    names = args.only or list(SUITE)
    files = {}
    for name in names:
        started = time.time()
        print(f"== {name}: {SUITE[name].__doc__.splitlines()[0]}", flush=True)
        result = SUITE[name].run(reps=args.reps, quick=args.quick)
        files[name] = os.path.basename(h.write_result(result, args.out))
        print(f"   done in {time.time() - started:.0f}s -> {files[name]}", flush=True)
    index = {"schema": h.SCHEMA, "created": h.now_utc(), "reps": args.reps, "quick": args.quick,
             "files": files, "metadata": h.host_metadata()}
    path = os.path.join(args.out, f"index-{index['metadata']['machine']}-{index['created']}.json")
    os.makedirs(args.out, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2, sort_keys=True)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
