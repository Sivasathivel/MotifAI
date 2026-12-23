"""Shared method for the runtime benchmarks (spec section 19).

* Cold (first operation of a fresh workflow) and warm (after ``warm_after`` operations) are
  reported separately.
* Percentiles are nearest-rank p50/p95/p99, in milliseconds.
* Variants of one benchmark run interleaved over at least ``reps`` repetitions so that drift of
  the machine hits all of them alike.
* Every result file carries its metadata: commit, Python, dependency versions, host description
  (the same data as ``motif-ai resources --json``).  Numbers are never quoted without it.
* Nothing here changes the SDK: benchmarks only read it.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import json
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time
from importlib import metadata
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

SCHEMA = 1
WARM_AFTER = 20                       # operations before "warm" starts (section 19)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_OUT = os.path.join(ROOT, "tests", "benchmarks", "results")

# The runtime (milestone M2) does not exist yet: results leave its slot explicit.
RUNTIME_SLOT = {"available": False, "reason": "runtime executor arrives in milestone M2"}


# -- statistics ---------------------------------------------------------------------------------
def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100) of a non-empty sequence."""
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[rank - 1]


def summarize_ms(seconds: Sequence[float]) -> Dict[str, Any]:
    """p50/p95/p99, mean, min, max in milliseconds, and the sample count."""
    if not seconds:
        return {"n": 0}
    ms = [s * 1000.0 for s in seconds]
    return {"n": len(ms), "p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95),
            "p99_ms": percentile(ms, 99), "mean_ms": sum(ms) / len(ms),
            "min_ms": min(ms), "max_ms": max(ms)}


def median(values: Sequence[float]) -> float:
    return percentile(values, 50)


# -- one timed run ------------------------------------------------------------------------------
def peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024      # macOS bytes, Linux KiB


class Probe:
    """Wall time, process CPU time and thread count around a block."""

    def __enter__(self) -> "Probe":
        self.wall0, self.cpu0 = time.perf_counter(), time.process_time()
        return self

    def __exit__(self, *exc) -> None:
        self.wall = time.perf_counter() - self.wall0
        self.cpu = time.process_time() - self.cpu0
        self.threads = threading.active_count()
        self.rss = peak_rss_bytes()


def time_ops(op: Callable[[int], Any], count: int) -> List[float]:
    """Latency in seconds of ``op(i)`` for i in range(count)."""
    out = []
    for i in range(count):
        start = time.perf_counter()
        op(i)
        out.append(time.perf_counter() - start)
    return out


def cold_warm(latencies: Sequence[float], warm_after: int = WARM_AFTER) -> Dict[str, Any]:
    """Split one run's latencies: the first op is cold; ops after ``warm_after`` are warm."""
    return {"cold_ms": latencies[0] * 1000.0 if latencies else None,
            "warm": summarize_ms(latencies[warm_after:])}


def interleave(variants: Dict[str, Callable[[], Any]], reps: int) -> Dict[str, List[Any]]:
    """Run each variant once per repetition, rotating the start so no variant always goes first."""
    names = list(variants)
    results: Dict[str, List[Any]] = {name: [] for name in names}
    for rep in range(reps):
        shift = rep % len(names)
        for name in names[shift:] + names[:shift]:
            results[name].append(variants[name]())
    return results


@contextlib.contextmanager
def scratch_data_dir() -> Iterator[str]:
    """Point the SDK's data folder at a throw-away directory for the duration of a run."""
    previous = os.environ.get("MOTIF_AI_DATA_DIR")
    with tempfile.TemporaryDirectory(prefix="motif-bench-") as folder:
        os.environ["MOTIF_AI_DATA_DIR"] = folder
        try:
            yield folder
        finally:
            if previous is None:
                os.environ.pop("MOTIF_AI_DATA_DIR", None)
            else:
                os.environ["MOTIF_AI_DATA_DIR"] = previous


# -- metadata and result files ------------------------------------------------------------------
def _git(*args: str) -> Optional[str]:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def host_metadata() -> Dict[str, Any]:
    from motif_ai.runtime.resources import discover
    deps = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()
                  if d.metadata and d.metadata["Name"])
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "system": platform.platform(),
        "resources": discover().to_dict(),
        "tuning": tuning_metadata(),
        "dependencies": deps,
    }


def tuning_metadata() -> Dict[str, Any]:
    """What was in force when the numbers were taken, so that runs can be compared properly:
    the vector-search policy and embedder threads the SDK used, the load on the host, and what
    the runtime would choose for this host now (``runtime_plan``)."""
    import os as _os
    from motif_ai.core.cpu_permits import cpu_permit_settings
    from motif_ai.core.embedding import embedder_threads
    from motif_ai.core.memory import vector_search_settings
    from motif_ai.runtime import tuning
    from motif_ai.runtime.resources import cpu_permits, discover
    resources = discover()
    try:
        load = [round(x, 2) for x in _os.getloadavg()]
    except (AttributeError, OSError):
        load = None
    threads, slots, busy = tuning.plan(resources)
    return {
        "cpu_permits": cpu_permit_settings()["count"],  # None = unlimited
        "vector_search": vector_search_settings(),     # slots None = 4 per store, wait False = skip
        "embedder_threads": embedder_threads(),         # None = the ONNX runtime decides
        "load_average_1_5_15": load,
        "cpu_permits_available": cpu_permits(resources.cpu_eff),
        "runtime_plan": {"embedder_threads": threads, "vector_slots": slots,
                         "cpu_permits": tuning.cpu_permit_count(resources),
                         "busy_cpus_deducted": busy},
    }


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def make_result(benchmark: str, title: str, parameters: Dict[str, Any],
                variants: Dict[str, Any], summary: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The result document.  ``summary`` maps a metric name to ``{"value", "unit", "gate"}``
    where ``gate`` is ``"p50"``, ``"p95"``, ``"max"`` (then the entry also has ``limit``, in the same
    unit) or ``None`` (not used by ``compare``)."""
    return {"schema": SCHEMA, "benchmark": benchmark, "title": title, "created": now_utc(),
            "metadata": host_metadata(), "parameters": parameters, "variants": variants,
            "runtime": RUNTIME_SLOT, "summary": summary}


def write_result(result: Dict[str, Any], out_dir: str = DEFAULT_OUT) -> str:
    os.makedirs(out_dir, exist_ok=True)
    host = result["metadata"]["machine"] or "host"
    path = os.path.join(out_dir, f"{result['benchmark']}-{host}-{result['created']}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, default=str)
    return path


def apply_env_tuning() -> Dict[str, str]:
    """Set the SDK's tuning from environment variables, for runs that do not go through the
    launcher (the benchmarks call the SDK directly).  Returns what was applied; it also lands in
    the result metadata (``tuning``), so runs with different settings are not compared.

    ``BM_CPU_PERMITS`` (``off`` or a number), ``BM_VECTOR_SLOTS`` (a number), ``BM_VECTOR_WAIT``
    (``on``/``off``) and ``BM_EMBEDDER_THREADS`` (a number).  A variable that is not set leaves
    the SDK's own default."""
    from motif_ai.core.cpu_permits import configure_cpu_permits
    from motif_ai.core.embedding import set_embedder_threads
    from motif_ai.core.memory import configure_vector_search
    applied: Dict[str, str] = {}
    env = os.environ
    if env.get("BM_EMBEDDER_THREADS"):
        set_embedder_threads(int(env["BM_EMBEDDER_THREADS"]))
        applied["embedder_threads"] = env["BM_EMBEDDER_THREADS"]
    if env.get("BM_CPU_PERMITS"):
        value = env["BM_CPU_PERMITS"]
        configure_cpu_permits(None if value == "off" else int(value))
        applied["cpu_permits"] = value
    if env.get("BM_VECTOR_SLOTS") or env.get("BM_VECTOR_WAIT"):
        slots = int(env["BM_VECTOR_SLOTS"]) if env.get("BM_VECTOR_SLOTS") else None
        configure_vector_search(slots, wait=env.get("BM_VECTOR_WAIT", "off") == "on")
        applied["vector_search"] = f"slots={slots} wait={env.get('BM_VECTOR_WAIT', 'off')}"
    return applied


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--reps", type=int, default=5, help="interleaved repetitions (min 5 for "
                        "a baseline; default 5)")
    parser.add_argument("--quick", action="store_true", help="small sizes, for a smoke run only")
    parser.add_argument("--out", default=DEFAULT_OUT, help="folder for result files")
    return parser


def main_for(run: Callable[..., Dict[str, Any]], description: str) -> int:
    args = base_parser(description).parse_args()
    if args.reps < 1:
        print("--reps must be at least 1", file=sys.stderr)
        return 2
    if args.reps < 5 and not args.quick:
        print("note: fewer than 5 repetitions is not a valid baseline (spec section 19)",
              file=sys.stderr)
    apply_env_tuning()
    result = run(reps=args.reps, quick=args.quick)
    path = write_result(result, args.out)
    for name, entry in result["summary"].items():
        print(f"{name:48} {entry['value']:>12.3f} {entry['unit']}")
    print(f"wrote {path}")
    return 0
