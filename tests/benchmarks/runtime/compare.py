"""Regression check between two result files of one benchmark (spec section 19 proposal).

    python3 -m tests.benchmarks.runtime.compare BASELINE.json NEW.json [--p50 10] [--p95 20] [--force]

Only metrics whose ``gate`` is ``p50``, ``p95``, ``max`` or ``min`` are judged: a rise of more than 10%
(p50) or 20% (p95) is a regression; a ``max`` metric is a regression above its own ``limit``
(an absolute limit of the spec, checked whatever the baseline holds); a ``min`` metric is a regression below its own ``limit`` (an absolute floor).  Exit status 0: none; 1: at least one regression; 2: files not
comparable (different benchmark, host, Python or CPU count; ``--force`` overrides the host check).
The thresholds are proposals, to be confirmed after baselines exist on the reference hosts.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Tuple


def load(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def comparable(old: Dict[str, Any], new: Dict[str, Any]) -> List[str]:
    """Reasons the two results cannot be compared (empty list: they can)."""
    problems = []
    if old.get("benchmark") != new.get("benchmark"):
        problems.append(f"different benchmarks: {old.get('benchmark')} vs {new.get('benchmark')}")
    a, b = old.get("metadata", {}), new.get("metadata", {})
    for label, get in (("machine", lambda m: m.get("machine")),
                       ("python", lambda m: m.get("python")),
                       ("cpu_eff", lambda m: (m.get("resources") or {}).get("cpu_eff")),
                       ("memory_bytes", lambda m: (m.get("resources") or {}).get("memory_bytes"))):
        if get(a) != get(b):
            problems.append(f"different {label}: {get(a)} vs {get(b)}")
    # The slots and threads in force change the numbers; a result without the record (taken
    # before it existed) is not held against the other.
    ta, tb = a.get("tuning"), b.get("tuning")
    if ta and tb:
        for key in ("vector_search", "embedder_threads", "cpu_permits"):
            if ta.get(key) != tb.get(key):
                problems.append(f"different {key}: {ta.get(key)} vs {tb.get(key)}")
    return problems


def judge(old: Dict[str, Any], new: Dict[str, Any], p50: float, p95: float
          ) -> Tuple[List[str], List[str]]:
    """``(regressions, notes)``."""
    limits = {"p50": p50, "p95": p95}
    regressions, notes = [], []
    for name, entry in sorted(new.get("summary", {}).items()):
        gate = entry.get("gate")
        if gate == "min":                  # an absolute floor of the spec (a speed-up, a coverage)
            line = (f"{name}: {entry['value']:.3f} {entry['unit']} "
                    f"(floor {entry['limit']:.3f} {entry['unit']})")
            (regressions if entry["value"] < entry["limit"] else notes).append(line)
            continue
        if gate == "max":                  # an absolute limit of the spec, not a change
            line = (f"{name}: {entry['value']:.3f} {entry['unit']} "
                    f"(limit {entry['limit']:.3f} {entry['unit']})")
            (regressions if entry["value"] > entry["limit"] else notes).append(line)
            continue
        if gate not in limits:
            continue
        before = old.get("summary", {}).get(name)
        if before is None:
            notes.append(f"{name}: not in the baseline")
            continue
        if before["value"] <= 0:
            continue
        change = (entry["value"] - before["value"]) / before["value"] * 100.0
        line = (f"{name}: {before['value']:.3f} -> {entry['value']:.3f} {entry['unit']} "
                f"({change:+.1f}%, limit {limits[gate]:.0f}%)")
        (regressions if change > limits[gate] else notes).append(line)
    return regressions, notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline")
    parser.add_argument("new")
    parser.add_argument("--p50", type=float, default=10.0, help="allowed p50 rise, percent")
    parser.add_argument("--p95", type=float, default=20.0, help="allowed p95 rise, percent")
    parser.add_argument("--force", action="store_true", help="compare across different hosts")
    args = parser.parse_args()
    old, new = load(args.baseline), load(args.new)
    problems = comparable(old, new)
    if problems and not (args.force and old.get("benchmark") == new.get("benchmark")):
        print("not comparable:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    regressions, notes = judge(old, new, args.p50, args.p95)
    for line in notes:
        print("ok         " + line)
    for line in regressions:
        print("REGRESSION " + line)
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main())
