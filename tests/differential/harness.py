"""Differential harness (spec 20, T-INF-DIFF; used from milestone M3).

``run_program`` executes a program file in a mode and returns what it did; ``compare`` checks the
equivalence target of section 9.1 on two such runs: the same value printed by the program, and the
same sequence of model calls *per agent*.  Calls of different agents may interleave differently
(that is the point of the runtime), so they are compared per agent, not globally.

Modes: ``plain`` (``python program.py``) and ``runtime`` (``motif-ai run program.py``).  The
runtime does not overlap anything before milestone M2/M3, so until then ``runtime`` mode is a
launch through the CLI only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODES = ("plain", "runtime")


@dataclass
class Run:
    mode: str
    returncode: int
    result: Any                                   # JSON the program printed last, or None
    calls: Dict[str, List[Dict[str, str]]]        # agent -> [{"prompt", "reply"}, ...] in order
    stdout: str = ""
    stderr: str = ""
    data_dir: str = field(default="", repr=False)


def _command(mode: str, program: str, args: Sequence[str]) -> List[str]:
    if mode == "plain":
        return [sys.executable, program, *args]
    if mode == "runtime":
        return [sys.executable, "-m", "motif_ai", "run", program, "--", *args]
    raise ValueError(f"unknown mode {mode!r}; use one of {MODES}")


def run_program(program: str, mode: str, args: Sequence[str] = (), *,
                env: Optional[Dict[str, str]] = None, timeout: float = 120.0) -> Run:
    """Run ``program`` in ``mode`` with a fresh data folder and a fresh trace file."""
    with tempfile.TemporaryDirectory(prefix="motif-diff-") as folder:
        trace = os.path.join(folder, "trace.jsonl")
        child_env = dict(os.environ, MOTIF_AI_DATA_DIR=os.path.join(folder, "data"),
                         MOTIF_DIFF_TRACE=trace,
                         PYTHONPATH=os.pathsep.join(filter(None, [ROOT, os.environ.get("PYTHONPATH")])))
        child_env.update(env or {})
        done = subprocess.run(_command(mode, program, args), capture_output=True, text=True,
                              env=child_env, timeout=timeout, cwd=os.path.dirname(program) or None)
        calls: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        if os.path.exists(trace):
            with open(trace, encoding="utf-8") as handle:
                for line in handle:
                    entry = json.loads(line)
                    calls[entry["agent"]].append({"prompt": entry["prompt"], "reply": entry["reply"]})
    last = [l for l in done.stdout.splitlines() if l.strip()][-1:] or [""]
    try:
        result = json.loads(last[0])
    except ValueError:
        result = None
    return Run(mode, done.returncode, result, dict(calls), done.stdout, done.stderr)


def compare(a: Run, b: Run) -> List[str]:
    """Differences between two runs of one program; an empty list means equivalent."""
    problems = []
    if a.returncode != b.returncode:
        problems.append(f"exit status differs: {a.mode}={a.returncode} {b.mode}={b.returncode}")
    if a.result != b.result:
        problems.append(f"printed result differs: {a.result!r} vs {b.result!r}")
    for agent in sorted(set(a.calls) | set(b.calls)):
        left, right = a.calls.get(agent, []), b.calls.get(agent, [])
        if left != right:
            first = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y),
                         min(len(left), len(right)))
            problems.append(f"agent {agent!r}: call sequence differs at call {first} "
                            f"({len(left)} vs {len(right)} calls)")
    return problems


def assert_equivalent(program: str, args: Sequence[str] = (),
                      modes: Sequence[str] = MODES) -> None:
    """Run ``program`` in each of two ``modes`` and raise AssertionError listing the differences."""
    first, second = (run_program(program, m, args) for m in modes)
    problems = compare(first, second)
    assert not problems, "\n".join(problems) + f"\n--- {second.mode} stderr ---\n{second.stderr}"
