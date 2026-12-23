"""T-INF-DIFF on the shipped examples: each one, in demo mode (no API key), plain against
``motif-ai run`` (transformer and early starts on): same exit status, same output once timings,
ids and colours are removed.

Lines are compared as a sorted list, not in order: the agents of an episode round run together
under the runtime (S3, by design), so their lines interleave differently.  Set
``MOTIF_DIFF_RUN_EXAMPLES=1`` to run them (CI does); they take about half a minute each."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pytest

pytestmark = [pytest.mark.differential, pytest.mark.skipif(
    os.environ.get("MOTIF_DIFF_RUN_EXAMPLES") != "1",
    reason="set MOTIF_DIFF_RUN_EXAMPLES=1 to run the shipped examples both ways")]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES = sorted(f for f in os.listdir(os.path.join(ROOT, "examples")) if f.endswith(".py"))

_NOISE = [
    (re.compile(r"\x1b\[[0-9;]*m"), ""),                          # colours
    (re.compile(r"\[\d\d:\d\d:\d\d\]"), "[time]"),
    (re.compile(r"(trace|span)=[0-9a-f]+"), r"\1=ID"),
    (re.compile(r"\b[0-9a-f]{32}\b"), "ID"),
    (re.compile(r"latency=[0-9.]+s"), "latency=T"),
    (re.compile(r"mem=-?[0-9.]+[KMG]?B"), "mem=M"),
    (re.compile(r"\b\d+\.\d+s\b"), "T"),
    (re.compile(r"trace_id[=:] ?\"?[0-9a-f]+…?"), "trace_id=ID"),
    (re.compile(r"(\"[a-z_]*(?:latency|duration|seconds|elapsed|time)[a-z_]*\": )[0-9.eE+-]+"), r"\1T"),
    (re.compile(r"(\"[a-z_]*memory[a-z_]*\": )-?[0-9.eE+-]+"), r"\1M"),     # process memory deltas
    (re.compile(r"\b[0-9a-f]{12,}\b"), "ID"),
]


def normalise(text: str):
    lines = []
    for line in text.splitlines():
        for pattern, replacement in _NOISE:
            line = pattern.sub(replacement, line)
        if line.strip():
            lines.append(line)
    return sorted(lines)


@pytest.fixture(scope="module", autouse=True)
def keep_the_examples_output():
    """The examples write into the repository's ``output/`` folder: put it back afterwards."""
    folder = os.path.join(ROOT, "output")
    saved = tempfile.mkdtemp(prefix="motif-output-")
    backup = os.path.join(saved, "output")
    existed = os.path.isdir(folder)
    if existed:
        shutil.copytree(folder, backup)
    yield
    shutil.rmtree(folder, ignore_errors=True)
    if existed:
        shutil.copytree(backup, folder)
    shutil.rmtree(saved, ignore_errors=True)


def run(example: str, runtime: bool):
    work = tempfile.mkdtemp(prefix="motif-example-")
    try:
        env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
        env.update(MOTIF_AI_DATA_DIR=os.path.join(work, "data"), PYTHONHASHSEED="0",
                   PYTHONPATH=os.pathsep.join(filter(None, [ROOT, env.get("PYTHONPATH")])))
        script = os.path.join(ROOT, "examples", example)
        command = ([sys.executable, "-m", "motif_ai", "run", script] if runtime
                   else [sys.executable, script])
        done = subprocess.run(command, capture_output=True, text=True, env=env, cwd=work,
                              timeout=300)
        return done.returncode, normalise(done.stdout), normalise(done.stderr)
    finally:
        shutil.rmtree(work, ignore_errors=True)


@pytest.mark.parametrize("example", EXAMPLES)
def test_example_runs_the_same_with_the_runtime(example):
    plain_code, plain_out, plain_err = run(example, runtime=False)
    run_code, run_out, run_err = run(example, runtime=True)
    assert run_code == plain_code
    assert run_out == plain_out
    assert [l for l in run_err if "Traceback" in l] == [l for l in plain_err if "Traceback" in l]
