"""The Linux-container recipe builds the right docker command (no Docker is needed) and the
benchmarks take their tuning from the environment."""
import os
import shutil
import subprocess

import pytest

from tests.benchmarks.runtime import harness as h

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "tests", "benchmarks", "runtime", "linux_container.sh")
needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _dry(*args):
    return subprocess.run(["bash", SCRIPT, *args, "--dry-run"], capture_output=True, text=True,
                          timeout=30)


@needs_bash
def test_limits_reach_the_docker_command():
    out = _dry("--cpus", "0.5", "--cpuset", "0", "--memory", "256m", "--reps", "7", "bench")
    assert out.returncode == 0, out.stderr
    line = out.stdout
    assert "--cpus 0.5" in line and "--memory 256m" in line and "--memory-swap 256m" in line
    assert "--cpuset-cpus 0" in line and "bench 7 /out/0.5cpu-256m-set0" in line
    assert ":/src:ro" in line                                   # the repository is not writable


@needs_bash
def test_defaults_are_one_cpu_and_512_mib_and_a_command_is_required():
    out = _dry("tests")
    assert "--cpus 1" in out.stdout and "--memory 512m" in out.stdout
    assert "--cpuset-cpus" not in out.stdout
    missing = subprocess.run(["bash", SCRIPT], capture_output=True, text=True, timeout=30)
    assert missing.returncode == 2
    bad = subprocess.run(["bash", SCRIPT, "--reps", "x", "tests"], capture_output=True, text=True,
                         timeout=30)
    assert bad.returncode == 2


@needs_bash
def test_a_missing_docker_is_reported_not_a_traceback():
    out = subprocess.run(["bash", SCRIPT, "info"], capture_output=True, text=True, timeout=30,
                         env=dict(os.environ, DOCKER="no-such-docker-cli"))
    assert out.returncode == 127 and "not found" in out.stderr


@needs_bash
def test_the_script_inside_the_container_is_valid_bash():
    source = open(SCRIPT).read()
    inner = source.split("<<'INNER' || true\n", 1)[1].split("\nINNER\n", 1)[0]
    check = subprocess.run(["bash", "-n"], input=inner, capture_output=True, text=True)
    assert check.returncode == 0, check.stderr


def test_benchmarks_take_cpu_permits_and_vector_policy_from_the_environment(monkeypatch):
    from motif_ai.core.cpu_permits import configure_cpu_permits, cpu_permit_settings
    from motif_ai.core.memory import configure_vector_search, vector_search_settings
    monkeypatch.setenv("BM_CPU_PERMITS", "3")
    monkeypatch.setenv("BM_VECTOR_SLOTS", "5")
    monkeypatch.setenv("BM_VECTOR_WAIT", "on")
    monkeypatch.delenv("BM_EMBEDDER_THREADS", raising=False)
    try:
        applied = h.apply_env_tuning()
        assert applied["cpu_permits"] == "3" and cpu_permit_settings()["count"] == 3
        settings = vector_search_settings()
        assert settings["slots"] == 5 and settings["wait"] is True
        assert h.tuning_metadata()["cpu_permits"] == 3          # recorded with the result
        monkeypatch.setenv("BM_CPU_PERMITS", "off")
        h.apply_env_tuning()
        assert cpu_permit_settings()["count"] is None
    finally:
        configure_cpu_permits(None)
        configure_vector_search()


def test_nothing_is_changed_when_no_variable_is_set(monkeypatch):
    for name in ("BM_CPU_PERMITS", "BM_VECTOR_SLOTS", "BM_VECTOR_WAIT", "BM_EMBEDDER_THREADS"):
        monkeypatch.delenv(name, raising=False)
    assert h.apply_env_tuning() == {}
