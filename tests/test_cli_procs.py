"""``ps``, ``stop``, ``validate`` and ``bench`` (M7-3): what is running, ending it only when it is
verifiably the run's own process, and checks that import nothing."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from test_hitl import runs
from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)

SLEEPER = '''
import sys, time
from motif_ai import AgentNode, CustomLLM, Workflow
wf = Workflow("sl", memory=None)
AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **kw: "ok"))
wf.send("A", "go")
print("READY", flush=True)
time.sleep(60)
'''


@pytest.fixture
def running(tmp_path, env):
    """A run in progress (its process is a child of the test, reaped by a thread)."""
    (tmp_path / "motif-ai.toml").write_text('name = "shared"\n')   # one store for every run here
    script = tmp_path / "sleeper.py"
    script.write_text(SLEEPER)
    proc = subprocess.Popen([sys.executable, "-m", "motif_ai", "run", str(script)], env=env,
                            cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    threading.Thread(target=proc.wait, daemon=True).start()
    assert proc.stdout.readline().strip() == "READY"
    yield proc
    if proc.poll() is None:
        proc.kill()


def the_run(tmp_path):
    return runs(tmp_path)[-1]


def test_ps_lists_the_active_run_and_writes_nothing(tmp_path, env, running):
    shown = json.loads(motif(tmp_path, env, "ps", "--json").stdout)["runs"]
    assert len(shown) == 1 and shown[0]["process"] == "running" and shown[0]["pid"] == running.pid
    assert shown[0]["ops"] >= 1
    text = motif(tmp_path, env, "ps")
    assert shown[0]["run_id"] in text.stdout and "running" in text.stdout
    assert the_run(tmp_path)["status"] == "inprogress"


def test_ps_shows_a_dead_process_without_marking_the_run(tmp_path, env, running):
    os.kill(running.pid, signal.SIGKILL)
    running.wait()
    time.sleep(0.3)
    shown = json.loads(motif(tmp_path, env, "ps", "--json").stdout)["runs"]
    assert shown[0]["process"] == "dead"
    assert the_run(tmp_path)["status"] == "inprogress"        # ps did not write


def test_ps_all_includes_finished_runs_and_says_when_nothing_is_active(tmp_path, env):
    script = tmp_path / "quick.py"
    script.write_text("print('x')")
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    assert "no active runs" in motif(tmp_path, env, "ps").stdout
    every = json.loads(motif(tmp_path, env, "ps", "--all", "--json").stdout)["runs"]
    assert len(every) == 1 and every[0]["status"] == "completed"


def test_stop_ends_the_run_gracefully(tmp_path, env, running):
    run = the_run(tmp_path)["run_id"]
    done = motif(tmp_path, env, "stop", run)
    assert done.returncode == 0, done.stderr
    assert "SIGTERM" in done.stdout
    running.wait(10)
    assert the_run(tmp_path)["status"] == "interrupted" and running.returncode == 143


def test_stop_force_kills_and_the_run_reads_as_crashed(tmp_path, env, running):
    run = the_run(tmp_path)["run_id"]
    done = motif(tmp_path, env, "stop", run, "--force")
    assert done.returncode == 0 and "SIGKILL" in done.stdout
    running.wait(10)
    other = tmp_path / "other.py"
    other.write_text("print('y')")
    assert motif(tmp_path, env, "run", str(other)).returncode == 0   # same app: marks the crash
    assert [r["status"] for r in runs(tmp_path) if r["run_id"] == run] == ["crashed"]


def test_stop_refuses_a_run_without_a_process_token(tmp_path, env, running):
    row = the_run(tmp_path)
    store = store_of(tmp_path)
    host = json.loads(row["host_json"])
    host.pop("pid_start")
    store._conn.execute("UPDATE runs SET host_json=? WHERE run_id=?", (json.dumps(host), row["run_id"]))
    store.close()
    refused = motif(tmp_path, env, "stop", row["run_id"])
    assert refused.returncode == 4 and "cannot be verified" in refused.stderr
    assert running.poll() is None                               # nothing was signalled


def test_stop_refuses_when_the_pid_is_another_process_now(tmp_path, env, running):
    row = the_run(tmp_path)
    store = store_of(tmp_path)
    host = json.loads(row["host_json"])
    host["pid_start"] = "not-the-token"
    store._conn.execute("UPDATE runs SET host_json=? WHERE run_id=?", (json.dumps(host), row["run_id"]))
    store.close()
    refused = motif(tmp_path, env, "stop", row["run_id"])
    assert refused.returncode == 2 and "gone" in refused.stderr
    assert running.poll() is None


def test_stop_unknown_finished_and_other_host_runs(tmp_path, env):
    assert motif(tmp_path, env, "stop", "nope").returncode == 2
    script = tmp_path / "quick.py"
    script.write_text("print('x')")
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    done = motif(tmp_path, env, "stop", the_run(tmp_path)["run_id"])
    assert done.returncode == 2 and "not active" in done.stderr


def test_a_run_whose_pid_was_reused_is_marked_crashed(tmp_path, env, running):
    row = the_run(tmp_path)
    store = store_of(tmp_path)
    host = json.loads(row["host_json"])
    host["pid_start"] = "an-earlier-process"                  # same pid, another process's token
    store._conn.execute("UPDATE runs SET host_json=? WHERE run_id=?", (json.dumps(host), row["run_id"]))
    store.close()
    other = tmp_path / "other.py"
    other.write_text("print('y')")
    assert motif(tmp_path, env, "run", str(other)).returncode == 0
    assert [r["status"] for r in runs(tmp_path) if r["run_id"] == row["run_id"]] == ["crashed"]


def test_the_process_token_is_stable_and_differs_between_processes():
    from motif_ai.runtime import procinfo
    mine = procinfo.token(os.getpid())
    assert mine and mine == procinfo.token(os.getpid())
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        assert procinfo.token(other.pid) not in (None, mine)
        assert procinfo.same_process(other.pid, procinfo.token(other.pid)) is True
        assert procinfo.same_process(other.pid, "x") is False
        assert procinfo.same_process(other.pid, None) is None
    finally:
        other.kill()
        other.wait()
    assert procinfo.same_process(other.pid, "x") is False       # gone


# -- validate ----------------------------------------------------------------------------------
GOOD = '''
from motif_ai import AgentNode, ServiceNode, Workflow
wf = Workflow("shop", memory=None)
AgentNode(wf, "Clerk", role="r")
ServiceNode(wf, "pay", lambda x: x)
'''


def project(tmp_path, code=GOOD, toml=""):
    (tmp_path / "app.py").write_text(code)
    if toml:
        (tmp_path / "motif-ai.toml").write_text(toml)
    return str(tmp_path / "app.py")


def test_validate_a_good_application(tmp_path, env):
    path = project(tmp_path, toml='[hitl]\npause_before = ["shop:Clerk"]\napprove = ["shop:Clerk:t"]\n')
    done = motif(tmp_path, env, "validate", path, "--json")
    report = json.loads(done.stdout)
    assert done.returncode == 0 and report["ok"] and not report["errors"] and not report["warnings"]
    assert report["names"] == {"workflows": ["shop"], "agents": ["Clerk"], "services": ["pay"]}


def test_validate_reports_errors_and_exits_1(tmp_path, env):
    path = project(tmp_path, code="def broken(:\n", toml='[policy]\nmax_turns = 1\n')
    done = motif(tmp_path, env, "validate", path)
    assert done.returncode == 1 and "error:" in done.stdout and "not ok" in done.stdout


@pytest.mark.parametrize("toml,word", [
    ('[hitl]\npause_before = ["a:b:c"]\n', "[hitl]"),
    ('[hitl]\npause_on = ["budget"]\n', "needs max_turns"),
    ('[policy]\npause_at = 5.0\n', "pause_at"),
    ('[guardrails]\ninput_guardrails = [{type = "nope"}]\n', "[guardrails]"),
    ('[nonsense]\nx = 1\n', "configuration")])
def test_validate_finds_configuration_errors(tmp_path, env, toml, word):
    done = motif(tmp_path, env, "validate", project(tmp_path, toml=toml))
    assert done.returncode == 1 and word in done.stdout


def test_validate_checks_the_agent_os_variables(tmp_path, env):
    path = project(tmp_path)
    for name, raw in (("MOTIF_AGENTOS_POLICY", '{"x": 1}'), ("MOTIF_AGENTOS_RESOURCES", "{nope"),
                      ("MOTIF_AGENTOS_GUARDRAILS", '{"input_guardrails": [{"type": "nope"}]}')):
        done = motif(tmp_path, env, "validate", path, **{name: raw})
        assert done.returncode == 1 and name in done.stdout, name


def test_a_selector_that_names_nothing_is_a_warning_and_strict_fails_it(tmp_path, env):
    path = project(tmp_path, toml='[hitl]\npause_after = ["shop:Ghost"]\n')
    soft = motif(tmp_path, env, "validate", path)
    assert soft.returncode == 0 and "warning:" in soft.stdout and "Ghost" in soft.stdout
    assert motif(tmp_path, env, "validate", path, "--strict").returncode == 1


def test_validate_imports_nothing(tmp_path, env):
    marker = tmp_path / "imported.txt"
    (tmp_path / "boom.py").write_text(f"open({str(marker)!r}, 'w').write('x')\n")
    path = project(tmp_path, code="import boom\n" + GOOD, toml=(
        '[guardrails]\ninput_guardrails = [{type = "function", ref = "boom:check"}]\n'))
    done = motif(tmp_path, dict(env, PYTHONPATH=str(tmp_path)), "validate", path)
    assert done.returncode == 0, done.stdout
    assert not marker.exists()                                  # neither the app nor the guard ran


def test_validate_a_missing_path_is_a_usage_error(tmp_path, env):
    assert motif(tmp_path, env, "validate", str(tmp_path / "nope.py")).returncode == 2


# -- bench -------------------------------------------------------------------------------------
def test_bench_lists_and_validates_names(tmp_path, env):
    listed = motif(tmp_path, env, "bench", "--list")
    assert listed.returncode == 0 and "BM-15" in listed.stdout and "BM-18" in listed.stdout
    bad = motif(tmp_path, env, "bench", "BM-99")
    assert bad.returncode == 2 and "unknown benchmark" in bad.stderr
    assert motif(tmp_path, env, "bench", "BM-15", "BM-18", "--compare", "x").returncode == 2


def test_bench_runs_one_suite_quickly(tmp_path, env):
    out = tmp_path / "bench-out"
    done = motif(tmp_path, env, "bench", "BM-18", "--quick", "--reps", "1", "--out", str(out))
    assert done.returncode == 0, done.stderr
    assert any(n.startswith("BM-18") for n in os.listdir(out))
