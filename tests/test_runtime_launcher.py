"""T-APP-01 / T-APP-03 / T-FT-01 / T-FT-02 (M1 parts) and the CLI."""
import json
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from motif_ai.runtime import runstore

SCRIPTS = {
    "ok": "print('hi')",
    "exit3": "import sys; sys.exit(3)",
    "exit_none": "import sys; sys.exit(None)",
    "exit_msg": "import sys; sys.exit('boom')",
    "raises": "raise ValueError('x')",
    "env": ("import sys, os\nprint(__name__, sys.argv[1:], os.getcwd(), os.environ.get('FOO'),"
            " sys.path[0] == os.path.dirname(os.path.abspath(__file__)))"),
}


def _run(args, **kw):
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, **kw)


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_matches_plain_python(tmp_path, name):
    script = tmp_path / "app.py"
    script.write_text(SCRIPTS[name])
    env = dict(os.environ, FOO="bar")
    plain = _run([str(script), "a", "--b"], cwd=str(tmp_path), env=env)
    ours = _run(["-m", "motif_ai", "run", str(script), "--", "a", "--b"],
                cwd=str(tmp_path), env=env)
    assert ours.returncode == plain.returncode
    assert ours.stdout == plain.stdout
    assert ("Error" in ours.stderr) == ("Error" in plain.stderr)
    if name == "raises":
        assert "motif_ai" not in ours.stderr and "runpy" not in ours.stderr


def test_run_is_recorded(tmp_path):
    script = tmp_path / "app.py"
    script.write_text("import sys; sys.exit(4)")
    assert _run(["-m", "motif_ai", "run", str(script), "--", "x", "--token=abcd1234"]).returncode == 4
    out = json.loads(_run(["-m", "motif_ai", "runs", "list", "--json"]).stdout)
    run = out["runs"][0]
    assert out["schema"] == 1 and run["status"] == "failed" and run["exit_code"] == 4
    assert run["argv"][1:] == ["x", "--token=[REDACTED:argument]"] and run["application_id"] == "app.py"
    assert run["code_hash"] and run["host"]["pid"]


def test_plain_import_does_not_load_runtime():            # T-APP-03
    code = ("import sys, motif_ai; before = list(sys.meta_path);"
            "assert not [m for m in sys.modules if m.startswith(('motif_ai.runtime','motif_ai.cli'))];"
            "print('ok')")
    assert _run(["-c", code]).stdout.strip() == "ok"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("sig,code", [(signal.SIGTERM, 143), (signal.SIGINT, 130)])
def test_signal_exit_codes_and_status(tmp_path, sig, code):
    script = tmp_path / "app.py"
    script.write_text(textwrap.dedent("""
        import time
        try:
            print('ready', flush=True)
            time.sleep(30)
        finally:
            print('cleanup', flush=True)
    """))
    proc = subprocess.Popen([sys.executable, "-m", "motif_ai", "run", str(script)],
                            stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "ready"
    proc.send_signal(sig)
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == code and "cleanup" in out
    row = json.loads(_run(["-m", "motif_ai", "runs", "list", "--json"]).stdout)["runs"][0]
    assert row["status"] == "interrupted" and row["exit_code"] == code


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_second_signal_forces_exit(tmp_path):
    script = tmp_path / "app.py"
    script.write_text("import time\ntry:\n print('ready', flush=True); time.sleep(30)\n"
                      "finally:\n time.sleep(30)\n")
    proc = subprocess.Popen([sys.executable, "-m", "motif_ai", "run", str(script)],
                            stdout=subprocess.PIPE, text=True)
    proc.stdout.readline()
    proc.send_signal(signal.SIGTERM)
    time.sleep(0.5)
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=20)
    assert proc.returncode == 143
    assert json.loads(_run(["-m", "motif_ai", "runs", "list", "--json"]).stdout)["runs"][0]["status"] == "interrupted"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_sigkill_then_next_start_marks_crashed(tmp_path):    # T-FT-02
    (tmp_path / "motif-ai.toml").write_text('name = "shared"\n')   # both runs share one store
    script = tmp_path / "app.py"
    script.write_text("import time; print('ready', flush=True); time.sleep(30)")
    proc = subprocess.Popen([sys.executable, "-m", "motif_ai", "run", str(script)],
                            stdout=subprocess.PIPE, text=True)
    proc.stdout.readline()
    proc.kill()
    proc.wait()
    quick = tmp_path / "quick.py"
    quick.write_text("pass")
    assert _run(["-m", "motif_ai", "run", str(quick)], cwd=str(tmp_path)).returncode == 0
    runs = json.loads(_run(["-m", "motif_ai", "runs", "list", "--json", "--app", "shared"]).stdout)["runs"]
    assert sorted(r["status"] for r in runs) == ["completed", "crashed"]


def test_cli_errors(tmp_path):
    assert _run(["-m", "motif_ai", "run", str(tmp_path / "missing.py")]).returncode == 2
    bad = tmp_path / "motif-ai.toml"
    bad.write_text("bogus = 1")
    (tmp_path / "a.py").write_text("pass")
    r = _run(["-m", "motif_ai", "run", str(tmp_path / "a.py")])
    assert r.returncode == 2 and "bogus" in r.stderr
    assert _run(["-m", "motif_ai", "run", "x.py", "--parallelism", "maybe"]).returncode == 2
    assert _run(["-m", "motif_ai"]).returncode == 2
    assert _run(["-m", "motif_ai", "runs"]).returncode == 2
    assert _run(["-m", "motif_ai", "runs", "show", "nope"]).returncode == 2
    assert _run(["-m", "motif_ai", "resources", "--", "x"]).returncode == 2


def test_resources_and_runs_commands(tmp_path):
    r = json.loads(_run(["-m", "motif_ai", "resources", "--json"], cwd=str(tmp_path)).stdout)
    assert r["schema"] == 1 and r["cpu_eff"] >= 1 and r["cpu_permits"] >= 1
    assert "cpu_eff" in _run(["-m", "motif_ai", "resources"], cwd=str(tmp_path)).stdout
    assert "no runs" in _run(["-m", "motif_ai", "runs", "list"]).stdout
    (tmp_path / "a.py").write_text("pass")
    _run(["-m", "motif_ai", "run", str(tmp_path / "a.py")])
    listing = json.loads(_run(["-m", "motif_ai", "runs", "list", "--json"]).stdout)["runs"]
    shown = json.loads(_run(["-m", "motif_ai", "runs", "show", listing[0]["run_id"][:14],
                             "--json"]).stdout)
    assert shown["run"]["run_id"] == listing[0]["run_id"] and shown["nodes"] == []
    assert "removed 0" in _run(["-m", "motif_ai", "runs", "prune", "--keep", "5"]).stdout


def test_read_commands_do_not_import_application(tmp_path):
    marker = tmp_path / "marker"
    (tmp_path / "app.py").write_text(f"open({str(marker)!r}, 'a').write('x')")
    _run(["-m", "motif_ai", "run", str(tmp_path / "app.py")])
    marker.unlink()
    for cmd in (["runs", "list"], ["resources"], ["runs", "prune"]):
        _run(["-m", "motif_ai", *cmd], cwd=str(tmp_path))
    assert not marker.exists()


def test_traceback_recorded_for_uncaught_exception(tmp_path):
    (tmp_path / "app.py").write_text("def f():\n    raise ValueError('kaboom')\nf()\n")
    assert _run(["-m", "motif_ai", "run", str(tmp_path / "app.py")]).returncode == 1
    run = json.loads(_run(["-m", "motif_ai", "runs", "list", "--json"]).stdout)["runs"][0]
    err = run["error"]
    assert run["status"] == "failed" and err["type"] == "ValueError" and err["message"] == "kaboom"
    assert "in f" in err["traceback"] and "motif_ai" not in err["traceback"]
    shown = _run(["-m", "motif_ai", "runs", "show", run["run_id"][:16]]).stdout
    assert "ValueError: kaboom" in shown and "Traceback" in shown


def test_no_error_for_clean_or_exit_codes(tmp_path):
    (tmp_path / "app.py").write_text("import sys; sys.exit(2)")
    _run(["-m", "motif_ai", "run", str(tmp_path / "app.py")])
    run = json.loads(_run(["-m", "motif_ai", "runs", "list", "--json"]).stdout)["runs"][0]
    assert run["error"] is None


def test_inprogress_status_while_running(tmp_path):
    (tmp_path / "app.py").write_text(
        "import time, sys\nfrom motif_ai.runtime.launcher import current_run\n"
        "c = current_run()\nfrom motif_ai.runtime.runstore import RunStore\n"
        "s = RunStore(c.store.path, create=False)\n"
        "print(s.list_runs()[0]['status'])\n")
    out = _run(["-m", "motif_ai", "run", str(tmp_path / "app.py")])
    assert out.stdout.strip() == "inprogress", out.stderr


@pytest.mark.parametrize("level,expect_info,expect_debug,expect_warn", [
    ("error", False, False, False), ("warn", False, False, True),
    ("info", True, False, True), ("all", True, True, True)])
def test_print_levels(tmp_path, level, expect_info, expect_debug, expect_warn):
    (tmp_path / "app.py").write_text("print('app output')")
    r = _run(["-m", "motif_ai", "run", "-p", level, "--override-guardrails",   # a run that warns
              str(tmp_path / "app.py")])
    assert r.stdout == "app output\n"                      # application output untouched
    assert ("INFO: run " in r.stderr) == expect_info
    assert ("DEBUG: effective config" in r.stderr) == expect_debug
    assert ("WARNING: --override-guardrails" in r.stderr) == expect_warn


def test_print_default_is_quiet_and_flag_validated(tmp_path):
    (tmp_path / "app.py").write_text("pass")
    assert _run(["-m", "motif_ai", "run", str(tmp_path / "app.py")]).stderr == ""
    assert _run(["-m", "motif_ai", "run", "--print", "loud", str(tmp_path / "app.py")]).returncode == 2
    assert _run(["-m", "motif_ai", "run", "--print", "info", str(tmp_path / "app.py")]).returncode == 0


def test_agentos_retention_prunes_at_start(tmp_path):
    (tmp_path / "app.py").write_text("pass")
    env = dict(os.environ, MOTIF_AGENTOS_RUNS_KEEP="2")
    for _ in range(5):
        assert _run(["-m", "motif_ai", "run", str(tmp_path / "app.py")], env=env).returncode == 0
    runs = json.loads(_run(["-m", "motif_ai", "runs", "list", "--json"]).stdout)["runs"]
    assert len(runs) == 3          # pruned to 2 before each new run is recorded, plus the new one
    assert runs[0]["config"]["runs"] == {"keep": 2, "keep_source": "agentos",
                                           "journal": "on", "fsync": "never",
                                           "media": "store", "media_cap_mb": 256, "media_store": "files",
                                           "nondeterminism_cap": 15000}
    # prune --keep can lower, never raise, the contract value
    assert "removed 2" in _run(["-m", "motif_ai", "runs", "prune", "--keep", "1"], env=env).stdout
    assert "removed 0" in _run(["-m", "motif_ai", "runs", "prune", "--keep", "50"], env=env).stdout


def test_invalid_agentos_retention_fails_before_start(tmp_path):
    marker = tmp_path / "ran"
    (tmp_path / "app.py").write_text(f"open({str(marker)!r}, 'w')")
    for bad in ("0", "-1", "lots"):
        r = _run(["-m", "motif_ai", "run", str(tmp_path / "app.py")],
                 env=dict(os.environ, MOTIF_AGENTOS_RUNS_KEEP=bad))
        assert r.returncode == 2 and "MOTIF_AGENTOS_RUNS_KEEP" in r.stderr
    assert not marker.exists()


TRACE_APP = (
    "from motif_ai.core.observability import component_trace_id\n"
    "from motif_ai.runtime.launcher import current_run\n"
    "from motif_ai import Workflow\n"
    "print(current_run().identity.trace_id, component_trace_id())\n")


def test_one_trace_per_run_and_cleared_after(tmp_path):        # FR-OBS-01 (M1 part)
    (tmp_path / "app.py").write_text(TRACE_APP)
    out = _run(["-m", "motif_ai", "run", str(tmp_path / "app.py")])
    run_trace, component = out.stdout.split()
    assert run_trace == component
    row = json.loads(_run(["-m", "motif_ai", "runs", "list", "--json"]).stdout)["runs"][0]
    assert row["trace_id"] == run_trace == row["run_id"].replace("-", "")
    plain = _run([str(tmp_path / "app.py")])                   # no CLI: nothing set
    assert plain.returncode != 0 and "current_run" not in plain.stdout


def test_inbound_traceparent_honoured(tmp_path):
    (tmp_path / "app.py").write_text(TRACE_APP)
    env = dict(os.environ, TRACEPARENT="00-" + "ab" * 16 + "-" + "cd" * 8 + "-01")
    out = _run(["-m", "motif_ai", "run", str(tmp_path / "app.py")], env=env)
    assert out.stdout.split() == ["ab" * 16, "ab" * 16]
    row = json.loads(_run(["-m", "motif_ai", "runs", "list", "--json"]).stdout)["runs"][0]
    assert row["trace_id"] == "ab" * 16


def test_core_trace_ids_unchanged_without_runtime():
    from motif_ai.core.observability import component_trace_id, set_run_trace
    assert component_trace_id() != component_trace_id()
    set_run_trace("f" * 32)
    try:
        assert component_trace_id() == "f" * 32
    finally:
        set_run_trace(None)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_native_crash_is_attached_to_crashed_run(tmp_path):
    (tmp_path / "motif-ai.toml").write_text('name = "native"\n')
    (tmp_path / "boom.py").write_text("import faulthandler\nfaulthandler._sigsegv()\n")
    (tmp_path / "ok.py").write_text("pass")
    crashed = _run(["-m", "motif_ai", "run", str(tmp_path / "boom.py")], cwd=str(tmp_path))
    assert crashed.returncode in (-signal.SIGSEGV, 128 + signal.SIGSEGV)
    assert _run(["-m", "motif_ai", "run", str(tmp_path / "ok.py")], cwd=str(tmp_path)).returncode == 0
    runs = json.loads(_run(["-m", "motif_ai", "runs", "list", "--json", "--app", "native"]).stdout)["runs"]
    bad = [r for r in runs if r["status"] == "crashed"][0]
    assert bad["error"]["type"] == "NativeCrash" and "boom.py" in bad["error"]["traceback"]
    assert not [f for f in os.listdir(os.path.dirname(runstore.db_path_for("native"))) if f.endswith(".fault")]


def test_clean_run_leaves_no_fault_file(tmp_path):
    (tmp_path / "ok.py").write_text("pass")
    _run(["-m", "motif_ai", "run", str(tmp_path / "ok.py")])
    folder = runstore.runs_dir()
    assert not [f for f in os.listdir(folder) if f.endswith(".fault")]


def test_config_limits_reach_the_sdk_during_the_run(tmp_path):
    """[runtime] max_inflight sizes the executors; [runtime.providers] sets the endpoint limits."""
    (tmp_path / "motif-ai.toml").write_text(textwrap.dedent("""
        schema = 1
        [runtime]
        max_inflight = 7
        vector_slots = 3
        vector_wait = "off"
        vector_timeout_s = 0.8
        cpu_permits = 2
        tool_loop_lag_warn_s = 0.25
        episode_concurrency = "off"
        embedder_threads = 2
        agent_fifo_timeout_s = 30
        agent_fifo_on_timeout = "raise"
        [runtime.providers."http://provider.test"]
        max_concurrency = 3
    """))
    script = tmp_path / "app.py"
    script.write_text(textwrap.dedent("""
        from motif_ai.core.executor import executor_sizes
        from motif_ai.core.permits import provider_limits
        from motif_ai.core import embedding, memory
        from motif_ai.core.agent_fifo import agent_fifo_settings
        from motif_ai.core.cpu_permits import cpu_permit_settings
        from motif_ai.core import tool_runtime
        from motif_ai.core.episode import episode_concurrency
        slots = memory._shared_query_slots._value
        print(executor_sizes(), provider_limits(), slots, embedding._embedder_threads,
              memory._wait_for_slot_default, memory._vector_timeout_floor, agent_fifo_settings(), cpu_permit_settings()['count'], tool_runtime._lag_warn_s, episode_concurrency())
    """))
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"))
    out = _run(["-m", "motif_ai", "run", str(script)], cwd=str(tmp_path), env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == (
        "{'model': 7, 'work': 7} {'http://provider.test': 3} 3 2 False 0.8 "
        "{'enabled': True, 'timeout_s': 30.0, 'on_timeout': 'raise'} 2 0.25 "
        "{'enabled': False, 'max_workers': 7}")


def test_episode_rounds_run_concurrently_under_the_runtime_by_default_and_not_in_plain_mode(tmp_path):
    (tmp_path / "motif-ai.toml").write_text("schema = 1\n[runtime]\nmax_inflight = 5\n")
    script = tmp_path / "app.py"
    script.write_text("from motif_ai.core.episode import episode_concurrency\n"
                      "print(episode_concurrency())\n")
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"))
    out = _run(["-m", "motif_ai", "run", str(script)], cwd=str(tmp_path), env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "{'enabled': True, 'max_workers': 5}"
    plain = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           cwd=str(tmp_path), env=env, timeout=60)
    assert plain.stdout.strip() == "{'enabled': False, 'max_workers': 0}"


def test_vector_search_waits_for_a_slot_under_the_runtime_by_default_and_not_in_plain_mode(tmp_path):
    (tmp_path / "motif-ai.toml").write_text("schema = 1\n")
    script = tmp_path / "app.py"
    script.write_text("from motif_ai.core import memory\n"
                      "print(memory.vector_search_settings()['wait'])\n")
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"))
    under = _run(["-m", "motif_ai", "run", str(script)], cwd=str(tmp_path), env=env)
    plain = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           cwd=str(tmp_path), env=env, timeout=60)
    assert under.stdout.strip() == "True" and plain.stdout.strip() == "False"
