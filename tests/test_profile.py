"""M8a: why an op waited (recorded per cause) and `motif-ai profile`."""
from __future__ import annotations

import json
import os
import threading

import pytest

from motif_ai.core import provenance_sink as sink
from motif_ai.core.cpu_permits import configure_cpu_permits, cpu_permit
from motif_ai.core.permits import configure_provider_limits, provider_permit
from motif_ai.runtime import profiling
from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)


class Sink:
    """A recorder that keeps what the op was told when it ended."""

    def __init__(self):
        self.ended = []
        self.n = 0

    def next_seq(self):
        self.n += 1
        return self.n

    def begin_op(self, workflow, kind, agent, call_id, parent_id, after_id, ticket, data):
        class Inner:
            waits = None
        return Inner()

    def end_op(self, inner, workflow, response, prepared, call, error, cpu):
        self.ended.append(inner.waits)


@pytest.fixture
def recorder():
    held = Sink()
    sink.configure_sink(held)
    yield held
    sink.configure_sink(None)


def an_op(recorder, work):
    token = sink.op_begin(None, "service", "node", "op1")
    try:
        work()
    finally:
        sink.op_end(token, None)
    return recorder.ended[-1]


def test_a_wait_that_blocked_is_told_to_its_op_by_cause(recorder):
    configure_provider_limits({"http://x": 1})
    gate = provider_permit("http://x")
    gate.__enter__()
    threading.Timer(0.15, lambda: gate.__exit__(None, None, None)).start()
    waits = an_op(recorder, lambda: provider_permit("http://x").__enter__())
    assert set(waits) == {"provider"} and 0.1 < waits["provider"] < 1.0
    configure_provider_limits(None)


def test_nothing_is_recorded_when_nothing_waited(recorder):
    configure_provider_limits({"http://y": 2})
    configure_cpu_permits(2)

    def quick():
        with provider_permit("http://y"):
            with cpu_permit():
                pass
    assert an_op(recorder, quick) is None
    configure_provider_limits(None)
    configure_cpu_permits(None)


def test_cpu_and_agent_turn_waits_and_the_next_op_starts_clean(recorder):
    configure_cpu_permits(1)
    held = threading.Event()
    free = threading.Event()

    def hold():
        with cpu_permit():
            held.set()
            free.wait(5)
    threading.Thread(target=hold, daemon=True).start()
    held.wait(5)
    threading.Timer(0.1, free.set).start()
    def take():
        with cpu_permit():
            pass
    waits = an_op(recorder, take)
    configure_cpu_permits(None)
    assert set(waits) == {"cpu"} and waits["cpu"] > 0.05
    assert an_op(recorder, lambda: None) is None                              # nothing carried over


def test_nothing_is_noted_outside_the_runtime():
    sink.configure_sink(None)
    sink.note_wait("provider", 1.0)                                          # no recorder: no state kept
    assert sink._waits.get() is None


# -- the report ------------------------------------------------------------------------------------
APP = '''
import threading, time
from motif_ai import AgentNode, CustomLLM, Workflow

def slow(prompt, context=None, **kw):
    time.sleep(0.3)
    return "ok"

wf = Workflow("w", memory=None)
AgentNode(wf, "A", role="r", llm=CustomLLM(slow))
AgentNode(wf, "B", role="r", llm=CustomLLM(slow))
threads = [threading.Thread(target=lambda: wf.send("A", "x")) for _ in range(2)] + \\
          [threading.Thread(target=lambda: wf.send("B", "x"))]
[t.start() for t in threads]
[t.join() for t in threads]
print("APP DONE", flush=True)
'''


@pytest.fixture
def app(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    return script, env


def report_of(done):
    text = done.stdout
    return json.loads(text[text.index('{\n  "schema": 1'):])


def test_profile_runs_the_app_and_says_where_the_time_went(tmp_path, app):
    script, env = app
    done = motif(tmp_path, env, "profile", str(script), "--json", "--pstats", str(tmp_path / "p.stats"))
    assert done.returncode == 0, done.stderr
    assert "APP DONE" in done.stdout                                           # the application ran, output as usual
    data = report_of(done)
    report, hot = data["profile"], data["hotspots"]
    assert report["ops"] == 3 and report["status"] == "completed" and data["application_exit"] == 0
    assert report["wall_s"] >= 0.55 and report["parallelism"] and report["parallelism"] > 1.0
    waits = report["waits"]
    assert waits["by_cause_s"].get("agent_fifo", 0) > 0.2                       # the second call to A waited for the first
    nodes = {n["node"]: n for n in report["nodes"]}
    assert nodes["w:A"]["ops"] == 2 and nodes["w:B"]["ops"] == 1 and nodes["w:A"]["waits"].get("agent_fifo", 0) > 0.2
    assert report["critical_path"]["ops"] >= 2 and report["critical_path"]["seconds"] >= 0.55
    assert report["slowest"] and report["slowest"][0]["run_s"] >= 0.25
    assert "waiting" in hot["by_kind_s"] and hot["functions"]
    assert oct(os.stat(tmp_path / "p.stats").st_mode & 0o777) == "0o600"


def test_the_same_report_comes_from_the_record_alone(tmp_path, app):
    script, env = app
    first = motif(tmp_path, env, "profile", str(script), "--json", "--no-cprofile")
    assert first.returncode == 0, first.stderr
    data = report_of(first)
    assert data["hotspots"] is None
    run = data["profile"]["run_id"]
    again = motif(tmp_path, env, "profile", "--run", run, "--json")
    assert again.returncode == 0, again.stderr
    assert json.loads(again.stdout)["profile"] == data["profile"]
    text = motif(tmp_path, env, "profile", "--run", run).stdout
    assert "critical path" in text and "agent_fifo" in text and "w:A" in text and "slowest ops" in text
    store = store_of(tmp_path)
    row = store.list_runs()[0]
    store.close()
    assert "motif.profile=" in row["config_json"]                               # recorded as an ordinary, tagged run


def test_profile_refuses_unclear_arguments(tmp_path, app):
    script, env = app
    for args in ([], [str(script), "--run", "x"], ["--run", "x", "--no-cprofile"], ["--run", "x", "--", "a"],
                 [str(script), "--top", "0"]):
        done = motif(tmp_path, env, "profile", *args)
        assert done.returncode != 0 and done.stdout == "", args
    missing = motif(tmp_path, env, "profile", "--run", "nope")
    assert missing.returncode != 0 and missing.stdout == ""


def test_the_breakdown_handles_the_edges(tmp_path):
    assert profiling._union([(0, 2), (1, 3), (5, 6)]) == 4
    rows = [{"op_id": "a", "run_s": 1.0, "nested": False}, {"op_id": "b", "run_s": 2.0, "nested": False},
            {"op_id": "c", "run_s": 5.0, "nested": True}]
    edges = [{"op_id": "b", "parent_id": "a", "kind": "fifo"}, {"op_id": "c", "parent_id": "a", "kind": "call"},
             {"op_id": "a", "parent_id": "b", "kind": "data"}]                       # a cycle is ignored, not followed for ever
    path, seconds = profiling._critical_path(rows, edges)
    assert seconds in (2.0, 3.0) and len(path) <= 2
    assert profiling._critical_path([], []) == ([], 0.0)


# -- M8a-b: profile --diff ------------------------------------------------------------------------------------

def _report(run, wall, nodes, cp=1.0, queued=0.0, causes=None):
    return {"run_id": run, "wall_s": wall, "op_seconds": wall, "parallelism": 1.0, "busy_s": wall, "idle_s": 0.0,
            "ops": sum(n["ops"] for n in nodes), "critical_path": {"seconds": cp},
            "waits": {"queued_s": queued, "by_cause_s": causes or {}}, "nodes": nodes}


def _node(name, run_s, ops=1, **kw):
    base = {"node": name, "ops": ops, "run_s": run_s, "model_s": 0.0, "tool_s": 0.0, "cpu_s": 0.0,
            "queued_s": 0.0, "tokens": 0}
    base.update(kw)
    return base


def test_the_diff_says_what_moved_after_minus_before():
    before = _report("run-a", 2.0, [_node("w:A", 1.0, model_s=0.9), _node("w:B", 0.5), _node("w:Old", 0.2)],
                     cp=1.5, queued=0.4, causes={"agent_fifo": 0.4})
    after = _report("run-b", 1.0, [_node("w:A", 0.4, model_s=0.3), _node("w:B", 0.5), _node("w:New", 0.1)],
                    cp=0.8, queued=0.1, causes={"provider": 0.1})
    d = profiling.diff_breakdowns(before, after)
    assert d["totals"]["wall_s"] == {"before": 2.0, "after": 1.0, "change": -1.0, "percent": -50.0}
    assert d["critical_path_s"]["change"] == pytest.approx(-0.7)
    assert d["waits"]["by_cause_s"]["agent_fifo"]["change"] == pytest.approx(-0.4)
    assert d["waits"]["by_cause_s"]["provider"]["change"] == pytest.approx(0.1)
    nodes = {n["node"]: n for n in d["nodes"]}
    assert nodes["w:A"]["run_s"]["change"] == pytest.approx(-0.6) and nodes["w:A"]["model_s"]["change"] == pytest.approx(-0.6)
    assert nodes["w:Old"]["status"] == "removed" and nodes["w:New"]["status"] == "added"
    assert nodes["w:New"]["run_s"]["change"] is None and nodes["w:B"]["run_s"]["change"] == 0.0
    assert d["nodes"][0]["node"] == "w:A"                                      # the biggest mover first
    text = "\n".join(profiling.render_diff(d))
    assert "wall" in text and "w:Old" in text and "[removed]" in text and "-50%" in text


def test_a_change_from_nothing_has_no_percent():
    d = profiling._change(0.0, 1.0)
    assert d["change"] == 1.0 and d["percent"] is None
    assert profiling._change(None, 1.0)["change"] is None


def test_profile_diff_compares_two_recorded_runs(tmp_path, app):
    script, env = app
    runs = []
    for _ in range(2):
        done = motif(tmp_path, env, "profile", str(script), "--json", "--no-cprofile")
        assert done.returncode == 0, done.stderr
        runs.append(report_of(done)["profile"]["run_id"])
    done = motif(tmp_path, env, "profile", "--diff", runs[0], runs[1], "--json")
    assert done.returncode == 0, done.stderr
    d = json.loads(done.stdout)["profile_diff"]
    assert d["before"] == runs[0] and d["after"] == runs[1] and {n["node"] for n in d["nodes"]} == {"w:A", "w:B"}
    text = motif(tmp_path, env, "profile", "--diff", runs[0][:12], runs[1][:12])
    assert text.returncode == 0 and "wall" in text.stdout and "NODE" in text.stdout


def test_profile_diff_refuses_other_arguments_and_unknown_runs(tmp_path, app):
    script, env = app
    for args in ([str(script)], ["--run", "x"], ["--no-cprofile"], ["--", "a"]):
        done = motif(tmp_path, env, "profile", "--diff", "a", "b", *args)
        assert done.returncode != 0 and done.stdout == "", args
    missing = motif(tmp_path, env, "profile", "--diff", "nope", "nope2")
    assert missing.returncode != 0 and missing.stdout == ""
