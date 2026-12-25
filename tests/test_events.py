"""The event stream (M7-1, FR-EVT-01/02/03, T-EVT-01/03): what a subscriber sees live is what
``motif-ai events`` shows afterwards, and a slow subscriber never blocks the run."""
from __future__ import annotations

import json
import threading
import time

import pytest

from motif_ai import events
from test_hitl import runs
from test_replay import env, motif  # noqa: F401  (fixtures and helpers)

APP = '''
import motif_ai
from motif_ai import AgentNode, CustomLLM, ServiceNode, Workflow

def model(prompt, context=None, **kw):
    return "reply"

wf = Workflow("ev", memory=None)
AgentNode(wf, "A", role="r", llm=CustomLLM(model))
ServiceNode(wf, "double", lambda x: x * 2)
print("DONE", wf.send("A", "go").content, wf.call("double", 4), flush=True)
motif_ai.emit("checkpoint", {"n": 1})
'''


@pytest.fixture(autouse=True)
def clean_bus():
    events.reset()
    yield
    events.reset()


def kinds(items):
    return [e["kind"] for e in items]


def test_a_subscriber_gets_events_in_order_with_the_schema():
    seen = []
    sub = events.subscribe(seen.append)
    events.begin_run("r1", None)
    events.publish("custom", data={"name": "a"})
    events.publish("custom", data={"name": "b"}, workflow_id="w", agent_id="x")
    events.end_run()
    sub.close()
    assert [e["seq"] for e in seen] == [1, 2] and all(e["v"] == 1 and e["run_id"] == "r1" for e in seen)
    assert seen[1]["workflow_id"] == "w" and seen[1]["agent_id"] == "x"
    assert set(seen[0]) == {"v", "seq", "ts", "run_id", "op_id", "workflow_id", "agent_id",
                            "node_id", "parents", "kind", "data"}


def test_filters_by_kind_and_identity():
    seen = []
    sub = events.subscribe(seen.append, kinds=["custom"], agent="x")
    events.publish("custom", agent_id="x", data={"name": "yes"})
    events.publish("custom", agent_id="y", data={"name": "no"})
    events.publish("tool.call", agent_id="x")
    sub.close()
    assert [e["data"]["name"] for e in seen] == ["yes"]


def test_unknown_kinds_and_bad_buffers_are_refused():
    with pytest.raises(ValueError, match="unknown event kind"):
        events.subscribe(print, kinds=["nope"])
    with pytest.raises(ValueError, match="buffer"):
        events.subscribe(print, buffer=0)


def test_a_stalled_subscriber_never_blocks_the_emitter_and_gaps_are_counted():
    release = threading.Event()
    seen = []

    def slow(event):
        release.wait(10)
        seen.append(event)
    sub = events.subscribe(slow, buffer=3)
    started = time.perf_counter()
    for i in range(200):
        events.publish("custom", data={"name": str(i)})
    assert time.perf_counter() - started < 1.0            # the emitter never waited
    assert sub.dropped > 0
    release.set()
    assert sub.flush(5)
    sub.close()
    gaps = [e for e in seen if e["kind"] == "gap"]
    assert gaps and sum(g["data"]["dropped"] for g in gaps) == sub.dropped
    assert len([e for e in seen if e["kind"] == "custom"]) + sub.dropped == 200


def test_a_failing_subscriber_does_not_reach_the_application():
    def boom(event):
        raise RuntimeError("no")
    sub = events.subscribe(boom)
    events.publish("custom", data={"name": "x"})
    assert sub.flush(5)
    assert sub.errors == 1
    sub.close()


def test_nothing_listening_is_the_fast_path():
    assert not events.active()
    events.publish("custom")                                # no subscriber: nothing happens
    sub = events.subscribe(lambda e: None)
    assert events.active()
    sub.close()
    assert not events.active()


def test_tokens_reach_subscribers_of_a_stream_without_the_runtime():
    from motif_ai import AgentNode, CustomLLM, Workflow
    wf = Workflow("tok", memory=None)
    AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **kw: "hello"))
    seen = []
    sub = events.subscribe(seen.append, kinds=["token"])
    text = "".join(wf.stream("A", "hi"))
    sub.close()
    assert "".join(e["data"]["text"] for e in seen) == text and text


def test_the_recorded_events_equal_the_live_ones(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    live = tmp_path / "live.jsonl"
    done = motif(tmp_path, env, "run", str(script), "--events", str(live))
    assert done.returncode == 0, done.stderr
    live_events = [json.loads(line) for line in live.read_text().splitlines()]
    run = runs(tmp_path)[-1]["run_id"]
    shown = motif(tmp_path, env, "events", run, "--json")
    assert shown.returncode == 0, shown.stderr
    recorded = [json.loads(line) for line in shown.stdout.splitlines()]
    live_events = [e for e in live_events if e["kind"] != "token"]
    assert recorded == live_events                              # T-EVT-01: same events, same order
    assert kinds(recorded)[0] == "run.started" and kinds(recorded)[-1] == "run.finished"
    assert recorded[-1]["data"]["status"] == "completed"
    assert [e["seq"] for e in recorded] == list(range(1, len(recorded) + 1))
    ops = [e for e in recorded if e["kind"] == "op.finished"]
    assert {e["node_id"] for e in ops} == {"A", "double"} and all(e["op_id"] for e in ops)
    assert any(e["kind"] == "custom" and e["data"] == {"name": "checkpoint", "n": 1} for e in recorded)


def test_events_can_be_filtered_and_unknown_kinds_refused(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    run = runs(tmp_path)[-1]["run_id"]
    only = motif(tmp_path, env, "events", run, "--kinds", "op.finished", "--node", "double", "--json")
    assert [json.loads(x)["node_id"] for x in only.stdout.splitlines()] == ["double"]
    bad = motif(tmp_path, env, "events", run, "--kinds", "nope")
    assert bad.returncode == 2 and "unknown event kind" in bad.stderr


def test_a_run_without_recorded_events_says_so(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    env["MOTIF_AI_EVENTS"] = "off"
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    run = runs(tmp_path)[-1]["run_id"]
    shown = motif(tmp_path, env, "events", run)
    assert shown.returncode == 4 and "recorded no events" in shown.stderr


def test_a_bad_events_path_is_refused_before_the_run(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    bad = motif(tmp_path, env, "run", str(script), "--events", str(tmp_path / "no" / "dir" / "e.jsonl"))
    assert bad.returncode == 2 and "--events" in bad.stderr
    assert "DONE" not in bad.stdout


def test_secrets_are_redacted_in_the_event_file_and_the_store(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP.replace('"checkpoint", {"n": 1}', '"checkpoint", {"key": "sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123"}'))
    live = tmp_path / "live.jsonl"
    assert motif(tmp_path, env, "run", str(script), "--events", str(live)).returncode == 0
    assert "sk-ABCDEF" not in live.read_text()
    run = runs(tmp_path)[-1]["run_id"]
    assert "sk-ABCDEF" not in motif(tmp_path, env, "events", run, "--json").stdout


def test_guard_and_interrupt_events_and_a_suspended_run(tmp_path, env):
    script = tmp_path / "gapp.py"
    script.write_text('''
from motif_ai import AgentNode, CustomLLM, Escalate, Workflow
wf = Workflow("g", memory=None)
AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **kw: "reply"),
          guardrails={"input_guardrails": [lambda ctx: Escalate({"why": "check"})]})
print("DONE", wf.send("A", "go").content, flush=True)
''')
    first = motif(tmp_path, env, "run", str(script))
    assert first.returncode == 7, first.stderr
    run = runs(tmp_path)[-1]["run_id"]
    shown = [json.loads(x) for x in motif(tmp_path, env, "events", run, "--json").stdout.splitlines()]
    assert "guard.decision" in kinds(shown) and "interrupt.raised" in kinds(shown)
    assert "interrupt.resolved" not in kinds(shown)             # nobody answered it
    assert shown[-1]["kind"] == "run.finished" and shown[-1]["data"]["status"] == "suspended"
    key = json.loads(motif(tmp_path, env, "interrupts", run, "--json").stdout)["interrupts"][0]["key"]
    assert motif(tmp_path, env, "resume", run, "--input", key + "=true").returncode == 0
    resumed = runs(tmp_path)[-1]["run_id"]
    again = [json.loads(x) for x in motif(tmp_path, env, "events", resumed, "--json").stdout.splitlines()]
    assert "interrupt.resolved" in kinds(again) and again[-1]["data"]["status"] == "completed"
