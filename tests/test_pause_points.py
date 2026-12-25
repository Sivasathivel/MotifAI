"""Interrupt points declared at launch (M6c-3, FR-HITL-06): ``--approve``, ``--pause-before``,
``--pause-after``, ``--pause-on`` and ``[hitl]`` behave like the ones written in code."""
from __future__ import annotations

import json

import pytest

from test_hitl import log_of, runs
from test_replay import env, motif  # noqa: F401  (fixtures and helpers)

APP = '''
import asyncio, os
from motif_ai import AgentNode, Block, ServiceNode, Workflow
from motif_ai.core.llm import Message, ToolCallMessage, ToolCallRequest

LOG = os.environ["LOG"]
def log(what):
    with open(LOG, "a") as f:
        f.write(what + "\\n")

class Model:
    supports_streaming = False
    def chat(self, messages, **kw):
        log("model")
        return Message(role="assistant", content="reply")
    async def chat_async(self, messages, tools=None, **kw):
        if tools is None:
            log("model")
            return Message(role="assistant", content="reply")
        if messages[-1].role == "tool":
            log("model final")
            return Message(role="assistant", content="tool said: " + messages[-1].content)
        log("model ask")
        return ToolCallMessage(role="assistant", content="", tool_calls=[ToolCallRequest(
            tool_call_id="c1", tool_name="refund", arguments={"amount": 500})])

kw = {}
if os.environ.get("BLOCK"):
    kw["guardrails"] = {"input_guardrails": [lambda ctx: Block("no")]}
wf = Workflow("pp", memory=None)
plain = AgentNode(wf, "A", role="r", llm=Model(), **kw)
tooled = AgentNode(wf, "T", role="r", llm=Model(), toolset=[{"name": "bank", "effects": ["refund"]}])
ServiceNode(wf, "double", lambda x: (log("double %s" % x) or x * 2))

async def schemas():
    tooled._tool_owner = {"refund": "bank"}
    return []
async def call(name, arguments):
    log("tool %s" % arguments["amount"])
    return "refunded %s" % arguments["amount"]
tooled.get_tool_schemas, tooled._invoke_tool = schemas, call

mode = os.environ.get("MODE", "agent")
if mode == "agent":
    print("DONE", wf.send("A", "go").content, flush=True)
elif mode == "tool":
    print("DONE", asyncio.run(wf.send_async("T", "go")).content, flush=True)
elif mode == "service":
    print("DONE", wf.call("double", 4), flush=True)
else:
    print("DONE nothing", flush=True)
'''


@pytest.fixture
def app(tmp_path, env):
    env["LOG"] = str(tmp_path / "log.txt")
    script = tmp_path / "app.py"
    script.write_text(APP)
    return script, env


def suspend(tmp_path, script, env, *flags):
    first = motif(tmp_path, env, "run", str(script), *flags)
    assert first.returncode == 7, first.stderr
    run = runs(tmp_path)[-1]["run_id"]
    pending = json.loads(motif(tmp_path, env, "interrupts", run, "--json").stdout)["interrupts"]
    assert len(pending) == 1
    return run, pending[0]["key"], pending[0]["payload"]


def test_pause_before_an_agent_asks_first_and_the_model_runs_once(tmp_path, app):
    script, env = app
    run, key, payload = suspend(tmp_path, script, env, "--pause-before", "pp:A")
    assert key.startswith("pause:before:") and key.endswith(":A:1")
    assert payload["escalation"]["pause"] == "before" and log_of(env) == []
    done = motif(tmp_path, env, "resume", run, "--input", key + "=true")
    assert done.returncode == 0, done.stderr
    assert "DONE reply" in done.stdout and log_of(env) == ["model"]


def test_pause_after_can_edit_the_reply_without_asking_the_model_again(tmp_path, app):
    script, env = app
    run, key, _ = suspend(tmp_path, script, env, "--pause-after", "pp")
    assert key.startswith("pause:after:") and log_of(env) == ["model"]
    done = motif(tmp_path, env, "resume", run, "--input",
                 key + '={"action": "edit", "value": "edited"}')
    assert done.returncode == 0, done.stderr
    assert "DONE edited" in done.stdout and log_of(env) == ["model"]


def test_a_rejected_pause_before_stops_the_turn(tmp_path, app):
    script, env = app
    run, key, _ = suspend(tmp_path, script, env, "--pause-before", "pp:A")
    done = motif(tmp_path, env, "resume", run, "--input", key + "=false")
    assert done.returncode == 1 and log_of(env) == []
    assert "HumanRejectedError" in done.stderr


def test_approve_effects_asks_before_a_tool_with_effects(tmp_path, app):
    script, env = app
    env["MODE"] = "tool"
    run, key, payload = suspend(tmp_path, script, env, "--approve", "effects")
    assert key.startswith("approve:") and key.endswith(":T:refund:1")
    assert log_of(env) == ["model ask"]
    done = motif(tmp_path, env, "resume", run, "--input", key + "=true")
    assert done.returncode == 0, done.stderr
    assert "tool said: refunded 500" in done.stdout
    assert log_of(env) == ["model ask", "tool 500", "model final"]


def test_a_named_approval_edits_the_arguments(tmp_path, app):
    script, env = app
    env["MODE"] = "tool"
    run, key, _ = suspend(tmp_path, script, env, "--approve", "pp:T:refund")
    done = motif(tmp_path, env, "resume", run, "--input",
                 key + '={"action": "edit", "value": {"amount": 5}}')
    assert "refunded 5" in done.stdout and "tool 500" not in log_of(env)


def test_a_service_node_can_be_paused_before_with_edited_arguments(tmp_path, app):
    script, env = app
    env["MODE"] = "service"
    run, key, payload = suspend(tmp_path, script, env, "--pause-before", "pp:double")
    assert key.startswith("pause:before:") and key.endswith(":double:1")
    assert payload["arguments"] == {"args": [4], "kwargs": {}}
    done = motif(tmp_path, env, "resume", run, "--input",
                 key + '={"action": "edit", "value": {"args": [10]}}')
    assert "DONE 20" in done.stdout and log_of(env) == ["double 10"]


def test_a_service_node_can_be_paused_after_and_its_result_edited(tmp_path, app):
    script, env = app
    env["MODE"] = "service"
    run, key, payload = suspend(tmp_path, script, env, "--pause-after", "pp:double")
    assert payload["result"] == 8
    done = motif(tmp_path, env, "resume", run, "--input",
                 key + '={"action": "edit", "value": 99}')
    assert "DONE 99" in done.stdout and log_of(env) == ["double 4"]


def test_pause_on_escalation_lets_a_person_wave_a_block_through(tmp_path, app):
    script, env = app
    env["BLOCK"] = "1"
    plain = motif(tmp_path, env, "run", str(script))
    assert plain.returncode == 1 and "GuardBlockedError" in plain.stderr
    run, key, payload = suspend(tmp_path, script, env, "--pause-on", "escalation")
    assert key.startswith("block:A:input:") and payload["blocked"] == "no"
    done = motif(tmp_path, env, "resume", run, "--input", key + "=true")
    assert done.returncode == 0 and "DONE reply" in done.stdout


def test_a_point_that_never_fired_is_an_error(tmp_path, app):
    script, env = app
    env["MODE"] = "none"
    run = motif(tmp_path, env, "run", str(script), "--pause-before", "pp:Missing")
    assert run.returncode == 1
    assert "never reached" in run.stderr and "pp:Missing" in run.stderr
    assert runs(tmp_path)[-1]["status"] == "failed"


@pytest.mark.parametrize("flags,word", [
    (("--approve", "a:b"), "--approve"),
    (("--pause-before", "a:b:c"), "--pause-before"),
    (("--pause-after", ""), "--pause-after"),
    (("--pause-on", "budget"), "needs a limit"),
    (("--pause-on", "weird"), "--pause-on"),
])
def test_a_bad_declaration_is_refused_before_anything_runs(tmp_path, app, flags, word):
    script, env = app
    bad = motif(tmp_path, env, "run", str(script), *flags)
    assert bad.returncode == 2 and word in bad.stderr
    assert log_of(env) == []


def test_the_configuration_declares_points_too(tmp_path, app):
    script, env = app
    (tmp_path / "motif-ai.toml").write_text('[hitl]\npause_before = ["pp:A"]\n')
    first = motif(tmp_path, env, "run", str(script))
    assert first.returncode == 7, first.stderr


def test_a_resume_applies_the_points_the_run_was_recorded_with(tmp_path, app):
    script, env = app
    toml = tmp_path / "motif-ai.toml"
    toml.write_text('[hitl]\npause_before = ["pp:A"]\n')
    run = motif(tmp_path, env, "run", str(script))
    assert run.returncode == 7
    rid = runs(tmp_path)[-1]["run_id"]
    key = json.loads(motif(tmp_path, env, "interrupts", rid, "--json").stdout)["interrupts"][0]["key"]
    toml.unlink()                                       # the files no longer declare it
    done = motif(tmp_path, env, "resume", rid, "--input", key + "=true")
    assert done.returncode == 0, done.stderr
    assert "DONE reply" in done.stdout


def test_selectors_are_parsed_strictly():
    from motif_ai.core import pauses
    assert pauses.parse("approve", "WF:A:t").parts == ("WF", "A", "t")
    for kind, text in (("approve", "a:b"), ("before", "a:b:c"), ("after", " x"), ("before", "a::b")):
        with pytest.raises(ValueError):
            pauses.parse(kind, text)
    assert pauses.parse_on(["error", "budget", "escalation"]) == ("error", "budget", "escalation")
    with pytest.raises(ValueError, match="pause-on"):
        pauses.parse_on(["weird"])
