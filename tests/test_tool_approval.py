"""Tool approval and tool guardrails (M6c-2, FR-HITL-02/04, FR-GRD-03, T-HITL-02): a tool that needs
approval waits for it, the answer decides what the model is told, and a resume asks nothing twice."""
from __future__ import annotations

import json
import os

import pytest

from test_hitl import log_of, runs
from test_replay import env, motif  # noqa: F401  (fixtures and helpers)

APP = '''
import asyncio, os
from motif_ai import AgentNode, Block, Workflow
from motif_ai.core.llm import Message, ToolCallMessage, ToolCallRequest

LOG = os.environ["LOG"]
def log(what):
    with open(LOG, "a") as f:
        f.write(what + "\\n")

class Model:
    supports_streaming = False
    async def chat_async(self, messages, tools=None, **kw):
        if messages[-1].role == "tool":
            log("model final")
            return Message(role="assistant", content="tool said: " + messages[-1].content)
        log("model ask")
        return ToolCallMessage(role="assistant", content="", tool_calls=[ToolCallRequest(
            tool_call_id="c1", tool_name="refund", arguments={"amount": 500})])

kw = {}
if os.environ.get("BLOCK"):
    kw["guardrails"] = {"tool_guardrails": [lambda ctx: Block("too much") if ctx.arguments["amount"] > 100 else None]}
wf = Workflow("ta", memory=None)
agent = AgentNode(wf, "A", role="r", llm=Model(), toolset=[{"name": "bank", "approval": ["refund"], "effects": ["refund"]}], **kw)

async def schemas():
    agent._tool_owner = {"refund": "bank"}
    return []
async def call(name, arguments):
    log("tool %s" % arguments["amount"])
    return "refunded %s" % arguments["amount"]
agent.get_tool_schemas, agent._invoke_tool = schemas, call

async def main():
    print("DONE", (await wf.send_async("A", "go")).content, flush=True)
asyncio.run(main())
'''


@pytest.fixture
def app(tmp_path, env):
    env["LOG"] = str(tmp_path / "log.txt")
    script = tmp_path / "app.py"
    script.write_text(APP)
    return script, env


def suspended(tmp_path, script, env):
    first = motif(tmp_path, env, "run", str(script))
    assert first.returncode == 7, first.stderr
    run = runs(tmp_path)[-1]["run_id"]
    listed = json.loads(motif(tmp_path, env, "interrupts", run, "--json").stdout)["interrupts"]
    assert len(listed) == 1 and listed[0]["payload"]["tool"] == "refund"
    assert listed[0]["key"].startswith("approve:") and listed[0]["key"].endswith(":A:refund:1")
    return run, listed[0]["key"]


def test_a_tool_waits_for_approval_then_runs_once(tmp_path, app):
    script, env = app
    run, key = suspended(tmp_path, script, env)
    assert log_of(env) == ["model ask"]                       # the tool has not run
    done = motif(tmp_path, env, "resume", run, "--input", key + "=true")
    assert done.returncode == 0, done.stderr
    assert "DONE tool said: refunded 500" in done.stdout
    assert log_of(env) == ["model ask", "tool 500", "model final"]   # no model call repeated


def test_a_rejected_tool_is_never_called(tmp_path, app):
    script, env = app
    run, key = suspended(tmp_path, script, env)
    done = motif(tmp_path, env, "resume", run, "--input", key + '={"action": "reject", "reason": "no"}')
    assert done.returncode == 0, done.stderr
    assert "Tool call rejected: no" in done.stdout
    assert log_of(env) == ["model ask", "model final"]


def test_an_edit_changes_the_arguments_the_tool_gets(tmp_path, app):
    script, env = app
    run, key = suspended(tmp_path, script, env)
    done = motif(tmp_path, env, "resume", run, "--input", key + '={"action": "edit", "value": {"amount": 20}}')
    assert done.returncode == 0, done.stderr
    assert "refunded 20" in done.stdout
    assert log_of(env) == ["model ask", "tool 20", "model final"]


def test_a_tool_guardrail_block_is_told_to_the_model_after_approval(tmp_path, app):
    script, env = app
    env["BLOCK"] = "1"
    run, key = suspended(tmp_path, script, env)
    done = motif(tmp_path, env, "resume", run, "--input", key + "=true")
    assert done.returncode == 0, done.stderr
    assert "blocked by a guardrail: too much" in done.stdout
    assert "tool 500" not in log_of(env)


def test_a_bad_approval_entry_is_refused():
    from motif_ai import AgentNode
    with pytest.raises(ValueError, match="approval"):
        AgentNode(None, "A", role="r", toolset=[{"name": "t", "approval": 3}])
