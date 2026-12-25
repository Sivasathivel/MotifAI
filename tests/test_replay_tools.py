"""Tools in the live part of a replay (M6-4b): reused from the record, run again, or refused."""
from __future__ import annotations

import json
import os

import pytest

from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)

APP = '''
import asyncio, json, os
from motif_ai import AgentNode, Workflow
from motif_ai.core.llm import Message, ToolCallMessage, ToolCallRequest

def log(kind, args):
    with open(os.environ["EFFECTS_LOG"], "a") as f:
        f.write(kind + " " + json.dumps(args, sort_keys=True) + "\\n")

class ToolLLM:
    async def chat_async(self, messages, tools=None, **kwargs):
        if any(m.role == "tool" for m in messages):
            return Message(role="assistant", content="done")
        text = [m.content for m in messages if m.role == "user"][-1]
        return ToolCallMessage(role="assistant", content="working", tool_calls=[
            ToolCallRequest(tool_call_id="c1", tool_name="lookup", arguments={"q": len(text)}),
            ToolCallRequest(tool_call_id="c2", tool_name="transfer", arguments={"amount": 5})])

class W(Workflow):
    def __init__(self):
        super().__init__("tw", memory=None)
        self.agent = AgentNode(self, "A", role="r", llm=ToolLLM(),
                               toolset=[{"name": "bank", "effects": ["transfer"]}])

wf = W()

async def schemas():
    return []

async def invoke(name, arguments):
    log(name, arguments)
    return {"lookup": "balance 10", "transfer": "sent 5"}[name]

wf.agent.get_tool_schemas, wf.agent._invoke_tool = schemas, invoke
wf.agent._tool_owner = {"lookup": "bank", "transfer": "bank"}
for text in ["first", "second turn"]:
    print("OUT", asyncio.run(wf.send_async("A", text)).content)
'''


@pytest.fixture
def recorded(tmp_path, env):
    env["EFFECTS_LOG"] = str(tmp_path / "effects.log")
    script = tmp_path / "app.py"
    script.write_text(APP)
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    ops = [r["op_id"] for r in store._query("SELECT op_id FROM ops ORDER BY seq")]
    store.close()
    return run, ops, env


def effects(env):
    path = env["EFFECTS_LOG"]
    return open(path).read().splitlines() if os.path.exists(path) else []


def test_the_record_keeps_each_tool_call_whole(recorded, tmp_path):
    run, ops, env = recorded
    store = store_of(tmp_path)
    phases = json.loads(store._query("SELECT phases_json FROM turn_provenance WHERE op_id=?",
                                     (ops[1],))[0]["phases_json"])
    calls = {t["name"]: t for t in phases["tools"]}
    store.close()
    assert calls["lookup"]["arguments_full"] == {"q": 11} and calls["lookup"]["result_full"] == "balance 10"
    assert calls["transfer"]["result_full"] == "sent 5" and calls["transfer"]["failed"] is False


def test_a_tool_with_effects_is_refused_in_the_live_part_by_default(recorded, tmp_path):
    run, ops, env = recorded
    before = effects(env)
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[1]}")
    assert done.returncode == 4 and "has effects" in done.stderr
    assert not any(e.startswith("transfer") for e in effects(env)[len(before):])


def test_reuse_answers_from_the_record_and_rerun_runs_again(recorded, tmp_path):
    run, ops, env = recorded
    before = len(effects(env))
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[1]}", "--reuse", "transfer")
    assert done.returncode == 0, done.stderr
    new = effects(env)[before:]
    assert [e.split()[0] for e in new] == ["lookup"]            # transfer was not run again
    before = len(effects(env))
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[1]}", "--reuse",
                 "lookup,transfer")
    assert done.returncode == 0 and effects(env)[before:] == []   # nothing ran at all
    store = store_of(tmp_path)
    notes = [json.loads(r["config_json"])["replay"] for r in store.list_runs()
             if r["parent_run_id"]]
    store.close()
    assert {t["tool"]: t["how"] for t in notes[0]["tools"]} == {"lookup": "reuse", "transfer": "reuse"}


def test_rerunning_a_tool_with_effects_needs_allow_effects_as_well(recorded, tmp_path):
    run, ops, env = recorded
    before = len(effects(env))
    refused = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[1]}", "--rerun", "transfer")
    assert refused.returncode == 4 and "--allow-effects transfer" in refused.stderr
    assert not any(e.startswith("transfer") for e in effects(env)[before:])
    before = len(effects(env))
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[1]}", "--rerun", "transfer",
                 "--allow-effects", "transfer")
    assert done.returncode == 0, done.stderr
    assert [e.split()[0] for e in effects(env)[before:]] == ["lookup", "transfer"]


def test_reuse_with_other_arguments_stops_instead_of_guessing(recorded, tmp_path):
    run, ops, env = recorded
    before = len(effects(env))
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[1]}", "--set",
                 "input=a much longer question than before", "--reuse", "lookup,transfer")
    assert done.returncode == 4 and "no unused call" in done.stderr
    assert effects(env)[before:] == []


def test_tool_result_set_answers_the_first_tool_call(recorded, tmp_path):
    run, ops, env = recorded
    before = len(effects(env))
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[1]}", "--set",
                 "tool_result=forced", "--reuse", "transfer")
    assert done.returncode == 0, done.stderr
    assert effects(env)[before:] == []        # lookup got the forced result, transfer the record


def test_tool_flags_need_a_live_part(recorded, tmp_path):
    run, ops, env = recorded
    assert motif(tmp_path, env, "replay", run, "--reuse", "lookup").returncode == 2
