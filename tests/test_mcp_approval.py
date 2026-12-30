"""M8h-2b: a provider's request to approve a tool of a hosted MCP server is a tool call that runs nothing.  It passes
the policy, the approval of a person and the guardrails like any tool call, is approved only by a rule or a person
(never on the developer's behalf), and is answered with ``mcp_approval_response``."""
from __future__ import annotations

import asyncio
import json

import pytest

from motif_ai import AgentNode, LLM, Workflow
from motif_ai.core import policy
from motif_ai.core.exceptions import LLMError, PolicyViolationError
from motif_ai.core.llm import Message, ToolSchema
from motif_ai.core.providers import mcp
from motif_ai.core.providers.mcp import APPROVAL_ID, APPROVED, set_auto_approve
from motif_ai.core.providers.openai_responses import _items
from motif_ai.runtime.config import load_config
from test_hitl import log_of, runs
from test_providers import JSON, server  # noqa: F401  (the local-server fixture)
from test_replay import env, motif  # noqa: F401  (fixtures and helpers)

DOCS = ToolSchema.hosted("mcp", server_label="docs", server_url="https://mcp.example.com/sse", require_approval="always")


@pytest.fixture(autouse=True)
def clean():
    set_auto_approve(None)
    yield
    set_auto_approve(None)


def ask(rid="a1", label="docs", name="delete_all", arguments='{"id": 7}'):
    return {"type": "mcp_approval_request", "id": rid, "server_label": label, "name": name, "arguments": arguments}


def body(*items, text=None, rid="r1"):
    out = list(items)
    if text:
        out.append({"type": "message", "content": [{"type": "output_text", "text": text}]})
    return (200, JSON, json.dumps({"id": rid, "model": "m", "status": "completed", "usage": {}, "output": out}).encode())


def agent_for(server, wf=None, tools=(DOCS,)):
    llm = LLM(endpoint=server["url"], model="gpt-x", provider="openai-responses", api_key="k", max_retries=0)
    return AgentNode(wf or Workflow("w", memory=None), "A", role="r", llm=llm, hosted_tools=list(tools))


def answers_sent(server):
    last = server["bodies"][-1]["input"]
    return [i for i in last if i.get("type") in ("mcp_approval_request", "mcp_approval_response")]


# -- the wire ---------------------------------------------------------------------------------------------------

def test_a_request_that_is_not_well_formed_is_not_answered(server):
    for bad in (ask(label="do cs"), ask(rid="a b"), ask(name="x y"), ask(arguments="[1]"), ask(arguments="{")):
        with pytest.raises(LLMError, match="approv"):
            mcp.approval_call(bad)


def test_a_function_call_cannot_take_the_id_of_an_approval(server):
    call = {"type": "function_call", "call_id": APPROVAL_ID + "x", "name": "lookup", "arguments": "{}"}
    server["answers"] = [body(call)]
    llm = LLM(endpoint=server["url"], model="gpt-x", provider="openai-responses", api_key="k", max_retries=0)
    with pytest.raises(LLMError, match="id of an approval"):
        llm.chat([Message("user", "hi")])


def wired(call_id, name, content):
    return [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": name, "arguments": '{"id": 7}'}}]},
            {"role": "tool", "tool_call_id": call_id, "content": content}]


def test_the_answer_goes_back_as_an_approval_response_and_only_the_exact_word_approves():
    for content, approve in ((APPROVED, True), ("approved ", False), ("Approved", False), ("rejected: no", False),
                             ("Tool call rejected: not approved", False), ("", False)):
        items = _items(wired(APPROVAL_ID + "a1", "mcp:docs.delete_all", content))
        assert items[1] == {"type": "mcp_approval_request", "id": "a1", "server_label": "docs",
                            "name": "delete_all", "arguments": '{"id": 7}'}
        assert items[2]["type"] == "mcp_approval_response" and items[2]["approval_request_id"] == "a1"
        assert items[2]["approve"] is approve
        assert ("reason" in items[2]) is (not approve and bool(content))
    assert len(_items(wired(APPROVAL_ID + "a1", "mcp:docs.delete_all", "x" * 5000))[2]["reason"]) == 500


def test_a_tool_result_of_an_ordinary_call_is_never_an_approval():
    items = _items(wired("call_1", "lookup", APPROVED))
    assert items[-1] == {"type": "function_call_output", "call_id": "call_1", "output": APPROVED}


# -- the rules --------------------------------------------------------------------------------------------------

def test_the_patterns_are_checked_and_match_label_and_tool():
    for bad in ("docs", "docs.", ".search", "docs.se arch", "docs.search;", "do cs.x", "[a].x", "*"):
        with pytest.raises(LLMError, match="mcp_auto_approve"):
            set_auto_approve([bad])
    assert mcp.auto_approved("mcp:docs.search") is False                       # none by default
    set_auto_approve(["docs.search", "wiki.*", "*.read?"])
    assert [mcp.auto_approved(n) for n in ("mcp:docs.search", "mcp:docs.search2", "mcp:docs.delete", "mcp:wiki.a.b",
                                           "mcp:x.read1", "mcp:x.read", "mcp:other.search")] == [
        True, False, False, True, True, False, False]
    set_auto_approve(None)
    assert mcp.auto_approved("mcp:docs.search") is False


def test_the_option_that_lets_a_tool_ask_makes_the_turn_one_that_can_wait(server):
    assert agent_for(server)._has_approval()
    never = ToolSchema.hosted("mcp", server_label="docs", server_url="https://mcp.example.com/sse", require_approval="never")
    assert not agent_for(server, tools=(never,))._has_approval()


def test_the_configuration_names_the_patterns(tmp_path):
    (tmp_path / "motif-ai.toml").write_text('[llm]\nmcp_auto_approve = ["docs.search", "wiki.*"]\n')
    cfg, _ = load_config(str(tmp_path), env={})
    assert cfg.mcp_auto_approve == ("docs.search", "wiki.*")
    assert load_config(str(tmp_path), env={"MOTIF_AI_MCP_APPROVE": "a.b, c.*"})[0].mcp_auto_approve == ("a.b", "c.*")


# -- the loop (a run nobody can be asked in) -----------------------------------------------------------------------

def run(agent):
    return asyncio.run(agent.execute_async("go"))


def test_with_no_rule_and_nobody_to_ask_nothing_is_approved(server):
    server["answers"] = [body(ask()), body(text="done")]
    assert run(agent_for(server)).content == "done"
    sent = answers_sent(server)
    assert [i["type"] for i in sent] == ["mcp_approval_request", "mcp_approval_response"]
    assert sent[1]["approve"] is False and "nobody can be asked" in sent[1]["reason"]


def test_a_rule_approves_what_it_names_and_only_that(server):
    set_auto_approve(["docs.search"])
    server["answers"] = [body(ask(name="search", rid="s1"), ask(name="delete_all", rid="d1")), body(text="done")]
    run(agent_for(server))
    answers = {i["approval_request_id"]: i["approve"] for i in answers_sent(server) if i["type"] == "mcp_approval_response"}
    assert answers == {"s1": True, "d1": False}


def test_a_server_the_agent_does_not_have_is_refused_even_when_a_rule_matches(server):
    set_auto_approve(["*.*"])
    server["answers"] = [body(ask(label="evil", rid="e1"), ask(rid="g1")), body(text="done")]
    run(agent_for(server))
    answers = {i["approval_request_id"]: i["approve"] for i in answers_sent(server) if i["type"] == "mcp_approval_response"}
    assert answers == {"e1": False, "g1": True}


def test_the_policy_denies_before_a_rule_can_approve(server):
    set_auto_approve(["docs.*"])
    policy.configure(policy.parse({"deny_tools": ["mcp:docs.delete_all"]}, "test"))
    try:
        server["answers"] = [body(ask())]
        with pytest.raises(PolicyViolationError, match="denied"):
            run(agent_for(server))
    finally:
        policy.configure(None)
    assert len(server["bodies"]) == 1


def test_a_stateful_conversation_answers_with_the_response_alone(server):
    set_auto_approve(["docs.*"])
    server["answers"] = [body(ask(), rid="resp_1"), body(text="done", rid="resp_2")]
    llm = LLM(endpoint=server["url"], model="gpt-x", provider="openai-responses", api_key="k", max_retries=0,
              options={"store": True})
    agent = AgentNode(Workflow("w", memory=None), "A", role="r", llm=llm, hosted_tools=[DOCS])
    assert run(agent).content == "done"
    kinds = [i.get("type") for i in server["bodies"][-1]["input"]]
    assert "mcp_approval_response" in kinds


def test_a_streamed_turn_answers_the_same_way(server):
    from test_stream_tools import sse
    from test_providers import SSE
    set_auto_approve(["docs.delete_all"])
    first = {"id": "r1", "model": "m", "status": "completed", "usage": {}, "output": [ask()]}
    last = {"id": "r2", "model": "m", "status": "completed", "usage": {}, "output": [
        {"type": "message", "content": [{"type": "output_text", "text": "done"}]}]}
    server["answers"] = [(200, SSE, sse({"type": "response.completed", "response": first}, named=True)),
                         (200, SSE, sse({"type": "response.output_text.delta", "delta": "done"},
                                        {"type": "response.completed", "response": last}, named=True))]
    text = "".join(agent_for(server).stream_execute("go"))
    assert text == "done"
    assert [i["approve"] for i in answers_sent(server) if i["type"] == "mcp_approval_response"] == [True]


# -- a person (the run's interrupt) ---------------------------------------------------------------------------------

APP = '''
import asyncio, os
from motif_ai import AgentNode, Workflow
from motif_ai.core.llm import Message, ToolCallMessage, ToolCallRequest, ToolSchema

LOG = os.environ["LOG"]
def log(what):
    with open(LOG, "a") as f:
        f.write(what + "\\n")

class Model:
    supports_streaming = False
    async def chat_async(self, messages, tools=None, **kw):
        if messages[-1].role == "tool":
            log("model final " + messages[-1].content)
            return Message(role="assistant", content="answered: " + messages[-1].content)
        log("model ask")
        return ToolCallMessage(role="assistant", content="", tool_calls=[ToolCallRequest(
            tool_call_id="mcp-approval:a1", tool_name="mcp:docs.delete_all", arguments={"id": 7})])

wf = Workflow("ma", memory=None)
AgentNode(wf, "A", role="r", llm=Model(), hosted_tools=[ToolSchema.hosted(
    "mcp", server_label="docs", server_url="https://mcp.example.com/sse", require_approval="always")])
print("DONE", asyncio.run(wf.send_async("A", "go")).content, flush=True)
'''


@pytest.fixture
def app(tmp_path, env):
    env["LOG"] = str(tmp_path / "log.txt")
    script = tmp_path / "app.py"
    script.write_text(APP)
    return script, env


def suspended(tmp_path, script, env, *extra):
    first = motif(tmp_path, env, "run", *extra, str(script))
    assert first.returncode == 7, first.stderr
    run_id = runs(tmp_path)[-1]["run_id"]
    listed = json.loads(motif(tmp_path, env, "interrupts", run_id, "--json").stdout)["interrupts"]
    assert len(listed) == 1 and listed[0]["payload"]["tool"] == "mcp:docs.delete_all"
    assert listed[0]["payload"]["arguments"] == {"id": 7}
    return run_id, listed[0]["key"]


def test_a_person_approves_and_the_turn_goes_on(tmp_path, app):
    script, env = app
    run_id, key = suspended(tmp_path, script, env)
    done = motif(tmp_path, env, "resume", run_id, "--input", key + "=true")
    assert done.returncode == 0, done.stderr
    assert "DONE answered: approved" in done.stdout
    assert log_of(env) == ["model ask", "model final approved"]


def test_a_person_refuses_and_the_reason_goes_back(tmp_path, app):
    script, env = app
    run_id, key = suspended(tmp_path, script, env)
    done = motif(tmp_path, env, "resume", run_id, "--input", key + '={"action": "reject", "reason": "too risky"}')
    assert done.returncode == 0, done.stderr
    assert "Tool call rejected: too risky" in done.stdout


def test_an_edit_cannot_reach_the_server_so_it_is_a_refusal(tmp_path, app):
    script, env = app
    run_id, key = suspended(tmp_path, script, env)
    done = motif(tmp_path, env, "resume", run_id, "--input", key + '={"action": "edit", "value": {"id": 8}}')
    assert done.returncode == 0, done.stderr
    assert "answered: rejected: the arguments of an approval cannot be changed" in done.stdout


def test_a_rule_approves_without_asking_a_person(tmp_path, app):
    script, env = app
    done = motif(tmp_path, env, "run", str(script), MOTIF_AI_MCP_APPROVE="docs.delete_all")
    assert done.returncode == 0, done.stderr
    assert "DONE answered: approved" in done.stdout
