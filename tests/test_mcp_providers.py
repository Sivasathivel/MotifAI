"""M8h-2c: the hosted ``mcp`` tool on Anthropic, connector ids, credential sources and the approver: one checked,
provider-neutral description that any provider (the built-in ones or one registered later) turns into its own wire."""
from __future__ import annotations

import json

import pytest

from motif_ai import LLM
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import Message, ToolSchema
from motif_ai.core.providers import AnthropicMessages, Gemini
from motif_ai.core.providers import mcp
from motif_ai.core.providers.mcp import (mcp_server, register_mcp_auth, set_allowed_connectors, set_auto_approve,
                                          set_mcp_approver)
from motif_ai.core.providers.openai_responses import OpenAIResponses
from motif_ai.runtime.config import load_config
from test_mcp_approval import agent_for, answers_sent, ask, body, run
from test_providers import JSON, SSE, server  # noqa: F401  (the local-server fixture)
from test_stream_tools import sse

HI = [Message("user", "look it up")]
URL = "https://mcp.example.com/sse"
DOCS = dict(server_label="docs", server_url=URL, require_approval="never")


@pytest.fixture(autouse=True)
def clean():
    def reset():
        set_auto_approve(None)
        set_allowed_connectors(None)
        set_mcp_approver(None)
        mcp._sources.clear()
    reset()
    yield
    reset()


def anthropic(server):
    return LLM(endpoint=server["url"], model="m", provider=AnthropicMessages(), api_key="k", max_retries=0)


def claude_reply(*blocks, stop="end_turn"):
    return (200, JSON, json.dumps({"id": "m1", "model": "c", "stop_reason": stop, "usage": {},
                                   "content": list(blocks)}).encode())


# -- Anthropic ------------------------------------------------------------------------------------------------

def test_the_server_goes_to_mcp_servers_and_the_tools_to_a_toolset_with_the_beta_header(server, monkeypatch):
    monkeypatch.setenv("DOCS_TOKEN", "tok-123")
    server["answers"] = [claude_reply({"type": "text", "text": "ok"})]
    anthropic(server).chat(HI, tools=[ToolSchema.hosted("mcp", **DOCS, authorization_env="DOCS_TOKEN")])
    sent = server["bodies"][0]
    assert sent["mcp_servers"] == [{"type": "url", "url": URL, "name": "docs", "authorization_token": "tok-123"}]
    assert sent["tools"] == [{"type": "mcp_toolset", "mcp_server_name": "docs"}]
    assert server["headers"][0]["anthropic-beta"] == "mcp-client-2025-11-20"


def test_allowed_tools_become_an_allow_list_and_a_tool_without_a_token_sends_none(server):
    server["answers"] = [claude_reply({"type": "text", "text": "ok"})]
    anthropic(server).chat(HI, tools=[ToolSchema.hosted("mcp", **DOCS, allowed_tools=["search", "fetch"])])
    sent = server["bodies"][0]
    assert sent["mcp_servers"] == [{"type": "url", "url": URL, "name": "docs"}]
    assert sent["tools"][0]["default_config"] == {"enabled": False}
    assert sent["tools"][0]["configs"] == {"search": {"enabled": True}, "fetch": {"enabled": True}}


@pytest.mark.parametrize("options, match", [
    ({**DOCS, "require_approval": "always"}, "without asking"),
    ({**DOCS, "require_approval": {"never": {"tool_names": ["a"]}}}, "without asking"),
    ({"server_label": "docs", "connector_id": "connector_gmail", "require_approval": "never",
      "authorization_env": "T"}, "no connector"),
    ({**DOCS, "allowed_tools": "search"}, "list of tool names"),
    ({**DOCS, "allowed_tools": ["a"], "configs": {}}, "list of tool names"),
])
def test_what_anthropic_cannot_do_is_said_before_anything_is_sent(server, monkeypatch, options, match):
    monkeypatch.setenv("T", "x")
    with pytest.raises(LLMError, match=match):
        anthropic(server).chat(HI, tools=[ToolSchema.hosted("mcp", **options)])
    assert not server["bodies"]


def test_two_servers_need_two_labels(server):
    tools = [ToolSchema.hosted("mcp", **DOCS), ToolSchema.hosted("mcp", **DOCS)]
    with pytest.raises(LLMError, match="same server_label"):
        anthropic(server).chat(HI, tools=tools)


def test_the_blocks_of_a_server_run_tool_are_summarised_and_sent_back_whole(server):
    use = {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "search", "server_name": "docs",
           "input": {"q": "SECRET QUERY"}}
    result = {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "is_error": False,
              "content": [{"type": "text", "text": "SECRET RESULT"}]}
    listing = {"type": "mcp_tool_listing", "mcp_server_name": "docs", "tools": [{"name": "search"}, {"name": "x"}]}
    server["answers"] = [claude_reply(listing, use, result, {"type": "text", "text": "Found."})]
    reply = anthropic(server).chat(HI, tools=[ToolSchema.hosted("mcp", **DOCS)])
    assert reply.meta["hosted_calls"] == [
        {"kind": "mcp_list_tools", "status": "completed", "detail": "docs", "results": 2},
        {"kind": "mcp", "status": "completed", "detail": "docs.search"}]
    assert "SECRET" not in json.dumps(reply.meta)
    carried = reply.provider_state[0]["blocks"]
    assert [b["type"] for b in carried] == ["mcp_tool_listing", "mcp_tool_use", "mcp_tool_result", "text"]


def test_a_failed_server_tool_is_recorded_as_failed(server):
    use = {"type": "mcp_tool_use", "id": "u1", "name": "search", "server_name": "docs", "input": {}}
    result = {"type": "mcp_tool_result", "tool_use_id": "u1", "is_error": True, "content": [{"type": "text", "text": "boom"}]}
    server["answers"] = [claude_reply(use, result, {"type": "text", "text": "Sorry."})]
    reply = anthropic(server).chat(HI, tools=[ToolSchema.hosted("mcp", **DOCS)])
    assert reply.meta["hosted_calls"] == [{"kind": "mcp", "status": "failed", "detail": "docs.search"}]


def test_a_streamed_reply_is_summarised_the_same_way(server):
    events = [
        {"type": "message_start", "message": {"id": "m1", "model": "c", "usage": {"input_tokens": 3}}},
        {"type": "content_block_start", "index": 0, "content_block": {
            "type": "mcp_tool_use", "id": "u1", "name": "search", "server_name": "docs", "input": {}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"q": "S"}'}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {
            "type": "mcp_tool_result", "tool_use_id": "u1", "is_error": False, "content": [{"type": "text", "text": "R"}]}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "Found."}},
        {"type": "content_block_stop", "index": 2},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
        {"type": "message_stop"}]
    server["answers"] = [(200, SSE, sse(*events, named=True))]
    done = list(anthropic(server).stream_events(HI, tools=[ToolSchema.hosted("mcp", **DOCS)]))[-1].message
    assert done.meta["hosted_calls"] == [{"kind": "mcp", "status": "completed", "detail": "docs.search"}]
    assert [b["type"] for b in done.provider_state[0]["blocks"]] == ["mcp_tool_use", "mcp_tool_result", "text"]
    assert done.provider_state[0]["blocks"][0]["input"] == {"q": "S"}


def test_a_provider_without_the_tool_says_so(server):
    llm = LLM(endpoint=server["url"], model="m", provider=Gemini(), api_key="k", max_retries=0)
    with pytest.raises(LLMError, match="no hosted tool 'mcp'"):
        llm.chat(HI, tools=[ToolSchema.hosted("mcp", **DOCS)])


# -- connector ids (OpenAI) ---------------------------------------------------------------------------------------

def responses(server):
    return LLM(endpoint=server["url"], model="gpt-x", provider="openai-responses", api_key="k", max_retries=0)


CONNECTOR = dict(server_label="mail", connector_id="connector_gmail", require_approval="always", authorization_env="MAIL_TOKEN")


def test_a_connector_goes_out_by_id_with_its_token(server, monkeypatch):
    monkeypatch.setenv("MAIL_TOKEN", "oauth-1")
    server["answers"] = [body(text="ok")]
    responses(server).chat(HI, tools=[ToolSchema.hosted("mcp", **CONNECTOR)])
    assert server["bodies"][0]["tools"] == [{"type": "mcp", "server_label": "mail", "connector_id": "connector_gmail",
                                             "require_approval": "always", "authorization": "oauth-1"}]


@pytest.mark.parametrize("options, match", [
    ({**CONNECTOR, "server_url": URL}, "exactly one"),
    ({k: v for k, v in CONNECTOR.items() if k != "connector_id"}, "exactly one"),
    ({**CONNECTOR, "connector_id": "gmail"}, "connector_"),
    ({**CONNECTOR, "connector_id": "connector_Gmail;"}, "connector_"),
    ({k: v for k, v in CONNECTOR.items() if k != "authorization_env"}, "needs a credential"),
])
def test_a_connector_is_checked(monkeypatch, options, match):
    monkeypatch.setenv("MAIL_TOKEN", "oauth-1")
    with pytest.raises(LLMError, match=match):
        mcp_server(options)


def test_the_connectors_may_be_limited(monkeypatch):
    monkeypatch.setenv("MAIL_TOKEN", "oauth-1")
    set_allowed_connectors(["connector_googledrive"])
    with pytest.raises(LLMError, match="mcp_allowed_connectors"):
        mcp_server(CONNECTOR)
    set_allowed_connectors(["connector_gmail"])
    assert mcp_server(CONNECTOR)[0]["connector_id"] == "connector_gmail"
    with pytest.raises(LLMError, match="mcp_allowed_connectors"):
        set_allowed_connectors(["gmail"])


def test_the_configuration_names_the_connectors(tmp_path):
    (tmp_path / "motif-ai.toml").write_text('[llm]\nmcp_allowed_connectors = ["connector_gmail"]\n')
    assert load_config(str(tmp_path), env={})[0].mcp_allowed_connectors == ("connector_gmail",)
    assert load_config(str(tmp_path), env={"MOTIF_AI_MCP_CONNECTORS": "connector_a, connector_b"}
                       )[0].mcp_allowed_connectors == ("connector_a", "connector_b")


# -- credential sources ---------------------------------------------------------------------------------------------

def test_a_registered_source_gives_the_credential_when_the_request_is_built(server):
    seen = []

    def vault(described):
        seen.append(described)
        return "short-lived-" + str(len(seen))
    register_mcp_auth("vault", vault)
    server["answers"] = [body(text="a"), body(text="b")]
    llm = responses(server)
    tool = ToolSchema.hosted("mcp", **DOCS, authorization_source="vault", authorization_ref="team/docs")
    llm.chat(HI, tools=[tool])
    llm.chat(HI, tools=[tool])
    assert [b["tools"][0]["authorization"] for b in server["bodies"]] == ["short-lived-1", "short-lived-2"]   # each time
    described = seen[-1]
    assert described["label"] == "docs" and described["url"] == URL and described["ref"] == "team/docs"
    assert "short-lived" not in json.dumps(described) and "authorization_source" in tool.options
    assert "short-lived" not in repr(tool) and "short-lived" not in json.dumps(tool.options)


def test_a_source_that_fails_or_gives_nothing_fails_the_request_without_its_words():
    register_mcp_auth("bad", lambda d: (_ for _ in ()).throw(RuntimeError("the secret is hunter2")))
    register_mcp_auth("none", lambda d: None)
    with pytest.raises(LLMError) as raised:
        mcp_server({**DOCS, "authorization_source": "bad"})
    assert "'bad' failed" in str(raised.value) and "hunter2" not in str(raised.value) and raised.value.__cause__ is None
    with pytest.raises(LLMError, match="gave no credential"):
        mcp_server({**DOCS, "authorization_source": "none"})
    with pytest.raises(LLMError, match="no credential source 'nobody'"):
        mcp_server({**DOCS, "authorization_source": "nobody"})


def test_the_source_options_are_checked(monkeypatch):
    monkeypatch.setenv("T", "x")
    register_mcp_auth("vault", lambda d: "t")
    for options, match in (({"authorization_env": "T", "authorization_source": "vault"}, "not both"),
                           ({"authorization_ref": "x"}, "authorization_ref"),
                           ({"authorization_source": "vault", "authorization_ref": "a b"}, "authorization_ref"),
                           ({"authorization_source": "vault", "authorization_ref": 7}, "authorization_ref")):
        with pytest.raises(LLMError, match=match):
            mcp_server({**DOCS, **options})
    with pytest.raises(ValueError, match="exists"):
        register_mcp_auth("vault", lambda d: "u")
    register_mcp_auth("vault", lambda d: "u", replace=True)
    for bad in ("env", "a b", ""):
        with pytest.raises(ValueError):
            register_mcp_auth(bad, lambda d: "u")


def test_the_built_in_providers_take_a_text_and_another_provider_may_take_more(server):
    register_mcp_auth("rich", lambda d: {"kind": "signed", "claims": ["a"]})
    options = {**DOCS, "authorization_source": "rich"}
    with pytest.raises(LLMError, match="token text"):
        mcp.mcp_wire(options)
    assert mcp_server(options)[1] == {"kind": "signed", "claims": ["a"]}


def test_a_provider_registered_later_builds_its_own_wire_from_the_same_checked_description(server):
    class Acme(OpenAIResponses):
        name = "acme"

        def hosted_wire(self, tool):
            description, credential = mcp_server(tool.options)
            return {"type": "acme_mcp", "name": description["label"], "endpoint": description["url"],
                    "auth": credential, "tools": description["allowed_tools"]}
    register_mcp_auth("agentos", lambda d: {"agentos": d["label"]})
    llm = LLM(endpoint=server["url"], model="m", provider=Acme(), api_key="k", max_retries=0)
    server["answers"] = [body(text="ok")]
    llm.chat(HI, tools=[ToolSchema.hosted("mcp", **DOCS, allowed_tools={"tool_names": ["a"]},
                                          authorization_source="agentos")])
    assert server["bodies"][0]["tools"] == [{"type": "acme_mcp", "name": "docs", "endpoint": URL,
                                             "auth": {"agentos": "docs"}, "tools": ["a"]}]
    with pytest.raises(LLMError, match="https"):                    # and the checks cannot be skipped
        llm.chat(HI, tools=[ToolSchema.hosted("mcp", **{**DOCS, "server_url": "http://x.example.com"})])


# -- the approver ------------------------------------------------------------------------------------------------------

def decide(server, approver, *requests):
    set_mcp_approver(approver)
    server["answers"] = [body(*requests), body(text="done")]
    run(agent_for(server))
    return {i["approval_request_id"]: i["approve"] for i in answers_sent(server) if i["type"] == "mcp_approval_response"}


def test_an_approver_decides_with_what_it_is_told(server):
    told = []

    def approver(request):
        told.append(request)
        return request["tool"] == "search"
    got = decide(server, approver, ask(rid="s1", name="search", arguments='{"q": "x"}'), ask(rid="d1", name="delete_all"))
    assert got == {"s1": True, "d1": False}
    assert told[0] == {"server": "docs", "tool": "search", "arguments": {"q": "x"}, "agent": "A"}


def test_an_approver_that_does_not_decide_leaves_it_to_the_rules_and_then_nobody(server):
    set_auto_approve(["docs.search"])
    got = decide(server, lambda r: None, ask(rid="s1", name="search"), ask(rid="d1", name="delete_all"))
    assert got == {"s1": True, "d1": False}


def test_an_approver_that_fails_or_answers_oddly_approves_nothing(server):
    def broken(request):
        raise RuntimeError("down")
    assert decide(server, broken, ask(rid="a")) == {"a": False}
    server["bodies"].clear()
    assert decide(server, lambda r: "yes", ask(rid="b")) == {"b": False}                   # not a bool: no decision


def test_an_approver_cannot_approve_a_server_the_agent_does_not_have(server):
    got = decide(server, lambda r: True, ask(rid="e1", label="evil"), ask(rid="g1"))
    assert got == {"e1": False, "g1": True}


def test_an_approver_cannot_approve_what_the_policy_denies(server):
    from motif_ai.core import policy
    from motif_ai.core.exceptions import PolicyViolationError
    set_mcp_approver(lambda r: True)
    policy.configure(policy.parse({"deny_tools": ["mcp:docs.delete_all"]}, "test"))
    try:
        server["answers"] = [body(ask())]
        with pytest.raises(PolicyViolationError):
            run(agent_for(server))
    finally:
        policy.configure(None)
