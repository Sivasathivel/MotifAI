"""M8h-2: what the provider's own tools did is recorded with the reply (``meta["hosted_calls"]``, in the run record and,
with the sources, on the memory node of the turn); the hosted ``mcp`` tool and its checks."""
from __future__ import annotations

import json

import pytest

from motif_ai import AgentNode, LLM, MaintenanceConfig, MemoryConfig, MemoryStore, Workflow
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import Message, ToolSchema
from motif_ai.core.maintenance import MAX_EVIDENCE, merge_into_child
from motif_ai.core.memory import StateNode
from motif_ai.core.nodes import _encode_reply
from motif_ai.core.providers import AnthropicMessages, Gemini
from motif_ai.core.providers.base import MAX_HOSTED_CALLS, hosted_call
from motif_ai.core.providers.mcp import allowed_hosts, mcp_wire, set_allowed_hosts
from motif_ai.runtime.config import load_config
from test_providers import JSON, SSE, server  # noqa: F401  (the local-server fixture)
from test_stream_tools import sse

HI = [Message("user", "look it up")]
CODE = "print('secret-looking code')"


def responses_llm(server):
    return LLM(endpoint=server["url"], model="gpt-x", provider="openai-responses", api_key="k", max_retries=0)


def final(*items, text="Done."):
    return {"id": "r1", "model": "gpt-x", "status": "completed", "usage": {},
            "output": [*items, {"type": "message", "content": [{"type": "output_text", "text": text}]}]}


ITEMS = [{"type": "web_search_call", "id": "w", "status": "completed", "action": {"type": "search", "query": "oslo news"}},
         {"type": "file_search_call", "id": "f", "status": "completed", "queries": ["q1", "q2"],
          "results": [{"file_id": "a", "text": "TOP SECRET CONTENTS"}, {"file_id": "b", "text": "x"}]},
         {"type": "code_interpreter_call", "id": "c", "status": "completed", "code": CODE, "outputs": [{"logs": "LOGS"}]},
         {"type": "mcp_call", "id": "m", "server_label": "docs", "name": "search", "arguments": "{}", "output": "OUT"},
         {"type": "mcp_call", "id": "m2", "server_label": "docs", "name": "fetch", "error": "boom with a secret"}]
EXPECTED = [{"kind": "web_search", "status": "completed", "detail": "oslo news"},
            {"kind": "file_search", "status": "completed", "detail": "q1, q2", "results": 2},
            {"kind": "code_interpreter", "status": "completed", "detail": f"{len(CODE)} characters of code"},
            {"kind": "mcp", "status": "completed", "detail": "docs.search"},
            {"kind": "mcp", "status": "failed", "detail": "docs.fetch"}]


# -- the summary ---------------------------------------------------------------------------------------------

def test_a_summary_is_short_capped_and_never_repeated():
    meta = {}
    hosted_call(meta, "web_search", "completed", "x" * 500)
    hosted_call(meta, "web_search", "completed", "x" * 500)
    assert meta["hosted_calls"] == [{"kind": "web_search", "status": "completed", "detail": "x" * 200}]
    for i in range(MAX_HOSTED_CALLS + 5):
        hosted_call(meta, "mcp", "completed", f"s.t{i}", results=i)
    assert len(meta["hosted_calls"]) == MAX_HOSTED_CALLS


# -- OpenAI Responses ------------------------------------------------------------------------------------------

def test_responses_records_each_tool_it_ran_and_none_of_what_they_found(server):
    server["answers"] = [(200, JSON, json.dumps(final(*ITEMS)).encode())]
    reply = responses_llm(server).chat(HI)
    assert reply.meta["hosted_calls"] == EXPECTED
    dump = json.dumps(reply.meta)
    for private in (CODE, "TOP SECRET", "LOGS", "OUT", "secret"):
        assert private not in dump
    assert _encode_reply(reply)["meta"]["hosted_calls"] == EXPECTED            # and so in the run record


def test_a_streamed_responses_reply_records_them_too(server):
    server["answers"] = [(200, SSE, sse({"type": "response.output_text.delta", "delta": "Done."},
                                        {"type": "response.completed", "response": final(*ITEMS)}, named=True))]
    events = list(responses_llm(server).stream_events(HI))
    assert events[-1].message.meta["hosted_calls"] == EXPECTED


def test_a_request_to_approve_a_tool_is_a_tool_call_that_runs_nothing(server):
    ask = {"type": "mcp_approval_request", "id": "a", "server_label": "docs", "name": "delete_all", "arguments": "{}"}
    server["answers"] = [(200, JSON, json.dumps(final(ask)).encode())]
    reply = responses_llm(server).chat(HI)
    assert [(c.tool_call_id, c.tool_name, c.arguments) for c in reply.tool_calls] == [
        ("mcp-approval:a", "mcp:docs.delete_all", {})]
    assert reply.meta["hosted_calls"] == [{"kind": "mcp_approval", "status": "requested", "detail": "docs.delete_all"}]
    assert len(server["bodies"]) == 1                                          # and nothing was answered for you


# -- Anthropic and Gemini ----------------------------------------------------------------------------------------

def anthropic_llm(server):
    return LLM(endpoint=server["url"], model="m", provider=AnthropicMessages(), api_key="k")


SEARCHED = [{"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "oslo"}},
            {"type": "web_search_tool_result", "tool_use_id": "s1", "content": [{"type": "web_search_result"}] * 3}]


def test_anthropic_records_a_search_and_how_many_results_it_gave(server):
    body = {"id": "m1", "model": "c", "stop_reason": "end_turn", "usage": {},
            "content": SEARCHED + [{"type": "text", "text": "News."}]}
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    reply = anthropic_llm(server).chat(HI, tools=[ToolSchema.hosted("web_search")])
    assert reply.meta["hosted_calls"] == [{"kind": "web_search", "status": "completed", "detail": "oslo", "results": 3}]


def test_anthropic_records_a_failed_search_and_a_streamed_one(server):
    failed = [SEARCHED[0], {"type": "web_search_tool_result", "tool_use_id": "s1",
                            "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}}]
    body = {"stop_reason": "end_turn", "usage": {}, "content": failed + [{"type": "text", "text": "Sorry."}]}
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    assert anthropic_llm(server).chat(HI).meta["hosted_calls"][0]["status"] == "failed"
    server["answers"] = [(200, SSE, sse(
        {"type": "message_start", "message": {"model": "c", "usage": {"input_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": SEARCHED[0]},
        {"type": "content_block_start", "index": 1, "content_block": SEARCHED[1]},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "News."}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"}))]
    events = list(anthropic_llm(server).stream_events(HI))
    assert events[-1].message.meta["hosted_calls"] == [
        {"kind": "web_search", "status": "completed", "detail": "oslo", "results": 3}]


def test_gemini_records_its_google_search(server):
    llm = LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k")
    grounding = {"groundingChunks": [{"web": {"uri": "https://a.example", "title": "A"}}], "webSearchQueries": ["oslo news"]}
    body = {"candidates": [{"content": {"parts": [{"text": "News."}]}, "finishReason": "STOP",
                            "groundingMetadata": grounding}], "usageMetadata": {}}
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    reply = llm.chat(HI, tools=[ToolSchema.hosted("google_search")])
    assert reply.meta["hosted_calls"] == [
        {"kind": "google_search", "status": "completed", "detail": "oslo news", "results": 1}]


# -- the memory node -----------------------------------------------------------------------------------------------

def build(server, tmp_path, early):
    llm = LLM(endpoint=server["url"], model="gpt-x", provider="openai-responses", api_key="k", max_retries=0)
    store = MemoryStore(str(tmp_path / "m.db"), require_vectors=False)
    wf = Workflow("w", memory=MemoryConfig(store=store, require_vectors=False, early_return=early,
                                          maintenance=MaintenanceConfig(enabled=False)))
    AgentNode(wf, "A", role="r", llm=llm)
    return wf


@pytest.mark.parametrize("early", [True, False], ids=["early-return", "whole"])
def test_the_node_of_a_turn_keeps_what_the_tools_did_and_the_sources(server, tmp_path, early):
    item = {"type": "message", "content": [{"type": "output_text", "text": "Done.", "annotations": [
        {"type": "url_citation", "url": "https://a.example/x", "title": "A"}]}]}
    body = {"id": "r1", "model": "gpt-x", "status": "completed", "usage": {},
            "output": [ITEMS[0], ITEMS[3], item]}
    server["answers"] = [(200, SSE, sse({"type": "response.output_text.delta", "delta": "Done."},
                                        {"type": "response.completed", "response": body}, named=True))
                         if early else (200, JSON, json.dumps(body).encode())]
    wf = build(server, tmp_path, early)
    wf.send("A", "find it")
    memory = wf.agent_states["A"].memory
    memory.wait_pending()
    node = memory.live_nodes()[-1]
    assert [(e["kind"], e.get("detail")) for e in node.evidence] == [
        ("web_search", "oslo news"), ("mcp", "docs.search"), ("sources", None)]
    assert node.evidence[-1]["urls"] == ["https://a.example/x"] and all(e["turn"] == 0 for e in node.evidence)
    assert "oslo news" not in node.search_text()                              # a trail, not searchable state
    wf.close_sync()


def test_a_node_without_evidence_loads_and_merging_keeps_the_newest():
    old, child = StateNode("w", "A"), StateNode("w", "A")
    old.evidence = [{"kind": "web_search", "turn": i} for i in range(MAX_EVIDENCE)]
    child.evidence = [{"kind": "mcp", "turn": 100 + i} for i in range(5)]
    merged = merge_into_child(old, child, 10, MaintenanceConfig())
    assert len(merged.evidence) == MAX_EVIDENCE and merged.evidence[-1]["turn"] == 104
    payload = json.loads(StateNode("w", "A").to_json())
    payload.pop("evidence")                                                   # a node stored before this existed
    assert StateNode.from_json(json.dumps(payload)).evidence == []


# -- the mcp tool --------------------------------------------------------------------------------------------------

GOOD = dict(server_label="docs", server_url="https://mcp.example.com/sse", require_approval="never")


@pytest.fixture(autouse=True)
def no_hosts():
    set_allowed_hosts(None)
    yield
    set_allowed_hosts(None)


def test_a_checked_mcp_tool_goes_out_as_the_provider_documents():
    assert mcp_wire(GOOD) == {"type": "mcp", **GOOD}
    assert mcp_wire({**GOOD, "allowed_tools": ["search"]})["allowed_tools"] == ["search"]


@pytest.mark.parametrize("change, message", [
    ({"require_approval": None}, "needs require_approval"),
    ({"server_url": "http://mcp.example.com"}, "https"),
    ({"server_url": "https://user:pw@mcp.example.com"}, "https"),
    ({"server_url": "https:///nohost"}, "https"),
    ({"server_url": None}, "server_url"),
    ({"server_label": "bad label!"}, "server_label"),
    ({"authorization": "Bearer abc"}, "authorization_env"),
    ({"headers": {"X": "y"}}, "authorization_env"),
    ({"authorization_env": "not a name"}, "environment variable"),
])
def test_an_unsafe_or_incomplete_mcp_tool_is_refused(change, message):
    options = {**GOOD, **change}
    options = {k: v for k, v in options.items() if v is not None}
    with pytest.raises(LLMError, match=message):
        mcp_wire(options)


def test_the_token_comes_from_the_environment_and_is_nowhere_else(monkeypatch):
    monkeypatch.setenv("DOCS_MCP_TOKEN", "tok-123")
    tool = ToolSchema.hosted("mcp", **GOOD, authorization_env="DOCS_MCP_TOKEN")
    assert "tok-123" not in repr(tool) and "tok-123" not in json.dumps(tool.options)
    assert mcp_wire(tool.options)["authorization"] == "tok-123" and "authorization_env" not in mcp_wire(tool.options)
    monkeypatch.delenv("DOCS_MCP_TOKEN")
    with pytest.raises(LLMError, match="DOCS_MCP_TOKEN is not set") as raised:
        mcp_wire(tool.options)
    assert "tok" not in str(raised.value)


def test_the_configured_hosts_are_the_only_ones_allowed():
    set_allowed_hosts(("mcp.example.com",))
    assert allowed_hosts() == ("mcp.example.com",) and mcp_wire(GOOD)
    with pytest.raises(LLMError, match="not in llm.mcp_allowed_hosts"):
        mcp_wire({**GOOD, "server_url": "https://evil.example.org/x"})
    set_allowed_hosts(())
    assert allowed_hosts() is None


def test_only_the_provider_that_has_it_takes_an_mcp_tool_and_it_is_sent_in_the_request(server, monkeypatch):
    monkeypatch.setenv("DOCS_MCP_TOKEN", "tok-123")
    server["answers"] = [(200, JSON, json.dumps(final()).encode())]
    responses_llm(server).chat(HI, tools=[ToolSchema.hosted("mcp", **GOOD, authorization_env="DOCS_MCP_TOKEN")])
    assert server["bodies"][0]["tools"] == [{"type": "mcp", **GOOD, "authorization": "tok-123"}]
    with pytest.raises(LLMError, match="has no hosted tool 'mcp'"):
        LLM(endpoint="http://x", model="m").provider.encode_hosted(ToolSchema.hosted("mcp", **GOOD))


def test_an_agent_refuses_a_bad_mcp_tool_when_it_is_built(server):
    wf = Workflow("w", memory=None)
    with pytest.raises(LLMError, match="https"):
        AgentNode(wf, "A", role="r", llm=responses_llm(server),
                  hosted_tools=[{"kind": "mcp", **GOOD, "server_url": "http://mcp.example.com"}])


# -- the configuration ---------------------------------------------------------------------------------------------

def test_the_hosts_are_configured_in_the_file_or_the_environment(tmp_path):
    (tmp_path / "motif-ai.toml").write_text('[llm]\nmcp_allowed_hosts = ["mcp.example.com", "docs.example.org"]\n')
    cfg, _ = load_config(str(tmp_path), env={})
    assert cfg.mcp_allowed_hosts == ("mcp.example.com", "docs.example.org")
    assert cfg.to_dict()["llm"] == {"mcp_allowed_hosts": ["mcp.example.com", "docs.example.org"], "mcp_auto_approve": [],
                                         "mcp_allowed_connectors": []}
    cfg, _ = load_config(str(tmp_path), env={"MOTIF_AI_MCP_HOSTS": "a.example.com, b.example.com"})
    assert cfg.mcp_allowed_hosts == ("a.example.com", "b.example.com")
    (tmp_path / "motif-ai.toml").unlink()
    assert load_config(str(tmp_path), env={})[0].mcp_allowed_hosts == ()
