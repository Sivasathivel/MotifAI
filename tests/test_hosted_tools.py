"""M7b-6d-2: tools the provider runs (``ToolSchema.hosted``) and the sources an answer used (``meta["citations"]``)."""
from __future__ import annotations

import json

import pytest

from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message, ToolSchema
from motif_ai.core.providers import AnthropicMessages, BedrockConverse, Gemini
from motif_ai.core.providers.base import MAX_CITATIONS, cite
from test_providers import JSON, SSE, server  # noqa: F401  (the local-server fixture)

HI = [Message("user", "what is new in Oslo?")]
OWN = ToolSchema("weather", "the weather", {"type": "object", "properties": {"city": {"type": "string"}}})


def sse(*events) -> bytes:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()


def test_a_hosted_tool_is_a_tool_schema_made_by_a_factory():
    tool = ToolSchema.hosted("web_search", max_uses=3)
    assert isinstance(tool, ToolSchema) and tool.hosted_kind == "web_search" and tool.options == {"max_uses": 3}
    assert OWN.hosted_kind is None and OWN.options == {}
    with pytest.raises(ValueError, match="needs a kind"):
        ToolSchema.hosted(" ")


def test_a_provider_without_that_tool_says_which_it_has():
    web = ToolSchema.hosted("web_search")
    with pytest.raises(LLMError, match=r"'openai' provider has no hosted tool 'web_search' \(it has: none\)"):
        LLM(endpoint="http://x", model="m").provider.build_request(LLM(endpoint="http://x", model="m"), [], [web], {})
    llm = LLM(endpoint="http://x", model="m", provider="gemini")
    with pytest.raises(LLMError, match=r"has no hosted tool 'web_search' \(it has: google_search\)"):
        llm.provider.build_request(llm, [{"role": "user", "content": "x"}], [web], {})
    bedrock = BedrockConverse(region="us-east-1")
    with pytest.raises(LLMError, match="has no hosted tool"):
        bedrock.build_request(LLM(endpoint="http://x", model="m", provider=bedrock), [{"role": "user", "content": "x"}], [web], {})


def test_citations_are_one_entry_per_url_cut_short_and_capped():
    meta = {}
    cite(meta, "https://a", "A", "x" * 500)
    cite(meta, "https://a", "again")
    cite(meta, "", "no url")
    cite(meta, None)
    assert meta["citations"] == [{"url": "https://a", "title": "A", "text": "x" * 300}]
    for i in range(MAX_CITATIONS + 10):
        cite(meta, f"https://s/{i}")
    assert len(meta["citations"]) == MAX_CITATIONS


# -- OpenAI Responses ---------------------------------------------------------------------------------------------

def responses_llm(server):
    return LLM(endpoint=server["url"], model="m", provider="openai-responses", api_key="k")


def test_responses_sends_the_tool_beside_our_own_and_reads_url_citations(server):
    body = {"id": "r1", "status": "completed", "usage": {}, "output": [
        {"type": "web_search_call", "id": "ws1", "status": "completed"},
        {"type": "message", "content": [{"type": "output_text", "text": "News.", "annotations": [
            {"type": "url_citation", "url": "https://a.example/x", "title": "A", "start_index": 0, "end_index": 4},
            {"type": "url_citation", "url": "https://a.example/x", "title": "A", "start_index": 5, "end_index": 6},
            {"type": "url_citation", "url": "https://b.example", "title": "B"}]}]}]}
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    reply = responses_llm(server).chat(HI, tools=[ToolSchema.hosted("web_search", search_context_size="low"), OWN])
    sent = server["bodies"][0]["tools"]
    assert sent[0] == {"type": "web_search", "search_context_size": "low"} and sent[1]["type"] == "function"
    assert [c["url"] for c in reply.meta["citations"]] == ["https://a.example/x", "https://b.example"]


def test_responses_stream_ends_with_the_citations(server):
    final = {"id": "r1", "status": "completed", "usage": {}, "output": [
        {"type": "message", "content": [{"type": "output_text", "text": "News.", "annotations": [
            {"type": "url_citation", "url": "https://a.example", "title": "A"}]}]}]}
    server["answers"] = [(200, SSE, sse({"type": "response.output_text.delta", "delta": "News."},
                                        {"type": "response.completed", "response": final}))]
    events = list(responses_llm(server).stream_events(HI, tools=[ToolSchema.hosted("web_search")]))
    assert events[-1].message.meta["citations"] == [{"url": "https://a.example", "title": "A", "text": ""}]


# -- Anthropic ---------------------------------------------------------------------------------------------------------

def anthropic_llm(server):
    return LLM(endpoint=server["url"], model="m", provider=AnthropicMessages(), api_key="k")


def test_anthropic_sends_the_versioned_tool_and_reads_citations_and_search_counts(server):
    body = {"id": "m1", "model": "claude-x", "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": [
                {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "oslo"}},
                {"type": "web_search_tool_result", "tool_use_id": "s1", "content": [{"type": "web_search_result"}]},
                {"type": "text", "text": "News.", "citations": [
                    {"type": "web_search_result_location", "url": "https://a.example", "title": "A", "cited_text": "passage"}]}]}
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    reply = anthropic_llm(server).chat(HI, tools=[ToolSchema.hosted("web_search", max_uses=2), OWN])
    sent = server["bodies"][0]["tools"]
    assert sent[0] == {"type": "web_search_20250305", "name": "web_search", "max_uses": 2} and sent[1]["name"] == "weather"
    assert reply.content == "News." and not getattr(reply, "tool_calls", None)
    assert reply.meta["citations"] == [{"url": "https://a.example", "title": "A", "text": "passage"}]
    assert reply.meta["hosted_tool_uses"] == 1 and "ignored_blocks" not in reply.meta
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    anthropic_llm(server).chat(HI, tools=[ToolSchema.hosted("web_search", type="web_search_20260101")])
    assert server["bodies"][1]["tools"][0]["type"] == "web_search_20260101"


def test_anthropic_notes_a_failed_search_and_streams_citations(server):
    body = {"stop_reason": "end_turn", "usage": {}, "content": [
        {"type": "web_search_tool_result", "tool_use_id": "s1",
         "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}},
        {"type": "text", "text": "Sorry."}]}
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    assert anthropic_llm(server).chat(HI).meta["hosted_tool_errors"] == ["max_uses_exceeded"]
    server["answers"] = [(200, SSE, sse(
        {"type": "message_start", "message": {"model": "c", "usage": {"input_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "News."}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "citations_delta", "citation": {
            "type": "web_search_result_location", "url": "https://a.example", "title": "A", "cited_text": "p"}}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"}))]
    events = list(anthropic_llm(server).stream_events(HI))
    assert events[-1].message.meta["citations"] == [{"url": "https://a.example", "title": "A", "text": "p"}]


# -- Gemini ------------------------------------------------------------------------------------------------------------

GROUNDING = {"groundingChunks": [{"web": {"uri": "https://a.example", "title": "A"}},
                                 {"web": {"uri": "https://b.example", "title": "B"}}],
             "webSearchQueries": ["oslo news"]}


def test_gemini_sends_google_search_beside_declared_functions_and_reads_the_grounding(server):
    llm = LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k")
    body = {"candidates": [{"content": {"parts": [{"text": "News."}]}, "finishReason": "STOP",
                            "groundingMetadata": GROUNDING}], "usageMetadata": {}}
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    reply = llm.chat(HI, tools=[ToolSchema.hosted("google_search"), OWN])
    tools = server["bodies"][0]["tools"]
    assert tools[0]["functionDeclarations"][0]["name"] == "weather" and tools[1] == {"google_search": {}}
    assert [c["url"] for c in reply.meta["citations"]] == ["https://a.example", "https://b.example"]
    assert reply.meta["search_queries"] == ["oslo news"]
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    llm.chat(HI, tools=[ToolSchema.hosted("google_search")])
    assert server["bodies"][1]["tools"] == [{"google_search": {}}]                # no empty declarations entry


def test_gemini_stream_carries_the_grounding_too(server):
    llm = LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k")
    server["answers"] = [(200, SSE, sse(
        {"candidates": [{"content": {"parts": [{"text": "News."}]}}]},
        {"candidates": [{"content": {"parts": [{"text": ""}]}, "finishReason": "STOP", "groundingMetadata": GROUNDING}]}))]
    events = list(llm.stream_events(HI, tools=[ToolSchema.hosted("google_search")]))
    assert [c["url"] for c in events[-1].message.meta["citations"]] == ["https://a.example", "https://b.example"]
