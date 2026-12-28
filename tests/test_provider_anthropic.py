"""Anthropic Messages adapter (M7b-2, FR-PRV-01/02, T-PRV-01): request shape, reply reading, stop reasons,
streaming, the 529 retry, and structured output (native and forced-tool).  Fixtures are 'documented'
until recorded (``fixtures/providers/STATUS.json``)."""
from __future__ import annotations

import json
from typing import Dict, List

import pytest
from pydantic import BaseModel

from motif_ai import AgentNode, IncompleteReplyError, Workflow
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message, ToolCallMessage, ToolSchema
from motif_ai.core.providers.anthropic import AnthropicMessages, native_schema
from motif_ai.core.providers.conversation import conversation_from_wire
from test_providers import JSON, SSE, fixture, server  # noqa: F401  (the local-server fixture)


def llm_for(server, provider=None, **kw):
    return LLM(endpoint=server["url"], model="claude-haiku-5-5", api_key="test-key",
               provider=provider or "anthropic", max_retries=kw.pop("max_retries", 1),
               retry_base_delay=0.01, **kw)


def text_of(name):
    return "".join(b["text"] for b in json.loads(fixture(name))["content"] if b["type"] == "text")


class Person(BaseModel):
    name: str
    age: int


class Tally(BaseModel):
    counts: Dict[str, int]


class Node(BaseModel):
    value: int
    children: List["Node"] = []


# -- request ---------------------------------------------------------------------------------------

def test_chat_sends_system_apart_merges_turns_and_reads_the_reply(server):
    server["answers"] = [(200, {**JSON, "request-id": "req_9"}, fixture("anthropic_text.json"))]
    reply = llm_for(server).chat([Message("system", "Be brief."), Message("system", "No emoji."),
                                  Message("user", "hi"), Message("user", "again")])
    sent = server["bodies"][0]
    assert server["paths"] == ["/v1/messages"]
    assert sent["system"] == "Be brief.\n\nNo emoji."
    assert sent["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"},
                                                             {"type": "text", "text": "again"}]}]
    assert sent["max_tokens"] == 4096 and "stream" not in sent
    assert reply.content == text_of("anthropic_text.json")
    assert reply.meta["provider"] == "anthropic" and reply.meta["request_id"] == "req_9"
    assert reply.meta["model"] == "claude-haiku-5-5" and reply.meta["stop_reason"] == "end_turn"


def test_headers_use_x_api_key_and_the_version_not_bearer(server):
    seen = {}
    p = AnthropicMessages()
    llm = LLM(endpoint=server["url"], model="m", api_key="k1", provider=p, headers={"x-extra": "1"})
    seen.update(p.headers(llm))
    assert seen["x-api-key"] == "k1" and seen["anthropic-version"] == "2023-06-01"
    assert "Authorization" not in seen and seen["x-extra"] == "1"
    over = LLM(endpoint=server["url"], api_key="k", provider=p, headers={"anthropic-version": "9999"})
    assert p.headers(over)["anthropic-version"] == "9999"


def test_token_limit_stop_and_sampling_arguments_are_mapped_or_passed_through(server):
    server["answers"] = [(200, JSON, fixture("anthropic_text.json"))] * 3
    llm = llm_for(server)
    llm.chat([Message("user", "hi")], max_completion_tokens=77, stop="END", temperature=0.2, top_p=0.9)
    llm.chat([Message("user", "hi")], max_output_tokens=55, stop=["a", "b"])
    llm_for(server, provider=AnthropicMessages(default_max_tokens=900)).chat([Message("user", "hi")])
    first, second, third = server["bodies"]
    assert first["max_tokens"] == 77 and first["stop_sequences"] == ["END"]
    assert first["temperature"] == 0.2 and first["top_p"] == 0.9
    assert "stop" not in first and "max_completion_tokens" not in first
    assert second["max_tokens"] == 55 and second["stop_sequences"] == ["a", "b"]
    assert third["max_tokens"] == 900
    with pytest.raises(ValueError):
        AnthropicMessages(default_max_tokens=0)


def test_conversation_rules_are_errors_not_guesses():
    with pytest.raises(LLMError, match="begin with a user"):
        conversation_from_wire([{"role": "assistant", "content": "hi"}, {"role": "user", "content": "x"}])
    with pytest.raises(LLMError, match="no user message"):
        conversation_from_wire([{"role": "system", "content": "only"}])


def test_endpoint_suffix_is_not_doubled():
    assert LLM(endpoint="https://api.anthropic.com/v1/messages", provider="anthropic").endpoint == \
        "https://api.anthropic.com"


# -- tools ------------------------------------------------------------------------------------------

def test_tool_calls_round_trip_as_blocks_and_parallel_results_share_a_message(server):
    server["answers"] = [(200, JSON, fixture("anthropic_tools.json")),
                         (200, JSON, fixture("anthropic_text.json"))]
    llm = llm_for(server)
    tool = ToolSchema("lookup", "find a city", {"type": "object", "properties": {"city": {"type": "string"}}})
    asked = llm.chat([Message("user", "weather?")], tools=[tool])
    assert isinstance(asked, ToolCallMessage) and asked.content == "I'll look that up."
    call = asked.tool_calls[0]
    assert (call.tool_call_id, call.tool_name, call.arguments) == ("toolu_01A", "lookup", {"city": "Oslo"})
    assert server["bodies"][0]["tools"] == [{"name": "lookup", "description": "find a city",
                                             "input_schema": tool.input_schema}]
    llm.chat([Message("user", "weather?"), Message("assistant", "", tool_calls=[call]),
              Message("tool", "rain", tool_call_id="toolu_01A"),
              Message("tool", "wind", tool_call_id="toolu_02B")], tools=[tool])
    turns = server["bodies"][1]["messages"]
    assert [t["role"] for t in turns] == ["user", "assistant", "user"]
    assert turns[1]["content"] == [{"type": "tool_use", "id": "toolu_01A", "name": "lookup",
                                    "input": {"city": "Oslo"}}]
    assert turns[2]["content"] == [{"type": "tool_result", "tool_use_id": "toolu_01A", "content": "rain"},
                                   {"type": "tool_result", "tool_use_id": "toolu_02B", "content": "wind"}]


def test_usage_counts_cache_reads_and_the_meta_says_so():
    from motif_ai.core.providers.anthropic import AnthropicMessages as P
    reply = P().parse_reply(LLM(provider="anthropic", model="m"), json.loads(fixture("anthropic_tools.json")), {})
    assert reply.prompt_tokens == 48 and reply.completion_tokens == 30
    assert reply.meta["cache_read_input_tokens"] == 8 and reply.finish_reason == "tool_calls"


# -- stop reasons -----------------------------------------------------------------------------------

def test_max_tokens_and_refusal_are_incomplete_replies_with_their_reason(server):
    server["answers"] = [(200, JSON, fixture("anthropic_incomplete.json")),
                         (200, JSON, fixture("anthropic_refusal.json"))]
    with pytest.raises(IncompleteReplyError) as cut:
        llm_for(server).chat([Message("user", "story")])
    assert cut.value.reason == "length" and cut.value.partial == text_of("anthropic_incomplete.json")
    with pytest.raises(IncompleteReplyError) as refused:
        llm_for(server).chat([Message("user", "x")])
    assert refused.value.reason == "content_filter"


def test_thinking_blocks_are_counted_not_mixed_into_the_text(server):
    server["answers"] = [(200, JSON, fixture("anthropic_thinking.json"))]
    reply = llm_for(server).chat([Message("user", "2+2?")], thinking={"type": "enabled", "budget_tokens": 1024})
    assert reply.content == "Four." and reply.meta["thinking_blocks"] == 1
    assert server["bodies"][0]["thinking"] == {"type": "enabled", "budget_tokens": 1024}


def test_an_unknown_stop_reason_is_not_taken_for_a_normal_stop(server):
    body = json.loads(fixture("anthropic_text.json"))
    body["stop_reason"] = "pause_turn"
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    with pytest.raises(IncompleteReplyError) as info:
        llm_for(server).chat([Message("user", "x")])
    assert info.value.reason == "pause_turn"


# -- streaming --------------------------------------------------------------------------------------

def test_stream_yields_text_deltas_and_counts_usage(server):
    server["answers"] = [(200, SSE, fixture("anthropic_stream.sse"))]
    assert "".join(llm_for(server).stream_chat([Message("user", "hi")])) == "Hello there!"
    assert server["bodies"][0]["stream"] is True


def test_a_cut_stream_and_an_error_event_both_raise(server):
    server["answers"] = [(200, SSE, fixture("anthropic_stream_incomplete.sse")),
                         (200, SSE, fixture("anthropic_stream_error.sse"))]
    got: List[str] = []
    with pytest.raises(IncompleteReplyError, match="cut the reply short"):
        for chunk in llm_for(server).stream_chat([Message("user", "hi")]):
            got.append(chunk)
    assert "".join(got) == "Once upon"
    with pytest.raises(IncompleteReplyError, match="mid-stream"):
        list(llm_for(server).stream_chat([Message("user", "hi")]))


# -- the shared loop --------------------------------------------------------------------------------

def test_529_overloaded_is_retried_for_anthropic_and_only_for_it(server):
    over = (529, JSON, b'{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}')
    server["answers"] = [over, (200, JSON, fixture("anthropic_text.json"))]
    assert llm_for(server).chat([Message("user", "hi")]).content == text_of("anthropic_text.json")
    assert len(server["bodies"]) == 2
    server["answers"] = [over, (200, JSON, fixture("openai_chat_text.json"))]
    with pytest.raises(Exception, match="529"):
        llm_for(server, provider="openai").chat([Message("user", "hi")])


# -- structured output -----------------------------------------------------------------------------

def test_native_schema_is_a_sanitised_copy_that_the_mode_accepts():
    sent = native_schema(Person.model_json_schema() | {"properties": {
        "name": {"type": "string"}, "age": {"type": "integer", "minimum": 0, "maximum": 150}}})
    assert sent["additionalProperties"] is False
    assert sent["properties"]["age"] == {"type": "integer"}
    assert native_schema({"type": "object", "properties": {"a": {"oneOf": [{"type": "string"}, {"type": "null"}]}}}
                         )["properties"]["a"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    original = Person.model_json_schema()
    native_schema(original)
    assert "additionalProperties" not in original               # the caller's schema is untouched


def test_a_map_or_a_recursive_schema_cannot_be_native():
    assert native_schema(Tally.model_json_schema()) is None
    assert native_schema(Node.model_json_schema()) is None
    assert native_schema({"type": "object"}) is None


def agent_for(server):
    wf = Workflow("w", memory=None)
    AgentNode(wf, "A", role="r", llm=llm_for(server))
    return wf


def test_structured_output_uses_output_config_and_validates_the_reply(server):
    body = json.loads(fixture("anthropic_text.json"))
    body["content"] = [{"type": "text", "text": '{"name": "Ada", "age": 36}'}]
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    reply = agent_for(server).send("A", "who?", schema=Person)
    assert reply.parsed == Person(name="Ada", age=36)
    fmt = server["bodies"][0]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["additionalProperties"] is False
    assert "tools" not in server["bodies"][0]


def test_a_map_schema_falls_back_to_a_forced_tool_and_is_still_validated(server):
    body = json.loads(fixture("anthropic_tools.json"))
    body["content"] = [{"type": "tool_use", "id": "toolu_X", "name": "motif_structured_output",
                        "input": {"counts": {"a": 1, "b": 2}}}]
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    reply = agent_for(server).send("A", "count", schema=Tally)
    assert reply.parsed == Tally(counts={"a": 1, "b": 2})
    sent = server["bodies"][0]
    assert sent["tool_choice"] == {"type": "tool", "name": "motif_structured_output"}
    assert "output_config" not in sent and sent["tools"][0]["input_schema"]["properties"]["counts"]


def test_a_map_schema_with_the_calls_own_tools_adds_the_forced_tool_next_to_them(server):
    tool = ToolSchema("lookup", "x", {"type": "object", "properties": {}})
    from motif_ai.core.providers.base import StructuredRequest, structured_scope
    with structured_scope(StructuredRequest("Tally", Tally.model_json_schema())):
        sent = AnthropicMessages().build_request(llm_for(server), [{"role": "user", "content": "x"}], [tool], {})
    assert [t["name"] for t in sent["tools"]] == ["lookup", "motif_structured_output"]
    assert sent["tool_choice"] == {"type": "any"}                 # one of them: its own while it works, then this


def test_a_wire_format_that_cannot_do_that_still_says_so(server):
    from motif_ai.core.providers import BedrockConverse
    tool = ToolSchema("lookup", "x", {"type": "object", "properties": {}})
    from motif_ai.core.providers.base import StructuredRequest, structured_scope
    with structured_scope(StructuredRequest("Tally", Tally.model_json_schema())):
        with pytest.raises(LLMError, match="cannot be sent to .bedrock."):
            BedrockConverse(region="us-east-1", source=None).build_request(llm_for(server), [{"role": "user", "content": "x"}], [tool], {})

