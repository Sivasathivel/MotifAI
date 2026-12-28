"""M7b-6c: a stream that carries tool calls (``LLM.stream_events``), the meta of a streamed reply, state kept on
replies, OpenAI strict schemas (opt-in) and the Anthropic forced tool next to the call's own tools."""
from __future__ import annotations

import json
from typing import List

import pytest
from pydantic import BaseModel

from eventstream_util import event
from motif_ai import StreamFinished, TextDelta, ToolCallArgs, ToolCallStart
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, CustomLLM, Message, ReplyText, ToolCallMessage, ToolSchema, _wire
from motif_ai.core.observability import LLMRequestEnd
from motif_ai.core.pool import LLMCandidate, LLMPool
from motif_ai.core.providers import AnthropicMessages, BedrockConverse, Gemini, OpenAIChat
from motif_ai.core.providers.base import StructuredRequest, ToolCallBuilder, structured_scope
from motif_ai.core.providers.structured import strict_form
from test_providers import JSON, SSE, fixture, server  # noqa: F401  (the local-server fixture)

TOOL = ToolSchema("weather", "the weather", {"type": "object", "properties": {"city": {"type": "string"}}})
HI = [Message("user", "weather in Oslo?")]


def sse(*events, named=False) -> bytes:
    out = ""
    for e in events:
        out += (f"event: {e['type']}\n" if named else "") + f"data: {json.dumps(e)}\n\n"
    return out.encode()


def run(llm, **kw):
    """The events of a stream, and the reply that ended it."""
    events = list(llm.stream_events(HI, tools=[TOOL], **kw))
    assert isinstance(events[-1], StreamFinished)
    return events[:-1], events[-1].message


def checks(events, message, text="Let me look. "):
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == text
    assert [(e.index, e.tool_name) for e in events if isinstance(e, ToolCallStart)] == [(0, "weather"), (1, "weather")]
    assert isinstance(message, ToolCallMessage) and message.content == text
    assert [(c.tool_name, c.arguments) for c in message.tool_calls] == [
        ("weather", {"city": "Oslo"}), ("weather", {"city": "Bergen"})]
    assert len({c.tool_call_id for c in message.tool_calls}) == 2


# -- the builder ------------------------------------------------------------------------------------------

def test_the_builder_joins_pieces_in_the_order_the_calls_began():
    b = ToolCallBuilder()
    b.start("x", "id1", "a")
    b.start("y", "id2", "b")
    b.add("y", '{"k": ')
    b.add("x", "{}")
    b.add("y", "1}")
    b.whole("id3", "c", {"z": 1})
    assert [type(e).__name__ for e in b.drain()] == ["ToolCallStart", "ToolCallStart", "ToolCallArgs", "ToolCallArgs",
                                                    "ToolCallArgs", "ToolCallStart", "ToolCallArgs"]
    assert not b.pending and len(b) == 3
    assert [(c.tool_call_id, c.tool_name, c.arguments) for c in b.calls()] == [
        ("id1", "a", {}), ("id2", "b", {"k": 1}), ("id3", "c", {"z": 1})]


def test_arguments_that_are_not_json_are_an_error_naming_the_call():
    b = ToolCallBuilder()
    b.start(0, "i", "weather")
    b.add(0, '{"city": "Os')
    with pytest.raises(LLMError, match="tool call 'weather' did not arrive as JSON"):
        b.calls()
    b = ToolCallBuilder()
    b.start(0, "i", "w")
    b.add(0, "[1]")
    with pytest.raises(LLMError, match="not a JSON object"):
        b.calls()


# -- each provider ------------------------------------------------------------------------------------------

def chat_chunk(**delta):
    return {"id": "chatcmpl-1", "model": "gpt-x", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


def test_openai_chat_streams_calls_in_pieces(server):
    def call(index, **fn):
        return {"index": index, **({"id": f"call_{index}", "type": "function"} if "name" in fn else {}), "function": fn}
    server["answers"] = [(200, SSE, sse(
        chat_chunk(content="Let me look. "),
        chat_chunk(tool_calls=[call(0, name="weather", arguments="")]),
        chat_chunk(tool_calls=[call(0, arguments='{"city": ')]),
        chat_chunk(tool_calls=[call(0, arguments='"Oslo"}'), call(1, name="weather", arguments='{"city":')]),
        chat_chunk(tool_calls=[call(1, arguments=' "Bergen"}')]),
        {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
         "usage": {"prompt_tokens": 7, "completion_tokens": 4}}) + b"data: [DONE]\n\n")]
    events, message = run(LLM(endpoint=server["url"], model="m", provider=OpenAIChat(), api_key="k"))
    checks(events, message)
    assert [e.fragment for e in events if isinstance(e, ToolCallArgs) and e.index == 0] == ['{"city": ', '"Oslo"}']
    assert server["bodies"][0]["tools"][0]["function"]["name"] == "weather" and server["bodies"][0]["stream"]
    assert message.meta["provider"] == "openai" and message.meta["id"] == "chatcmpl-1" and message.meta["model"] == "gpt-x"


def test_openai_responses_streams_calls_and_keeps_the_reasoning_items(server):
    final = {"id": "resp_1", "model": "gpt-x", "status": "completed", "usage": {"input_tokens": 3, "output_tokens": 2},
             "output": [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "abc"},
                        {"type": "message", "content": [{"type": "output_text", "text": "Let me look. "}]},
                        {"type": "function_call", "call_id": "c0", "name": "weather", "arguments": '{"city": "Oslo"}'},
                        {"type": "function_call", "call_id": "c1", "name": "weather",
                         "arguments": '{"city": "Bergen"}'}]}
    server["answers"] = [(200, SSE, sse(
        {"type": "response.output_text.delta", "delta": "Let me look. "},
        {"type": "response.output_item.added", "output_index": 2,
         "item": {"type": "function_call", "call_id": "c0", "name": "weather", "arguments": ""}},
        {"type": "response.function_call_arguments.delta", "output_index": 2, "delta": '{"city": "Oslo"}'},
        {"type": "response.output_item.added", "output_index": 3,
         "item": {"type": "function_call", "call_id": "c1", "name": "weather", "arguments": ""}},
        {"type": "response.function_call_arguments.delta", "output_index": 3, "delta": '{"city": "Bergen"}'},
        {"type": "response.completed", "response": final}, named=True))]
    llm = LLM(endpoint=server["url"], model="m", provider="openai-responses", api_key="k")
    events, message = run(llm)
    checks(events, message)
    assert message.provider_state == [final["output"][0]] and message.meta["id"] == "resp_1"


def test_anthropic_streams_calls_and_keeps_signed_thinking(server):
    server["answers"] = [(200, SSE, sse(
        {"type": "message_start", "message": {"model": "claude-x", "id": "msg_1", "usage": {"input_tokens": 9}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "m"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Let me look. "}},
        {"type": "content_block_start", "index": 2,
         "content_block": {"type": "tool_use", "id": "tu0", "name": "weather", "input": {}}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"city": "Oslo"}'}},
        {"type": "content_block_start", "index": 3,
         "content_block": {"type": "tool_use", "id": "tu1", "name": "weather", "input": {}}},
        {"type": "content_block_delta", "index": 3, "delta": {"type": "input_json_delta", "partial_json": '{"city": "Bergen"}'}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"}, named=True))]
    llm = LLM(endpoint=server["url"], model="m", provider=AnthropicMessages(), api_key="k")
    events, message = run(llm)
    checks(events, message)
    assert message.provider_state == [{"type": "thinking", "thinking": "hmm", "signature": "SIG"}]
    assert message.meta["model"] == "claude-x" and message.meta["id"] == "msg_1" and message.meta["thinking_blocks"] == 1


def test_gemini_streams_calls_that_arrive_whole_and_keeps_signed_parts(server):
    def chunk(*parts, finish=None):
        c = {"content": {"role": "model", "parts": list(parts)}}
        if finish:
            c["finishReason"] = finish
        return {"candidates": [c], "modelVersion": "gemini-x"}
    server["answers"] = [(200, SSE, sse(
        chunk({"text": "Let me look. "}),
        chunk({"functionCall": {"name": "weather", "args": {"city": "Oslo"}}, "thoughtSignature": "S1"}),
        chunk({"functionCall": {"name": "weather", "args": {"city": "Bergen"}}}, finish="STOP")))]
    llm = LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k")
    events, message = run(llm)
    checks(events, message)
    assert message.tool_calls[0].tool_call_id.startswith("motif-call-0-")
    assert len(message.provider_state) == 3 and message.provider_state[1]["thoughtSignature"] == "S1"
    assert message.meta["model"] == "gemini-x"


def test_bedrock_streams_calls_and_keeps_reasoning_blocks(server):
    body = b"".join([
        event("messageStart", {"role": "assistant"}),
        event("contentBlockDelta", {"contentBlockIndex": 0,
                                    "delta": {"reasoningContent": {"text": "hm"}}}),
        event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "m"}}}),
        event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "SIG"}}}),
        event("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "Let me look. "}}),
        event("contentBlockStart", {"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "t0", "name": "weather"}}}),
        event("contentBlockDelta", {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '{"city": "Oslo"}'}}}),
        event("contentBlockStart", {"contentBlockIndex": 3, "start": {"toolUse": {"toolUseId": "t1", "name": "weather"}}}),
        event("contentBlockDelta", {"contentBlockIndex": 3, "delta": {"toolUse": {"input": '{"city": "Bergen"}'}}}),
        event("messageStop", {"stopReason": "tool_use"}),
        event("metadata", {"usage": {"inputTokens": 5, "outputTokens": 3, "totalTokens": 8}})])
    server["answers"] = [(200, {"Content-Type": "application/vnd.amazon.eventstream"}, body)]
    from motif_ai.core.providers import AwsCredentials
    from motif_ai.core.providers.credentials import CredentialSource

    class Keys(CredentialSource):
        def fetch(self):
            return AwsCredentials("AK", "SK", None), None
    llm = LLM(endpoint=server["url"], model="m", provider=BedrockConverse(region="us-east-1", source=Keys()))
    events, message = run(llm)
    checks(events, message)
    assert message.provider_state == [{"reasoningContent": {"reasoningText": {"text": "hmm", "signature": "SIG"}}}]


def test_a_stream_without_tool_calls_ends_in_a_plain_message_with_its_meta(server):
    server["answers"] = [(200, SSE, fixture("openai_chat_stream.sse"))]
    events, message = run(LLM(endpoint=server["url"], model="m", api_key="k"))
    assert all(isinstance(e, TextDelta) for e in events) and isinstance(message, Message)
    assert message.content == "".join(e.text for e in events) and message.content
    assert message.meta["provider"] == "openai" and message.tool_calls is None


# -- meta in observability, and what stays as it was ------------------------------------------------------------

def test_the_meta_of_a_streamed_reply_is_in_the_request_end_event(server):
    class Hook:
        def __init__(self):
            self.ends = []

        def on_event(self, event):
            if isinstance(event, LLMRequestEnd):
                self.ends.append(event)
    hook = Hook()
    server["answers"] = [(200, SSE, fixture("openai_chat_stream.sse"))]
    "".join(LLM(endpoint=server["url"], model="m", api_key="k", observability=hook).stream_chat(HI))
    assert hook.ends[0].stream and hook.ends[0].meta["provider"] == "openai"


def test_stream_chat_is_text_only_even_when_the_model_calls_a_tool(server):
    server["answers"] = [(200, SSE, sse(
        chat_chunk(content="a"),
        chat_chunk(tool_calls=[{"index": 0, "id": "c", "function": {"name": "w", "arguments": "{}"}}]),
        {"id": "x", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}) + b"data: [DONE]\n\n")]
    assert list(LLM(endpoint=server["url"], model="m", api_key="k").stream_chat(HI)) == ["a"]


def test_without_an_endpoint_or_a_stream_the_reply_comes_whole():
    custom = CustomLLM(lambda prompt, **kw: "hello")
    events = list(custom.stream_events(HI))
    assert events[0] == TextDelta("hello") and events[-1].message.content == "hello"
    pool = LLMPool([LLMCandidate(custom, name="c", cost_per_1k_tokens=1.0)])
    assert list(pool.stream_events(HI))[-1].message.content == "hello"


# -- state of a plain reply -------------------------------------------------------------------------------------------

def test_the_state_of_a_plain_reply_is_kept_on_it_but_only_sent_back_inside_a_tool_loop(server):
    body = json.loads(fixture("anthropic_thinking.json"))
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    reply = LLM(endpoint=server["url"], model="m", provider=AnthropicMessages(), api_key="k").chat(HI)
    assert reply.provider_state and reply.provider_state[0]["type"] in ("thinking", "redacted_thinking")
    assert "provider_state" not in _wire(reply, keep_state=True)               # plain: not sent across turns
    asked = Message("assistant", "", tool_calls=[object()], provider_state=reply.provider_state)
    asked.tool_calls = [type("C", (), {"tool_call_id": "i", "tool_name": "n", "arguments": {}})()]
    assert _wire(asked, keep_state=True)["provider_state"] == reply.provider_state
    assert ReplyText("x", provider_state=[1]).provider_state == [1]


# -- strict schemas (opt-in) -------------------------------------------------------------------------------------------

class Address(BaseModel):
    city: str
    zip: str


class Person(BaseModel):
    name: str
    home: Address
    tags: List[str]


class Loose(BaseModel):
    name: str
    nick: str = "x"


def format_sent(llm, schema, with_state=False):
    with structured_scope(StructuredRequest("Person", schema.model_json_schema(), with_state)):
        return llm.provider.build_request(llm, [{"role": "user", "content": "x"}], None, {})


def test_the_request_is_unchanged_unless_strict_is_asked_for():
    llm = LLM(endpoint="http://x", model="m")
    fmt = format_sent(llm, Person)["response_format"]["json_schema"]
    assert fmt["strict"] is False and fmt["schema"] == Person.model_json_schema()


def test_strict_closes_every_object_and_requires_every_property():
    llm = LLM(endpoint="http://x", model="m", strict_schema=True)
    fmt = format_sent(llm, Person)["response_format"]["json_schema"]
    schema = fmt["schema"]
    assert fmt["strict"] is True and schema["additionalProperties"] is False
    assert schema["required"] == ["name", "home", "tags"]
    assert schema["$defs"]["Address"]["additionalProperties"] is False and schema["$defs"]["Address"]["required"] == ["city", "zip"]
    responses = LLM(endpoint="http://x", model="m", provider="openai-responses", strict_schema=True)
    with structured_scope(StructuredRequest("Person", Person.model_json_schema())):
        sent = responses.provider.build_request(responses, [{"role": "user", "content": "x"}], None, {})
    assert sent["text"]["format"]["strict"] is True and sent["text"]["format"]["schema"]["required"] == ["name", "home", "tags"]


def test_an_optional_property_is_an_error_that_says_what_to_do():
    with pytest.raises(LLMError, match=r"'nick' is optional: make it required"):
        format_sent(LLM(endpoint="http://x", model="m", strict_schema=True), Loose)
    with pytest.raises(LLMError, match="open object"):
        strict_form({"type": "object", "properties": {"m": {"type": "object", "additionalProperties": {"type": "integer"}}},
                     "required": ["m"]})


def test_strict_with_memory_asks_for_the_state_as_text_and_reads_it_back(server):
    llm = LLM(endpoint=server["url"], model="m", strict_schema=True, api_key="k")
    from motif_ai.core.providers.structured import compile_schema
    want = compile_schema(Address).request(True)             # as the agent asks: the state property added
    with structured_scope(want):
        schema = llm.provider.build_request(llm, [{"role": "user", "content": "x"}], None, {})[
            "response_format"]["json_schema"]["schema"]
    assert schema["properties"]["_motif_state"]["type"] == "string" and "_motif_state" in schema["required"]
    reply = json.dumps({"city": "Oslo", "zip": "0150", "_motif_state": '{"k": 1}'})
    body = {"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]}
    with structured_scope(want):
        got = llm.provider.parse_reply(llm, body, {})
    assert json.loads(got.text)["_motif_state"] == {"k": 1}


# -- the forced tool next to the call's own tools (Anthropic) ---------------------------------------------------------

def test_with_the_forced_tool_beside_own_tools_a_call_of_its_own_stays_a_tool_call_and_the_answer_a_stop():
    provider = AnthropicMessages()
    llm = LLM(endpoint="http://x", model="m", provider=provider)

    def reply(*blocks, stop="tool_use"):
        body = {"content": list(blocks), "stop_reason": stop, "usage": {"input_tokens": 1, "output_tokens": 1}}
        with structured_scope(StructuredRequest("Tally", {"type": "object", "properties": {}})):
            return provider.parse_reply(llm, body, {})
    own = {"type": "tool_use", "id": "t1", "name": "weather", "input": {"city": "Oslo"}}
    forced = {"type": "tool_use", "id": "t2", "name": "motif_structured_output", "input": {"a": 1}}
    working = reply(own)
    assert working.finish_reason == "tool_calls" and working.tool_calls[0].tool_name == "weather"
    done = reply(forced)
    assert done.finish_reason == "stop" and json.loads(done.text) == {"a": 1} and not done.tool_calls
    both = reply(own, forced)                                   # asked for a tool and answered at once: the tool first
    assert both.finish_reason == "tool_calls" and [c.tool_name for c in both.tool_calls] == ["weather"]
