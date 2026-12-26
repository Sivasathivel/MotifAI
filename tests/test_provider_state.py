"""Provider state, thinking, caching and the wire-format base (M7b-2b, FR-PRV-01/02): what a provider wants
sent back with tool results travels through the tool loop, is recorded, and reaches only a provider that
carries it; pre-send checks; cache option; the memory-state key on Anthropic; a format written from the
public base class alone."""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Dict, Optional

import pytest
from pydantic import BaseModel

from motif_ai import (AgentNode, IncompleteReplyError, MaintenanceConfig, MemoryConfig, Workflow,
                       register_provider)
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message, ToolCallMessage, ToolCallRequest, ToolSchema
from motif_ai.core.nodes import _decode_reply, _encode_reply
from motif_ai.core.providers import Reply, StructuredRequest, structured_scope
from motif_ai.core.providers.anthropic import AnthropicMessages
from motif_ai.core.providers.conversation import Conversation, TextPart, Turn
from motif_ai.core.providers.wireformat import StreamState, WireFormat
from test_providers import JSON, SSE, fixture, server  # noqa: F401  (the local-server fixture)

TOOL = ToolSchema("lookup", "find a city", {"type": "object", "properties": {"city": {"type": "string"}}})


class Person(BaseModel):
    name: str
    age: int


def tool_agent(llm):
    agent = AgentNode(None, "A", role="r", llm=llm, toolset=[{"name": "box"}])

    async def schemas():
        return [TOOL]

    async def invoke(name, arguments):
        return "rain in " + arguments["city"]
    agent.get_tool_schemas, agent.invoke_tool = schemas, invoke
    agent._tool_owner = {"lookup": "box"}
    return agent


# -- the state travels through the tool loop -------------------------------------------------------------

def test_signed_thinking_blocks_go_back_unchanged_and_first_in_the_tool_loop(server):
    server["answers"] = [(200, JSON, fixture("anthropic_thinking_tools.json")),
                         (200, JSON, fixture("anthropic_text.json"))]
    llm = LLM(endpoint=server["url"], model="m", api_key="k", provider="anthropic", retry_base_delay=0.01)
    reply = tool_agent(llm).execute(context="weather in Oslo?", thinking={"type": "adaptive"})
    assert reply.content == "Hello there!"
    first, second = server["bodies"]
    assert first["thinking"] == {"type": "adaptive"}
    recorded = json.loads(fixture("anthropic_thinking_tools.json"))["content"]
    assistant = second["messages"][1]
    assert assistant["role"] == "assistant"
    assert assistant["content"][:2] == recorded[:2]                    # thinking + redacted, byte for byte
    assert [b["type"] for b in assistant["content"]] == ["thinking", "redacted_thinking", "text", "tool_use"]
    assert second["messages"][2]["content"][0] == {"type": "tool_result", "tool_use_id": "toolu_01A",
                                                   "content": "rain in Oslo"}


def test_a_provider_that_does_not_carry_state_never_sees_it(server):
    server["answers"] = [(200, JSON, fixture("openai_chat_text.json"))]
    call = ToolCallRequest("c1", "lookup", {"city": "Oslo"})
    LLM(endpoint=server["url"], model="m").chat([
        Message("user", "q"),
        Message("assistant", "", tool_calls=[call], provider_state=[{"type": "thinking"}]),
        Message("tool", "rain", tool_call_id="c1")])
    assert all("provider_state" not in m for m in server["bodies"][0]["messages"])


def test_the_state_is_recorded_with_the_reply_and_comes_back_on_replay():
    reply = ToolCallMessage("assistant", [ToolCallRequest("c1", "lookup", {})], "x",
                            provider_state=[{"type": "thinking", "signature": "s"}])
    data = _encode_reply(reply)
    assert data["provider_state"] == [{"type": "thinking", "signature": "s"}]
    assert json.loads(json.dumps(data)) == data                          # it is JSON
    assert _decode_reply(data).provider_state == reply.provider_state
    assert "provider_state" not in _encode_reply(ToolCallMessage("assistant", [ToolCallRequest("c", "t", {})], ""))
    assert Message("assistant", "a", provider_state=[1]) == Message("assistant", "a")      # not part of equality


def test_openai_responses_reasoning_items_go_back_before_the_calls_and_outputs(server):
    server["answers"] = [(200, JSON, fixture("openai_responses_reasoning.json")),
                         (200, JSON, fixture("openai_responses_text.json"))]
    llm = LLM(endpoint=server["url"], model="m", provider="openai-responses", retry_base_delay=0.01)
    tool_agent(llm).execute(context="weather in Oslo?")
    items = server["bodies"][1]["input"]
    assert [i.get("type") or i["role"] for i in items][-3:] == ["reasoning", "function_call", "function_call_output"]
    assert items[[i.get("type") for i in items].index("reasoning")]["encrypted_content"] == "gAAAAABo-opaque"
    assert "include" not in server["bodies"][0]                            # the API returns them by default


# -- pre-send checks and the cache option -------------------------------------------------------------------

def build(provider=None, **kw):
    p = provider or AnthropicMessages()
    return p.build_request(LLM(model="m", endpoint="http://x", provider=p), [{"role": "user", "content": "hi"}],
                           kw.pop("tools", None), kw)


def test_enabled_thinking_is_checked_before_it_is_sent():
    assert build(thinking={"type": "enabled", "budget_tokens": 2000}, max_tokens=4000)["thinking"]
    with pytest.raises(LLMError, match="below max_tokens"):
        build(thinking={"type": "enabled", "budget_tokens": 4000}, max_tokens=4000)
    with pytest.raises(LLMError, match="at least 1024"):
        build(thinking={"type": "enabled", "budget_tokens": 500}, max_tokens=4000)
    with pytest.raises(LLMError, match="forced tool_choice"):
        build(thinking={"type": "enabled", "budget_tokens": 2000}, max_tokens=4000, tool_choice={"type": "any"})
    assert build(thinking={"type": "adaptive"}, tool_choice={"type": "any"})["tool_choice"]     # the API decides


def test_thinking_with_the_forced_tool_fallback_is_refused_not_sent():
    class Tally(BaseModel):
        counts: Dict[str, int]
    with structured_scope(StructuredRequest("Tally", Tally.model_json_schema())):
        with pytest.raises(LLMError, match="forced tool_choice"):
            build(thinking={"type": "enabled", "budget_tokens": 2000}, max_tokens=4000)


def test_cache_option_adds_the_top_level_field_only_when_asked():
    assert "cache_control" not in build()
    assert build(AnthropicMessages(cache="auto"))["cache_control"] == {"type": "ephemeral"}
    assert build(AnthropicMessages(cache="auto", cache_ttl="1h"))["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    for bad in ({"cache": "x"}, {"cache_ttl": "2h"}):
        with pytest.raises(ValueError):
            AnthropicMessages(**bad)


# -- the memory state of an agent on Anthropic -----------------------------------------------------------------

def test_the_agent_state_travels_as_json_text_in_native_mode_and_comes_back_as_an_object(server):
    state_text = json.dumps({"topic": "people", "summary": "Ada is 36"})
    body = json.loads(fixture("anthropic_text.json"))
    body["content"] = [{"type": "text", "text": json.dumps({"name": "Ada", "age": 36, "_motif_state": state_text})}]
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    config = dataclasses.replace(MemoryConfig(), durable=False, maintenance=MaintenanceConfig(enabled=False))
    wf = Workflow("w", memory=config)
    AgentNode(wf, "A", role="r", llm=LLM(endpoint=server["url"], model="m", api_key="k", provider="anthropic"))
    reply = wf.send("A", "who?", schema=Person)
    schema = server["bodies"][0]["output_config"]["format"]["schema"]
    assert schema["properties"]["_motif_state"]["type"] == "string" and "tools" not in server["bodies"][0]
    assert reply.parsed == Person(name="Ada", age=36)
    assert "_motif_state" not in reply.content


# -- a format written from the public base class alone -----------------------------------------------------------

class Toy(WireFormat):
    """A made-up API: ``POST /generate`` with ``{"prompt_turns": [...]}`` and ``{"out": ..., "why": ...}``."""
    name = "toy"
    path = "/generate"
    param_map = {"stop": "halt", "temperature": "heat"}
    stop_map = {"done": "stop", "cap": "length"}
    default_max_tokens = 100
    max_tokens_param = "cap_tokens"

    def auth_headers(self, llm):
        return {"X-Toy-Key": llm.api_key or ""}

    def encode_turn(self, turn: Turn):
        text = " ".join(p.text for p in turn.parts if isinstance(p, TextPart))
        return {"who": turn.role, "say": text}

    def encode_tool(self, tool):
        return {"id": tool.name}

    def assemble(self, llm, conversation: Conversation, tools, params):
        return {"model": llm.model, "rules": conversation.system,
                "prompt_turns": [self.encode_turn(t) for t in conversation.turns], **params}

    def decode(self, llm, body, headers) -> Reply:
        return Reply(text=body["out"], finish_reason=self.stop_reason(body["why"]), meta={"provider": self.name})

    def decode_event(self, llm, event: Dict[str, Any], state: StreamState) -> Optional[str]:
        if event.get("end"):
            state.end.reason, state.end.complete, state.done = self.stop_reason(event["end"]), True, True
            return None
        return event.get("piece")


def test_a_format_built_on_the_public_base_class_gets_the_shared_behaviour(server):
    register_provider("toy-test", Toy, replace=True)
    out = json.dumps({"out": "hi from toy", "why": "done"}).encode()
    server["answers"] = [(200, JSON, out), (200, JSON, json.dumps({"out": "cut", "why": "cap"}).encode())]
    llm = LLM(endpoint=server["url"], model="m", api_key="k1", provider="toy-test")
    reply = llm.chat([Message("system", "Be brief."), Message("user", "a"), Message("user", "b")],
                     temperature=0.3, max_output_tokens=50, top_k=5)
    sent = server["bodies"][0]
    assert server["paths"] == ["/generate"] and reply.content == "hi from toy"
    assert sent["rules"] == "Be brief." and sent["prompt_turns"] == [{"who": "user", "say": "a b"}]
    assert sent["heat"] == 0.3 and sent["cap_tokens"] == 50 and sent["top_k"] == 5      # named, mapped, passed through
    with pytest.raises(IncompleteReplyError):                                           # the shared cut handling
        llm.chat([Message("user", "x")])
    assert server["bodies"][1]["cap_tokens"] == 100                                     # the format's default
    stream = b'data: {"piece": "he"}\n\ndata: {"piece": "llo"}\n\ndata: {"end": "done"}\n\n'
    server["answers"] = [(200, SSE, stream)]
    assert "".join(llm.stream_chat([Message("user", "x")])) == "hello"
