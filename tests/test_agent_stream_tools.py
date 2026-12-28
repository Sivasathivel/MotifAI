"""M6c-2: an agent with tools streams (text as written, tools between the steps), hosts provider-run tools,
carries Anthropic's server-tool blocks through a client-tool loop, and continues a paused turn."""
from __future__ import annotations

import asyncio
import json

import pytest

from motif_ai import AgentNode, MaintenanceConfig, MemoryConfig, Workflow
from motif_ai.core.exceptions import IncompleteReplyError, LLMError
from motif_ai.core.llm import LLM, Message, StreamFinished, ToolCallMessage, ToolCallRequest, ToolSchema
from motif_ai.core.providers import AnthropicMessages, BedrockConverse
from motif_ai.core.providers.anthropic import TURN_BLOCKS
from motif_ai.core.providers.base import TextDelta
from test_providers import JSON, SSE, server  # noqa: F401  (the local-server fixture)

HI = [Message("user", "what is new in Oslo?")]
OWN = ToolSchema("weather", "the weather", {"type": "object", "properties": {"city": {"type": "string"}}})


def sse(*events) -> bytes:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()


def anthropic(server, **kw):
    return LLM(endpoint=server["url"], model="claude-x", provider="anthropic", api_key="k", **kw)


SEARCH_TURN = [
    {"type": "text", "text": "Let me look."},
    {"type": "server_tool_use", "id": "srv1", "name": "web_search", "input": {"query": "oslo news"}},
    {"type": "web_search_tool_result", "tool_use_id": "srv1",
     "content": [{"type": "web_search_result", "url": "https://a.example", "title": "A", "encrypted_content": "XYZ"}]},
    {"type": "text", "text": "Found it.", "citations": [{"type": "web_search_result_location", "url": "https://a.example",
                                                        "title": "A", "cited_text": "news", "encrypted_index": "I"}]},
    {"type": "tool_use", "id": "tu1", "name": "weather", "input": {"city": "Oslo"}},
]


# -- Anthropic: the blocks of a turn with a provider-run tool go back as they came ---------------------------------

def test_server_blocks_are_kept_whole_and_sent_back_in_order(server):
    body = {"id": "m", "type": "message", "role": "assistant", "model": "claude-x", "stop_reason": "tool_use",
            "content": SEARCH_TURN, "usage": {"input_tokens": 5, "output_tokens": 7}}
    server["answers"] = [(200, JSON, json.dumps(body).encode()),
                         (200, JSON, json.dumps({"id": "m2", "type": "message", "role": "assistant", "model": "claude-x",
                                                 "stop_reason": "end_turn", "content": [{"type": "text", "text": "Sunny."}],
                                                 "usage": {}}).encode())]
    llm = anthropic(server)
    first = llm.chat(HI, tools=[ToolSchema.hosted("web_search"), OWN])
    assert isinstance(first, ToolCallMessage) and first.tool_calls[0].tool_name == "weather"
    assert first.provider_state == [{"type": TURN_BLOCKS, "blocks": SEARCH_TURN}]
    assert first.meta["citations"][0]["url"] == "https://a.example" and first.meta["hosted_tool_uses"] == 1
    asked = Message(role="assistant", content=first.content, tool_calls=first.tool_calls, provider_state=first.provider_state)
    llm.chat(HI + [asked, Message(role="tool", content="sunny", tool_call_id="tu1")], tools=[ToolSchema.hosted("web_search"), OWN])
    sent = server["bodies"][1]["messages"]
    assert sent[1] == {"role": "assistant", "content": SEARCH_TURN}               # verbatim, in order, nothing twice
    assert sent[2]["content"][0] == {"type": "tool_result", "tool_use_id": "tu1", "content": "sunny"}


def test_a_stream_puts_the_same_blocks_together(server):
    events = [
        {"type": "message_start", "message": {"id": "m", "model": "claude-x", "usage": {"input_tokens": 3}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me "}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "look."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "server_tool_use", "id": "srv1", "name": "web_search", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"query": '}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '"oslo news"}'}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": SEARCH_TURN[2]},
        {"type": "content_block_stop", "index": 2},
        {"type": "content_block_start", "index": 3, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 3, "delta": {"type": "text_delta", "text": "Found it."}},
        {"type": "content_block_delta", "index": 3, "delta": {"type": "citations_delta", "citation": SEARCH_TURN[3]["citations"][0]}},
        {"type": "content_block_stop", "index": 3},
        {"type": "content_block_start", "index": 4, "content_block": {"type": "tool_use", "id": "tu1", "name": "weather", "input": {}}},
        {"type": "content_block_delta", "index": 4, "delta": {"type": "input_json_delta", "partial_json": '{"city": "Oslo"}'}},
        {"type": "content_block_stop", "index": 4},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}},
        {"type": "message_stop"}]
    server["answers"] = [(200, SSE, sse(*events))]
    seen = list(anthropic(server).stream_events(HI, tools=[ToolSchema.hosted("web_search"), OWN]))
    assert "".join(e.text for e in seen if isinstance(e, TextDelta)) == "Let me look.Found it."
    final = seen[-1]
    assert isinstance(final, StreamFinished) and final.message.tool_calls[0].arguments == {"city": "Oslo"}
    assert final.message.provider_state == [{"type": TURN_BLOCKS, "blocks": SEARCH_TURN}]


def test_a_turn_without_server_blocks_is_unchanged(server):
    body = {"id": "m", "type": "message", "role": "assistant", "model": "claude-x", "stop_reason": "tool_use",
            "content": [{"type": "text", "text": "x"}, {"type": "tool_use", "id": "t", "name": "weather", "input": {}}], "usage": {}}
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    reply = anthropic(server).chat(HI, tools=[OWN])
    assert not reply.provider_state


def test_pause_turn_raises_with_the_state_to_carry_on(server):
    body = {"id": "m", "type": "message", "role": "assistant", "model": "claude-x", "stop_reason": "pause_turn",
            "content": SEARCH_TURN[:3], "usage": {}}
    server["answers"] = [(200, JSON, json.dumps(body).encode())]
    with pytest.raises(IncompleteReplyError) as err:
        anthropic(server).chat(HI, tools=[ToolSchema.hosted("web_search")])
    assert err.value.reason == "pause_turn" and err.value.state == [{"type": TURN_BLOCKS, "blocks": SEARCH_TURN[:3]}]


def test_hosted_kinds_and_the_beta_header(server):
    ok = (200, JSON, json.dumps({"id": "m", "type": "message", "role": "assistant", "model": "c", "stop_reason": "end_turn",
                                 "content": [{"type": "text", "text": "ok"}], "usage": {}}).encode())
    server["answers"] = [ok, ok, ok, ok]
    llm = anthropic(server)
    llm.chat(HI, tools=[ToolSchema.hosted("web_search")])
    llm.chat(HI, tools=[ToolSchema.hosted("web_fetch", max_uses=2), ToolSchema.hosted("code_execution")])
    llm.chat(HI, tools=[ToolSchema.hosted("web_fetch", type="web_fetch_20990101")])
    anthropic(server, headers={"anthropic-beta": "mine"}).chat(HI, tools=[ToolSchema.hosted("web_fetch")])
    assert "anthropic-beta" not in {k.lower() for k in server["headers"][0]}
    sent = [h.get("anthropic-beta") for h in server["headers"]]
    assert sent[1] == "web-fetch-2025-09-10,code-execution-2025-05-22" and sent[3] == "mine"
    assert server["bodies"][1]["tools"] == [{"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 2},
                                            {"type": "code_execution_20250522", "name": "code_execution"}]
    assert server["bodies"][2]["tools"][0]["type"] == "web_fetch_20990101"


# -- other providers: the kinds added --------------------------------------------------------------------------

def test_image_generation_and_nova_grounding_kinds(server):
    resp = LLM(endpoint=server["url"], model="m", provider="openai-responses", api_key="k")
    assert resp.provider.encode_hosted(ToolSchema.hosted("image_generation", size="1024x1024")) == {
        "type": "image_generation", "size": "1024x1024"}
    bedrock = BedrockConverse(region="us-east-1")
    assert bedrock.encode_hosted(ToolSchema.hosted("nova_grounding")) == {"systemTool": {"name": "nova_grounding"}}
    body = {"output": {"message": {"role": "assistant", "content": [
        {"citationsContent": {"content": [{"text": "Oslo is cold."}],
                              "citations": [{"location": {"web": {"url": "https://n.example/x", "domain": "n.example"}}}]}}]}},
            "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 2}}
    reply = bedrock.decode(LLM(endpoint="http://x", model="m", provider=bedrock), body, {})
    assert reply.text == "Oslo is cold." and reply.meta["citations"][0]["url"] == "https://n.example/x"


# -- AgentNode: hosted_tools -------------------------------------------------------------------------------------

def test_hosted_tools_are_checked_when_the_agent_is_built(server):
    llm = anthropic(server)
    agent = AgentNode(None, "A", role="r", llm=llm,
                      hosted_tools=["web_search", {"kind": "web_fetch", "max_uses": 2}, ToolSchema.hosted("code_execution")])
    assert [t.hosted_kind for t in agent.hosted_tools] == ["web_search", "web_fetch", "code_execution"]
    with pytest.raises(LLMError, match="has no hosted tool 'google_search'"):
        AgentNode(None, "B", role="r", llm=llm, hosted_tools=["google_search"])
    with pytest.raises(ValueError, match="hosted tool is"):
        AgentNode(None, "C", role="r", llm=llm, hosted_tools=[OWN])


def test_an_agent_sends_its_hosted_tools_and_a_hosted_only_agent_streams(server):
    answer = {"id": "m", "type": "message", "role": "assistant", "model": "c", "stop_reason": "end_turn",
              "content": [{"type": "server_tool_use", "id": "s", "name": "web_search", "input": {"query": "q"}},
                          {"type": "web_search_tool_result", "tool_use_id": "s", "content": []},
                          {"type": "text", "text": "Oslo is cold."}], "usage": {}}
    server["answers"] = [(200, JSON, json.dumps(answer).encode())]
    wf = Workflow("w", memory=None)
    AgentNode(wf, "A", role="r", llm=anthropic(server), hosted_tools=["web_search"])
    reply = wf.send("A", "news?")
    assert reply.content == "Oslo is cold." and server["bodies"][0]["tools"][0]["name"] == "web_search"
    final = {"type": "message_start", "message": {"id": "m", "model": "c", "usage": {}}}
    server["answers"] = [(200, SSE, sse(
        final, {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Cold."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}, {"type": "message_stop"}))]
    assert "".join(wf.stream("A", "again?")) == "Cold."
    assert server["bodies"][1]["tools"][0]["name"] == "web_search" and server["bodies"][1]["stream"] is True


def test_an_agent_continues_a_paused_turn_up_to_three_times(server):
    paused = (200, JSON, json.dumps({"id": "m", "type": "message", "role": "assistant", "model": "c", "stop_reason": "pause_turn",
                                     "content": SEARCH_TURN[:3], "usage": {}}).encode())
    done = (200, JSON, json.dumps({"id": "m", "type": "message", "role": "assistant", "model": "c", "stop_reason": "end_turn",
                                   "content": [{"type": "text", "text": "Finished."}], "usage": {}}).encode())
    server["answers"] = [paused, paused, done]
    wf = Workflow("w", memory=None)
    AgentNode(wf, "A", role="r", llm=anthropic(server), hosted_tools=["web_search"])
    assert wf.send("A", "go").content == "Finished."
    third = server["bodies"][2]["messages"]
    assert len(third) == 2 and third[-1] == {"role": "assistant", "content": SEARCH_TURN[:3] * 2}   # one turn, both parts, in order
    assert server["bodies"][1]["messages"][-1] == {"role": "assistant", "content": SEARCH_TURN[:3]}
    server["answers"] = [paused] * 4
    with pytest.raises(IncompleteReplyError, match="paused the turn 4 times"):
        wf.send("A", "again")


# -- AgentNode: streaming with tools ---------------------------------------------------------------------------

class Model:
    """A model that streams: ``script`` is a list of ``(text pieces, tool call or None)``."""
    supports_streaming = True

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def stream_events(self, messages, tools=None, **kw):
        self.calls.append([m.role for m in messages])
        pieces, call = self.script.pop(0)
        for p in pieces:
            yield TextDelta(p)
        text = "".join(pieces)
        if call:
            yield StreamFinished(ToolCallMessage(role="assistant", content=text, tool_calls=[
                ToolCallRequest(tool_call_id="c1", tool_name=call[0], arguments=call[1])]))
        else:
            yield StreamFinished(Message(role="assistant", content=text))


def tool_agent(wf, model, **kw):
    ran = []
    agent = AgentNode(wf, "A", role="r", llm=model, toolset=[{"name": "bank", "effects": ["pay"]}], **kw)

    async def schemas():
        agent._tool_owner = {"lookup": "bank", "pay": "bank"}
        return []

    async def call(name, arguments):
        ran.append((name, arguments))
        return "balance 10"
    agent.get_tool_schemas, agent._invoke_tool = schemas, call
    return agent, ran


def test_text_streams_between_tool_steps_and_only_the_last_step_is_the_reply():
    model = Model([(["Let me ", "check."], ("lookup", {"q": 1})), (["You have ", "10."], None)])
    wf = Workflow("w", memory=None)
    agent, ran = tool_agent(wf, model)
    pieces = list(wf.stream("A", "balance?"))
    assert pieces == ["Let me ", "check.", "\n\n", "You have ", "10."]
    assert ran == [("lookup", {"q": 1})] and model.calls == [["system", "user"], ["system", "user", "assistant", "tool"]]
    kept = wf._get_agent_state("A").history
    assert [m.content for m in kept if m.role == "assistant"] == ["You have 10."]          # not the chatter


def test_the_same_with_memory_and_through_the_async_stream():
    model = Model([(["Checking."], ("lookup", {"q": 1})), (["10 left."], None)])
    wf = Workflow("w", memory=MemoryConfig(require_vectors=False, maintenance=MaintenanceConfig(enabled=False)))
    agent, ran = tool_agent(wf, model)

    async def go():
        return [p async for p in wf.stream_async("A", "balance?")]
    pieces = asyncio.run(go())
    assert "".join(pieces) == "Checking.\n\n10 left." and ran == [("lookup", {"q": 1})]
    wf.close_sync()
    store = wf._get_agent_state("A").memory
    stored = [m for m in store.recent[-1]] if store.recent else []
    assert stored[-1].content == "10 left."
    # an effect tool is not run twice for the same request: the journal answers a repeat
    model2 = Model([(["Paying."], ("pay", {"amount": 5})), (["Paid."], None)])
    wf2 = Workflow("w2", memory=MemoryConfig(require_vectors=False, maintenance=MaintenanceConfig(enabled=False)))
    agent2, ran2 = tool_agent(wf2, model2)
    assert "".join(wf2.stream("A", "pay")) == "Paying.\n\nPaid." and ran2 == [("pay", {"amount": 5})]
    wf2.close_sync()


def test_a_model_that_streams_but_has_no_event_stream_still_works():
    class Plain:
        supports_streaming = True

        def __init__(self):
            self.n = 0

        def chat(self, messages, tools=None, **kw):
            self.n += 1
            if self.n == 1:
                return ToolCallMessage(role="assistant", content="", tool_calls=[
                    ToolCallRequest(tool_call_id="c", tool_name="lookup", arguments={})])
            return Message(role="assistant", content="done")
    wf = Workflow("w", memory=None)
    agent, ran = tool_agent(wf, Plain())
    assert "".join(wf.stream("A", "x")) == "done" and len(ran) == 1


def test_the_tool_loop_budget_ends_a_stream():
    model = Model([([], ("lookup", {}))] * 10)
    wf = Workflow("w", memory=None)
    agent, ran = tool_agent(wf, model)
    assert "".join(wf.stream("A", "x")).endswith("[Tool-use loop budget exhausted]") and len(ran) == 10


def test_a_paused_streamed_turn_goes_on():
    class Pausing(Model):
        def stream_events(self, messages, tools=None, **kw):
            self.calls.append([m.role for m in messages])
            if len(self.calls) == 1:
                yield TextDelta("Searching. ")
                raise IncompleteReplyError("cut", reason="pause_turn", state=[{"type": TURN_BLOCKS, "blocks": []}])
            yield TextDelta("Result.")
            yield StreamFinished(Message(role="assistant", content="Result."))
    wf = Workflow("w", memory=None)
    agent = AgentNode(wf, "A", role="r", llm=Pausing([]), hosted_tools=[])
    agent.hosted_tools = [ToolSchema.hosted("web_search")]                    # (a stand-in model has no provider to check)
    assert "".join(wf.stream("A", "go")).endswith("Result.")
    assert agent.llm.calls[1][-1] == "assistant"                              # the paused turn went back


# -- under the runtime: approval and resume of a streamed turn ---------------------------------------------------
STREAM_APP = '''
import os
from motif_ai import AgentNode, Workflow
from motif_ai.core.llm import Message, StreamFinished, ToolCallMessage, ToolCallRequest
from motif_ai.core.providers.base import TextDelta

LOG = os.environ["LOG"]
def log(what):
    with open(LOG, "a") as f:
        f.write(what + "\\n")

class Model:
    supports_streaming = True
    def stream_events(self, messages, tools=None, **kw):
        if messages[-1].role == "tool":
            log("model final")
            text = "tool said: " + messages[-1].content
            for piece in (text[:5], text[5:]):
                yield TextDelta(piece)
            yield StreamFinished(Message(role="assistant", content=text))
            return
        log("model ask")
        yield TextDelta("Refunding. ")
        yield StreamFinished(ToolCallMessage(role="assistant", content="Refunding. ", tool_calls=[ToolCallRequest(
            tool_call_id="c1", tool_name="refund", arguments={"amount": 500})]))

wf = Workflow("ts", memory=None)
agent = AgentNode(wf, "A", role="r", llm=Model(), toolset=[{"name": "bank", "approval": ["refund"], "effects": ["refund"]}])

async def schemas():
    agent._tool_owner = {"refund": "bank"}
    return []
async def call(name, arguments):
    log("tool %s" % arguments["amount"])
    return "refunded %s" % arguments["amount"]
agent.get_tool_schemas, agent._invoke_tool = schemas, call

print("DONE", "".join(wf.stream("A", "go")), flush=True)
'''


def test_a_streamed_tool_turn_waits_for_approval_and_a_resume_repeats_no_model_call(tmp_path):
    import os
    from test_hitl import log_of, runs
    from test_replay import motif
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"), LOG=str(tmp_path / "log.txt"))
    script = tmp_path / "app.py"
    script.write_text(STREAM_APP)
    first = motif(tmp_path, env, "run", str(script))
    assert first.returncode == 7, first.stderr
    run = runs(tmp_path)[-1]["run_id"]
    listed = json.loads(motif(tmp_path, env, "interrupts", run, "--json").stdout)["interrupts"]
    assert len(listed) == 1 and listed[0]["payload"]["tool"] == "refund"
    assert log_of(env) == ["model ask"]                                # the tool has not run
    done = motif(tmp_path, env, "resume", run, "--input", listed[0]["key"] + "=true")
    assert done.returncode == 0, done.stderr
    assert "tool said: refunded 500" in done.stdout
    assert log_of(env) == ["model ask", "tool 500", "model final"]     # the model call was answered from the record
