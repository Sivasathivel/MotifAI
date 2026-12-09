"""Events of one call are linked, carry tokens, and reach OTLP as one trace."""
import asyncio
import json
import time

import pytest

from motif_ai import AgentNode, MemoryConfig, Workflow
from motif_ai.core.llm import LLM
from motif_ai.core.observability import (
    AgentCallEnd, AgentCallStart, AgentStateStored, LLMRequestEnd, LLMRequestStart, OTLPHook,
    ToolCallEnd, ToolCallStart)

STATE = '\n<motif_state>{"summary": "s"}</motif_state>'


class Recorder:
    def __init__(self):
        self.events = []

    def on_event(self, event):
        self.events.append(event)

    def of(self, kind):
        return [e for e in self.events if isinstance(e, kind)]


def reply(text, usage=True):
    body = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
    if usage:
        body["usage"] = {"prompt_tokens": 12, "completion_tokens": 5}
    return body


class Server:
    """A fake chat-completions endpoint, streaming or not."""

    def __init__(self, monkeypatch, text="hello there"):
        self.payloads, self.text = [], text
        monkeypatch.setattr("motif_ai.core.llm.requests.Session.post", self.post)

    def post(self, url, json=None, **kwargs):
        self.payloads.append(json)
        server = self

        class Response:
            ok, status_code = True, 200

            def json(self):
                return reply(server.text)

            def iter_lines(self):
                time.sleep(0.05)
                yield b"data: " + _json({"choices": [{"delta": {"content": server.text}}]})
                yield b"data: " + _json({"choices": [{"delta": {}, "finish_reason": "stop"}]})
                if json.get("stream_options"):
                    yield b"data: " + _json({"choices": [], "usage": {
                        "prompt_tokens": 12, "completion_tokens": 5}})
                yield b"data: [DONE]"

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False
        return Response()


def _json(value):
    return __import__("json").dumps(value).encode()


def build(hook, endpoint="https://api.openai.com", memory=True, toolset=None, **llm):
    wf = Workflow("obs", memory=MemoryConfig(durable=False) if memory else None,
                  observability=hook)
    AgentNode(wf, "A", role="r", llm=LLM(model="m", endpoint=endpoint, **llm), toolset=toolset)
    return wf


def settle(hook, kind, count=1):
    for _ in range(100):
        if len(hook.of(kind)) >= count:
            return
        time.sleep(0.05)


@pytest.mark.parametrize("memory", [True, False])
def test_llm_events_carry_the_trace_and_the_span_of_the_call(monkeypatch, memory):
    Server(monkeypatch)
    hook = Recorder()
    wf = build(hook, endpoint="http://x", memory=memory)
    message = wf.send("A", "q")
    for event in hook.of(LLMRequestStart) + hook.of(LLMRequestEnd):
        assert (event.trace_id, event.span_id) == (wf.trace_id, message.call_id)
    assert hook.of(LLMRequestEnd)


def test_tokens_are_reported_on_the_request_and_on_the_call(monkeypatch):
    Server(monkeypatch)
    hook = Recorder()
    build(hook, endpoint="http://x", memory=False).send("A", "q")
    request = hook.of(LLMRequestEnd)[0]
    assert (request.prompt_tokens, request.completion_tokens) == (12, 5)
    call = hook.of(AgentCallEnd)[0]
    assert (call.prompt_tokens, call.completion_tokens, call.llm_calls) == (12, 5, 1)


def run_stream(wf):
    return "".join(wf.stream("A", "q"))


def run_stream_async(wf):
    async def run():
        return "".join([p async for p in wf.stream_async("A", "q")])
    return asyncio.run(run())


def run_send(wf):
    return wf.send("A", "q").content


@pytest.mark.parametrize("call", [run_send, run_stream, run_stream_async],
                         ids=["send", "stream", "stream_async"])
@pytest.mark.parametrize("memory", [True, False])
def test_a_streamed_call_reports_its_request_tokens_and_first_token(monkeypatch, call, memory):
    if call is run_send and not memory:
        pytest.skip("send() without memory does not stream")
    server = Server(monkeypatch, "hello there" + STATE)
    hook = Recorder()
    wf = build(hook, memory=memory)
    if not memory:
        server.text = "hello there"
    call(wf)
    settle(hook, LLMRequestEnd)
    request = hook.of(LLMRequestEnd)[0]
    assert request.stream and request.finish_reason == "stop"
    assert (request.prompt_tokens, request.completion_tokens) == (12, 5)
    assert 0.03 < request.ttft_s <= request.latency_s
    assert request.trace_id == wf.trace_id and request.span_id == hook.of(AgentCallStart)[0].span_id


def test_token_counts_of_a_stream_are_asked_for_only_where_they_are_known_to_work(monkeypatch):
    server = Server(monkeypatch)
    for endpoint, asked in (("https://api.openai.com", True), ("http://localhost:11434", False)):
        server.payloads.clear()
        build(Recorder(), endpoint=endpoint, memory=False).stream("A", "q").__next__()
        assert bool(server.payloads[0].get("stream_options")) is asked
    server.payloads.clear()
    wf = Workflow("obs2", memory=None)
    AgentNode(wf, "A", role="r", llm=LLM(model="m", endpoint="http://localhost:11434",
                                          stream_usage=True))
    wf.stream("A", "q").__next__()
    assert server.payloads[0]["stream_options"] == {"include_usage": True}


class Toolbox:
    def __init__(self, result):
        self.result = result


def with_tools(wf, result):
    agent = wf._get_agent_state("A").agent

    async def schemas():
        return []

    async def invoke(name, arguments):
        if isinstance(result, Exception):
            raise result
        return result
    agent.get_tool_schemas, agent.invoke_tool = schemas, invoke
    agent._tool_owner = {"lookup": "box"}
    return agent


class ToolAsker:
    supports_streaming = False

    def __init__(self):
        self.n = 0

    async def chat_async(self, messages, tools=None, **kwargs):
        from motif_ai.core.llm import Message, ToolCallMessage, ToolCallRequest
        if messages[-1].role == "tool":
            return Message(role="assistant", content="done")
        return ToolCallMessage(role="assistant", content="", tool_calls=[ToolCallRequest(
            tool_call_id="c1", tool_name="lookup", arguments={"q": "steel"})])


@pytest.mark.parametrize("result, failed", [("42", False), ("Tool error: no", True),
                                            (RuntimeError("down"), True)])
def test_a_tool_call_has_its_own_events(result, failed):
    hook = Recorder()
    wf = Workflow("obs", memory=None, observability=hook)
    AgentNode(wf, "A", role="r", llm=ToolAsker(), toolset=[{"name": "box"}])
    with_tools(wf, result)
    try:
        asyncio.run(wf.send_async("A", "q"))
    except RuntimeError:
        pass
    start, end = hook.of(ToolCallStart)[0], hook.of(ToolCallEnd)[0]
    call = hook.of(AgentCallStart)[0]
    assert (start.tool_name, start.parent_span_id, start.trace_id) == ("lookup", call.span_id, wf.trace_id)
    assert end.span_id == start.span_id and end.is_error is failed and end.latency_s >= 0
    assert "steel" in start.arguments_preview


def test_a_stream_the_caller_abandons_still_ends_its_span(monkeypatch):
    Server(monkeypatch, "hello there" + STATE)
    hook = Recorder()
    wf = build(hook)
    stream = wf.stream("A", "q")
    next(stream)
    stream.close()
    settle(hook, AgentCallEnd)
    assert hook.of(AgentCallEnd) and hook.of(AgentStateStored)


# ----------------------------------------------------------------------------- OTLP

@pytest.fixture
def otlp():
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    exporter = InMemorySpanExporter()
    hook = OTLPHook("test", exporter=exporter)

    def spans():
        hook.flush()
        return exporter.get_finished_spans()
    hook.spans = spans
    return hook


def test_spans_share_the_trace_of_the_workflow_and_the_ids_of_the_call(monkeypatch, otlp):
    Server(monkeypatch)
    wf = build(otlp, endpoint="http://x", memory=False)
    first, second = wf.send("A", "q"), wf.send("A", "q")
    spans = otlp.spans()
    assert {format(s.context.trace_id, "032x") for s in spans} == {wf.trace_id}
    agents = {format(s.context.span_id, "016x"): s for s in spans if s.name == "obs.A"}
    assert set(agents) == {first.call_id, second.call_id}
    llm = [s for s in spans if s.name.startswith("chat")]
    assert len(llm) == 2
    for span in llm:
        assert format(span.parent.span_id, "016x") in agents
        assert span.attributes["gen_ai.request.model"] == "m"
        assert span.attributes["gen_ai.usage.input_tokens"] == 12
        assert span.attributes["gen_ai.usage.output_tokens"] == 5


def test_a_tool_call_is_a_child_span_and_a_failed_call_is_an_error(otlp):
    from opentelemetry.trace import StatusCode
    wf = Workflow("obs", memory=None, observability=otlp)
    AgentNode(wf, "A", role="r", llm=ToolAsker(), toolset=[{"name": "box"}])
    with_tools(wf, "Tool error: no")
    message = asyncio.run(wf.send_async("A", "q"))
    tool = next(s for s in otlp.spans() if s.name == "tool lookup")
    assert format(tool.parent.span_id, "016x") == message.call_id
    assert tool.status.status_code == StatusCode.ERROR


def test_a_failed_call_ends_its_span_with_the_error(monkeypatch, otlp):
    from opentelemetry.trace import StatusCode

    def boom(*a, **k):
        raise ConnectionError("down")
    monkeypatch.setattr("motif_ai.core.llm.requests.Session.post", boom)
    wf = build(otlp, endpoint="http://x", memory=False, max_retries=0)
    with pytest.raises(Exception):
        wf.send("A", "q")
    spans = otlp.spans()
    assert all(s.end_time for s in spans)
    assert next(s for s in spans if s.name == "obs.A").status.status_code == StatusCode.ERROR


def test_a_stream_the_caller_abandons_is_exported(monkeypatch, otlp):
    Server(monkeypatch, "hello there" + STATE)
    wf = build(otlp)
    stream = wf.stream("A", "q")
    next(stream)
    stream.close()
    for _ in range(100):
        if any(s.name == "obs.A" for s in otlp.spans()):
            break
        time.sleep(0.05)
    assert any(s.name == "obs.A" for s in otlp.spans())


@pytest.mark.parametrize("protocol", ["grpc", "http"])
def test_otlp_can_export_over_grpc_or_http(protocol):
    hook = OTLPHook("test", endpoint="http://127.0.0.1:9", protocol=protocol,
                    headers={"Authorization": "Basic abc"})
    hook.shutdown()


def test_an_unknown_otlp_protocol_is_refused():
    with pytest.raises(ValueError):
        OTLPHook("test", protocol="carrier-pigeon")


def test_previews_can_be_kept_out_of_the_spans(monkeypatch):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    for previews in (True, False):
        exporter = InMemorySpanExporter()
        hook = OTLPHook("test", exporter=exporter, previews=previews)
        wf = Workflow("obs", memory=None, observability=hook)
        AgentNode(wf, "A", role="r", llm=ToolAsker(), toolset=[{"name": "box"}])
        with_tools(wf, "secret result")
        asyncio.run(wf.send_async("A", "secret question"))
        hook.flush()
        text = " ".join(str(v) for s in exporter.get_finished_spans() for v in s.attributes.values())
        assert ("secret question" in text) is previews
        assert ("secret result" in text) is previews
        assert "lookup" in text                    # what ran is still reported


def test_previews_can_be_kept_out_of_the_json_log(tmp_path):
    from motif_ai.core.observability import JsonFileHook
    for previews in (True, False):
        path = tmp_path / f"{previews}.ndjson"
        wf = Workflow("obs", memory=None, observability=JsonFileHook(str(path), previews=previews))
        AgentNode(wf, "A", role="r", llm=ToolAsker(), toolset=[{"name": "box"}])
        with_tools(wf, "secret result")
        asyncio.run(wf.send_async("A", "secret question"))
        text = path.read_text()
        assert ("secret question" in text) is previews and ("secret result" in text) is previews
