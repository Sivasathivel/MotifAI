"""Message-based streaming: LLM.stream_chat, the pool's failover rule, AgentNode, StreamedReply."""

import json
import threading

import pytest
import requests

from motif_ai.core import llm as llm_module
from motif_ai.core.llm import LLM, CustomLLM, Message
from motif_ai.core.nodes import AgentNode
from motif_ai.core.pool import LLMCandidate, LLMPool
from motif_ai.core.streaming import StreamedReply


class FakeResponse:
    def __init__(self, lines, status=200):
        self._lines, self.status_code, self.ok = lines, status, status < 400
        self.closed = False

    def iter_lines(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    text = "{}"

    def json(self):
        return {}


def sse(*deltas):
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': d}}]})}".encode() for d in deltas]
    return lines + [b"", b"data: [DONE]"]


@pytest.fixture
def posted(monkeypatch):
    """Capture requests.post; set .responses to what it should return in turn."""
    class Posted:
        calls, responses = [], []

    def fake_post(url, json=None, headers=None, timeout=None, stream=False, **kw):
        Posted.calls.append({"url": url, "json": json, "headers": headers, "stream": stream})
        return Posted.responses.pop(0)

    Posted.calls, Posted.responses = [], []
    monkeypatch.setattr(llm_module.requests.Session, "post", staticmethod(fake_post))
    return Posted


# ---------------------------------------------------------------------------
# LLM.stream_chat
# ---------------------------------------------------------------------------

def test_stream_chat_sends_the_messages_as_given_and_yields_the_deltas(posted):
    posted.responses = [FakeResponse(sse("Hel", "lo ", "there"))]
    llm = LLM(api_key="k", endpoint="https://example.test/v1", model="m")
    messages = [Message("system", "be brief"), Message("user", "hi"), Message("system", "reminder")]
    assert list(llm.stream_chat(messages)) == ["Hel", "lo ", "there"]
    sent = posted.calls[0]
    assert sent["url"] == "https://example.test/v1/chat/completions" or sent["url"].endswith("/v1/chat/completions")
    assert sent["json"]["stream"] is True and sent["json"]["model"] == "m"
    assert sent["json"]["messages"] == [{"role": m.role, "content": m.content} for m in messages]
    assert sent["headers"]["Authorization"] == "Bearer k"


def test_stream_still_appends_the_prompt(posted):
    posted.responses = [FakeResponse(sse("x"))]
    llm = LLM(endpoint="https://example.test", model="m")
    assert list(llm.stream("question", context=[Message("system", "s")])) == ["x"]
    assert posted.calls[0]["json"]["messages"][-1] == {"role": "user", "content": "question"}


def test_stream_chat_reports_http_errors(posted):
    posted.responses = [FakeResponse([], status=400)]
    llm = LLM(endpoint="https://example.test", model="m", max_retries=0)
    with pytest.raises(requests.HTTPError):
        list(llm.stream_chat([Message("user", "hi")]))


def test_stream_chat_closing_the_generator_closes_the_connection(posted):
    response = FakeResponse(sse("a", "b", "c"))
    posted.responses = [response]
    stream = LLM(endpoint="https://example.test", model="m").stream_chat([Message("user", "hi")])
    assert next(stream) == "a"
    stream.close()
    assert response.closed


def test_supports_streaming_follows_the_endpoint():
    assert LLM(endpoint="https://example.test", model="m").supports_streaming
    assert not LLM(model="m").supports_streaming
    assert not CustomLLM(lambda p, **kw: "x").supports_streaming


def test_without_an_endpoint_the_whole_reply_comes_as_one_piece():
    class Local(LLM):
        def generate(self, prompt, context=None, **kw):
            return "whole reply"
    assert list(Local(model="m").stream_chat([Message("user", "hi")])) == ["whole reply"]
    assert list(CustomLLM(lambda p, context=None, **kw: "custom").stream_chat([Message("user", "hi")])) == ["custom"]


# ---------------------------------------------------------------------------
# The pool never restarts a reply that has begun
# ---------------------------------------------------------------------------

class StreamingStub:
    supports_streaming = True

    def __init__(self, chunks, fail_after=None):
        self.chunks, self.fail_after = chunks, fail_after

    def _run(self):
        for i, chunk in enumerate(self.chunks):
            if self.fail_after is not None and i == self.fail_after:
                raise ConnectionError("dropped")
            yield chunk

    def stream(self, prompt, context=None, **kw):
        return self._run()

    def stream_chat(self, messages, **kw):
        return self._run()


@pytest.mark.parametrize("method", ["stream", "stream_chat"])
def test_pool_falls_back_when_a_candidate_fails_before_any_text(method):
    pool = LLMPool([LLMCandidate(StreamingStub(["x"], fail_after=0), name="a", cost_per_1k_tokens=1),
                    LLMCandidate(StreamingStub(["good ", "reply"]), name="b", cost_per_1k_tokens=2)],
                   policy="cost_first")
    args = ("hi",) if method == "stream" else ([Message("user", "hi")],)
    assert "".join(getattr(pool, method)(*args)) == "good reply"


@pytest.mark.parametrize("method", ["stream", "stream_chat"])
def test_pool_does_not_start_over_after_text_has_been_sent(method):
    pool = LLMPool([LLMCandidate(StreamingStub(["start ", "mid", "end"], fail_after=2), name="a", cost_per_1k_tokens=1),
                    LLMCandidate(StreamingStub(["another model"]), name="b", cost_per_1k_tokens=2)],
                   policy="cost_first")
    args = ("hi",) if method == "stream" else ([Message("user", "hi")],)
    seen = []
    with pytest.raises(ConnectionError):
        for piece in getattr(pool, method)(*args):
            seen.append(piece)
    assert seen == ["start ", "mid"]          # nothing repeated, nothing from the other model


def test_pool_supports_streaming_if_any_candidate_does():
    plain = LLMCandidate(CustomLLM(lambda p, **kw: "x"), name="a")
    assert not LLMPool([plain]).supports_streaming
    assert LLMPool([plain, LLMCandidate(StreamingStub(["x"]), name="b")]).supports_streaming


# ---------------------------------------------------------------------------
# AgentNode
# ---------------------------------------------------------------------------

def test_stream_execute_uses_the_per_call_prompt_and_keeps_the_agents_own():
    seen = []

    class Recorder(StreamingStub):
        def stream_chat(self, messages, **kw):
            seen.append(list(messages))
            return iter(["a", "b"])
    agent = AgentNode(None, "Bot", role="helper", llm=Recorder([]))
    own = agent.system_prompt
    assert list(agent.stream_execute([Message("user", "hi")], system_prompt="override")) == ["a", "b"]
    assert [(m.role, m.content) for m in seen[0]] == [("system", "override"), ("user", "hi")]
    assert agent.system_prompt == own
    list(agent.stream_execute("plain string"))
    assert seen[1][0].content == own and seen[1][1].content == "plain string"


def test_stream_execute_works_with_a_model_that_only_has_chat():
    agent = AgentNode(None, "Bot", role="r", llm=CustomLLM(lambda p, context=None, **kw: "chat reply"))
    assert list(agent.stream_execute("hi")) == ["chat reply"]


def test_can_stream():
    assert AgentNode(None, "Bot", role="r", llm=StreamingStub([])).can_stream
    assert not AgentNode(None, "Bot", role="r", llm=CustomLLM(lambda p, **kw: "x")).can_stream
    assert not AgentNode(None, "Bot", role="r").can_stream
    assert not AgentNode(None, "Bot", role="r", llm=StreamingStub([]), toolset=[{"x": 1}]).can_stream
    with pytest.raises(ValueError, match="no LLM"):
        list(AgentNode(None, "Bot", role="r").stream_execute("hi"))


# ---------------------------------------------------------------------------
# StreamedReply.when_finished
# ---------------------------------------------------------------------------

def test_when_finished_runs_once_whether_registered_before_or_after():
    gate = threading.Event()

    def slow():
        yield "text"
        assert gate.wait(5)
    reply = StreamedReply(slow())
    early = []
    reply.when_finished(lambda r: early.append(threading.current_thread().name))
    assert early == []
    gate.set()
    assert reply.wait(5)
    late = []
    reply.when_finished(lambda r: late.append(threading.current_thread().name))
    assert len(early) == 1 and early[0] != threading.current_thread().name   # on the reading thread
    assert late == [threading.current_thread().name]                          # at once, here


def test_a_failing_when_finished_callback_does_not_break_the_others():
    reply = StreamedReply(iter(["x"]))
    reply.wait(5)
    seen = []
    reply.when_finished(lambda r: (_ for _ in ()).throw(RuntimeError("bug")))
    reply.when_finished(lambda r: seen.append("ok"))
    assert seen == ["ok"]
