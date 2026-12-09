"""A reply that is cut off must never pass for a complete one."""
import asyncio
import json

import pytest

from motif_ai import AgentNode, IncompleteReplyError, MemoryConfig, Workflow
from motif_ai.core.llm import LLM


def sse(text):
    return b"data: " + json.dumps({"choices": [{"delta": {"content": text}}]}).encode()


DONE = [b"data: [DONE]"]
STOP = [b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}']
ERROR = [b'data: {"error": {"message": "overloaded"}}']
CUT = [sse("The tariff is "), sse("25")]


class Response:
    ok = True

    def __init__(self, lines):
        self.lines = lines

    def iter_lines(self):
        for line in self.lines:
            if isinstance(line, Exception):
                raise line
            yield line

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def serve(monkeypatch, lines):
    monkeypatch.setattr("motif_ai.core.llm.requests.Session.post", lambda *a, **k: Response(lines))


def build(memory=True, **agent):
    wf = Workflow("drop-wf", memory=MemoryConfig(durable=False) if memory else None)
    AgentNode(wf, "A", role="r", llm=LLM(model="m", endpoint="http://x"), **agent)
    return wf


def rows(wf):
    wf.memory_store.flush()
    return [(m.role, m.content) for m in wf.memory_store.get_messages("drop-wf", "A")]


def send(wf):
    return wf.send("A", "q")


def send_async(wf):
    return asyncio.run(wf.send_async("A", "q"))


def stream(wf):
    return list(wf.stream("A", "q"))


def stream_async(wf):
    async def run():
        return [p async for p in wf.stream_async("A", "q")]
    return asyncio.run(run())


CALLS = [send, send_async, stream, stream_async]
DROPS = {"closed": CUT, "reset": CUT + [ConnectionResetError("reset")], "error": CUT + ERROR}


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("lines", DROPS.values(), ids=DROPS)
def test_a_cut_reply_raises_and_is_stored_as_partial(monkeypatch, call, lines):
    serve(monkeypatch, lines)
    wf = build()
    with pytest.raises(IncompleteReplyError) as caught:
        call(wf)
    assert caught.value.partial == "The tariff is 25"
    stored = rows(wf)
    assert ("assistant_partial", "The tariff is 25") in stored
    assert "assistant" not in [role for role, _ in stored]
    assert "turn_failed" in [role for role, _ in stored]


@pytest.mark.parametrize("call", [stream, stream_async])
def test_without_memory_a_cut_reply_raises(monkeypatch, call):
    serve(monkeypatch, CUT)
    with pytest.raises(IncompleteReplyError) as caught:
        call(build(memory=False))
    assert caught.value.partial == "The tariff is 25"


@pytest.mark.parametrize("end", [DONE, STOP], ids=["done", "finish_reason"])
def test_either_end_marker_means_complete(monkeypatch, end):
    serve(monkeypatch, CUT + end)
    wf = build()
    assert wf.send("A", "q").content == "The tariff is 25"
    assert ("assistant", "The tariff is 25") in rows(wf)


def test_a_drop_inside_the_state_block_keeps_the_complete_reply(monkeypatch):
    serve(monkeypatch, CUT + [sse("%.\n<motif_state>{")])
    wf = build()
    assert wf.send("A", "q").content == "The tariff is 25%."


@pytest.mark.parametrize("call", [stream, stream_async])
def test_buffered_mode_delivers_one_complete_piece(monkeypatch, call):
    serve(monkeypatch, CUT + DONE)
    assert call(build(response_mode="buffered")) == ["The tariff is 25"]


@pytest.mark.parametrize("call", [stream, stream_async])
def test_buffered_mode_delivers_nothing_of_a_cut_reply(monkeypatch, call):
    serve(monkeypatch, CUT)
    with pytest.raises(IncompleteReplyError):
        call(build(response_mode="buffered"))


def test_an_unknown_response_mode_is_refused():
    with pytest.raises(ValueError):
        build(response_mode="chunked")


def finish(reason):
    return [b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": reason}]}).encode()]


class Unstreamed(LLM):
    supports_streaming = False


def serve_whole(monkeypatch, content, reason):
    """The non-streaming endpoint."""
    class Whole:
        ok = True
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": content}, "finish_reason": reason}]}

    monkeypatch.setattr("motif_ai.core.llm.requests.Session.post", lambda *a, **k: Whole())


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("reason", ["length", "content_filter"])
def test_a_streamed_reply_the_server_cut_short_raises(monkeypatch, call, reason):
    serve(monkeypatch, CUT + finish(reason) + DONE)
    wf = build()
    with pytest.raises(IncompleteReplyError) as caught:
        call(wf)
    assert (caught.value.reason, caught.value.partial) == (reason, "The tariff is 25")
    assert ("assistant_partial", "The tariff is 25") in rows(wf)


@pytest.mark.parametrize("memory", [True, False])
def test_a_whole_reply_the_server_cut_short_raises(monkeypatch, memory):
    serve_whole(monkeypatch, "The tariff is 25", "length")
    wf = build(memory=memory)
    wf._get_agent_state("A").agent.llm.__class__ = Unstreamed
    with pytest.raises(IncompleteReplyError) as caught:
        wf.send("A", "q")
    assert (caught.value.reason, caught.value.partial) == ("length", "The tariff is 25")


@pytest.mark.parametrize("call", [send, send_async])
def test_a_limit_reached_inside_the_state_block_keeps_the_complete_reply(monkeypatch, call):
    serve_whole(monkeypatch, 'The tariff is 25%.\n<motif_state>{"summ', "length")
    wf = build()
    wf._get_agent_state("A").agent.llm.__class__ = Unstreamed
    assert call(wf).content == "The tariff is 25%."


def test_marker_text_inside_a_reply_does_not_end_it(monkeypatch):
    serve(monkeypatch, [sse("type data: [DONE] "), sse("to finish")] + DONE)
    assert build().send("A", "q").content == "type data: [DONE] to finish"


def test_a_pool_does_not_ask_another_model_after_a_length_limit(monkeypatch):
    from motif_ai.core.pool import LLMCandidate, LLMPool
    serve_whole(monkeypatch, "cut", "length")
    pool = LLMPool([LLMCandidate(name=n, llm=LLM(model=n, endpoint="http://x")) for n in "ab"])
    with pytest.raises(IncompleteReplyError):
        pool.generate("q")
    calls = [s.calls for s in pool._stats.values()]
    assert sorted(calls) == [0, 1]
