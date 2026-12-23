"""FR-SCH-07: a stream holds its agent's turn while the caller reads (and the thread counts)."""
from __future__ import annotations

import asyncio
import gc
import threading
import time

import pytest

from motif_ai.core.agent_fifo import configure_agent_fifo
from motif_ai.core.nodes import AgentNode
from motif_ai.core.thread_count import reset_thread_counts, thread_counts
from motif_ai.core.workflow import Workflow


class StreamModel:
    supports_streaming = True

    def __init__(self, pieces=("one ", "two ", "three")):
        self.pieces, self.started = pieces, []

    def stream_chat(self, messages, **kwargs):
        self.started.append(messages[-1].content)
        yield from self.pieces

    def chat(self, messages, tools=None, **kwargs):
        from motif_ai.core.llm import Message
        return Message(role="assistant", content="".join(self.pieces))


@pytest.fixture(autouse=True)
def _reset():
    configure_agent_fifo(False)
    reset_thread_counts()
    yield
    configure_agent_fifo(False)


def _wf(model=None):
    wf = Workflow("streams", memory=None)
    AgentNode(wf, "A", role="r", llm=model or StreamModel())
    return wf


def _fifo(wf):
    return wf.agent_states["A"].fifo


def _free(wf):
    fifo = _fifo(wf)
    return not fifo._held and not fifo._queue


def test_the_text_is_the_same_with_the_turn_on_or_off():
    plain = "".join(_wf().stream("A", "q"))
    configure_agent_fifo(True)
    ordered = "".join(_wf().stream("A", "q"))
    assert plain == ordered == "one two three"


def test_a_stream_holds_the_turn_while_it_is_read_and_frees_it_at_the_end():
    configure_agent_fifo(True)
    wf = _wf()
    stream = wf.stream("A", "first")
    assert next(stream) == "one "
    assert _fifo(wf)._held                                   # held between pieces
    second = []
    other = threading.Thread(target=lambda: second.append("".join(wf.stream("A", "second"))))
    other.start()
    time.sleep(0.2)
    assert other.is_alive()                                  # waits for the first stream
    list(stream)
    other.join(10)
    assert second == ["one two three"] and _free(wf)


def test_a_closed_stream_gives_the_turn_back():
    configure_agent_fifo(True)
    wf = _wf()
    stream = wf.stream("A", "first")
    next(stream)
    stream.close()
    assert _free(wf)


def test_a_stream_that_is_dropped_gives_the_turn_back():
    configure_agent_fifo(True)
    wf = _wf()
    stream = wf.stream("A", "first")
    next(stream)
    assert _fifo(wf)._held
    del stream
    gc.collect()
    deadline = time.monotonic() + 5
    while not _free(wf) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _free(wf)


def test_a_failing_stream_gives_the_turn_back():
    configure_agent_fifo(True)

    class Bad(StreamModel):
        def stream_chat(self, messages, **kwargs):
            yield "a"
            raise ConnectionError("cut")
    wf = _wf(Bad())
    with pytest.raises(Exception):
        list(wf.stream("A", "q"))
    assert _free(wf)


def test_a_call_made_from_inside_a_stream_does_not_wait_for_its_own_turn():
    configure_agent_fifo(True)
    holder = {}

    class Nesting(StreamModel):
        def stream_chat(self, messages, **kwargs):
            holder["inner"] = holder["wf"].send("A", "inner").content   # the same agent
            yield "done"
        def chat(self, messages, tools=None, **kwargs):
            from motif_ai.core.llm import Message
            return Message(role="assistant", content="inner-ok")
    wf = _wf(Nesting())
    holder["wf"] = wf
    out = []
    t = threading.Thread(target=lambda: out.append("".join(wf.stream("A", "outer"))))
    t.start()
    t.join(10)
    assert not t.is_alive() and out == ["done"] and holder["inner"] == "inner-ok" and _free(wf)


def test_a_consumer_between_pieces_is_not_treated_as_inside_the_stream():
    """The marker lives in the stream's own context, not in the caller's."""
    configure_agent_fifo(True)
    wf = _wf()
    AgentNode(wf, "B", role="r", llm=StreamModel())
    stream = wf.stream("A", "first")
    next(stream)
    from motif_ai.core.agent_fifo import _inside
    assert _inside.get() is False
    stream.close()


def test_async_streams_hold_and_release_the_turn():
    configure_agent_fifo(True)

    async def go():
        wf = _wf()
        stream = wf.stream_async("A", "first")
        first = await stream.__anext__()
        held = _fifo(wf)._held
        rest = [piece async for piece in stream]
        return first, held, rest, _free(wf)
    first, held, rest, free = asyncio.run(go())
    assert first == "one " and held and "".join(rest) == "two three" and free


def test_an_abandoned_async_stream_gives_the_turn_back_when_closed():
    configure_agent_fifo(True)

    async def go():
        wf = _wf()
        stream = wf.stream_async("A", "first")
        await stream.__anext__()
        await stream.aclose()
        return _free(wf)
    assert asyncio.run(go())


def test_streams_are_ordered_with_sends_to_the_same_agent():
    configure_agent_fifo(True)
    model = StreamModel()
    wf = _wf(model)
    stream = wf.stream("A", "first")
    next(stream)
    results = []
    t = threading.Thread(target=lambda: results.append(wf.send("A", "second").content))
    t.start()
    time.sleep(0.2)
    assert t.is_alive()
    list(stream)
    t.join(10)
    assert results == ["one two three"]


def test_stream_readers_are_counted_not_limited():
    from motif_ai.core import memory
    from motif_ai.core.agent_memory import MaintenanceConfig
    from motif_ai.core.workflow import MemoryConfig
    from test_memory import FakeEmbedder
    memory.default_embedder = FakeEmbedder
    wf = Workflow("counted", memory=MemoryConfig(durable=False,
                                                  maintenance=MaintenanceConfig(enabled=False),
                                                  require_vectors=False))
    AgentNode(wf, "A", role="r", llm=StreamModel(pieces=("hello ", "<motif_state>", '{"summary": "s"}',
                                                          "</motif_state>")))
    list(wf.stream("A", "q"))
    wf.agent_states["A"].memory.wait_pending()
    counts = thread_counts()
    assert counts.get("stream_reader", {}).get("started", 0) >= 1
    assert counts["stream_reader"]["now"] == 0
    wf.close_sync()
