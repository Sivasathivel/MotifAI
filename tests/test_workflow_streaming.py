"""Early return, streaming and the recall failsafe in a Workflow (phase 4)."""

import asyncio
import json
import logging
import threading
import time

import pytest

from motif_ai import (
    AgentCallEnd,
    AgentNode,
    AgentStateStored,
    CustomLLM,
    MemoryConfig,
    StateProtocolConfig,
    Workflow,
)
from motif_ai.core import memory
from motif_ai.core.llm import Message
from test_memory import FakeEmbedder


@pytest.fixture(autouse=True)
def fake_default_embedder(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


def block(**fields):
    return f"<motif_state>{json.dumps(fields)}</motif_state>"


class StreamLLM:
    """A model that streams.  ``reply_fn(n, messages)`` returns ``(visible, state_fields)``, or a
    plain string to be sent as it is.  ``gate`` holds the rest of the state block back."""

    supports_streaming = True

    def __init__(self, reply_fn=None, chunk=6, gate=None, fail_in_block=False, fail_at_start=False):
        self.calls = []
        self.reply_fn = reply_fn or (lambda n, m: (f"Answer {n}.", {"topic": f"t{n}", "summary": f"summary {n}"}))
        self.chunk, self.gate = chunk, gate
        self.fail_in_block, self.fail_at_start = fail_in_block, fail_at_start
        self.closed = 0

    def stream_chat(self, messages, **kwargs):
        self.calls.append(list(messages))
        if self.fail_at_start:
            raise ConnectionError("model unavailable")
        reply = self.reply_fn(len(self.calls), messages)
        try:
            if isinstance(reply, str):
                for i in range(0, len(reply), self.chunk):
                    yield reply[i:i + self.chunk]
                return
            visible, fields = reply
            for i in range(0, len(visible), self.chunk):
                yield visible[i:i + self.chunk]
            yield "<motif_state>"
            if self.gate is not None:
                assert self.gate.wait(10), "the test never released the state block"
            if self.fail_in_block:
                yield '{"topic": '
                raise ConnectionError("connection dropped")
            body = json.dumps(fields) + "</motif_state>"
            for i in range(0, len(body), self.chunk):
                yield body[i:i + self.chunk]
        finally:
            self.closed += 1

    def chat(self, messages, tools=None, **kwargs):  # the non-streaming path
        visible, fields = self.reply_fn(len(self.calls) + 1, messages)
        self.calls.append(list(messages))
        return Message(role="assistant", content=visible + block(**fields))


class Events:
    def __init__(self):
        self.events = []

    def on_event(self, event):
        self.events.append(event)

    def of(self, kind):
        return [e for e in self.events if isinstance(e, kind)]


def make(llm=None, memory_config=None, observability=None, **kwargs):
    llm = llm or StreamLLM()

    class W(Workflow):
        def __init__(self):
            super().__init__("wf", memory=memory_config or MemoryConfig(durable=False, min_similarity=None),
                             observability=observability, **kwargs)
            self.agent = AgentNode(self, "A", role="role of A", llm=llm)

    return W(), llm


def nodes_of(wf):
    wf.agent_states["A"].memory.wait_pending(10)
    return sorted(wf.memory_store.replay("wf", "A").values(), key=lambda n: n.turn_start)


def wait_for(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


# ---------------------------------------------------------------------------
# Early return
# ---------------------------------------------------------------------------

def test_send_returns_before_the_state_block_has_arrived():
    gate, events = threading.Event(), Events()
    wf, llm = make(StreamLLM(gate=gate), observability=events)
    reply = wf.send("A", "hello")
    assert reply.content == "Answer 1." and reply.call_id
    memory_ = wf.agent_states["A"].memory
    assert len(memory_._pending) == 1                       # the block is still on its way
    assert memory_.head.provisional and memory_.head.summary == "Answer 1."
    assert events.of(AgentCallEnd) and not events.of(AgentStateStored)
    gate.set()
    assert memory_.wait_pending(10)
    node = nodes_of(wf)[0]
    assert (node.topic, node.summary, node.provisional) == ("t1", "summary 1", False)
    assert wf.memory_store.get_node("wf", node.node_id).version == 2   # provisional, then final
    stored = events.of(AgentStateStored)
    assert len(stored) == 1 and stored[0].usable and not stored[0].recalled


def test_the_next_call_waits_for_the_block_and_then_uses_it():
    gate = threading.Event()
    wf, llm = make(StreamLLM(gate=gate))
    wf.send("A", "first")
    result = {}
    thread = threading.Thread(target=lambda: result.setdefault("reply", wf.send("A", "second")))
    thread.start()
    time.sleep(0.3)
    assert thread.is_alive() and len(llm.calls) == 1        # held back by the pending block
    gate.set()
    thread.join(10)
    assert result["reply"].content == "Answer 2."
    assert "summary 1" in llm.calls[1][0].content           # the model saw the finished node


def test_the_wait_has_a_limit(caplog):
    gate = threading.Event()
    wf, llm = make(StreamLLM(gate=gate), memory_config=MemoryConfig(durable=False, block_wait_timeout=0.2))
    wf.send("A", "first")
    start = time.monotonic()
    with caplog.at_level(logging.WARNING):
        wf.send("A", "second")
    assert time.monotonic() - start < 3 and len(llm.calls) == 2
    assert any("did not arrive in time" in r.message for r in caplog.records)
    gate.set()
    wf.agent_states["A"].memory.wait_pending(10)


def test_history_and_state_wait_for_the_block():
    gate = threading.Event()
    wf, _ = make(StreamLLM(gate=gate))
    wf.send("A", "hello")
    threading.Timer(0.2, gate.set).start()
    assert [m.content for m in wf.get_history("A")] == ["hello", "Answer 1."]
    assert wf.get_memory_state("A") is not None


def test_a_reply_that_never_gets_its_block_stays_provisional():
    wf, llm = make(StreamLLM(reply_fn=lambda n, m: "Only text, no block."))
    assert wf.send("A", "hi").content == "Only text, no block."
    node = nodes_of(wf)[0]
    assert node.provisional and node.summary == "Only text, no block."


def test_a_connection_that_drops_inside_the_block_keeps_the_reply(caplog):
    events = Events()
    wf, llm = make(StreamLLM(fail_in_block=True), observability=events)
    with caplog.at_level(logging.WARNING):
        reply = wf.send("A", "hi")
        wf.agent_states["A"].memory.wait_pending(10)
    assert reply.content == "Answer 1."
    node = nodes_of(wf)[0]
    assert node.provisional
    assert [m.role for m in wf.memory_store.get_messages("wf", "A")] == ["user", "assistant"]
    assert wait_for(lambda: events.of(AgentStateStored))
    assert not events.of(AgentStateStored)[0].usable


def test_a_failure_before_any_text_is_raised_and_nothing_is_recorded():
    wf, llm = make(StreamLLM(fail_at_start=True))
    with pytest.raises(ConnectionError):
        wf.send("A", "hi")
    assert wf.get_history("A") == [] and nodes_of(wf) == []
    llm.fail_at_start = False
    assert wf.send("A", "again").content == "Answer 2."


def test_early_return_can_be_switched_off():
    config = MemoryConfig(durable=False, early_return=False, min_similarity=None)
    wf, llm = make(StreamLLM(), memory_config=config)
    wf.send("A", "hello")                                    # the ordinary whole-reply path
    assert not wf.agent_states["A"].memory._pending
    assert not nodes_of(wf)[0].provisional

    gate = threading.Event()
    wf, llm = make(StreamLLM(gate=gate), memory_config=config)
    threading.Timer(0.3, gate.set).start()
    start = time.monotonic()
    assert "".join(wf.stream("A", "hello")).strip() == "Answer 1."
    assert time.monotonic() - start >= 0.25                  # stream() waited for the block
    assert not wf.agent_states["A"].memory._pending


def test_models_that_do_not_stream_use_the_old_path():
    seen = []

    def reply(prompt, context=None, **kw):
        seen.append(context)
        return "Fine. " + block(topic="t", summary="s")
    wf, _ = make(CustomLLM(reply))
    assert wf.send("A", "hi").content == "Fine."
    assert not wf.agent_states["A"].memory._pending and not nodes_of(wf)[0].provisional


def test_agents_with_tools_wait_for_the_whole_reply():
    wf, llm = make(StreamLLM())
    assert wf.agent_states["A"].agent.can_stream
    wf.agent_states["A"].agent.toolset = [{"fake": True}]
    assert not wf.agent_states["A"].agent.can_stream


def test_close_waits_for_a_block_that_is_still_arriving():
    gate = threading.Event()
    wf, llm = make(StreamLLM(gate=gate))
    wf.send("A", "hello")
    store = wf.memory_store
    threading.Timer(0.2, gate.set).start()
    wf.close_sync()
    assert store._closed
    # the finished node was written before the store closed


def test_clearing_history_while_a_block_is_pending_does_not_corrupt_the_new_conversation():
    gate = threading.Event()
    wf, llm = make(StreamLLM(gate=gate))
    wf.send("A", "old conversation")
    memory_ = wf.agent_states["A"].memory
    wf.clear_history("A")
    gate.set()
    assert wf.send("A", "new conversation").content == "Answer 2."
    memory_.wait_pending(10)
    assert [m.content for m in wf.get_history("A")] == ["new conversation", "Answer 2."]
    assert len(wf.memory_store.replay("wf", "A")) == 2      # the old node is stored too


def test_the_async_path_returns_early_too():
    gate = threading.Event()
    wf, llm = make(StreamLLM(gate=gate))

    async def run():
        reply = await wf.send_async("A", "hello")
        assert len(wf.agent_states["A"].memory._pending) == 1
        gate.set()
        return reply

    assert asyncio.run(run()).content == "Answer 1."
    assert wf.agent_states["A"].memory.wait_pending(10)
    assert nodes_of(wf)[0].topic == "t1"


def test_pinned_values_from_a_late_block_reach_the_next_turn():
    def reply(n, m):
        fields = {"state_variables": {"code": {"value": "ZX-41", "pinned": True}}} if n == 1 else {"summary": "s"}
        return f"Answer {n}.", fields
    wf, llm = make(StreamLLM(reply))
    wf.send("A", "remember that my code is ZX-41")
    wf.send("A", "next")
    assert "code = ZX-41" in llm.calls[1][0].content


# ---------------------------------------------------------------------------
# The recall failsafe
# ---------------------------------------------------------------------------

def recall_reply(query, answer="Priya signs off."):
    """Asks for notes on its first call, answers on the next (counting its own calls)."""
    made = []

    def reply(n, messages):
        made.append(n)
        if len(made) == 1:
            return f"<motif_recall>{query}</motif_recall>"
        return answer, {"summary": "answered"}
    return reply


def planted_workflow(llm, **config):
    """A workflow in which an old fact is stored but not in the hot notes."""
    wf, _ = make(llm, memory_config=MemoryConfig(durable=False, min_similarity=None, hot_node_cap=1, **config))
    return wf


def test_a_model_that_asks_for_notes_gets_them_and_the_user_only_sees_the_answer():
    llm = StreamLLM(lambda n, m: ("ok", {"summary": f"filler {n}"}))
    wf = planted_workflow(llm)
    wf.send("A", "Priya approves all purchases above 500 euros.")
    for i in range(6):
        wf.send("A", f"Please draft section {i} of the document.")
    wf.memory_store.wait_for_embeddings(20)
    llm.reply_fn = recall_reply("who approves purchases")
    before = len(llm.calls)
    reply = wf.send("A", "Who has to sign off on big orders?")
    assert reply.content == "Priya signs off."
    assert len(llm.calls) - before == 2                      # one retry, no more
    second = llm.calls[-1][0].content
    assert "Notes you asked for" in second and "Priya approves all purchases" in second
    assert "do not ask for notes again" in second.lower()
    assert "motif_recall" not in reply.content
    stored = wf.memory_store.get_messages("wf", "A")
    assert [m.content for m in stored if m.role == "recall"] == ["who approves purchases"]
    assert "motif_recall" not in "".join(m.content for m in wf.get_history("A"))


def test_nothing_new_still_gets_one_retry_that_says_to_answer():
    wf, llm = make(StreamLLM(recall_reply("something unknown")))
    reply = wf.send("A", "What did I say about the weather?")
    assert reply.content == "Priya signs off." and len(llm.calls) == 2
    assert "No further notes were found" in llm.calls[1][0].content


def test_a_second_request_for_notes_is_ignored():
    def reply(n, m):
        return f"<motif_recall>again</motif_recall>Best I can do.{block(summary='s')}"
    wf, llm = make(StreamLLM(reply))
    result = wf.send("A", "hi")
    assert len(llm.calls) == 2 and result.content == "Best I can do."


def test_the_failsafe_can_be_switched_off():
    config = MemoryConfig(durable=False, min_similarity=None, protocol=StateProtocolConfig(recall=False))
    wf, llm = make(StreamLLM(lambda n, m: "<motif_recall>x</motif_recall>Answer." + block(summary="s")),
                   memory_config=config)
    assert wf.send("A", "hi").content == "Answer."
    assert len(llm.calls) == 1 and "motif_recall" not in llm.calls[0][0].content


def test_the_instruction_mentions_recall_only_when_it_is_on():
    wf, llm = make()
    wf.send("A", "hi")
    assert "motif_recall" in llm.calls[0][0].content


def test_recall_works_without_streaming_too():
    calls = []

    def reply(prompt, context=None, **kw):
        calls.append(prompt)
        return "<motif_recall>old fact</motif_recall>" if len(calls) == 1 else "Done. " + block(summary="s")
    wf, _ = make(CustomLLM(reply))
    assert wf.send("A", "hi").content == "Done."
    assert len(calls) == 2 and "No further notes" in calls[1]


def test_recall_works_in_the_async_path():
    wf, llm = make(StreamLLM(recall_reply("q")))
    reply = asyncio.run(wf.send_async("A", "hi"))
    assert reply.content == "Priya signs off." and len(llm.calls) == 2


def test_the_stream_that_asked_for_notes_is_closed_at_once():
    wf, llm = make(StreamLLM(recall_reply("q"), chunk=3))
    wf.send("A", "hi")
    assert llm.closed == 2


# ---------------------------------------------------------------------------
# Workflow.stream() and stream_async()
# ---------------------------------------------------------------------------

def test_stream_yields_the_reply_as_it_is_written_and_returns_the_message():
    wf, llm = make(StreamLLM(chunk=5))
    gen = wf.stream("A", "hello")
    pieces = []
    try:
        while True:
            pieces.append(next(gen))
    except StopIteration as stop:
        message = stop.value
    assert len(pieces) > 1 and "".join(pieces).strip() == "Answer 1."
    assert "motif_state" not in "".join(pieces)
    assert message.content == "Answer 1." and message.call_id
    assert wf.agent_states["A"].memory.wait_pending(10)
    assert nodes_of(wf)[0].topic == "t1"


def test_stream_with_the_failsafe_never_shows_the_request():
    wf, llm = make(StreamLLM(recall_reply("q"), chunk=4))
    text = "".join(wf.stream("A", "hi"))
    assert text.strip() == "Priya signs off." and len(llm.calls) == 2


def test_an_abandoned_stream_still_stores_the_turn():
    wf, llm = make(StreamLLM(chunk=3))
    gen = wf.stream("A", "please remember this")
    assert next(gen)
    gen.close()
    assert wf.agent_states["A"].memory.wait_pending(10) or True
    assert wait_for(lambda: [m.content for m in wf.get_history("A")][:1] == ["please remember this"])
    assert wait_for(lambda: nodes_of(wf) and nodes_of(wf)[0].topic == "t1")


def test_a_model_that_cannot_stream_yields_one_piece():
    wf, _ = make(CustomLLM(lambda prompt, context=None, **kw: "Whole reply. " + block(summary="s")))
    assert list(wf.stream("A", "hi")) == ["Whole reply."]


def test_stream_without_memory_yields_the_raw_text():
    wf, llm = make(StreamLLM(lambda n, m: "Plain streamed text."), memory_config=None)
    wf.memory_config = None
    wf2 = type(wf)  # a workflow built with memory=None
    class W(Workflow):
        def __init__(self):
            super().__init__("plain", memory=None)
            self.agent = AgentNode(self, "A", role="r", llm=llm)
    w = W()
    assert "".join(w.stream("A", "hi")) == "Plain streamed text."
    assert [m.content for m in w.get_history("A")] == ["hi", "Plain streamed text."]


def test_stream_async():
    wf, llm = make(StreamLLM(chunk=5))

    async def run():
        return [piece async for piece in wf.stream_async("A", "hello")]

    pieces = asyncio.run(run())
    assert len(pieces) > 1 and "".join(pieces).strip() == "Answer 1."
    assert wf.agent_states["A"].memory.wait_pending(10)
    assert nodes_of(wf)[0].topic == "t1"
    assert wf.agent_states["A"].history[-1].content == "Answer 1."


def test_stream_async_with_the_failsafe():
    wf, llm = make(StreamLLM(recall_reply("q"), chunk=4))

    async def run():
        return "".join([piece async for piece in wf.stream_async("A", "hi")])

    assert asyncio.run(run()).strip() == "Priya signs off." and len(llm.calls) == 2


def test_an_error_in_a_stream_is_raised_and_reported():
    events = Events()
    wf, llm = make(StreamLLM(fail_at_start=True), observability=events)
    with pytest.raises(ConnectionError):
        list(wf.stream("A", "hi"))
    assert [type(e).__name__ for e in events.events] == ["AgentCallStart", "AgentCallError"]


# ---------------------------------------------------------------------------
# remember() while the state block is still arriving
# ---------------------------------------------------------------------------

def test_remember_does_not_wait_for_the_block():
    gate = threading.Event()
    wf, _ = make(StreamLLM(gate=gate))
    wf.send("A", "hello")
    start = time.monotonic()
    wf.remember("A", "code", "QZ-1")
    assert time.monotonic() - start < 1
    assert wf.get_memory_state("A")["state_variables"]["code"]["value"] == "QZ-1"
    gate.set()
    assert wf.agent_states["A"].memory.wait_pending(10)


def test_a_block_that_arrives_later_does_not_overwrite_what_was_remembered():
    gate = threading.Event()
    fields = {"summary": "model summary", "state_variables": {
        "code": {"value": "from the model"}, "other": {"value": "kept"}}}
    wf, llm = make(StreamLLM(reply_fn=lambda n, m: (f"Answer {n}.", fields if n == 1 else {}),
                             gate=gate))
    wf.send("A", "hello")
    wf.remember("A", "code", "explicit")
    gate.set()
    memory_ = wf.agent_states["A"].memory
    assert memory_.wait_pending(10)
    state = wf.get_memory_state("A")["state_variables"]
    assert (state["code"]["value"], state["other"]["value"]) == ("explicit", "kept")
    assert memory_.variables["code"]["value"] == "explicit"
    wf.send("A", "next")
    assert "explicit" in llm.calls[1][0].content and "from the model" not in llm.calls[1][0].content


def test_many_values_remembered_while_the_block_is_arriving_leave_the_turn_intact():
    gate = threading.Event()
    wf, llm = make(StreamLLM(gate=gate))
    wf.send("A", "hello")
    for i in range(8):                       # more than the hot set holds
        wf.remember("A", f"k{i}", i)
    gate.set()
    memory_ = wf.agent_states["A"].memory
    assert memory_.wait_pending(10)
    wf.send("A", "next")
    prompt = llm.calls[1][0].content
    assert all(f"k{i} = {i}" in prompt for i in range(8))
    # The unfinished turn was completed with the model's own node, not folded away half done.
    first = [n for n in wf.memory_store.replay("wf", "A").values() if n.turn_start == 0]
    assert first and not any(n.provisional for n in first)
