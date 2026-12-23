"""A slow disk must not freeze the event loop or be waited for under an agent's lock."""

import asyncio
import json
import threading
import time

import pytest

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow
from motif_ai.core import memory
from test_memory import FakeEmbedder

DELAY = 0.3


@pytest.fixture(autouse=True)
def fake_default_embedder(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


class Model:
    supports_streaming = False

    def __init__(self):
        self.n = 0
        self.recall = False

    def __call__(self, prompt, context=None, **kw):
        self.n += 1
        if self.recall and "do not ask for notes again" not in str(context).lower():
            return "<motif_recall>earlier</motif_recall>"
        return "ok <motif_state>" + json.dumps({"summary": f"summary {self.n}"}) + "</motif_state>"


def build(**config):
    model = Model()
    wf = Workflow("w", memory=MemoryConfig(durable=False, **config))
    AgentNode(wf, "A", role="r", llm=CustomLLM(model))
    return wf, model


def slow_commits(monkeypatch, store, delay=DELAY):
    real = store.commit

    def commit(*args, **kwargs):
        time.sleep(delay)
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "commit", commit)
    return real


async def longest_stall(work):
    worst, done = [0.0], False

    async def tick():
        last = time.perf_counter()
        while not done:
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            worst[0], last = max(worst[0], now - last), now

    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0.02)
    result = await work
    done = True
    await ticker
    return worst[0], result


@pytest.mark.parametrize("recall", [False, True])
def test_send_async_does_not_freeze_the_event_loop(monkeypatch, recall):
    wf, model = build()
    wf.send("A", "first")
    model.recall = recall
    slow_commits(monkeypatch, wf.memory_store)
    stall, reply = asyncio.run(longest_stall(wf.send_async("A", "second")))
    assert reply.content == "ok" and stall < DELAY / 2
    assert [m.content for m in wf.get_history("A")][-2:] == ["second", "ok"]


def test_stream_async_does_not_freeze_the_event_loop(monkeypatch):
    class Streams:
        supports_streaming = True

        def stream_chat(self, messages, **kwargs):
            yield "ok "
            yield '<motif_state>{"summary": "s"}</motif_state>'

    wf = Workflow("w", memory=MemoryConfig(durable=False))
    AgentNode(wf, "A", role="r", llm=Streams())
    wf.send("A", "first")
    wf.agent_states["A"].memory.wait_pending(10)
    slow_commits(monkeypatch, wf.memory_store)

    async def read():
        return [piece async for piece in wf.stream_async("A", "second")]

    stall, pieces = asyncio.run(longest_stall(read()))
    assert "".join(pieces).strip() == "ok" and stall < DELAY / 2
    assert [m.content for m in wf.get_history("A")][-2:] == ["second", "ok"]


def quiet():
    return MaintenanceConfig(interval=600)              # passes run only when a test asks


def test_maintenance_does_not_hold_the_agent_lock_while_it_writes(monkeypatch):
    wf, _ = build(maintenance=quiet())
    for i in range(8):
        wf.send("A", f"turn {i}")
    agent = wf.agent_states["A"].memory
    slow_commits(monkeypatch, wf.memory_store, 1.0)
    writer = threading.Thread(target=agent.persist_folds)
    writer.start()
    time.sleep(0.2)
    assert writer.is_alive()
    start = time.perf_counter()
    agent.live_nodes()
    waited = time.perf_counter() - start
    writer.join(10)
    assert waited < 0.3  # a stall of 1 s: waiting for it would take over 1 s


def test_what_is_folded_while_maintenance_writes_is_stored_in_the_right_order(monkeypatch):
    wf, _ = build(maintenance=quiet())
    for i in range(8):
        wf.send("A", f"turn {i}")
    agent, store = wf.agent_states["A"].memory, wf.memory_store
    writing, release = threading.Event(), threading.Event()
    real = store.commit

    def held(*args, **kwargs):
        if threading.current_thread().name == "writer":
            writing.set()
            assert release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "commit", held)
    writer = threading.Thread(target=agent.persist_folds, name="writer")
    writer.start()
    assert writing.wait(5)
    for i in range(8, 14):                              # folds the node that is being written
        wf.send("A", f"turn {i}")
    release.set()
    writer.join(10)
    wf.run_maintenance()

    stored = store.replay("w", "A")
    live = {n.node_id: n for n in agent.live_nodes()}
    assert {i for i, n in stored.items() if n.status != "merged"} == set(live)
    for node_id, node in live.items():
        assert (stored[node_id].summary, stored[node_id].turn_start, stored[node_id].turn_end) \
            == (node.summary, node.turn_start, node.turn_end)
    assert agent._marks == [] and not agent._dirty


def test_a_send_that_folds_the_note_being_written_loses_nothing(monkeypatch):
    """The older notes are folded into a target while it is on its way to disk."""
    wf, _ = build(maintenance=quiet())
    wf.send("A", "turn 0")
    agent, store = wf.agent_states["A"].memory, wf.memory_store
    # The test drives the passes itself.  The daemon's own pass (it takes a turn whenever the
    # agent is behind) could otherwise fold the old nodes first, so that the writer has nothing
    # to write, or write the fold marks while the writer is still in the middle of its commit
    # (a pass of its own holds the maintenance lock; the writer here does not): on a loaded
    # machine either made this test fail now and then.
    agent._maintenance_closed = True
    agent._merging = False                              # so that sends leave nodes to fold
    wf.remember("A", "code", "QZ-1")
    for i in range(1, 8):
        wf.send("A", f"turn {i}")
    writing, release = threading.Event(), threading.Event()
    real = store.commit

    def held(*args, **kwargs):
        if threading.current_thread().name == "writer":
            writing.set()
            assert release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "commit", held)
    writer = threading.Thread(target=lambda: agent._fold_departed(store, quiet()), name="writer")
    writer.start()
    assert writing.wait(5)
    agent._merging = True
    for i in range(8, 12):
        wf.send("A", f"turn {i}")
    release.set()
    writer.join(10)
    wf.run_maintenance()

    live = {n.node_id: n for n in agent.live_nodes()}
    stored = store.replay("w", "A")
    assert {i for i, n in stored.items() if n.status != "merged"} == set(live)
    assert min(n.turn_start for n in live.values()) == 0
    assert any(n.state_variables.get("code", {}).get("value") == "QZ-1" for n in live.values())
