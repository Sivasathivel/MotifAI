"""``seq`` edges: an op issued after another op returned to the same thread of control."""
from __future__ import annotations

import asyncio
import contextvars
import json
import threading

import pytest

from motif_ai import AgentNode, CustomLLM, ServiceNode, Workflow
from motif_ai.core import provenance_sink
from motif_ai.runtime.provenance import ProvenanceRecorder
from motif_ai.runtime.redact import build_redactor
from motif_ai.runtime.runstore import RunStore


@pytest.fixture
def rec(tmp_path):
    made = []

    def make(capture="full"):
        store = RunStore(str(tmp_path / "r.db"))
        store.begin_run(run_id="r", application_id="app", argv=["a"], code_hash="h",
                        config={}, host={})
        recorder = ProvenanceRecorder(store, "r", build_redactor(env={}), capture)
        recorder.install()
        made.append((store, recorder))
        return store
    yield make
    for store, recorder in made:
        recorder.uninstall()
        store.close()
    assert provenance_sink.current_sink() is None


def edges(store):
    assert store.flush(10)
    return {(e["op_id"], e["parent_id"]): e["kind"]
            for e in store._query("SELECT * FROM op_parents")}


def ops_by_node(store):
    assert store.flush(10)
    return {o["node_id"]: o["op_id"] for o in store._query("SELECT op_id,node_id FROM ops")}


def agents(*names):
    wf = Workflow("wf", memory=None)
    for name in names:
        AgentNode(wf, name, role="r", llm=CustomLLM(lambda p, context=None, **k: f"from {name}"))
    return wf


def test_each_op_is_after_the_one_that_returned_before_it(rec):
    store = rec()
    wf = agents("Router", "Desk", "QA")
    a = wf.send("Router", "x").call_id
    b = wf.send("Desk", "y").call_id
    c = wf.send("QA", "z").call_id
    assert edges(store) == {(b, a): "seq", (c, b): "seq"}       # the first op has no parent


def test_the_same_agent_twice_has_one_edge_not_two(rec):
    store = rec()
    wf = agents("A")
    first = wf.send("A", "1").call_id
    second = wf.send("A", "2").call_id
    assert edges(store) == {(second, first): "fifo"}            # the agent's own order says it


def test_async_calls_awaited_one_after_another_are_linked(rec):
    store = rec()
    wf = agents("A", "B")

    async def main():
        a = (await wf.send_async("A", "1")).call_id
        b = (await wf.send_async("B", "2")).call_id
        return a, b
    a, b = asyncio.run(main())
    assert edges(store) == {(b, a): "seq"}


def test_calls_that_ran_together_are_not_linked_to_each_other(rec):
    store = rec()
    wf = agents("A", "B", "C", "Before")
    before = wf.send("Before", "go").call_id

    async def main():
        return await asyncio.gather(wf.send_async("A", "1"), wf.send_async("B", "2"),
                                    wf.send_async("C", "3"))
    a, b, c = (m.call_id for m in asyncio.run(main()))
    assert edges(store) == {(a, before): "seq", (b, before): "seq", (c, before): "seq"}


def test_threads_have_their_own_thread_of_control(rec):
    store = rec()
    wf = agents("A", "B", "C", "D", "Before")
    before = wf.send("Before", "go").call_id
    out = {}

    def work(name):
        out[name] = wf.send(name, "x").call_id
    # started with the caller's context (as a pool does), each is after `before` and not after
    # the other; a bare thread starts with an empty context and has no predecessor
    inherited = [threading.Thread(target=contextvars.copy_context().run, args=(work, n))
                 for n in ("A", "B")]
    bare = [threading.Thread(target=work, args=(n,)) for n in ("C", "D")]
    for t in inherited + bare:
        t.start()
        t.join()
    assert edges(store) == {(out["A"], before): "seq", (out["B"], before): "seq"}


def test_a_service_and_the_turn_after_it(rec):
    store = rec()
    wf = agents("A")
    ServiceNode(wf, "load", lambda: [1, 2])
    ServiceNode(wf, "fmt", lambda cases: str(cases))
    cases = wf.call("load")
    text = wf.call("fmt", cases)
    turn = wf.send("A", text).call_id
    ops = ops_by_node(store)
    assert edges(store) == {(ops["fmt"], ops["load"]): "seq", (turn, ops["fmt"]): "seq"}


def test_an_async_service_marks_its_return_in_the_callers_context(rec):
    store = rec()
    wf = agents("A")

    async def fetch():
        return "data"
    ServiceNode(wf, "fetch", fetch)
    ServiceNode(wf, "plain", lambda: "x")

    async def main():
        await wf.call_async("fetch")
        await wf.call_async("plain")
        return (await wf.send_async("A", "go")).call_id
    turn = asyncio.run(main())
    ops = ops_by_node(store)
    assert edges(store) == {(ops["plain"], ops["fetch"]): "seq", (turn, ops["plain"]): "seq"}


def test_inside_a_service_the_first_op_follows_the_service_and_the_next_follows_it(rec):
    store = rec()
    wf = agents("A", "B")
    ServiceNode(wf, "both", lambda: (wf.send("A", "1").call_id, wf.send("B", "2").call_id))
    before = wf.send("A", "go").call_id
    a, b = wf.call("both")
    ops = ops_by_node(store)
    got = edges(store)
    assert got[(ops["both"], before)] == "seq"
    assert got[(a, ops["both"])] == "call"                      # made by the service
    assert got[(b, a)] == "seq"                                 # then the next one, after it
    assert (b, ops["both"]) in got and got[(b, ops["both"])] == "call"


def test_a_stream_ends_in_the_consumers_context(rec):
    store = rec()
    wf = agents("A", "B")
    first = "".join(wf.stream("A", "tell me"))
    nxt = wf.send("B", "then").call_id
    assert store.flush(10)
    ops = [o["op_id"] for o in store._query("SELECT op_id FROM ops ORDER BY seq")]
    assert first and edges(store) == {(nxt, ops[0]): "seq"}


def test_a_failed_op_is_not_a_predecessor(rec):
    store = rec()
    wf = Workflow("wf", memory=None)

    def boom(prompt, context=None, **k):
        raise RuntimeError("down")
    AgentNode(wf, "Bad", role="r", llm=CustomLLM(boom))
    AgentNode(wf, "Good", role="r", llm=CustomLLM(lambda p, context=None, **k: "ok"))
    ok = wf.send("Good", "1").call_id
    with pytest.raises(Exception):
        wf.send("Bad", "2")
    after = wf.send("Good", "3").call_id
    got = edges(store)
    assert got[(after, ok)] == "fifo"                           # the failed turn is not between them
    assert len(got) == 2                                        # (the failed one follows `ok`)


def test_no_edge_is_recorded_without_a_recorder():
    wf = agents("A", "B")
    wf.send("A", "1")
    wf.send("B", "2")
    assert provenance_sink._last_done.get() == ""               # nothing is tracked in plain mode
