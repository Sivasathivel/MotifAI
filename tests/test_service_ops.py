"""Service-node calls as recorded ops (FR-APP-05, T-APP-05)."""
from __future__ import annotations

import asyncio
import contextvars
import json

import pytest

from motif_ai import AgentNode, CustomLLM, ServiceNode, Workflow
from motif_ai.core import provenance_sink
from motif_ai.core.exceptions import WorkflowError
from motif_ai.core.observability import bind_call
from motif_ai.runtime.provenance import ProvenanceRecorder
from motif_ai.runtime.redact import build_redactor
from motif_ai.runtime.runstore import BLOB_LIMIT, RunStore

CANARY = "canary-5d2e8a7c91b4"
ENV = {"OPENAI_API_KEY": CANARY}


@pytest.fixture
def rec(tmp_path):
    made = []

    def make(capture="full"):
        store = RunStore(str(tmp_path / "r.db"))
        store.begin_run(run_id="r", application_id="app", argv=["a"], code_hash="h",
                        config={}, host={})
        recorder = ProvenanceRecorder(store, "r", build_redactor(env=ENV), capture)
        recorder.install()
        made.append((store, recorder))
        return store, recorder
    yield make
    for store, recorder in made:
        recorder.uninstall()
        store.close()
    assert provenance_sink.current_sink() is None


def rows(store, table, where="1=1"):
    assert store.flush(10)
    return store._query(f"SELECT * FROM {table} WHERE {where} ORDER BY rowid")


def workflow(**services):
    wf = Workflow("wf", memory=None)
    for name, fn in services.items():
        ServiceNode(wf, name, fn)
    return wf


# -- plain mode --------------------------------------------------------------------------------
def test_call_without_the_runtime_just_returns_the_result():
    wf = workflow(add=lambda a, b=0: a + b)
    assert provenance_sink.current_sink() is None
    assert wf.call("add", 2, b=3) == 5
    assert wf.nodes["add"].execute(wf, 1, b=1) == 2


def test_call_to_an_unknown_name_names_the_services():
    wf = workflow(add=lambda: 1)
    AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **k: "x"))
    with pytest.raises(WorkflowError, match=r"'nope'.*\['add'\]"):
        wf.call("nope")
    with pytest.raises(WorkflowError, match="not a service"):
        wf.call("A")


def test_a_coroutine_function_needs_call_async():
    async def fetch():
        return 1
    wf = workflow(fetch=fetch)
    with pytest.raises(WorkflowError, match="call_async"):
        wf.call("fetch")


# -- recording ---------------------------------------------------------------------------------
def test_a_call_is_an_op_with_inputs_outputs_and_node_identity(rec):
    store, _ = rec()
    wf = workflow(add=lambda a, b=0: {"sum": a + b})
    assert wf.call("add", 2, b=3) == {"sum": 5}
    op, = rows(store, "ops")
    assert (op["kind"], op["workflow_id"], op["node_id"], op["agent_id"]) == \
        ("service", "wf", "add", None)
    assert op["state"] == "completed" and op["ended"] >= op["started"]
    assert op["cpu_time_s"] is not None and op["cpu_basis"] == "thread_time"
    io, = rows(store, "service_io")
    assert (io["op_id"], io["workflow_id"], io["node_id"]) == (op["op_id"], "wf", "add")
    assert json.loads(io["inputs"]) == {"args": [2], "kwargs": {"b": 3}}
    assert json.loads(io["outputs"]) == {"sum": 5}


def test_direct_execute_is_recorded_too(rec):
    store, _ = rec()
    wf = workflow(add=lambda a: a + 1)
    assert wf.nodes["add"].execute(wf, 1) == 2
    op, = rows(store, "ops")
    assert op["kind"] == "service" and op["node_id"] == "add"


def test_an_error_is_recorded_typed_and_still_raised(rec):
    store, _ = rec()

    def boom(x):
        raise ValueError(f"bad {x}")
    wf = workflow(boom=boom)
    with pytest.raises(ValueError, match="bad 7"):
        wf.call("boom", 7)
    op, = rows(store, "ops")
    assert op["state"] == "failed"
    assert json.loads(op["error_json"]) == {"type": "ValueError", "message": "bad 7",
                                            "module": "builtins", "qualname": "ValueError",
                                            "args": ["bad 7"]}      # enough to raise it again (replay)
    io, = rows(store, "service_io")
    assert json.loads(io["inputs"]) == {"args": [7], "kwargs": {}}
    assert io["outputs"] is None


def test_secrets_are_redacted_in_inputs_outputs_and_errors(rec):
    store, _ = rec()

    def echo(token):
        if token == "raise":
            raise RuntimeError(f"leak {CANARY}")
        return f"got {token}"
    wf = workflow(echo=echo)
    wf.call("echo", CANARY)
    with pytest.raises(RuntimeError):
        wf.call("echo", "raise")
    assert store.flush(10)
    for table in ("ops", "service_io"):
        assert CANARY not in json.dumps([dict(r) for r in rows(store, table)])


def test_refs_capture_keeps_no_values(rec):
    store, _ = rec("refs")

    def boom(x):
        raise ValueError("secret detail")
    wf = workflow(boom=boom, up=lambda text: text.upper())
    wf.call("up", "private text")
    with pytest.raises(ValueError):
        wf.call("boom", "private text")
    everything = json.dumps([dict(r) for t in ("ops", "service_io") for r in rows(store, t)])
    assert "private text" not in everything and "PRIVATE TEXT" not in everything
    assert "secret detail" not in everything
    assert json.loads(rows(store, "ops", "node_id='boom'")[0]["error_json"]) == {"type": "ValueError"}
    shape = json.loads(rows(store, "service_io", "node_id='up'")[0]["inputs"])
    assert shape == {"args": ["str"], "kwargs": {}}


def test_values_that_are_not_json_are_stored_lossy(rec):
    store, _ = rec()
    wf = workflow(make=lambda: object())
    wf.call("make")
    out = json.loads(rows(store, "service_io")[0]["outputs"])
    assert "_lossy" in out


def test_a_large_output_goes_to_a_blob(rec):
    store, _ = rec()
    wf = workflow(big=lambda: "x" * (BLOB_LIMIT + 10))
    wf.call("big")
    out = rows(store, "service_io")[0]["outputs"]
    assert out.startswith("blob:") or out.startswith("sha256:") or ":" in out[:12]
    assert len(out) < 200
    assert len(store.read_blob(out)) > BLOB_LIMIT


def test_a_call_inside_an_op_has_it_as_parent(rec):
    store, _ = rec()
    wf = workflow(add=lambda: 1)

    def inside_a_turn():
        bind_call(None, "trace", "agent-span-1")    # as inside an agent turn or its tool
        wf.call("add")
    contextvars.copy_context().run(inside_a_turn)
    op, = rows(store, "ops")
    parent, = rows(store, "op_parents")
    assert (parent["op_id"], parent["parent_id"], parent["kind"]) == \
        (op["op_id"], "agent-span-1", "call")


def test_a_call_outside_any_op_has_only_the_op_before_it_as_parent(rec):
    store, _ = rec()
    wf = workflow(add=lambda: 1)
    wf.call("add")
    wf.call("add")
    first, second = rows(store, "ops")
    assert [(e["op_id"], e["parent_id"], e["kind"]) for e in rows(store, "op_parents")] == \
        [(second["op_id"], first["op_id"], "seq")]               # none for the first
    assert [first["seq"], second["seq"]] == [1, 2]


# -- async -------------------------------------------------------------------------------------
def test_call_async_runs_a_plain_function_off_the_loop_and_records_it(rec):
    store, _ = rec()
    import threading
    seen = {}

    def work(x):
        seen["thread"] = threading.current_thread()
        return x * 2
    wf = workflow(work=work)

    async def main():
        return await wf.call_async("work", 4)
    assert asyncio.run(main()) == 8
    assert seen["thread"] is not threading.main_thread()
    op, = rows(store, "ops")
    assert op["kind"] == "service" and op["state"] == "completed"
    assert json.loads(rows(store, "service_io")[0]["outputs"]) == 8


def test_call_async_awaits_a_coroutine_function_and_counts_its_cpu(rec):
    store, _ = rec()

    async def work(n):
        await asyncio.sleep(0.01)
        return sum(i * i for i in range(n))
    wf = workflow(work=work)
    assert asyncio.run(wf.call_async("work", 200_000)) == sum(i * i for i in range(200_000))
    op, = rows(store, "ops")
    assert op["state"] == "completed" and op["cpu_time_s"] > 0
    assert op["cpu_time_s"] < op["ended"] - op["started"] + 0.05


def test_call_async_error_is_recorded_and_raised(rec):
    store, _ = rec()

    async def boom():
        raise KeyError("k")
    wf = workflow(boom=boom)
    with pytest.raises(KeyError):
        asyncio.run(wf.call_async("boom"))
    op, = rows(store, "ops")
    assert op["state"] == "failed"
    assert json.loads(op["error_json"])["type"] == "KeyError"


def test_concurrent_calls_get_their_own_ops(rec):
    store, _ = rec()

    async def work(i):
        await asyncio.sleep(0.01)
        return i
    wf = workflow(work=work)

    async def main():
        return await asyncio.gather(*(wf.call_async("work", i) for i in range(5)))
    assert asyncio.run(main()) == [0, 1, 2, 3, 4]
    ops = rows(store, "ops")
    assert len({o["op_id"] for o in ops}) == 5 and all(o["state"] == "completed" for o in ops)
    assert len(rows(store, "service_io")) == 5


# -- a failing recorder never fails the call ---------------------------------------------------
def test_a_failing_recorder_does_not_fail_the_call(rec):
    store, recorder = rec()

    def broken(*a, **k):
        raise RuntimeError("recorder bug")
    recorder.begin_op = broken
    wf = workflow(add=lambda: 41 + 1)
    assert wf.call("add") == 42


# -- ops made by a service ---------------------------------------------------------------------
def test_a_turn_sent_by_a_service_has_the_service_call_as_parent(rec):
    store, _ = rec()
    wf = workflow()
    AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **k: "ok"))
    ServiceNode(wf, "ask", lambda: wf.send("A", "hello").content)
    ServiceNode(wf, "outer", lambda: wf.call("ask"))
    assert wf.call("outer") == "ok"
    ops = {o["node_id"]: o for o in rows(store, "ops")}
    edges = {(p["op_id"], p["parent_id"]): p["kind"] for p in rows(store, "op_parents")}
    assert edges == {(ops["ask"]["op_id"], ops["outer"]["op_id"]): "call",
                     (ops["A"]["op_id"], ops["ask"]["op_id"]): "call"}


def test_a_turn_sent_by_an_async_service_has_the_service_call_as_parent(rec):
    store, _ = rec()
    wf = workflow()
    AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **k: "ok"))

    async def ask():
        return (await wf.send_async("A", "hello")).content
    ServiceNode(wf, "ask", ask)
    assert asyncio.run(wf.call_async("ask")) == "ok"
    ops = {o["node_id"]: o for o in rows(store, "ops")}
    edge, = rows(store, "op_parents")
    assert (edge["op_id"], edge["parent_id"], edge["kind"]) == \
        (ops["A"]["op_id"], ops["ask"]["op_id"], "call")


def test_the_scope_ends_with_the_call(rec):
    store, _ = rec()
    wf = workflow(noop=lambda: 1)
    AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **k: "ok"))
    noop = wf.call("noop") and rows(store, "ops")[0]["op_id"]
    later = wf.send("A", "later")
    edges = [(e["op_id"], e["parent_id"], e["kind"]) for e in rows(store, "op_parents")]
    assert edges == [(later.call_id, noop, "seq")]                  # after it, not made by it
