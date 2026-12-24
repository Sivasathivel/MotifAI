"""The provenance recorder (FR-OBS-02..05, T-OBS-02, T-OBS-03) and the SDK's sink contract."""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time

import pytest

from motif_ai import AgentNode, CustomLLM, MemoryConfig, Workflow
from motif_ai.core import memory, provenance_sink
from motif_ai.core.llm import Message
from motif_ai.core.observability import (
    LLMRequestEnd, LLMRequestStart, LLMRetry, ToolCallEnd, ToolCallStart, _safe_emit, current_call)
from motif_ai.core.provenance_sink import CpuAccount, cpu_timed
from motif_ai.runtime import runstore
from motif_ai.runtime.provenance import ProvenanceRecorder
from motif_ai.runtime.redact import build_redactor
from motif_ai.runtime.runstore import RunStore
from test_memory import FakeEmbedder

CANARY = "canary-5d2e8a7c91b4"
ENV = {"OPENAI_API_KEY": CANARY}


@pytest.fixture(autouse=True)
def _fake_embedder(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


@pytest.fixture
def rec(tmp_path):
    made = []

    def make(capture="full", env=ENV, name="r.db"):
        store = RunStore(str(tmp_path / name))
        store.begin_run(run_id="r", application_id="app", argv=["a"], code_hash="h",
                        config={}, host={})
        recorder = ProvenanceRecorder(store, "r", build_redactor(env=env), capture)
        recorder.install()
        made.append((store, recorder))
        return store, recorder
    yield make
    for store, recorder in made:
        recorder.uninstall()
        store.close()
    assert provenance_sink.current_sink() is None


class _NoWriter:
    def join(self, timeout=None):
        pass


def settle(store, recorder=None):
    assert store.flush(10)


def rows(store, table, where="1=1", order="seq"):
    cols = {"ops": "seq"}.get(table, "rowid")
    return store._query(f"SELECT * FROM {table} WHERE {where} ORDER BY {cols}")


def context_of(store, row):
    """The messages of a turn's first request, read back through ``run_messages``."""
    bodies = {m["sha256"]: m["body"] for m in rows(store, "run_messages")}
    out = []
    for sha in json.loads(row["context_json"])["messages"]:
        body = bodies[sha]
        out.append(json.loads(store.read_blob(body)))
    return out


def workflow(reply=None, **config):
    options = dict(durable=False, min_similarity=None, hot_node_cap=2, retrieval_limit=3)
    options.update(config)
    counter = {"n": 0}

    def generate(prompt, context=None, **kw):
        counter["n"] += 1
        if reply:
            return reply(prompt, counter["n"])
        return "ok <motif_state>" + json.dumps({"summary": f"s{counter['n']}", "topic": "t"}) + "</motif_state>"

    wf = Workflow("wf", memory=MemoryConfig(**options))
    AgentNode(wf, "A", role="the role", llm=CustomLLM(generate))
    return wf


# -- ops and parents ---------------------------------------------------------------------------
def test_a_turn_is_an_op_with_start_end_and_a_fifo_chain(rec):
    store, _ = rec()
    wf = workflow()
    first = wf.send("A", "tariff on steel")
    second = wf.send("A", "and aluminium", "episode-step-9")
    settle(store)
    ops = rows(store, "ops")
    assert [o["op_id"] for o in ops] == [first.call_id, second.call_id]
    assert [o["seq"] for o in ops] == [1, 2]
    assert all(o["state"] == "completed" and o["kind"] == "send" and o["workflow_id"] == "wf"
               and o["agent_id"] == "A" and o["ended"] >= o["started"] for o in ops)
    parents = {(p["op_id"], p["parent_id"], p["kind"]) for p in rows(store, "op_parents")}
    assert parents == {(second.call_id, first.call_id, "fifo"),
                       (second.call_id, "episode-step-9", "episode")}
    wf.close_sync()


def test_a_failed_turn_is_recorded_with_its_error_redacted(rec):
    store, _ = rec()

    def boom(prompt, n):
        raise RuntimeError(f"bad key {CANARY}")
    wf = workflow(reply=boom)
    with pytest.raises(RuntimeError):
        wf.send("A", "hello")
    settle(store)
    op = rows(store, "ops")[0]
    error = json.loads(op["error_json"])
    assert op["state"] == "failed" and error["type"] == "RuntimeError"
    assert CANARY not in op["error_json"] and "[REDACTED:OPENAI_API_KEY]" in error["message"]
    wf.close_sync()


# -- turn provenance -----------------------------------------------------------------------------
def talk(wf, count=5):
    last = None
    for i, topic in enumerate(["tariff on steel", "shipping schedule", "customs paperwork",
                               "refund policy", "warehouse audit"][:count]):
        last = wf.send("A", f"turn {i}: {topic}")
        wf.agent_states["A"].memory.wait_pending(10)
        wf.memory_store.wait_for_embeddings(10)         # a slow runner has not embedded yet
    return last


def test_full_capture_records_prompt_context_shown_retrieval_and_usage(rec):
    store, _ = rec()
    wf = workflow()
    last = talk(wf)
    wf.send("A", "what about the tariff on steel?")
    settle(store)
    row = rows(store, "turn_provenance")[-1]
    assert "the role" in row["system_prompt"]
    context = context_of(store, row)
    assert context[-1]["role"] == "user" and "tariff on steel" in context[-1]["content"]
    shown = json.loads(row["shown_json"])
    assert shown["shown"] and all({"node_id", "version", "kind"} <= set(n) for n in shown["shown"])
    retrieval = json.loads(row["retrieval_json"])
    assert retrieval and retrieval[0]["phase"] == "pre" and retrieval[0]["hits"]
    assert row["turn"] and row["conversation_id"] and row["call_id"] == row["op_id"]
    assert set(json.loads(row["usage_json"])) >= {"prompt_tokens", "completion_tokens"}
    assert last.call_id in {o["op_id"] for o in rows(store, "ops")}
    wf.close_sync()


def test_refs_capture_keeps_ids_and_scores_but_no_text(rec):
    store, _ = rec("refs")
    wf = workflow()
    talk(wf)
    wf.send("A", "what about the tariff on steel? " + CANARY)
    settle(store)
    row = rows(store, "turn_provenance")[-1]
    assert row["system_prompt"] is None and row["context_json"] is None
    retrieval = json.loads(row["retrieval_json"])
    assert retrieval and all("query" not in r for r in retrieval) and retrieval[0]["hits"]
    assert json.loads(row["shown_json"])["shown"]
    op = rows(store, "ops")[-1]
    assert op["state_json"] is None
    dump = json.dumps([rows(store, t) for t in ("ops", "turn_provenance")], default=str)
    assert "turn 0" not in dump and "the role" not in dump        # no prompt or input text
    assert CANARY not in dump
    wf.close_sync()


def test_a_secret_never_reaches_the_store_by_any_column(rec):
    """T-OBS-02: a canary in the input, the prompt, the state and an error."""
    store, _ = rec()
    wf = workflow()
    wf.state["token"] = f"Bearer {CANARY}"
    wf.state["plain"] = CANARY
    wf.send("A", f"my key is {CANARY} please remember")
    wf.agent_states["A"].memory.wait_pending(10)
    wf.send("A", f"again {CANARY}")
    settle(store)
    for table in ("ops", "op_parents", "turn_provenance", "run_blobs", "run_messages"):
        assert CANARY not in json.dumps(rows(store, table), default=str), table
    assert any("[REDACTED:OPENAI_API_KEY]" in m["body"] for m in rows(store, "run_messages"))
    wf.close_sync()


def test_without_memory_there_is_an_op_but_no_prompt(rec):
    store, _ = rec()
    wf = Workflow("plain", memory=None)
    AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **k: "hi"))
    wf.send("A", "x")
    settle(store)
    assert len(rows(store, "ops")) == 1
    turn, = rows(store, "turn_provenance")             # the input and the reply (replay needs them)...
    assert json.loads(turn["phases_json"])["input"] == "x" and turn["reply_text"] == "hi"
    assert not turn["system_prompt"]                   # ...but no prompt was built
    wf.close_sync()


# -- model requests and tools (FR-OBS-04) ---------------------------------------------------------
class EventLLM(CustomLLM):
    """Reports requests and tool calls the way the real client does, through the call's hook."""

    def __init__(self, plan):
        super().__init__(lambda prompt, context=None, **kw: self.generate(prompt))
        self.plan = plan          # list of ("req", attempts...) / ("tool", name)

    def _emit(self, event):
        call = current_call()
        event.trace_id, event.span_id = call.trace_id, call.span_id
        _safe_emit(call.hook, event)

    def generate(self, prompt, context=None, **kwargs):
        for step in self.plan:
            if step[0] == "req":
                for attempt in range(step[1]):
                    self._emit(LLMRequestStart(endpoint="https://user:pw@api.example.com:8443/v1/chat",
                                               model="m1", attempt=attempt))
                    if attempt < step[1] - 1:
                        self._emit(LLMRetry(attempt=attempt, status_code=429, reason="rate limit",
                                            delay_s=0.1))
                self._emit(LLMRequestEnd(endpoint="e", model="m1", attempt=step[1] - 1,
                                         status_code=200, latency_s=0.5, prompt_tokens=10,
                                         completion_tokens=5, finish_reason="stop"))
            else:
                call = current_call()
                start = ToolCallStart(tool_name=step[1], arguments_preview=f'{{"q": "{CANARY}"}}')
                start.trace_id, start.span_id, start.parent_span_id = call.trace_id, "tool-" + step[1], call.span_id
                _safe_emit(call.hook, start)
                end = ToolCallEnd(tool_name=step[1], latency_s=0.2, is_error=False, result_preview="done")
                end.trace_id, end.span_id, end.parent_span_id = call.trace_id, "tool-" + step[1], call.span_id
                _safe_emit(call.hook, end)
        return "ok"


def test_every_model_request_has_an_attempt_and_a_reason(rec):
    store, _ = rec()
    wf = Workflow("wf", memory=None)
    AgentNode(wf, "A", role="r", llm=EventLLM([("req", 2), ("tool", "search"), ("req", 1)]))
    wf.send("A", "go")
    settle(store)
    op = rows(store, "ops")[0]
    assert op["state"] == "completed"
    wf.close_sync()
    # without memory there is no turn row: check the same events through a memory workflow
    store2, _ = rec(name="r2.db")
    wf2 = Workflow("wf2", memory=MemoryConfig(durable=False, min_similarity=None))
    AgentNode(wf2, "A", role="r", llm=EventLLM([("req", 2), ("tool", "search"), ("req", 1)]))
    wf2.send("A", "go")
    settle(store2)
    row = rows(store2, "turn_provenance")[0]
    requests = json.loads(row["model_json"])
    assert [(r["reason"], r["attempt"]) for r in requests] == [
        ("first", 0), ("retry 1", 1), ("tool-loop 1", 0)]
    assert all(r["endpoint_host"] == "api.example.com" for r in requests)
    assert "pw" not in row["model_json"] and "8443" not in row["model_json"]
    assert requests[0]["retry_reason"] == "rate limit" and requests[1]["status"] == 200
    tools = json.loads(row["phases_json"])["tools"]
    assert tools[0]["name"] == "search" and tools[0]["latency_s"] == 0.2
    assert CANARY not in row["phases_json"]
    wf2.close_sync()


def test_a_hook_of_the_workflow_still_gets_each_event_once(rec):
    store, _ = rec()
    seen = []

    class Hook:
        def on_event(self, event):
            seen.append(event.event_type)
    wf = Workflow("wf", memory=None, observability=Hook())
    AgentNode(wf, "A", role="r", llm=EventLLM([("req", 1)]))
    wf.send("A", "go")
    assert seen.count("llm_request_start") == 1 and seen.count("agent_call_end") == 1
    wf.close_sync()


# -- state snapshot (FR-OBS-05) ----------------------------------------------------------------
def test_state_and_beliefs_are_snapshotted_with_unserialisable_parts_noted(rec):
    store, _ = rec()
    wf = workflow()
    wf.state["n"] = 3
    wf.state["thing"] = object()
    wf.beliefs.observe("k", "v", confidence=0.9)
    wf.send("A", "hi")
    settle(store)
    snap = json.loads(rows(store, "ops")[0]["state_json"])
    assert snap["state"]["n"] == 3 and "not serialisable" in snap["state"]["thing"]
    assert "k" in json.dumps(snap["beliefs"])
    wf.close_sync()


def test_a_large_state_is_cut_down_to_a_note(rec):
    store, recorder = rec()
    wf = workflow()
    wf.state["big"] = "x" * 200_000
    wf.send("A", "hi")
    settle(store)
    snap = json.loads(rows(store, "ops")[0]["state_json"])
    assert snap["_truncated"] and "big" in snap["keys"] and recorder.snapshots_skipped == 1
    wf.close_sync()


def test_the_snapshot_is_taken_when_the_turn_ends_not_later(rec):
    store, _ = rec()
    wf = workflow()
    wf.state["v"] = 1
    wf.send("A", "hi")
    wf.state["v"] = 2
    settle(store)
    assert json.loads(rows(store, "ops")[0]["state_json"])["state"]["v"] == 1
    wf.close_sync()


# -- blobs --------------------------------------------------------------------------------------
def test_a_value_over_64_kib_is_a_blob_stored_once_and_cleaned_with_its_run(rec):
    store, _ = rec()
    wf = workflow()
    big = "word " * 30_000
    wf.send("A", big)
    wf.agent_states["A"].memory.wait_pending(10)
    wf.send("A", big)
    settle(store)
    # the context is the ids of its messages; the big one is a blob, and it is recorded once
    refs = [m["body"] for m in rows(store, "run_messages")
            if m["body"].startswith(runstore.BLOB_PREFIX)]
    assert 1 <= len(refs) <= 2 and len(refs) == len(set(refs))     # (the input, with and without the reminder)
    text = store.read_blob(refs[0])
    assert "word word" in text and len(text) > runstore.BLOB_LIMIT
    assert all(len(r["context_json"]) < 2000 for r in rows(store, "turn_provenance"))
    used = {r["sha256"] for r in rows(store, "run_blobs")}
    assert used and set(os.listdir(store.blob_dir)) >= used
    # a blob nobody refers to goes once it is old enough; a referenced one stays
    stray = os.path.join(store.blob_dir, "f" * 64)
    open(stray, "w").write("x")
    store.prune(100)
    assert os.path.exists(stray)                                    # too young: may be in use
    old = time.time() - runstore.BLOB_GRACE_S - 5
    os.utime(stray, (old, old))
    store.prune(100)
    assert not os.path.exists(stray)
    assert set(os.listdir(store.blob_dir)) >= used
    store.finish_run("r", "completed", 0)
    store.prune(0)
    assert not os.listdir(store.blob_dir) or all(
        time.time() - os.path.getmtime(os.path.join(store.blob_dir, n)) < runstore.BLOB_GRACE_S
        for n in os.listdir(store.blob_dir))
    wf.close_sync()


def test_read_blob_rejects_a_path_and_passes_plain_text():
    store = RunStore(os.path.join(os.environ["MOTIF_AI_DATA_DIR"], "b.db"))
    assert store.read_blob("plain") == "plain"
    with pytest.raises(OSError):
        store.read_blob(runstore.BLOB_PREFIX + "../../etc/passwd")
    store.close()


# -- CPU time (TD-1) ------------------------------------------------------------------------------
def busy(seconds):
    end = time.thread_time() + seconds
    while time.thread_time() < end:
        pass


def test_cpu_timed_counts_the_steps_of_a_coroutine_not_the_waiting_or_other_tasks():
    async def work(seconds):
        busy(seconds)
        await asyncio.sleep(0.05)               # not CPU
        busy(seconds)
        return "done"

    async def main():
        a, b = CpuAccount(), CpuAccount()
        results = await asyncio.gather(cpu_timed(work(0.05), a), cpu_timed(work(0.05), b))
        return results, a.seconds, b.seconds
    results, a, b = asyncio.run(main())
    assert results == ["done", "done"]
    for seconds in (a, b):
        assert 0.09 <= seconds <= 0.2            # ~0.1 each: not 0.2, and the sleep is not counted


def test_cpu_timed_passes_exceptions_and_cancellation_through():
    async def fails():
        busy(0.01)
        raise ValueError("x")

    async def waits():
        await asyncio.sleep(10)

    async def main():
        account = CpuAccount()
        with pytest.raises(ValueError):
            await cpu_timed(fails(), account)
        assert account.seconds > 0
        task = asyncio.create_task(cpu_timed(waits(), CpuAccount()))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(main())


def test_work_sent_to_the_executors_counts_towards_the_op(rec):
    store, _ = rec()

    def generate(prompt, context=None, **kw):
        busy(0.2)
        return "ok"
    wf = Workflow("wf", memory=None)
    AgentNode(wf, "A", role="r", llm=CustomLLM(generate))
    asyncio.run(wf.send_async("A", "x"))
    settle(store)
    op = rows(store, "ops")[0]
    assert op["kind"] == "send_async" and op["cpu_basis"] == "thread_time"
    assert 0.18 <= op["cpu_time_s"] <= 0.6
    wf.close_sync()


def test_a_sync_send_counts_its_own_thread(rec):
    store, _ = rec()

    def generate(prompt, context=None, **kw):
        busy(0.15)
        return "ok"
    wf = Workflow("wf", memory=None)
    AgentNode(wf, "A", role="r", llm=CustomLLM(generate))
    wf.send("A", "x")
    settle(store)
    assert 0.14 <= rows(store, "ops")[0]["cpu_time_s"] <= 0.5
    wf.close_sync()


# -- streams --------------------------------------------------------------------------------------
def test_streamed_turns_are_ops_too_and_late_usage_updates_the_row(rec):
    from test_workflow_streaming import make
    store, _ = rec()
    wf, _llm = make()
    reply = "".join(wf.stream("A", "tell me"))
    assert reply
    wf.agent_states["A"].memory.wait_pending(10)
    wf2, _ = make()
    async def go():
        return [p async for p in wf2.stream_async("A", "again")]
    assert asyncio.run(go())
    wf2.agent_states["A"].memory.wait_pending(10)
    settle(store)
    kinds = [o["kind"] for o in rows(store, "ops")]
    assert kinds == ["stream", "stream_async"] and all(
        o["state"] == "completed" for o in rows(store, "ops"))
    usage = json.loads(rows(store, "turn_provenance")[0]["usage_json"])
    assert usage.get("complete") is True and usage["state_usable"] is True
    for row in rows(store, "turn_provenance"):          # the node the block finally wrote
        written = json.loads(row["written_json"])
        assert written["node_id"] and written["provisional"] is False and row["reply_text"]
    wf.close_sync()
    wf2.close_sync()


# -- concurrency and the app is never harmed ---------------------------------------------------------
def test_many_threads_get_unique_ordered_ops(rec):
    store, _ = rec()
    wf = workflow()

    def work():
        for _ in range(15):
            wf.send("A", "go")
    threads = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    settle(store)
    ops = rows(store, "ops")
    assert len(ops) == 90 and sorted(o["seq"] for o in ops) == list(range(1, 91))
    assert all(o["state"] == "completed" for o in ops)
    wf.close_sync()


def test_a_dead_store_does_not_fail_or_slow_the_application(rec):
    """T-OBS-03: unavailable store; the turns complete and the loss is counted."""
    store, recorder = rec()
    store._conn.close()
    store.available = False
    wf = workflow()
    started = time.monotonic()
    for _ in range(20):
        wf.send("A", "go")
    assert time.monotonic() - started < 5
    assert store.dropped >= 20
    assert recorder.summary()["complete"] is False
    wf.close_sync()


def test_a_failing_write_is_retried_then_counted_and_the_app_continues(rec, monkeypatch):
    store, recorder = rec()
    monkeypatch.setattr(runstore, "WRITE_ATTEMPTS", 1)
    real = store._conn
    import apsw

    class Broken:
        def __getattr__(self, name):
            return getattr(real, name)

        def __enter__(self):
            raise apsw.Error("disk I/O error")

        def __exit__(self, *a):
            return False
    store._conn = Broken()
    wf = workflow()
    for _ in range(5):
        wf.send("A", "go")
    store.flush(10)
    assert store.dropped >= 5 and store.available            # one bad batch does not stop recording
    store._conn = real
    wf.send("A", "after")
    settle(store)
    assert any(o["state"] == "completed" for o in rows(store, "ops"))
    wf.close_sync()


def test_a_store_that_keeps_failing_stops_recording_and_the_app_continues(rec, monkeypatch):
    store, _ = rec()
    monkeypatch.setattr(runstore, "WRITE_ATTEMPTS", 1)
    monkeypatch.setattr(runstore, "DISABLE_AFTER", 2)
    monkeypatch.setattr(store, "_write", lambda statements: False)
    wf = workflow()
    for _ in range(6):
        wf.send("A", "go")
        store.flush(5)
    assert not store.available
    assert wf.send("A", "still works").content
    wf.close_sync()


def test_a_record_that_cannot_be_built_is_counted_not_raised(rec, monkeypatch):
    store, recorder = rec()
    monkeypatch.setattr(recorder, "_end_rows", lambda *a, **k: 1 / 0)
    wf = workflow()
    wf.send("A", "go")
    settle(store)
    assert store.failed_jobs == 1 and store.dropped == 1 and store.available
    wf.close_sync()


def test_a_recorder_that_raises_never_reaches_the_application(rec, monkeypatch):
    store, recorder = rec()

    def raises(*a, **k):
        raise RuntimeError("recorder bug")
    for name in ("begin_op", "op_prepared", "end_op", "on_event", "state_stored"):
        monkeypatch.setattr(recorder, name, raises)
    wf = workflow()
    assert wf.send("A", "go").content
    wf.close_sync()


def test_a_redactor_that_fails_writes_a_marker_never_the_original(rec):
    store, recorder = rec()

    class Broken:
        def redact_text(self, text):
            raise RuntimeError("x")

        def redact(self, value):
            raise RuntimeError("y")
    from motif_ai.runtime.redact import SafeRedactor
    recorder.redactor = SafeRedactor(Broken(), "broken")
    wf = workflow()
    wf.send("A", f"secret {CANARY}")
    settle(store)
    dump = json.dumps(rows(store, "turn_provenance"), default=str)
    assert CANARY not in dump and "REDACTION-FAILED" in dump
    wf.close_sync()


# -- pressure: payload before structure ---------------------------------------------------------------
def test_when_the_queue_fills_text_is_left_out_before_anything_is_dropped(rec, monkeypatch):
    store, recorder = rec()
    monkeypatch.setattr(store, "under_pressure", lambda: True)
    wf = workflow()
    wf.send("A", "go")
    settle(store)
    op, row = rows(store, "ops")[0], rows(store, "turn_provenance")[0]
    assert op["state"] == "completed" and op["state_json"] is None
    assert row["system_prompt"] is None and row["context_json"] is None
    assert row["shown_json"] and store.degraded == 1 and store.dropped == 0
    assert recorder.summary()["complete"] is False
    wf.close_sync()


def test_a_full_queue_drops_and_counts_without_blocking(rec):
    import queue
    store, recorder = rec()
    store._queue = queue.Queue(maxsize=2)
    store._writer = _NoWriter()                   # no writer: the queue stays full
    wf = workflow()
    started = time.monotonic()
    for _ in range(10):
        wf.send("A", "go")
    assert time.monotonic() - started < 5
    assert store.dropped >= 10
    wf.close_sync()


def test_under_pressure_is_a_share_of_the_queue(tmp_path):
    import queue
    store = RunStore(str(tmp_path / "q.db"))
    store._queue = queue.Queue(maxsize=10)
    store._writer = _NoWriter()
    assert not store.under_pressure()
    for i in range(8):
        store.enqueue("events", {"run_id": "r", "seq": i})
    assert store.under_pressure()
    store.close()


# -- the run notes what it recorded ---------------------------------------------------------------------
def test_close_notes_capture_redactor_and_losses_on_the_run(rec):
    store, recorder = rec()
    wf = workflow()
    wf.send("A", "go")
    recorder.close()
    note = json.loads(store.list_runs()[0]["config_json"])["provenance"]
    assert note["capture"] == "full" and note["redactor"] == "builtin" and note["complete"] is True
    assert provenance_sink.current_sink() is None
    wf.close_sync()


# -- schema ----------------------------------------------------------------------------------------
def test_an_older_store_gets_the_new_columns(tmp_path):
    import apsw
    path = str(tmp_path / "old.db")
    conn = apsw.Connection(path)
    conn.execute("CREATE TABLE ops(run_id TEXT NOT NULL, op_id TEXT NOT NULL, seq INTEGER, kind TEXT,"
                 " workflow_id TEXT, agent_id TEXT, node_id TEXT, state TEXT, issued REAL,"
                 " started REAL, ended REAL, permits_waited_json TEXT, worker TEXT, attempt INTEGER,"
                 " after_failure INTEGER, error_json TEXT, PRIMARY KEY(run_id, op_id))")
    conn.close()
    store = RunStore(path)
    cols = {r["name"] for r in store._query("PRAGMA table_info(ops)")}
    assert {"state_json", "cpu_time_s", "cpu_basis"} <= cols
    prov = {r["name"] for r in store._query("PRAGMA table_info(turn_provenance)")}
    assert {"reply_text", "written_json"} <= prov
    store.close()


# -- plain mode -------------------------------------------------------------------------------------------
def test_without_a_recorder_nothing_is_recorded_and_nothing_changes():
    assert provenance_sink.current_sink() is None
    wf = workflow()
    assert wf.send("A", "go").content
    assert asyncio.run(wf.send_async("A", "again")).content
    wf.close_sync()


# -- under `motif-ai run` ---------------------------------------------------------------------------------
APP = '''
import os
from motif_ai import AgentNode, CustomLLM, Workflow
wf = Workflow("w", memory=None)
AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **k: "reply " + os.environ["MY_API_KEY"][:3]))
wf.state["n"] = 1
wf.send("A", "my key is " + os.environ["MY_API_KEY"])
'''


def _launch(tmp_path, extra_env=None, args=()):
    import subprocess
    import sys
    script = tmp_path / "app.py"
    script.write_text(APP)
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"), MY_API_KEY="canary-launch-77aa91",
               **(extra_env or {}))
    done = subprocess.run([sys.executable, "-m", "motif_ai", "run", str(script), *args],
                          capture_output=True, text=True, env=env, cwd=str(tmp_path))
    return done, env


def _only_store(tmp_path):
    runs = tmp_path / "data" / "runs"
    path = [str(runs / n) for n in os.listdir(runs) if n.endswith(".db")][0]
    return RunStore(path, create=False)


def test_run_records_ops_and_the_run_notes_it_without_the_secret(tmp_path):
    done, _ = _launch(tmp_path, args=("--", "--api-key=abc"))
    assert done.returncode == 0, done.stderr
    store = _only_store(tmp_path)
    run = store.list_runs()[0]
    ops = store._query("SELECT * FROM ops")
    assert run["status"] == "completed" and len(ops) == 1 and ops[0]["state"] == "completed"
    assert json.loads(ops[0]["state_json"])["state"]["n"] == 1
    note = json.loads(run["config_json"])["provenance"]
    assert note["capture"] == "full" and note["redactor"] == "builtin" and note["complete"]
    assert "--api-key=[REDACTED:argument]" in run["argv_redacted"]
    dump = json.dumps([store._query(f"SELECT * FROM {t}") for t in
                       ("runs", "ops", "op_parents", "turn_provenance")], default=str)
    assert "canary-launch-77aa91" not in dump
    store.close()


def test_agent_os_redactor_replaces_the_default_for_the_run(tmp_path):
    plugin = tmp_path / "plug"
    plugin.mkdir()
    (plugin / "aos_policy.py").write_text(
        "class P:\n    def redact_text(self, t): return t.replace('reply', '[POLICY]')\n"
        "    def redact(self, v): return v\n"
        "def make(default): return P()\n")
    done, _ = _launch(tmp_path, {"MOTIF_AGENTOS_REDACTOR": "aos_policy:make",
                                 "PYTHONPATH": str(plugin)})
    assert done.returncode == 0, done.stderr
    store = _only_store(tmp_path)
    note = json.loads(store.list_runs()[0]["config_json"])["provenance"]
    assert note["redactor"] == "agentos:aos_policy:make"
    store.close()


def test_an_unusable_agent_os_redactor_stops_the_run_before_it_starts(tmp_path):
    done, _ = _launch(tmp_path, {"MOTIF_AGENTOS_REDACTOR": "no_such_module_zz:make"})
    assert done.returncode == 2 and "MOTIF_AGENTOS_REDACTOR" in done.stderr
    assert not (tmp_path / "data" / "runs").exists() or not _only_store_runs(tmp_path)


def _only_store_runs(tmp_path):
    try:
        store = _only_store(tmp_path)
    except (IndexError, OSError):
        return []
    runs = store.list_runs()
    store.close()
    return runs


def test_the_recorder_is_removed_when_the_run_ends(tmp_path):
    import subprocess
    import sys
    code = ("from motif_ai.runtime.launcher import run_application; import sys\n"
            "from motif_ai.core import provenance_sink\n"
            f"rc = run_application({str(tmp_path / 'app.py')!r})\n"
            "print(rc, provenance_sink.current_sink())")
    (tmp_path / "app.py").write_text("pass")
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert done.stdout.split()[-2:] == ["0", "None"], done.stderr


# -- what repeats from turn to turn is recorded once (BM-06) -----------------------------------
def test_a_message_that_comes_back_every_turn_is_recorded_once(rec):
    store, recorder = rec()
    wf = workflow()
    talk(wf)
    wf.send("A", "one more question")
    settle(store)
    turns = rows(store, "turn_provenance")
    ids = [json.loads(t["context_json"])["messages"] for t in turns]
    assert len(ids) >= 3 and max(map(len, ids)) > 1
    stored = [m["sha256"] for m in rows(store, "run_messages")]
    assert len(stored) == len(set(stored))
    assert set().union(*map(set, ids)) == set(stored)               # nothing lost, nothing extra
    assert sum(map(len, ids)) > len(stored)                         # and the history did repeat
    assert [m["content"] for m in context_of(store, turns[-1])][-1].startswith("one more question")


def test_the_same_secret_is_redacted_in_a_message_seen_again(rec):
    store, _ = rec()
    wf = workflow()
    for i in range(3):
        wf.send("A", f"turn {i}: my key is {CANARY}")
        wf.agent_states["A"].memory.wait_pending(10)
    settle(store)
    assert CANARY not in json.dumps(rows(store, "run_messages"), default=str)
    assert all("[REDACTED:OPENAI_API_KEY]" in json.dumps(context_of(store, t))
               for t in rows(store, "turn_provenance"))


def test_a_secret_in_a_non_json_value_or_a_key_is_still_redacted(rec):
    store, recorder = rec()
    out = []

    class Thing:
        def __repr__(self):
            return f"Thing(key={CANARY})"
    recorder.store.flush(5)
    rows_out: list = []
    recorder._dump(rows_out, {"value": Thing(), CANARY: 1, "nested": [{"k": CANARY}]})
    text = recorder._dump(rows_out, {"a": Thing(), CANARY: 1, "n": [CANARY]})
    assert CANARY not in text and "[REDACTED:OPENAI_API_KEY]" in text


def test_the_system_prompt_is_redacted_once_per_distinct_text(rec):
    store, recorder = rec()
    calls = {"n": 0}
    real = recorder.redactor.redact_text

    def counting(text):
        calls["n"] += 1
        return real(text)
    recorder.redactor.redact_text = counting
    rows_out: list = []
    first = recorder._prompt(rows_out, "the same notes " * 50)
    before = calls["n"]
    assert recorder._prompt(rows_out, "the same notes " * 50) == first
    assert calls["n"] == before
    assert recorder._prompt(rows_out, "other notes") != first


def test_an_older_turn_store_with_the_context_as_a_list_is_still_read(tmp_path):
    from motif_ai.runtime import inspection
    store = RunStore(str(tmp_path / "old.db"))
    assert inspection._context(store, "r", [{"role": "user", "content": "hi"}]) == \
        [{"role": "user", "content": "hi"}]
    assert inspection._context(store, "r", {"messages": ["a" * 64]})[0]["content"].startswith(
        "[message aaaaaaaaaaaa was not recorded]")
    store.close()
