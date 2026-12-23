"""M4b 2b: ``rt.issue`` / ``rt.wait`` / ``rt.enter`` / ``rt.leave`` (spec 9.2, 9.5) on real
workflows, and the places in the agent queue taken at issue."""
from __future__ import annotations

import threading
import time

import pytest

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, ServiceNode, Workflow
from motif_ai.core import provenance_sink
from motif_ai.core.agent_fifo import (agent_fifo_settings, configure_agent_fifo, reserve_turn,
                                      ticket_turn)
from motif_ai.runtime import rt
from motif_ai.runtime.provenance import ProvenanceRecorder
from motif_ai.runtime.redact import build_redactor
from motif_ai.runtime.runstore import RunStore
from motif_ai.runtime.transform import transform_source


@pytest.fixture(autouse=True)
def runtime_on():
    old = agent_fifo_settings()
    configure_agent_fifo(True)
    rt.configure(True, window=8)
    yield
    rt.configure(False)
    configure_agent_fifo(old["enabled"], old["timeout_s"], old["on_timeout"])


class Log:
    def __init__(self):
        self.events = []
        self.lock = threading.Lock()

    def add(self, *event):
        with self.lock:
            self.events.append(event)

    def names(self):
        return [e[:2] for e in self.events]


def make(names, delay=0.0, log=None, fail=(), memory=None):
    log = log if log is not None else Log()
    wf = Workflow("rt-wf", memory=memory)

    def model_for(name):
        count = {"n": 0}

        def generate(prompt, context=None, **kw):
            count["n"] += 1
            tag = f"{name}#{count['n']}"
            log.add("start", tag)
            time.sleep(delay if not isinstance(delay, dict) else delay.get(name, 0))
            if name in fail:
                log.add("fail", tag)
                raise RuntimeError(f"{name} failed")
            log.add("end", tag)
            return f"reply {tag}"
        return generate
    for name in names:
        AgentNode(wf, name, role="r", llm=CustomLLM(model_for(name)))
    return wf, log


def memory_config():
    return MemoryConfig(durable=False, require_vectors=False, min_similarity=None, ledger_tokens=0,
                        maintenance=MaintenanceConfig(enabled=False))


# -- plain behaviour ---------------------------------------------------------------------------
def test_off_it_is_the_plain_call():
    rt.configure(False)
    wf, log = make(["A"])
    handle = rt.issue(wf, "send", "content", ("A", "hi"), {})
    assert rt.wait(handle) == "reply A#1"


def test_a_target_that_is_not_managed_is_called_directly():
    class Thing:
        def send(self, a, b):
            return f"{a}{b}"
    assert rt.wait(rt.issue(Thing(), "send", None, ("x", "y"), {})) == "xy"


def test_a_direct_call_raises_where_it_is_issued():
    class Thing:
        def call(self):
            raise ValueError("here")
    with pytest.raises(ValueError):
        rt.issue(Thing(), "call", None, (), {})


def test_wait_passes_a_plain_value_through():
    assert rt.wait(5) == 5


# -- overlap and order -------------------------------------------------------------------------
def test_calls_to_different_agents_overlap():
    wf, log = make(["A", "B"], delay=0.3)
    start = time.perf_counter()
    a = rt.issue(wf, "send", "content", ("A", "x"), {})
    b = rt.issue(wf, "send", "content", ("B", "y"), {})
    assert (rt.wait(a), rt.wait(b)) == ("reply A#1", "reply B#1")
    assert time.perf_counter() - start < 0.5


def test_calls_to_one_agent_run_in_the_order_they_were_issued():
    wf, log = make(["A"], delay=0.05)
    handles = [rt.issue(wf, "send", "content", ("A", str(i)), {}) for i in range(4)]
    assert [rt.wait(h) for h in handles] == [f"reply A#{i}" for i in range(1, 5)]
    assert log.names() == [e for i in range(1, 5) for e in (("start", f"A#{i}"), ("end", f"A#{i}"))]


def test_the_place_in_the_queue_is_taken_at_issue_not_when_the_worker_starts():
    """B (to A) is issued after the service, but the worker of the service is slow to begin:
    the queue order is the order of issue all the same."""
    wf, log = make(["A"], delay=0.2)
    first = rt.issue(wf, "send", "content", ("A", "first"), {})
    second = rt.issue(wf, "send", "content", ("A", "second"), {})
    assert rt.wait(second) == "reply A#2" and rt.wait(first) == "reply A#1"


def test_a_full_window_holds_the_caller_back():
    rt.configure(True, window=1)
    wf, log = make(["A", "B"], delay=0.2)
    start = time.perf_counter()
    a = rt.issue(wf, "send", "content", ("A", "x"), {})
    b = rt.issue(wf, "send", "content", ("B", "y"), {})      # waits for the one slot
    assert time.perf_counter() - start >= 0.18
    rt.wait(a), rt.wait(b)


def test_the_statements_between_issue_and_wait_overlap_the_call():
    wf, log = make(["A"], delay=0.3)
    start = time.perf_counter()
    handle = rt.issue(wf, "send", "content", ("A", "x"), {})
    time.sleep(0.3)                                    # the application's own work
    assert rt.wait(handle) == "reply A#1"
    assert time.perf_counter() - start < 0.5


def test_a_call_made_from_inside_a_worker_is_direct():
    wf, log = make(["A", "B"])
    out = []

    def service():
        handle = rt.issue(wf, "send", "content", ("B", "inner"), {})
        out.append(type(handle).__name__ + ":" + handle.state)
        return rt.wait(handle)
    ServiceNode(wf, "svc", service)
    assert rt.wait(rt.issue(wf, "call", None, ("svc",), {})) == "reply B#1"
    assert out == ["Handle:done"]


def test_a_service_runs_early_too():
    wf, log = make(["A"])
    ServiceNode(wf, "slow", lambda: (time.sleep(0.3), 7)[1])
    start = time.perf_counter()
    h = rt.issue(wf, "call", None, ("slow",), {})
    assert rt.wait(rt.issue(wf, "send", "content", ("A", "x"), {})) == "reply A#1"
    assert rt.wait(h) == 7
    assert time.perf_counter() - start < 0.5


# -- effects (FR-INF-04) -----------------------------------------------------------------------
def test_an_agent_with_effects_completes_before_issue_returns(monkeypatch):
    wf, log = make(["A"], delay=0.2)
    monkeypatch.setattr(AgentNode, "has_effects", lambda self: True)
    handle = rt.issue(wf, "send", "content", ("A", "pay"), {})
    assert handle.done.is_set()
    assert rt.wait(handle) == "reply A#1"


def test_a_service_declared_with_effects_completes_before_issue_returns():
    wf, log = make(["A"])
    ran = []
    ServiceNode(wf, "write", lambda: (time.sleep(0.1), ran.append(1))[1], effects=True)
    ServiceNode(wf, "read", lambda: (time.sleep(0.1), ran.append(2))[1])
    h = rt.issue(wf, "call", None, ("write",), {})
    assert ran == [1] and h.done.is_set()
    h2 = rt.issue(wf, "call", None, ("read",), {})
    assert not h2.done.is_set()                      # an ordinary service is left to run
    rt.wait(h2)


def test_has_effects_reads_the_toolset():
    wf = Workflow("e", memory=None)
    plain = AgentNode(wf, "P", role="r", llm=CustomLLM(lambda p, context=None, **k: "x"))
    assert plain.has_effects() is False
    plain.toolset = [{"name": "bank", "effects": ["transfer"]}]
    assert plain.has_effects() is True
    plain.toolset = [{"name": "docs"}]
    assert plain.has_effects() is False


# -- conflicts (spec 9.1) ----------------------------------------------------------------------
def test_a_call_that_reads_another_agents_notes_waits_for_it():
    wf, log = make(["A", "B"], delay={"A": 0.3, "B": 0.0}, memory=memory_config())
    a = rt.issue(wf, "send", "content", ("A", "x"), {})
    b = rt.issue(wf, "send", "content", ("B", "y"), {"refs": ["A"]})
    rt.wait(a), rt.wait(b)
    order = log.names()
    assert order.index(("end", "A#1")) < order.index(("start", "B#1"))


def test_a_graph_wide_search_waits_for_every_pending_call():
    cfg = MemoryConfig(durable=False, require_vectors=False, min_similarity=None, ledger_tokens=0,
                       search_scope="graph", maintenance=MaintenanceConfig(enabled=False))
    wf, log = make(["A", "B"], delay={"A": 0.3, "B": 0.0}, memory=cfg)
    a = rt.issue(wf, "send", "content", ("A", "x"), {})
    b = rt.issue(wf, "send", "content", ("B", "y"), {})
    rt.wait(a), rt.wait(b)
    order = log.names()
    assert order.index(("end", "A#1")) < order.index(("start", "B#1"))


# -- failures (spec 9.5) -----------------------------------------------------------------------
def test_the_failure_is_raised_at_the_next_wait():
    wf, log = make(["A", "B"], delay=0.05, fail=("A",))
    a = rt.issue(wf, "send", "content", ("A", "x"), {})
    b = rt.issue(wf, "send", "content", ("B", "y"), {})
    time.sleep(0.15)                                  # the statements between: not interrupted
    with pytest.raises(RuntimeError, match="A failed"):
        rt.wait(a)
    rt.leave(0)


def test_queued_calls_after_the_failure_never_start():
    wf, log = make(["A"], delay=0.2, fail=("A",))
    first = rt.issue(wf, "send", "content", ("A", "1"), {})
    later = [rt.issue(wf, "send", "content", ("A", str(i)), {}) for i in (2, 3)]
    with pytest.raises(RuntimeError):
        rt.wait(first)
    assert [h.state for h in later] == ["cancelled", "cancelled"]
    assert [e for e in log.names() if e[0] == "start"] == [("start", "A#1")]
    rt.leave(0)


def test_calls_issued_after_a_failure_are_not_started():
    wf, log = make(["A", "B"], delay=0.05, fail=("A",))
    first = rt.issue(wf, "send", "content", ("A", "1"), {})
    first.done.wait(2)
    after = rt.issue(wf, "send", "content", ("B", "late"), {})
    assert after.state == "cancelled" and ("start", "B#1") not in log.names()
    with pytest.raises(RuntimeError):
        rt.wait(after)
    rt.leave(0)


def test_calls_running_when_one_fails_finish():
    wf, log = make(["A", "B"], delay={"A": 0.05, "B": 0.3}, fail=("A",))
    a = rt.issue(wf, "send", "content", ("A", "x"), {})
    b = rt.issue(wf, "send", "content", ("B", "y"), {})
    with pytest.raises(RuntimeError):
        rt.wait(a)
    b.done.wait(2)
    assert b.value == "reply B#1" and ("end", "B#1") in log.names()
    rt.leave(0)


def test_the_earliest_failure_is_raised_and_the_others_are_attached():
    wf, log = make(["A", "B", "C"], delay={"A": 0.2, "B": 0.0, "C": 0.0}, fail=("A", "B"))
    a = rt.issue(wf, "send", "content", ("A", "x"), {})
    b = rt.issue(wf, "send", "content", ("B", "y"), {})
    c = rt.issue(wf, "send", "content", ("C", "z"), {})
    with pytest.raises(RuntimeError, match="A failed") as info:
        rt.wait(c)
    notes = getattr(info.value, "__notes__", [])
    assert any("B failed" in n for n in notes)
    rt.leave(0)


def test_a_failure_nobody_waited_for_is_raised_when_the_function_ends():
    wf, log = make(["A"], fail=("A",))
    mark = rt.enter()
    rt.issue(wf, "send", "content", ("A", "x"), {})
    with pytest.raises(RuntimeError, match="A failed"):
        rt.leave(mark)
    assert not _stopped()


def test_a_function_failing_on_its_own_after_a_failed_call_raises_the_call_s_failure():
    wf, log = make(["A"], fail=("A",))
    mark = rt.enter()
    rt.issue(wf, "send", "content", ("A", "x"), {})
    with pytest.raises(RuntimeError, match="A failed") as info:
        try:
            raise KeyError("own")
        finally:
            rt.leave(mark)
    assert isinstance(info.value.__context__, KeyError)          # kept as the context


def test_a_statement_that_raises_after_a_failed_call_does_not_hide_its_failure():
    """The statements after a call run ahead of its failure; the program would have stopped at
    the call, so its error is the one raised, and the statement's is kept as a note."""
    wf, log = make(["A"], fail=("A",))
    mark = rt.enter()
    rt.issue(wf, "send", "content", ("A", "x"), {})
    with pytest.raises(RuntimeError, match="A failed") as info:
        try:
            raise KeyError("a later statement")
        finally:
            rt.leave(mark)
    assert any("KeyError" in n for n in getattr(info.value, "__notes__", []))


def test_a_system_exit_after_a_failed_call_is_not_replaced():
    wf, log = make(["A"], fail=("A",))
    mark = rt.enter()
    rt.issue(wf, "send", "content", ("A", "x"), {})
    with pytest.raises(SystemExit) as info:
        try:
            raise SystemExit(3)
        finally:
            rt.leave(mark)
    assert any("A failed" in n for n in getattr(info.value, "__notes__", []))


def test_issuing_resumes_once_the_failure_has_been_raised():
    wf, log = make(["A", "B"], fail=("A",))
    a = rt.issue(wf, "send", "content", ("A", "x"), {})
    with pytest.raises(RuntimeError):
        rt.wait(a)
    ok = rt.issue(wf, "send", "content", ("B", "again"), {})
    assert rt.wait(ok) == "reply B#1"
    rt.leave(0)


def _stopped():
    return rt._scope().stopped()


# -- the queue ticket --------------------------------------------------------------------------
def test_a_ticket_keeps_its_place_and_a_cancelled_one_passes_the_turn_on():
    wf, _ = make(["A"])
    fifo = wf._get_agent_state("A").fifo
    first = reserve_turn(fifo)
    second = reserve_turn(fifo)
    third = reserve_turn(fifo)
    order = []

    def go(name, ticket):
        with ticket_turn(ticket) as granted:
            order.append((name, granted))
    threads = [threading.Thread(target=go, args=(n, t)) for n, t in (("3", third), ("2", second))]
    for t in threads:
        t.start()
    time.sleep(0.05)
    assert order == []                                # both wait for the first ticket
    second.cancel()                                   # leaves the queue
    go("1", first)
    for t in threads:
        t.join(2)
    assert [o for o in order if o[1]] == [("1", True), ("3", True)]    # in the order of the tickets
    assert ("2", False) in order
    assert reserve_turn(fifo).claim() is True         # the queue is free again


def test_a_ticket_is_none_when_the_queue_is_off():
    configure_agent_fifo(False)
    wf, _ = make(["A"])
    assert reserve_turn(wf._get_agent_state("A").fifo) is None


def test_without_the_queue_a_send_is_made_directly():
    configure_agent_fifo(False)
    wf, _ = make(["A"])
    handle = rt.issue(wf, "send", "content", ("A", "x"), {})
    assert handle.state == "done" and rt.wait(handle) == "reply A#1"


# -- the recorder ------------------------------------------------------------------------------
@pytest.fixture
def recorded(tmp_path):
    store = RunStore(str(tmp_path / "r.db"))
    store.begin_run(run_id="r", application_id="app", argv=["a"], code_hash="h", config={}, host={})
    recorder = ProvenanceRecorder(store, "r", build_redactor(env={}), "full")
    recorder.install()
    yield store
    recorder.uninstall()
    store.close()


def ops(store):
    assert store.flush(10)
    return store._query("SELECT * FROM ops ORDER BY seq")


def test_ops_are_numbered_in_issue_order_and_remember_when_they_were_issued(recorded):
    wf, _ = make(["A", "B"], delay={"A": 0.2, "B": 0.0})
    a = rt.issue(wf, "send", "content", ("A", "x"), {})
    b = rt.issue(wf, "send", "content", ("B", "y"), {})
    rt.wait(a), rt.wait(b)
    rows = ops(recorded)
    assert [r["node_id"] for r in rows] == ["A", "B"]          # issue order, though B ended first
    assert all(r["issued"] <= r["started"] for r in rows)
    assert rows[1]["ended"] < rows[0]["ended"]


def test_a_queued_call_is_recorded_cancelled_and_a_running_one_after_failure(recorded):
    wf, log = make(["A", "B", "C"], delay={"A": 0.1, "B": 0.0, "C": 0.4}, fail=("A",))
    a = rt.issue(wf, "send", "content", ("A", "x"), {})
    c = rt.issue(wf, "send", "content", ("C", "y"), {})          # running when A fails
    queued = rt.issue(wf, "send", "content", ("A", "z"), {})     # behind A: never starts
    with pytest.raises(RuntimeError):
        rt.wait(a)
    c.done.wait(2)
    rt.leave(0)
    rows = {r["seq"]: r for r in ops(recorded)}
    states = [(r["node_id"], r["state"], r["after_failure"]) for r in rows.values()]
    assert ("A", "failed", 0) in states
    assert ("C", "completed", 1) in states
    assert ("A", "cancelled", 1) in states


# -- through the transformer -------------------------------------------------------------------
SOURCE = """
def pipeline(wf):
    a = wf.send("A", "one").content
    b = wf.send("B", "two").content
    c = wf.send("A", "three").content
    return a, b, c
"""


def test_transformed_code_runs_on_the_runtime_with_the_same_result():
    wf, log = make(["A", "B"], delay=0.2)
    namespace = {}
    exec(transform_source(SOURCE, "m.py").compile(), namespace)
    start = time.perf_counter()
    result = namespace["pipeline"](wf)
    elapsed = time.perf_counter() - start
    assert result == ("reply A#1", "reply B#1", "reply A#2")
    assert elapsed < 0.55                              # A and B overlapped; A's two calls in order
    wf2, _ = make(["A", "B"], delay=0.0)
    plain = {}
    exec(compile(SOURCE, "m.py", "exec"), plain)
    assert plain["pipeline"](wf2) == result


def test_a_failure_in_transformed_code_comes_out_of_the_function():
    wf, log = make(["A", "B"], delay=0.05, fail=("B",))
    source = """
def run(wf):
    a = wf.send("A", "one").content
    b = wf.send("B", "two").content
    print("between")
    return a + b
"""
    namespace = {}
    exec(transform_source(source, "m.py").compile(), namespace)
    with pytest.raises(RuntimeError, match="B failed"):
        namespace["run"](wf)
    assert not _stopped()


def test_the_docstring_stays_first():
    namespace = {}
    exec(transform_source('def f(wf):\n    """doc"""\n    x = wf.call("s")\n    return x\n',
                          "m.py").compile(), namespace)
    assert namespace["f"].__doc__ == "doc"
