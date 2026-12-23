"""The writer lets turns finish their CPU phase (BM-06 option 1): the gauge, and the run store's use of it."""
from __future__ import annotations

import threading
import time

import pytest

from motif_ai import AgentNode, CustomLLM, MemoryConfig, Workflow
from motif_ai.core import foreground, memory
from motif_ai.runtime import runstore
from motif_ai.runtime.runstore import RunStore
from test_memory import FakeEmbedder


@pytest.fixture(autouse=True)
def _embedder(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


def test_the_gauge_counts_and_waiting_ends_at_the_deadline_or_when_idle():
    assert foreground.active() == 0
    started = time.monotonic()
    assert foreground.wait_until_idle(time.monotonic() + 1.0) is True
    assert time.monotonic() - started < 0.1                       # idle: about two polls
    foreground.enter()
    try:
        assert foreground.active() == 1
        started = time.monotonic()
        assert foreground.wait_until_idle(time.monotonic() + 0.05) is False
        assert 0.04 <= time.monotonic() - started < 0.5
    finally:
        foreground.leave()
    assert foreground.active() == 0


def test_a_gap_that_lasts_one_poll_is_not_a_quiet_moment():
    stop = threading.Event()

    def back_to_back():                                           # busy, with tiny gaps
        while not stop.is_set():
            foreground.enter()
            time.sleep(0.003)
            foreground.leave()
            time.sleep(0.0001)
    thread = threading.Thread(target=back_to_back)
    thread.start()
    try:
        started = time.monotonic()
        foreground.wait_until_idle(started + 0.1)
        assert time.monotonic() - started >= 0.09                 # it kept waiting to the deadline
    finally:
        stop.set()
        thread.join()
    assert foreground.active() == 0


def test_a_turn_is_in_its_cpu_phase_but_not_while_the_model_answers():
    seen = []

    def generate(prompt, context=None, **kw):
        seen.append(foreground.active())                          # the model call: waiting
        return "ok <motif_state>{\"summary\": \"s\", \"topic\": \"t\"}</motif_state>"
    wf = Workflow("wf", memory=MemoryConfig(durable=False, min_similarity=None))
    AgentNode(wf, "A", role="r", llm=CustomLLM(generate))
    wf.send("A", "hello")
    assert seen == [0] and foreground.active() == 0
    wf.close_sync()


def test_the_gauge_returns_to_zero_when_a_turn_fails():
    def generate(prompt, context=None, **kw):
        raise RuntimeError("model down")
    wf = Workflow("wf", memory=MemoryConfig(durable=False, min_similarity=None))
    AgentNode(wf, "A", role="r", llm=CustomLLM(generate))
    with pytest.raises(Exception):
        wf.send("A", "hello")
    assert foreground.active() == 0
    wf.close_sync()


def _store(tmp_path):
    store = RunStore(str(tmp_path / "w.db"))
    store.begin_run(run_id="r", application_id="a", argv=["a"], code_hash=None, config={}, host={})
    return store


def test_the_writer_waits_for_a_turn_but_never_longer_than_the_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(runstore, "DEFER_S", 0.3)
    store = _store(tmp_path)
    built = []
    foreground.enter()
    try:
        store.enqueue_job(lambda: built.append(time.monotonic()) or [])
        time.sleep(0.1)
        assert built == []                                        # held back while a turn is busy
        time.sleep(0.4)
        assert len(built) == 1                                    # but not for good
    finally:
        foreground.leave()
    store.close()


def test_the_writer_runs_at_once_when_no_turn_is_busy_and_for_a_flush(tmp_path, monkeypatch):
    monkeypatch.setattr(runstore, "DEFER_S", 5.0)
    store = _store(tmp_path)
    built = []
    store.enqueue_job(lambda: built.append(1) or [])
    deadline = time.monotonic() + 1.0
    while not built and time.monotonic() < deadline:
        time.sleep(0.005)
    assert built                                                  # idle: no wait
    foreground.enter()
    try:
        store.enqueue_job(lambda: built.append(2) or [])
        started = time.monotonic()
        assert store.flush(3.0)                                   # a flush is not held back
        assert built == [1, 2] and time.monotonic() - started < 2.0
    finally:
        foreground.leave()
    store.close()


def test_jobs_are_built_in_order_and_none_is_lost_across_slices(tmp_path):
    store = _store(tmp_path)
    order = []
    for i in range(100):
        store.enqueue_job(lambda i=i: order.append(i) or [])
    assert store.flush(5.0) and order == list(range(100))
    store.close()
