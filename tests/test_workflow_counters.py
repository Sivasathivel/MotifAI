"""BUG-3: per-agent counters and profile_data are exact under concurrent calls; memory_scope."""
from __future__ import annotations

import asyncio
import threading
import time
import tracemalloc

import pytest

from motif_ai.core.llm import CustomLLM
from motif_ai.core.nodes import AgentNode
from motif_ai.core.workflow import AgentState, Workflow


@pytest.fixture(autouse=True)
def _stop_tracing():
    """A profiling workflow starts ``tracemalloc``; left running it slows every later test."""
    yield
    if tracemalloc.is_tracing():
        tracemalloc.stop()


def _workflow(agents=("A", "B"), profiling=True, delay=0.0):
    def reply(prompt, context=None, **kw):
        if delay:
            time.sleep(delay)
        return "ok"
    wf = Workflow("counters", enable_profiling=profiling, memory=None)
    for name in agents:
        AgentNode(wf, name, role="r", llm=CustomLLM(reply))
    return wf


def _threads(fn, count):
    barrier = threading.Barrier(count)
    errors = []

    def body(i):
        barrier.wait()
        try:
            fn(i)
        except Exception as exc:                        # noqa: BLE001
            errors.append(exc)
    ts = [threading.Thread(target=body, args=(i,)) for i in range(count)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert not errors, errors


# Profiling takes a ``tracemalloc`` snapshot per call, which is slow on a large heap (the full
# suite's), so the high-count tests run with profiling off and the profiling ones stay small.

def test_counts_are_exact_when_threads_send_to_the_same_and_to_different_agents():
    wf = _workflow(profiling=False)
    _threads(lambda i: [wf.send("AB"[i % 2], f"q{i}-{n}") for n in range(10)], 16)
    for name in "AB":
        calls, _, _ = wf.agent_states[name].counters()
        assert calls == 80
    assert wf.dump()["agents"]["A"]["call_count"] == 80


def test_counts_are_exact_for_send_async():
    wf = _workflow(profiling=False)

    async def go():
        await asyncio.gather(*(wf.send_async("AB"[i % 2], f"q{i}") for i in range(48)))
    asyncio.run(go())
    assert [wf.agent_states[n].counters()[0] for n in "AB"] == [24, 24]


def test_profile_counts_are_exact_with_profiling_on():
    wf = _workflow()
    _threads(lambda i: wf.send("AB"[i % 2], f"q{i}"), 8)
    assert wf.get_profile()["A"]["calls"] == wf.get_profile()["B"]["calls"] == 4


# The two tests below pause between a read and its write, so an unguarded update is lost
# every time: they fail without the locks.

def test_agent_counters_are_not_lost_when_threads_interleave():
    wf = _workflow(agents=("A",), profiling=False)
    state = wf.agent_states["A"]

    class Slow(AgentState):
        @property
        def call_count(self):
            seen = self.__dict__["_calls"]
            time.sleep(0.0005)
            return seen

        @call_count.setter
        def call_count(self, value):
            self.__dict__["_calls"] = value
    state.__class__ = Slow
    state.__dict__["_calls"] = 0
    _threads(lambda i: wf.send("A", "q"), 16)
    assert state.call_count == 16


def test_profile_counters_are_not_lost_when_threads_interleave():
    wf = _workflow(agents=("A",))

    class Slow(dict):
        def __getitem__(self, key):
            seen = super().__getitem__(key)
            time.sleep(0.0005)
            return seen

    class Profile(dict):
        def setdefault(self, key, default=None):
            if key not in self:
                self[key] = Slow(default)
            return self[key]
    wf.profile_data = Profile()
    _threads(lambda i: wf.send("A", "q"), 16)
    assert wf.get_profile("A")["A"]["calls"] == 16


def test_readers_get_copies_not_the_live_dicts():
    wf = _workflow()
    wf.send("A", "q")
    first = wf.get_profile("A")["A"]
    wf.send("A", "q")
    assert first["calls"] == 1 and wf.get_profile("A")["A"]["calls"] == 2
    wf.get_profile()["A"]["calls"] = 99
    assert wf.get_profile("A")["A"]["calls"] == 2


def test_memory_scope_is_call_when_nothing_overlaps_and_process_when_calls_do():
    wf = _workflow(delay=0.05)
    wf.send("A", "alone")
    assert wf.get_profile("A")["A"]["memory_scope"] == "call"
    assert wf.get_profile("B")["B"]["memory_scope"] == "call"      # not called yet
    _threads(lambda i: wf.send("B", "together"), 2)
    assert wf.get_profile("B")["B"]["memory_scope"] == "process"
    assert wf.get_profile("A")["A"]["memory_scope"] == "call"      # A never overlapped


def test_a_failed_call_does_not_leave_the_workflow_marked_busy():
    def boom(prompt, context=None, **kw):
        raise RuntimeError("down")
    wf = Workflow("fail", enable_profiling=True, memory=None)
    AgentNode(wf, "A", role="r", llm=CustomLLM(boom))
    for _ in range(3):
        try:
            wf.send("A", "q")
        except RuntimeError:
            pass
    assert not wf._profiled
