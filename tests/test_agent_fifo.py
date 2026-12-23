"""FR-SCH-02/03/05/08: calls to one agent are served in issue order (core/agent_fifo.py)."""
from __future__ import annotations

import asyncio
import logging
import random
import threading
import time

import pytest

from motif_ai.core.agent_fifo import configure_agent_fifo, agent_fifo_settings
from motif_ai.core.exceptions import AgentQueueTimeoutError, WorkflowError
from motif_ai.core.llm import CustomLLM
from motif_ai.core.nodes import AgentNode
from motif_ai.core.workflow import Workflow


@pytest.fixture(autouse=True)
def _off():
    configure_agent_fifo(False)
    yield
    configure_agent_fifo(False)


class Recorder:
    """A model that records the order its calls start in, and how many run at once."""

    def __init__(self, hold=None, delay=0.0):
        self.started, self.now, self.peak = [], 0, 0
        self.lock, self.hold, self.delay = threading.Lock(), hold, delay
        self.entered = threading.Event()

    def __call__(self, prompt, context=None, **kw):
        with self.lock:
            self.started.append(prompt.rsplit("\n", 1)[-1])
            self.now += 1
            self.peak = max(self.peak, self.now)
        self.entered.set()
        if self.hold is not None:
            self.hold.wait(20)
        if self.delay:
            time.sleep(self.delay)
        with self.lock:
            self.now -= 1
        return "ok"


def _wf(model, agents=("A",)):
    wf = Workflow("fifo", memory=None)
    for name in agents:
        AgentNode(wf, name, role="r", llm=CustomLLM(model))
    return wf


def _queued(wf, agent, count, timeout=10):
    fifo = wf.agent_states[agent].fifo
    end = time.monotonic() + timeout
    while len(fifo._queue) < count:
        assert time.monotonic() < end, "calls did not queue"
        time.sleep(0.001)


def _audit(wf, agent="A"):
    fifo = wf.agent_states[agent].fifo
    assert not fifo._queue and not fifo._held, "the queue was not left clean"


def test_off_by_default_so_concurrent_calls_to_one_agent_overlap():
    hold = threading.Event()
    model = Recorder(hold=hold)
    wf = _wf(model)
    ts = [threading.Thread(target=wf.send, args=("A", f"q{i}")) for i in range(3)]
    [t.start() for t in ts]
    end = time.monotonic() + 10
    while model.peak < 3 and time.monotonic() < end:
        time.sleep(0.005)
    hold.set()
    [t.join(10) for t in ts]
    assert model.peak == 3


def test_calls_to_one_agent_run_one_at_a_time_in_issue_order():
    """T-SCH-02: random interleavings; the order calls started in is the order they were issued."""
    configure_agent_fifo(True)
    rng = random.Random(7)
    for _ in range(40):
        hold = threading.Event()
        model = Recorder(hold=hold)
        wf = _wf(model)
        count = rng.randint(3, 8)
        threads = []
        for i in range(count):
            t = threading.Thread(target=wf.send, args=("A", f"q{i}"))
            t.start()
            threads.append(t)
            if i == 0:
                assert model.entered.wait(10)       # the first call holds the turn
            else:
                _queued(wf, "A", i)                  # call i is in the queue before i+1 is issued
            time.sleep(rng.random() * 0.002)
        hold.set()
        [t.join(10) for t in threads]
        assert model.started == [f"q{i}" for i in range(count)]
        assert model.peak == 1
        _audit(wf)


def test_different_agents_are_not_serialised():
    configure_agent_fifo(True)
    hold = threading.Event()
    model = Recorder(hold=hold)
    wf = _wf(model, agents=("A", "B", "C"))
    ts = [threading.Thread(target=wf.send, args=(n, "q")) for n in "ABC"]
    [t.start() for t in ts]
    end = time.monotonic() + 10
    while model.peak < 3 and time.monotonic() < end:
        time.sleep(0.005)
    hold.set()
    [t.join(10) for t in ts]
    assert model.peak == 3


def test_async_calls_are_ordered_and_use_no_pool_thread_while_queued():
    configure_agent_fifo(True)

    async def go():
        hold = threading.Event()
        model = Recorder(hold=hold)
        wf = _wf(model)
        tasks = []
        for i in range(6):
            tasks.append(asyncio.create_task(wf.send_async("A", f"q{i}")))
            if i == 0:
                await asyncio.get_running_loop().run_in_executor(None, model.entered.wait, 10)
            else:
                while len(wf.agent_states["A"].fifo._queue) < i:
                    await asyncio.sleep(0.001)
        hold.set()
        await asyncio.gather(*tasks)
        return model, wf
    model, wf = asyncio.run(go())
    assert model.started == [f"q{i}" for i in range(6)] and model.peak == 1
    _audit(wf)


def test_a_failing_call_passes_its_turn_on():
    configure_agent_fifo(True)
    calls = []

    def model(prompt, context=None, **kw):
        calls.append(prompt)
        if len(calls) == 1:
            raise RuntimeError("down")
        return "ok"
    wf = _wf(model)
    with pytest.raises(RuntimeError):
        wf.send("A", "first")
    assert wf.send("A", "second").content == "ok"
    _audit(wf)


def test_a_cancelled_waiter_leaves_the_queue_and_the_rest_carry_on():
    """T-SCH-03: after cancellations the counts balance."""
    configure_agent_fifo(True)

    async def go():
        hold = threading.Event()
        model = Recorder(hold=hold)
        wf = _wf(model)
        first = asyncio.create_task(wf.send_async("A", "q0"))
        await asyncio.get_running_loop().run_in_executor(None, model.entered.wait, 10)
        middle = [asyncio.create_task(wf.send_async("A", f"q{i}")) for i in (1, 2, 3)]
        while len(wf.agent_states["A"].fifo._queue) < 3:
            await asyncio.sleep(0.001)
        middle[1].cancel()                            # q2 gives up while queued
        await asyncio.sleep(0.01)
        hold.set()
        results = await asyncio.gather(first, *middle, return_exceptions=True)
        return model, wf, results
    model, wf, results = asyncio.run(go())
    assert isinstance(results[2], asyncio.CancelledError)
    assert model.started == ["q0", "q1", "q3"]
    _audit(wf)


def test_a_nested_call_runs_inline_and_cannot_deadlock():
    """T-SCH-05: a call made from inside a call takes no turn, even for the same agent."""
    configure_agent_fifo(True)
    holder = {}

    def model(prompt, context=None, **kw):
        if prompt.rsplit("\n", 1)[-1] == "outer":     # the prompt also carries the history
            holder["inner_same"] = holder["wf"].send("A", "inner-same").content
            holder["inner_other"] = holder["wf"].send("B", "inner-other").content
        return "ok"
    wf = _wf(model, agents=("A", "B"))
    holder["wf"] = wf
    done = threading.Thread(target=lambda: wf.send("A", "outer"))
    done.start()
    done.join(10)
    assert not done.is_alive()
    assert holder == {"wf": wf, "inner_same": "ok", "inner_other": "ok"}
    _audit(wf, "A")
    _audit(wf, "B")


def test_a_long_wait_warns_and_keeps_waiting_by_default(caplog):
    configure_agent_fifo(True, timeout_s=0.05, on_timeout="warn")
    hold = threading.Event()
    model = Recorder(hold=hold)
    wf = _wf(model)
    first = threading.Thread(target=wf.send, args=("A", "q0"))
    first.start()
    assert model.entered.wait(10)
    second = threading.Thread(target=wf.send, args=("A", "q1"))
    with caplog.at_level(logging.WARNING, logger="motif_ai.core.agent_fifo"):
        second.start()
        end = time.monotonic() + 10
        while "Still waiting" not in caplog.text and time.monotonic() < end:
            time.sleep(0.01)
    assert "agent 'A'" in caplog.text and "Still waiting" in caplog.text
    hold.set()
    first.join(10)
    second.join(10)
    assert model.started == ["q0", "q1"]
    _audit(wf)


def test_a_long_wait_can_raise_and_leaves_the_holder_untouched():
    configure_agent_fifo(True, timeout_s=0.05, on_timeout="raise")
    hold = threading.Event()
    model = Recorder(hold=hold)
    wf = _wf(model)
    results = {}
    first = threading.Thread(target=lambda: results.setdefault("first", wf.send("A", "q0")))
    first.start()
    assert model.entered.wait(10)
    with pytest.raises(AgentQueueTimeoutError) as caught:
        wf.send("A", "q1")
    assert caught.value.agent_name == "A" and isinstance(caught.value, WorkflowError)
    assert len(wf.agent_states["A"].fifo._queue) == 0       # it left the queue
    hold.set()
    first.join(10)
    assert results["first"].content == "ok" and model.started == ["q0"]
    _audit(wf)


def test_async_wait_can_raise_too():
    configure_agent_fifo(True, timeout_s=0.05, on_timeout="raise")

    async def go():
        hold = threading.Event()
        model = Recorder(hold=hold)
        wf = _wf(model)
        first = asyncio.create_task(wf.send_async("A", "q0"))
        await asyncio.get_running_loop().run_in_executor(None, model.entered.wait, 10)
        with pytest.raises(AgentQueueTimeoutError):
            await wf.send_async("A", "q1")
        hold.set()
        await first
        return wf
    _audit(asyncio.run(go()))


def test_no_timeout_means_no_warning_and_bad_settings_are_refused(caplog):
    configure_agent_fifo(True, timeout_s=0)
    assert agent_fifo_settings()["timeout_s"] is None
    for bad in ({"on_timeout": "ignore"}, {"timeout_s": -1}, {"timeout_s": True}):
        with pytest.raises(ValueError):
            configure_agent_fifo(True, **bad)


# -- the waiter's edge cases ----------------------------------------------------------------

def test_a_waiter_whose_loop_is_closed_is_skipped_and_the_turn_goes_on():
    from motif_ai.core.agent_fifo import AgentFifo, _Waiter
    fifo = AgentFifo("x")
    fifo._held = True
    loop = asyncio.new_event_loop()
    dead = _Waiter(loop)
    loop.close()                                   # call_soon_threadsafe now raises RuntimeError
    live = _Waiter()
    fifo._queue.extend([dead, live])
    fifo.release()
    assert live.event.is_set() and live.granted and fifo._held is True
    fifo.release()
    assert fifo._held is False and not fifo._queue


def test_abandoning_a_queued_waiter_removes_it_and_keeps_the_turn_with_its_holder():
    from motif_ai.core.agent_fifo import AgentFifo, _Waiter
    fifo = AgentFifo("x")
    fifo._held = True
    waiter = _Waiter()
    fifo._queue.append(waiter)
    fifo._abandon(waiter)
    assert not fifo._queue and fifo._held is True


def test_abandoning_a_waiter_that_was_already_granted_passes_the_turn_on():
    from motif_ai.core.agent_fifo import AgentFifo, _Waiter
    fifo = AgentFifo("x")
    fifo._held = True
    first, second = _Waiter(), _Waiter()
    fifo._queue.extend([first, second])
    fifo.release()                                 # first is granted
    assert first.granted
    fifo._abandon(first)                           # it gives up before using it
    assert second.event.is_set() and second.granted


def test_a_cancelled_async_waiter_hands_its_turn_on():
    async def main():
        from motif_ai.core.agent_fifo import AgentFifo
        fifo = AgentFifo("x")
        await fifo.acquire_async(None, "warn")      # the holder
        cancelled = asyncio.ensure_future(fifo.acquire_async(None, "warn"))
        follower = asyncio.ensure_future(fifo.acquire_async(None, "warn"))
        await asyncio.sleep(0.02)
        cancelled.cancel()
        await asyncio.sleep(0.02)
        fifo.release()                              # the holder finishes
        await asyncio.wait_for(follower, 2)         # the follower is not stuck behind the cancelled
        fifo.release()
        assert fifo._held is False
    asyncio.run(main())


def test_resetting_the_marker_from_another_context_does_not_raise():
    import contextvars
    from motif_ai.core.agent_fifo import _inside, _reset_inside
    token = contextvars.copy_context().run(_inside.set, True)
    _inside.set(True)
    _reset_inside(token)                            # the token belongs to another context
    assert _inside.get() is False
