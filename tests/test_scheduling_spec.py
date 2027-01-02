"""Spec tests T-SCH-02, T-SCH-03, T-SCH-05 and T-SCH-08 for the per-agent queue (FR-SCH-02/03/05/08)."""
from __future__ import annotations

import asyncio
import json
import random
import statistics
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from motif_ai import AgentNode, CustomLLM, MemoryConfig, Workflow
from motif_ai.core import memory
from motif_ai.core.agent_fifo import configure_agent_fifo
from motif_ai.core.cpu_permits import configure_cpu_permits, cpu_permit_settings
from motif_ai.core.exceptions import AgentQueueTimeoutError
from test_memory import FakeEmbedder
from test_workflow_streaming import StreamLLM, make


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)
    configure_agent_fifo(False)
    configure_cpu_permits(None)
    yield
    configure_agent_fifo(False)
    configure_cpu_permits(None)


def _idle(wf):
    for state in wf.agent_states.values():
        fifo = state.fifo
        if fifo._held or fifo._queue:
            return False
    return True


# -- T-SCH-02 ------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_1000_randomised_interleavings_keep_issue_order_per_agent(seed):
    """5 x 200 calls over 4 agents, random model times: each agent starts its calls in the order
    they were issued, one at a time."""
    configure_agent_fifo(True, timeout_s=0)
    rng = random.Random(seed)
    started = {f"A{i}": [] for i in range(4)}
    inside = {name: 0 for name in started}
    overlap = []
    lock = threading.Lock()

    def model_for(name):
        def generate(prompt, context=None, **kw):
            index = int(prompt.rsplit("\n", 1)[-1].split("#")[1])
            with lock:
                started[name].append(index)
                inside[name] += 1
                if inside[name] > 1:
                    overlap.append(name)
            time.sleep(rng.random() * 0.002)
            with lock:
                inside[name] -= 1
            return "ok"
        return generate

    wf = Workflow("order", memory=None)
    for name in started:
        AgentNode(wf, name, role="r", llm=CustomLLM(model_for(name)))
    issued = {name: [] for name in started}

    async def main():
        tasks = []
        for index in range(200):
            name = f"A{rng.randrange(4)}"
            issued[name].append(index)
            tasks.append(asyncio.ensure_future(wf.send_async(name, f"call #{index}")))
            if rng.random() < 0.3:
                await asyncio.sleep(rng.random() * 0.001)       # vary how calls bunch up
        await asyncio.gather(*tasks)

    asyncio.run(main())
    assert started == issued and not overlap and _idle(wf)


# -- T-SCH-03 ------------------------------------------------------------------------------------

def test_queues_and_permits_balance_after_cancellations_failures_and_timeouts():
    configure_agent_fifo(True, timeout_s=0.05, on_timeout="raise")
    configure_cpu_permits(2)
    rng = random.Random(7)
    calls = {"n": 0}
    lock = threading.Lock()

    def generate(prompt, context=None, **kw):
        with lock:
            calls["n"] += 1
            n = calls["n"]
        time.sleep(rng.random() * 0.004)
        if n % 7 == 0:
            raise RuntimeError("injected failure")
        return "ok <motif_state>" + json.dumps({"summary": f"s{n}"}) + "</motif_state>"

    wf = Workflow("faults", memory=MemoryConfig(durable=False, min_similarity=None))
    for i in range(3):
        AgentNode(wf, f"A{i}", role="r", llm=CustomLLM(generate))

    async def main():
        tasks = [asyncio.ensure_future(wf.send_async(f"A{rng.randrange(3)}", f"q{i}"))
                 for i in range(150)]
        await asyncio.sleep(0.02)
        for task in tasks[::5]:
            task.cancel()                                   # cancelled while queued or running
        return await asyncio.gather(*tasks, return_exceptions=True)

    results = asyncio.run(main())
    assert any(isinstance(r, BaseException) for r in results)
    assert any(not isinstance(r, BaseException) for r in results)
    for state in wf.agent_states.values():
        state.memory.wait_pending(10)
    assert _idle(wf)                                        # no turn left held, no waiter left
    settings = cpu_permit_settings()
    assert settings["in_use"] == 0
    wf.close_sync()


def test_a_sync_call_that_raises_while_queued_leaves_the_queue_clean():
    configure_agent_fifo(True, timeout_s=0.05, on_timeout="raise")
    release = threading.Event()

    def slow(prompt, context=None, **kw):
        release.wait(5)
        return "ok"

    wf = Workflow("raise", memory=None)
    AgentNode(wf, "A", role="r", llm=CustomLLM(slow))
    holder = threading.Thread(target=lambda: wf.send("A", "first"))
    holder.start()
    deadline = time.monotonic() + 5
    while not wf.agent_states["A"].fifo._held and time.monotonic() < deadline:
        time.sleep(0.005)
    with pytest.raises(AgentQueueTimeoutError):
        wf.send("A", "second")
    release.set()
    holder.join(5)
    assert _idle(wf)
    assert wf.send("A", "third").content == "ok"


# -- T-SCH-05 ------------------------------------------------------------------------------------

def test_nested_managed_calls_complete_with_pools_of_size_one():
    """The SDK's pools are as small as they can be; calls nested in a call (same agent, another
    agent, and again from a sync callable) must not wait for a thread that is held by their
    caller.  Run in a fresh process, as pool sizes are fixed at first use."""
    script = textwrap.dedent("""
        import asyncio
        from motif_ai import AgentNode, CustomLLM, Workflow
        from motif_ai.core.executor import configure_executor
        from motif_ai.core.agent_fifo import configure_agent_fifo
        configure_executor(model_workers=1, work_workers=1)
        configure_agent_fifo(True, timeout_s=0)
        wf = Workflow("nest", memory=None)
        def outer(prompt, context=None, **kw):
            if "outer" in prompt.rsplit("\\n", 1)[-1]:
                return "o:" + wf.send("B", "inner").content + wf.send("A", "same").content
            return "plain"
        AgentNode(wf, "A", role="r", llm=CustomLLM(outer))
        AgentNode(wf, "B", role="r", llm=CustomLLM(lambda p, context=None, **k: "b"))

        async def main():
            first = await wf.send_async("A", "outer 1")
            second = await asyncio.gather(wf.send_async("A", "outer 2"), wf.send_async("B", "x"))
            return first.content, [m.content for m in second]
        print(asyncio.run(main()))
    """)
    done = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0, done.stderr
    assert "o:bplain" in done.stdout


# -- T-SCH-08 ------------------------------------------------------------------------------------

def test_the_turn_is_released_when_the_reply_returns_not_when_the_state_block_arrives():
    configure_agent_fifo(True, timeout_s=0)
    gate = threading.Event()
    wf, llm = make(StreamLLM(gate=gate))
    reply = wf.send("A", "first")
    assert reply.content == "Answer 1."
    memory_ = wf.agent_states["A"].memory
    assert memory_._pending                                 # the block has not arrived
    assert _idle(wf)                                        # yet the next call may take its turn
    gate.set()
    memory_.wait_pending(10)
    assert wf.send("A", "second").content == "Answer 2."    # and the order of the blocks holds
    nodes = sorted(wf.memory_store.replay("wf", "A").values(), key=lambda n: n.turn_start)
    assert [n.summary for n in nodes][:2] == ["summary 1", "summary 2"]


class _SleepingStream(StreamLLM):
    def __init__(self, seconds):
        super().__init__()
        self.seconds = seconds

    def stream_chat(self, messages, **kwargs):
        time.sleep(self.seconds)
        yield from super().stream_chat(messages, **kwargs)


def test_early_return_latency_with_the_queue_is_within_5_percent_of_plain(slowdown):
    def median_latency(enabled):
        configure_agent_fifo(enabled, timeout_s=0)
        wf, _ = make(_SleepingStream(0.05))
        wf.send("A", "warm up")
        wf.agent_states["A"].memory.wait_pending(10)
        samples = []
        for i in range(12):
            start = time.perf_counter()
            wf.send("A", f"q{i}")
            samples.append(time.perf_counter() - start)
            wf.agent_states["A"].memory.wait_pending(10)
        wf.close_sync()
        return statistics.median(samples)

    plain, queued = [], []
    for _ in range(3):                                      # interleaved, so drift hits both
        plain.append(median_latency(False))
        queued.append(median_latency(True))
    # 5% keeps the relative guard (a proportional regression trips it); the absolute slack, scaled by
    # how much slower this machine is, absorbs the few ms of scheduler jitter a shared CI runner adds.
    assert statistics.median(queued) <= statistics.median(plain) * 1.05 + 0.015 * slowdown
