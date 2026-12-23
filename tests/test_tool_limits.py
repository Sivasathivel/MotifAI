"""FR-SCH-10: a limit on concurrent calls to one tool server, and the tool-loop lag monitor."""
from __future__ import annotations

import asyncio
import logging
import time

import pytest

from motif_ai.core import tool_runtime
from motif_ai.core.llm import CustomLLM
from motif_ai.core.nodes import AgentNode
from motif_ai.core.workflow import Workflow


class FakeClient:
    """A tool client whose calls take ``delay`` seconds (``blocking``: without yielding the loop)."""

    def __init__(self, delay=0.05, blocking=False):
        self.delay, self.blocking = delay, blocking
        self.now = self.peak = 0

    async def call_tool(self, name, arguments):
        self.now += 1
        self.peak = max(self.peak, self.now)
        try:
            if self.blocking:
                time.sleep(self.delay)
            else:
                await asyncio.sleep(self.delay)
            return "ok"
        finally:
            self.now -= 1


def _agent(entry, client, name="A"):
    wf = Workflow("tools", memory=None)
    node = AgentNode(wf, name, role="r", llm=CustomLLM(lambda p, **kw: "x"), toolset=[entry])
    node._tool_clients[entry["name"]] = client
    node._tool_owner = {"t": entry["name"]}
    return node


@pytest.fixture(autouse=True)
def _reset():
    tool_runtime.configure_tool_lag(None)
    tool_runtime.reset_tool_lag()
    tool_runtime._gates.clear()
    yield
    tool_runtime.configure_tool_lag(None)
    tool_runtime.reset_tool_lag()
    tool_runtime._gates.clear()


async def _calls(node, count):
    return await asyncio.gather(*(node.invoke_tool("t", {}) for _ in range(count)))


def test_no_limit_by_default_all_calls_run_together():
    client = FakeClient(delay=0.1)
    node = _agent({"name": "srv", "type": "http", "url": "http://srv"}, client)
    assert set(asyncio.run(_calls(node, 8))) == {"ok"}
    assert client.peak == 8


def test_max_concurrency_caps_calls_to_the_server_and_leaves_none_held():
    client = FakeClient(delay=0.05)
    node = _agent({"name": "srv", "type": "http", "url": "http://srv", "max_concurrency": 2}, client)
    assert set(asyncio.run(_calls(node, 8))) == {"ok"}
    assert client.peak == 2
    assert tool_runtime._in_flight == {}


def test_agents_that_use_the_same_server_share_its_limit():
    client = FakeClient(delay=0.05)
    entry = {"name": "srv", "type": "http", "url": "http://srv", "max_concurrency": 2}
    one, two = _agent(dict(entry), client, "A"), _agent(dict(entry), client, "B")

    async def go():
        await asyncio.gather(*(n.invoke_tool("t", {}) for n in (one, two) for _ in range(4)))
    asyncio.run(go())
    assert client.peak == 2


def test_a_failing_call_gives_its_place_back():
    class Boom(FakeClient):
        async def call_tool(self, name, arguments):
            raise RuntimeError("down")
    node = _agent({"name": "srv", "type": "http", "url": "http://srv", "max_concurrency": 1}, Boom())

    async def go():
        for _ in range(3):                       # would hang on the second if the place leaked
            with pytest.raises(RuntimeError):
                await node.invoke_tool("t", {})
    asyncio.run(asyncio.wait_for(go(), 10))
    assert tool_runtime._in_flight == {}


def test_a_bad_max_concurrency_is_refused_when_the_agent_is_built():
    for bad in (0, -1, True, 1.5, "2"):
        with pytest.raises(ValueError):
            _agent({"name": "srv", "type": "http", "url": "http://srv", "max_concurrency": bad},
                   FakeClient())


# ---- the lag monitor ----

def test_off_by_default_nothing_is_measured():
    client = FakeClient(delay=0.05)
    node = _agent({"name": "srv", "type": "http", "url": "http://srv"}, client)
    asyncio.run(_calls(node, 2))
    assert tool_runtime.tool_loop_lag()["enabled"] is False
    assert tool_runtime.tool_loop_lag()["samples"] == 0


def test_a_blocking_client_is_reported_with_the_server_that_was_running(caplog):
    tool_runtime.configure_tool_lag(0.2)
    client = FakeClient(delay=0.8, blocking=True)
    node = _agent({"name": "slow-server", "type": "http", "url": "http://slow"}, client)
    with caplog.at_level(logging.WARNING, logger="motif_ai.core.tool_runtime"):
        asyncio.run(_calls(node, 1))
        deadline = time.monotonic() + 5
        while not tool_runtime.tool_loop_lag()["spikes"] and time.monotonic() < deadline:
            time.sleep(0.02)
    lag = tool_runtime.tool_loop_lag()
    assert lag["enabled"] and lag["max_s"] >= 0.5
    assert lag["spikes"] and lag["spikes"][0]["servers"] == ["slow-server"]
    assert "slow-server" in caplog.text and "blocked" in caplog.text


def test_a_healthy_loop_measures_small_lag_and_does_not_warn(caplog):
    tool_runtime.configure_tool_lag(0.5)
    node = _agent({"name": "srv", "type": "http", "url": "http://srv"}, FakeClient(delay=0.05))
    with caplog.at_level(logging.WARNING, logger="motif_ai.core.tool_runtime"):
        asyncio.run(_calls(node, 4))
        time.sleep(0.5)
    lag = tool_runtime.tool_loop_lag()
    assert lag["samples"] >= 3 and lag["p95_s"] < 0.2 and not lag["spikes"]
    assert "blocked" not in caplog.text


def test_bad_lag_settings_are_refused_and_zero_turns_it_off():
    for bad in (-1, True, "x"):
        with pytest.raises(ValueError):
            tool_runtime.configure_tool_lag(bad)
    tool_runtime.configure_tool_lag(0)
    assert tool_runtime.tool_loop_lag()["enabled"] is False
