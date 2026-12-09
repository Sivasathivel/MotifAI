"""MCP tools against real servers (subprocesses): no mocked sessions."""
import asyncio
import os
import socket
import subprocess
import sys
import textwrap
import time

import pytest

from motif_ai import AgentNode, MemoryConfig, ToolOutcomeUnknownError, Workflow, WorkflowMCPServer
from motif_ai.core.llm import LLM, CustomLLM, Message, ToolCallMessage, ToolCallRequest

SERVER = textwrap.dedent('''
    import os, sys
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("t", port=int(os.environ.get("PORT", "8000")), log_level="CRITICAL")

    @mcp.tool(name="Trade Analyst")
    def analyst(message: str) -> str:
        return "analysed " + message

    @mcp.tool()
    def broken(message: str) -> str:
        raise ValueError("no such tariff")

    @mcp.tool()
    def crash(message: str) -> str:
        with open(os.environ["CALLS"], "a") as f:
            f.write("crash\\n")
        os._exit(1)

    open(os.environ["PIDS"], "a").write(f"{os.getpid()}\\n")
    mcp.run(transport=sys.argv[1])
''')


class Caller:
    """Asks for one tool, then reports what it was told."""
    supports_streaming = False

    def __init__(self, tool="Trade_Analyst"):
        self.tool, self.n = tool, 0

    async def chat_async(self, messages, tools=None, **kwargs):
        if messages[-1].role == "tool":
            return Message(role="assistant", content="got " + messages[-1].content)
        self.n += 1
        return ToolCallMessage(role="assistant", content="", tool_calls=[ToolCallRequest(
            tool_call_id=f"c{self.n}", tool_name=self.tool, arguments={"message": "steel"})])

    def chat(self, messages, **kwargs):
        return Message(role="assistant", content="no tools")


@pytest.fixture
def server(tmp_path, monkeypatch):
    script = tmp_path / "server.py"
    script.write_text(SERVER)
    monkeypatch.setenv("PIDS", str(tmp_path / "pids"))
    monkeypatch.setenv("CALLS", str(tmp_path / "calls"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    running = []

    class Server:
        calls = tmp_path / "calls"
        stdio = {"name": "t", "type": "mcp", "subtype": "stdio", "credentials": {
            "type": "api_key", "api_key": "k"}, "url": f"{sys.executable} {script} stdio"}
        sse = {"name": "t", "type": "mcp", "subtype": "sse", "url": f"http://127.0.0.1:{port}/sse"}

        def start(self):
            running.append(subprocess.Popen(
                [sys.executable, str(script), "sse"], env={**os.environ, "PORT": str(port)}))
            for _ in range(200):
                try:
                    socket.create_connection(("127.0.0.1", port), 0.1).close()
                    return
                except OSError:
                    time.sleep(0.05)
            raise RuntimeError("server did not start")

        def stop(self):
            running[-1].kill()
            running[-1].wait()

    yield Server()
    for process in running:
        process.kill()
        process.wait()


def build(entry, tool="Trade_Analyst", memory=True, **extra):
    wf = Workflow("mcp-live", memory=MemoryConfig(durable=False) if memory else None)
    AgentNode(wf, "B", role="r", llm=Caller(tool), toolset=[{**entry, **extra}])
    return wf


def ask(wf):
    async def run():
        return (await asyncio.wait_for(wf.send_async("B", "go"), 30)).content
    return asyncio.run(run())


def stored(wf):
    wf.memory_store.flush()
    return [m.content for m in wf.memory_store.get_messages("mcp-live", "B") if m.role == "tool"]


def test_a_failed_tool_call_is_marked_as_an_error(server):
    wf = build(server.stdio, "broken")
    assert "Tool error:" in ask(wf)
    assert stored(wf)[0].startswith("Tool error:")


def test_a_name_with_a_space_is_offered_in_a_form_models_accept(server):
    wf = build(server.stdio)

    async def names():
        return [t.name for t in await wf._get_agent_state("B").agent.get_tool_schemas()]
    assert "Trade_Analyst" in asyncio.run(names())
    assert "analysed steel" in ask(wf)


def test_names_that_become_equal_are_refused(server):
    wf = build(server.stdio)
    agent = wf._get_agent_state("B").agent
    agent.toolset.append({**server.stdio, "name": "second"})
    with pytest.raises(ValueError, match="Trade_Analyst"):
        ask(wf)


def test_the_server_advertises_safe_names():
    wf = Workflow("served", memory=None)
    AgentNode(wf, "Trade Analyst", role="r", llm=CustomLLM(lambda *a, **k: "x"))
    served = WorkflowMCPServer(wf)
    assert [t.name for t in asyncio.run(served.mcp.list_tools())] == ["Trade_Analyst"]
    served.remove_tool("Trade Analyst")
    AgentNode(wf, "Trade_Analyst", role="r", llm=CustomLLM(lambda *a, **k: "x"))
    with pytest.raises(ValueError, match="Trade_Analyst"):
        WorkflowMCPServer(wf)


@pytest.mark.parametrize("transport", ["stdio", "sse"])
def test_each_call_may_come_from_a_new_event_loop(server, transport):
    if transport == "sse":
        server.start()
    wf = build(getattr(server, transport))
    assert "analysed steel" in ask(wf)
    assert "analysed steel" in ask(wf)
    asyncio.run(wf.close())


@pytest.mark.parametrize("close", [True, False], ids=["closed", "left open"])
def test_exit_is_quiet_and_leaves_no_server_behind(server, tmp_path, close):
    code = textwrap.dedent(f'''
        from test_mcp_live import ask, build
        wf = build({server.stdio!r})
        ask(wf); ask(wf)
        {"wf.close_sync()" if close else "pass"}
    ''')
    path = os.pathsep.join([os.path.dirname(__file__), *sys.path])
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=60, env={**os.environ, "PYTHONPATH": path})
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr and "Error" not in done.stderr, done.stderr
    time.sleep(0.5)
    for pid in map(int, (tmp_path / "pids").read_text().split()):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_the_call_after_a_server_restart_succeeds(server):
    server.start()
    wf = build(server.sse)
    assert "analysed steel" in ask(wf)
    server.stop()
    server.start()
    assert "analysed steel" in ask(wf)


@pytest.mark.parametrize("effects, runs, error", [
    (["crash"], 1, ToolOutcomeUnknownError), ([], 2, Exception)], ids=["effects", "read-only"])
def test_a_connection_lost_during_a_call(server, effects, runs, error):
    wf = build(server.stdio, "crash", effects=effects)
    with pytest.raises(error):
        ask(wf)
    assert server.calls.read_text().split() == ["crash"] * runs


def stream(wf):
    return "".join(wf.stream("B", "go"))


def stream_async(wf):
    async def run():
        return "".join([p async for p in wf.stream_async("B", "go")])
    return asyncio.run(run())


def send_inside_a_loop(wf):
    async def run():
        return wf.send("B", "go").content
    return asyncio.run(run())


@pytest.mark.parametrize("memory", [True, False])
@pytest.mark.parametrize("call", [
    lambda wf: wf.send("B", "go").content, send_inside_a_loop, ask, stream, stream_async],
    ids=["send", "send inside a loop", "send_async", "stream", "stream_async"])
def test_every_way_of_calling_runs_the_tool(server, call, memory):
    wf = build(server.stdio, memory=memory)
    assert call(wf) == "got analysed steel"
    if memory:
        assert stored(wf) == ["analysed steel"]


def test_the_tool_request_and_its_id_are_sent_back_to_the_model(server, monkeypatch):
    """What an OpenAI-compatible API requires of the second call of a tool turn."""
    payloads = []

    def post(url, json=None, **kwargs):
        payloads.append(json["messages"])
        first = len(payloads) == 1
        message = {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "Trade_Analyst", "arguments": '{"message": "steel"}'}}]} \
            if first else {"content": "done"}

        class Reply:
            ok, status_code = True, 200

            def json(self):
                return {"choices": [{"message": message,
                                     "finish_reason": "tool_calls" if first else "stop"}]}
        return Reply()

    monkeypatch.setattr("motif_ai.core.llm.requests.Session.post", staticmethod(post))
    wf = Workflow("mcp-live", memory=None)
    AgentNode(wf, "B", role="r", llm=LLM(model="m", endpoint="http://x"), toolset=[server.stdio])
    assert wf.send("B", "go").content == "done"
    request, result = payloads[1][-2:]
    assert request["tool_calls"] == [{"id": "c1", "type": "function", "function": {
        "name": "Trade_Analyst", "arguments": '{"message": "steel"}'}}]
    assert result == {"role": "tool", "content": "analysed steel", "tool_call_id": "c1"}


def test_a_connection_cancelled_while_opening_leaves_no_server_behind(tmp_path):
    from motif_ai.core.tool_clients import create_tool_client
    slow = tmp_path / "slow.py"
    slow.write_text(f"import os, time\nopen({str(tmp_path / 'slow.pid')!r}, 'w').write(str(os.getpid()))\n"
                    "time.sleep(60)\n")
    entry = {"name": "slow", "type": "mcp", "subtype": "stdio", "url": f"{sys.executable} {slow}"}
    agent = AgentNode(None, "B", role="r", llm=Caller(), toolset=[entry])

    async def run():
        try:
            await asyncio.wait_for(agent._ensure_connected_on_loop(entry), 1.5)
        except asyncio.TimeoutError:
            pass
    asyncio.run(run())
    pid = int((tmp_path / "slow.pid").read_text())
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(pid, 9)
    pytest.fail("the server process was left running")
