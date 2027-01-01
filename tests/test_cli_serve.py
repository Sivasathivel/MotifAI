"""``motif-ai serve`` (M7-4, FR-SRV-01): a workflow as an MCP service, one conversation per client
session, over the low-level MCP server."""
from __future__ import annotations

import contextlib
import json
import signal
import socket
import subprocess
import sys
import threading
import time

import httpx
import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client

from test_hitl import runs
from test_replay import env, motif  # noqa: F401  (fixtures and helpers)

APP = '''
from motif_ai import AgentNode, CustomLLM, Workflow, interrupt

print("this must not reach a protocol stream")

def reply(p, context=None, **kw):
    return "re:" + str(p)[-12:]

def needs_a_person(p, context=None, **kw):
    interrupt("who", key="who")
    return "never"

def slow(p, context=None, **kw):
    import time
    time.sleep(30)
    return "late"

def make(session):
    wf = Workflow("desk", instance=session)
    AgentNode(wf, "Helper", role="helps", llm=CustomLLM(reply))
    AgentNode(wf, "Asker", role="asks", llm=CustomLLM(needs_a_person))
    AgentNode(wf, "Slow", role="slow", llm=CustomLLM(slow))
    return wf

shared = Workflow("one", memory=None)
AgentNode(shared, "Solo", role="alone", llm=CustomLLM(reply))

NOT_A_WORKFLOW = 3

def wrong(session):
    wf = Workflow("desk", instance="not-" + str(session))
    AgentNode(wf, "Helper", role="helps", llm=CustomLLM(reply))
    return wf

if __name__ == "__main__":
    raise SystemExit("serve must not run the script as __main__")
'''


class Server:
    def __init__(self, tmp_path, env, *args, attr="make", transport="sse", extra_env=None):
        self.tmp = tmp_path
        (tmp_path / "motif-ai.toml").write_text('name = "svc"\n[runtime]\nshutdown_grace_s = 3\n')
        (tmp_path / "app.py").write_text(APP)
        self.ready_file = tmp_path / "ready.json"
        self.env = dict(env, **(extra_env or {}))
        self.args = [sys.executable, "-m", "motif_ai", "serve", str(tmp_path / "app.py"),
                     "--workflow", attr, "--transport", transport, "--port", "0",
                     "--ready-file", str(self.ready_file), *args]
        self.proc = None
        self.ready = None
        self.out = ""

    def start(self, wait=True):
        self.proc = subprocess.Popen(self.args, env=self.env, cwd=str(self.tmp),
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.err = []
        threading.Thread(target=lambda: self.err.extend(self.proc.stderr), daemon=True).start()
        if wait:
            # A generous cold-start ceiling: spawning Python and importing the whole dependency
            # stack (apsw, grpcio, fastembed, OTEL) can take well over 30s on a loaded CI host.
            # This only guards against a server that never starts, which 120s still catches.
            deadline = time.time() + 120
            while not self.ready_file.exists():
                assert self.proc.poll() is None, "".join(self.err)
                assert time.time() < deadline, "the server never became ready"
                time.sleep(0.05)
            self.ready = json.loads(self.ready_file.read_text())
        return self

    @property
    def url(self):
        return self.ready["url"]

    def stop(self, sig=signal.SIGTERM, timeout=30):
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            raise
        self.out = self.proc.stdout.read()
        return self.proc.returncode

    def kill(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()


@pytest.fixture
def server(tmp_path, env):
    made = []

    def build(*args, **kw):
        s = Server(tmp_path, env, *args, **kw)
        made.append(s)
        return s.start()
    yield build
    for s in made:
        s.kill()


@contextlib.asynccontextmanager
async def client(url, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else None
    async with sse_client(url, headers=headers) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


def said(result):
    return "".join(c.text for c in result.content)


async def history(session, agent="Helper"):
    got = await session.read_resource(f"workflow://desk/agents/{agent}/history")
    return json.loads(got.contents[0].text)


async def test_each_connection_has_its_own_conversation(server):
    s = server()
    assert s.ready["sessions"] == "per-client" and s.ready["port"] > 0
    async with client(s.url) as one, client(s.url) as two:
        tools = {t.name for t in (await one.list_tools()).tools}
        assert tools == {"Helper", "Asker", "Slow"}
        for _ in range(2):
            assert not (await one.call_tool("Helper", {"message": "hello"})).isError
        assert not (await two.call_tool("Helper", {"message": "hi"})).isError
        assert len(await history(one)) == 4
        assert len(await history(two)) == 2


async def test_a_named_session_resumes_after_reconnecting(server):
    s = server()
    async with client(s.url) as one:
        await one.call_tool("Helper", {"message": "first", "session": "alice"})
    async with client(s.url) as two:
        await two.call_tool("Helper", {"message": "second", "session": "alice"})
        got = await two.call_tool("Helper", {"message": "third", "session": "bob"})
        assert not got.isError
    async with client(s.url) as three:
        await three.call_tool("Helper", {"message": "x", "session": "alice"})
        shown = await three.read_resource("workflow://desk/agents/Helper/history")
        assert json.loads(shown.contents[0].text) == []         # the connection's own, not alice's


async def test_invalid_session_keys_and_the_session_limit_are_errors(server):
    s = server("--max-sessions", "2")
    async with client(s.url) as c:
        for bad in ("a/b", "a~b", "x" * 101):
            got = await c.call_tool("Helper", {"message": "m", "session": bad})
            assert got.isError
        assert not (await c.call_tool("Helper", {"message": "m", "session": "one"})).isError
        assert not (await c.call_tool("Helper", {"message": "m", "session": "two"})).isError
        over = await c.call_tool("Helper", {"message": "m", "session": "three"})
        assert over.isError and "session limit" in said(over)
        assert not (await c.call_tool("Helper", {"message": "m", "session": "one"})).isError


async def test_idle_sessions_are_closed_and_freed(server):
    s = server("--session-idle-s", "1")
    async with client(s.url) as c:
        await c.call_tool("Helper", {"message": "m", "session": "temp"})
        await asyncio_sleep(2.5)
        assert not (await c.call_tool("Helper", {"message": "m", "session": "temp"})).isError


async def asyncio_sleep(seconds):
    import asyncio
    await asyncio.sleep(seconds)


async def test_message_size_is_limited(server):
    s = server("--max-message-bytes", "100")
    async with client(s.url) as c:
        got = await c.call_tool("Helper", {"message": "x" * 101})
        assert got.isError and "limit" in said(got)
        assert not (await c.call_tool("Helper", {"message": "x" * 100})).isError


async def test_a_shared_workflow_is_one_conversation_and_takes_no_session(server):
    s = server(attr="shared")
    assert s.ready["sessions"] == "shared"
    async with client(s.url) as one, client(s.url) as two:
        await one.call_tool("Solo", {"message": "a"})
        await two.call_tool("Solo", {"message": "b"})
        got = await one.read_resource("workflow://one/agents/Solo/history")
        assert len(json.loads(got.contents[0].text)) == 4
        refused = await one.call_tool("Solo", {"message": "a", "session": "s"})
        assert refused.isError


async def test_a_call_that_needs_a_person_fails_alone_and_the_server_stays_up(server):
    s = server("--interrupt-timeout-s", "1")
    async with client(s.url) as c:
        got = await c.call_tool("Asker", {"message": "go"})
        assert got.isError and "InterruptRequired" in said(got)
        assert not (await c.call_tool("Helper", {"message": "still here"})).isError
    assert s.proc.poll() is None


async def test_calls_still_running_after_the_grace_period_end_the_run_interrupted(tmp_path, server):
    s = server()
    import asyncio
    async with client(s.url) as c:
        call = asyncio.ensure_future(c.call_tool("Slow", {"message": "wait"}))
        await asyncio.sleep(1.0)
        s.proc.send_signal(signal.SIGTERM)
        started = time.time()
        code = await asyncio.get_running_loop().run_in_executor(None, s.proc.wait, 90)
        # 143 = terminated by SIGTERM; the wall-clock bound is a no-hang guard (a clean grace-period
        # shutdown is well under 60s even on a loaded host), not a latency assertion.
        assert code == 143 and time.time() - started < 60
        call.cancel()
    row = runs(tmp_path)[-1]
    assert row["status"] == "interrupted" and row["exit_code"] == 143


async def test_the_token_is_required_when_one_is_set(server):
    s = server("--token-env", "SVC_TOKEN", extra_env={"SVC_TOKEN": "s3cret"})
    assert httpx.get(s.url.replace("/sse", "/events"), timeout=5).status_code == 401
    async with client(s.url, token="s3cret") as c:
        assert not (await c.call_tool("Helper", {"message": "m"})).isError


async def test_events_stream_carries_the_calls(server):
    s = server()
    base = s.url.replace("/sse", "/events")
    seen = []

    def listen():
        with httpx.stream("GET", base + "?kinds=op.finished", timeout=30) as response:
            for line in response.iter_lines():
                if line.startswith("data: "):
                    seen.append(json.loads(line[6:]))
                    return
    thread = threading.Thread(target=listen, daemon=True)
    thread.start()
    time.sleep(0.5)
    async with client(s.url) as c:
        await c.call_tool("Helper", {"message": "m"})
    thread.join(15)
    assert seen and seen[0]["kind"] == "op.finished" and seen[0]["workflow_id"].startswith("desk")
    assert httpx.get(base + "?kinds=nonsense", timeout=5).status_code == 400
    assert httpx.get(base + "?session=nobody", timeout=5).status_code == 404


async def test_a_factory_that_ignores_the_session_is_an_error_not_a_shared_chat(server):
    s = server(attr="wrong")
    async with client(s.url) as c:
        got = await c.call_tool("Helper", {"message": "m"})
        assert got.isError and "instance=session" in said(got)


async def test_max_ops_stops_the_server_cleanly_for_its_supervisor(tmp_path, server):
    s = server("--max-ops", "3")
    assert s.ready["max_ops"] == 3
    async with client(s.url) as c:
        for i in range(3):
            got = await c.call_tool("Helper", {"message": f"m{i}"})
            assert not got.isError
    deadline = time.time() + 60          # no-hang ceiling for a clean self-stop, not a latency bound
    while s.proc.poll() is None and time.time() < deadline:
        time.sleep(0.1)
    assert s.proc.returncode == 0
    row = runs(tmp_path)[-1]
    assert row["status"] == "completed" and row["exit_code"] == 0


def test_max_ops_must_be_positive(tmp_path, env):
    (tmp_path / "app.py").write_text(APP)
    done = motif(tmp_path, env, "serve", str(tmp_path / "app.py"), "--workflow", "make",
                 "--port", "0", "--max-ops", "0")
    assert done.returncode == 2 and "--max-ops" in done.stderr


def test_sigterm_drains_and_ends_the_run_cleanly(tmp_path, env, server):
    s = server()
    assert s.stop() == 0
    row = runs(tmp_path)[-1]
    assert row["status"] == "completed" and row["exit_code"] == 0
    assert json.loads(row["config_json"])["served"]["transport"] == "sse"


def test_the_ready_line_is_on_stdout_for_sse(tmp_path, env, server):
    s = server()
    s.stop()
    line = json.loads(s.out.splitlines()[0])
    assert line["event"] == "ready" and line["run_id"] == s.ready["run_id"]
    assert line["max_inflight"] == 64                # the cap on model calls in flight is visible (BM-20)
    assert "must not reach" not in s.out.split("\n", 1)[0]


def test_replay_and_resume_refuse_a_serve_run(tmp_path, env, server):
    s = server()
    s.stop()
    run = runs(tmp_path)[-1]["run_id"]
    for command in ("replay", "resume"):
        done = motif(tmp_path, env, command, run)
        assert done.returncode == 4 and "serve" in done.stderr


def test_a_non_loopback_bind_needs_a_token(tmp_path, env):
    (tmp_path / "app.py").write_text(APP)
    done = motif(tmp_path, env, "serve", str(tmp_path / "app.py"), "--workflow", "make",
                 "--host", "0.0.0.0", "--port", "0")
    assert done.returncode == 2 and "token" in done.stderr


def test_a_port_in_use_is_refused_before_the_run(tmp_path, env):
    (tmp_path / "app.py").write_text(APP)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen(1)
        done = motif(tmp_path, env, "serve", str(tmp_path / "app.py"), "--workflow", "make",
                     "--port", str(taken.getsockname()[1]))
    assert done.returncode == 2 and "cannot listen" in done.stderr


def test_usage_errors(tmp_path, env):
    (tmp_path / "app.py").write_text(APP)
    app = str(tmp_path / "app.py")
    missing = motif(tmp_path, env, "serve", app, "--workflow", "nothing_here", "--port", "0")
    assert missing.returncode == 2 and "defines no" in missing.stderr
    not_callable = motif(tmp_path, env, "serve", app, "--workflow", "NOT_A_WORKFLOW", "--port", "0")
    assert not_callable.returncode == 2 and "must be a Workflow" in not_callable.stderr
    no_token = motif(tmp_path, env, "serve", app, "--workflow", "make", "--port", "0",
                     "--token-env", "NOT_SET_ANYWHERE")
    assert no_token.returncode == 2 and "NOT_SET_ANYWHERE" in no_token.stderr


async def test_stdio_transport_keeps_the_application_out_of_the_protocol(tmp_path, env):
    (tmp_path / "motif-ai.toml").write_text('name = "svc"\n')
    (tmp_path / "app.py").write_text(APP)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "motif_ai", "serve", str(tmp_path / "app.py"), "--workflow", "make",
              "--transport", "stdio"], env=env, cwd=str(tmp_path))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            got = await session.call_tool("Helper", {"message": "over stdio"})
            assert not got.isError and said(got).startswith("re:")
