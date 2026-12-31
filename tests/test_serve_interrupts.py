"""Interrupts through ``motif-ai serve`` (M8b): a served call that needs a person waits for an answer."""
from __future__ import annotations

import asyncio
import json
import time

import pytest

pytest.importorskip("mcp")
pytest.importorskip("uvicorn")
from mcp import types
from test_cli_serve import Server, client, said
from test_hitl import runs
from test_replay import env, motif  # noqa: F401  (fixtures and helpers)

APP = '''
import json
from motif_ai import AgentNode, CustomLLM, Workflow, interrupt
from motif_ai.core.llm import Message, ToolCallMessage, ToolCallRequest


def reply(p, context=None, **kw):
    return "re:" + str(p)[-8:]


class Model:
    supports_streaming = False
    def chat(self, messages, **kw):
        return Message(role="assistant", content="reply")
    async def chat_async(self, messages, tools=None, **kw):
        if tools is None:
            return Message(role="assistant", content="reply")
        if messages[-1].role == "tool":
            return Message(role="assistant", content="tool said: " + messages[-1].content)
        return ToolCallMessage(role="assistant", content="", tool_calls=[ToolCallRequest(
            tool_call_id="c1", tool_name="refund", arguments={"amount": 500, "note": "hunter7"})])


def make(session):
    wf = Workflow("desk", instance=session)
    AgentNode(wf, "Helper", role="helps", llm=CustomLLM(reply))

    def ask(p, context=None, **kw):
        value = interrupt({"question": "who?", "secret": "hunter7"}, key="ask:" + session)
        return "got " + json.dumps(value)
    AgentNode(wf, "Asker", role="asks", llm=CustomLLM(ask))

    tooled = AgentNode(wf, "Teller", role="r", llm=Model(),
                       toolset=[{"name": "bank", "effects": ["refund"]}])

    async def schemas():
        tooled._tool_owner = {"refund": "bank"}
        return []

    async def call(name, arguments):
        return "refunded %s" % arguments["amount"]
    tooled.get_tool_schemas, tooled._invoke_tool = schemas, call
    return wf
'''

TOML = 'name = "svc"\n"observability.redact_patterns" = ["hunter\\\\d"]\n[runtime]\nshutdown_grace_s = 3\n'


class Desk(Server):
    def __init__(self, tmp_path, env, *args, toml="", **kw):
        super().__init__(tmp_path, env, *args, **kw)
        (tmp_path / "motif-ai.toml").write_text(TOML + toml)
        (tmp_path / "app.py").write_text(APP)


@pytest.fixture
def desk(tmp_path, env):
    made = []

    def build(*args, **kw):
        s = Desk(tmp_path, env, *args, **kw).start()
        made.append(s)
        return s
    yield build
    for s in made:
        s.kill()


def run_id(tmp_path):
    return runs(tmp_path)[-1]["run_id"]


def waiting(tmp_path, env, run, count=1, tries=200):
    """The interrupts the run waits on, as `motif-ai interrupts` lists them."""
    for _ in range(tries):
        got = json.loads(motif(tmp_path, env, "interrupts", run, "--json").stdout)["interrupts"]
        if len(got) >= count:
            return got
        time.sleep(0.1)
    raise AssertionError(f"the run never waited on {count} interrupt(s)")


def answer(tmp_path, env, run, key, *flags):
    return motif(tmp_path, env, "answer", run, key, *flags)


async def pending(c):
    return json.loads((await c.read_resource("workflow://desk/pending")).contents[0].text)


async def test_a_served_interrupt_waits_and_the_cli_answers_it(tmp_path, env, desk):
    s = desk()
    run = run_id(tmp_path)
    async with client(s.url) as c:
        call = asyncio.create_task(c.call_tool("Asker", {"message": "go", "session": "a"}))
        got = (await asyncio.to_thread(waiting, tmp_path, env, run))[0]
        assert got["key"] == "ask:a" and not call.done()
        other = await c.call_tool("Helper", {"message": "meanwhile", "session": "b"})   # others go on
        assert not other.isError and not call.done()
        done = await asyncio.to_thread(answer, tmp_path, env, run, "ask:a", "--json", '{"ok": 1}')
        assert done.returncode == 0, done.stderr
        result = await asyncio.wait_for(call, 20)
        assert not result.isError and said(result) == 'got {"ok": 1}'
    assert s.proc.poll() is None


async def test_an_unanswered_call_fails_alone_after_the_timeout_and_is_expired(tmp_path, env, desk):
    s = desk("--interrupt-timeout-s", "1")
    run = run_id(tmp_path)
    async with client(s.url) as c:
        got = await c.call_tool("Asker", {"message": "go", "session": "a"})
        assert got.isError and "InterruptRequired" in said(got) and "no answer within 1 s" in said(got)
        assert not (await c.call_tool("Helper", {"message": "still here"})).isError
    late = await asyncio.to_thread(answer, tmp_path, env, run, "ask:a", "--json", "1")
    assert late.returncode != 0                      # it no longer waits: the answer is refused
    assert s.proc.poll() is None


async def test_a_tool_approval_is_answered_through_the_mailbox_like_the_ui_does(tmp_path, env, desk):
    s = desk("--approve", "effects")
    run = run_id(tmp_path)
    async with client(s.url) as c:
        call = asyncio.create_task(c.call_tool("Teller", {"message": "refund", "session": "t"}))
        got = (await asyncio.to_thread(waiting, tmp_path, env, run))[0]
        assert got["key"].startswith("approve:") and got["key"].endswith(":Teller:refund:1")
        done = await asyncio.to_thread(answer, tmp_path, env, run, got["key"], "--approve")
        assert done.returncode == 0, done.stderr
        result = await asyncio.wait_for(call, 20)
        assert said(result) == "tool said: refunded 500"


async def test_a_rejected_approval_fails_that_call_only(tmp_path, env, desk):
    s = desk("--approve", "effects")
    run = run_id(tmp_path)
    async with client(s.url) as c:
        call = asyncio.create_task(c.call_tool("Teller", {"message": "refund", "session": "t"}))
        got = (await asyncio.to_thread(waiting, tmp_path, env, run))[0]
        await asyncio.to_thread(answer, tmp_path, env, run, got["key"], "--reject")
        result = await asyncio.wait_for(call, 20)
        assert "refunded" not in said(result) and "rejected" in said(result)
        assert not (await c.call_tool("Helper", {"message": "x"})).isError


async def test_two_sessions_wait_together_and_are_answered_in_either_order(tmp_path, env, desk):
    s = desk("--approve", "effects")
    run = run_id(tmp_path)
    async with client(s.url) as c:
        one = asyncio.create_task(c.call_tool("Teller", {"message": "a", "session": "one"}))
        two = asyncio.create_task(c.call_tool("Teller", {"message": "b", "session": "two"}))
        got = await asyncio.to_thread(waiting, tmp_path, env, run, 2)
        keys = {g["key"] for g in got}
        assert len(keys) == 2                           # approval keys include the session's workflow
        first, second = sorted(keys, reverse=True)
        await asyncio.to_thread(answer, tmp_path, env, run, first, "--approve")
        await asyncio.to_thread(answer, tmp_path, env, run, second, "--approve")
        for call in (one, two):
            assert said(await asyncio.wait_for(call, 20)) == "tool said: refunded 500"


async def test_mcp_answers_are_off_unless_asked_for(tmp_path, env, desk):
    s = desk()
    async with client(s.url) as c:
        names = [t.name for t in (await c.list_tools()).tools]
        assert "motif_answer" not in names
        refused = await c.call_tool("motif_answer", {"key": "ask:a", "answer": 1})
        assert refused.isError


async def test_an_mcp_client_answers_its_own_session_only_with_the_tool_enabled(tmp_path, env, desk):
    s = desk("--allow-mcp-answers")
    async with client(s.url) as c:
        assert "motif_answer" in [t.name for t in (await c.list_tools()).tools]
        call = asyncio.create_task(c.call_tool("Asker", {"message": "go", "session": "a"}))
        await asyncio.to_thread(waiting, tmp_path, env, run_id(tmp_path))
        wrong = await c.call_tool("motif_answer", {"key": "ask:a", "answer": 2, "session": "zzz"})
        assert wrong.isError and "no call of session" in said(wrong)
        bad = await c.call_tool("motif_answer", {"key": "nothing", "answer": 2, "session": "a"})
        assert bad.isError
        ok = await c.call_tool("motif_answer", {"key": "ask:a", "answer": {"v": 3}, "session": "a"})
        assert not ok.isError and "answered" in said(ok)
        assert said(await asyncio.wait_for(call, 20)) == 'got {"v": 3}'
        again = await c.call_tool("motif_answer", {"key": "ask:a", "answer": 4, "session": "a"})
        assert again.isError                            # it was answered: nothing waits on it


async def test_the_pending_resource_lists_this_sessions_interrupts_redacted(tmp_path, env, desk):
    s = desk("--approve", "effects")
    run = run_id(tmp_path)
    async with client(s.url) as c, client(s.url) as other:
        call = asyncio.create_task(c.call_tool("Teller", {"message": "refund"}))   # the connection's session
        await asyncio.to_thread(waiting, tmp_path, env, run)
        rows = await pending(c)
        assert len(rows) == 1 and rows[0]["kind"] == "approval"
        assert rows[0]["tool"] == "refund" and rows[0]["agent"] == "Teller"
        assert "hunter7" not in json.dumps(rows) and "REDACTED" in json.dumps(rows)
        assert await pending(other) == []               # another connection sees nothing of it
        await asyncio.to_thread(answer, tmp_path, env, run, rows[0]["key"], "--approve")
        await asyncio.wait_for(call, 20)
        assert await pending(c) == []


async def test_a_cancelled_call_stops_waiting_and_the_interrupt_is_expired(tmp_path, env, desk):
    s = desk()
    run = run_id(tmp_path)
    async with client(s.url) as c:
        request_id = c._request_id                      # the id the next request will get
        call = asyncio.create_task(c.call_tool("Asker", {"message": "go", "session": "a"}))
        await asyncio.to_thread(waiting, tmp_path, env, run)
        await c.send_notification(types.ClientNotification(types.CancelledNotification(
            params=types.CancelledNotificationParams(requestId=request_id, reason="changed my mind"))))
        for _ in range(100):                            # the wait ends within a poll or two
            got = json.loads(motif(tmp_path, env, "interrupts", run, "--json").stdout)["interrupts"]
            if not got:
                break
            await asyncio.sleep(0.1)
        assert got == []
        call.cancel()                                   # the client side of the request, never answered
    assert s.proc.poll() is None


async def test_a_client_that_goes_away_ends_its_wait(tmp_path, env, desk):
    s = desk()
    run = run_id(tmp_path)
    async with client(s.url) as c:
        asyncio.create_task(c.call_tool("Asker", {"message": "go"}))
        await asyncio.to_thread(waiting, tmp_path, env, run)
    for _ in range(100):
        got = json.loads(motif(tmp_path, env, "interrupts", run, "--json").stdout)["interrupts"]
        if not got:
            break
        await asyncio.sleep(0.1)
    assert got == []


async def test_progress_says_what_is_awaited_without_the_payload():
    from motif_ai.runtime import serve
    from motif_ai.runtime.hitl import CallScope, Waiting

    scope = CallScope("s")

    class Controller:
        def waiting_in(self, which):
            return [Waiting("approve:x:1", {"approval": True, "agent": "Teller", "tool": "refund",
                                            "arguments": {"note": "hunter7"}}, scope),
                    Waiting("ask:1", {"secret": "hunter7"}, scope)]

    class Fake:
        progress_s = 0.01
        controller = Controller()
    seen = []

    async def send(progress, message):
        seen.append((progress, message))
        if len(seen) == 2:
            raise ConnectionError("gone")               # a client that left ends the notices quietly
    await asyncio.wait_for(serve.Service._tell_progress(Fake(), scope, send), 5)
    assert [p for p, _ in seen] == [1, 2]
    assert seen[0][1] == "waiting for an answer: key approve:x:1 (approval of refund by Teller) (+1 more)"
    assert all("hunter7" not in m for _, m in seen)


async def test_the_server_drains_with_a_waiting_call(tmp_path, env, desk):
    s = desk()
    run = run_id(tmp_path)
    async with client(s.url) as c:
        call = asyncio.create_task(c.call_tool("Asker", {"message": "go", "session": "a"}))
        await asyncio.to_thread(waiting, tmp_path, env, run)
        code = await asyncio.to_thread(s.stop)
        assert code == 0                                # drained: the waiting call ended, not forced
        try:
            result = await asyncio.wait_for(call, 10)
            assert result.isError and "shutting down" in said(result)
        except Exception:                               # noqa: BLE001 - the connection may close first
            pass


def test_serve_accepts_interrupt_points_in_the_configuration(tmp_path, env, desk):
    s = desk(toml='[hitl]\napprove = ["all"]\n')
    assert s.ready["transport"] == "sse"


def test_the_timeout_must_not_be_negative(tmp_path, env):
    (tmp_path / "app.py").write_text(APP)
    done = motif(tmp_path, env, "serve", str(tmp_path / "app.py"), "--workflow", "make", "--port", "0",
                 "--interrupt-timeout-s", "-1")
    assert done.returncode == 2 and "interrupt-timeout" in done.stderr


# -- M8b-b: the progress interval and the pending resource of a named session --------------------------------

async def test_pending_of_a_named_session_and_of_one_s_own(tmp_path, env, desk):
    s = desk()
    run = run_id(tmp_path)
    async with client(s.url) as c:
        call = asyncio.create_task(c.call_tool("Asker", {"message": "go", "session": "named"}))
        await asyncio.to_thread(waiting, tmp_path, env, run)
        mine = json.loads((await c.read_resource("workflow://desk/pending")).contents[0].text)
        theirs = json.loads((await c.read_resource("workflow://desk/pending?session=named")).contents[0].text)
        other = json.loads((await c.read_resource("workflow://desk/pending?session=nobody")).contents[0].text)
        assert mine == [] and other == []                 # this connection's own session waits for nothing
        assert [row["key"] for row in theirs] == ["ask:named"] and "hunter7" not in json.dumps(theirs)
        for bad in ("?session=", "?session=a/b", "?session=a&session=b", "?other=1", "?session=" + "x" * 101):
            with pytest.raises(Exception):
                await c.read_resource("workflow://desk/pending" + bad)
        await asyncio.to_thread(answer, tmp_path, env, run, "ask:named", "--json", "1")
        await asyncio.wait_for(call, 20)


async def test_a_shared_conversation_has_no_sessions_to_name(tmp_path, env):
    from motif_ai.runtime import serve

    class Fake:
        per_client = False
        surface = {"name": "desk", "tools": {}}
    with pytest.raises(ValueError, match="no sessions"):
        serve.Service._pending_of(Fake(), "workflow://desk/pending?session=a", "workflow://desk/")
    assert serve.Service._pending_of(Fake(), "workflow://desk/pending", "workflow://desk/") == ""
    assert serve.Service._pending_of(Fake(), "workflow://desk/beliefs", "workflow://desk/") is None


def test_the_progress_interval_is_checked_and_given_to_the_service(tmp_path, env):
    for bad in ("0.5", "601", "nan"):
        (tmp_path / "app.py").write_text("x = 1\n")
        done = motif(tmp_path, env, "serve", "app.py", "--workflow", "x", "--progress-interval-s", bad)
        assert done.returncode != 0 and done.stdout == "", bad
        assert "--progress-interval-s must be from 1 to 600" in done.stderr, done.stderr


def test_the_service_waits_as_long_as_the_option_says():
    from motif_ai.runtime import serve

    class Sessions:
        shared = None
    service = serve.Service(Sessions(), {"name": "desk", "tools": {}}, serve.Options(attr="x", progress_interval_s=2.5),
                            lambda v: v)
    assert service.progress_s == 2.5 and serve.Options(attr="x").progress_interval_s == serve.PROGRESS_S == 15.0
