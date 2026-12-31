"""M6c-2c: ``Workflow.stream_events`` yields everything a turn makes (text, media, tool events) in order."""
from __future__ import annotations

import asyncio
import time

import pytest

from motif_ai import AgentNode, MaintenanceConfig, MemoryConfig, Workflow
from motif_ai.core.agent_fifo import configure_agent_fifo
from motif_ai.core.llm import Message, StreamFinished, ToolCallMessage, ToolCallRequest
from motif_ai.core.observability import ToolCallEnd, ToolCallStart
from motif_ai.core.providers.base import MediaDelta, TextDelta
from motif_ai.core.providers.media import AudioPart, ImagePart

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 16


def _image():
    return ImagePart(mime_type="image/png", data=PNG)


class Maker:
    """A streaming model: ``script`` is a list of (text pieces, media parts, tool call or None)."""
    supports_streaming = True

    def __init__(self, script):
        self.script = list(script)

    def stream_events(self, messages, tools=None, **kw):
        pieces, parts, call = self.script.pop(0)
        for p in pieces:
            yield TextDelta(p)
        for i, part in enumerate(parts):
            yield MediaDelta(i, part.kind, part.mime_type, part.data)
        text = "".join(pieces)
        if call:
            yield StreamFinished(ToolCallMessage(role="assistant", content=text, parts=list(parts) or None, tool_calls=[
                ToolCallRequest(tool_call_id="c1", tool_name=call[0], arguments=call[1])]))
        else:
            yield StreamFinished(Message(role="assistant", content=text, parts=list(parts) or None))


@pytest.fixture(autouse=True)
def _reset():
    configure_agent_fifo(False)
    yield
    configure_agent_fifo(False)


def _memory():
    return MemoryConfig(require_vectors=False, maintenance=MaintenanceConfig(enabled=False))


def _agent(model, memory=None, tool=False):
    wf = Workflow("ev", memory=memory)
    ran = []
    if tool:
        agent = AgentNode(wf, "A", role="r", llm=model, toolset=[{"name": "bank", "effects": []}])

        async def schemas():
            agent._tool_owner = {"lookup": "bank"}
            return []

        async def call(name, arguments):
            ran.append((name, arguments))
            if name == "lookup" and arguments.get("fail"):
                return "Tool error: boom"
            return "balance 10"
        agent.get_tool_schemas, agent._invoke_tool = schemas, call
    else:
        AgentNode(wf, "A", role="r", llm=model)
    return wf, ran


def _run(wf, previews=False, text="q"):
    gen = wf.stream_events("A", text, previews=previews)
    seen = []
    try:
        while True:
            seen.append(next(gen))
    except StopIteration as done:
        return seen, done.value


def _kinds(seen):
    return [type(e).__name__ if not isinstance(e, str) else "text" for e in seen]


def test_text_media_and_the_message_parts_come_in_order():
    wf, _ = _agent(Maker([(["Here ", "it is."], [_image()], None)]))
    seen, reply = _run(wf)
    assert _kinds(seen) == ["text", "text", "MediaDelta"] and seen[:2] == ["Here ", "it is."]
    assert seen[2].data == PNG and seen[2].kind == "image"
    assert reply.content == "Here it is." and [p.data for p in reply.parts] == [PNG]


def test_stream_still_yields_text_only_and_returns_the_parts():
    wf, _ = _agent(Maker([(["Hi"], [_image()], None)]))
    gen = wf.stream("A", "q")
    got = []
    try:
        while True:
            got.append(next(gen))
    except StopIteration as done:
        reply = done.value
    assert got == ["Hi"] and [p.data for p in reply.parts] == [PNG]


def test_tool_events_come_before_and_after_the_round_without_previews():
    model = Maker([(["Checking."], [], ("lookup", {"q": "secret"})), (["10."], [_image()], None)])
    wf, ran = _agent(model, tool=True)
    seen, reply = _run(wf)
    kinds = _kinds(seen)
    assert kinds.index("ToolCallStart") < kinds.index("ToolCallEnd") < kinds.index("MediaDelta")
    start = next(e for e in seen if isinstance(e, ToolCallStart))
    end = next(e for e in seen if isinstance(e, ToolCallEnd))
    assert start.tool_name == end.tool_name == "lookup" and start.span_id == end.span_id
    assert not start.arguments_preview and not end.result_preview and not end.is_error
    assert ran == [("lookup", {"q": "secret"})] and reply.content == "10."


def test_previews_are_opt_in():
    model = Maker([(["x"], [], ("lookup", {"q": "secret"})), (["y"], [], None)])
    wf, _ = _agent(model, tool=True)
    seen, _ = _run(wf, previews=True)
    start = next(e for e in seen if isinstance(e, ToolCallStart))
    end = next(e for e in seen if isinstance(e, ToolCallEnd))
    assert "secret" in start.arguments_preview and "balance" in end.result_preview


def test_a_failed_tool_is_marked():
    model = Maker([(["x"], [], ("lookup", {"fail": True})), (["y"], [], None)])
    wf, _ = _agent(model, tool=True)
    seen, _ = _run(wf)
    assert next(e for e in seen if isinstance(e, ToolCallEnd)).is_error is True


def test_plain_stream_never_shows_tool_events():
    model = Maker([(["x"], [], ("lookup", {"q": 1})), (["y"], [_image()], None)])
    wf, _ = _agent(model, tool=True)
    assert all(isinstance(p, str) for p in wf.stream("A", "q"))


def test_with_memory_the_stream_is_read_to_its_end_and_the_parts_are_whole():
    wf, _ = _agent(Maker([(["Here."], [_image()], None)]), memory=_memory())
    seen, reply = _run(wf)
    assert "MediaDelta" in _kinds(seen) and [p.data for p in reply.parts] == [PNG]
    wf.close_sync()


def test_with_memory_a_plain_stream_waits_for_media_it_has_seen():
    wf, _ = _agent(Maker([(["Here."], [_image()], None)]), memory=_memory())
    gen = wf.stream("A", "q")
    got = []
    try:
        while True:
            got.append(next(gen))
    except StopIteration as done:
        reply = done.value
    assert got == ["Here."] and [p.data for p in reply.parts] == [PNG]
    wf.close_sync()


def test_audio_chunks_share_an_index():
    class Speaker(Maker):
        def stream_events(self, messages, tools=None, **kw):
            yield TextDelta("Say")
            yield MediaDelta(0, "audio", "audio/wav", b"ab")
            yield MediaDelta(0, "audio", "audio/wav", b"cd")
            yield StreamFinished(Message(role="assistant", content="Say",
                                         parts=[AudioPart(mime_type="audio/wav", data=b"abcd")]))
    wf, _ = _agent(Speaker([]))
    seen, reply = _run(wf)
    media = [e for e in seen if isinstance(e, MediaDelta)]
    assert [m.index for m in media] == [0, 0] and b"".join(m.data for m in media) == b"abcd"
    assert reply.parts[0].data == b"abcd"


def test_a_model_that_cannot_stream_gives_its_media_whole():
    class Whole:
        supports_streaming = False

        def chat(self, messages, tools=None, **kw):
            return Message(role="assistant", content="ok", parts=[_image()])
    wf, _ = _agent(Whole())
    seen, reply = _run(wf)
    assert "ok" in seen and any(isinstance(e, MediaDelta) for e in seen) and reply.parts


def test_the_async_twin_yields_the_same_events():
    model = Maker([(["a"], [], ("lookup", {"q": 1})), (["b"], [_image()], None)])
    wf, _ = _agent(model, tool=True)

    async def go():
        return [e async for e in wf.stream_events_async("A", "q")]
    kinds = _kinds(asyncio.run(go()))
    assert kinds == ["text", "ToolCallStart", "ToolCallEnd", "text", "text", "MediaDelta"] or \
        {"ToolCallStart", "ToolCallEnd", "MediaDelta"} <= set(kinds)


def test_closing_an_async_event_stream_gives_the_turn_back():
    configure_agent_fifo(True)
    wf, _ = _agent(Maker([(["a", "b", "c"], [], None)] * 2))
    fifo = wf.agent_states["A"].fifo

    async def go():
        agen = wf.stream_events_async("A", "q")
        await agen.__anext__()
        await agen.aclose()
    asyncio.run(go())
    assert not fifo._held and not fifo._queue


STREAM_APP = '''
import os, sys
from motif_ai import AgentNode, Workflow
from motif_ai.core.llm import Message, StreamFinished
from motif_ai.core.providers.base import MediaDelta, TextDelta
from motif_ai.core.providers.media import ImagePart

COUNT = os.environ["CALLS_FILE"]
PNG = b"\\x89PNG\\r\\n\\x1a\\n" + b"7" * 100

class Maker:
    supports_streaming = True
    def stream_events(self, messages, tools=None, **kw):
        with open(COUNT, "a") as f:
            f.write("model\\n")
        yield TextDelta("here")
        yield MediaDelta(0, "image", "image/png", PNG)
        yield StreamFinished(Message(role="assistant", content="here", parts=[ImagePart.from_bytes(PNG, name="o.png")]))

wf = Workflow("w", memory=None)
AgentNode(wf, "A", role="r", llm=Maker())
gen = wf.stream_events("A", "draw")
seen = []
try:
    while True:
        e = next(gen)
        seen.append(e if isinstance(e, str) else (type(e).__name__, len(e.data)))
except StopIteration as done:
    print("SEEN", seen, len(done.value.parts or []))
sys.exit(0)
'''


def test_a_streamed_turn_is_recorded_with_its_media_and_replayed_as_text_then_whole_media(tmp_path):
    import os
    import subprocess
    import sys
    pytest.importorskip("apsw")
    env = dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"), CALLS_FILE=str(tmp_path / "calls.txt"))
    script = tmp_path / "app.py"
    script.write_text(STREAM_APP)

    def motif(*args):
        return subprocess.run([sys.executable, "-m", "motif_ai", *args], capture_output=True, text=True,
                              env=env, cwd=str(tmp_path), stdin=subprocess.DEVNULL)
    done = motif("run", str(script))
    assert done.returncode == 0, done.stderr
    assert "SEEN ['here', ('MediaDelta', 108)] 1" in done.stdout
    from motif_ai.runtime.runstore import RunStore
    runs = tmp_path / "data" / "runs"
    store = RunStore([str(runs / n) for n in os.listdir(runs) if n.endswith(".db")][0], create=False)
    run = store.list_runs()[0]["run_id"]
    import json
    row = store._query("SELECT phases_json FROM turn_provenance WHERE run_id=?", (run,))[0]
    made = json.loads(row["phases_json"])["media_out"]
    assert len(made) == 1 and made[0]["stored"] is True and store.read_media(made[0]["ref"]).startswith(b"\x89PNG")
    store.close()
    again = motif("replay", run)
    assert again.returncode == 0, again.stderr
    assert "SEEN ['here', ('MediaDelta', 108)] 1" in again.stdout
    assert open(env["CALLS_FILE"]).read().split().count("model") == 1


# -- M6c-2d: media that comes after stream() has returned is told, not lost silently ------------------------------

BLOCK = '<motif_state>{"topic": "t", "summary": "s", "state_variables": {}}</motif_state>'


class LateMaker:
    """Text and the state block first (the visible reply is complete), the picture a moment later."""
    supports_streaming = True

    def __init__(self, delay=0.3, media_first=False):
        self.delay, self.media_first = delay, media_first

    def stream_events(self, messages, tools=None, **kw):
        part = _image()
        if self.media_first:
            yield MediaDelta(0, part.kind, part.mime_type, part.data)
        yield TextDelta("Here it is.")
        yield TextDelta(BLOCK)
        time.sleep(self.delay)
        if not self.media_first:
            yield MediaDelta(0, part.kind, part.mime_type, part.data)
        yield StreamFinished(Message(role="assistant", content="Here it is." + BLOCK, parts=[part]))


def _plain(wf, text="q"):
    gen = wf.stream("A", text)
    got = []
    try:
        while True:
            got.append(next(gen))
    except StopIteration as done:
        return got, done.value


@pytest.fixture
def events_seen(monkeypatch):
    from motif_ai.core import workflow as workflow_module
    seen = []
    real = workflow_module._events.publish
    monkeypatch.setattr(workflow_module._events, "publish",
                        lambda kind, **kw: (seen.append((kind, kw)), real(kind, **kw))[1])
    return seen


def _late(seen):
    return [kw["data"] for kind, kw in seen if kind == "custom" and kw["data"].get("name") == "stream.late_media"]


def test_media_after_the_returned_reply_is_reported_as_an_event_and_a_warning(caplog, events_seen):
    wf, _ = _agent(LateMaker(), memory=_memory())
    with caplog.at_level("WARNING", logger="motif_ai.core.workflow"):
        got, reply = _plain(wf)
        assert "".join(got) == "Here it is." and not reply.parts           # the reply is out before the picture
        wf.agent_states["A"].memory.wait_pending()
        deadline = time.time() + 5
        while not _late(events_seen) and time.time() < deadline:
            time.sleep(0.05)
    assert _late(events_seen) == [{"name": "stream.late_media", "count": 1, "kinds": ["image"]}]
    warned = [r for r in caplog.records if "after Workflow.stream() had returned" in r.getMessage()]
    assert len(warned) == 1 and "stream_events" in warned[0].getMessage() and "early_return=False" in warned[0].getMessage()
    wf.close_sync()


def test_the_warning_is_logged_once_per_workflow_but_every_turn_is_an_event(caplog, events_seen):
    wf, _ = _agent(LateMaker(delay=0.1), memory=_memory())
    with caplog.at_level("WARNING", logger="motif_ai.core.workflow"):
        for _ in range(2):
            _plain(wf)
            wf.agent_states["A"].memory.wait_pending()
        deadline = time.time() + 5
        while len(_late(events_seen)) < 2 and time.time() < deadline:
            time.sleep(0.05)
    assert len(_late(events_seen)) == 2
    assert len([r for r in caplog.records if "after Workflow.stream() had returned" in r.getMessage()]) == 1
    wf.close_sync()


def test_media_that_came_before_the_reply_is_in_it_and_nothing_is_said(caplog, events_seen):
    wf, _ = _agent(LateMaker(delay=0.1, media_first=True), memory=_memory())
    with caplog.at_level("WARNING", logger="motif_ai.core.workflow"):
        _, reply = _plain(wf)
        wf.agent_states["A"].memory.wait_pending()
        time.sleep(0.3)
    assert [p.data for p in reply.parts] == [PNG]
    assert _late(events_seen) == [] and not [r for r in caplog.records if "had returned" in r.getMessage()]
    wf.close_sync()


def test_stream_events_and_early_return_off_never_lose_media(caplog, events_seen):
    wf, _ = _agent(LateMaker(delay=0.1), memory=_memory())
    _, reply = _run(wf)
    assert [p.data for p in reply.parts] == [PNG]
    wf.close_sync()
    off = MemoryConfig(require_vectors=False, early_return=False, maintenance=MaintenanceConfig(enabled=False))
    wf2, _ = _agent(LateMaker(delay=0.1), memory=off)
    _, reply2 = _plain(wf2)
    assert [p.data for p in reply2.parts] == [PNG]
    time.sleep(0.2)
    assert _late(events_seen) == [] and not [r for r in caplog.records if "had returned" in r.getMessage()]
    wf2.close_sync()
