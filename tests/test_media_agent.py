"""Media through an agent's turn (M7b-6a-2a): ``send``/``send_async``/``stream``/``stream_async`` take ``parts=``;
the model sees them in that turn only, memory and history keep the words and a marker; a model's media comes back
on the reply; events show a summary, never bytes; a recorded model call keeps what it was sent and what it made."""
from __future__ import annotations

import asyncio
import base64
import json

import pytest

from motif_ai import (AgentNode, CustomLLM, ImagePart, LLM, MaintenanceConfig, MediaLimits, MemoryConfig, Message,
                      Workflow, set_media_limits)
from motif_ai.core.exceptions import LLMError
from motif_ai.core.nodes import _decode_reply, _encode_reply, _model_payload
from motif_ai.core.observability import AgentCallStart
from motif_ai.core.providers import Gemini
from motif_ai.core.providers.media import media_limits
from test_providers import JSON, SSE, fixture, server  # noqa: F401  (the local-server fixture)

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 2000


@pytest.fixture(autouse=True)
def default_limits():
    previous = media_limits()
    yield
    set_media_limits(previous)


class Seen:
    """A model that records the conversation it is given."""

    def __init__(self):
        self.contexts = []

    def llm(self):
        def generate(prompt, context=None, **kwargs):
            self.contexts.append(list(context))
            return "I see it. <motif_state>{\"topic\": \"t\", \"summary\": \"s\"}</motif_state>"
        return CustomLLM(generate)


def plain(model):
    wf = Workflow("w", memory=None)
    AgentNode(wf, "A", role="r", llm=model.llm())
    return wf


def remembering(model, **config):
    wf = Workflow("w", memory=MemoryConfig(durable=False, min_similarity=None,
                                           maintenance=MaintenanceConfig(enabled=False), **config))
    AgentNode(wf, "A", role="r", llm=model.llm())
    return wf


def last_user(context):
    return [m for m in context if m.role == "user"][-1]


@pytest.mark.parametrize("build", [plain, remembering])
def test_the_model_sees_the_media_in_its_turn_and_later_turns_see_only_a_marker(build):
    model = Seen()
    wf = build(model)
    image = ImagePart.from_bytes(PNG, name="cat.png")
    wf.send("A", "what is this?", parts=[image])
    sent = last_user(model.contexts[0])
    assert sent.parts == [image] and sent.content.startswith("what is this?") and "[image: cat.png, 2 KB]" in sent.content
    wf.send("A", "and now?")
    context = model.contexts[1]
    assert all(not m.parts for m in context)
    assert any("[image: cat.png, 2 KB]" in (m.content or "") for m in context)         # the words stay


@pytest.mark.parametrize("build", [plain, remembering])
def test_the_async_turn_does_the_same(build):
    model = Seen()
    wf = build(model)
    asyncio.run(wf.send_async("A", "what is this?", parts=[ImagePart.from_bytes(PNG, name="cat.png")]))
    assert last_user(model.contexts[0]).parts[0].name == "cat.png"
    asyncio.run(wf.send_async("A", "again"))
    assert all(not m.parts for m in model.contexts[1])


def test_a_call_without_media_is_exactly_what_it_was():
    model = Seen()
    plain(model).send("A", "hello")
    assert [m.content for m in model.contexts[0]][-1] == "hello" and last_user(model.contexts[0]).parts is None


def test_parts_must_be_media_and_within_the_limits():
    wf = plain(Seen())
    with pytest.raises(TypeError, match="MediaPart"):
        wf.send("A", "x", parts=["cat.png"])
    set_media_limits(MediaLimits(max_parts=1))
    with pytest.raises(LLMError, match="2 media parts"):
        wf.send("A", "x", parts=[ImagePart.from_bytes(PNG)] * 2)


def test_a_structured_call_sends_the_media_once_and_the_repair_is_text(server):
    from pydantic import BaseModel

    class Answer(BaseModel):
        what: str
    good = json.loads(fixture("gemini_text.json"))
    bad = json.loads(json.dumps(good))
    bad["candidates"][0]["content"]["parts"] = [{"text": "not json"}]
    good["candidates"][0]["content"]["parts"] = [{"text": json.dumps({"what": "a cat"})}]
    server["answers"] = [(200, JSON, json.dumps(bad).encode()), (200, JSON, json.dumps(good).encode())]
    wf = Workflow("w", memory=None)
    AgentNode(wf, "A", role="r", llm=LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k"))
    reply = wf.send("A", "what?", parts=[ImagePart.from_bytes(PNG)], schema=Answer)
    assert reply.parsed.what == "a cat"
    first, repair = server["bodies"]
    assert any("inlineData" in p for c in first["contents"] for p in c["parts"])
    assert not any("inlineData" in p for c in repair["contents"] for p in c["parts"])    # the repair is words


def test_a_reply_carries_the_media_the_model_made_and_history_does_not_keep_it(server):
    body = json.loads(fixture("gemini_text.json"))
    body["candidates"][0]["content"]["parts"].append(
        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(PNG).decode()}})
    server["answers"] = [(200, JSON, json.dumps(body).encode()), (200, JSON, fixture("gemini_text.json"))]
    wf = Workflow("w", memory=None)
    AgentNode(wf, "A", role="r", llm=LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k"))
    reply = wf.send("A", "draw", parts=[ImagePart.from_bytes(PNG)])
    assert reply.parts[0].data == PNG
    wf.send("A", "thanks")
    assert not any("inlineData" in p for c in server["bodies"][1]["contents"] for p in c["parts"])


def test_a_stream_sends_the_media_and_forgets_it_afterwards(server):
    server["answers"] = [(200, SSE, fixture("gemini_stream.sse")), (200, SSE, fixture("gemini_stream.sse"))]
    wf = Workflow("w", memory=None)
    AgentNode(wf, "A", role="r", llm=LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k"))
    assert "".join(wf.stream("A", "look", parts=[ImagePart.from_bytes(PNG)]))
    assert any("inlineData" in p for c in server["bodies"][0]["contents"] for p in c["parts"])
    assert "".join(wf.stream("A", "and?"))
    assert not any("inlineData" in p for c in server["bodies"][1]["contents"] for p in c["parts"])

    async def run():
        server["answers"] = [(200, SSE, fixture("gemini_stream.sse"))]
        return "".join([piece async for piece in wf.stream_async("A", "again", parts=[ImagePart.from_bytes(PNG)])])
    assert asyncio.run(run())
    assert any("inlineData" in p for c in server["bodies"][2]["contents"] for p in c["parts"])


def test_events_show_what_media_was_sent_and_never_the_bytes():
    seen = []

    class Hook:
        def on_event(self, event):
            seen.append(event)
    wf = Workflow("w", memory=None, observability=Hook())
    AgentNode(wf, "A", role="r", llm=Seen().llm())
    wf.send("A", "look", parts=[ImagePart.from_bytes(PNG, name="cat.png"),
                                ImagePart.from_url("https://h.example/p.png?sig=SECRET")])
    start = next(e for e in seen if isinstance(e, AgentCallStart))
    assert [m["kind"] for m in start.media] == ["image", "image"] and start.media[0]["size"] == len(PNG)
    assert start.media[1]["url"] == "https://h.example/p.png"
    text = json.dumps(start.media)
    assert "SECRET" not in text and base64.b64encode(PNG[:20]).decode() not in text


def test_a_recorded_model_call_tells_one_media_from_another_and_gives_back_what_the_model_made():
    a, b = ImagePart.from_bytes(PNG), ImagePart.from_bytes(PNG + b"1")
    base = [Message("user", "x")]
    assert _model_payload(0, [Message("user", "x", parts=[a])], None) != _model_payload(0, [Message("user", "x", parts=[b])], None)
    assert _model_payload(0, base, None) == _model_payload(0, [Message("user", "x")], None)
    out = _encode_reply(Message("assistant", "drawn", parts=[a]))
    back = _decode_reply(out)
    assert back.parts == [a] and back.content == "drawn"
    assert _decode_reply(_encode_reply(Message("assistant", "plain"))).parts is None
