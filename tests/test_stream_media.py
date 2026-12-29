"""M8g-2: media the model makes arrives as it is made (``MediaDelta`` in ``LLM.stream_events``), whole on the
last message; the limits are checked as the bytes arrive; ``audio_output()`` asks for speech."""
from __future__ import annotations

import base64

import pytest

import motif_ai
from motif_ai import MediaDelta, MediaLimits, StreamFinished, TextDelta, audio_output
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, CustomLLM, Message
from motif_ai.core.providers import Gemini, OpenAIChat
from motif_ai.core.providers.base import MediaBuilder
from motif_ai.core.providers.media import AudioPart, ImagePart, MediaPart
from test_providers import SSE, server  # noqa: F401  (the local-server fixture)
from test_stream_tools import HI, sse

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def events_of(llm, **kw):
    events = list(llm.stream_events(HI, **kw))
    assert isinstance(events[-1], StreamFinished)
    return events[:-1], events[-1].message


# -- the helper ---------------------------------------------------------------------------------------

def test_audio_output_asks_for_speech_and_checks_what_it_can():
    assert audio_output("verse", "mp3") == {"modalities": ["text", "audio"], "audio": {"voice": "verse", "format": "mp3"}}
    assert audio_output(stream=True, format="pcm16")["audio"]["format"] == "pcm16"
    with pytest.raises(LLMError, match="pcm16"):
        audio_output(stream=True)                          # the default wav is not streamed
    with pytest.raises(LLMError, match="not one of"):
        audio_output(format="ogg")
    with pytest.raises(LLMError, match="voice"):
        audio_output("")


def test_a_streamed_request_for_a_format_the_api_does_not_stream_is_refused_before_sending(server):
    llm = LLM(endpoint=server["url"], model="m", provider=OpenAIChat(), api_key="k")
    with pytest.raises(LLMError, match="pcm16"):
        list(llm.stream_events(HI, **audio_output()))
    assert server["bodies"] == []                           # nothing went out


# -- the builder --------------------------------------------------------------------------------------

def test_the_builder_joins_chunks_and_numbers_the_parts():
    b = MediaBuilder()
    b.add_b64("a", "audio", "audio/pcm", b64(b"\x01\x02"))
    b.add_b64("v", "image", None, b64(PNG))
    b.add_b64("a", "audio", "audio/pcm", b64(b"\x03"))
    out = b.drain()
    assert [(e.index, e.kind, e.mime_type) for e in out] == [(0, "audio", "audio/pcm"), (1, "image", "image/png"),
                                                             (0, "audio", "audio/pcm")]
    audio, image = b.parts()
    assert isinstance(audio, AudioPart) and audio.data == b"\x01\x02\x03"
    assert isinstance(image, ImagePart) and image.mime_type == "image/png"


def test_the_builder_stops_a_stream_over_the_limits_as_the_bytes_arrive():
    small = MediaLimits(max_part_bytes=8, max_request_bytes=10, max_parts=2)
    b = MediaBuilder(small)
    b.add_b64(0, "audio", "audio/pcm", b64(b"12345"))
    with pytest.raises(LLMError, match="max_part_bytes"):
        b.add_b64(0, "audio", "audio/pcm", b64(b"6789"))             # the part grows past its limit
    b = MediaBuilder(small)
    b.add_b64(0, "audio", "audio/pcm", b64(b"1234567"))
    with pytest.raises(LLMError, match="max_request_bytes"):
        b.add_b64(1, "audio", "audio/pcm", b64(b"1234"))             # the reply grows past its total
    b = MediaBuilder(small)
    b.add_b64(0, "audio", "audio/pcm", b64(b"1"))
    b.add_b64(1, "audio", "audio/pcm", b64(b"1"))
    with pytest.raises(LLMError, match="max_parts"):
        b.add_b64(2, "audio", "audio/pcm", b64(b"1"))
    with pytest.raises(LLMError, match="max_part_bytes"):
        MediaBuilder(small).add_b64(0, "audio", "audio/pcm", "A" * 100)   # measured before it is decoded
    with pytest.raises(LLMError, match="base64"):
        MediaBuilder(small).add_b64(0, "audio", "audio/pcm", "!!!")


def test_an_address_goes_to_the_final_parts_without_a_delta():
    b = MediaBuilder()
    b.ref(MediaPart.from_url("https://x.example/a.png", "image/png"))
    assert b.drain() == [] and len(b.parts()) == 1


# -- OpenAI Chat: speech in chunks -------------------------------------------------------------------

def chat_chunk(**delta):
    return {"id": "c1", "model": "gpt-x", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


def test_openai_chat_streams_speech_as_media_deltas_and_the_words_as_text(server):
    server["answers"] = [(200, SSE, sse(
        chat_chunk(audio={"id": "audio_1", "data": b64(b"\x01\x02"), "transcript": "Hel"}),
        chat_chunk(audio={"id": "audio_1", "data": b64(b"\x03\x04"), "transcript": "lo"}),
        {"id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 3, "completion_tokens": 9}}) + b"data: [DONE]\n\n")]
    llm = LLM(endpoint=server["url"], model="gpt-4o-audio-preview", provider=OpenAIChat(), api_key="k")
    events, message = events_of(llm, **audio_output("alloy", "pcm16", stream=True))
    assert [e.data for e in events if isinstance(e, MediaDelta)] == [b"\x01\x02", b"\x03\x04"]
    assert all(e.index == 0 and e.kind == "audio" and e.mime_type == "audio/pcm"
               for e in events if isinstance(e, MediaDelta))
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Hello" == message.content
    assert len(message.parts) == 1 and isinstance(message.parts[0], AudioPart)
    assert message.parts[0].data == b"\x01\x02\x03\x04" and message.parts[0].mime_type == "audio/pcm"
    body = server["bodies"][0]
    assert body["audio"] == {"voice": "alloy", "format": "pcm16"} and body["modalities"] == ["text", "audio"]
    assert body["stream"] is True


def test_a_stream_of_speech_over_the_limit_stops_with_a_clear_error(server):
    server["answers"] = [(200, SSE, sse(chat_chunk(audio={"id": "a", "data": b64(b"x" * 20)})))]
    llm = LLM(endpoint=server["url"], model="m", provider=OpenAIChat(), api_key="k")
    previous = motif_ai.set_media_limits(MediaLimits(max_part_bytes=10))
    try:
        with pytest.raises(LLMError, match="max_part_bytes"):
            list(llm.stream_events(HI, **audio_output(format="pcm16", stream=True)))
    finally:
        motif_ai.set_media_limits(previous)


def test_a_plain_text_stream_has_no_parts(server):
    server["answers"] = [(200, SSE, sse(
        chat_chunk(content="hi"),
        {"id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}) + b"data: [DONE]\n\n")]
    events, message = events_of(LLM(endpoint=server["url"], model="m", provider=OpenAIChat(), api_key="k"))
    assert not [e for e in events if isinstance(e, MediaDelta)] and not message.parts


# -- OpenAI Responses: a finished picture ------------------------------------------------------------

def responses_llm(server):
    return LLM(endpoint=server["url"], model="gpt-x", provider="openai-responses", api_key="k")


def test_openai_responses_streams_a_finished_picture_and_skips_the_partial_ones(server):
    item = {"type": "image_generation_call", "id": "ig_1", "result": b64(PNG)}
    final = {"id": "r1", "model": "gpt-x", "status": "completed", "usage": {"input_tokens": 1, "output_tokens": 1},
             "output": [item, {"type": "message", "content": [{"type": "output_text", "text": "Here."}]}]}
    server["answers"] = [(200, SSE, sse(
        {"type": "response.image_generation_call.partial_image", "output_index": 0, "partial_image_b64": b64(b"half")},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.output_text.delta", "delta": "Here."},
        {"type": "response.completed", "response": final}, named=True))]
    events, message = events_of(responses_llm(server))
    pictures = [e for e in events if isinstance(e, MediaDelta)]
    assert len(pictures) == 1 and pictures[0].data == PNG and pictures[0].mime_type == "image/png"
    assert len(message.parts) == 1 and message.parts[0].data == PNG and message.content == "Here."


def test_openai_responses_takes_the_picture_from_the_final_response_when_no_item_event_came(server):
    final = {"id": "r1", "model": "gpt-x", "status": "completed", "usage": {},
             "output": [{"type": "image_generation_call", "result": b64(PNG)}]}
    server["answers"] = [(200, SSE, sse({"type": "response.completed", "response": final}, named=True))]
    events, message = events_of(responses_llm(server))
    assert [e.data for e in events if isinstance(e, MediaDelta)] == [PNG] and message.parts[0].data == PNG


# -- Gemini: media that arrives whole ----------------------------------------------------------------

def test_gemini_streams_inline_media_as_one_delta_and_keeps_addresses_for_the_end(server):
    def chunk(*parts, finish=None):
        c = {"content": {"role": "model", "parts": list(parts)}}
        if finish:
            c["finishReason"] = finish
        return {"candidates": [c], "modelVersion": "gemini-x"}
    server["answers"] = [(200, SSE, sse(
        chunk({"text": "Here. "}),
        chunk({"inlineData": {"mimeType": "image/png", "data": b64(PNG)}}),
        chunk({"fileData": {"mimeType": "video/mp4", "fileUri": "https://x.example/v.mp4"}}, finish="STOP")))]
    llm = LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k")
    events, message = events_of(llm)
    deltas = [e for e in events if isinstance(e, MediaDelta)]
    assert [(d.kind, d.mime_type, d.data) for d in deltas] == [("image", "image/png", PNG)]
    assert [p.kind for p in message.parts] == ["image", "video"] and message.parts[1].url == "https://x.example/v.mp4"
    assert message.content == "Here. "


# -- a model that does not stream -------------------------------------------------------------------

def test_a_reply_that_comes_whole_still_gives_its_media_as_deltas():
    class Whole(CustomLLM):
        def chat(self, messages, tools=None, **kw):
            return Message("assistant", "ok", parts=[ImagePart.from_bytes(PNG, "image/png")])
    events, message = events_of(Whole(lambda prompt, context=None, **kw: "ok"))
    assert [e.data for e in events if isinstance(e, MediaDelta)] == [PNG] and message.parts[0].data == PNG
