"""Media in messages (M7b-6a, FR-PRV-01): the parts and their limits, how every provider writes them, what a
format without a shape for a kind says, media a model makes, and that a message without media is unchanged."""
from __future__ import annotations

import base64
import json

import pytest

from motif_ai import (AudioPart, DocumentPart, ImagePart, LLM, MediaLimits, MediaPart, Message, VideoPart,
                      set_media_limits)
from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers import (AnthropicMessages, BedrockConverse, Gemini, OpenAIChat, OpenAIResponses,
                                     VertexGemini)
from motif_ai.core.providers.media import media_limits, sniff_mime
from test_providers import JSON, fixture, server  # noqa: F401  (the local-server fixture)

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20
PDF = b"%PDF-1.7 test"
WAV = b"RIFF\x00\x00\x00\x00WAVEfmt " + b"0" * 8
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"0" * 8


def b64(data):
    return base64.b64encode(data).decode()


@pytest.fixture(autouse=True)
def default_limits():
    previous = media_limits()
    yield
    set_media_limits(previous)


# -- the parts -------------------------------------------------------------------------------------------------

def test_the_type_decides_the_class_and_is_detected_from_the_bytes():
    assert isinstance(MediaPart.from_bytes(PNG), ImagePart) and isinstance(MediaPart.from_bytes(PDF), DocumentPart)
    assert isinstance(MediaPart.from_bytes(WAV), AudioPart) and isinstance(MediaPart.from_bytes(MP4), VideoPart)
    assert isinstance(MediaPart.from_bytes(b"a,b\n", "text/csv"), DocumentPart)
    assert ImagePart.from_bytes(PNG).mime_type == "image/png" and sniff_mime(b"hello") is None
    with pytest.raises(LLMError, match="cannot tell the type"):
        MediaPart.from_bytes(b"hello")


def test_a_file_is_read_by_its_type_and_its_size_is_checked_first(tmp_path):
    path = tmp_path / "cat.png"
    path.write_bytes(PNG)
    part = ImagePart.from_file(path)
    assert part.data == PNG and part.name == "cat.png" and part.mime_type == "image/png"
    (tmp_path / "big.bin").write_bytes(b"x" * 100)
    with pytest.raises(LLMError, match="is 100 bytes, over the limit of 50"):
        MediaPart.from_file(tmp_path / "big.bin", "application/pdf", limits=MediaLimits(max_part_bytes=50))
    with pytest.raises(LLMError, match="cannot read"):
        MediaPart.from_file(tmp_path / "none.png")


def test_bytes_that_are_not_what_the_type_says_are_refused_unless_checking_is_off():
    with pytest.raises(LLMError, match="look like application/pdf but the type given is image/png"):
        MediaPart.from_bytes(PDF, "image/png")
    assert MediaPart.from_bytes(PDF, "image/png", limits=MediaLimits(check_content=False)).mime_type == "image/png"
    assert MediaPart.from_bytes(WAV, "audio/x-wav").mime_type == "audio/x-wav"            # a spelling of the same type


def test_the_limits_are_ours_to_change():
    with pytest.raises(LLMError, match="not allowed"):
        MediaPart.from_bytes(b"PK\x03\x04", "application/zip")
    assert MediaPart.from_bytes(b"PK\x03\x04", "application/zip",
                                limits=MediaLimits(mime_types=None)).mime_type == "application/zip"
    set_media_limits(MediaLimits(max_part_bytes=10))
    with pytest.raises(LLMError, match="over the limit of 10"):
        MediaPart.from_bytes(PNG)


def test_a_url_is_never_fetched_and_only_allowed_schemes_pass():
    part = DocumentPart.from_url("https://example.com/r.pdf")
    assert part.url and part.data is None and part.mime_type == "application/pdf"
    assert MediaPart.from_url("gs://b/x.png").__class__ is ImagePart and MediaPart.from_url("s3://b/v.mp4").mime_type == "video/mp4"
    for bad in ("http://example.com/x.png", "file:///etc/passwd", "ftp://h/x", "/local/path"):
        with pytest.raises(LLMError, match="must start with"):
            MediaPart.from_url(bad)
    assert MediaPart.from_url("http://example.com/x.png", limits=MediaLimits(url_schemes=("http",))).url


def test_a_part_holds_exactly_one_source_and_never_shows_its_bytes():
    with pytest.raises(ValueError, match="exactly one"):
        ImagePart(mime_type="image/png")
    with pytest.raises(ValueError, match="exactly one"):
        ImagePart(mime_type="image/png", data=PNG, url="https://x/y.png")
    assert "0000" not in repr(ImagePart.from_bytes(PNG)) and ImagePart.from_file_id("file-1").file_id == "file-1"


# -- how providers write them ----------------------------------------------------------------------------------

def sent(server, provider, parts, role="user", text="look", answer=None, model="m", **kw):
    server["answers"] = [(200, JSON, answer)]
    LLM(endpoint=server["url"], model=model, provider=provider, api_key="k", **kw).chat(
        [Message(role, text, parts=parts)] if role == "user" else
        [Message("user", "hi"), Message(role, text, parts=parts), Message("user", "and?")])
    return server["bodies"][-1]


def openai_text():
    return fixture("openai_chat_text.json")


def test_openai_chat_writes_content_parts(server):
    body = sent(server, OpenAIChat(), [ImagePart.from_bytes(PNG), ImagePart.from_url("https://x/y.png"),
                                       DocumentPart.from_bytes(PDF, name="r.pdf"), DocumentPart.from_file_id("file-9"),
                                       AudioPart.from_bytes(WAV)], answer=openai_text())
    content = body["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "look"} and "parts" not in body["messages"][0]
    assert content[1] == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64(PNG)}"}}
    assert content[2]["image_url"]["url"] == "https://x/y.png"
    assert content[3] == {"type": "file", "file": {"filename": "r.pdf", "file_data": f"data:application/pdf;base64,{b64(PDF)}"}}
    assert content[4] == {"type": "file", "file": {"file_id": "file-9"}}
    assert content[5] == {"type": "input_audio", "input_audio": {"data": b64(WAV), "format": "wav"}}


def test_a_message_without_media_is_sent_exactly_as_before(server):
    body = sent(server, OpenAIChat(), None, answer=openai_text())
    assert body["messages"] == [{"role": "user", "content": "look"}]


def test_a_kind_the_format_has_no_shape_for_is_refused_with_the_way_to_add_it(server):
    for provider, part, message in (
            (OpenAIChat(), VideoPart.from_bytes(MP4), "no video input"),
            (AnthropicMessages(), AudioPart.from_bytes(WAV), "no audio input"),
            (BedrockConverse(region="us-east-1"), AudioPart.from_bytes(WAV), "no audio input"),
            (OpenAIResponses(), AudioPart.from_bytes(WAV), "no audio input")):
        with pytest.raises(LLMError, match=message):
            LLM(endpoint=server["url"], model="m", provider=provider, api_key="k").chat(
                [Message("user", "x", parts=[part])])
    assert server["bodies"] == []                                  # refused before anything was sent


def test_a_subclass_teaches_a_provider_a_kind(server):
    class WithVideo(OpenAIChat):
        def encode_video(self, part, role):
            return {"type": "input_video", "video": {"data": part.b64()}}
    body = sent(server, WithVideo(), [VideoPart.from_bytes(MP4)], answer=openai_text())
    assert body["messages"][0]["content"][1] == {"type": "input_video", "video": {"data": b64(MP4)}}


def test_openai_chat_refuses_what_its_format_cannot_say(server):
    for part, message in ((ImagePart.from_file_id("f"), "not a file id"), (DocumentPart.from_url("https://x/r.pdf"), "not an address"),
                          (AudioPart.from_bytes(b"\xff\xfb\x90" + b"0" * 9), None)):
        if message is None:
            part = AudioPart(mime_type="audio/ogg", data=b"OggS0000")
            message = "wav or mp3"
        with pytest.raises(LLMError, match=message):
            sent(server, OpenAIChat(), [part], answer=openai_text())


def test_the_media_a_model_made_is_not_sent_back_in_later_turns(server):
    body = sent(server, OpenAIChat(), [ImagePart.from_bytes(PNG)], role="assistant", text="here it is",
                answer=openai_text())
    assert body["messages"][1] == {"role": "assistant", "content": "here it is"}


def test_openai_responses_writes_input_items(server):
    body = sent(server, OpenAIResponses(), [ImagePart.from_bytes(PNG), ImagePart.from_file_id("file-1"),
                                            DocumentPart.from_url("https://x/r.pdf"), DocumentPart.from_bytes(PDF)],
                answer=fixture("openai_responses_text.json"))
    content = body["input"][0]["content"]
    assert content[0] == {"type": "input_text", "text": "look"}
    assert content[1] == {"type": "input_image", "image_url": f"data:image/png;base64,{b64(PNG)}"}
    assert content[2] == {"type": "input_image", "file_id": "file-1"}
    assert content[3] == {"type": "input_file", "file_url": "https://x/r.pdf"}
    assert content[4]["file_data"].startswith("data:application/pdf;base64,") and content[4]["filename"] == "document"
    body = sent(server, OpenAIResponses(), [ImagePart.from_bytes(PNG)], role="assistant", text="drawn",
                answer=fixture("openai_responses_text.json"))
    assert body["input"][1] == {"role": "assistant", "content": "drawn"}


def test_anthropic_writes_image_and_document_blocks(server):
    body = sent(server, AnthropicMessages(), [ImagePart.from_bytes(PNG), ImagePart.from_url("https://x/y.png"),
                                              DocumentPart.from_bytes(PDF, name="r.pdf"),
                                              DocumentPart.from_bytes(b"plain words", "text/plain")],
                answer=fixture("anthropic_text.json"))
    blocks = body["messages"][0]["content"]
    assert blocks[0] == {"type": "text", "text": "look"}
    assert blocks[1] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(PNG)}}
    assert blocks[2] == {"type": "image", "source": {"type": "url", "url": "https://x/y.png"}}
    assert blocks[3] == {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                         "data": b64(PDF)}, "title": "r.pdf"}
    assert blocks[4]["source"] == {"type": "text", "media_type": "text/plain", "data": "plain words"}
    body = sent(server, AnthropicMessages(), [ImagePart.from_file_id("file_1"), DocumentPart.from_file_id("file_2")],
                answer=fixture("anthropic_text.json"))              # an id from the Files API (M8g-1)
    assert body["messages"][0]["content"][1] == {"type": "image", "source": {"type": "file", "file_id": "file_1"}}
    assert body["messages"][0]["content"][2]["source"] == {"type": "file", "file_id": "file_2"}


def test_bedrock_writes_image_document_and_video_blocks(server):
    provider = BedrockConverse(region="us-east-1")
    body = sent(server, provider, [ImagePart.from_bytes(PNG), DocumentPart.from_bytes(PDF, name="Q3 report_v2.pdf"),
                                   VideoPart.from_url("s3://bucket/clip.mp4")], answer=fixture("bedrock_text.json"),
                model="m", )
    blocks = body["messages"][0]["content"]
    assert blocks[0] == {"text": "look"}
    assert blocks[1] == {"image": {"format": "png", "source": {"bytes": b64(PNG)}}}
    assert blocks[2] == {"document": {"format": "pdf", "name": "Q3 report v2", "source": {"bytes": b64(PDF)}}}
    assert blocks[3] == {"video": {"format": "mp4", "source": {"s3Location": {"uri": "s3://bucket/clip.mp4"}}}}
    for part, message in ((ImagePart.from_url("https://x/y.png"), "s3://"), (ImagePart.from_file_id("f"), "not a file id"),
                          (ImagePart(mime_type="image/bmp", data=b"BM00"), "got .image/bmp.")):
        with pytest.raises(LLMError, match=message):
            sent(server, provider, [part], answer=fixture("bedrock_text.json"))


@pytest.mark.parametrize("provider", [Gemini(), VertexGemini(project="p", location="global", source=None)])
def test_gemini_and_vertex_write_inline_and_file_data_for_every_kind(server, provider):
    if isinstance(provider, VertexGemini):
        from test_provider_vertex import Token
        provider = VertexGemini(project="p", location="global", source=Token())
    body = sent(server, provider, [ImagePart.from_bytes(PNG), AudioPart.from_bytes(WAV), VideoPart.from_bytes(MP4),
                                   DocumentPart.from_url("gs://b/r.pdf")], answer=fixture("gemini_text.json"),
                model="gemini-2.5-flash")
    parts = body["contents"][0]["parts"]
    assert parts[0] == {"text": "look"}
    assert parts[1] == {"inlineData": {"mimeType": "image/png", "data": b64(PNG)}}
    assert parts[2]["inlineData"]["mimeType"] == "audio/wav" and parts[3]["inlineData"]["mimeType"] == "video/mp4"
    assert parts[4] == {"fileData": {"mimeType": "application/pdf", "fileUri": "gs://b/r.pdf"}}
    body = sent(server, provider, [ImagePart.from_bytes(PNG)], role="assistant", text="drawn",
                answer=fixture("gemini_text.json"), model="gemini-2.5-flash")
    assert body["contents"][1]["role"] == "model" and body["contents"][1]["parts"][1]["inlineData"]["data"] == b64(PNG)


# -- request limits ---------------------------------------------------------------------------------------------

def test_the_whole_request_is_limited_too(server):
    set_media_limits(MediaLimits(max_request_bytes=60, max_parts=3))
    llm = LLM(endpoint=server["url"], model="m", provider=OpenAIChat(), api_key="k")
    with pytest.raises(LLMError, match="over the limit of 60"):
        llm.chat([Message("user", "x", parts=[ImagePart.from_bytes(PNG)] * 3)])
    with pytest.raises(LLMError, match="4 media parts, over the limit of 3"):
        llm.chat([Message("user", "x", parts=[ImagePart.from_url("https://x/y.png")] * 4)])
    assert server["bodies"] == []


# -- what a model makes -----------------------------------------------------------------------------------------

def test_a_spoken_openai_reply_has_the_sound_and_its_words(server):
    reply = json.loads(openai_text())
    reply["choices"][0]["message"] = {"role": "assistant", "content": None,
                                      "audio": {"id": "a1", "data": b64(WAV), "transcript": "Hello there"}}
    server["answers"] = [(200, JSON, json.dumps(reply).encode())]
    out = LLM(endpoint=server["url"], model="m", provider=OpenAIChat(), api_key="k").chat([Message("user", "hi")])
    assert out.content == "Hello there" and isinstance(out.parts[0], AudioPart) and out.parts[0].data == WAV
    assert out.parts[0].mime_type == "audio/wav"


def test_a_picture_the_responses_model_drew_is_an_image_part(server):
    reply = json.loads(fixture("openai_responses_text.json"))
    reply["output"].append({"type": "image_generation_call", "id": "ig1", "status": "completed", "result": b64(PNG)})
    server["answers"] = [(200, JSON, json.dumps(reply).encode())]
    out = LLM(endpoint=server["url"], model="m", provider=OpenAIResponses(), api_key="k").chat([Message("user", "draw")])
    assert out.content and isinstance(out.parts[0], ImagePart) and out.parts[0].data == PNG


def test_gemini_media_in_the_reply_is_parts_and_a_text_reply_has_none(server):
    reply = json.loads(fixture("gemini_text.json"))
    reply["candidates"][0]["content"]["parts"].append({"inlineData": {"mimeType": "image/png", "data": b64(PNG)}})
    reply["candidates"][0]["content"]["parts"].append({"fileData": {"mimeType": "audio/wav", "fileUri": "https://g/f/1"}})
    server["answers"] = [(200, JSON, json.dumps(reply).encode()), (200, JSON, fixture("gemini_text.json"))]
    llm = LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k")
    out = llm.chat([Message("user", "draw")])
    assert out.content and [type(p).__name__ for p in out.parts] == ["ImagePart", "AudioPart"]
    assert out.parts[0].data == PNG and out.parts[1].url == "https://g/f/1"
    assert "ignored_parts" not in (out.meta or {})
    assert llm.chat([Message("user", "hi")]).parts is None


def test_media_the_model_sent_over_the_limit_or_broken_is_an_error(server):
    reply = json.loads(fixture("gemini_text.json"))
    reply["candidates"][0]["content"]["parts"].append({"inlineData": {"mimeType": "image/png", "data": "not base64!!"}})
    server["answers"] = [(200, JSON, json.dumps(reply).encode())]
    with pytest.raises(LLMError, match="not valid base64"):
        LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k").chat([Message("user", "x")])
    set_media_limits(MediaLimits(max_part_bytes=8))
    reply["candidates"][0]["content"]["parts"][-1]["inlineData"]["data"] = b64(PNG)
    server["answers"] = [(200, JSON, json.dumps(reply).encode())]
    with pytest.raises(LLMError, match="over the limit"):
        LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k").chat([Message("user", "x")])
