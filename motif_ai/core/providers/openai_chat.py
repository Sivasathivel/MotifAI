"""OpenAI Chat Completions (and every server that speaks it: vLLM, Ollama, Azure's v1 route...).

The default provider: it reproduces what ``LLM`` has always sent and read.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Generator, Iterable, List, Mapping, Optional, Union

from motif_ai.core.exceptions import IncompleteReplyError
from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers.base import (MediaBuilder, Provider, Reply, StreamEnd, ToolCallBuilder,
                                          current_structured)
from motif_ai.core.providers.files import OpenAIFiles
from motif_ai.core.providers.media import AudioPart, decode_media
from motif_ai.core.providers.structured import state_as_object, strict_form


#: what streamed speech is: the API streams raw 16-bit little-endian PCM, 24 kHz, mono (``format="pcm16"``)
STREAM_AUDIO_MIME = "audio/pcm"
_AUDIO_OUT = ("wav", "mp3", "flac", "opus", "pcm16")


def audio_output(voice: str = "alloy", format: str = "wav", *, stream: bool = False) -> Dict[str, Any]:
    """The request parameters that ask a Chat Completions model to answer in speech:
    ``llm.chat(messages, **audio_output("alloy"))``.  The reply's ``parts`` holds the sound (an ``AudioPart``)
    and its ``content`` the words.  Streaming (``stream_events``) sends the sound in chunks as ``MediaDelta``
    events and the API only streams ``format="pcm16"``: ask with ``stream=True`` to have it checked here."""
    if format not in _AUDIO_OUT:
        raise LLMError(f"audio format {format!r} is not one of {', '.join(_AUDIO_OUT)}")
    if stream and format != "pcm16":
        raise LLMError("a streamed spoken reply is only available as format='pcm16'")
    if not isinstance(voice, str) or not voice:
        raise LLMError("audio_output needs a voice name")
    return {"modalities": ["text", "audio"], "audio": {"voice": voice, "format": format}}


def check_streamed_audio(kwargs: Mapping[str, Any]) -> None:
    """Refuse, before sending, a streamed request for speech in a format the API does not stream."""
    audio = kwargs.get("audio")
    if isinstance(audio, Mapping) and audio.get("format") != "pcm16":
        raise LLMError("a streamed spoken reply is only available as format='pcm16' "
                       "(use audio_output(..., format='pcm16'), or chat() for another format)")


def _response_format(llm: Any = None) -> Optional[Dict[str, Any]]:
    want = current_structured()
    if want is None:
        return None
    if getattr(llm, "strict_schema", False):
        return {"type": "json_schema",
                "json_schema": {"name": want.name, "schema": strict_form(want.schema), "strict": True}}
    return {"type": "json_schema",
            "json_schema": {"name": want.name, "schema": want.schema, "strict": False}}



def _cached(meta: Dict[str, Any], usage: Mapping[str, Any], field: str) -> None:
    """Prompt tokens the server read from its cache (``meta["cached_tokens"]``, only when there are some), so a
    cost is not overstated when caching hits.  Shared with the Responses API."""
    details = usage.get(field)
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if isinstance(cached, int) and not isinstance(cached, bool) and cached > 0:
        meta["cached_tokens"] = cached


class OpenAIChat(OpenAIFiles, Provider):
    name = "openai"

    def url(self, llm: Any) -> str:
        return f"{llm.endpoint}/v1/chat/completions"

    # -- media: image_url, file and input_audio content parts; a model's own media is not sent back --------

    _AUDIO_FORMATS = {"audio/wav": "wav", "audio/mpeg": "mp3"}

    def encode_image(self, part: Any, role: str) -> Optional[Dict[str, Any]]:
        if role != "user":
            return None
        if part.file_id:
            raise LLMError("Chat Completions takes an image as bytes or an address, not a file id "
                           "(the Responses format takes file ids)")
        return {"type": "image_url", "image_url": {"url": part.url or part.data_url()}}

    def encode_document(self, part: Any, role: str) -> Optional[Dict[str, Any]]:
        if role != "user":
            return None
        if part.file_id:
            return {"type": "file", "file": {"file_id": part.file_id}}
        if part.url:
            raise LLMError("Chat Completions takes a document as bytes or a file id, not an address")
        return {"type": "file", "file": {"filename": part.name or "document", "file_data": part.data_url()}}

    def encode_audio(self, part: Any, role: str) -> Optional[Dict[str, Any]]:
        if role != "user":
            return None
        fmt = self._AUDIO_FORMATS.get(part.mime_type or "")
        if part.data is None or fmt is None:
            raise LLMError("Chat Completions takes audio as wav or mp3 bytes")
        return {"type": "input_audio", "input_audio": {"data": part.b64(), "format": fmt}}

    def with_media(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The messages with each ``parts`` list folded into ``content``."""
        out = []
        for m in messages:
            if m.get("parts"):
                m = {**{k: v for k, v in m.items() if k != "parts"},
                     "content": self.message_content(m, lambda role, text: {"type": "text", "text": text})}
            out.append(m)
        return out

    def build_request(self, llm: Any, messages: List[Dict[str, Any]], tools: Optional[list],
                      kwargs: Dict[str, Any], stream: bool = False) -> Dict[str, Any]:
        messages = self.with_media(messages)
        if stream:
            check_streamed_audio(kwargs)
            payload: Dict[str, Any] = {"model": llm.model, "messages": messages, "stream": True,
                                       **kwargs}
            if llm._wants_stream_usage():
                payload.setdefault("stream_options", {"include_usage": True})
            if tools:
                payload["tools"] = llm._serialize_tools(tools)
        else:
            payload = {"model": llm.model, "messages": messages}
            payload.update({k: v for k, v in kwargs.items() if not k.startswith("_")})
            if tools:
                payload["tools"] = llm._serialize_tools(tools)
        fmt = _response_format(llm)
        if fmt is not None:
            payload.setdefault("response_format", fmt)
        return payload

    def parse_reply(self, llm: Any, body: Dict[str, Any], headers: Mapping[str, str]) -> Reply:
        from motif_ai.core.llm import ToolCallRequest
        choice = body["choices"][0]
        msg = choice["message"]
        usage = body.get("usage") or {}
        reply = Reply(
            text=msg.get("content") or "",
            finish_reason=choice.get("finish_reason") or "",
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            meta=_meta(self.name, llm, body, headers))
        _cached(reply.meta, usage, "prompt_tokens_details")
        if reply.finish_reason == "tool_calls":
            reply.tool_calls = [
                ToolCallRequest(tool_call_id=tc["id"], tool_name=tc["function"]["name"],
                                arguments=json.loads(tc["function"]["arguments"]))
                for tc in msg.get("tool_calls", [])]
        audio = msg.get("audio")
        if isinstance(audio, dict) and audio.get("data"):          # a spoken reply: the sound and its words
            reply.parts = [decode_media(audio["data"], None, kind=AudioPart)]
            if msg.get("content") is None:
                reply.text = audio.get("transcript") or ""
        elif msg.get("content") is None:
            reply.text = None                                  # type: ignore[assignment]
        want = current_structured()
        if reply.text and want is not None and want.with_state and getattr(llm, "strict_schema", False):
            reply.text = state_as_object(reply.text)           # asked for as JSON text in strict mode
        return reply

    def parse_stream(self, llm: Any, lines: Iterable[Union[str, bytes]]
                     ) -> Generator[Any, None, StreamEnd]:
        end = StreamEnd()
        tools = ToolCallBuilder()
        media = MediaBuilder()
        for raw_line in lines:
            if not raw_line:
                continue
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                end.complete = True
                break
            try:
                chunk = json.loads(data_str)
                if isinstance(chunk, dict) and chunk.get("error"):
                    raise IncompleteReplyError(
                        f"The server reported an error mid-stream: {chunk['error']}",
                        endpoint=llm.endpoint, model=llm.model)
                usage = chunk.get("usage") if isinstance(chunk, dict) else None
                if usage:
                    end.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    end.completion_tokens = int(usage.get("completion_tokens") or 0)
                    _cached(end.meta, usage, "prompt_tokens_details")
                if isinstance(chunk, dict) and chunk.get("model") and "model" not in end.meta:
                    end.meta["model"] = chunk["model"]
                if chunk.get("id") and "id" not in end.meta:
                    end.meta["id"] = chunk["id"]
                choice = chunk["choices"][0]
                delta = choice.get("delta", {})
                text = delta.get("content")
                if text:
                    yield text
                voice = delta.get("audio")
                if isinstance(voice, dict):                    # speech, in chunks: the sound and its words
                    media.add_b64(voice.get("id") or 0, "audio", STREAM_AUDIO_MIME, voice.get("data") or "")
                    if voice.get("transcript"):
                        yield voice["transcript"]
                    if media.pending:
                        yield from media.drain()
                for piece in delta.get("tool_calls") or ():
                    function = piece.get("function") or {}
                    key = piece.get("index", 0)
                    tools.start(key, piece.get("id") or "", function.get("name") or "")
                    tools.add(key, function.get("arguments") or "")
                if tools.pending:
                    yield from tools.drain()
                end.reason = choice.get("finish_reason") or end.reason
                if end.reason in self.cut_reasons:
                    return end
                if end.reason:
                    end.complete = True
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
        if len(tools):
            end.tool_calls = tools.calls()
        if len(media):
            end.parts = media.parts()
        return end


def _meta(provider: str, llm: Any, body: Mapping[str, Any], headers: Mapping[str, str]) -> Dict[str, Any]:
    """Which model answered, as the server says (not only as asked), and the request id."""
    meta: Dict[str, Any] = {"provider": provider}
    if body.get("model"):
        meta["model"] = body["model"]
    elif llm.model:
        meta["model"] = llm.model
    if body.get("id"):
        meta["id"] = body["id"]
    request_id = llm.provider.request_id(headers)
    if request_id:
        meta["request_id"] = request_id
    return meta
