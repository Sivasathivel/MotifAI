"""Gemini ``generateContent`` API, ``LLM(provider="gemini")``: a :class:`WireFormat` (M7b-3, FR-PRV-01/02).

What this format says (from Google's published API reference; the items marked *unverified* are not
stated by the reference pages we could read and are confirmed only by a live check, spec §22A); the
base class does the rest (conversation, parameter naming, structured-output choice, stream loop):

* the model is part of the address: ``POST {endpoint}/v1beta/models/{model}:generateContent`` (streaming:
  ``:streamGenerateContent?alt=sse``).  ``model`` may be given as ``gemini-2.5-flash`` or
  ``models/gemini-2.5-flash``; anything else that could change the address is refused.  The endpoint
  defaults to ``https://generativelanguage.googleapis.com``;
* the key is the ordinary ``api_key=`` of the LLM and is sent in the ``x-goog-api-key`` header, never in
  the URL (the URL is written to events and logs).  *Unverified:* the reference examples use ``?key=``;
* the system prompt is ``systemInstruction``; roles are ``user`` and ``model``; a tool call is a
  ``functionCall`` part (``args`` an object) and its result a ``functionResponse`` part of a ``user``
  turn, whose ``response`` is always ``{"result": "<the tool's text>"}`` (the API needs an object; the
  text is never guessed to be JSON).  *Unverified:* the ``user`` role for ``functionResponse``.  A call
  that came without an ``id`` gets the deterministic one ``motif-call-<index>-<name>``, which is
  never sent back; one that has an ``id`` is echoed;
* generation parameters live in ``generationConfig``: ``max_tokens`` (aliases ``max_completion_tokens``,
  ``max_output_tokens``) is ``maxOutputTokens`` (optional, nothing is sent unless given), ``stop`` is
  ``stopSequences`` (at most 5), ``top_p`` / ``top_k`` are ``topP`` / ``topK``; Gemini's own names
  (``seed``, ``thinkingConfig``, ``candidateCount``, ...) are routed there too, ``generationConfig={...}``
  is merged (named parameters win), every other keyword (``safetySettings``, ``toolConfig``,
  ``cachedContent``...) goes at the top level of the request.  Google
  states that ``temperature`` / ``topP`` / ``topK`` are silently ignored by its newest models;
* **thought signatures**: when a model turn has parts that carry a ``thoughtSignature``, the whole
  ``parts`` list is kept as ``provider_state`` and sent back unchanged as that turn with the tool results
  of the same tool loop (without them newer models answer ``MISSING_THOUGHT_SIGNATURE``).  Thought
  summaries (``thought: true`` parts) are not part of the answer text;
* tool schemas go as ``parametersJsonSchema`` (full JSON Schema).  *Unverified:* which keywords it takes;
* finish reasons: ``STOP`` normal (a tool call when the reply has ``functionCall`` parts), ``MAX_TOKENS``
  ``length``, ``SAFETY`` / ``RECITATION`` / ``BLOCKLIST`` / ``PROHIBITED_CONTENT`` / ``SPII`` / ``LANGUAGE`` /
  ``IMAGE_SAFETY`` ``content_filter``; **any other value (``MALFORMED_FUNCTION_CALL``, ``OTHER``, one
  Google adds tomorrow, none at all) is a cut under the name ``unknown_finish:<VALUE>``** and raises
  ``IncompleteReplyError``: nothing unknown passes as success.  A prompt that was blocked
  (``promptFeedback.blockReason``, no candidates) is ``content_filter``.  A format instance can learn more
  without subclassing: ``Gemini().extend(stop_map={"NEW_REASON": "stop"}, retry_statuses=(409,))``;
* HTTP 408 is retried besides the shared 429/500/502/503/504.  Google's own retry hint in the error body
  is not read (the shared back-off and ``Retry-After`` apply; spec §22A);
* **structured output**: native ``responseMimeType`` + ``responseJsonSchema`` with the references
  inlined; a recursive schema is a forced tool call instead (``toolConfig`` mode ``ANY``).  The memory
  state of an agent (``_motif_state``, a free-form object) travels as JSON *text* in native mode.

Not here (spec §22A): images and documents and Google-hosted tools such as search (M7b-6), the Interactions API (a separate format), Vertex AI
(different address and OAuth), streaming tool calls, the batch API.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlsplit

from motif_ai.core.exceptions import IncompleteReplyError, LLMError
from motif_ai.core.providers.base import Reply, StructuredRequest, cite, current_structured, hosted_call
from motif_ai.core.providers.files import FileSource, StreamBody, UploadedFile, file_call, json_object
from motif_ai.core.providers.media import MediaPart, decode_media
from motif_ai.core.providers.conversation import (Conversation, TextPart, ToolResultPart,
                                                  ToolUsePart, Turn)
from motif_ai.core.providers.structured import inline_refs, state_as_object, state_as_text
from motif_ai.core.providers.wireformat import StreamState, UnknownIsCut, WireFormat

DEFAULT_ENDPOINT = "https://generativelanguage.googleapis.com"
API_VERSION = "v1beta"
FORCED_TOOL = "motif_structured_output"
DERIVED_ID = "motif-call-"
MAX_STOP_SEQUENCES = 5

_MODEL = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_FILE = re.compile(r"(?:\A|/)(files/[a-z0-9][a-z0-9-]{0,39})/?\Z")

#: request keys that belong in ``generationConfig`` (anything else is a key of the request itself)
GENERATION_KEYS = frozenset({
    "maxOutputTokens", "temperature", "topP", "topK", "stopSequences", "candidateCount", "seed",
    "presencePenalty", "frequencyPenalty", "responseLogprobs", "logprobs", "responseMimeType",
    "responseJsonSchema", "responseModalities", "thinkingConfig", "mediaResolution", "speechConfig"})


def _usage(usage: Mapping[str, Any]) -> "tuple[int, int, Dict[str, int]]":
    """Prompt tokens (cached and tool-use ones included), completion tokens (thinking included, as billed)
    and the parts worth keeping apart."""
    def n(key: str) -> int:
        return int(usage.get(key) or 0)
    extra = {name: n(key) for key, name in (("cachedContentTokenCount", "cached_tokens"),
                                            ("thoughtsTokenCount", "thoughts_tokens"),
                                            ("toolUsePromptTokenCount", "tool_use_prompt_tokens"))
             if n(key)}
    return n("promptTokenCount") + n("toolUsePromptTokenCount"), \
        n("candidatesTokenCount") + n("thoughtsTokenCount"), extra



def _grounding(grounding: Any, meta: Dict[str, Any]) -> None:
    """The sources of a Google Search answer (``groundingMetadata``) as ``meta["citations"]``, and the queries it
    made as ``meta["search_queries"]``."""
    if not isinstance(grounding, dict):
        return
    for chunk in grounding.get("groundingChunks") or ():
        web = chunk.get("web") or {}
        cite(meta, web.get("uri"), web.get("title"))
    if grounding.get("webSearchQueries"):
        meta["search_queries"] = list(grounding["webSearchQueries"])
        hosted_call(meta, "google_search", "completed", ", ".join(str(q) for q in grounding["webSearchQueries"]),
                    len(grounding.get("groundingChunks") or ()))

class Gemini(WireFormat):
    name = "gemini"
    param_map = {"stop": "stopSequences", "top_p": "topP", "top_k": "topK"}
    max_tokens_param = "maxOutputTokens"
    stop_map = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter",
                "RECITATION": "content_filter", "BLOCKLIST": "content_filter",
                "PROHIBITED_CONTENT": "content_filter", "SPII": "content_filter",
                "LANGUAGE": "content_filter", "IMAGE_SAFETY": "content_filter"}
    cut_reasons = UnknownIsCut(("length", "content_filter"))
    unknown_is_cut = True
    retry_statuses = (408,)
    carries_state = True

    def __init__(self, api_version: str = API_VERSION) -> None:
        if not isinstance(api_version, str) or not re.fullmatch(r"v[0-9]+[a-z0-9]*", api_version):
            raise ValueError("api_version must look like 'v1beta' or 'v1'")
        self.api_version = api_version

    # -- address and headers ---------------------------------------------------------------------

    def default_endpoint(self) -> Optional[str]:
        return DEFAULT_ENDPOINT

    def _model_id(self, llm: Any) -> str:
        model = (llm.model or "")
        model = model[len("models/"):] if model.startswith("models/") else model
        if not _MODEL.match(model):
            raise LLMError(f"the model {llm.model!r} is not a Gemini model id such as "
                           "'gemini-2.5-flash' (letters, digits, '.', '_' and '-' only)",
                           endpoint=llm.endpoint, model=llm.model)
        return model

    def _host(self, llm: Any) -> str:
        """The address without a trailing slash or version."""
        host = (llm.endpoint or self.default_endpoint() or "").rstrip("/")
        for suffix in (f"/{self.api_version}", "/v1beta"):
            if host.endswith(suffix):
                return host[: -len(suffix)]
        return host

    def _base(self, llm: Any, method: str) -> str:
        return f"{self._host(llm)}/{self.api_version}/models/{self._model_id(llm)}:{method}"

    def url(self, llm: Any) -> str:
        return self._base(llm, "generateContent")

    # -- Files API: a resumable upload in two requests; the file is then named by its address (``uri``) ---------

    def _own_host(self, llm: Any, url: str) -> bool:
        """Whether ``url`` (named by the server) is this API's own host: the endpoint's, or Google's over https.
        The upload address is never followed anywhere else, whatever a reply says."""
        got, own = urlsplit(url), urlsplit(self._host(llm))
        if got.scheme == own.scheme and got.netloc == own.netloc:
            return True
        return got.scheme == "https" and (got.hostname or "").endswith(".googleapis.com")

    def upload_file(self, llm: Any, source: FileSource, purpose: Optional[str] = None) -> UploadedFile:
        if purpose:
            raise LLMError("purpose= is an OpenAI Files API field; Gemini has none")
        host = self._host(llm)
        start = file_call(llm, "POST", f"{host}/upload/{self.api_version}/files", headers={
            "X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(source.size),
            "X-Goog-Upload-Header-Content-Type": source.mime_type, "Content-Type": "application/json"},
            json={"file": {"display_name": source.name}})
        target = start.headers.get("x-goog-upload-url") or ""
        if not (target and self._own_host(llm, target)):
            raise LLMError("the Gemini Files API did not give an upload address of its own")
        done = file_call(llm, "POST", target, auth=False, headers={
            "X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize"},
            body=lambda: StreamBody(source))
        file = json_object(done).get("file")
        uri = file.get("uri") if isinstance(file, dict) else None
        if not (isinstance(uri, str) and self._own_host(llm, uri) and _FILE.search(urlsplit(uri).path)):
            raise LLMError("the Gemini Files API answered without a usable file address")
        self._wait_active(llm, file, uri)
        return UploadedFile(url=uri, mime_type=source.mime_type, name=source.name, size=source.size)

    def _wait_active(self, llm: Any, file: Dict[str, Any], uri: str) -> None:
        """A video or audio file is processed before a model may use it: poll until it is ``ACTIVE`` (at most
        ``llm.timeout`` seconds; ``FAILED`` is an error)."""
        deadline = time.monotonic() + llm.timeout
        while file.get("state") == "PROCESSING":
            if time.monotonic() >= deadline:
                raise LLMError(f"the Gemini file is still being processed after {llm.timeout} s; try again later "
                               "or raise LLM(timeout=)")
            time.sleep(1.0)
            file = json_object(file_call(llm, "GET", uri))          # the file itself, not wrapped
        if file.get("state") == "FAILED":
            raise LLMError("the Gemini Files API could not process the file")

    def delete_file(self, llm: Any, file_ref: str) -> None:
        found = _FILE.search(urlsplit(file_ref).path if "://" in file_ref else file_ref)
        if not found:
            raise LLMError("a Gemini file is named by the address its Files API gave (files/ID)")
        file_call(llm, "DELETE", f"{self._host(llm)}/{self.api_version}/{found.group(1)}")

    def stream_url(self, llm: Any) -> str:
        return self._base(llm, "streamGenerateContent") + "?alt=sse"

    _DURATION = re.compile(r"\A(\d+(?:\.\d+)?)s\Z")

    def retry_hint(self, headers: Mapping[str, str], body: Any) -> Optional[float]:
        """Google puts the wait in the error body: ``error.details[]`` has a ``RetryInfo`` with ``retryDelay``
        (``"3.5s"``); the ``Retry-After`` header is used when there is no such detail."""
        error = body.get("error") if isinstance(body, dict) else None
        for detail in (error.get("details") or []) if isinstance(error, dict) else []:
            if isinstance(detail, dict) and str(detail.get("@type", "")).endswith("RetryInfo"):
                found = self._DURATION.match(str(detail.get("retryDelay", "")))
                if found:
                    return float(found.group(1))
        return super().retry_hint(headers, body)

    def mark_stream(self, payload: Dict[str, Any]) -> None:
        """Streaming is the address, not a body field (the API rejects an unknown ``stream`` field)."""

    def auth_headers(self, llm: Any) -> Dict[str, str]:
        return {"x-goog-api-key": llm.api_key} if llm.api_key else {}

    # -- request ---------------------------------------------------------------------------------

    def encode_turn(self, turn: Turn, names: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
        if turn.role != "user" and turn.state:
            return {"role": "model", "parts": list(turn.state)}          # signed parts, unchanged
        parts: List[Dict[str, Any]] = []
        for part in turn.parts:
            if isinstance(part, TextPart):
                parts.append({"text": part.text})
            elif isinstance(part, MediaPart):
                parts.append(self.encode_media(part, turn.role))
            elif isinstance(part, ToolUsePart):
                call: Dict[str, Any] = {"name": part.name, "args": part.input}
                if not part.id.startswith(DERIVED_ID):
                    call["id"] = part.id
                parts.append({"functionCall": call})
            elif isinstance(part, ToolResultPart):
                name = (names or {}).get(part.id)
                if name is None:
                    raise LLMError(f"the tool result {part.id!r} has no matching tool call in the "
                                   "conversation; Gemini needs the function's name")
                reply: Dict[str, Any] = {"name": name, "response": {"result": part.content}}
                if not part.id.startswith(DERIVED_ID):
                    reply["id"] = part.id
                parts.append({"functionResponse": reply})
        return {"role": "user" if turn.role == "user" else "model", "parts": parts}

    # -- media: inlineData for bytes, fileData for an address; every kind (the model decides what it takes) --

    def _media(self, part: Any, role: str) -> Dict[str, Any]:
        if part.file_id:
            raise LLMError("Gemini takes media as bytes or as the address (uri) its Files API gave; "
                           "pass the uri with from_url")
        if not part.mime_type:
            raise LLMError("Gemini needs the mime_type of a media part (pass mime_type=)")
        if part.url:
            return {"fileData": {"mimeType": part.mime_type, "fileUri": part.url}}
        return {"inlineData": {"mimeType": part.mime_type, "data": part.b64()}}

    encode_image = encode_document = encode_audio = encode_video = _media

    def encode_tool(self, tool: Any) -> Dict[str, Any]:
        return {"name": tool.name, "description": tool.description,
                "parametersJsonSchema": tool.input_schema}

    hosted_kinds = ("google_search",)

    def hosted_wire(self, tool: Any) -> Dict[str, Any]:
        return {tool.hosted_kind: dict(tool.options)}

    def assemble(self, llm: Any, conversation: Conversation, tools: Optional[List[Dict[str, Any]]],
                 params: Dict[str, Any]) -> Dict[str, Any]:
        names = {p.id: p.name for t in conversation.turns for p in t.parts if isinstance(p, ToolUsePart)}
        payload: Dict[str, Any] = {"contents": [self.encode_turn(t, names) for t in conversation.turns]}
        if conversation.system:
            payload["systemInstruction"] = {"parts": [{"text": conversation.system}]}
        config = params.pop("generationConfig", None) or {}
        if not isinstance(config, dict):
            raise LLMError("generationConfig must be a dict")
        config = dict(config)
        for key, value in params.items():
            if key in GENERATION_KEYS:
                config[key] = value
            else:
                payload[key] = value
        if isinstance(config.get("stopSequences"), str):
            config["stopSequences"] = [config["stopSequences"]]
        if config:
            payload["generationConfig"] = config
        if tools:
            declared = [t for t in tools if "name" in t]
            payload["tools"] = ([{"functionDeclarations": declared}] if declared else []) + [
                t for t in tools if "name" not in t]                    # the provider's own tools: one entry each
        return payload

    def check_request(self, payload: Dict[str, Any]) -> None:
        stops = (payload.get("generationConfig") or {}).get("stopSequences")
        if isinstance(stops, list) and len(stops) > MAX_STOP_SEQUENCES:
            raise LLMError(f"Gemini takes at most {MAX_STOP_SEQUENCES} stop sequences, got {len(stops)}")

    def native_structured(self, payload: Dict[str, Any], want: StructuredRequest) -> bool:
        sent = inline_refs(state_as_text(want.schema))
        if sent is None:
            return False
        config = payload.setdefault("generationConfig", {})
        config.setdefault("responseMimeType", "application/json")
        config.setdefault("responseJsonSchema", sent)
        return True

    def force_tool(self, payload: Dict[str, Any], name: str, description: str,
                   schema: Dict[str, Any]) -> None:
        payload["tools"] = [{"functionDeclarations": [
            {"name": FORCED_TOOL, "description": description, "parametersJsonSchema": schema}]}]
        payload.setdefault("toolConfig", {"functionCallingConfig": {
            "mode": "ANY", "allowedFunctionNames": [FORCED_TOOL]}})

    # -- reply -----------------------------------------------------------------------------------

    @staticmethod
    def _made(part: Dict[str, Any]) -> MediaPart:
        """A media part the model made: ``inlineData`` (bytes) or ``fileData`` (an address)."""
        if "inlineData" in part:
            blob = part["inlineData"] or {}
            return decode_media(blob.get("data") or "", blob.get("mimeType"))
        ref = part["fileData"] or {}
        return MediaPart.from_url(ref.get("fileUri") or "", ref.get("mimeType"))

    def decode(self, llm: Any, body: Dict[str, Any], headers: Mapping[str, str]) -> Reply:
        from motif_ai.core.llm import ToolCallRequest
        if body.get("error"):
            error = body["error"]
            raise LLMError(f"the server reported an error: "
                           f"{error.get('message') if isinstance(error, dict) else error}",
                           endpoint=llm.endpoint, model=llm.model)
        want = current_structured()
        prompt, completion, extra = _usage(body.get("usageMetadata") or {})
        meta: Dict[str, Any] = {"provider": self.name, "model": body.get("modelVersion") or llm.model}
        if body.get("responseId"):
            meta["id"] = body["responseId"]
        meta.update(extra)
        candidates = body.get("candidates") or []
        if not candidates:
            block = (body.get("promptFeedback") or {}).get("blockReason")
            if not block:
                raise LLMError("the reply has no candidates and no block reason "
                               f"(promptFeedback): {str(body)[:200]}",
                               endpoint=llm.endpoint, model=llm.model)
            meta["block_reason"] = block
            return Reply(text="", finish_reason="content_filter", prompt_tokens=prompt,
                         completion_tokens=completion, meta=meta)
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text: List[str] = []
        calls: List[Any] = []
        other: Dict[str, int] = {}
        forced: Optional[Dict[str, Any]] = None
        thoughts = 0
        made: List[Any] = []
        for part in parts:
            call = part.get("functionCall")
            if part.get("thought"):
                thoughts += 1
            elif "inlineData" in part or "fileData" in part:           # media the model made
                made.append(self._made(part))
            elif "text" in part:
                text.append(part.get("text") or "")
            elif call:
                if call.get("name") == FORCED_TOOL and want is not None:
                    forced = call.get("args") or {}
                else:
                    calls.append(ToolCallRequest(
                        tool_call_id=call.get("id") or f"{DERIVED_ID}{len(calls)}-{call.get('name')}",
                        tool_name=call.get("name") or "", arguments=call.get("args") or {}))
            else:
                kind = next((k for k in part if k not in ("thoughtSignature",)), "unknown")
                other[kind] = other.get(kind, 0) + 1
        raw = candidate.get("finishReason") or ""
        reason = self.stop_reason(raw)
        joined = "".join(text)
        if forced is not None:
            joined = json.dumps(forced)
        elif calls and reason == "stop":
            reason = "tool_calls"
        elif want is not None and want.with_state and joined:
            joined = state_as_object(joined)
        meta["stop_reason"] = raw
        if thoughts:
            meta["thought_parts"] = thoughts
        if other:
            meta["ignored_parts"] = other
        _grounding(candidate.get("groundingMetadata"), meta)
        signed = forced is None and any("thoughtSignature" in p for p in parts)
        return Reply(text=joined, tool_calls=calls, finish_reason=reason, prompt_tokens=prompt,
                     completion_tokens=completion, meta=meta, state=list(parts) if signed else [],
                     parts=made)

    def decode_event(self, llm: Any, event: Dict[str, Any], state: StreamState) -> Optional[str]:
        end = state.end
        if event.get("error"):
            raise IncompleteReplyError(
                f"The server reported an error mid-stream: {event['error']}",
                endpoint=llm.endpoint, model=llm.model)
        usage = event.get("usageMetadata")
        if usage:
            end.prompt_tokens, end.completion_tokens, extra = _usage(usage)
            end.meta.update(extra)
        if event.get("modelVersion"):
            end.meta["model"] = event["modelVersion"]
        candidates = event.get("candidates") or []
        if not candidates:
            block = (event.get("promptFeedback") or {}).get("blockReason")
            if block:
                end.reason, end.complete = "content_filter", False
                end.meta["block_reason"] = block
                state.done = True
            return None
        candidate = candidates[0]
        want = current_structured()
        text: List[str] = []
        seen = state.scratch.setdefault("parts", [])
        for part in (candidate.get("content") or {}).get("parts") or []:
            call = part.get("functionCall")
            seen.append(part)
            if part.get("thought"):
                continue
            if "inlineData" in part:                                 # media the model made: whole, as a delta
                blob = part["inlineData"] or {}
                mime = blob.get("mimeType")
                state.media.add_b64(len(state.media), (mime or "").split("/")[0], mime, blob.get("data") or "")
            elif "fileData" in part:
                state.media.ref(self._made(part))
            elif "text" in part:
                text.append(part.get("text") or "")
            elif call and call.get("name") == FORCED_TOOL and want is not None:
                text.append(json.dumps(call.get("args") or {}))      # the forced tool's args are the object
                state.scratch["forced"] = True
            elif call:
                name = call.get("name") or ""
                state.tools.whole(call.get("id") or f"{DERIVED_ID}{len(state.tools)}-{name}", name,
                                  call.get("args") or {})
        _grounding(candidate.get("groundingMetadata"), end.meta)
        raw = candidate.get("finishReason")
        if raw:
            end.reason = self.stop_reason(raw)
            end.complete = end.reason not in self.cut_reasons
            if len(state.tools) and end.reason == "stop":
                end.reason = "tool_calls"
            if not state.scratch.get("forced") and any("thoughtSignature" in p for p in seen):
                end.state = list(seen)                       # as the API gave them: it checks the signatures
        return "".join(text) or None
