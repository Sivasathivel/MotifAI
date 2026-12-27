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
from typing import Any, Dict, Iterable, List, Mapping, Optional

from motif_ai.core.exceptions import IncompleteReplyError, LLMError
from motif_ai.core.providers.base import Reply, StructuredRequest, current_structured
from motif_ai.core.providers.conversation import (Conversation, TextPart, ToolResultPart,
                                                  ToolUsePart, Turn)
from motif_ai.core.providers.structured import inline_refs, state_as_object, state_as_text
from motif_ai.core.providers.wireformat import StreamState, WireFormat

DEFAULT_ENDPOINT = "https://generativelanguage.googleapis.com"
API_VERSION = "v1beta"
FORCED_TOOL = "motif_structured_output"
UNKNOWN = "unknown_finish:"
DERIVED_ID = "motif-call-"
MAX_STOP_SEQUENCES = 5

_MODEL = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")

#: request keys that belong in ``generationConfig`` (anything else is a key of the request itself)
GENERATION_KEYS = frozenset({
    "maxOutputTokens", "temperature", "topP", "topK", "stopSequences", "candidateCount", "seed",
    "presencePenalty", "frequencyPenalty", "responseLogprobs", "logprobs", "responseMimeType",
    "responseJsonSchema", "responseModalities", "thinkingConfig", "mediaResolution", "speechConfig"})


class _Cuts(tuple):
    """The finish reasons that raise: the listed ones and every ``unknown_finish:`` one."""

    def __contains__(self, reason: object) -> bool:
        return super().__contains__(reason) or (isinstance(reason, str) and reason.startswith(UNKNOWN))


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


class Gemini(WireFormat):
    name = "gemini"
    param_map = {"stop": "stopSequences", "top_p": "topP", "top_k": "topK"}
    max_tokens_param = "maxOutputTokens"
    stop_map = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter",
                "RECITATION": "content_filter", "BLOCKLIST": "content_filter",
                "PROHIBITED_CONTENT": "content_filter", "SPII": "content_filter",
                "LANGUAGE": "content_filter", "IMAGE_SAFETY": "content_filter"}
    cut_reasons = _Cuts(("length", "content_filter"))
    retry_statuses = (408,)
    carries_state = True

    def __init__(self, api_version: str = API_VERSION) -> None:
        if not isinstance(api_version, str) or not re.fullmatch(r"v[0-9]+[a-z0-9]*", api_version):
            raise ValueError("api_version must look like 'v1beta' or 'v1'")
        self.api_version = api_version

    # -- address and headers ---------------------------------------------------------------------

    def _base(self, llm: Any, method: str) -> str:
        model = (llm.model or "")
        model = model[len("models/"):] if model.startswith("models/") else model
        if not _MODEL.match(model):
            raise LLMError(f"the model {llm.model!r} is not a Gemini model id such as "
                           "'gemini-2.5-flash' (letters, digits, '.', '_' and '-' only)",
                           endpoint=llm.endpoint, model=llm.model)
        host = (llm.endpoint or DEFAULT_ENDPOINT).rstrip("/")
        for suffix in (f"/{self.api_version}", "/v1beta"):
            if host.endswith(suffix):
                host = host[: -len(suffix)]
                break
        return f"{host}/{self.api_version}/models/{model}:{method}"

    def url(self, llm: Any) -> str:
        return self._base(llm, "generateContent")

    def stream_url(self, llm: Any) -> str:
        return self._base(llm, "streamGenerateContent") + "?alt=sse"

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

    def encode_tool(self, tool: Any) -> Dict[str, Any]:
        return {"name": tool.name, "description": tool.description,
                "parametersJsonSchema": tool.input_schema}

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
            payload["tools"] = [{"functionDeclarations": tools}]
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

    def stop_reason(self, raw: Optional[str]) -> str:
        mapped = self.stop_map.get(raw or "")
        return mapped if mapped is not None else f"{UNKNOWN}{raw or '(none)'}"

    def extend(self, stop_map: Optional[Mapping[str, str]] = None, cut_reasons: Iterable[str] = (),
               retry_statuses: Iterable[int] = ()) -> "Gemini":
        super().extend(stop_map, (), retry_statuses)
        self.cut_reasons = _Cuts(tuple(self.cut_reasons) + tuple(cut_reasons))
        return self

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
        for part in parts:
            call = part.get("functionCall")
            if part.get("thought"):
                thoughts += 1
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
        signed = forced is None and any("thoughtSignature" in p for p in parts)
        return Reply(text=joined, tool_calls=calls, finish_reason=reason, prompt_tokens=prompt,
                     completion_tokens=completion, meta=meta, state=list(parts) if signed else [])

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
        for part in (candidate.get("content") or {}).get("parts") or []:
            call = part.get("functionCall")
            if part.get("thought"):
                continue
            if "text" in part:
                text.append(part.get("text") or "")
            elif call and call.get("name") == FORCED_TOOL and want is not None:
                text.append(json.dumps(call.get("args") or {}))      # the forced tool's args are the object
        raw = candidate.get("finishReason")
        if raw:
            end.reason = self.stop_reason(raw)
            end.complete = end.reason not in self.cut_reasons
        return "".join(text) or None
