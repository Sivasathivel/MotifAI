"""Amazon Bedrock Converse API, ``LLM(provider="bedrock")``: a :class:`WireFormat` (M7b-5, FR-PRV-01/02).

From AWS's published API reference (items marked *unverified* are not stated by the pages we could read
and are confirmed by a live check, spec §22A):

* address: ``POST https://bedrock-runtime.{region}.amazonaws.com/model/{modelId}/converse`` (streaming:
  ``/converse-stream``).  ``model=`` is a model id, an inference profile id or an ARN; it is URL-encoded
  as one path segment (*unverified:* how the service canonicalises ``:`` in it, the signer follows AWS's
  own SDKs).  ``LLM(endpoint=...)`` overrides the host (a VPC endpoint, a test server);
* credentials, so that nobody types them twice: ``api_key=`` is a **Bedrock API key**, sent as
  ``Authorization: Bearer``; otherwise requests are signed with SigV4 (standard library only, no boto3,
  service name ``bedrock``, *unverified*) with credentials from, in order, ``credentials=`` (a callable,
  called for each request, returning :class:`AwsCredentials` or ``(access_key, secret[, token])``),
  ``source=`` (any ``CredentialSource``), ``profile=``, otherwise the standard chain of ``awscreds.py``: the
  ``AWS_*`` variables, web identity (EKS IRSA), the ``AWS_PROFILE``/``default`` profile (keys, AssumeRole,
  ``credential_process``, SSO), container credentials (ECS, EKS Pod Identity) and EC2 instance metadata.  The region is ``region=``, ``AWS_REGION``, ``AWS_DEFAULT_REGION`` or the
  profile's ``region`` in ``~/.aws/config``.  One ``BedrockConverse(...)`` registered once
  (``register_provider``) serves every ``LLM``; with the environment set up, ``LLM(provider="bedrock",
  model=...)`` needs nothing else;
* the system prompt is ``system``; roles ``user``/``assistant``; a tool call is a ``toolUse`` block and its
  result a ``toolResult`` block of a user turn whose content is always ``[{"text": ...}]``;
* ``max_tokens`` (and aliases) is ``inferenceConfig.maxTokens`` (optional: without it the model's own default
  applies, often low, and a cut reply raises ``IncompleteReplyError``), ``temperature``, ``top_p`` -> ``topP``,
  ``stop`` -> ``stopSequences``.  ``inferenceConfig={...}`` is merged (named parameters win); model-specific
  options go in ``additionalModelRequestFields={...}`` (for example ``{"top_k": 200}``); any other Converse
  field (``guardrailConfig``, ``serviceTier``, ``performanceConfig``, ``requestMetadata``) passes through;
  a ``toolConfig={...}`` (for example a ``toolChoice``) is merged with the call's own tools;
* **reasoning**: ``reasoningContent`` blocks of a reply are kept as ``provider_state`` and sent back unchanged
  first in that assistant turn (the docs: include the signature and all previous messages);
* stop reasons: ``end_turn``/``stop_sequence`` normal, ``tool_use`` a tool call, ``max_tokens`` and
  ``model_context_window_exceeded`` ``length``, ``guardrail_intervened`` and ``content_filtered``
  ``content_filter``; **any other (``malformed_model_output``, ``malformed_tool_use``, a new one) is a cut named
  ``unknown_finish:<VALUE>``**.  Usage counts cache reads and writes; they are in ``meta``;
* HTTP 408 (``ModelTimeoutException``) is retried besides the shared 429/500/502/503/504; 424 is not;
* **structured output**: native ``outputConfig.textFormat`` with the schema as a JSON *string*, sanitised
  (every object closed, bounds removed, at most 12 optional properties); a schema it cannot say (a map,
  recursion, too many optional properties) is a forced tool call (``toolChoice``, which AWS documents for
  some models only: elsewhere it is the API's error).  ``_motif_state`` travels as JSON text;
* **streaming**: AWS binary event stream (``eventstream.py``), read through ``stream_source``/``events``;
  an exception frame, a corrupt frame and a stream cut mid-message raise ``IncompleteReplyError``.  No
  automatic prompt-cache setting is sent (Claude's automatic caching is an ``additionalModelRequestFields``
  entry that the caller may pass).

* ``BedrockConverse(cache=("system", "tools", "messages"))`` puts a ``cachePoint`` after the system prompt, after
  the last tool, after the last message (off by default; unknown places are an error);
* a guardrail's trace (``guardrailConfig={..., "trace": "enabled"}``) is in ``meta["guardrail"]``, kept whole
  unless it is over 16 KB, then a ``{"truncated": true, "bytes": N}`` note;

Not here (spec §22A): InvokeModel (a body per model family).
"""
from __future__ import annotations

import json
import re
import threading
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple, Union
from urllib.parse import quote

from motif_ai.core.exceptions import IncompleteReplyError, LLMError
from motif_ai.core.providers.aws import AwsCredentials, find_region, sign_v4
from motif_ai.core.providers.awscreds import AwsCredentialChain
from motif_ai.core.providers.credentials import CredentialSource
from motif_ai.core.providers.base import Reply, StructuredRequest, cite, current_structured, header_value
from motif_ai.core.providers.media import MediaPart
from motif_ai.core.providers.conversation import (Conversation, TextPart, ToolResultPart,
                                                  ToolUsePart, Turn)
from motif_ai.core.providers.eventstream import EventStreamError, decode_events
from motif_ai.core.providers.structured import native_schema, state_as_object, state_as_text
from motif_ai.core.providers.wireformat import StreamState, UnknownIsCut, WireFormat

FORCED_TOOL = "motif_structured_output"
SERVICE = "bedrock"
MAX_OPTIONAL_PROPERTIES = 12
_INFERENCE_KEYS = frozenset({"maxTokens", "temperature", "topP", "stopSequences"})
_HOST = re.compile(r"bedrock-runtime(?:-fips)?\.([a-z0-9-]+)\.amazonaws\.com")

Credentials = Union[AwsCredentials, Tuple[str, ...]]


def _optional_properties(node: Any) -> int:
    """How many properties of the schema are not required (the native mode allows few)."""
    if isinstance(node, list):
        return sum(_optional_properties(n) for n in node)
    if not isinstance(node, dict):
        return 0
    count = 0
    props = node.get("properties")
    if isinstance(props, dict):
        count += len(set(props) - set(node.get("required") or ()))
    return count + sum(_optional_properties(v) for v in node.values())


def _usage(usage: Mapping[str, Any]) -> "tuple[int, int, Dict[str, int]]":
    read, write = int(usage.get("cacheReadInputTokens") or 0), int(usage.get("cacheWriteInputTokens") or 0)
    extra = {name: n for name, n in (("cache_read_tokens", read), ("cache_write_tokens", write)) if n}
    return int(usage.get("inputTokens") or 0) + read + write, int(usage.get("outputTokens") or 0), extra


GUARDRAIL_TRACE_LIMIT = 16 * 1024


def _guardrail_meta(trace: Any) -> Dict[str, Any]:
    """``{"guardrail": ...}`` for a reply's guardrail trace (``{}`` when there is none).  A trace over
    ``GUARDRAIL_TRACE_LIMIT`` bytes is replaced by a note saying so, so a long trace never fails a call."""
    guardrail = trace.get("guardrail") if isinstance(trace, dict) else None
    if not guardrail:
        return {}
    size = len(json.dumps(guardrail))
    return {"guardrail": guardrail if size <= GUARDRAIL_TRACE_LIMIT else {"truncated": True, "bytes": size}}


class BedrockConverse(WireFormat):
    name = "bedrock"
    param_map = {"stop": "stopSequences", "top_p": "topP"}
    max_tokens_param = "maxTokens"
    stop_map = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls",
                "max_tokens": "length", "model_context_window_exceeded": "length",
                "guardrail_intervened": "content_filter", "content_filtered": "content_filter"}
    cut_reasons = UnknownIsCut(("length", "content_filter"))
    unknown_is_cut = True
    retry_statuses = (408,)
    carries_state = True

    CACHE_PLACES = ("system", "tools", "messages")

    def __init__(self, region: Optional[str] = None, profile: Optional[str] = None,
                 credentials: Optional[Callable[[], Credentials]] = None,
                 source: Optional[CredentialSource] = None, cache: Iterable[str] = ()) -> None:
        if credentials is not None and not callable(credentials):
            raise TypeError("credentials must be a callable returning AwsCredentials or "
                            "(access_key, secret_key[, session_token])")
        if source is not None and not isinstance(source, CredentialSource):
            raise TypeError("source must be a CredentialSource (see motif_ai.core.providers.credentials)")
        places = (cache,) if isinstance(cache, str) else tuple(cache)
        unknown = [p for p in places if p not in self.CACHE_PLACES]
        if unknown:
            raise ValueError(f"cache= places must be among {self.CACHE_PLACES}, got {unknown}")
        self.cache = places
        self.region, self.profile, self.credentials = region, profile, credentials
        self._source, self._source_lock = source, threading.Lock()

    # -- address, region, credentials --------------------------------------------------------------

    def _region(self) -> Optional[str]:
        return find_region(self.region, self.profile)

    def default_endpoint(self) -> Optional[str]:
        region = self._region()
        return f"https://bedrock-runtime.{region}.amazonaws.com" if region else None

    def _host(self, llm: Any) -> str:
        host = llm.endpoint or self.default_endpoint()
        if not host:
            raise LLMError("Bedrock needs a region: pass region=, set AWS_REGION, or give the endpoint",
                           model=llm.model)
        return host.rstrip("/")

    def _path(self, llm: Any, action: str) -> str:
        if not llm.model:
            raise LLMError("Bedrock needs model= (a model id, an inference profile id or an ARN)")
        return f"{self._host(llm)}/model/{quote(llm.model, safe='')}/{action}"

    def url(self, llm: Any) -> str:
        return self._path(llm, "converse")

    def stream_url(self, llm: Any) -> str:
        return self._path(llm, "converse-stream")

    def mark_stream(self, payload: Dict[str, Any]) -> None:
        """Streaming is the address (``/converse-stream``), not a body field."""

    def auth_headers(self, llm: Any) -> Dict[str, str]:
        return {"Authorization": f"Bearer {llm.api_key}"} if llm.api_key else {}

    def _chain(self) -> CredentialSource:
        """The credential source of this provider: the one given, else the standard chain (built once, so
        what it fetched stays cached)."""
        if self._source is None:
            with self._source_lock:
                if self._source is None:
                    self._source = AwsCredentialChain.default(self.profile)
        return self._source

    def _credentials(self) -> AwsCredentials:
        if self.credentials is None:
            return self._chain().get()
        try:
            given = self.credentials()
        except Exception as exc:                                                    # noqa: BLE001
            raise LLMError(f"the credentials callable failed: {type(exc).__name__}: {exc}") from exc
        if isinstance(given, AwsCredentials):
            return given
        if isinstance(given, (tuple, list)) and 2 <= len(given) <= 3:
            return AwsCredentials(*given)
        raise LLMError("the credentials callable must return AwsCredentials or "
                       "(access_key, secret_key[, session_token])")

    def prepare(self, llm: Any, url: str, payload: Dict[str, Any], headers: Dict[str, str]
                ) -> "tuple[Dict[str, Any], Dict[str, str]]":
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if llm.api_key or "authorization" in {k.lower() for k in headers}:
            return {"data": body}, headers                            # a Bedrock API key: no signing
        region = self._region() or (_HOST.search(url).group(1) if _HOST.search(url) else None)
        if not region:
            raise LLMError("Bedrock needs a region to sign the request: pass region=, set AWS_REGION, "
                           "or use the regional endpoint", model=llm.model)
        return {"data": body}, sign_v4("POST", url, headers, body, self._credentials(), region, SERVICE)

    # -- request -----------------------------------------------------------------------------------

    def encode_turn(self, turn: Turn) -> Dict[str, Any]:
        blocks: List[Dict[str, Any]] = list(turn.state)                # reasoning blocks come first, unchanged
        for part in turn.parts:
            if isinstance(part, TextPart):
                blocks.append({"text": part.text})
            elif isinstance(part, ToolUsePart):
                blocks.append({"toolUse": {"toolUseId": part.id, "name": part.name, "input": part.input}})
            elif isinstance(part, ToolResultPart):
                blocks.append({"toolResult": {"toolUseId": part.id, "content": [{"text": part.content}]}})
            elif isinstance(part, MediaPart):
                block = self.encode_media(part, turn.role)
                if block is not None:
                    blocks.append(block)
        return {"role": turn.role, "content": blocks}

    # -- media: image, document and video blocks (no audio); a model's own media is not sent back -----------

    _IMAGE = {"image/png": "png", "image/jpeg": "jpeg", "image/gif": "gif", "image/webp": "webp"}
    _DOCUMENT = {"application/pdf": "pdf", "text/csv": "csv", "application/msword": "doc",
                 "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
                 "application/vnd.ms-excel": "xls",
                 "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
                 "text/html": "html", "text/plain": "txt", "text/markdown": "md"}
    _VIDEO = {"video/x-matroska": "mkv", "video/quicktime": "mov", "video/mp4": "mp4", "video/webm": "webm",
              "video/x-flv": "flv", "video/mpeg": "mpeg", "video/x-ms-wmv": "wmv", "video/3gpp": "three_gp"}

    def _media_block(self, key: str, formats: Dict[str, str], part: Any, extra: Dict[str, Any]) -> Dict[str, Any]:
        if part.file_id:
            raise LLMError("Converse takes media as bytes or an s3:// address, not a file id")
        fmt = formats.get(part.mime_type or "")
        if fmt is None:
            raise LLMError(f"Converse takes this kind of media as {', '.join(formats)}; got {part.mime_type!r}")
        if part.url:
            if not part.url.startswith("s3://"):
                raise LLMError("Converse reads media from s3:// addresses only (or send the bytes)")
            source: Dict[str, Any] = {"s3Location": {"uri": part.url}}
        else:
            source = {"bytes": part.b64()}
        return {key: {"format": fmt, "source": source, **extra}}

    def encode_image(self, part: Any, role: str) -> Optional[Dict[str, Any]]:
        return self._media_block("image", self._IMAGE, part, {}) if role == "user" else None

    def encode_document(self, part: Any, role: str) -> Optional[Dict[str, Any]]:
        if role != "user":
            return None
        stem = re.sub(r"[^A-Za-z0-9 \-()\[\]]", " ", (part.name or "document").rsplit(".", 1)[0]).strip()
        return self._media_block("document", self._DOCUMENT, part, {"name": re.sub(r" +", " ", stem) or "document"})

    def encode_video(self, part: Any, role: str) -> Optional[Dict[str, Any]]:
        return self._media_block("video", self._VIDEO, part, {}) if role == "user" else None

    def request_id(self, headers: Mapping[str, str]) -> Optional[str]:
        value = header_value(headers, "x-amzn-requestid") if headers else None
        return value if isinstance(value, str) and value else None

    hosted_kinds = ("nova_grounding",)

    def hosted_wire(self, tool: Any) -> Dict[str, Any]:
        """A tool the service runs: Amazon Nova's web grounding is a ``systemTool`` entry."""
        return {"systemTool": {"name": tool.hosted_kind, **tool.options}}

    def encode_tool(self, tool: Any) -> Dict[str, Any]:
        spec: Dict[str, Any] = {"name": tool.name, "inputSchema": {"json": tool.input_schema}}
        if tool.description:
            spec["description"] = tool.description
        return {"toolSpec": spec}

    def assemble(self, llm: Any, conversation: Conversation, tools: Optional[List[Dict[str, Any]]],
                 params: Dict[str, Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"messages": [self.encode_turn(t) for t in conversation.turns]}
        if conversation.system:
            payload["system"] = [{"text": conversation.system}]
        inference = params.pop("inferenceConfig", None) or {}
        tool_config = params.pop("toolConfig", None) or {}
        if not isinstance(inference, dict) or not isinstance(tool_config, dict):
            raise LLMError("inferenceConfig and toolConfig must be dicts")
        inference = dict(inference)
        for key, value in params.items():
            if key in _INFERENCE_KEYS:
                inference[key] = value
            else:
                payload[key] = value
        if isinstance(inference.get("stopSequences"), str):
            inference["stopSequences"] = [inference["stopSequences"]]
        if inference:
            payload["inferenceConfig"] = inference
        if tools:
            tool_config = {**tool_config, "tools": tools}
        if tool_config:
            payload["toolConfig"] = tool_config
        if self.cache:
            self._place_cache_points(payload)
        return payload

    def _place_cache_points(self, payload: Dict[str, Any]) -> None:
        """A ``cachePoint`` where ``cache=`` says (the provider caches everything before it)."""
        point = {"cachePoint": {"type": "default"}}
        if "system" in self.cache and payload.get("system"):
            payload["system"] = list(payload["system"]) + [point]
        if "tools" in self.cache and (payload.get("toolConfig") or {}).get("tools"):
            payload["toolConfig"] = {**payload["toolConfig"], "tools": list(payload["toolConfig"]["tools"]) + [point]}
        if "messages" in self.cache and payload.get("messages"):
            last = dict(payload["messages"][-1])
            last["content"] = list(last.get("content") or []) + [point]
            payload["messages"] = payload["messages"][:-1] + [last]

    def native_structured(self, payload: Dict[str, Any], want: StructuredRequest) -> bool:
        sent = native_schema(state_as_text(want.schema), also_drop=("minLength", "maxLength"))
        if sent is None or _optional_properties(sent) > MAX_OPTIONAL_PROPERTIES:
            return False
        config = payload.setdefault("outputConfig", {})
        config.setdefault("textFormat", {"type": "json_schema", "structure": {"jsonSchema": {
            "schema": json.dumps(sent), "name": want.name}}})
        return True

    def force_tool(self, payload: Dict[str, Any], name: str, description: str,
                   schema: Dict[str, Any]) -> None:
        config = dict(payload.get("toolConfig") or {})
        config["tools"] = [{"toolSpec": {"name": FORCED_TOOL, "description": description,
                                         "inputSchema": {"json": schema}}}]
        config.setdefault("toolChoice", {"tool": {"name": FORCED_TOOL}})
        payload["toolConfig"] = config

    # -- reply -------------------------------------------------------------------------------------

    def decode(self, llm: Any, body: Dict[str, Any], headers: Mapping[str, str]) -> Reply:
        from motif_ai.core.llm import ToolCallRequest
        message = (body.get("output") or {}).get("message")
        if not isinstance(message, dict):
            raise LLMError(f"the reply has no output message: {str(body.get('message') or body)[:200]}",
                           endpoint=llm.endpoint, model=llm.model)
        want = current_structured()
        text: List[str] = []
        calls: List[Any] = []
        state: List[Any] = []
        other: Dict[str, int] = {}
        forced: Optional[Dict[str, Any]] = None
        sources: Dict[str, Any] = {}
        for block in message.get("content") or []:
            if "text" in block:
                text.append(block.get("text") or "")
            elif "toolUse" in block:
                use = block["toolUse"]
                if use.get("name") == FORCED_TOOL and want is not None:
                    forced = use.get("input") or {}
                else:
                    calls.append(ToolCallRequest(tool_call_id=use["toolUseId"], tool_name=use["name"],
                                                 arguments=use.get("input") or {}))
            elif "reasoningContent" in block:
                state.append(block)                                 # whole, in order: the signature is checked
            elif isinstance(block.get("citationsContent"), dict):   # grounded text: the words and where from
                grounded = block["citationsContent"]
                text += [str(p.get("text") or "") for p in grounded.get("content") or () if isinstance(p, dict)]
                for note in grounded.get("citations") or ():
                    web = ((note or {}).get("location") or {}).get("web") or {}
                    cite(sources, web.get("url"), web.get("domain"), None)
            else:
                kind = next(iter(block), "unknown")
                other[kind] = other.get(kind, 0) + 1
        raw = body.get("stopReason") or ""
        reason = self.stop_reason(raw)
        joined = "".join(text)
        if forced is not None:
            joined = json.dumps(forced)
            reason = "stop" if raw == "tool_use" else reason
        elif want is not None and want.with_state and joined:
            joined = state_as_object(joined)
        prompt, completion, cache = _usage(body.get("usage") or {})
        meta: Dict[str, Any] = {"provider": self.name, "model": llm.model, "stop_reason": raw}
        latency = (body.get("metrics") or {}).get("latencyMs")
        if latency is not None:
            meta["latency_ms"] = latency
        request_id = self.request_id(headers)
        if request_id:
            meta["request_id"] = request_id
        meta.update(cache)
        meta.update(_guardrail_meta(body.get("trace")))
        meta.update(sources)
        if state:
            meta["reasoning_blocks"] = len(state)
        if other:
            meta["ignored_blocks"] = other
        return Reply(text=joined, tool_calls=calls, finish_reason=reason, prompt_tokens=prompt,
                     completion_tokens=completion, meta=meta, state=state)

    # -- stream ------------------------------------------------------------------------------------

    def stream_source(self, resp: Any) -> Any:
        return resp.iter_content(chunk_size=None)                    # binary frames, not lines

    def events(self, source: Any) -> Any:
        try:
            for headers, payload in decode_events(source):
                try:
                    body = json.loads(payload) if payload else {}
                except ValueError as exc:
                    raise IncompleteReplyError(f"The response stream has a message that is not JSON: {exc}") from exc
                if not isinstance(body, dict):
                    body = {"value": body}
                kind = headers.get(":message-type", "event")
                if kind == "event":
                    yield {**body, "type": headers.get(":event-type", "")}
                elif kind == "exception":
                    yield {**body, "type": "exception", "exception": headers.get(":exception-type", "")}
                else:
                    yield {"type": "exception", "exception": headers.get(":error-code", kind),
                           "message": headers.get(":error-message", "")}
        except EventStreamError as exc:
            raise IncompleteReplyError(f"The response stream is corrupt or was cut: {exc}") from exc

    def decode_event(self, llm: Any, event: Dict[str, Any], state: StreamState) -> Optional[str]:
        end = state.end
        forced: set = state.scratch.setdefault("forced", set())
        kind = event.get("type")
        if kind == "exception":
            raise IncompleteReplyError(
                f"The server reported an error mid-stream: {event.get('exception') or 'error'}: "
                f"{event.get('message') or ''}".rstrip(": "), endpoint=llm.endpoint, model=llm.model)
        if kind == "contentBlockStart":
            use = ((event.get("start") or {}).get("toolUse") or {})
            if use.get("name") == FORCED_TOOL:
                forced.add(event.get("contentBlockIndex"))
            elif use:
                state.tools.start(event.get("contentBlockIndex"), use.get("toolUseId") or "", use.get("name") or "")
        elif kind == "contentBlockDelta":
            delta = event.get("delta") or {}
            if delta.get("text"):
                return delta["text"]
            partial = (delta.get("toolUse") or {}).get("input")
            if partial:
                if event.get("contentBlockIndex") in forced:
                    return partial                                   # the forced tool's input is the object
                state.tools.add(event.get("contentBlockIndex"), partial)
            reasoning = delta.get("reasoningContent")
            if isinstance(reasoning, dict):
                block = state.scratch.setdefault("reasoning", {}).setdefault(event.get("contentBlockIndex", 0), {})
                if "redactedContent" in reasoning:
                    block["redactedContent"] = reasoning["redactedContent"]
                else:
                    text = block.setdefault("reasoningText", {"text": ""})
                    text["text"] += reasoning.get("text") or ""
                    if reasoning.get("signature"):
                        text["signature"] = reasoning["signature"]
        elif kind == "messageStop":
            raw = event.get("stopReason") or ""
            end.reason = "stop" if raw == "tool_use" and forced else self.stop_reason(raw)
            end.complete = end.reason not in self.cut_reasons
            blocks = state.scratch.get("reasoning")
            if blocks:                                           # whole, in order: the signature is checked
                end.state = [{"reasoningContent": blocks[i]} for i in sorted(blocks)]
                end.meta["reasoning_blocks"] = len(blocks)
        elif kind == "metadata":
            end.prompt_tokens, end.completion_tokens, extra = _usage(event.get("usage") or {})
            end.meta.update(extra)
            end.meta.update(_guardrail_meta(event.get("trace")))
            state.done = True
        return None
