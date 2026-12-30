"""Anthropic Messages API (``POST /v1/messages``), ``LLM(provider="anthropic")``: a :class:`WireFormat`.

What this format says (from Anthropic's published API reference); the base class does the rest
(conversation, parameter naming, structured-output choice, stream loop):

* the system prompt is the top-level ``system``; turns alternate ``user`` / ``assistant`` (the base
  merges consecutive ones); a tool call is a ``tool_use`` block (``input`` an object) and its result a
  ``tool_result`` block of a user message;
* ``max_tokens`` is *required* by the API: a per-call ``max_tokens`` (or ``max_completion_tokens`` /
  ``max_output_tokens``) is used, else ``default_max_tokens`` (4096; ``AnthropicMessages(default_max_tokens=N)``).
  ``stop`` is ``stop_sequences``; ``temperature``, ``top_p``, ``top_k``, ``thinking`` and any other keyword
  pass through unchanged;
* stop reasons: ``end_turn``/``stop_sequence`` normal, ``tool_use`` a tool call, ``max_tokens`` /
  ``model_context_window_exceeded`` ``length``, ``refusal`` ``content_filter``, and ``pause_turn`` /
  ``server_timeout`` / ``schema_enforcement_failed`` cuts under their own name: all raise
  ``IncompleteReplyError``;
* **thinking** (``thinking=...`` per call): the ``thinking`` and ``redacted_thinking`` blocks of a reply are
  kept as ``provider_state`` and sent back unchanged, first in the assistant turn, with the tool results
  of the same tool loop (the API answers 400 without them).  The ``enabled`` form is checked before
  sending (``budget_tokens`` at least 1024 and below ``max_tokens``; no forced ``tool_choice``);
  ``adaptive`` and anything newer pass through to the API;
* **tools the provider runs** (``ToolSchema.hosted``): ``web_search``, ``web_fetch``, ``code_execution`` (the last two
  are sent with the ``anthropic-beta`` value their type needs unless the ``LLM`` already sets that header;
  ``type=`` in the options names another version).  When a reply holds ``server_tool_use`` or ``*_tool_result``
  blocks, the whole assistant turn is kept in order as one ``provider_state`` entry (``TURN_BLOCKS``) and sent back
  unchanged with the results of the client tools of the same loop; ``pause_turn`` raises ``IncompleteReplyError``
  carrying that state, so an agent can continue the turn;
* **prompt caching**: ``AnthropicMessages(cache="auto", cache_ttl="5m"|"1h")`` puts the top-level automatic
  ``cache_control`` on every request (default ``None``: nothing is added).  Cache reads and writes count in
  the usage and are in ``meta``; a prompt under the model's minimum is simply not cached (no error);
* **structured output**: native ``output_config.format`` with a sanitised copy of the schema (the reply is
  validated against the original); a schema it cannot say (a map, recursion) is a forced tool call
  instead.  The memory state of an agent (``_motif_state``, a free-form object) travels as JSON *text*
  in native mode and is turned back into an object here;
* the 529 ``overloaded_error`` is retried like a 503; usage counts include cache reads and writes.

Not here (spec §22A): images and documents (M7b-6), streaming tool calls.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional, Set

from motif_ai.core.exceptions import IncompleteReplyError, LLMError
from motif_ai.core.providers.base import (Reply, StructuredRequest, cite, current_structured, header_value,
                                          hosted_call)
from motif_ai.core.providers.files import (FileSource, MultipartBody, UploadedFile, check_id, file_call,
                                           json_object)
from motif_ai.core.providers.mcp import credential_text, mcp_server
from motif_ai.core.providers.media import MediaPart
from motif_ai.core.providers.conversation import (Conversation, TextPart, ToolResultPart,
                                                  ToolUsePart, Turn)
from motif_ai.core.providers.structured import native_schema, state_as_object, state_as_text
from motif_ai.core.providers.wireformat import StreamState, WireFormat

API_VERSION = "2023-06-01"
FORCED_TOOL = "motif_structured_output"
#: ``provider_state`` entry that holds a whole assistant turn, in order, when the provider ran a tool in it
#: (``server_tool_use`` and its ``*_tool_result``): the API wants the blocks back as they came.
TURN_BLOCKS = "motif_turn_blocks"

#: the ``anthropic-beta`` value of the Files API
FILES_BETA = "files-api-2025-04-14"

#: hosted kind -> (default ``type``, ``anthropic-beta`` value its type needs, if any)
_HOSTED = {"web_search": ("web_search_20250305", None),
           "web_fetch": ("web_fetch_20250910", "web-fetch-2025-09-10"),
           "code_execution": ("code_execution_20250522", "code-execution-2025-05-22"),
           "mcp": ("mcp_toolset", "mcp-client-2025-11-20")}


def _note_blocks(meta: Dict[str, Any], blocks: List[Dict[str, Any]]) -> None:
    """The tools the provider ran in a turn (``server_tool_use`` and its ``*_tool_result``), as ``meta["hosted_calls"]``:
    a summary of each, never what it found."""
    for block in blocks:
        kind = block.get("type")
        if kind == "server_tool_use":
            given = block.get("input") or {}
            hosted_call(meta, block.get("name") or "server_tool", "called",
                        given.get("query") or given.get("url") or "")
        elif kind == "mcp_tool_use":                            # the server and the tool, never the input
            hosted_call(meta, "mcp", "called", f"{block.get('server_name')}.{block.get('name')}")
        elif kind == "mcp_tool_listing":
            tools = block.get("tools")
            hosted_call(meta, "mcp_list_tools", "completed", block.get("mcp_server_name"),
                        len(tools) if isinstance(tools, list) else None)
        elif kind and kind.endswith("_tool_result"):
            result = block.get("content")
            failed = block.get("is_error") is True or (
                isinstance(result, dict) and (result.get("error_code") or str(result.get("type", "")).endswith("_error")))
            calls = meta.get("hosted_calls") or []
            for entry in reversed(calls):                       # the newest call of this tool still awaiting its result
                if entry["status"] == "called" and entry["kind"] == kind[:-len("_tool_result")]:
                    entry["status"] = "failed" if failed else "completed"
                    if isinstance(result, list) and entry["kind"] != "mcp":
                        entry["results"] = len(result)
                    break


def _is_server_block(kind: Optional[str]) -> bool:
    return kind in ("server_tool_use", "mcp_tool_use", "mcp_tool_listing") or bool(kind and kind.endswith("_tool_result"))

_STOP = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls",
         "max_tokens": "length", "model_context_window_exceeded": "length",
         "refusal": "content_filter"}

def _usage(usage: Mapping[str, Any]) -> "tuple[int, int, Dict[str, int]]":
    extra = {k: int(usage[k]) for k in ("cache_creation_input_tokens", "cache_read_input_tokens")
             if usage.get(k)}
    prompt = int(usage.get("input_tokens") or 0) + sum(extra.values())
    return prompt, int(usage.get("output_tokens") or 0), extra


class AnthropicMessages(WireFormat):
    name = "anthropic"
    path = "/v1/messages"
    param_map = {"stop": "stop_sequences"}
    stop_map = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls",
                "max_tokens": "length", "model_context_window_exceeded": "length",
                "refusal": "content_filter"}
    cut_reasons = ("length", "content_filter", "pause_turn", "server_timeout",
                   "schema_enforcement_failed")
    #: 529 ``overloaded_error`` is transient (Anthropic's own SDKs retry it)
    retry_statuses = (529,)

    def should_retry(self, status: int, headers: Mapping[str, str], body: Any) -> Optional[bool]:
        """Anthropic says in ``x-should-retry`` whether a repeat can help."""
        said = (header_value(headers, "x-should-retry") or "").strip().lower()
        return {"true": True, "false": False}.get(said)
    carries_state = True
    forced_with_tools = True

    def __init__(self, default_max_tokens: int = 4096, version: str = API_VERSION,
                 cache: Optional[str] = None, cache_ttl: str = "5m") -> None:
        if not isinstance(default_max_tokens, int) or default_max_tokens < 1:
            raise ValueError("default_max_tokens must be a positive integer")
        if cache not in (None, "auto"):
            raise ValueError("cache must be None or 'auto'")
        if cache_ttl not in ("5m", "1h"):
            raise ValueError("cache_ttl must be '5m' or '1h'")
        self.default_max_tokens = default_max_tokens
        self.version = version
        self.cache, self.cache_ttl = cache, cache_ttl

    def auth_headers(self, llm: Any) -> Dict[str, str]:
        hdrs = {"anthropic-version": self.version}
        if llm.api_key:
            hdrs["x-api-key"] = llm.api_key
        return hdrs

    def encode_turn(self, turn: Turn) -> Dict[str, Any]:
        blocks: List[Dict[str, Any]] = list(turn.state)             # thinking blocks come first, unchanged
        whole = any(b.get("type") == TURN_BLOCKS for b in blocks)
        if whole:        # the turn as the API sent it (a paused turn, continued, is several replies in one turn)
            blocks = [b for entry in blocks for b in (entry.get("blocks") or [] if entry.get("type") == TURN_BLOCKS else [entry])]
        for part in turn.parts:
            if whole and isinstance(part, (TextPart, ToolUsePart)):
                continue
            if isinstance(part, TextPart):
                blocks.append({"type": "text", "text": part.text})
            elif isinstance(part, ToolUsePart):
                blocks.append({"type": "tool_use", "id": part.id, "name": part.name, "input": part.input})
            elif isinstance(part, ToolResultPart):
                blocks.append({"type": "tool_result", "tool_use_id": part.id, "content": part.content})
            elif isinstance(part, MediaPart):
                block = self.encode_media(part, turn.role)
                if block is not None:
                    blocks.append(block)
        return {"role": turn.role, "content": blocks}

    # -- media: image and document blocks (no audio or video); a model's own media is not sent back ---------

    def _source(self, part: Any) -> Dict[str, Any]:
        if part.file_id:
            return {"type": "file", "file_id": part.file_id}       # needs the Files API beta header (see prepare)
        if part.url:
            return {"type": "url", "url": part.url}
        return {"type": "base64", "media_type": part.mime_type, "data": part.b64()}

    def encode_image(self, part: Any, role: str) -> Optional[Dict[str, Any]]:
        return {"type": "image", "source": self._source(part)} if role == "user" else None

    def encode_document(self, part: Any, role: str) -> Optional[Dict[str, Any]]:
        if role != "user":
            return None
        if part.data is not None and (part.mime_type or "").startswith("text/"):
            source = {"type": "text", "media_type": "text/plain", "data": part.data.decode("utf-8", "replace")}
        else:
            source = self._source(part)
        block: Dict[str, Any] = {"type": "document", "source": source}
        if part.name:
            block["title"] = part.name
        return block

    def encode_tool(self, tool: Any) -> Dict[str, Any]:
        return {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}

    hosted_kinds = tuple(_HOSTED)

    def hosted_wire(self, tool: Any) -> Dict[str, Any]:
        if tool.hosted_kind == "mcp":
            return self._mcp_toolset(tool.options)
        options = dict(tool.options)
        return {"type": options.pop("type", _HOSTED[tool.hosted_kind][0]), "name": tool.hosted_kind, **options}

    def _mcp_toolset(self, options: Mapping[str, Any]) -> Dict[str, Any]:
        """The ``mcp_toolset`` of a hosted ``mcp`` tool; its server definition rides in ``_mcp_server`` until
        :meth:`prepare` moves it to the request's ``mcp_servers`` (the connector API wants it there)."""
        server, credential = mcp_server(options)
        label = server["label"]
        if server["connector_id"]:
            raise LLMError(f"mcp tool {label!r}: Anthropic has no connector ids; give a server_url")
        if server["require_approval"] != "never":
            raise LLMError(f"mcp tool {label!r}: Anthropic runs the tools of an MCP server without asking, so "
                           "require_approval must be 'never' (an acknowledgement; narrow it with allowed_tools) "
                           "or the model gets a tool of your own instead")
        entry: Dict[str, Any] = {"type": "mcp_toolset", "mcp_server_name": label, **server["options"]}
        if options.get("allowed_tools") is not None:
            names = server["allowed_tools"]
            if names is None or "default_config" in entry or "configs" in entry:
                raise LLMError(f"mcp tool {label!r}: allowed_tools is a list of tool names here (and not with "
                               "default_config or configs)")
            entry["default_config"] = {"enabled": False}
            entry["configs"] = {name: {"enabled": True} for name in names}
        definition: Dict[str, Any] = {"type": "url", "url": server["url"], "name": label}
        if credential is not None:
            definition["authorization_token"] = credential_text(credential, label)
        entry["_mcp_server"] = definition
        return entry

    def prepare(self, llm: Any, url: str, payload: Dict[str, Any], headers: Dict[str, str]):
        """Add the ``anthropic-beta`` value the hosted tools of the request need (unless one is set), and move the
        server definitions of ``mcp`` tools to ``mcp_servers``."""
        tools = payload.get("tools") or ()
        if any(isinstance(t, dict) and "_mcp_server" in t for t in tools):
            servers = [t["_mcp_server"] for t in tools if isinstance(t, dict) and "_mcp_server" in t]
            names = [d["name"] for d in servers]
            if len(set(names)) != len(names):
                raise LLMError("two mcp tools of one request have the same server_label; each needs its own")
            payload = dict(payload, mcp_servers=servers, tools=[
                {k: v for k, v in t.items() if k != "_mcp_server"} if isinstance(t, dict) else t for t in tools])
        betas = [beta for kind, (_t, beta) in _HOSTED.items() if beta and any(
            str(t.get("type") or "").startswith(kind + "_") for t in payload.get("tools") or ()
            if isinstance(t, dict))]
        if any(isinstance(b, dict) and isinstance(b.get("source"), dict) and b["source"].get("type") == "file"
               for m in payload.get("messages") or () if isinstance(m, dict) and isinstance(m.get("content"), list)
               for b in m["content"]):
            betas.append(FILES_BETA)
        if betas and not any(k.lower() == "anthropic-beta" for k in headers):
            headers = dict(headers, **{"anthropic-beta": ",".join(betas)})
        return super().prepare(llm, url, payload, headers)

    # -- Files API (a beta: its own header, sent with the upload and with any message that names a file) --------

    def upload_file(self, llm: Any, source: FileSource, purpose: Optional[str] = None) -> UploadedFile:
        if purpose:
            raise LLMError("purpose= is an OpenAI Files API field; Anthropic has none")
        resp = file_call(llm, "POST", f"{llm.endpoint}/v1/files", headers={"anthropic-beta": FILES_BETA},
                         body=lambda: MultipartBody(source, "file"))
        answer = json_object(resp)
        return UploadedFile(file_id=check_id(answer.get("id"), "Anthropic"), mime_type=source.mime_type,
                            name=source.name, size=source.size)

    def delete_file(self, llm: Any, file_ref: str) -> None:
        file_call(llm, "DELETE", f"{llm.endpoint}/v1/files/{check_id(file_ref, 'Anthropic')}",
                  headers={"anthropic-beta": FILES_BETA})

    def request_id(self, headers: Mapping[str, str]) -> Optional[str]:
        value = header_value(headers, "request-id") if headers else None
        return value if isinstance(value, str) and value else None

    def assemble(self, llm: Any, conversation: Conversation, tools: Optional[List[Dict[str, Any]]],
                 params: Dict[str, Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"model": llm.model,
                                   "messages": [self.encode_turn(t) for t in conversation.turns]}
        if conversation.system:
            payload["system"] = conversation.system
        payload.update(params)
        if isinstance(payload.get("stop_sequences"), str):
            payload["stop_sequences"] = [payload["stop_sequences"]]
        if tools:
            payload["tools"] = tools
        if self.cache == "auto":
            payload.setdefault("cache_control", {"type": "ephemeral", **(
                {"ttl": self.cache_ttl} if self.cache_ttl != "5m" else {})})
        return payload

    def check_request(self, payload: Dict[str, Any]) -> None:
        thinking = payload.get("thinking")
        if not isinstance(thinking, dict) or thinking.get("type") != "enabled":
            return                                   # adaptive and newer forms: the API decides
        budget = thinking.get("budget_tokens")
        if isinstance(budget, int):
            if budget < 1024:
                raise LLMError(f"thinking budget_tokens is {budget}; Anthropic needs at least 1024")
            if budget >= payload.get("max_tokens", 0):
                raise LLMError(f"thinking budget_tokens ({budget}) must be below max_tokens "
                               f"({payload.get('max_tokens')}); raise max_tokens")
        choice = payload.get("tool_choice")
        if isinstance(choice, dict) and choice.get("type") in ("any", "tool"):
            raise LLMError("a forced tool_choice cannot be combined with thinking enabled (the API "
                           "refuses it); use tool_choice auto, or turn thinking off for this call")

    def native_structured(self, payload: Dict[str, Any], want: StructuredRequest) -> bool:
        sent = native_schema(state_as_text(want.schema))
        if sent is None:
            return False
        config = dict(payload.get("output_config") or {})
        config.setdefault("format", {"type": "json_schema", "schema": sent})
        payload["output_config"] = config
        return True

    def force_tool(self, payload: Dict[str, Any], name: str, description: str,
                   schema: Dict[str, Any]) -> None:
        own = list(payload.get("tools") or [])
        payload["tools"] = own + [{"name": FORCED_TOOL, "description": description, "input_schema": schema}]
        # alone: that tool must be called; next to the request's own tools: the model must call one of them
        # (its own, while it works, then this one with the answer)
        payload.setdefault("tool_choice", {"type": "any"} if own else {"type": "tool", "name": FORCED_TOOL})

    def decode(self, llm: Any, body: Dict[str, Any], headers: Mapping[str, str]) -> Reply:
        from motif_ai.core.llm import ToolCallRequest
        if body.get("type") == "error" or body.get("error"):
            error = body.get("error") or {}
            raise LLMError(f"the server reported an error: {error.get('message') or error or body}",
                           endpoint=llm.endpoint, model=llm.model)
        want = current_structured()
        text: List[str] = []
        calls: List[Any] = []
        state: List[Any] = []
        other: Dict[str, int] = {}
        forced: Optional[Dict[str, Any]] = None
        sources: Dict[str, Any] = {}
        searched, errors = 0, []
        carried: List[Dict[str, Any]] = []              # the blocks, in order, when the provider ran a tool
        for block in body.get("content") or []:
            kind = block.get("type")
            if not (kind == "tool_use" and block.get("name") == FORCED_TOOL):
                carried.append(block)
            if kind == "text":
                text.append(block.get("text") or "")
                for note in block.get("citations") or ():
                    cite(sources, note.get("url"), note.get("title"), note.get("cited_text"))
            elif _is_server_block(kind):
                searched += kind in ("server_tool_use", "mcp_tool_use")   # the provider ran a tool: nothing for us to call
                result = block.get("content")
                if isinstance(result, dict) and (result.get("error_code") or result.get("type", "").endswith("_error")):
                    errors.append(result.get("error_code") or result["type"])
            elif kind == "tool_use":
                if block.get("name") == FORCED_TOOL and want is not None:
                    forced = block.get("input") or {}
                else:
                    calls.append(ToolCallRequest(tool_call_id=block["id"], tool_name=block["name"],
                                                 arguments=block.get("input") or {}))
            elif kind in ("thinking", "redacted_thinking"):
                state.append(block)                         # whole, in order: the API checks the signature
            else:
                other[kind or "unknown"] = other.get(kind or "unknown", 0) + 1
        raw = body.get("stop_reason") or ""
        reason = self.stop_reason(raw)
        joined = "".join(text)
        if forced is not None:
            joined = json.dumps(forced)
            reason = "stop" if raw == "tool_use" and not calls else reason
        elif want is not None and want.with_state and joined:
            joined = state_as_object(joined)
        if searched or raw == "pause_turn":             # a turn with a provider-run tool goes back whole
            state = [{"type": TURN_BLOCKS, "blocks": carried}]
        prompt, completion, cache = _usage(body.get("usage") or {})
        meta: Dict[str, Any] = {"provider": self.name, "model": body.get("model") or llm.model,
                                "stop_reason": raw}
        if body.get("id"):
            meta["id"] = body["id"]
        request_id = self.request_id(headers)
        if request_id:
            meta["request_id"] = request_id
        meta.update(cache)
        meta.update(sources)
        if searched:
            meta["hosted_tool_uses"] = searched
            _note_blocks(meta, carried)
        if errors:
            meta["hosted_tool_errors"] = errors
        if state and not searched:
            meta["thinking_blocks"] = len(state)
        if other:
            meta["ignored_blocks"] = other
        return Reply(text=joined, tool_calls=calls, finish_reason=reason, prompt_tokens=prompt,
                     completion_tokens=completion, meta=meta, state=state)

    def decode_event(self, llm: Any, event: Dict[str, Any], state: StreamState) -> Optional[str]:
        end = state.end
        forced_blocks: Set[int] = state.scratch.setdefault("forced", set())
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message") or {}
            end.prompt_tokens = _usage(message.get("usage") or {})[0]
            if message.get("model"):
                end.meta["model"] = message["model"]
            if message.get("id"):
                end.meta["id"] = message["id"]
        elif kind == "content_block_start":
            block = event.get("content_block") or {}
            held = state.scratch.setdefault("blocks", {})
            if not (block.get("type") == "tool_use" and block.get("name") == FORCED_TOOL):
                held[event.get("index", -1)] = block = dict(block)        # kept whole, in order (see TURN_BLOCKS)
            if _is_server_block(block.get("type")):
                state.scratch["server"] = state.scratch.get("server", 0) + (
                    block.get("type") in ("server_tool_use", "mcp_tool_use"))
            if block.get("type") == "tool_use":
                if block.get("name") == FORCED_TOOL:
                    forced_blocks.add(event.get("index", -1))
                else:
                    state.tools.start(event.get("index"), block.get("id") or "", block.get("name") or "")
            elif block.get("type") in ("thinking", "redacted_thinking"):
                state.scratch.setdefault("thinking", {})[event.get("index", -1)] = block
        elif kind == "content_block_delta":
            delta = event.get("delta") or {}
            held = state.scratch.get("blocks", {}).get(event.get("index", -1))
            if delta.get("type") == "text_delta" and delta.get("text"):
                if held is not None:
                    held["text"] = (held.get("text") or "") + delta["text"]
                return delta["text"]
            if delta.get("type") == "input_json_delta" and delta.get("partial_json"):
                if event.get("index") in forced_blocks:
                    return delta["partial_json"]            # the forced tool's input is the object
                if held is not None:
                    state.scratch.setdefault("json", {}).setdefault(event.get("index"), []).append(delta["partial_json"])
                state.tools.add(event.get("index"), delta["partial_json"])
            elif delta.get("type") == "citations_delta":
                note = delta.get("citation") or {}
                if held is not None:
                    held.setdefault("citations", []).append(note)
                cite(end.meta, note.get("url"), note.get("title"), note.get("cited_text"))
            elif delta.get("type") in ("thinking_delta", "signature_delta"):
                block = state.scratch.get("thinking", {}).get(event.get("index", -1))
                if block is not None:
                    field = "thinking" if delta["type"] == "thinking_delta" else "signature"
                    block[field] = block.get(field, "") + (delta.get(field) or "")
        elif kind == "content_block_stop":
            pieces = state.scratch.get("json", {}).pop(event.get("index"), None)
            held = state.scratch.get("blocks", {}).get(event.get("index", -1))
            if pieces and held is not None:                  # the arguments, put together
                try:
                    held["input"] = json.loads("".join(pieces))
                except ValueError:
                    held["input"] = {}
        elif kind == "message_delta":
            raw = (event.get("delta") or {}).get("stop_reason")
            if raw == "pause_turn":
                state.scratch["server"] = state.scratch.get("server", 0)       # the turn goes back whole
                state.scratch["paused"] = True
            if raw:
                end.reason = "stop" if raw == "tool_use" and forced_blocks and not len(state.tools) else self.stop_reason(raw)
            usage = event.get("usage") or {}
            if usage.get("output_tokens") is not None:
                end.completion_tokens = int(usage["output_tokens"])        # cumulative
            if usage.get("input_tokens"):
                end.prompt_tokens = _usage(usage)[0]
        elif kind == "message_stop":
            end.complete = bool(end.reason) and end.reason not in self.cut_reasons
            blocks = state.scratch.get("thinking")
            if state.scratch.get("server") or state.scratch.get("paused"):   # a provider-run tool: back whole
                held = state.scratch.get("blocks", {})
                end.state = [{"type": TURN_BLOCKS, "blocks": [held[i] for i in sorted(held)]}]
                if state.scratch.get("server"):
                    end.meta["hosted_tool_uses"] = state.scratch["server"]
                    _note_blocks(end.meta, [held[i] for i in sorted(held)])
            elif blocks:                                 # whole, in order: the API checks the signature
                end.state = [blocks[i] for i in sorted(blocks)]
                end.meta["thinking_blocks"] = len(blocks)
            state.done = True
        elif kind == "error":
            raise IncompleteReplyError(
                f"The server reported an error mid-stream: {event.get('error') or event}",
                endpoint=llm.endpoint, model=llm.model)
        return None
