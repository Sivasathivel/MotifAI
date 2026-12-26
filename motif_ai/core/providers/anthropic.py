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

import copy
import json
from typing import Any, Dict, List, Mapping, Optional, Set

from motif_ai.core.exceptions import IncompleteReplyError, LLMError
from motif_ai.core.providers.base import STATE_KEY, Reply, StructuredRequest, current_structured
from motif_ai.core.providers.conversation import (Conversation, TextPart, ToolResultPart,
                                                  ToolUsePart, Turn)
from motif_ai.core.providers.wireformat import StreamState, WireFormat

API_VERSION = "2023-06-01"
FORCED_TOOL = "motif_structured_output"

_STOP = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls",
         "max_tokens": "length", "model_context_window_exceeded": "length",
         "refusal": "content_filter"}

# keywords the native structured mode rejects; validation here is authoritative, so dropping them
# from the copy that is sent loses nothing
_DROP = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "not",
         "nullable", "$schema", "examples", "uniqueItems", "maxItems", "contains"}


class _Inexpressible(Exception):
    """The schema cannot be sent to the native structured mode."""


def native_schema(schema: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """A copy of ``schema`` that the native structured mode accepts, or ``None`` when it cannot be
    expressed there (open objects such as maps, recursive references)."""
    root = copy.deepcopy(dict(schema))
    defs = {**(root.get("$defs") or {}), **(root.get("definitions") or {})}
    if _has_cycle(defs):
        return None

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        out = {k: walk(v) for k, v in node.items()
               if k not in _DROP and not (k == "minItems" and v not in (0, 1))}
        if "oneOf" in out:
            out["anyOf"] = out.get("anyOf", []) + out.pop("oneOf")
        is_object = out.get("type") == "object" or "properties" in out
        if is_object:
            extra = out.get("additionalProperties", None)
            if extra not in (None, False):
                raise _Inexpressible                       # a map: cannot be said with ``false``
            if extra is None and not out.get("properties"):
                raise _Inexpressible                       # a free-form object
            out["additionalProperties"] = False
        return out
    try:
        return walk(root)
    except _Inexpressible:
        return None


def _has_cycle(defs: Mapping[str, Any]) -> bool:
    def refs(node: Any) -> Set[str]:
        found: Set[str] = set()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                found.add(ref.rsplit("/", 1)[-1])
            for value in node.values():
                found |= refs(value)
        elif isinstance(node, list):
            for value in node:
                found |= refs(value)
        return found
    graph = {name: refs(body) for name, body in defs.items()}
    state: Dict[str, int] = {}

    def visit(name: str) -> bool:
        if state.get(name) == 1:
            return True
        if state.get(name) == 2 or name not in graph:
            return False
        state[name] = 1
        if any(visit(n) for n in graph[name]):
            return True
        state[name] = 2
        return False
    return any(visit(n) for n in graph)


def _usage(usage: Mapping[str, Any]) -> "tuple[int, int, Dict[str, int]]":
    extra = {k: int(usage[k]) for k in ("cache_creation_input_tokens", "cache_read_input_tokens")
             if usage.get(k)}
    prompt = int(usage.get("input_tokens") or 0) + sum(extra.values())
    return prompt, int(usage.get("output_tokens") or 0), extra


def _state_as_text(schema: Mapping[str, Any]) -> Dict[str, Any]:
    """The schema with the memory-state property (a free-form object, which the native mode cannot say)
    asked for as JSON text."""
    out = copy.deepcopy(dict(schema))
    props = out.get("properties")
    if isinstance(props, dict) and STATE_KEY in props:
        props[STATE_KEY] = {"type": "string", "description":
                            "the agent's state object, written as JSON text"}
    return out


def _state_as_object(text: str) -> str:
    """The reply text with a ``_motif_state`` that arrived as JSON text turned back into an object."""
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and isinstance(obj.get(STATE_KEY), str):
            obj[STATE_KEY] = json.loads(obj[STATE_KEY])
            return json.dumps(obj)
    except ValueError:
        pass
    return text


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
    carries_state = True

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
        for part in turn.parts:
            if isinstance(part, TextPart):
                blocks.append({"type": "text", "text": part.text})
            elif isinstance(part, ToolUsePart):
                blocks.append({"type": "tool_use", "id": part.id, "name": part.name, "input": part.input})
            elif isinstance(part, ToolResultPart):
                blocks.append({"type": "tool_result", "tool_use_id": part.id, "content": part.content})
        return {"role": turn.role, "content": blocks}

    def encode_tool(self, tool: Any) -> Dict[str, Any]:
        return {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}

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
        sent = native_schema(_state_as_text(want.schema))
        if sent is None:
            return False
        config = dict(payload.get("output_config") or {})
        config.setdefault("format", {"type": "json_schema", "schema": sent})
        payload["output_config"] = config
        return True

    def force_tool(self, payload: Dict[str, Any], name: str, description: str,
                   schema: Dict[str, Any]) -> None:
        payload["tools"] = [{"name": FORCED_TOOL, "description": description, "input_schema": schema}]
        payload.setdefault("tool_choice", {"type": "tool", "name": FORCED_TOOL})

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
        for block in body.get("content") or []:
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text") or "")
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
            reason = "stop" if raw == "tool_use" else reason
        elif want is not None and want.with_state and joined:
            joined = _state_as_object(joined)
        prompt, completion, cache = _usage(body.get("usage") or {})
        meta: Dict[str, Any] = {"provider": self.name, "model": body.get("model") or llm.model,
                                "stop_reason": raw}
        if body.get("id"):
            meta["id"] = body["id"]
        request_id = headers.get("request-id") if headers else None
        if isinstance(request_id, str) and request_id:
            meta["request_id"] = request_id
        meta.update(cache)
        if state:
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
        elif kind == "content_block_start":
            block = event.get("content_block") or {}
            if block.get("type") == "tool_use" and block.get("name") == FORCED_TOOL:
                forced_blocks.add(event.get("index", -1))
        elif kind == "content_block_delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                return delta["text"]
            if (delta.get("type") == "input_json_delta" and event.get("index") in forced_blocks
                    and delta.get("partial_json")):
                return delta["partial_json"]                # the forced tool's input is the object
        elif kind == "message_delta":
            raw = (event.get("delta") or {}).get("stop_reason")
            if raw:
                end.reason = "stop" if raw == "tool_use" and forced_blocks else self.stop_reason(raw)
            usage = event.get("usage") or {}
            if usage.get("output_tokens") is not None:
                end.completion_tokens = int(usage["output_tokens"])        # cumulative
            if usage.get("input_tokens"):
                end.prompt_tokens = _usage(usage)[0]
        elif kind == "message_stop":
            end.complete = bool(end.reason) and end.reason not in self.cut_reasons
            state.done = True
        elif kind == "error":
            raise IncompleteReplyError(
                f"The server reported an error mid-stream: {event.get('error') or event}",
                endpoint=llm.endpoint, model=llm.model)
        return None
