"""Anthropic Messages API (``POST /v1/messages``), ``LLM(provider="anthropic")``.

What this adapter takes care of (written from Anthropic's published API reference):

* the system prompt is the top-level ``system``; all system messages are joined in order;
* a conversation must alternate ``user`` / ``assistant``: consecutive messages of one role are
  merged into one message with several content blocks; it must begin with a user turn (an
  assistant first message is an ``LLMError``, never silently reordered);
* a tool call is a ``tool_use`` block (``input`` is an object, not a JSON string) and its result a
  ``tool_result`` block of a user message; parallel results share one user message;
* ``max_tokens`` is *required* by the API.  A per-call ``max_tokens`` (or ``max_completion_tokens`` /
  ``max_output_tokens``) is used; without one the provider's ``default_max_tokens`` is sent (4096;
  ``LLM(provider=AnthropicMessages(default_max_tokens=N))`` changes it).  The value sent is part of
  the recorded request.  ``stop`` becomes ``stop_sequences``; ``temperature``, ``top_p``, ``top_k``,
  ``thinking`` and every other keyword go through unchanged (an unsupported one is the API's error);
* stop reasons: ``end_turn`` / ``stop_sequence`` are a normal stop, ``tool_use`` a tool call,
  ``max_tokens`` / ``model_context_window_exceeded`` a cut (``length``), ``refusal`` a
  ``content_filter`` cut, and ``pause_turn`` / ``server_timeout`` / ``schema_enforcement_failed`` a
  cut under their own name: every one of them raises ``IncompleteReplyError``;
* structured output uses the native ``output_config.format`` (JSON Schema, no beta header).  The
  native mode accepts a subset of JSON Schema (``additionalProperties: false`` on every object, no
  numeric bounds, no ``oneOf``, no recursion), so the schema sent is a *sanitised copy*; the reply is
  always validated against the original here.  A schema that cannot be expressed (a map type such as
  ``dict[str, int]``, recursion) is sent as a forced tool call instead (``tool_choice``), which takes
  any schema; that needs a request without tools of its own, otherwise ``LLMError``;
* the 529 ``overloaded_error`` is retried like a 503; usage counts include cache reads and writes.

Not in this version (spec §22A, M7b-2b): signed thinking blocks sent back in tool loops, prompt-cache
control beyond passing ``cache_control`` through; images and documents (M7b-6).
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, Generator, Iterable, List, Mapping, Optional, Set, Union

from motif_ai.core.exceptions import IncompleteReplyError, LLMError
from motif_ai.core.providers.base import Provider, Reply, StreamEnd, current_structured, sse_events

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


def _blocks(content: Any) -> List[Dict[str, Any]]:
    if isinstance(content, list):
        return list(content)                    # already blocks
    if content is None or content == "":
        return []
    return [{"type": "text", "text": content if isinstance(content, str) else json.dumps(content)}]


def convert_messages(messages: List[Dict[str, Any]]) -> "tuple[str, List[Dict[str, Any]]]":
    """``(system, messages)`` in Anthropic's shape from the SDK's canonical wire messages."""
    system: List[str] = []
    out: List[Dict[str, Any]] = []

    def add(role: str, blocks: List[Dict[str, Any]]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role == "system":
            if content:
                system.append(content if isinstance(content, str) else json.dumps(content))
        elif role == "tool":
            add("user", [{"type": "tool_result", "tool_use_id": m.get("tool_call_id", ""),
                          "content": content if isinstance(content, str) else json.dumps(content)}])
        elif role == "assistant":
            blocks = _blocks(content)
            for call in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"],
                               "input": json.loads(call["function"]["arguments"] or "{}")})
            add("assistant", blocks)
        else:
            add("user", _blocks(content))
    if not out:
        raise LLMError("Anthropic needs at least one user message; the conversation has none")
    if out[0]["role"] != "user":
        raise LLMError("an Anthropic conversation must begin with a user message; it begins with "
                       f"{out[0]['role']!r}")
    return "\n\n".join(system), out


def _usage(usage: Mapping[str, Any]) -> "tuple[int, int, Dict[str, int]]":
    extra = {k: int(usage[k]) for k in ("cache_creation_input_tokens", "cache_read_input_tokens")
             if usage.get(k)}
    prompt = int(usage.get("input_tokens") or 0) + sum(extra.values())
    return prompt, int(usage.get("output_tokens") or 0), extra


class AnthropicMessages(Provider):
    name = "anthropic"
    cut_reasons = ("length", "content_filter", "pause_turn", "server_timeout",
                   "schema_enforcement_failed")
    #: 529 ``overloaded_error`` is transient (Anthropic's own SDKs retry it)
    retry_statuses = (529,)

    def __init__(self, default_max_tokens: int = 4096, version: str = API_VERSION) -> None:
        if not isinstance(default_max_tokens, int) or default_max_tokens < 1:
            raise ValueError("default_max_tokens must be a positive integer")
        self.default_max_tokens = default_max_tokens
        self.version = version

    def url(self, llm: Any) -> str:
        return f"{llm.endpoint}/v1/messages"

    def headers(self, llm: Any) -> Dict[str, str]:
        hdrs = {"Content-Type": "application/json", "anthropic-version": self.version}
        if llm.api_key:
            hdrs["x-api-key"] = llm.api_key
        hdrs.update(llm._extra_headers)                    # may override anthropic-version
        return hdrs

    def build_request(self, llm: Any, messages: List[Dict[str, Any]], tools: Optional[list],
                      kwargs: Dict[str, Any], stream: bool = False) -> Dict[str, Any]:
        system, turns = convert_messages(messages)
        extra = {k: v for k, v in kwargs.items() if not k.startswith("_")}
        limit = None
        for name in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            if name in extra:
                value = extra.pop(name)
                limit = value if limit is None else limit
        if "stop" in extra:
            stop = extra.pop("stop")
            extra.setdefault("stop_sequences", [stop] if isinstance(stop, str) else list(stop))
        payload: Dict[str, Any] = {"model": llm.model, "messages": turns,
                                   "max_tokens": limit if limit is not None else self.default_max_tokens}
        if system:
            payload["system"] = system
        payload.update(extra)
        if tools:
            payload["tools"] = [{"name": t.name, "description": t.description,
                                 "input_schema": t.input_schema} for t in tools]
        want = current_structured()
        if want is not None:
            sent = native_schema(want.schema)
            if sent is not None:
                config = dict(payload.get("output_config") or {})
                config.setdefault("format", {"type": "json_schema", "schema": sent})
                payload["output_config"] = config
            elif tools:
                raise LLMError("this schema (a map or a recursive type) cannot be sent to Anthropic's "
                               "native structured output, and the fallback (a forced tool call) cannot "
                               "be combined with the request's own tools; simplify the schema or "
                               "drop the tools for this call")
            else:
                payload["tools"] = [{"name": FORCED_TOOL, "description": "Reply with this object.",
                                     "input_schema": want.schema}]
                payload.setdefault("tool_choice", {"type": "tool", "name": FORCED_TOOL})
        if stream:
            payload["stream"] = True
        return payload

    def parse_reply(self, llm: Any, body: Dict[str, Any], headers: Mapping[str, str]) -> Reply:
        from motif_ai.core.llm import ToolCallRequest
        if body.get("type") == "error" or body.get("error"):
            error = body.get("error") or {}
            raise LLMError(f"the server reported an error: {error.get('message') or error or body}",
                           endpoint=llm.endpoint, model=llm.model)
        text: List[str] = []
        calls: List[Any] = []
        thinking = 0
        other: Dict[str, int] = {}
        forced: Optional[Dict[str, Any]] = None
        for block in body.get("content") or []:
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text") or "")
            elif kind == "tool_use":
                if block.get("name") == FORCED_TOOL and current_structured() is not None:
                    forced = block.get("input") or {}
                else:
                    calls.append(ToolCallRequest(tool_call_id=block["id"], tool_name=block["name"],
                                                 arguments=block.get("input") or {}))
            elif kind in ("thinking", "redacted_thinking"):
                thinking += 1
            else:
                other[kind or "unknown"] = other.get(kind or "unknown", 0) + 1
        raw = body.get("stop_reason") or ""
        reason = _STOP.get(raw, raw)
        if forced is not None:
            text = [json.dumps(forced)]
            reason = "stop" if raw == "tool_use" else reason
        prompt, completion, cache = _usage(body.get("usage") or {})
        meta: Dict[str, Any] = {"provider": self.name, "model": body.get("model") or llm.model,
                                "stop_reason": raw}
        if body.get("id"):
            meta["id"] = body["id"]
        request_id = headers.get("request-id") if headers else None
        if isinstance(request_id, str) and request_id:
            meta["request_id"] = request_id
        meta.update(cache)
        if thinking:
            meta["thinking_blocks"] = thinking
        if other:
            meta["ignored_blocks"] = other
        return Reply(text="".join(text), tool_calls=calls, finish_reason=reason,
                     prompt_tokens=prompt, completion_tokens=completion, meta=meta)

    def parse_stream(self, llm: Any, lines: Iterable[Union[str, bytes]]
                     ) -> Generator[str, None, StreamEnd]:
        end = StreamEnd()
        forced_blocks: Set[int] = set()
        for event in sse_events(lines):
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
                    yield delta["text"]
                elif (delta.get("type") == "input_json_delta" and event.get("index") in forced_blocks
                      and delta.get("partial_json")):
                    yield delta["partial_json"]             # the forced tool's input is the object
            elif kind == "message_delta":
                raw = (event.get("delta") or {}).get("stop_reason")
                if raw:
                    end.reason = _STOP.get(raw, raw)
                    if raw == "tool_use" and forced_blocks:
                        end.reason = "stop"
                usage = event.get("usage") or {}
                if usage.get("output_tokens") is not None:
                    end.completion_tokens = int(usage["output_tokens"])    # cumulative
                if usage.get("input_tokens"):
                    end.prompt_tokens = _usage(usage)[0]
            elif kind == "message_stop":
                end.complete = bool(end.reason) and end.reason not in self.cut_reasons
                return end
            elif kind == "error":
                raise IncompleteReplyError(
                    f"The server reported an error mid-stream: {event.get('error') or event}",
                    endpoint=llm.endpoint, model=llm.model)
        return end
