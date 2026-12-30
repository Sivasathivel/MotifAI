"""OpenAI Responses API (``POST /v1/responses``), ``LLM(provider="openai-responses")``.

Differences from Chat Completions that this adapter takes care of:

* the conversation goes in ``input`` (tool calls and their results are items of their own);
* tools are declared flat, ``max_tokens`` is ``max_output_tokens``;
* structured output is ``text.format``;
* a reasoning model's ``reasoning`` items (encrypted when ``store`` is false, which the API does by default)
  are kept as ``provider_state`` and sent back, in order, ahead of the assistant's call items and the
  tool outputs of the same tool loop, so the model can continue its reasoning after a tool call;
* a picture is made by the hosted ``image_generation`` tool (``HostedTool``, kind ``image_generation``): it
  comes back on ``parts``, and a stream gives the finished picture as one ``MediaDelta`` (partial pictures
  the API streams while it draws are skipped);
* a remote MCP server the provider calls for the model is the hosted ``mcp`` tool (see ``providers/mcp.py``);
* ``store`` is sent as ``false`` unless the caller says otherwise: the SDK keeps the conversation
  itself, so the provider is not asked to keep a copy.

Written from the public API reference; the contract tests use fixtures in that shape and the live
check is recorded in the spec (T-PRV-01).
"""
from __future__ import annotations

import json
from typing import Any, Dict, Generator, Iterable, List, Mapping, Optional, Union

from motif_ai.core.exceptions import IncompleteReplyError, LLMError
from motif_ai.core.providers.base import (MediaBuilder, Provider, Reply, StreamEnd, ToolCallBuilder, cite,
                                          current_structured, hosted_call, sse_events)
from motif_ai.core.providers.files import OpenAIFiles
from motif_ai.core.providers.mcp import APPROVAL_ID, APPROVED, approval_call, mcp_wire
from motif_ai.core.providers.media import ImagePart, decode_media
from motif_ai.core.providers.openai_chat import _cached, _meta
from motif_ai.core.providers.structured import state_as_object, strict_form

_REASON = {"max_output_tokens": "length", "content_filter": "content_filter"}


def _items(messages: List[Dict[str, Any]], carry: bool = False) -> List[Dict[str, Any]]:
    """The ``input`` items.  An earlier turn's reasoning (``provider_state`` of a message that asked for no tool) is
    sent only when ``carry`` (``reasoning.context="all_turns"``); inside a tool loop it always is."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role == "tool":
            call_id = m.get("tool_call_id", "")
            if call_id.startswith(APPROVAL_ID):               # the answer to a request to approve: only APPROVED approves
                answer = {"type": "mcp_approval_response", "approval_request_id": call_id[len(APPROVAL_ID):],
                          "approve": content == APPROVED}
                if content != APPROVED and isinstance(content, str) and content:
                    answer["reason"] = content[:500]
                out.append(answer)
                continue
            out.append({"type": "function_call_output", "call_id": call_id,
                        "output": content if isinstance(content, str) else json.dumps(content)})
            continue
        if carry and m.get("steps"):                         # the turn's own tool steps, whole and in order
            out.extend(_items(m["steps"], True))
        if m.get("tool_calls") or carry:
            out.extend(m.get("provider_state") or [])       # reasoning items first, unchanged
        if content:
            out.append({"role": role, "content": content})
        for call in m.get("tool_calls") or []:
            if call["id"].startswith(APPROVAL_ID):
                label, _, tool = call["function"]["name"][4:].partition(".")
                out.append({"type": "mcp_approval_request", "id": call["id"][len(APPROVAL_ID):],
                            "server_label": label, "name": tool, "arguments": call["function"]["arguments"]})
                continue
            out.append({"type": "function_call", "call_id": call["id"],
                        "name": call["function"]["name"], "arguments": call["function"]["arguments"]})
    return out


def _after_anchor(messages: List[Dict[str, Any]]) -> Any:
    """The messages after the newest reply the server stored (its id), and that id; the whole list and ``None``
    when there is none."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "assistant" and messages[i].get("anchor"):
            return [m for m in messages[:i] if m.get("role") == "system"] + messages[i + 1:], messages[i]["anchor"]
    return messages, None


def _note_hosted(meta: Dict[str, Any], item: Dict[str, Any], llm: Any) -> None:
    """What a tool the provider ran did, as ``meta["hosted_calls"]`` (a summary: never code, output or contents)."""
    kind = item.get("type")
    status = item.get("status") or ("failed" if item.get("error") else "completed")
    if kind == "web_search_call":
        action = item.get("action") or {}
        hosted_call(meta, "web_search", status, action.get("query") or action.get("url") or action.get("type"))
    elif kind == "file_search_call":
        results = item.get("results")
        hosted_call(meta, "file_search", status, ", ".join(str(q) for q in item.get("queries") or ()),
                    len(results) if isinstance(results, list) else None)
    elif kind == "code_interpreter_call":
        code = item.get("code")
        hosted_call(meta, "code_interpreter", status, f"{len(code)} characters of code" if isinstance(code, str) else "")
    elif kind == "mcp_call":
        hosted_call(meta, "mcp", status, f"{item.get('server_label')}.{item.get('name')}")
    elif kind == "mcp_list_tools":
        tools = item.get("tools")
        hosted_call(meta, "mcp_list_tools", status, item.get("server_label"), len(tools) if isinstance(tools, list) else None)


_HOSTED_ITEMS = ("web_search_call", "file_search_call", "code_interpreter_call", "mcp_call", "mcp_list_tools",
                 "mcp_approval_request")


def _text_block(role: str, text: str) -> Dict[str, Any]:
    return {"type": "output_text" if role == "assistant" else "input_text", "text": text}


class OpenAIResponses(OpenAIFiles, Provider):
    name = "openai-responses"
    carries_state = True
    #: stream event types that carry a server-side failure
    error_events = ("response.failed", "error")

    # -- media: input_image and input_file items; a model's own media is not sent back ---------------------

    def encode_image(self, part: Any, role: str) -> Optional[Dict[str, Any]]:
        if role != "user":
            return None
        if part.file_id:
            return {"type": "input_image", "file_id": part.file_id}
        return {"type": "input_image", "image_url": part.url or part.data_url()}

    def encode_document(self, part: Any, role: str) -> Optional[Dict[str, Any]]:
        if role != "user":
            return None
        if part.file_id:
            return {"type": "input_file", "file_id": part.file_id}
        if part.url:
            return {"type": "input_file", "file_url": part.url}
        return {"type": "input_file", "filename": part.name or "document", "file_data": part.data_url()}

    def with_media(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The messages with each ``parts`` list folded into ``content``."""
        return [{**{k: v for k, v in m.items() if k != "parts"}, "content": self.message_content(m, _text_block)}
                if m.get("parts") else m for m in messages]

    server_state = True

    def carries_turn_state(self, kwargs: Mapping[str, Any]) -> bool:
        reasoning = kwargs.get("reasoning")
        return isinstance(reasoning, Mapping) and reasoning.get("context") == "all_turns"

    def stale_anchor(self, status: int, detail: str) -> bool:
        text = (detail or "").lower()
        return status in (400, 404) and "previous" in text and "response" in text and (
            "not found" in text or "expired" in text or "does not exist" in text)

    hosted_kinds = ("web_search", "file_search", "code_interpreter", "image_generation", "mcp")

    def hosted_wire(self, tool: Any) -> Dict[str, Any]:
        if tool.hosted_kind == "mcp":
            return mcp_wire(tool.options)
        return {"type": tool.hosted_kind, **tool.options}

    def url(self, llm: Any) -> str:
        return f"{llm.endpoint}/v1/responses"

    def build_request(self, llm: Any, messages: List[Dict[str, Any]], tools: Optional[list],
                      kwargs: Dict[str, Any], stream: bool = False) -> Dict[str, Any]:
        extra = {k: v for k, v in kwargs.items() if not k.startswith("_")}
        kept = self.with_media(messages)
        mode = kwargs.get("_server_state")
        if mode:                                              # the conversation lives on the server
            if extra.get("store") is False:
                raise LLMError("server_state=True needs the provider to store the reply; store=False says not to")
            extra["store"] = True
            kept, anchor = _after_anchor(kept) if mode is True else (kept, None)
            system = "\n\n".join(str(m.get("content") or "") for m in kept if m.get("role") == "system")
            kept = [m for m in kept if m.get("role") != "system"]
            if system:
                extra.setdefault("instructions", system)       # not inherited: sent with every request
            if anchor:
                extra["previous_response_id"] = anchor
        payload: Dict[str, Any] = {"model": llm.model, "input": _items(kept, self.carries_turn_state(kwargs))}
        for chat_name in ("max_tokens", "max_completion_tokens"):
            if chat_name in extra:
                extra.setdefault("max_output_tokens", extra.pop(chat_name))
        payload.update(extra)
        payload.setdefault("store", False)
        if tools:
            payload["tools"] = [self.encode_hosted(t) if t.hosted_kind else
                                {"type": "function", "name": t.name, "description": t.description,
                                 "parameters": t.input_schema} for t in tools]
        want = current_structured()
        if want is not None:
            text = dict(payload.get("text") or {})
            strict = getattr(llm, "strict_schema", False)
            text.setdefault("format", {"type": "json_schema", "name": want.name,
                                       "schema": strict_form(want.schema) if strict else want.schema,
                                       "strict": bool(strict)})
            payload["text"] = text
        if stream:
            payload["stream"] = True
        return payload

    def parse_reply(self, llm: Any, body: Dict[str, Any], headers: Mapping[str, str]) -> Reply:
        from motif_ai.core.llm import ToolCallRequest
        if body.get("status") == "failed" or body.get("error"):
            error = body.get("error") or {}
            raise LLMError(f"the server reported a failure: {error.get('message') or error or body}",
                           endpoint=llm.endpoint, model=llm.model)
        text: List[str] = []
        calls: List[Any] = []
        state: List[Any] = []
        images: List[Any] = []
        sources: Dict[str, Any] = {}
        for item in body.get("output") or []:
            kind = item.get("type")
            if kind == "reasoning":
                state.append(item)
            elif kind == "message":
                for part in item.get("content") or []:
                    if part.get("type") == "output_text":
                        text.append(part.get("text") or "")
                        for note in part.get("annotations") or ():
                            if note.get("type") == "url_citation":
                                cite(sources, note.get("url"), note.get("title"))
                    elif part.get("type") == "refusal":
                        text.append(part.get("refusal") or "")
            elif kind == "image_generation_call" and item.get("result"):      # a picture the model drew
                images.append(decode_media(item["result"], None, kind=ImagePart))
                hosted_call(sources, "image_generation", item.get("status") or "completed")
            elif kind == "mcp_approval_request":              # a tool call that runs nothing (see providers/mcp.py)
                call_id, name, arguments = approval_call(item)
                calls.append(ToolCallRequest(tool_call_id=call_id, tool_name=name, arguments=arguments))
                hosted_call(sources, "mcp_approval", "requested", name[4:])
            elif kind in _HOSTED_ITEMS:
                _note_hosted(sources, item, llm)
            elif kind == "function_call":
                if str(item.get("call_id", "")).startswith(APPROVAL_ID):      # the id of an approval is the provider's
                    raise LLMError("a function call uses the id of an approval request; the reply is not used",
                                   endpoint=llm.endpoint, model=llm.model)
                calls.append(ToolCallRequest(tool_call_id=item["call_id"], tool_name=item["name"],
                                             arguments=json.loads(item.get("arguments") or "{}")))
        usage = body.get("usage") or {}
        reason = "stop"
        if body.get("status") == "incomplete":
            raw = (body.get("incomplete_details") or {}).get("reason") or "incomplete"
            reason = _REASON.get(raw, raw)
        elif calls:
            reason = "tool_calls"
        joined = "".join(text)
        want = current_structured()
        if joined and want is not None and want.with_state and getattr(llm, "strict_schema", False):
            joined = state_as_object(joined)                   # asked for as JSON text in strict mode
        reply = Reply(text=joined, tool_calls=calls, finish_reason=reason,
                      prompt_tokens=int(usage.get("input_tokens") or 0),
                      completion_tokens=int(usage.get("output_tokens") or 0),
                      meta={**_meta(self.name, llm, body, headers), **sources}, state=state, parts=images)
        _cached(reply.meta, usage, "input_tokens_details")
        return reply

    def parse_stream(self, llm: Any, lines: Iterable[Union[str, bytes]]
                     ) -> Generator[Any, None, StreamEnd]:
        end = StreamEnd()
        tools = ToolCallBuilder()                    # the events; the whole calls are read from the final response
        media = MediaBuilder()                       # a finished picture; partial pictures are skipped
        for event in sse_events(lines):
            kind = event.get("type")
            if kind == "response.output_text.delta":
                if event.get("delta"):
                    yield event["delta"]
            elif kind == "response.output_item.added":
                item = event.get("item") or {}
                if item.get("type") == "function_call":
                    tools.start(event.get("output_index"), item.get("call_id") or "", item.get("name") or "")
                    tools.add(event.get("output_index"), item.get("arguments") or "")
                    yield from tools.drain()
            elif kind == "response.output_item.done":
                item = event.get("item") or {}
                if item.get("type") == "image_generation_call" and item.get("result"):
                    media.add_b64(event.get("output_index"), "image", None, item["result"])
                    yield from media.drain()
            elif kind == "response.function_call_arguments.delta":
                tools.add(event.get("output_index"), event.get("delta") or "")
                yield from tools.drain()
            elif kind in ("response.completed", "response.incomplete"):
                response = event.get("response") or {}
                usage = response.get("usage") or {}
                end.prompt_tokens = int(usage.get("input_tokens") or 0)
                end.completion_tokens = int(usage.get("output_tokens") or 0)
                _cached(end.meta, usage, "input_tokens_details")
                if response.get("model"):
                    end.meta["model"] = response["model"]
                if response.get("id"):
                    end.meta["id"] = response["id"]
                if kind == "response.completed":
                    whole = self.parse_reply(llm, response, {})
                    end.tool_calls, end.state = whole.tool_calls, whole.state
                    if not len(media):                       # no item.done seen: the response has them whole
                        for part in whole.parts:
                            media.add_part(part)
                        yield from media.drain()
                    end.parts = media.parts()
                    for key in ("citations", "hosted_calls"):
                        if whole.meta.get(key):
                            end.meta[key] = whole.meta[key]
                if kind == "response.incomplete":
                    raw = (response.get("incomplete_details") or {}).get("reason") or "incomplete"
                    end.reason = _REASON.get(raw, raw)
                    return end
                end.reason, end.complete = ("tool_calls" if end.tool_calls else "stop"), True
                return end
            elif kind in self.error_events:
                detail = event.get("error") or (event.get("response") or {}).get("error") or event
                raise IncompleteReplyError(f"The server reported an error mid-stream: {detail}",
                                           endpoint=llm.endpoint, model=llm.model)
        return end
