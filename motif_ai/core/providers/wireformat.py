"""``WireFormat``: the base class for a model API whose spelling differs from OpenAI Chat (M7b-2b).

A format says *how it is spelled*; the base class does what every format shares:

* declares: ``path``, ``param_map`` (neutral name -> wire name, e.g. ``stop`` -> ``stop_sequences``),
  ``stop_map`` (the API's stop vocabulary -> ours: ``stop``, ``tool_calls``, ``length``,
  ``content_filter``), ``default_max_tokens`` for an API that requires one, ``carries_state``;
* writes (small methods): ``auth_headers``, ``encode_turn``, ``encode_tool``, ``assemble``,
  ``decode``, ``decode_event``, and for structured output ``native_structured`` / ``force_tool``;
* gets from the base: the conversation (system joined, turns merged, start checked), parameter
  naming, the structured-output choice (native, else a forced tool, else a clear ``LLMError``),
  the stream loop (SSE reading, usage, cut reasons, a mid-stream error raising), ``check_request``.

Neutral generation parameters are ``max_tokens`` (with its aliases ``max_completion_tokens`` and
``max_output_tokens``), ``temperature``, ``top_p`` and ``stop``; any other keyword goes through
unchanged, so an API's own options (``top_k``, ``thinking``, ...) work and an unsupported one is that
API's error, never dropped silently.

Register a format like any provider: ``register_provider("name", MyFormat)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Generator, Iterable, List, Mapping, Optional, Union

from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers.base import (Provider, Reply, StreamEnd, StructuredRequest,
                                          MediaBuilder, ToolCallBuilder, current_structured, sse_events)
from motif_ai.core.providers.conversation import Conversation, Turn, conversation_from_wire

_TOKEN_ALIASES = ("max_tokens", "max_completion_tokens", "max_output_tokens")

#: prefix of the finish reason given to a value the format does not know (see ``unknown_is_cut``)
UNKNOWN_FINISH = "unknown_finish:"


class UnknownIsCut(tuple):
    """The finish reasons that raise ``IncompleteReplyError``: the listed ones, and every value the format
    did not know (``unknown_finish:<VALUE>``), so nothing unforeseen passes as a normal ending."""

    def __contains__(self, reason: object) -> bool:
        return super().__contains__(reason) or (isinstance(reason, str) and reason.startswith(UNKNOWN_FINISH))


@dataclass
class StreamState:
    """What ``decode_event`` works with for one stream."""

    end: StreamEnd = field(default_factory=StreamEnd)
    scratch: Dict[str, Any] = field(default_factory=dict)       # the format's own bookkeeping
    done: bool = False
    #: the tool calls of the stream, put together (``decode_event`` feeds it; see ``ToolCallBuilder``)
    tools: ToolCallBuilder = field(default_factory=ToolCallBuilder)
    #: the media of the stream, put together (see ``MediaBuilder``)
    media: MediaBuilder = field(default_factory=MediaBuilder)


class WireFormat(Provider):
    path = ""
    param_map: Dict[str, str] = {}
    stop_map: Dict[str, str] = {}
    max_tokens_param = "max_tokens"
    default_max_tokens: Optional[int] = None
    carries_state = False
    start_with_user = True
    #: ``True``: a finish reason that is not in ``stop_map`` (or is missing) is a cut named
    #: ``unknown_finish:<VALUE>``; ``False``: it is passed through as it is.  Pair with ``UnknownIsCut``.
    unknown_is_cut = False
    #: ``True`` when ``force_tool`` can add its tool next to the request's own tools (and lets the model pick
    #: either); otherwise a schema that needs the forced-tool fallback cannot go with tools
    forced_with_tools = False

    # -- what a format says ---------------------------------------------------------------------

    def auth_headers(self, llm: Any) -> Dict[str, str]:
        raise NotImplementedError

    def encode_turn(self, turn: Turn) -> Dict[str, Any]:
        raise NotImplementedError

    def encode_tool(self, tool: Any) -> Dict[str, Any]:
        raise NotImplementedError

    def encode_tools(self, tools: List[Any]) -> List[Dict[str, Any]]:
        """Each tool of the call: one the SDK runs through ``encode_tool``, one the provider runs through
        ``encode_hosted``."""
        return [self.encode_hosted(t) if getattr(t, "hosted_kind", None) else self.encode_tool(t) for t in tools]

    def assemble(self, llm: Any, conversation: Conversation, tools: Optional[List[Dict[str, Any]]],
                 params: Dict[str, Any]) -> Dict[str, Any]:
        """The request body from the encoded turns and tools and the named parameters."""
        raise NotImplementedError

    def decode(self, llm: Any, body: Dict[str, Any], headers: Mapping[str, str]) -> Reply:
        raise NotImplementedError

    def decode_event(self, llm: Any, event: Dict[str, Any], state: StreamState) -> Optional[str]:
        """Read one stream event: return text to yield, update ``state.end``, set ``state.done`` at the
        end, raise ``IncompleteReplyError`` for an error the server reported inside the stream."""
        raise NotImplementedError

    def native_structured(self, payload: Dict[str, Any], want: StructuredRequest) -> bool:
        """Ask for ``want`` in the API's own structured mode; ``False`` when it has none (or cannot
        say this schema)."""
        return False

    def force_tool(self, payload: Dict[str, Any], name: str, description: str,
                   schema: Dict[str, Any]) -> None:
        """Add a tool and make the model call it (the portable way to get an object)."""
        raise LLMError(f"{self.name!r} has no structured output mode that this adapter can use")

    def check_request(self, payload: Dict[str, Any]) -> None:
        """Refuse a request the API will refuse, before it is sent (raise ``LLMError``)."""

    def stop_reason(self, raw: Optional[str]) -> str:
        mapped = self.stop_map.get(raw or "")
        if mapped is not None:
            return mapped
        return f"{UNKNOWN_FINISH}{raw or '(none)'}" if self.unknown_is_cut else (raw or "")

    # -- what the base does ---------------------------------------------------------------------

    def url(self, llm: Any) -> str:
        return f"{llm.endpoint}{self.path}"

    def headers(self, llm: Any) -> Dict[str, str]:
        hdrs = {"Content-Type": "application/json", **self.auth_headers(llm)}
        hdrs.update(llm._extra_headers)
        return hdrs

    def params(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Neutral names to the API's names; anything else unchanged; ``_``-keys (the SDK's own) dropped."""
        out: Dict[str, Any] = {}
        limit = None
        for key, value in kwargs.items():
            if key.startswith("_"):
                continue
            if key in _TOKEN_ALIASES:
                limit = value if limit is None else limit
            else:
                out[self.param_map.get(key, key)] = value
        if limit is None:
            limit = self.default_max_tokens
        if limit is not None:
            out[self.max_tokens_param] = limit
        return out

    def build_request(self, llm: Any, messages: List[Dict[str, Any]], tools: Optional[list],
                      kwargs: Dict[str, Any], stream: bool = False) -> Dict[str, Any]:
        conversation = conversation_from_wire(messages, start_with_user=self.start_with_user)
        payload = self.assemble(llm, conversation, self.encode_tools(tools) if tools else None,
                                self.params(kwargs))
        want = current_structured()
        if want is not None and not self.native_structured(payload, want):
            if tools and not self.forced_with_tools:
                raise LLMError(
                    f"this schema cannot be sent to {self.name!r} in its native structured output "
                    "mode, and the fallback (a forced tool call) cannot be combined with the "
                    "request's own tools; simplify the schema or drop the tools for this call")
            self.force_tool(payload, "motif_structured_output", "Reply with this object.", want.schema)
        if stream:
            self.mark_stream(payload)
        self.check_request(payload)
        return payload

    def mark_stream(self, payload: Dict[str, Any]) -> None:
        """Make the request a streaming one (``"stream": true`` in the body; a format whose streaming
        is a different URL overrides this)."""
        payload["stream"] = True

    def extend(self, stop_map: Optional[Mapping[str, str]] = None, cut_reasons: Iterable[str] = (),
               retry_statuses: Iterable[int] = ()) -> "WireFormat":
        """Teach this instance more of the API's vocabulary without subclassing: ``stop_map`` adds or
        overrides stop reasons (raw -> ``stop``/``tool_calls``/``length``/``content_filter``),
        ``cut_reasons`` adds ours that must raise ``IncompleteReplyError``, ``retry_statuses`` adds HTTP
        statuses to retry.  The class-level tables are left alone."""
        self.stop_map = {**self.stop_map, **(stop_map or {})}
        self.cut_reasons = type(self.cut_reasons)(tuple(self.cut_reasons) + tuple(cut_reasons))
        self.retry_statuses = tuple(self.retry_statuses) + tuple(retry_statuses)
        return self

    def parse_reply(self, llm: Any, body: Dict[str, Any], headers: Mapping[str, str]) -> Reply:
        return self.decode(llm, body, headers)

    def events(self, source: Iterable[Union[str, bytes]]) -> Iterable[Dict[str, Any]]:
        """The events of a stream, as dicts, from what ``stream_source`` gives (SSE ``data:`` lines unless a
        format overrides this for a binary framing)."""
        return sse_events(source)

    def parse_stream(self, llm: Any, lines: Iterable[Union[str, bytes]]
                     ) -> Generator[Any, None, StreamEnd]:
        state = StreamState()
        for event in self.events(lines):
            text = self.decode_event(llm, event, state)
            if text:
                yield text
            if state.tools.pending:
                yield from state.tools.drain()
            if state.media.pending:
                yield from state.media.drain()
            if state.done:
                break
        if len(state.tools):
            state.end.tool_calls = state.tools.calls()
        if len(state.media):
            state.end.parts = state.media.parts()
        return state.end
