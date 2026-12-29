"""The contracts behind a model call (FR-PRV-01, M7b): what a backend is, and what an HTTP provider
adapter has to say.

Two ways to bring a model:

* ``Provider`` -- an HTTP-shaped endpoint.  The adapter only says how a request looks and how a reply
  is read; ``LLM`` keeps everything else (retries, 429 / ``Retry-After``, provider permits and
  adaptive limits, observability events, ``IncompleteReplyError``), so every adapter gets the same
  hardening.  Register it with :func:`register_provider` and use ``LLM(provider="name", ...)``.
* ``LLMBackend`` -- anything else (an in-process model, gRPC, a local runtime): implement this surface
  directly.  ``CustomLLM`` is a minimal text-only one.

Registration is explicit.  There is no discovery of installed packages: a package that is merely
installed must not change which code receives prompts and API keys.

``Reply.meta`` is a free-form dict about the answer (provider, model, request id and, for a trained
model, ``model_version`` / a checkpoint id / an opaque ``attestation``).  It is recorded with the op
(capped at ``META_LIMIT_BYTES``: a larger one is an error naming the key, never a silent drop).
"""
from __future__ import annotations

import base64
import contextlib
import contextvars
import json
from dataclasses import dataclass, field, replace
from typing import (Any, Callable, Dict, Generator, Iterable, List, Mapping, Optional, Protocol, Tuple, Union,
                    runtime_checkable)

from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers import media as _media

META_LIMIT_BYTES = 64 * 1024


def check_meta(meta: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """``meta`` as a dict, or ``LLMError`` naming the key that is not JSON or makes it too large."""
    if not meta:
        return {}
    total = 0
    for key, value in meta.items():
        try:
            size = len(json.dumps(value))
        except (TypeError, ValueError) as exc:
            raise LLMError(f"reply meta[{key!r}] is not JSON-serialisable: {exc}") from exc
        total += size + len(str(key))
        if total > META_LIMIT_BYTES:
            raise LLMError(f"reply meta is over {META_LIMIT_BYTES} bytes at key {key!r}; "
                           "keep large data out of meta")
    return dict(meta)


@dataclass
class Reply:
    """A reply as a provider adapter read it."""

    text: str = ""
    tool_calls: List[Any] = field(default_factory=list)       # ToolCallRequest
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)
    #: What the provider wants sent back unchanged with the next request of the same tool loop
    #: (signed thinking blocks, encrypted reasoning items).  Opaque: carried, never read.
    state: List[Any] = field(default_factory=list)
    #: Media the model made (``media.MediaPart``): pictures, sound...  Empty for a text reply.
    parts: List[Any] = field(default_factory=list)


@dataclass
class StreamEnd:
    """What a stream said at its end (the return value of ``Provider.parse_stream``)."""

    reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    complete: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)
    #: the tool calls the model made (``ToolCallRequest``), whole, once the stream is over
    tool_calls: List[Any] = field(default_factory=list)
    #: what the provider wants sent back with the next request of the same tool loop (see ``Reply.state``)
    state: List[Any] = field(default_factory=list)
    #: the media the model made (``MediaPart``), whole, once the stream is over (see ``MediaBuilder``)
    parts: List[Any] = field(default_factory=list)


@dataclass(frozen=True)
class TextDelta:
    """A stream event: a piece of the reply's text."""

    text: str


@dataclass(frozen=True)
class ToolCallStart:
    """A stream event: the model began call number ``index`` of this reply."""

    index: int
    tool_call_id: str
    tool_name: str


@dataclass(frozen=True)
class ToolCallArgs:
    """A stream event: a piece of the JSON arguments of call ``index`` (the pieces join into the object)."""

    index: int
    fragment: str


@dataclass(frozen=True)
class MediaDelta:
    """A stream event: a piece of media the model is making (a chunk of speech, a picture).  ``index`` numbers
    the media part of this reply; the chunks of one part join, in order, into its bytes (a picture comes whole).
    The finished parts are on the last event's message (``StreamFinished.message.parts``)."""

    index: int
    kind: str
    mime_type: str
    data: bytes = field(repr=False)


class MediaBuilder:
    """Puts a stream's media together, for every provider alike (as :class:`ToolCallBuilder` does for calls),
    and checks it against :class:`~motif_ai.core.providers.media.MediaLimits` as the bytes arrive: a base64
    fragment is measured before it is decoded, a part and the whole reply are measured as they grow, so a
    runaway stream is stopped, not buffered.  A parser calls :meth:`add_b64` (or :meth:`add_part` for a part it
    has whole, :meth:`ref` for one that is only an address), yields what :meth:`drain` returns, and at the end
    :meth:`parts` has the parts."""

    def __init__(self, limits: Any = None) -> None:
        self._limits = limits
        self._slots: Dict[Any, List[Any]] = {}              # key -> [index, kind, mime, chunks, size]
        self._events: List[Any] = []
        self._refs: List[Any] = []
        self._total = 0

    def __len__(self) -> int:
        return len(self._slots) + len(self._refs)

    @property
    def pending(self) -> bool:
        return bool(self._events)

    def _lim(self) -> Any:
        return self._limits or _media.media_limits()

    def add_b64(self, key: Any, kind: str, mime_type: Optional[str], b64: str) -> None:
        """A base64 fragment of part ``key`` (the first fragment names its ``kind`` and ``mime_type``; an
        unknown type is sniffed from the first bytes)."""
        if not b64:
            return
        lim = self._lim()
        if len(b64) > lim.max_part_bytes * 4 // 3 + 8:
            raise LLMError("the model sent media over the limit of MediaLimits.max_part_bytes")
        try:
            data = base64.b64decode(b64, validate=True)
        except ValueError:
            raise LLMError("the model sent media that is not valid base64") from None
        self._add(key, kind, mime_type, data)

    def add_part(self, part: Any) -> None:
        """A part the parser has whole (bytes become one delta; an address is kept as it is)."""
        if part.data is None:
            self._refs.append(part)
            return
        self._add(object(), part.kind, part.mime_type, part.data)

    def ref(self, part: Any) -> None:
        """A part that is only an address (nothing to stream): it goes to the final parts."""
        self._refs.append(part)

    def _add(self, key: Any, kind: str, mime_type: Optional[str], data: bytes) -> None:
        lim = self._lim()
        slot = self._slots.get(key)
        if slot is None:
            if len(self) >= lim.max_parts:
                raise LLMError(f"the model sent more than {lim.max_parts} media parts "
                               "(MediaLimits.max_parts)")
            slot = self._slots[key] = [len(self._slots), kind,
                                       mime_type or _media.sniff_mime(data) or "application/octet-stream",
                                       [], 0]
        if slot[4] + len(data) > lim.max_part_bytes:
            raise LLMError("the model sent media over the limit of MediaLimits.max_part_bytes")
        if self._total + len(data) > lim.max_request_bytes:
            raise LLMError("the model sent media over the limit of MediaLimits.max_request_bytes")
        slot[3].append(data)
        slot[4] += len(data)
        self._total += len(data)
        self._events.append(MediaDelta(slot[0], slot[1], slot[2], data))

    def drain(self) -> List[Any]:
        events, self._events = self._events, []
        return events

    def parts(self) -> List[Any]:
        """The parts, whole: the pieces joined, then the addresses."""
        lim = self._lim()
        kinds = {"image": _media.ImagePart, "audio": _media.AudioPart, "video": _media.VideoPart}
        out = [kinds.get(kind, _media.DocumentPart).from_bytes(
                   b"".join(chunks), mime, limits=replace(lim, mime_types=None, check_content=False))
               for _, kind, mime, chunks, _ in self._slots.values()]
        return out + list(self._refs)


class ToolCallBuilder:
    """Puts a stream's tool calls together, for every provider alike.  A parser calls :meth:`start` when
    a call begins, :meth:`add` for each piece of its arguments (or :meth:`whole` for a provider that sends a
    call in one piece), yields what :meth:`drain` returns, and at the end :meth:`calls` has the calls."""

    def __init__(self) -> None:
        self._slots: Dict[Any, List[Any]] = {}              # key -> [index, id, name, fragments, whole]
        self._events: List[Any] = []

    def __len__(self) -> int:
        return len(self._slots)

    @property
    def pending(self) -> bool:
        """Whether there are events not yet taken with :meth:`drain`."""
        return bool(self._events)

    def start(self, key: Any, call_id: str, name: str) -> None:
        if key in self._slots:
            return
        index = len(self._slots)
        self._slots[key] = [index, call_id or "", name or "", [], None]
        self._events.append(ToolCallStart(index, call_id or "", name or ""))

    def add(self, key: Any, fragment: str) -> None:
        slot = self._slots.get(key)
        if slot is None or not fragment:
            return
        slot[3].append(fragment)
        self._events.append(ToolCallArgs(slot[0], fragment))

    def whole(self, call_id: str, name: str, arguments: Dict[str, Any]) -> None:
        key = object()
        self.start(key, call_id, name)
        self._slots[key][4] = arguments
        self._events.append(ToolCallArgs(self._slots[key][0], json.dumps(arguments)))

    def drain(self) -> List[Any]:
        events, self._events = self._events, []
        return events

    def calls(self) -> List[Any]:
        from motif_ai.core.llm import ToolCallRequest
        made = []
        for index, call_id, name, fragments, whole in self._slots.values():
            if whole is None:
                raw = "".join(fragments).strip() or "{}"
                try:
                    whole = json.loads(raw)
                except ValueError as exc:
                    raise LLMError(f"the arguments of the tool call {name!r} did not arrive as JSON ({exc}); "
                                   f"they began {raw[:80]!r}") from exc
                if not isinstance(whole, dict):
                    raise LLMError(f"the arguments of the tool call {name!r} are not a JSON object")
            made.append(ToolCallRequest(tool_call_id=call_id, tool_name=name, arguments=whole))
        return made


def sse_events(lines: Iterable[Union[str, bytes]]) -> Generator[Dict[str, Any], None, None]:
    """The JSON objects of the ``data:`` lines of an SSE stream (``event:`` lines repeat the ``type``
    inside the data; lines that are not JSON objects are skipped)."""
    for raw_line in lines:
        if not raw_line:
            continue
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        if not line.startswith("data:"):
            continue
        try:
            event = json.loads(line[5:].strip())
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event


def header_value(headers: Optional[Mapping[str, str]], name: str) -> Optional[str]:
    """``headers[name]`` whatever the case of the key (``requests`` headers already ignore case; a plain
    dict does not)."""
    if not headers:
        return None
    value = headers.get(name)
    if value is None:
        value = headers.get(name.lower())
    return value


MAX_CITATIONS = 50


def cite(meta: Dict[str, Any], url: Any, title: Any = "", text: Any = "") -> None:
    """Note a source the answer used in ``meta["citations"]``: ``{"url", "title", "text"}`` (the same for every
    provider; ``text`` the passage cited, when the provider says).  One entry per url, at most ``MAX_CITATIONS``,
    passages cut at 300 characters, so ``meta`` stays small."""
    if not isinstance(url, str) or not url:
        return
    found = meta.setdefault("citations", [])
    if len(found) >= MAX_CITATIONS or any(c["url"] == url for c in found):
        return
    found.append({"url": url, "title": title if isinstance(title, str) else "",
                  "text": text[:300] if isinstance(text, str) else ""})


#: most tools-the-provider-ran a reply's ``meta["hosted_calls"]`` lists
MAX_HOSTED_CALLS = 32


def hosted_call(meta: Dict[str, Any], kind: Any, status: Any = "", detail: Any = "",
                results: Optional[int] = None) -> None:
    """Note a tool the provider ran in ``meta["hosted_calls"]``: ``{"kind", "status", "detail", "results"}`` (the same
    for every provider).  A summary only: ``detail`` is a query, a server and tool name, or a size, cut at 200
    characters; never the code that ran, the output or the contents of a file.  At most ``MAX_HOSTED_CALLS``; an
    entry equal to one already there is not added twice."""
    found = meta.setdefault("hosted_calls", [])
    entry: Dict[str, Any] = {"kind": str(kind)[:40], "status": str(status or "")[:40]}
    if detail:
        entry["detail"] = str(detail)[:200]
    if isinstance(results, int) and not isinstance(results, bool):
        entry["results"] = results
    if len(found) < MAX_HOSTED_CALLS and entry not in found:
        found.append(entry)


class Provider:
    """An HTTP provider adapter.  Subclass, set ``name``, override what differs, register."""

    name = ""
    #: finish reasons that mean the server cut the reply short (``IncompleteReplyError``)
    cut_reasons = ("length", "content_filter")
    #: HTTP statuses, besides the shared 429/500/502/503/504, that this provider says are transient
    retry_statuses: tuple = ()
    #: ``True`` when the adapter sends ``provider_state`` of an assistant message back (others never see it)
    carries_state = False
    #: ``True`` when the provider can keep the conversation on its side (``server_state=True`` on a call): the
    #: adapter then sends only what is new.  Others send the whole history, as always.
    server_state = False

    def carries_turn_state(self, kwargs: Mapping[str, Any]) -> bool:
        """Whether this call asks that what the reply's ``state`` holds (encrypted reasoning...) be kept with the
        turn and sent back with the next turns, not only inside one tool loop.  Default: no."""
        return False

    def stale_anchor(self, status: int, detail: str) -> bool:
        """Whether an error says the response a ``server_state`` request pointed to is gone (the call is then
        sent again with the whole history).  Default: no."""
        return False

    def url(self, llm: Any) -> str:
        raise NotImplementedError

    # -- media (M7b-6a) --------------------------------------------------------------------------------

    def encode_media(self, part: Any, role: str = "user") -> Optional[Dict[str, Any]]:
        """The wire block of a media part (``media.MediaPart``), by its kind: ``encode_image``,
        ``encode_document``, ``encode_audio`` or ``encode_video``.  A provider whose format has no such
        block does not define it, and the request is refused with a clear error; a provider that must not
        send a part back (a model's own media in a later turn) returns ``None`` and the part is left out.
        To teach a provider a kind, subclass it and define the method."""
        encoder = getattr(self, f"encode_{part.kind}", None)
        if encoder is None:
            raise LLMError(f"the {self.name!r} wire format has no {part.kind} input (a subclass of the provider "
                           f"can add encode_{part.kind})")
        return encoder(part, role)

    def message_content(self, message: Dict[str, Any], text_block: Any) -> Any:
        """``content`` of a wire message that has media (``parts``): a list of blocks, the text first
        (``text_block(role, text)`` makes its block), then each part as ``encode_media`` says.  A message without
        media keeps its plain ``content``."""
        parts = message.get("parts")
        if not parts:
            return message.get("content")
        role = message.get("role", "user")
        media = [b for b in (self.encode_media(part, role) for part in parts) if b is not None]
        if not media:                                       # all left out (a model's own media in history)
            return message.get("content")
        return ([text_block(role, message["content"])] if message.get("content") else []) + media

    def default_endpoint(self) -> Optional[str]:
        """The address ``LLM`` uses when none is given (a provider with one well-known host says it)."""
        return None

    # -- Files API (M8g-1): ``LLM.upload`` / ``LLM.delete_file`` --------------------------------------------

    def upload_file(self, llm: Any, source: Any, purpose: Optional[str] = None) -> Any:
        """Send ``source`` (a ``files.FileSource``) to the provider's Files API; returns a ``files.UploadedFile``.
        A wire format with no such API does not define it."""
        raise LLMError(f"the {self.name!r} wire format has no Files API (send the bytes, or an address the provider "
                       "reads, as a media part)")

    def delete_file(self, llm: Any, file_ref: str) -> None:
        """Delete a file given to the Files API (``file_ref`` is the id, or the address a Files API gave)."""
        raise LLMError(f"the {self.name!r} wire format has no Files API")

    def prepare(self, llm: Any, url: str, payload: Dict[str, Any],
                headers: Dict[str, str]) -> Tuple[Dict[str, Any], Dict[str, str]]:
        """What to send for ``payload``: the keyword arguments for the HTTP post carrying the body and
        the headers.  The default sends the JSON as it is; a provider whose requests are signed over the
        exact body bytes (AWS) returns ``{"data": body}`` and the signed headers."""
        return {"json": payload}, headers

    def stream_source(self, resp: Any) -> Iterable[Union[str, bytes]]:
        """What ``parse_stream`` reads from a streaming response: its lines (text events), unless the
        stream is binary framing, which a provider reads as raw chunks."""
        return resp.iter_lines()

    def stream_url(self, llm: Any) -> str:
        """Where a streaming request goes (the same as ``url`` unless the API has another address)."""
        return self.url(llm)

    def retry_after(self, headers: Mapping[str, str]) -> Optional[float]:
        """Seconds the server asks us to wait (from a 429/5xx reply's headers), or ``None``: the standard
        ``Retry-After`` in seconds (an HTTP date is not read).  A provider with its own header overrides."""
        raw = header_value(headers, "Retry-After")
        try:
            return max(float(raw), 0.0) if raw is not None else None
        except (TypeError, ValueError):
            return None

    def retry_hint(self, headers: Mapping[str, str], body: Any) -> Optional[float]:
        """Seconds the server asks us to wait, from the headers or the error reply's JSON ``body`` (``None``
        when it is not JSON).  The default is the headers' ``retry_after``; a provider that puts its hint in
        the body (Google) overrides this, so a provider written before this hook keeps working."""
        return self.retry_after(headers)

    def should_retry(self, status: int, headers: Mapping[str, str], body: Any) -> Optional[bool]:
        """The server's own word on whether this failed request is worth repeating: ``True`` (repeat it, even
        on a status we would not), ``False`` (do not, even on one we would), or ``None`` (no opinion: the
        status decides, shared 429/500/502/503/504 plus ``retry_statuses``)."""
        return None

    def request_id(self, headers: Mapping[str, str]) -> Optional[str]:
        """The id the server gave this request (what its support asks for), from the reply headers: the
        standard ``x-request-id``; a provider with its own header overrides."""
        value = header_value(headers, "x-request-id") if headers else None
        return value if isinstance(value, str) and value else None

    #: kinds of provider-run tools this provider has (``ToolSchema.hosted(kind)``); see ``hosted_wire``
    hosted_kinds: tuple = ()

    def encode_hosted(self, tool: Any) -> Dict[str, Any]:
        """The wire entry of a provider-run tool (``ToolSchema.hosted``): a clear error for a kind this provider
        does not have, else what ``hosted_wire`` says."""
        if tool.hosted_kind not in self.hosted_kinds:
            have = ", ".join(self.hosted_kinds) or "none"
            raise LLMError(f"the {self.name!r} provider has no hosted tool {tool.hosted_kind!r} (it has: {have}); "
                           "use a provider that does, or give the model a tool of your own")
        return self.hosted_wire(tool)

    def hosted_wire(self, tool: Any) -> Dict[str, Any]:
        raise NotImplementedError

    def error_detail(self, body: Any) -> Optional[str]:
        """A clearer message for an error reply's JSON body than its ``error.message``, or ``None``."""
        return None

    def headers(self, llm: Any) -> Dict[str, str]:
        hdrs: Dict[str, str] = {"Content-Type": "application/json"}
        if llm.api_key:
            hdrs["Authorization"] = f"Bearer {llm.api_key}"
        hdrs.update(llm._extra_headers)
        return hdrs

    def build_request(self, llm: Any, messages: List[Dict[str, Any]], tools: Optional[list],
                      kwargs: Dict[str, Any], stream: bool = False) -> Dict[str, Any]:
        """The JSON body.  ``messages`` are in the SDK's canonical (OpenAI-style) wire form."""
        raise NotImplementedError

    def parse_reply(self, llm: Any, body: Dict[str, Any], headers: Mapping[str, str]) -> Reply:
        raise NotImplementedError

    def parse_stream(self, llm: Any, lines: Iterable[Union[str, bytes]]
                     ) -> Generator[Any, None, StreamEnd]:
        """Yield text deltas (``str``) and, when the model calls tools, ``ToolCallStart`` / ``ToolCallArgs``
        events (a :class:`ToolCallBuilder` puts them together); return a :class:`StreamEnd` with the whole
        ``tool_calls`` and ``state``.  Raise ``IncompleteReplyError`` for an error the server reported inside
        the stream."""
        raise NotImplementedError
        yield ""                                                         # pragma: no cover


@runtime_checkable
class LLMBackend(Protocol):
    """The surface the SDK calls a model through (any object with it can be an agent's ``llm``)."""

    supports_streaming: bool

    def chat(self, messages: List[Any], tools: Optional[list] = None, **kwargs: Any) -> Any: ...

    async def chat_async(self, messages: List[Any], tools: Optional[list] = None,
                         **kwargs: Any) -> Any: ...

    def generate(self, prompt: str, context: Optional[List[Any]] = None, **kwargs: Any) -> str: ...

    def stream(self, prompt: str, context: Optional[List[Any]] = None,
               **kwargs: Any) -> Generator[str, None, None]: ...

    def stream_chat(self, messages: List[Any], **kwargs: Any) -> Generator[str, None, None]: ...


_registry: Dict[str, Union[Provider, Callable[[], Provider]]] = {}


def register_provider(name: str, provider: Union[Provider, Callable[[], Provider]], *,
                      replace: bool = False) -> None:
    """Make ``LLM(provider=name)`` use ``provider``: an instance (shared by every LLM that names it) or a
    class / callable that takes no arguments (a **factory**: each LLM gets a provider of its own, so
    changing one, e.g. ``extend()``, never reaches another).  Whatever is registered must be a
    :class:`Provider`; a provider that needs arguments is passed to ``LLM`` as an instance.  Registering
    a name twice is an error unless ``replace=True``."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("a provider needs a name")
    probe = provider if isinstance(provider, Provider) else provider() if callable(provider) else provider
    if not isinstance(probe, Provider):
        raise TypeError(f"{name!r}: a provider must be a motif_ai Provider, got {type(probe).__name__}")
    if name in _registry and not replace:
        raise ValueError(f"provider {name!r} is already registered (replace=True to replace it)")
    _registry[name] = provider


def get_provider(name: str) -> Provider:
    try:
        entry = _registry[name]
    except KeyError:
        raise ValueError(f"unknown provider {name!r}; known: {', '.join(sorted(_registry))}") from None
    return entry if isinstance(entry, Provider) else entry()


def provider_names() -> List[str]:
    return sorted(_registry)


# -- structured output (FR-PRV-02): what the turn in progress asks of the model ---------------------

@dataclass(frozen=True)
class StructuredRequest:
    """``name`` and ``schema`` (JSON Schema) of the object the reply must be; ``with_state`` when the
    agent has memory, so the state block goes in the reserved ``_motif_state`` key."""

    name: str
    schema: Dict[str, Any]
    with_state: bool = False


STATE_KEY = "_motif_state"

_structured: "contextvars.ContextVar[Optional[StructuredRequest]]" = contextvars.ContextVar(
    "motif_structured_request", default=None)


def current_structured() -> Optional[StructuredRequest]:
    """The structured-output request of the turn this code runs in, or ``None``."""
    return _structured.get()


@contextlib.contextmanager
def structured_scope(request: Optional[StructuredRequest]):
    token = _structured.set(request)
    try:
        yield
    finally:
        _structured.reset(token)
