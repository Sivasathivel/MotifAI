"""Generic LLM abstraction.

This module defines a single ``LLM`` class that talks to any OpenAI-compatible
chat-completions endpoint using ``requests``.  Bring your own API key, endpoint,
and model name; the class handles payload formatting and response parsing.

Most hosted LLMs (OpenAI, Anthropic via compat layer, Groq, Together, local
Ollama, etc.) expose an OpenAI-compatible ``/v1/chat/completions`` endpoint,
so this single class covers the common cases without any provider-specific
subclassing.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional, Union

import requests

from motif_ai.core.executor import offload_model
from motif_ai.core.pricing import cost_usd, default_price, validate_price
from motif_ai.core.permits import provider_feedback, provider_permit
from motif_ai.core.exceptions import IncompleteReplyError, LLMError
from motif_ai.core.providers.base import (MediaDelta, Provider, TextDelta, ToolCallArgs, ToolCallStart, check_meta,
                                          current_structured, get_provider)

# Observability is imported lazily-ish to avoid a circular import:
# observability.py does not import llm.py, so this is safe.
from motif_ai.core.observability import (
    current_call,
    ObservabilityHook,
    LLMRequestStart,
    LLMRequestEnd,
    LLMRetry,
    _safe_emit,
)


def _emit_all(hooks: List[Any], event: Any) -> None:
    for hook in hooks:
        _safe_emit(hook, event)


@dataclass
class Message:
    """Small container for chat messages.

    ``role`` is one of ``"system"``, ``"user"``, or ``"assistant"``.
    ``tool_call_id`` is populated on tool-result messages to correlate
    the result with the original tool-call request.
    ``call_id`` is populated by :meth:`~motif_ai.core.workflow.Workflow.send`
    with the span ID of that call — correlates the response to its
    observability span.
    """

    role: str
    content: Optional[str]
    tool_call_id: Optional[str] = None
    call_id: Optional[str] = None
    #: On an assistant message that asked for tools: what it asked for.
    tool_calls: Optional[List["ToolCallRequest"]] = None
    #: About the answer (provider, model, request id; a trained model's version): free-form, recorded
    #: with the op.  Not part of equality.
    meta: Optional[Dict[str, Any]] = field(default=None, compare=False)
    #: ``send(..., schema=...)``: the validated object.  Not part of equality.
    parsed: Any = field(default=None, compare=False)
    #: On an assistant message that asked for tools: what the provider wants sent back unchanged with the
    #: results (signed thinking blocks, encrypted reasoning).  Opaque; only a provider that carries it
    #: sends it.  Not part of equality.
    provider_state: Optional[List[Any]] = field(default=None, compare=False)
    #: Pictures, documents, sound and video that go with ``content`` (or, on a reply, that the model made):
    #: :class:`~motif_ai.core.providers.media.MediaPart` objects, the same for every provider.
    parts: Optional[List[Any]] = None


def _with_state_block(text: str) -> str:
    """A structured reply of an agent with memory carries its state in the reserved key; hand the
    memory what it reads (a ``<motif_state>`` block) and leave the object without the key."""
    want = current_structured()
    if want is None or not want.with_state or not text:
        return text
    from motif_ai.core.providers.structured import move_state_to_block
    return move_state_to_block(text)


class ReplyText(str):
    """The text of a reply, with the ``meta`` of the answer.  A plain ``str`` in every other way."""

    meta: Dict[str, Any]
    parts: Optional[List[Any]]
    #: what the provider wants kept with this reply (signed thinking blocks...): opaque, never sent back
    #: with a plain reply, only inside a tool loop (see ``Message.provider_state``)
    provider_state: Optional[List[Any]]

    def __new__(cls, text: str, meta: Optional[Dict[str, Any]] = None,
                parts: Optional[List[Any]] = None, provider_state: Optional[List[Any]] = None) -> "ReplyText":
        obj = super().__new__(cls, text)
        obj.meta = meta or {}
        obj.parts = parts or None
        obj.provider_state = provider_state or None
        return obj


def _wire(message: Message, keep_state: bool = False) -> Dict[str, Any]:
    """A message as an OpenAI-compatible API takes it (``provider_state`` only for a provider that carries it)."""
    sent: Dict[str, Any] = {"role": message.role, "content": message.content}
    meta = message.meta or {}
    # what one provider kept is not sent to another (``keep_state`` is the provider's name when it carries state)
    mine = keep_state and (not isinstance(keep_state, str) or meta.get("provider") in (None, keep_state))
    if mine and message.provider_state and (message.tool_calls or meta.get("paused") or meta.get("turn_state") == "kept"):
        # inside a tool loop, when the provider paused the turn and wants it back to carry on, or when the call
        # asked that the reasoning of its turns be kept (``turn_state``)
        sent["provider_state"] = message.provider_state
    if mine and meta.get("turn_state") == "kept" and meta.get("steps"):
        sent["steps"] = meta["steps"]                     # the tool steps of that turn, kept with it (``agent_memory``)
    if mine and message.role == "assistant" and meta.get("server_state") == "stored" and meta.get("id"):
        sent["anchor"] = meta["id"]                       # the reply the provider stored (``server_state=True``)
    if message.tool_calls:
        sent["tool_calls"] = [
            {"id": c.tool_call_id, "type": "function",
             "function": {"name": c.tool_name, "arguments": json.dumps(c.arguments)}}
            for c in message.tool_calls]
    if message.tool_call_id:
        sent["tool_call_id"] = message.tool_call_id
    if message.parts:
        sent["parts"] = list(message.parts)
    return sent


def _wire_all(messages: List[Message], keep_state: bool = False) -> List[Dict[str, Any]]:
    """The wire form of a conversation; the limits of media that concern the whole request are checked here."""
    wired = [_wire(m, keep_state) for m in messages]
    if any("parts" in w for w in wired):
        from motif_ai.core.providers.media import check_request_media, parts_of
        check_request_media(parts_of(wired))
    return wired


@dataclass
class ToolSchema:
    """Describes a single callable tool that an LLM may invoke."""

    name: str
    description: str
    input_schema: Dict[str, Any] = field(default_factory=dict)
    #: ``None`` for an ordinary tool (the SDK runs it).  A kind such as ``"web_search"`` for a tool the *provider*
    #: runs (see :meth:`hosted`): nothing comes back to be called, the answer already used it.
    hosted_kind: Optional[str] = None
    #: options of a hosted tool, as the provider documents them (``max_uses``, ``allowed_domains``...)
    options: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def hosted(cls, kind: str, **options: Any) -> "ToolSchema":
        """A tool the provider runs for the model (search the web...), in the same ``tools=`` list as your own::

            llm.chat(messages, tools=[ToolSchema.hosted("web_search", max_uses=3), my_tool])

        A provider that has no such tool raises an ``LLMError`` naming the kinds it has.  The sources the answer
        used are in ``reply.meta["citations"]``."""
        if not (isinstance(kind, str) and kind.strip()):
            raise ValueError("a hosted tool needs a kind, e.g. 'web_search'")
        return cls(name=kind, description="", hosted_kind=kind.strip(), options=dict(options))


@dataclass
class ToolCallRequest:
    """A single tool invocation requested by the LLM."""

    tool_call_id: str
    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallMessage:
    """LLM response that requests one or more tool invocations."""

    role: str
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    content: str = ""
    meta: Optional[Dict[str, Any]] = field(default=None, compare=False)
    provider_state: Optional[List[Any]] = field(default=None, compare=False)
    #: media the model made along with the tool request (see ``Message.parts``)
    parts: Optional[List[Any]] = field(default=None, compare=False)


def _tell(name: str, data: Dict[str, Any]) -> None:
    """A ``custom`` event for the run record (imported when used: ``events`` imports the core)."""
    from motif_ai import events
    events.emit(name, data)


def _whole_reply_events(reply: Any) -> Generator[Any, None, None]:
    """The events of a reply that arrived whole (a model that does not stream): its text and calls in one go."""
    if reply.content:
        yield TextDelta(reply.content)
    for index, part in enumerate(getattr(reply, "parts", None) or ()):
        if part.data is not None:
            yield MediaDelta(index, part.kind, part.mime_type or "", part.data)
    for index, req in enumerate(getattr(reply, "tool_calls", None) or ()):
        yield ToolCallStart(index, req.tool_call_id, req.tool_name)
        yield ToolCallArgs(index, json.dumps(req.arguments))
    yield StreamFinished(reply)


@dataclass(frozen=True)
class StreamFinished:
    """The last event of :meth:`LLM.stream_events`: the reply whole (a ``Message`` or a ``ToolCallMessage``)."""

    message: Any


class LLM:
    """HTTP client for any OpenAI-compatible chat-completions endpoint.

    Parameters
    ----------
    api_key:
        Bearer token (or equivalent) sent in the ``Authorization`` header.
    endpoint:
        Base URL of the API, e.g. ``"https://api.openai.com"`` or
        ``"http://localhost:11434"`` for a local Ollama instance.
    model:
        Model identifier forwarded verbatim in the request payload.
    headers:
        Additional or override headers (e.g. ``{"x-api-key": "..."}`` for
        providers that use non-Bearer auth).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: int = 60,
        max_retries: int = 2,
        retry_base_delay: float = 1.0,
        observability: Optional[ObservabilityHook] = None,
        stream_usage: Optional[bool] = None,
        provider: Union[str, Provider, None] = None,
        retry_max_delay: float = 60.0,
        strict_schema: bool = False,
        model_version: Optional[str] = None,
        price: Optional[Dict[str, float]] = None,
        options: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        #: How requests look and replies are read (``"openai"``: Chat Completions, the default).
        self.provider: Provider = provider if isinstance(provider, Provider) else get_provider(provider or "openai")
        self.api_key = api_key
        # Normalise: strip any /v1 or /v1/chat/completions suffix that users
        # may accidentally include so _post() never produces a double /v1 path.
        if endpoint:
            endpoint = endpoint.rstrip("/")
            for suffix in ("/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1"):
                if endpoint.endswith(suffix):
                    endpoint = endpoint[: -len(suffix)]
                    break
        #: The longest wait a server may ask of us before a retry; a longer one is not waited for (the call fails
        #: at once, saying so) so that a reply like ``Retry-After: 86400`` cannot park an agent for a day.
        if not (isinstance(retry_max_delay, (int, float)) and retry_max_delay >= 0):
            raise ValueError("retry_max_delay must be a number of seconds, 0 or more")
        self.retry_max_delay = float(retry_max_delay)
        #: ``True``: a schema goes to OpenAI's native ``strict`` mode (see ``providers.structured.strict_form``).
        #: Off by default: the request then is as it always was.
        self.strict_schema = bool(strict_schema)
        #: The version the server must answer with (``meta['model']``, e.g. ``"gpt-4o-2024-08-06"``): a reply from
        #: another one is an ``LLMError`` naming both.  ``None``: any (a different version is then only noted
        #: by the runtime when a replayed run goes live).
        #: USD per million tokens, ``{"input": 2.5, "output": 10.0}`` (see ``motif_ai.core.pricing``): each request
        #: then carries its estimated ``cost_usd``.  ``None``: the runtime's ``[prices]`` for the model, if any.
        self.price = validate_price(price, "LLM(price=)") if price is not None else None
        if model_version is not None and not (isinstance(model_version, str) and model_version.strip()):
            raise ValueError("model_version must be a non-empty string")
        self.model_version = model_version.strip() if model_version else None
        self.endpoint = endpoint or self.provider.default_endpoint() or None
        self.model = model
        self._extra_headers = headers or {}
        #: Request options sent with every call of this LLM (``{"reasoning": {"context": "all_turns"},
        #: "server_state": True, "temperature": 0.2}``): an agent's calls cannot pass keywords, so this is where its
        #: model is told how to answer.  A keyword given to ``chat``/``stream_events`` wins.
        if options is not None and not (isinstance(options, dict) and all(isinstance(k, str) for k in options)):
            raise ValueError("LLM(options=) is a dict of request options (str keys)")
        self.options: Dict[str, Any] = dict(options or {})
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = max(0.0, retry_base_delay)
        self._observability: Optional[ObservabilityHook] = observability
        #: Ask a streaming server to report token counts (``stream_options``).  ``None``: only for
        #: api.openai.com, which supports it; other servers may reject the option.
        self.stream_usage: Optional[bool] = stream_usage
        self._http: Optional[requests.Session] = None
        self._http_lock = threading.Lock()

    def _hooks(self, trace_id: str, span_id: str):
        """Where to send events, and for which trace and span: the hook of this LLM and that of
        the workflow call it runs for, which also holds the tally of tokens."""
        call = current_call()
        hooks = [h for h in (self._observability, call.hook if call else None) if h is not None]
        if len(hooks) == 2 and hooks[0] is hooks[1]:
            hooks.pop()
        elif len(hooks) == 2 and hooks[0] is getattr(hooks[1], "primary", None):
            hooks.pop(0)                        # the call's hook already includes this LLM's
        return (hooks, trace_id or (call.trace_id if call else ""),
                span_id or (call.span_id if call else ""), call)

    def _session(self) -> requests.Session:
        """One session for all requests of this LLM, so that a connection (and its TLS
        handshake) is reused instead of opened for every call."""
        session = self._http
        if session is None:
            with self._http_lock:
                if self._http is None:
                    adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=32)
                    self._http = requests.Session()
                    self._http.mount("https://", adapter)
                    self._http.mount("http://", adapter)
                session = self._http
        return session

    def _wants_stream_usage(self) -> bool:
        if self.stream_usage is not None:
            return self.stream_usage
        return (self.endpoint or "").startswith("https://api.openai.com")

    def _serialize_tools(self, tools: List[ToolSchema]) -> List[Dict[str, Any]]:
        return [
            self.provider.encode_hosted(t) if t.hosted_kind else
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in tools
        ]

    # ------------------------------------------------------------------
    # Retry helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_error_detail(resp: requests.Response) -> str:
        """Pull a human-readable message out of an API error response."""
        try:
            err_body = resp.json()
            return (
                err_body.get("error", {}).get("message")
                or err_body.get("message")
                or resp.text
            )
        except Exception:
            return resp.text

    def _error_detail(self, resp: requests.Response) -> str:
        """The provider's own account of an error reply, else the generic one."""
        try:
            clearer = self.provider.error_detail(resp.json())
        except Exception:                                    # noqa: BLE001  (not JSON: use the generic)
            clearer = None
        return clearer or self._extract_error_detail(resp)

    @staticmethod
    def _is_retryable(status_code: int) -> bool:
        """Return True for transient server-side errors worth retrying."""
        return status_code in (429, 500, 502, 503, 504)

    def _retryable(self, status_code: int) -> bool:
        """Transient for everyone, or by the provider's own account (e.g. Anthropic's 529)."""
        return self._is_retryable(status_code) or status_code in self.provider.retry_statuses

    def _retry_delay(self, attempt: int, resp: Optional[requests.Response]) -> float:
        """Compute how long to wait before the next attempt.

        Respects ``Retry-After`` when present (429); otherwise exponential
        backoff capped at 60 s.
        """
        if resp is not None:
            asked = self.provider.retry_after(resp.headers)
            if asked is not None:
                return asked
        return min(self.retry_base_delay * (2 ** attempt), 60.0)

    # ------------------------------------------------------------------
    # Core HTTP
    # ------------------------------------------------------------------

    _PROSE_HINT = re.compile(r"(?:try again|retry|wait)[^.]{0,20}\b(?:in|after|for)\b\s*\d", re.IGNORECASE)

    def _cost(self, served: str, prompt_tokens: int, completion_tokens: int, meta: Dict[str, Any]) -> Optional[float]:
        """The estimated cost of a request: from ``price=``, else the runtime's price for the model; ``None`` when
        there is no price (or the server counted no tokens)."""
        if not (prompt_tokens or completion_tokens):
            return None
        price = self.price or default_price(served) or default_price(self.model)
        return cost_usd(price, prompt_tokens, completion_tokens, meta) if price else None

    def _check_version(self, served: str) -> None:
        """``model_version=`` is a pin: the server's own name for the model must be exactly it."""
        if self.model_version and served and served != self.model_version:
            raise LLMError(f"the server answered with model {served!r}, but model_version={self.model_version!r} "
                           "is pinned: the provider has moved this model to another version; set model_version "
                           "to the new one if that is fine, or pin a dated model name",
                           endpoint=self.endpoint, model=self.model)

    def _retry_plan(self, attempt: int, resp: requests.Response, detail: str
                    ) -> "tuple[Optional[float], str, float, str]":
        """What to do about a failed reply: ``(delay, source, hint, advice)``.  ``delay`` is the seconds to wait
        before the next attempt, or ``None`` for no retry (the call fails with ``advice`` added to its message).
        ``source`` is ``header`` / ``body`` (the server asked), else ``backoff``; ``hint`` what it asked."""
        status, headers = resp.status_code, getattr(resp, "headers", None) or {}
        try:
            body: Any = resp.json()
        except Exception:                                    # noqa: BLE001  (not JSON)
            body = None
        said = self.provider.should_retry(status, headers, body)
        if not (self._retryable(status) if said is None else said):
            return None, "", 0.0, " (the server said not to retry)" if said is False else ""
        if attempt >= self.max_retries:
            words = (" The server's message asks for a wait in words only; MotifAI does not read those."
                     if self._PROSE_HINT.search(detail or "") else "")
            return None, "", 0.0, (f" (gave up after {attempt + 1} attempts; raise max_retries or retry_base_delay, "
                                   f"or put this LLM in an LLMPool with a fallback.{words})")
        source = "header"
        hint = self.provider.retry_after(headers)
        if hint is None:
            source, hint = "body", self.provider.retry_hint(headers, body)
        if hint is None:
            advice = ""
            if self._PROSE_HINT.search(detail or ""):
                advice = (" (the server's message asks for a wait in words only; MotifAI does not read those and used "
                          f"its own back-off from retry_base_delay={self.retry_base_delay:g} s)")
            return min(self.retry_base_delay * (2 ** attempt), 60.0), "backoff", 0.0, advice
        if hint > self.retry_max_delay:
            return None, source, hint, (f" (the server asked to wait {hint:g} s, over retry_max_delay="
                                        f"{self.retry_max_delay:g} s: not waiting; raise retry_max_delay to wait that "
                                        "long, or use a fallback provider)")
        return hint, source, hint, ""

    def _report(self, resp: requests.Response) -> None:
        """Tell the provider's limit (when it is adaptive) what the provider answered."""
        status = getattr(resp, "status_code", None)
        if isinstance(status, int):              # feedback never decides the fate of a request
            headers = getattr(resp, "headers", None) or {}
            provider_feedback(self.endpoint, status, self.provider.retry_after(headers))

    @property
    def _keep_state(self) -> Any:
        """The provider's name when it sends ``provider_state`` back (see ``_wire``), else ``False``."""
        return self.provider.name if self.provider.carries_state else False

    def _call_options(self, kwargs: Dict[str, Any]) -> str:
        """Take the call options that are not the API's out of ``kwargs`` (a provider that keeps the
        conversation, ``server_state=True``): ``"on"``, ``"unsupported"`` (the provider has no such thing: the
        call goes on with the whole history, as always, and says so once) or ``""``."""
        if not kwargs.pop("server_state", False):
            return ""
        if self.provider.server_state:
            kwargs["_server_state"] = True
            return "on"
        if not getattr(self, "_told_state", False):
            self._told_state = True
            _tell("llm.server_state_unsupported", {"provider": self.provider.name})
        return "unsupported"

    def _stale(self, exc: Exception, kwargs: Dict[str, Any]) -> bool:
        """Whether ``exc`` says the stored reply a ``server_state`` request pointed to is gone."""
        resp = getattr(exc, "response", None)
        return (kwargs.get("_server_state") is True and resp is not None
                and self.provider.stale_anchor(resp.status_code, str(exc)))

    def _stamp(self, meta: Optional[Dict[str, Any]], state: Any, kwargs: Dict[str, Any], note: str) -> None:
        """Say in a reply's ``meta`` what the call kept: ``turn_state`` (its ``state`` goes back with the next turns),
        ``server_state`` (``stored``: the provider holds the reply, its ``id`` is the anchor of the next request;
        ``unsupported``), ``state_fallback`` (the provider had lost the anchor: the call was sent whole)."""
        if meta is None:
            return
        if state and self.provider.carries_turn_state(kwargs):
            meta["turn_state"] = "kept"
        if note == "unsupported":
            meta["server_state"] = "unsupported"
        elif note in ("on", "fallback"):
            meta["server_state"] = "stored"
            if note == "fallback":
                meta["state_fallback"] = "the stored reply was gone; the whole history was sent"

    def _post(self, *args: Any, **kwargs: Any) -> Union[str, ToolCallMessage]:
        """:meth:`_send` under the provider's concurrency limit, if one is set."""
        with provider_permit(self.endpoint):
            return self._send(*args, **kwargs)

    def _send(self, messages: List[Dict[str, Any]], tools: Optional[List[ToolSchema]] = None,
              _trace_id: str = "", _span_id: str = "", **kwargs: Any) -> Union[str, ToolCallMessage]:
        """One request (:meth:`_send_request`), with the call options (``server_state``) taken care of: when the
        provider has lost the stored reply the request pointed to, it is sent again with the whole history."""
        for key, value in self.options.items():
            kwargs.setdefault(key, value)
        note = self._call_options(kwargs)
        try:
            result = self._send_request(messages, tools, _trace_id, _span_id, **kwargs)
        except requests.HTTPError as exc:
            if not self._stale(exc, kwargs):
                raise
            _tell("llm.server_state_fallback", {"provider": self.provider.name})
            kwargs["_server_state"], note = "full", "fallback"
            result = self._send_request(messages, tools, _trace_id, _span_id, **kwargs)
        if result is not None:
            self._stamp(getattr(result, "meta", None), getattr(result, "provider_state", None), kwargs, note)
        return result

    def _send_request(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[ToolSchema]] = None,
        _trace_id: str = "",
        _span_id: str = "",
        **kwargs: Any,
    ) -> Union[str, ToolCallMessage]:
        """Format the payload and POST to the chat-completions endpoint.

        Retries up to ``max_retries`` times on transient errors (429, 5xx,
        connection resets) with exponential back-off.  Raises on permanent
        errors (4xx other than 429) immediately.

        ``_trace_id`` / ``_span_id`` are injected by the Workflow layer so
        LLM-level observability events (retries, request timing) are correlated
        to the same span as their parent ``wf.send()`` call.

        Returns a plain string for normal replies, or a :class:`ToolCallMessage`
        when the model's ``finish_reason`` is ``"tool_calls"``.
        """
        hooks, _trace_id, _span_id, call = self._hooks(_trace_id, _span_id)
        payload = self.provider.build_request(self, messages, tools, kwargs)
        url = self.provider.url(self)
        model_name = self.model or ""
        last_exc: Exception = RuntimeError("No attempts made.")

        for attempt in range(self.max_retries + 1):
            # A token and a signature are made for each attempt: a retry after a long wait must not send an
            # expired one (a SigV4 signature is valid for 5 minutes).
            send, hdrs = self.provider.prepare(self, url, payload, self.provider.headers(self))
            if hooks:
                _emit_all(hooks, LLMRequestStart(
                    trace_id=_trace_id, span_id=_span_id,
                    endpoint=url, model=model_name, attempt=attempt,
                ))
            req_start = time.time()
            try:
                resp = self._session().post(
                    url, headers=hdrs, timeout=self.timeout, **send)
            except requests.ConnectionError as exc:
                delay = self._retry_delay(attempt, None)
                last_exc = RuntimeError(
                    f"Could not connect to LLM endpoint {url!r}. "
                    "Check hostname, network, VPN, or firewall settings."
                )
                if attempt < self.max_retries:
                    if hooks:
                        _emit_all(hooks, LLMRetry(
                            trace_id=_trace_id, span_id=_span_id,
                            endpoint=url, model=model_name, attempt=attempt,
                            delay_s=delay, reason="ConnectionError",
                        ))
                    time.sleep(delay)
                    continue
                raise last_exc from exc
            except requests.Timeout as exc:
                delay = self._retry_delay(attempt, None)
                last_exc = RuntimeError(
                    f"LLM request timed out after {self.timeout}s "
                    f"(attempt {attempt + 1}/{self.max_retries + 1})."
                )
                if attempt < self.max_retries:
                    if hooks:
                        _emit_all(hooks, LLMRetry(
                            trace_id=_trace_id, span_id=_span_id,
                            endpoint=url, model=model_name, attempt=attempt,
                            delay_s=delay, reason="Timeout",
                        ))
                    time.sleep(delay)
                    continue
                raise last_exc from exc

            req_latency = time.time() - req_start
            self._report(resp)

            if resp.ok:
                break

            detail = self._error_detail(resp)
            delay, source, hint, advice = self._retry_plan(attempt, resp, detail)
            if delay is not None:
                last_exc = requests.HTTPError(
                    f"API error {resp.status_code}: {detail}", response=resp
                )
                if hooks:
                    _emit_all(hooks, LLMRetry(
                        trace_id=_trace_id, span_id=_span_id,
                        endpoint=url, model=model_name, attempt=attempt,
                        status_code=resp.status_code, delay_s=delay,
                        reason=detail[:120], hint_source=source, hint_s=hint,
                    ))
                time.sleep(delay)
                continue

            # Permanent error, or no more retries — raise immediately with full detail.
            raise requests.HTTPError(
                f"API error {resp.status_code}: {detail}{advice}", response=resp
            )
        else:
            # Exhausted all retries on a retryable error.
            raise last_exc

        reply = self.provider.parse_reply(self, resp.json(), getattr(resp, "headers", None) or {})
        reason = reply.finish_reason
        prompt_tokens, completion_tokens = reply.prompt_tokens, reply.completion_tokens
        served = str((reply.meta or {}).get("model") or "")
        if call is not None:
            call.add_usage(prompt_tokens, completion_tokens)
        if hooks:
            _emit_all(hooks, LLMRequestEnd(
                trace_id=_trace_id, span_id=_span_id, endpoint=url, model=model_name,
                attempt=attempt, status_code=resp.status_code, latency_s=req_latency,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                finish_reason=reason or "", served_model=served,
                cost_usd=self._cost(served, prompt_tokens, completion_tokens, reply.meta or {})))
        self._check_version(served)
        if reason in self.provider.cut_reasons:
            raise IncompleteReplyError(
                f"The server cut the reply short ({reason})", partial=reply.text or "",
                reason=reason, state=reply.state or None, endpoint=url, model=model_name)
        meta = check_meta(reply.meta)
        if reply.tool_calls:
            return ToolCallMessage(role="assistant", tool_calls=reply.tool_calls,
                                   content=reply.text or "", meta=meta,
                                   provider_state=reply.state or None, parts=reply.parts or None)
        if reply.text is None:
            return None                                   # type: ignore[return-value]
        return ReplyText(_with_state_block(reply.text), meta, reply.parts, reply.state)

    def generate(
        self,
        prompt: str,
        context: Optional[List[Message]] = None,
        **kwargs: Any,
    ) -> str:
        """Send a prompt (with optional prior-context messages) and return the response.

        Raises
        ------
        ValueError
            If ``endpoint`` is ``None``.  Use :class:`CustomLLM` for callable-based
            models that don't go through an HTTP endpoint.
        """
        if self.endpoint is None:
            raise ValueError(
                "LLM.generate() requires 'endpoint' to be set. "
                "Use CustomLLM for callable-based models with no HTTP endpoint."
            )
        messages = _wire_all(list(context or []), self._keep_state)
        messages.append({"role": "user", "content": prompt})
        return self._post(messages, **kwargs)

    def stream(
        self,
        prompt: str,
        context: Optional[List[Message]] = None,
        **kwargs: Any,
    ) -> Generator[str, None, None]:
        """Stream the response token-by-token using SSE (server-sent events).

        Requires ``endpoint`` to be set.  Yields each text delta as it arrives.
        Falls back to a single chunk when the server does not support streaming
        or when ``endpoint`` is ``None``.
        """
        if self.endpoint is None:
            yield self.generate(prompt, context=context, **kwargs)
            return

        messages = _wire_all(list(context or []), self._keep_state)
        messages.append({"role": "user", "content": prompt})
        yield from self._stream_messages(messages, **kwargs)

    @property
    def supports_streaming(self) -> bool:
        """Whether :meth:`stream_chat` really streams (it needs an HTTP endpoint)."""
        return self.endpoint is not None

    def stream_chat(self, messages: List[Message], **kwargs: Any) -> Generator[str, None, None]:
        """Stream the reply to a full message list, text delta by text delta.

        Like :meth:`chat` but streamed; unlike :meth:`stream` the messages are sent as
        given (no prompt is appended).  Without an ``endpoint`` the whole reply is yielded
        as one chunk.
        """
        if self.endpoint is None:
            yield self.chat(messages, **kwargs).content or ""
            return
        yield from self._stream_messages(
            _wire_all(messages, self._keep_state), **kwargs)

    def stream_events(self, messages: List[Message], tools: Optional[List[ToolSchema]] = None,
                      **kwargs: Any) -> Generator[Any, None, None]:
        """Stream a reply that may call tools: events as they arrive, then the reply whole.

        Yields :class:`TextDelta` (a piece of text), :class:`MediaDelta` (a piece of speech or a
        picture the model is making; the whole parts are on the last message), :class:`ToolCallStart` (the model began a call) and
        :class:`ToolCallArgs` (a piece of that call's JSON arguments), and last :class:`StreamFinished`, whose
        ``message`` is what :meth:`chat` would have returned: a ``ToolCallMessage`` with the calls whole (the
        pieces already put together and parsed) or a ``Message`` with the text, ``meta`` and ``provider_state``.
        :meth:`stream_chat` is unchanged and yields text only.  Without an ``endpoint`` the reply is one
        piece.  The tool loop (run the calls, send the results) is the caller's.
        """
        if self.endpoint is None:
            yield from _whole_reply_events(
                self.chat(messages, tools=tools, **kwargs) if tools else self.chat(messages, **kwargs))
            return
        wire = _wire_all(messages, self._keep_state)
        text: List[str] = []
        with provider_permit(self.endpoint):
            core = self._stream_core(wire, tools, kwargs)
            while True:
                try:
                    item = next(core)
                except StopIteration as stop:
                    end = stop.value
                    break
                if isinstance(item, str):
                    text.append(item)
                    yield TextDelta(item)
                else:
                    yield item
        joined = "".join(text)
        if end.tool_calls:
            yield StreamFinished(ToolCallMessage(role="assistant", tool_calls=end.tool_calls, content=joined,
                                                 meta=end.meta, provider_state=end.state or None,
                                                 parts=end.parts or None))
        else:
            yield StreamFinished(Message(role="assistant", content=joined, meta=end.meta,
                                         provider_state=end.state or None, parts=end.parts or None))

    def _stream_messages(
        self, messages: List[Dict[str, Any]], **kwargs: Any
    ) -> Generator[str, None, None]:
        """:meth:`_stream_send` under the provider's concurrency limit.  The permit is held
        until the stream is exhausted or closed."""
        with provider_permit(self.endpoint):
            yield from self._stream_send(messages, **kwargs)

    def _stream_send(
        self, messages: List[Dict[str, Any]], **kwargs: Any
    ) -> Generator[str, None, None]:
        """The text of a streamed reply (what :meth:`stream_chat` yields)."""
        for item in self._stream_core(messages, None, kwargs):
            if isinstance(item, str):
                yield item

    def _stream_core(
        self, messages: List[Dict[str, Any]], tools: Optional[List[ToolSchema]], kwargs: Dict[str, Any]
    ) -> Generator[Any, None, Any]:
        """:meth:`_stream_request` with the call options (``server_state``) taken care of, as :meth:`_send` does."""
        for key, value in self.options.items():
            kwargs.setdefault(key, value)
        note = self._call_options(kwargs)
        started = False
        stream = self._stream_request(messages, tools, kwargs)
        try:
            while True:
                try:
                    item = next(stream)
                except StopIteration as stop:
                    end = stop.value
                    break
                started = True
                yield item
        except requests.HTTPError as exc:
            if started or not self._stale(exc, kwargs):
                raise
            _tell("llm.server_state_fallback", {"provider": self.provider.name})
            kwargs["_server_state"], note = "full", "fallback"
            end = yield from self._stream_request(messages, tools, kwargs)
        self._stamp(end.meta, end.state, kwargs, note)
        return end

    def _stream_request(
        self, messages: List[Dict[str, Any]], tools: Optional[List[ToolSchema]], kwargs: Dict[str, Any]
    ) -> Generator[Any, None, Any]:
        """One streamed request: yields the parser's items (text as ``str``, tool-call events) and returns the
        :class:`~motif_ai.core.providers.base.StreamEnd`.  Retries, events and cut replies as for :meth:`_send`."""
        hooks, trace_id, span_id, call = self._hooks("", "")
        payload = self.provider.build_request(self, messages, tools, kwargs, stream=True)
        url = self.provider.stream_url(self)
        model_name = self.model or ""
        last_exc: Exception = RuntimeError("No attempts made.")
        resp = None
        started = time.time()
        for attempt in range(self.max_retries + 1):
            send, hdrs = self.provider.prepare(self, url, payload, self.provider.headers(self))   # fresh per attempt
            if hooks:
                _emit_all(hooks, LLMRequestStart(
                    trace_id=trace_id, span_id=span_id,
                    endpoint=url, model=model_name, attempt=attempt))
            started = time.time()
            try:
                resp = self._session().post(
                    url, headers=hdrs, timeout=self.timeout, stream=True, **send
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = self._retry_delay(attempt, None)
                    if hooks:
                        _emit_all(hooks, LLMRetry(
                            trace_id=trace_id, span_id=span_id, endpoint=url, model=model_name,
                            attempt=attempt, delay_s=delay, reason=type(exc).__name__))
                    time.sleep(delay)
                    continue
                raise
            self._report(resp)
            if resp.ok:
                break
            detail = self._error_detail(resp)
            delay, source, hint, advice = self._retry_plan(attempt, resp, detail)
            if delay is not None:
                last_exc = requests.HTTPError(
                    f"API error {resp.status_code}: {detail}", response=resp
                )
                if hooks:
                    _emit_all(hooks, LLMRetry(
                        trace_id=trace_id, span_id=span_id, endpoint=url, model=model_name,
                        attempt=attempt, status_code=resp.status_code, delay_s=delay,
                        reason=detail[:120], hint_source=source, hint_s=hint))
                time.sleep(delay)
                continue
            raise requests.HTTPError(
                f"API error {resp.status_code}: {detail}{advice}", response=resp
            )
        else:
            raise last_exc

        first_text: Optional[float] = None
        reason = ""
        prompt_tokens = completion_tokens = 0
        meta: Dict[str, Any] = {}
        said = ""

        def finished(status: int = 200) -> None:
            if call is not None:
                call.add_usage(prompt_tokens, completion_tokens)
            if hooks:
                _emit_all(hooks, LLMRequestEnd(
                    trace_id=trace_id, span_id=span_id, endpoint=url, model=model_name,
                    attempt=attempt, status_code=status, latency_s=time.time() - started,
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    finish_reason=reason, stream=True,
                    ttft_s=(first_text - started) if first_text else 0.0, meta=meta,
                    served_model=said, cost_usd=self._cost(said, prompt_tokens, completion_tokens, meta)))

        end = None
        with resp:
            parsed = self.provider.parse_stream(self, self.provider.stream_source(resp))
            while True:
                try:
                    text = next(parsed)
                except StopIteration as stop:
                    end = stop.value
                    break
                if first_text is None and isinstance(text, str):
                    first_text = time.time()
                yield text
        reason = end.reason
        prompt_tokens, completion_tokens = end.prompt_tokens, end.completion_tokens
        said = str(end.meta.get("model") or "")                 # what the server called the model, if it did
        meta = {"provider": self.provider.name, "model": self.model, **end.meta}
        request_id = self.provider.request_id(getattr(resp, "headers", None) or {})
        if request_id:
            meta["request_id"] = request_id
        meta = check_meta(meta)
        end.meta = meta
        self._check_version(said)
        if reason in self.provider.cut_reasons:
            finished()
            raise IncompleteReplyError(
                f"The server cut the reply short ({reason})", reason=reason,
                state=end.state or None, endpoint=url, model=self.model)
        if not end.complete:
            raise IncompleteReplyError(
                "The stream closed before the reply was finished", endpoint=url, model=self.model)
        finished()
        return end

    def chat(
        self,
        messages: List[Message],
        tools: Optional[List[ToolSchema]] = None,
        **kwargs: Any,
    ) -> Union[Message, ToolCallMessage]:
        """Send a full conversation history and return the assistant reply.

        Pass ``tools`` to enable tool-calling; the return value will be a
        :class:`ToolCallMessage` if the model decides to invoke a tool.

        When ``endpoint`` is ``None`` (e.g. in subclass mocks that only override
        ``generate``), falls back to calling ``generate`` directly.
        """
        if self.endpoint is None:
            # No HTTP endpoint — delegate to generate().  Build the prompt from
            # all non-tool messages so the system prompt is not silently dropped.
            prompt_parts = [m.content for m in messages if m.role in ("system", "user") and m.content]
            prompt = "\n".join(prompt_parts)
            return Message(role="assistant", content=self.generate(prompt, context=messages, **kwargs))
        payload_messages = _wire_all(messages, self._keep_state)
        result = self._post(payload_messages, tools=tools, **kwargs)
        if isinstance(result, ToolCallMessage):
            return result
        return Message(role="assistant", content=result, meta=getattr(result, "meta", None) or None,
                       parts=getattr(result, "parts", None), provider_state=getattr(result, "provider_state", None))

    async def chat_async(
        self,
        messages: List[Message],
        tools: Optional[List[ToolSchema]] = None,
        **kwargs: Any,
    ) -> Union[Message, ToolCallMessage]:
        """Async variant of :meth:`chat`; runs in a thread pool."""
        return await offload_model(self.chat, messages, tools, **kwargs)

    # -- Files API (providers/files.py) ---------------------------------------------------------------------

    def upload(self, source: Any, *, mime_type: Optional[str] = None, name: Optional[str] = None,
               purpose: Optional[str] = None, limits: Any = None) -> Any:
        """Send a file (a path, bytes or a media part with bytes) to the provider's Files API once and get a
        media part that refers to it (``Message(parts=[part])``, ``wf.send(..., parts=[part])``).  The file is read
        in blocks, never held whole; it is checked first (size against ``MediaLimits.max_upload_bytes``, type,
        first bytes).  ``purpose`` is OpenAI's field (default ``user_data``).  A wire format with no Files API
        raises an ``LLMError``.  The upload is a call to the provider: it is retried like a chat call, and a
        ``llm.file_uploaded`` event (no bytes) is emitted."""
        from motif_ai import events
        from motif_ai.core.providers.files import FileSource
        prepared = FileSource.of(source, mime_type, name, limits)
        uploaded = self.provider.upload_file(self, prepared, purpose)
        part = uploaded.part()
        events.emit("llm.file_uploaded", {"provider": self.provider.name, "file_name": prepared.name,
                                          "mime_type": prepared.mime_type, "size": prepared.size,
                                          "file": part.file_id or (part.url or "").split("?", 1)[0]})
        return part

    def delete_file(self, file: Any) -> None:
        """Delete a file given to the Files API (the media part :meth:`upload` returned, or its id/address)."""
        ref = file.file_id or file.url if hasattr(file, "file_id") else file
        if not (isinstance(ref, str) and ref):
            raise LLMError("delete_file() takes the media part upload() returned, or a file id")
        self.provider.delete_file(self, ref)

    async def upload_async(self, source: Any, **kwargs: Any) -> Any:
        """Async variant of :meth:`upload`; runs in a thread pool."""
        return await offload_model(lambda: self.upload(source, **kwargs))

    async def delete_file_async(self, file: Any) -> None:
        """Async variant of :meth:`delete_file`; runs in a thread pool."""
        await offload_model(self.delete_file, file)


class CustomLLM:
    """Wraps any callable as an LLM-compatible backend.

    Useful for local models, test stubs, and custom logic that doesn't go
    through an HTTP endpoint::

        llm = CustomLLM(lambda prompt, context=None, **kw: f"echo: {prompt}")

    The callable receives ``prompt`` (str), ``context`` (List[Message] or None),
    and any extra kwargs forwarded from ``generate``/``chat``.
    """

    def __init__(self, generate_fn: Callable[[str, Any], str]) -> None:
        self._fn = generate_fn

    def generate(
        self,
        prompt: str,
        context: Optional[List[Message]] = None,
        **kwargs: Any,
    ) -> str:
        return self._fn(prompt, context=context, **kwargs)

    def stream(
        self,
        prompt: str,
        context: Optional[List[Message]] = None,
        **kwargs: Any,
    ) -> Generator[str, None, None]:
        yield self.generate(prompt, context=context, **kwargs)

    supports_streaming = False  # stream_chat yields the whole reply as one chunk

    def stream_chat(self, messages: List[Message], **kwargs: Any) -> Generator[str, None, None]:
        yield self.chat(messages, **kwargs).content or ""

    def stream_events(self, messages: List[Message], tools: Optional[List[ToolSchema]] = None,
                      **kwargs: Any) -> Generator[Any, None, None]:
        """As :meth:`LLM.stream_events`: the whole reply as one piece."""
        yield from _whole_reply_events(self.chat(messages, tools=tools, **kwargs))

    def chat(
        self,
        messages: List[Message],
        tools: Optional[List[ToolSchema]] = None,
        **kwargs: Any,
    ) -> Message:
        # Include system and user messages so the agent's role/persona is preserved.
        prompt_parts = [m.content for m in messages if m.role in ("system", "user") and m.content]
        prompt = "\n".join(prompt_parts)
        return Message(role="assistant", content=self._fn(prompt, context=messages, **kwargs))

    async def chat_async(
        self,
        messages: List[Message],
        tools: Optional[List[ToolSchema]] = None,
        **kwargs: Any,
    ) -> Message:
        return await offload_model(self.chat, messages, tools, **kwargs)
