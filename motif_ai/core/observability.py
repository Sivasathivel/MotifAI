"""Observability and distributed tracing for motif-ai.

Three layers:

* **Event model** — typed dataclasses emitted at every significant framework
  boundary: agent calls, LLM HTTP requests (including retries), and episode
  steps.  Each event carries a ``trace_id`` (stable for the lifetime of a
  ``Workflow`` instance) and a ``span_id`` (unique per ``wf.send()`` call),
  enabling full call-graph reconstruction.

* **ObservabilityHook protocol** — implement ``on_event(event)`` to receive
  every event.  Hooks are synchronous and must not raise; exceptions are
  swallowed and printed to stderr so they never crash user code.

* **Built-in hooks**

  - :class:`StdoutHook` — coloured, human-readable console output.
  - :class:`JsonFileHook` — newline-delimited JSON (NDJSON) for log pipelines.
  - :class:`OTLPHook` — OpenTelemetry spans via OTLP/gRPC
    (OpenTelemetry is installed with motif-ai).
  - :class:`CompositeHook` — fan-out to multiple hooks simultaneously.

Quick start::

    from motif_ai.core.observability import StdoutHook, JsonFileHook, CompositeHook

    wf = MyWorkflow(observability=StdoutHook())

    # Or fan-out to two sinks:
    hook = CompositeHook(StdoutHook(), JsonFileHook("run.ndjson"))
    wf = MyWorkflow(observability=hook)

    # OpenTelemetry (Jaeger, Tempo, Honeycomb, …):
    from motif_ai.core.observability import OTLPHook
    wf = MyWorkflow(observability=OTLPHook("my-service", endpoint="http://localhost:4317"))
"""

from __future__ import annotations

import contextvars
import dataclasses
import json
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from motif_ai.core.provenance_sink import current_sink


# ---------------------------------------------------------------------------
# ID helpers
# ---------------------------------------------------------------------------

def new_trace_id() -> str:
    """Generate a 32-hex-char trace ID (128-bit, OTEL-compatible)."""
    return uuid.uuid4().hex


_run_trace_id: Optional[str] = None


def set_run_trace(trace_id: Optional[str]) -> None:
    """Make every ``Workflow`` and ``LLMPool`` created from now on share ``trace_id`` (32 hex
    chars): one trace per application run.  Set by ``motif-ai run`` (runtime spec FR-OBS-01),
    never by plain Python, where each workflow keeps its own trace.  ``None`` clears it."""
    global _run_trace_id
    _run_trace_id = trace_id


def component_trace_id() -> str:
    """The trace ID for a new workflow or pool: the run's, if ``set_run_trace`` set one, else
    a fresh one.  (Episode IDs keep using ``new_trace_id``: they must stay unique.)"""
    return _run_trace_id or new_trace_id()


def new_span_id() -> str:
    """Generate a 16-hex-char span ID (64-bit, OTEL-compatible)."""
    return uuid.uuid4().hex[:16]


# ---------------------------------------------------------------------------
# The call an LLM request or a tool call belongs to
# ---------------------------------------------------------------------------

class CallContext:
    """What the code below an agent call needs to report on its behalf: where to send events,
    the trace and span of the call, and a tally of what its model requests used."""

    def __init__(self, hook: Any, trace_id: str, span_id: str) -> None:
        self.hook = hook
        self.trace_id = trace_id
        self.span_id = span_id
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_calls = 0
        self.tool_calls = 0

    def add_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.llm_calls += 1


_call: "contextvars.ContextVar[Optional[CallContext]]" = contextvars.ContextVar(
    "motif_call", default=None)


def current_call() -> Optional[CallContext]:
    """The agent call this code runs for, or ``None``."""
    return _call.get()


def bind_call(hook: Any, trace_id: str, span_id: str) -> Optional["CallContext"]:
    """Make the current context (thread, task) work for this call.  ``None`` without a hook.
    Under the runtime, its recorder also receives the events of the call (see
    ``provenance_sink``); in plain Python there is none and nothing changes."""
    sink = current_sink()
    if sink is not None:
        hook = sink if hook is None else _WithSink(hook, sink)
    if hook is None:
        return None
    call = CallContext(hook, trace_id, span_id)
    _call.set(call)
    return call


def call_context(hook: Any, trace_id: str, span_id: str):
    """A new :class:`contextvars.Context` working for this call, to run things in without
    touching the caller's own context: ``(context, CallContext or None)``."""
    context = contextvars.copy_context()
    return context, context.run(bind_call, hook, trace_id, span_id)


# ---------------------------------------------------------------------------
# Event model
# ---------------------------------------------------------------------------

@dataclass
class ObservabilityEvent:
    """Base class for all motif-ai observability events.

    Every event carries:

    * ``event_type`` — string discriminator (e.g. ``"agent_call_start"``).
    * ``timestamp`` — Unix time in seconds at the moment of emission.
    * ``trace_id`` — stable for the lifetime of a :class:`~motif_ai.core.workflow.Workflow`
      instance; groups all spans belonging to one workflow run.
    * ``span_id`` — unique per :meth:`~motif_ai.core.workflow.Workflow.send` call;
      matches the ``call_id`` on the returned :class:`~motif_ai.core.llm.Message`.
    * ``parent_span_id`` — set when a call is nested inside an :class:`~motif_ai.core.episode.Episode`
      step, enabling parent-child span relationships in OTEL.
    """

    event_type: str
    timestamp: float = field(default_factory=time.time)
    trace_id: str = ""
    span_id: str = ""
    parent_span_id: str = ""


# -- Agent call events -------------------------------------------------------

@dataclass
class AgentCallStart(ObservabilityEvent):
    """Emitted immediately before an agent LLM call."""

    event_type: str = "agent_call_start"
    workflow_name: str = ""
    agent_name: str = ""
    prompt_preview: str = ""   # first 200 chars of the user turn
    #: The media sent with the turn, as ``MediaPart.summary()`` (kind, type, size, hash, name): never the bytes.
    media: Optional[List[Dict[str, Any]]] = None


@dataclass
class AgentCallEnd(ObservabilityEvent):
    """Emitted after a successful agent LLM call."""

    event_type: str = "agent_call_end"
    workflow_name: str = ""
    agent_name: str = ""
    latency_s: float = 0.0
    memory_bytes: float = 0.0
    response_preview: str = ""  # first 200 chars of the response
    # What the model requests of this call used.  With early return the last tokens are still
    # arriving when this is emitted: see AgentStateStored and LLMRequestEnd for the whole.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0


@dataclass
class AgentCallError(ObservabilityEvent):
    """Emitted when an agent LLM call raises an exception."""

    event_type: str = "agent_call_error"
    workflow_name: str = ""
    agent_name: str = ""
    latency_s: float = 0.0
    error_type: str = ""
    error_message: str = ""


@dataclass
class AgentStateStored(ObservabilityEvent):
    """Emitted when a turn's state block has been read and stored.

    With early return this happens after :class:`AgentCallEnd`: the reply was handed to
    the caller as soon as the state block began, and the block arrived afterwards.
    """

    event_type: str = "agent_state_stored"
    workflow_name: str = ""
    agent_name: str = ""
    latency_s: float = 0.0       # from the start of the call until the whole reply was read
    usable: bool = True          # False: no usable block, the node stays provisional
    recalled: bool = False       # the model asked for notes and the call was repeated
    prompt_tokens: int = 0       # of the whole call, once its reply has been read
    completion_tokens: int = 0


# -- LLM HTTP events ---------------------------------------------------------

@dataclass
class LLMRequestStart(ObservabilityEvent):
    """Emitted before each HTTP attempt to the LLM endpoint."""

    event_type: str = "llm_request_start"
    endpoint: str = ""
    model: str = ""
    attempt: int = 0           # 0-based; 0 = first attempt


@dataclass
class LLMRequestEnd(ObservabilityEvent):
    """Emitted after a successful (2xx) LLM HTTP response."""

    event_type: str = "llm_request_end"
    endpoint: str = ""
    model: str = ""
    attempt: int = 0
    status_code: int = 200
    latency_s: float = 0.0
    prompt_tokens: int = 0     # 0 when the server did not say
    completion_tokens: int = 0
    finish_reason: str = ""    # stop, length, tool_calls, ...
    stream: bool = False
    ttft_s: float = 0.0        # streamed: time until the first text arrived
    cost_usd: Optional[float] = None   # estimated, from a price the developer gave; None when there is none
    served_model: str = ""    # the model version the server says answered (``meta['model']``), '' when it did not say
    meta: Dict[str, Any] = field(default_factory=dict)   # streamed: which model answered, the id (as a send's reply meta)


@dataclass
class LLMRetry(ObservabilityEvent):
    """Emitted each time the LLM client backs off before retrying."""

    event_type: str = "llm_retry"
    endpoint: str = ""
    model: str = ""
    attempt: int = 0           # attempt that just failed (0-based)
    status_code: int = 0       # 0 for connection / timeout errors
    delay_s: float = 0.0
    reason: str = ""
    #: where ``delay_s`` came from: ``header`` or ``body`` (the server asked), ``backoff`` (our own)
    hint_source: str = "backoff"
    #: what the server asked for, in seconds (0 when it did not ask)
    hint_s: float = 0.0


# -- Tool events ---------------------------------------------------------------

@dataclass
class ToolCallStart(ObservabilityEvent):
    """Emitted before a tool is called.  ``span_id`` is the tool call's own; ``parent_span_id``
    is the agent call that asked for it."""

    event_type: str = "tool_call_start"
    tool_name: str = ""
    arguments_preview: str = ""   # first 200 chars of the arguments as JSON


@dataclass
class ToolCallEnd(ObservabilityEvent):
    """Emitted when a tool call has ended, with a result or an error."""

    event_type: str = "tool_call_end"
    tool_name: str = ""
    latency_s: float = 0.0
    is_error: bool = False         # raised, or the server reported a failed call
    result_preview: str = ""       # first 200 chars of the result, or of the error


# -- LLM pool events ---------------------------------------------------------

@dataclass
class LLMPoolRoute(ObservabilityEvent):
    """Emitted when an LLMPool selects a candidate to handle a call."""

    event_type: str = "llm_pool_route"
    pool_name: str = ""
    candidate_name: str = ""
    policy: str = ""
    candidate_index: int = 0        # position in the sorted/rotated order
    cost_per_1k_tokens: float = 0.0


@dataclass
class LLMPoolFallback(ObservabilityEvent):
    """Emitted when an LLMPool falls back from a failed candidate to the next."""

    event_type: str = "llm_pool_fallback"
    pool_name: str = ""
    failed_candidate: str = ""
    next_candidate: str = ""
    error_type: str = ""
    error_message: str = ""


# -- Episode events ----------------------------------------------------------

@dataclass
class EpisodeStepStart(ObservabilityEvent):
    """Emitted at the start of each episode round."""

    event_type: str = "episode_step_start"
    episode_id: str = ""
    round_number: int = 0
    agent_names: List[str] = field(default_factory=list)


@dataclass
class EpisodeStepEnd(ObservabilityEvent):
    """Emitted at the end of each episode round."""

    event_type: str = "episode_step_end"
    episode_id: str = ""
    round_number: int = 0
    actions: Dict[str, str] = field(default_factory=dict)
    rewards: Dict[str, float] = field(default_factory=dict)
    done: bool = False
    latency_s: float = 0.0


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class ObservabilityHook(Protocol):
    """Implement this protocol to receive framework events.

    ``on_event`` is called synchronously on the thread that triggered the
    event.  Implementations must not raise — exceptions are caught by the
    framework and printed to stderr so they never crash user code.

    Example — minimal custom hook::

        class MyHook:
            def on_event(self, event):
                print(event.event_type, event.span_id[:8])
    """

    def on_event(self, event: ObservabilityEvent) -> None:
        ...


class _WithSink:
    """The hook of a call and the runtime's recorder, as one hook.  ``primary`` lets code that
    reaches the same hook by another way (an LLM's own) tell it is already included."""

    def __init__(self, primary: Any, sink: Any) -> None:
        self.primary = primary
        self.sink = sink

    def on_event(self, event: ObservabilityEvent) -> None:
        _safe_emit(self.primary, event)
        _safe_emit(self.sink, event)


def _safe_emit(hook: Any, event: ObservabilityEvent) -> None:
    """Emit *event* to *hook*, swallowing any exception the hook raises."""
    try:
        hook.on_event(event)
    except Exception:  # noqa: BLE001
        print(
            f"[motif-ai] ObservabilityHook.on_event raised an exception "
            f"(event={event.event_type!r}):",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)


# ---------------------------------------------------------------------------
# Built-in hooks
# ---------------------------------------------------------------------------

class CompositeHook:
    """Fan-out events to multiple hooks simultaneously.

    Usage::

        hook = CompositeHook(StdoutHook(), JsonFileHook("run.ndjson"))
        wf = MyWorkflow(observability=hook)
    """

    def __init__(self, *hooks: Any) -> None:
        self._hooks = list(hooks)

    def add(self, hook: Any) -> None:
        """Append an additional hook at runtime."""
        self._hooks.append(hook)

    def on_event(self, event: ObservabilityEvent) -> None:
        for hook in self._hooks:
            _safe_emit(hook, event)


# -- Colour helpers for StdoutHook -------------------------------------------

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_CYAN = "\033[36m"
_BLUE = "\033[34m"
_MAGENTA = "\033[35m"


def _c(text: str, *codes: str, color: bool = True) -> str:
    if not color:
        return text
    return "".join(codes) + text + _RESET


class StdoutHook:
    """Human-readable, optionally coloured output to stdout.

    Usage::

        wf = MyWorkflow(observability=StdoutHook())
        wf = MyWorkflow(observability=StdoutHook(color=False))  # CI-friendly
    """

    def __init__(self, color: bool = True, show_previews: bool = True) -> None:
        self.color = color
        self.show_previews = show_previews

    def on_event(self, event: ObservabilityEvent) -> None:
        ts = time.strftime("%H:%M:%S", time.localtime(event.timestamp))
        tid = event.trace_id[:8] if event.trace_id else "--------"
        sid = event.span_id[:8] if event.span_id else "--------"
        prefix = _c(f"[{ts}]", _DIM, color=self.color) + f" trace={tid} span={sid}"

        if isinstance(event, AgentCallStart):
            line = (
                f"{prefix} "
                + _c("→", _GREEN + _BOLD, color=self.color)
                + f" {_c(event.workflow_name, _CYAN, color=self.color)}"
                + f".{_c(event.agent_name, _BOLD, color=self.color)}"
            )
            if self.show_previews and event.prompt_preview:
                line += _c(f"  ❝{event.prompt_preview[:80]}❞", _DIM, color=self.color)

        elif isinstance(event, AgentCallEnd):
            line = (
                f"{prefix} "
                + _c("←", _BLUE + _BOLD, color=self.color)
                + f" {_c(event.workflow_name, _CYAN, color=self.color)}"
                + f".{_c(event.agent_name, _BOLD, color=self.color)}"
                + f"  latency={event.latency_s:.3f}s"
                + f"  mem={_fmt_bytes(event.memory_bytes)}"
            )
            if self.show_previews and event.response_preview:
                line += _c(f"  ❝{event.response_preview[:80]}❞", _DIM, color=self.color)

        elif isinstance(event, AgentStateStored):
            line = (
                f"{prefix} "
                + _c("▪ state", _DIM, color=self.color)
                + f" {_c(event.workflow_name, _CYAN, color=self.color)}"
                + f".{_c(event.agent_name, _BOLD, color=self.color)}"
                + f"  {'stored' if event.usable else 'no block (provisional)'}"
                + f"  after={event.latency_s:.3f}s"
                + ("  recalled" if event.recalled else "")
            )

        elif isinstance(event, AgentCallError):
            line = (
                f"{prefix} "
                + _c("✗", _RED + _BOLD, color=self.color)
                + f" {_c(event.workflow_name, _CYAN, color=self.color)}"
                + f".{_c(event.agent_name, _BOLD, color=self.color)}"
                + f"  {_c(event.error_type, _RED, color=self.color)}: {event.error_message}"
            )

        elif isinstance(event, LLMRetry):
            line = (
                f"{prefix} "
                + _c("⟳ retry", _YELLOW + _BOLD, color=self.color)
                + f"  attempt={event.attempt + 1}"
                + (f"  status={event.status_code}" if event.status_code else "")
                + f"  delay={event.delay_s:.1f}s"
                + (f"  reason={event.reason}" if event.reason else "")
            )

        elif isinstance(event, LLMRequestStart):
            line = (
                f"{prefix} "
                + _c("⇡ llm", _DIM, color=self.color)
                + f"  {event.model}"
                + (f"  attempt={event.attempt}" if event.attempt else "")
            )

        elif isinstance(event, LLMRequestEnd):
            line = (
                f"{prefix} "
                + _c("⇣ llm", _DIM, color=self.color)
                + f"  {event.model}"
                + f"  status={event.status_code}"
                + f"  latency={event.latency_s:.3f}s"
                + (f"  first={event.ttft_s:.3f}s" if event.ttft_s else "")
                + (f"  tokens={event.prompt_tokens}+{event.completion_tokens}"
                   if event.prompt_tokens or event.completion_tokens else "")
                + (f"  {event.finish_reason}" if event.finish_reason not in ("", "stop") else "")
            )

        elif isinstance(event, ToolCallStart):
            line = f"{prefix} " + _c("⚙ tool", _DIM, color=self.color) + f"  {event.tool_name}"

        elif isinstance(event, ToolCallEnd):
            line = (
                f"{prefix} "
                + _c("⚙ tool", _RED if event.is_error else _DIM, color=self.color)
                + f"  {event.tool_name}  latency={event.latency_s:.3f}s"
                + ("  ERROR" if event.is_error else "")
            )

        elif isinstance(event, LLMPoolRoute):
            line = (
                f"{prefix} "
                + _c("⇢ pool", _CYAN, color=self.color)
                + f"  {_c(event.pool_name, _BOLD, color=self.color)}"
                + f"  → {_c(event.candidate_name, _GREEN, color=self.color)}"
                + f"  policy={event.policy}"
                + (f"  cost=${event.cost_per_1k_tokens:.4f}/1k" if event.cost_per_1k_tokens else "")
            )

        elif isinstance(event, LLMPoolFallback):
            line = (
                f"{prefix} "
                + _c("⇢ fallback", _YELLOW + _BOLD, color=self.color)
                + f"  {event.pool_name}"
                + f"  {_c(event.failed_candidate, _RED, color=self.color)}"
                + f" → {_c(event.next_candidate, _GREEN, color=self.color)}"
                + f"  {event.error_type}: {event.error_message[:60]}"
            )

        elif isinstance(event, EpisodeStepStart):
            line = (
                f"{prefix} "
                + _c(f"▶ episode step {event.round_number}", _MAGENTA + _BOLD, color=self.color)
                + f"  agents={event.agent_names}"
            )

        elif isinstance(event, EpisodeStepEnd):
            rewards_str = "  ".join(f"{k}={v:.4f}" for k, v in event.rewards.items())
            line = (
                f"{prefix} "
                + _c(f"■ episode step {event.round_number}", _MAGENTA, color=self.color)
                + f"  latency={event.latency_s:.3f}s"
                + (f"  {rewards_str}" if rewards_str else "")
                + (_c("  DONE", _YELLOW + _BOLD, color=self.color) if event.done else "")
            )

        else:
            line = f"{prefix} {event.event_type}"

        print(line)


def _fmt_bytes(n: float) -> str:
    if abs(n) < 1024:
        return f"{n:.0f}B"
    if abs(n) < 1024 ** 2:
        return f"{n / 1024:.1f}KB"
    return f"{n / 1024 ** 2:.1f}MB"


# Fields that hold text of a prompt, a reply or a tool call.
_PREVIEW_FIELDS = ("prompt_preview", "response_preview", "arguments_preview", "result_preview")


class JsonFileHook:
    """Newline-delimited JSON (NDJSON) log file.

    Each event is serialised as one JSON object per line.  Suitable for
    ingestion into Elasticsearch, Loki, BigQuery, Splunk, or any log pipeline
    that understands NDJSON.

    Usage::

        wf = MyWorkflow(observability=JsonFileHook("run.ndjson"))
        wf = MyWorkflow(observability=JsonFileHook("run.ndjson", append=False))
    """

    def __init__(self, path: str, append: bool = True, previews: bool = True) -> None:
        self._path = path
        self._mode = "a" if append else "w"
        self._previews = previews      # False: no text of prompts, replies or tools is written

    def on_event(self, event: ObservabilityEvent) -> None:
        record = dataclasses.asdict(event)
        if not self._previews:
            for name in _PREVIEW_FIELDS:
                if name in record:
                    record[name] = ""
        with open(self._path, self._mode, encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        self._mode = "a"   # always append after the first write


class OTLPHook:
    """OpenTelemetry spans, exported over OTLP (gRPC or HTTP) or to any span exporter.

    One span per agent call (named ``<workflow>.<agent>``), with a child span for each model
    request (``chat <model>``, with the OpenTelemetry GenAI attributes: model, token counts,
    finish reason) and for each tool call (``tool <name>``), and one span per episode step.

    The spans of one ``Workflow`` instance are one trace: their trace ID is the workflow's
    ``trace_id``, and the span ID of an agent call is the ``call_id`` of the reply and of the
    stored messages, so a stored conversation can be found in the trace and the other way round.

    Usage::

        hook = OTLPHook("my-service", endpoint="http://localhost:4317")
        wf = MyWorkflow(observability=hook)

    Parameters
    ----------
    service_name:
        Service name tag applied to all exported spans.
    endpoint:
        OTLP collector endpoint.  Defaults to ``http://localhost:4317`` (gRPC); for
        ``protocol="http"`` use the collector's HTTP address, e.g. ``http://localhost:4318``.
    protocol:
        ``"grpc"`` (default) or ``"http"`` (OTLP over HTTP/protobuf).
    exporter:
        Any OpenTelemetry ``SpanExporter``, instead of OTLP.
    headers:
        Headers sent with every export, e.g. ``{"Authorization": "Basic ..."}`` for a hosted
        platform.  Read them from the environment; do not put keys in code.
    previews:
        ``False`` keeps the text of prompts, replies, tool arguments and tool results out of the
        spans (the first 200 characters of each are exported by default).
    """

    def __init__(
        self,
        service_name: str = "motif-ai",
        endpoint: str = "http://localhost:4317",
        protocol: str = "grpc",
        exporter: Any = None,
        headers: Optional[Dict[str, str]] = None,
        previews: bool = True,
    ) -> None:
        if protocol not in ("grpc", "http"):
            raise ValueError('protocol must be "grpc" or "http"')
        try:
            from opentelemetry import trace
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            from opentelemetry.sdk.trace.id_generator import IdGenerator
            if exporter is None and protocol == "http":
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter)
            elif exporter is None:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                    OTLPSpanExporter)
        except ImportError as exc:
            raise ImportError(
                "OTLPHook requires the OpenTelemetry packages: pip install motif-ai"
            ) from exc

        self._ids = _Ids(IdGenerator)
        provider = TracerProvider(
            resource=Resource.create({"service.name": service_name}), id_generator=self._ids)
        provider.add_span_processor(BatchSpanProcessor(
            exporter if exporter is not None else OTLPSpanExporter(  # pylint: disable=possibly-used-before-assignment
                endpoint=endpoint, headers=headers)))
        self._provider = provider
        # Not made the global provider: a library must not take that over from the application.
        self._tracer = provider.get_tracer("motif-ai")
        self._trace_mod = trace
        self._open_spans: Dict[str, Any] = {}   # span_id → {"span": span}
        self._llm_spans: Dict[str, Dict[int, Any]] = {}   # agent span_id → attempt → span
        self._lock = threading.Lock()
        self._previews = previews

    # -- helpers --------------------------------------------------------------

    def _start(self, name: str, trace_id: str, span_id: str, parent_span_id: str = "") -> Any:
        """Start a span with the trace and span IDs of the event, under its parent if it is open."""
        parent = self._open_spans.get(parent_span_id) if parent_span_id else None
        context = self._trace_mod.set_span_in_context(parent["span"]) if parent else None
        with self._ids.fixed(trace_id, span_id):  # pylint: disable=no-member  (a @contextmanager)
            return self._tracer.start_span(name, context=context)

    def flush(self, timeout_s: float = 10.0) -> bool:
        """Export what is waiting.  Call before the process ends."""
        return self._provider.force_flush(int(timeout_s * 1000))

    def shutdown(self) -> None:
        self._provider.shutdown()

    # -- events ---------------------------------------------------------------

    def on_event(self, event: ObservabilityEvent) -> None:
        with self._lock:
            self._on_event(event)

    def _on_event(self, event: ObservabilityEvent) -> None:
        from opentelemetry.trace import StatusCode

        if isinstance(event, (AgentCallStart, EpisodeStepStart)):
            span_name = (
                f"{event.workflow_name}.{event.agent_name}"
                if isinstance(event, AgentCallStart)
                else f"episode.step.{event.round_number}"
            )
            span = self._start(span_name, event.trace_id, event.span_id, event.parent_span_id)
            self._open_spans[event.span_id] = {"span": span}
            span.set_attribute("agent.name" if isinstance(event, AgentCallStart) else "episode.id",
                               event.agent_name if isinstance(event, AgentCallStart)
                               else event.episode_id)
            if isinstance(event, AgentCallStart):
                span.set_attribute("workflow.name", event.workflow_name)
                if event.prompt_preview and self._previews:
                    span.set_attribute("prompt.preview", event.prompt_preview)
                if event.media:
                    span.set_attribute("prompt.media.count", len(event.media))
                    span.set_attribute("prompt.media.kinds", sorted({m["kind"] for m in event.media}))
            else:
                span.set_attribute("round", event.round_number)

        elif isinstance(event, (AgentCallEnd, EpisodeStepEnd)):
            entry = self._open_spans.pop(event.span_id, None)
            if entry:
                span = entry["span"]
                span.set_attribute("latency_s", event.latency_s)
                if isinstance(event, AgentCallEnd):
                    span.set_attribute("memory_bytes", event.memory_bytes)
                    if event.response_preview and self._previews:
                        span.set_attribute("response.preview", event.response_preview)
                    if event.llm_calls:
                        span.set_attribute("gen_ai.usage.input_tokens", event.prompt_tokens)
                        span.set_attribute("gen_ai.usage.output_tokens", event.completion_tokens)
                        span.set_attribute("llm.calls", event.llm_calls)
                    if event.tool_calls:
                        span.set_attribute("tool.calls", event.tool_calls)
                elif isinstance(event, EpisodeStepEnd):
                    for k, v in event.rewards.items():
                        span.set_attribute(f"reward.{k}", v)
                    span.set_attribute("done", event.done)
                span.end()

        elif isinstance(event, AgentCallError):
            for span in self._llm_spans.pop(event.span_id, {}).values():
                span.set_status(StatusCode.ERROR, event.error_message)
                span.end()
            entry = self._open_spans.pop(event.span_id, None)
            if entry:
                span = entry["span"]
                span.set_status(StatusCode.ERROR, event.error_message)
                span.set_attribute("error.type", event.error_type)
                span.set_attribute("error.message", event.error_message)
                span.end()

        elif isinstance(event, LLMRequestStart):
            span = self._start(f"chat {event.model}", event.trace_id, new_span_id(), event.span_id)
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.request.model", event.model)
            span.set_attribute("url.full", event.endpoint)
            span.set_attribute("attempt", event.attempt)
            self._llm_spans.setdefault(event.span_id, {})[event.attempt] = span

        elif isinstance(event, LLMRequestEnd):
            span = self._llm_spans.get(event.span_id, {}).pop(event.attempt, None)
            if span:
                span.set_attribute("gen_ai.usage.input_tokens", event.prompt_tokens)
                span.set_attribute("gen_ai.usage.output_tokens", event.completion_tokens)
                span.set_attribute("gen_ai.response.finish_reasons", [event.finish_reason])
                span.set_attribute("http.response.status_code", event.status_code)
                span.set_attribute("stream", event.stream)
                if event.ttft_s:
                    span.set_attribute("time_to_first_token_s", event.ttft_s)
                if event.finish_reason in ("length", "content_filter"):
                    span.set_status(StatusCode.ERROR, f"reply cut short ({event.finish_reason})")
                span.end()

        elif isinstance(event, LLMRetry):
            span = self._llm_spans.get(event.span_id, {}).pop(event.attempt, None)
            if span:
                span.add_event("llm_retry", attributes={
                    "status_code": event.status_code, "delay_s": event.delay_s,
                    "reason": event.reason})
                span.set_status(StatusCode.ERROR, event.reason or "retry")
                span.end()

        elif isinstance(event, ToolCallStart):
            span = self._start(f"tool {event.tool_name}", event.trace_id, event.span_id,
                               event.parent_span_id)
            span.set_attribute("tool.name", event.tool_name)
            if self._previews:
                span.set_attribute("tool.arguments", event.arguments_preview)
            self._open_spans[event.span_id] = {"span": span}

        elif isinstance(event, ToolCallEnd):
            entry = self._open_spans.pop(event.span_id, None)
            if entry:
                span = entry["span"]
                span.set_attribute("latency_s", event.latency_s)
                if self._previews:
                    span.set_attribute("tool.result", event.result_preview)
                if event.is_error:
                    span.set_status(StatusCode.ERROR,
                                    event.result_preview if self._previews else "tool error")
                span.end()


class _Ids:
    """OpenTelemetry id generator that can be told which ids the next span takes, so that a
    span has the trace and span IDs motif-ai gave its call."""

    def __new__(cls, base: Any):
        class Ids(base):
            def __init__(self) -> None:
                self._local = threading.local()

            def fixed(self, trace_id: str, span_id: str):
                return _Fixed(self._local, trace_id, span_id)

            def generate_trace_id(self) -> int:
                return getattr(self._local, "trace", None) or int(uuid.uuid4().hex, 16)

            def generate_span_id(self) -> int:
                return getattr(self._local, "span", None) or int(uuid.uuid4().hex[:16], 16)
        return Ids()


class _Fixed:
    def __init__(self, local: Any, trace_id: str, span_id: str) -> None:
        self.local = local
        self.ids = (_as_int(trace_id), _as_int(span_id))

    def __enter__(self) -> None:
        self.local.trace, self.local.span = self.ids

    def __exit__(self, *exc: Any) -> None:
        self.local.trace = self.local.span = None


def _as_int(value: str) -> Optional[int]:
    try:
        return int(value, 16) or None
    except (TypeError, ValueError):
        return None
