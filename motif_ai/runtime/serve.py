"""``motif-ai serve``: a workflow as an MCP service, one conversation per client session (FR-SRV-01).

Built on the low-level server of the ``mcp`` package (``mcp.server.lowlevel.Server``), not on
``FastMCP``: the session of each connection, the error results, the transport and the readiness
signal are ours to control.  The existing ``WorkflowMCPServer`` is untouched.

The script is loaded (not run as ``__main__``) inside a run of the runtime, and ``--workflow ATTR``
names what it defines: a function ``make(session) -> Workflow`` (one instance per client session;
it must build ``Workflow(name, ..., instance=session)``), or a ``Workflow`` (one conversation shared
by every client, said so in the readiness line).  The serve process is one run: every session's ops
are in it.  A served call that needs a person (an ``interrupt()``, a tool approval, a pause point or a guardrail
escalation) waits: the tool call stays open, the interrupt is in the run journal (``motif-ai interrupts``, ``motif-ai
answer``, the UI), and other sessions go on.  It ends when an answer arrives, after ``--interrupt-timeout-s``, when the
client cancels or leaves, or when the server drains; the last three fail that call only.  An MCP client can see its own
session's waiting interrupts in the resource ``workflow://<name>/pending`` and, only with ``--allow-mcp-answers``,
answer them with the tool ``motif_answer`` (a client that is a language model could otherwise approve itself).

Sessions are not a security boundary: whoever holds the access token may name any session.
Isolation between users is Agent OS's (FR-SRV-01).
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import os
import signal
import socket
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from motif_ai.core.mcp_server import TOKEN_ENV, _BearerToken, is_loopback_host
from motif_ai.core.tool_runtime import safe_tool_name

log = logging.getLogger("motif_ai.runtime")

PROBE_KEY = "_serve_probe"
MAX_KEY = 100
DEFAULT_MAX_SESSIONS = 64
DEFAULT_IDLE_S = 900.0
DEFAULT_MAX_MESSAGE = 1 << 20
EVENTS_BUFFER = 1000
HEARTBEAT_S = 15.0
PROGRESS_S = 15.0                          # a waiting call tells a client that asked for progress (the default)
PROGRESS_MIN_S, PROGRESS_MAX_S = 1.0, 600.0
ANSWER_TOOL = "motif_answer"
_connection: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "motif_serve_connection", default=None)


class ServeError(Exception):
    """Something `serve` cannot do; ``code`` is the exit status."""

    def __init__(self, message: str, code: int = 2) -> None:
        super().__init__(message)
        self.code = code


class SessionLimit(Exception):
    pass


def check_key(key: Any) -> str:
    """A session key is 1-100 characters without ``/``, ``~`` or control characters (MEMCHG-2)."""
    if not isinstance(key, str) or not 1 <= len(key) <= MAX_KEY:
        raise ValueError(f"session must be a string of 1 to {MAX_KEY} characters")
    if "/" in key or "~" in key or any(ord(c) < 32 or ord(c) == 127 for c in key):
        raise ValueError("session must not contain '/', '~' or control characters")
    return key


@dataclass
class Options:
    attr: str
    transport: str = "sse"
    host: str = "127.0.0.1"
    port: int = 8000
    token: Optional[str] = None
    ready_file: Optional[str] = None
    max_sessions: int = DEFAULT_MAX_SESSIONS
    idle_s: float = DEFAULT_IDLE_S
    max_message: int = DEFAULT_MAX_MESSAGE
    max_ops: Optional[int] = None          # stop (drain, exit 0) after this many ops: a supervisor restarts
    sock: Any = None                       # the listening socket, bound before anything is recorded
    protocol_out: Any = None               # stdio: the real standard output, kept for the protocol
    interrupt_timeout_s: float = 300.0     # how long a call waits for an answer (0: no limit)
    progress_interval_s: float = PROGRESS_S    # how often a waiting call tells a client that asked for progress
    allow_mcp_answers: bool = False        # offer the tool motif_answer
    approve: tuple = ()                    # interrupt points, as `run` takes them
    pause_before: tuple = ()
    pause_after: tuple = ()
    pause_on: tuple = ()


@dataclass
class _Entry:
    wf: Any
    key: str
    inflight: int = 0
    last: float = field(default_factory=time.monotonic)
    connection: bool = False               # made for a connection: closed when it ends


class Sessions:
    """The workflow instances of the live sessions (one event loop; not thread-safe)."""

    def __init__(self, make: Any, shared: Any, max_sessions: int, idle_s: float) -> None:
        self.make, self.shared = make, shared
        self.max, self.idle_s = max_sessions, idle_s
        self.entries: Dict[str, _Entry] = {}
        self.lock = asyncio.Lock()
        self.created = 0
        if shared is not None:
            self.entries["shared"] = _Entry(shared, "shared")

    def _build(self, key: str) -> Any:
        return self.make(key)

    async def acquire(self, key: str, connection: bool = False) -> _Entry:
        if self.shared is not None:
            entry = self.entries["shared"]
        else:
            entry = self.entries.get(key)
            if entry is None:
                async with self.lock:
                    entry = self.entries.get(key)
                    if entry is None:
                        if len(self.entries) >= self.max:
                            raise SessionLimit(f"session limit reached ({self.max} sessions); "
                                               "try again later or use an existing session")
                        entry = await self._create(key, connection)
        entry.inflight += 1
        entry.last = time.monotonic()
        return entry

    async def _create(self, key: str, connection: bool) -> _Entry:
        from motif_ai.core.workflow import Workflow
        wf = await asyncio.to_thread(self._build, key)
        problem = None
        if not isinstance(wf, Workflow):
            problem = f"the factory returned {type(wf).__name__}, not a Workflow"
        elif any(e.wf is wf for e in self.entries.values()):
            problem = "the factory returned a workflow another session already uses"
        elif wf.instance is not None and str(wf.instance) != key:
            problem = (f"the factory built instance {wf.instance!r} for session {key!r}: it must "
                       "create Workflow(name, ..., instance=session)")
        if problem is not None:
            if isinstance(wf, Workflow):
                await asyncio.to_thread(_close, wf)
            raise ServeError(problem, 5)
        entry = _Entry(wf, key, connection=connection)
        self.entries[key] = entry
        self.created += 1
        log.info("session %s opened (%d live)", key, len(self.entries))
        return entry

    def release(self, entry: _Entry) -> None:
        entry.inflight -= 1
        entry.last = time.monotonic()

    async def drop(self, key: str) -> None:
        """Close a connection's own session once its calls are done."""
        async with self.lock:
            entry = self.entries.get(key)
            if entry is None or entry.inflight or not entry.connection:
                return
            del self.entries[key]
            await asyncio.to_thread(_close, entry.wf)

    async def reap(self) -> int:
        """Close the sessions idle for ``idle_s`` with nothing in flight."""
        if self.shared is not None:
            return 0
        now, closed = time.monotonic(), 0
        async with self.lock:
            for key, entry in list(self.entries.items()):
                if entry.inflight == 0 and now - entry.last >= self.idle_s:
                    del self.entries[key]
                    await asyncio.to_thread(_close, entry.wf)
                    log.info("session %s closed (idle %.0f s)", key, now - entry.last)
                    closed += 1
        return closed

    async def reap_loop(self) -> None:
        interval = max(1.0, min(30.0, self.idle_s / 4))
        while True:
            await asyncio.sleep(interval)
            try:
                await self.reap()
            except Exception:                                   # noqa: BLE001
                log.exception("closing idle sessions failed")

    def inflight(self) -> int:
        return sum(e.inflight for e in self.entries.values())

    async def close_all(self) -> None:
        async with self.lock:
            entries, self.entries = list(self.entries.values()), {}
        for entry in entries:
            if entry.wf is not self.shared:                      # a shared workflow is the script's
                await asyncio.to_thread(_close, entry.wf)


def _close(wf: Any) -> None:
    try:
        wf.close_sync()
    except Exception:                                           # noqa: BLE001
        log.warning("closing workflow %s failed", getattr(wf, "name", "?"), exc_info=True)


def _surface(wf: Any) -> Dict[str, Any]:
    """What the server offers, read from one workflow: tool name -> (agent, description)."""
    tools: Dict[str, Any] = {}
    for agent_name, state in wf.agent_states.items():
        safe = safe_tool_name(agent_name)
        if safe in tools:
            raise ServeError(f"Agents {tools[safe][0]!r} and {agent_name!r} would both be served "
                             f"as the tool {safe!r}; rename one")
        if safe == ANSWER_TOOL:
            raise ServeError(f"the agent {agent_name!r} would be served as {ANSWER_TOOL!r}, the name "
                             "of the answer tool; rename it")
        description = (state.agent.system_prompt or state.agent.role
                       or f"Send a message to the '{agent_name}' agent.")
        tools[safe] = (agent_name, description)
    return {"name": wf.name, "tools": tools}


def _text(message: str, error: bool = False):
    from mcp import types
    return types.CallToolResult(content=[types.TextContent(type="text", text=message)],
                                isError=error)


class Service:
    """The MCP server (low-level) and the state it shares with its transports."""

    def __init__(self, sessions: Sessions, surface: Dict[str, Any], options: Options,
                 redact: Any, controller: Any = None) -> None:
        from mcp import types
        from mcp.server.lowlevel import Server
        from mcp.server.lowlevel.helper_types import ReadResourceContents
        self.sessions, self.surface, self.options, self.redact = sessions, surface, options, redact
        self.draining = False
        self.controller = controller                # answers interrupts (mode "serve"), None in unit tests
        self.progress_s = options.progress_interval_s
        self.uvicorn: Any = None
        self.per_client = sessions.shared is None
        wf_name = surface["name"]
        instructions = (f"motif-ai workflow '{wf_name}': one tool per agent "
                        f"({', '.join(surface['tools'])}). Send {{\"message\": ...}} and receive "
                        "the reply. " + ("Each connection has its own conversation; pass "
                                         "\"session\" to name one explicitly (reconnecting with the "
                                         "same name resumes it)." if self.per_client else
                                         "All clients share one conversation."))
        self.server = Server(wf_name, instructions=instructions)
        properties: Dict[str, Any] = {"message": {"type": "string"}}
        if self.per_client:
            properties["session"] = {"type": "string", "minLength": 1, "maxLength": MAX_KEY}
        schema = {"type": "object", "properties": properties, "required": ["message"],
                  "additionalProperties": False}
        tool_list = [types.Tool(name=name, description=description, inputSchema=schema)
                     for name, (_, description) in surface["tools"].items()]
        if options.allow_mcp_answers:
            answer_props: Dict[str, Any] = {"key": {"type": "string", "minLength": 1, "maxLength": 500},
                                            "answer": {}}
            if self.per_client:
                answer_props["session"] = {"type": "string", "minLength": 1, "maxLength": MAX_KEY}
            tool_list.append(types.Tool(
                name=ANSWER_TOOL, description="Answer an interrupt a call of this session is waiting on "
                "(see the resource 'pending'). A tool approval takes \"approve\", \"reject\", or "
                "{\"action\": \"edit\", \"value\": {...arguments}}.",
                inputSchema={"type": "object", "properties": answer_props, "required": ["key", "answer"],
                             "additionalProperties": False}))
        service = self

        @self.server.list_tools()
        async def _list_tools():
            return tool_list

        @self.server.call_tool()
        async def _call_tool(name: str, arguments: Dict[str, Any]):
            if name == ANSWER_TOOL and options.allow_mcp_answers:
                return await service.answer(arguments)
            return await service.call(name, arguments, progress=service._progress_sender())

        @self.server.list_resources()
        async def _list_resources():
            out = [types.Resource(uri=f"workflow://{wf_name}/beliefs", name="beliefs",
                                  description=f"Belief state of the '{wf_name}' workflow "
                                              "(this connection's session).",
                                  mimeType="application/json"),
                   types.Resource(uri=f"workflow://{wf_name}/pending", name="pending",
                                  description="Interrupts calls of this connection's session are waiting "
                                              "for an answer to (payloads redacted). Add ?session=KEY "
                                              "to read another session's.",
                                  mimeType="application/json")]
            for _, (agent, _) in surface["tools"].items():
                out.append(types.Resource(
                    uri=f"workflow://{wf_name}/agents/{agent}/history", name=f"{agent}-history",
                    description=f"Conversation history of the '{agent}' agent.",
                    mimeType="application/json"))
            return out

        @self.server.read_resource()
        async def _read_resource(uri):
            text = await service.read(str(uri))
            return [ReadResourceContents(content=text, mime_type="application/json")]

    # -- calls ---------------------------------------------------------------------------------
    def _session_key(self, arguments: Dict[str, Any]) -> str:
        explicit = arguments.get("session") if self.per_client else None
        if explicit is not None:
            return check_key(explicit)
        return _connection.get() or uuid.uuid4().hex

    def _progress_sender(self):
        """``send(progress, message)`` for the request being handled when its client asked for progress
        (a progress token), else None."""
        try:
            ctx = self.server.request_context
        except LookupError:
            return None
        token = getattr(getattr(ctx, "meta", None), "progressToken", None)
        if token is None:
            return None

        async def send(progress: float, message: str) -> None:
            await ctx.session.send_progress_notification(token, progress, message=message,
                                                         related_request_id=ctx.request_id)
        return send

    async def _tell_progress(self, scope, send) -> None:
        """While the call waits for an answer, say so every ``progress_s`` (the key and what is asked, never
        the payload), so a client with an idle timeout keeps waiting and a model knows why it is slow."""
        tick = 0
        while True:
            await asyncio.sleep(self.progress_s)
            rows = self.controller.waiting_in(scope) if self.controller is not None else []
            if not rows:
                continue
            tick += 1
            first = rows[0]
            more = f" (+{len(rows) - 1} more)" if len(rows) > 1 else ""
            try:
                await send(tick, f"waiting for an answer: key {first.key} ({first.label()}){more}")
            except Exception:                                   # noqa: BLE001 - the client may be gone
                return

    async def call(self, name: str, arguments: Dict[str, Any], progress: Any = None):
        from motif_ai.core.exceptions import PolicyViolationError
        from motif_ai.runtime.hitl import CallScope, current_call
        tool = self.surface["tools"].get(name)
        if tool is None:
            return _text(f"unknown tool {name!r}", True)
        if self.draining:
            return _text("the server is shutting down and takes no new calls", True)
        message = arguments.get("message")
        if not isinstance(message, str):
            return _text("message must be a string", True)
        if len(message.encode("utf-8")) > self.options.max_message:
            return _text(f"message is larger than the limit of {self.options.max_message} bytes", True)
        try:
            key = self._session_key(arguments)
            entry = await self.sessions.acquire(key, connection=key == _connection.get())
        except (ValueError, SessionLimit) as exc:
            return _text(str(exc), True)
        except ServeError as exc:
            log.error("serve: %s", exc)
            return _text(str(exc), True)
        scope = CallScope(entry.key)
        bound = current_call.set(scope)
        pump = (asyncio.create_task(self._tell_progress(scope, progress))
                if progress is not None and self.controller is not None else None)
        try:
            reply = await entry.wf.send_async(tool[0], message)
            return _text(reply.content)
        except PolicyViolationError as exc:
            log.warning("serve: policy violation: %s", exc)
            return _text(f"PolicyViolationError: {exc}", True)
        except Exception as exc:                                # noqa: BLE001
            log.warning("serve: call to %s in session %s failed: %s: %s", tool[0], entry.key,
                        type(exc).__name__, exc)
            return _text(f"{type(exc).__name__}: {exc}", True)
        finally:
            scope.cancel.set()                     # cancelled, or done: nothing of this call waits any longer
            if pump is not None:
                pump.cancel()
            current_call.reset(bound)
            self.sessions.release(entry)

    # -- answers from the client (opt-in) --------------------------------------------------------
    async def answer(self, arguments: Dict[str, Any]):
        from motif_ai.runtime import answers
        key = arguments.get("key")
        if not isinstance(key, str) or "answer" not in arguments:
            return _text("key (text) and answer are required", True)
        try:
            session = self._session_key(arguments)
        except ValueError as exc:
            return _text(str(exc), True)
        controller = self.controller
        entry = controller.waiting.get(key) if controller is not None else None
        if entry is None or (self.per_client and entry.session != session):
            return _text(f"no call of session {session!r} is waiting on {key!r}", True)
        try:
            answers.check_answer(entry.payload, arguments["answer"])
            await asyncio.to_thread(answers.post, controller.answers_dir, key, arguments["answer"], "mcp")
        except answers.AnswerError as exc:
            return _text(str(exc), True)
        return _text(f"answered {key!r}")

    def _pending_of(self, uri: str, prefix: str) -> Optional[Any]:
        """The session a ``pending`` address names: ``None`` when the address is not the pending resource,
        ``""`` for this connection's own, else the key after ``?session=`` (checked as a session key).  Anyone
        with the access token may name any session, as with the ``session`` argument of a call."""
        base, _, query = uri.partition("?")
        if base != prefix + "pending":
            return None
        if not query:
            return ""
        from urllib.parse import parse_qs
        found = parse_qs(query, keep_blank_values=True, strict_parsing=False)
        if set(found) != {"session"} or len(found["session"]) != 1:
            raise ValueError("the pending resource takes one optional query: ?session=KEY")
        if not self.per_client:
            raise ValueError("this service has one shared conversation: there are no sessions to name")
        return check_key(found["session"][0])

    async def read(self, uri: str) -> str:
        prefix = f"workflow://{self.surface['name']}/"
        named = self._pending_of(uri, prefix)
        if named:                                    # a session named by the address: nothing of ours to open
            return json.dumps(self.pending(named), indent=2, default=str)
        key = _connection.get() or uuid.uuid4().hex
        entry = await self.sessions.acquire(key, connection=True)
        try:
            wf = entry.wf
            if uri == prefix + "beliefs":
                return json.dumps(wf.beliefs.snapshot(), indent=2, default=str)
            if named == "":
                return json.dumps(self.pending(key if self.per_client else None), indent=2, default=str)
            for _, (agent, _) in self.surface["tools"].items():
                if uri == f"{prefix}agents/{agent}/history":
                    return json.dumps([{"role": m.role, "content": m.content}
                                       for m in wf.get_history(agent)], indent=2)
            raise ValueError(f"unknown resource {uri}")
        finally:
            self.sessions.release(entry)

    def pending(self, session: Optional[str]) -> list:
        """What the calls of ``session`` (all of them when None) wait for; payloads redacted."""
        out = []
        now = time.monotonic()
        for w in (self.controller.waiting_for(session) if self.controller is not None else []):
            payload = w.payload if isinstance(w.payload, dict) else {}
            row = {"key": w.key, "kind": w.kind(), "waiting_s": round(now - w.since, 1)}
            if w.kind() == "approval":
                row.update(agent=payload.get("agent"), tool=payload.get("tool"),
                           arguments=self.redact(payload.get("arguments")))
            else:
                row["payload"] = self.redact(w.payload)
            out.append(row)
        return out

    # -- the events endpoint (SSE only) ---------------------------------------------------------
    async def events(self, request):
        from starlette.responses import JSONResponse, StreamingResponse
        from motif_ai import events
        kinds = request.query_params.get("kinds")
        session = request.query_params.get("session")
        workflow = None
        if session is not None:
            entry = self.sessions.entries.get("shared" if not self.per_client else session)
            if entry is None:
                return JSONResponse({"error": f"unknown session {session!r}"}, status_code=404)
            workflow = entry.wf.workflow_id
        queue: "asyncio.Queue" = asyncio.Queue(EVENTS_BUFFER)
        loop = asyncio.get_running_loop()
        state = {"dropped": 0}

        def put(event):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                state["dropped"] += 1

        def deliver(event):                                     # on the subscriber's own thread
            loop.call_soon_threadsafe(put, event)
        try:
            sub = events.subscribe(deliver, kinds.split(",") if kinds else None, workflow=workflow)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        redact = self.redact

        async def stream():
            try:
                yield ": open\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), HEARTBEAT_S)
                    except asyncio.TimeoutError:
                        if self.draining:
                            return
                        yield ": keep-alive\n\n"
                        continue
                    if state["dropped"]:
                        gap = events._gap(state["dropped"])      # noqa: SLF001 - same package
                        state["dropped"] = 0
                        yield _sse(gap, redact)
                    yield _sse(event, redact)
            finally:
                sub.close(drain=False)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})


def _sse(event: Dict[str, Any], redact: Any) -> str:
    body = json.dumps({**event, "data": redact(event["data"])}, default=str)
    return f"id: {event['seq']}\nevent: {event['kind']}\ndata: {body}\n\n"


# -- transports -----------------------------------------------------------------------------------
def _sse_app(service: Service, options: Options):
    from mcp.server.sse import SseServerTransport
    from mcp.server.transport_security import TransportSecuritySettings
    from starlette.applications import Starlette
    from starlette.responses import Response
    from starlette.routing import Mount, Route
    security = None
    if is_loopback_host(options.host):                  # FastMCP did this; the low level does not
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
            allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"])
    sse = SseServerTransport("/messages/", security_settings=security)
    server = service.server

    async def handle_sse(request):
        token = _connection.set(uuid.uuid4().hex)
        key = _connection.get()
        try:
            async with sse.connect_sse(request.scope, request.receive, request._send) as streams:  # noqa: SLF001
                await server.run(streams[0], streams[1], server.create_initialization_options())
        finally:
            _connection.reset(token)
            await _guarded(service.sessions.drop(key))
        return Response()

    app = Starlette(routes=[Route("/sse", endpoint=handle_sse, methods=["GET"]),
                            Mount("/messages/", app=sse.handle_post_message),
                            Route("/events", endpoint=service.events, methods=["GET"])])
    return _BearerToken(app, options.token) if options.token else app


async def _guarded(awaitable) -> None:
    try:
        await awaitable
    except Exception:                                           # noqa: BLE001
        log.exception("serve: closing a session failed")


async def _run_sse(service: Service, options: Options, ready) -> None:
    import uvicorn

    class _Server(uvicorn.Server):
        @contextlib.contextmanager
        def capture_signals(self):                              # the runtime owns the signals
            yield

    config = uvicorn.Config(_sse_app(service, options), log_level="warning", lifespan="off",
                            access_log=False, timeout_graceful_shutdown=2, ws="none")
    server = _Server(config)
    service.uvicorn = server
    task = asyncio.create_task(server.serve(sockets=[options.sock]))
    while not server.started and not task.done():
        await asyncio.sleep(0.02)
    if not task.done():
        ready()
    await task


async def _run_stdio(service: Service, ready) -> None:
    import io
    import anyio
    from mcp.server.stdio import stdio_server
    key = uuid.uuid4().hex
    token = _connection.set(key)
    try:
        out = anyio.wrap_file(io.TextIOWrapper(service.options.protocol_out.buffer, encoding="utf-8"))
        async with stdio_server(stdout=out) as (read, write):
            ready()
            await service.server.run(read, write, service.server.create_initialization_options())
    finally:
        _connection.reset(token)
        await _guarded(service.sessions.drop(key))


def _ready_line(options: Options, run_id: str, per_client: bool,
                max_inflight: Optional[int] = None) -> Dict[str, Any]:
    host, port = options.host, options.port
    if options.sock is not None:
        port = options.sock.getsockname()[1]
    out = {"event": "ready", "transport": options.transport, "pid": os.getpid(), "run_id": run_id,
           "sessions": "per-client" if per_client else "shared", "max_ops": options.max_ops,
           "max_inflight": max_inflight}
    if options.transport == "sse":
        out.update(host=host, port=port, url=f"http://{host if ':' not in host else '[' + host + ']'}:{port}/sse")
    return out


def _announce(line: Dict[str, Any], options: Options) -> None:
    text = json.dumps(line) + "\n"
    os.write(2 if options.transport == "stdio" else 1, text.encode("utf-8"))
    if options.ready_file:
        tmp = f"{options.ready_file}.{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, options.ready_file)


# -- the entry the launcher runs ----------------------------------------------------------------
class Entry:
    """What ``run_application(entry=...)`` calls: ``check(config)`` before the run is recorded,
    then ``entry(ctx, load)``."""

    def __init__(self, options: Options) -> None:
        self.options = options
        self.forced = False                  # calls were cancelled: threads may still be working

    def check(self, config) -> None:
        """Nothing a configuration can ask for is refused: interrupt points wait for an answer."""

    def __call__(self, ctx, load) -> None:
        from motif_ai.runtime.redact import build_redactor
        options = self.options
        if options.transport == "stdio":         # the application's prints must not enter the protocol
            options.protocol_out, sys.stdout = sys.stdout, sys.stderr
        namespace = load("__motif_serve__")
        target = namespace.get(options.attr)
        if target is None:
            _fail(f"{ctx.script} defines no {options.attr!r} (--workflow)")
        from motif_ai.core.workflow import Workflow
        shared = target if isinstance(target, Workflow) else None
        if shared is None and not callable(target):
            _fail(f"{options.attr!r} is a {type(target).__name__}: it must be a Workflow or a "
                  "function make(session) that returns one")
        redact = build_redactor(ctx.config.redact_patterns, os.environ).redact
        try:
            code = asyncio.run(self._main(ctx, target, shared, redact))
        except ServeError as exc:
            _fail(str(exc), exc.code)
        if code is not None:
            self.forced = True
            from motif_ai.runtime.launcher import _SignalExit
            raise _SignalExit(code)

    @staticmethod
    def _limit(options: Options, loop, stop, hits):
        """With ``--max-ops``: count finished ops (a ``gap`` counts what a slow count missed) and
        start the clean stop when the limit is reached; the signal-free path of the same drain."""
        if options.max_ops is None:
            return None
        from motif_ai import events
        seen = {"n": 0}

        def count(event) -> None:
            seen["n"] += event["data"].get("dropped", 1) if event["kind"] == "gap" else 1
            if seen["n"] >= options.max_ops and not hits["limit"]:
                hits["limit"] = True
                log.info("serve: --max-ops %d reached, stopping", options.max_ops)
                loop.call_soon_threadsafe(stop.set)
        return events.subscribe(count, ["op.finished"])

    async def _main(self, ctx, target, shared, redact) -> Optional[int]:
        options = self.options
        sessions = Sessions(target if shared is None else None, shared, options.max_sessions,
                            options.idle_s)
        if shared is None:                                       # read the surface once, up front
            probe = await asyncio.to_thread(target, PROBE_KEY)
            try:
                surface = _surface(probe)
            finally:
                await asyncio.to_thread(_close, probe)
        else:
            surface = _surface(shared)
        from motif_ai.core import interrupts
        controller = getattr(interrupts, "_controller", None)
        if getattr(controller, "mode", None) != "serve":
            raise ServeError("the run has no controller for served interrupts", 5)
        service = Service(sessions, surface, options, redact, controller)
        ctx.store.set_run_note(ctx.identity.run_id, "served", {
            "attr": options.attr, "transport": options.transport,
            "sessions": "per-client" if service.per_client else "shared"})
        loop = asyncio.get_running_loop()
        stop = asyncio.Event()
        hits = {"n": 0, "signum": 0, "limit": False}

        def on_signal(signum, frame=None):
            hits["n"] += 1
            hits["signum"] = hits["signum"] or signum
            loop.call_soon_threadsafe(stop.set)
        previous = _hook_signals(on_signal)
        counter = self._limit(options, loop, stop, hits)

        def ready() -> None:
            log.info("serve: model calls in flight are capped at %d per process (runtime.max_inflight; "
                     "BM-20: raise it for more concurrent sessions, about 75 KB per thread)",
                     ctx.config.max_inflight)
            _announce(_ready_line(options, ctx.identity.run_id, service.per_client,
                                  ctx.config.max_inflight), options)
        transport = asyncio.create_task(_run_sse(service, options, ready) if options.transport == "sse"
                                        else _run_stdio(service, ready))
        reaper = asyncio.create_task(sessions.reap_loop())
        waiter = asyncio.create_task(stop.wait())
        forced = False
        try:
            await asyncio.wait({transport, waiter}, return_when=asyncio.FIRST_COMPLETED)
            if transport.done():                                 # stdin closed, or the server failed
                transport.result()
                return None
            service.draining = True                              # drain: no new calls, finish those
            controller.drain.set()                               # and a call waiting for a person ends
            grace = ctx.config.shutdown_grace_s
            deadline = time.monotonic() + grace
            log.info("serve: stopping, %d call(s) in flight (grace %.0f s)", sessions.inflight(), grace)
            while sessions.inflight() and time.monotonic() < deadline and hits["n"] < 2:
                await asyncio.sleep(0.05)
            forced = sessions.inflight() > 0
            if forced:
                log.warning("serve: %d call(s) cancelled after the grace period", sessions.inflight())
            await _stop_transport(service, options, transport)
        finally:
            _restore_signals(previous)
            if counter is not None:
                counter.close(drain=False)
            for task in (reaper, waiter, transport):
                if not task.done():
                    task.cancel()
            await asyncio.gather(reaper, waiter, transport, return_exceptions=True)
            await sessions.close_all()
        return (hits["signum"] or int(signal.SIGTERM)) if forced else None


async def _stop_transport(service: Service, options: Options, transport) -> None:
    if options.transport == "sse":
        service.uvicorn.should_exit = True
        try:
            await asyncio.wait_for(asyncio.shield(transport), 5.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            service.uvicorn.force_exit = True
            transport.cancel()
    else:
        transport.cancel()
    await asyncio.gather(transport, return_exceptions=True)


def _hook_signals(handler) -> Dict[int, Any]:
    previous: Dict[int, Any] = {}
    for name in ("SIGINT", "SIGTERM"):
        signum = getattr(signal, name, None)
        if signum is not None:
            try:
                previous[signum] = signal.signal(signum, handler)
            except ValueError:                                   # not the main thread
                pass
    return previous


def _restore_signals(previous: Dict[int, Any]) -> None:
    for signum, handler in previous.items():
        try:
            signal.signal(signum, handler)
        except (ValueError, OSError):
            pass


def _fail(message: str, code: int = 2) -> None:
    print(f"motif-ai: serve: {message}", file=sys.stderr)
    raise SystemExit(code)


# -- the command ---------------------------------------------------------------------------------
def prepare(options: Options, env=None) -> None:
    """Everything that can be refused before a run is recorded (exit status 2): the packages, the
    attribute name, the token and the bind.  Leaves the listening socket in ``options.sock``."""
    environment = os.environ if env is None else env
    if options.transport not in ("stdio", "sse"):
        raise ServeError("--transport is stdio or sse")
    if not options.attr.isidentifier():
        raise ServeError(f"--workflow {options.attr!r} is not a name defined by the script")
    if options.max_sessions < 1 or options.idle_s <= 0 or options.max_message < 1:
        raise ServeError("--max-sessions, --session-idle-s and --max-message-bytes must be positive")
    if options.max_ops is not None and options.max_ops < 1:
        raise ServeError("--max-ops must be at least 1")
    if options.interrupt_timeout_s < 0:
        raise ServeError("--interrupt-timeout-s must not be negative")
    if not PROGRESS_MIN_S <= options.progress_interval_s <= PROGRESS_MAX_S:
        raise ServeError(f"--progress-interval-s must be from {PROGRESS_MIN_S:g} to {PROGRESS_MAX_S:g} seconds")
    try:
        import mcp  # noqa: F401
        import uvicorn  # noqa: F401
        import starlette  # noqa: F401
    except ImportError as exc:
        raise ServeError(f"serve needs the mcp package and uvicorn ({exc.name} is missing): "
                         "pip install 'mcp>=1.0,<2' uvicorn") from None
    if options.transport != "sse":
        return
    if not 0 <= options.port <= 65535:
        raise ServeError("--port must be between 0 and 65535")
    if options.token is None:
        options.token = environment.get(TOKEN_ENV) or None
    if options.token is None and not is_loopback_host(options.host):
        raise ServeError(f"refusing to serve on {options.host!r} without an access token: anyone "
                         f"who can reach the port could run this workflow. Set a token in an "
                         f"environment variable and pass --token-env VAR (or set {TOKEN_ENV}), or "
                         "bind 127.0.0.1")
    family = socket.AF_INET6 if ":" in options.host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((options.host, options.port))
        sock.listen(128)
    except OSError as exc:
        sock.close()
        raise ServeError(f"cannot listen on {options.host}:{options.port}: {exc}") from None
    sock.setblocking(False)
    options.sock = sock


def serve_application(script: str, options: Options, *, config_file: Optional[str] = None,
                      print_level: str = "warn") -> int:
    from motif_ai.runtime.launcher import Hitl, run_application
    entry = Entry(options)
    try:
        code = run_application(script, [], config_file=config_file, print_level=print_level,
                               hitl=Hitl(mode="serve", approve=options.approve,
                                         pause_before=options.pause_before,
                                         pause_after=options.pause_after, pause_on=options.pause_on,
                                         serve_timeout_s=options.interrupt_timeout_s),
                               entry=entry)
    finally:
        if options.sock is not None:
            options.sock.close()
    if entry.forced:
        # Calls were cancelled after the grace period, but a model or tool call running in a
        # thread cannot be cancelled and Python would wait for it to finish.  The run is already
        # recorded and the store closed; leave now, as the launcher does on a second signal.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code
