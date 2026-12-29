"""Where the SDK reports what it did, for a recorder (the runtime's provenance recorder).

Nothing is recorded unless a recorder is installed with :func:`configure_sink`, which only
``motif-ai run`` does; plain mode keeps ``None`` and every function here returns at once.

The functions are what the SDK calls.  Each one catches every exception: a recorder that fails
never fails or slows a turn beyond the call itself (FR-OBS-03).

Sink contract (what a recorder implements):

``begin_op(workflow, kind, agent, call_id, parent_id, after_id, issue=None, data=()) -> token``
    A turn starts.  ``kind`` is ``send``, ``send_async``, ``stream`` or ``stream_async``; for a
    service-node call it is ``service`` or ``service_async`` and ``agent`` is the node's name.
    ``after_id`` is the last op that returned to the code issuing this one, or ``""``.
    ``issue`` is the :class:`IssueTicket` of a call the runtime issued ahead of time (its
    ``seq`` and ``issued`` time are those of the issue, not of the start), or ``None``.
    ``data`` is the call ids of earlier ops whose results were given to this one as arguments
    (the runtime knows them for code it transformed), or ``()``.
``next_seq() -> int``
    A number for a call that is not issued ahead (the recorder numbers ops in issue order).
``op_cancelled(ticket)``
    An issued call that was cancelled before it started (fail-fast, spec 9.5); optional.
``service_inputs(token, args, kwargs)``
    A service-node call starts: what it was called with (the objects, not copies).
``op_prepared(token, prepared)``
    The turn's :class:`~motif_ai.core.agent_memory.PreparedTurn`, as soon as it exists.
``end_op(token, workflow, response, prepared, call, error, cpu_seconds)``
    The turn ended, with a reply or an error.  ``call`` is the
    :class:`~motif_ai.core.observability.CallContext` (token tally), ``cpu_seconds`` the CPU
    time of the op, or ``None`` when it was not measured.
``state_stored(call_id, usable, recalled, prompt_tokens, completion_tokens, prepared)``
    With early return, the state block arrived after the reply was handed back; ``prepared``
    now holds the node the turn finally wrote.
``on_event(event)``
    Every observability event of a call (model requests, tool calls).
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from typing import Any, Optional

log = logging.getLogger("motif_ai.provenance")

_sink: Any = None


def configure_sink(sink: Any) -> None:
    """Install a recorder (``None`` removes it)."""
    global _sink
    _sink = sink


def current_sink() -> Any:
    return _sink


# -- CPU time of an op (TD-1) -------------------------------------------------------------------
class CpuAccount:
    """CPU seconds of one op, summed over every thread that did work for it."""

    __slots__ = ("seconds", "_lock")

    def __init__(self) -> None:
        self.seconds = 0.0
        self._lock = threading.Lock()

    def add(self, seconds: float) -> None:
        if seconds > 0.0:
            with self._lock:
                self.seconds += seconds


_cpu: "contextvars.ContextVar[Optional[CpuAccount]]" = contextvars.ContextVar(
    "motif_cpu", default=None)


def cpu_account() -> Optional[CpuAccount]:
    """The account of the op this code runs for, or ``None``."""
    return _cpu.get()


def measured(account: CpuAccount, function, args: tuple, kwargs: dict):
    """Run ``function`` and add the CPU time of this thread to ``account``."""
    started = time.thread_time()
    try:
        return function(*args, **kwargs)
    finally:
        account.add(time.thread_time() - started)


class _Steps:
    """Awaits a coroutine one step at a time, adding the CPU time of each step to an account.
    A step runs without interruption on the event loop thread, so the reading is the op's own
    even while other tasks share that thread."""

    __slots__ = ("coro", "account")

    def __init__(self, coro, account: CpuAccount) -> None:
        self.coro = coro
        self.account = account

    def __await__(self):
        coro, account = self.coro, self.account
        _cpu.set(account)                       # in the task's own context
        send_value: Any = None
        throw: Optional[BaseException] = None
        while True:
            started = time.thread_time()
            try:
                if throw is not None:
                    yielded = coro.throw(throw)
                else:
                    yielded = coro.send(send_value)
            except StopIteration as done:
                account.add(time.thread_time() - started)
                return done.value
            except BaseException:
                account.add(time.thread_time() - started)
                raise
            account.add(time.thread_time() - started)
            try:
                send_value = yield yielded
                throw = None
            except BaseException as exc:        # cancelled, or closed: pass it down
                throw, send_value = exc, None


async def cpu_timed(coro, account: CpuAccount):
    """``await`` ``coro`` while counting its CPU time into ``account`` (also for the work it
    sends to the SDK executors, see ``executor._run``)."""
    return await _Steps(coro, account)


# -- what the workflow calls ---------------------------------------------------------------------
class OpToken:
    """What the recorder returned for a turn, plus what the workflow needs at its end."""

    __slots__ = ("sink", "inner", "cpu_start", "account", "call_id", "kind", "waits", "waits_before")

    def __init__(self, sink, inner, cpu_start, account, call_id="", kind="") -> None:
        self.sink, self.inner, self.cpu_start, self.account = sink, inner, cpu_start, account
        self.call_id = call_id
        self.kind = kind
        self.waits: Optional[WaitAccount] = None
        self.waits_before: Optional[WaitAccount] = None


def op_add_cpu(token: Optional[OpToken], seconds: float) -> None:
    """Add CPU seconds spent elsewhere (a worker process) to the op: its CPU time is then the
    time of its own thread plus these."""
    if token is None or seconds <= 0.0:
        return
    token.inner.worker_cpu_s = getattr(token.inner, "worker_cpu_s", 0.0) + seconds   # for the CPU basis
    if token.account is not None:
        token.account.add(seconds)
    elif token.cpu_start is not None:
        token.cpu_start -= seconds


# -- why an op waited (M8a) -----------------------------------------------------------------------
class WaitAccount:
    """Seconds one op spent waiting, by cause (``provider``: a permit of the model's endpoint, ``agent_fifo``:
    an earlier call to the same agent, ``cpu``: a CPU permit).  Only a wait that really blocked is added, so
    an uncontended permit costs nothing."""

    __slots__ = ("seconds", "claimed", "_lock")

    def __init__(self) -> None:
        self.seconds: dict = {}
        self.claimed = False
        self._lock = threading.Lock()

    def add(self, cause: str, seconds: float) -> None:
        with self._lock:
            self.seconds[cause] = self.seconds.get(cause, 0.0) + seconds

    def as_dict(self) -> dict:
        with self._lock:
            return {k: round(v, 6) for k, v in self.seconds.items()}


_waits: "contextvars.ContextVar[Optional[WaitAccount]]" = contextvars.ContextVar(
    "motif_waits", default=None)


def note_wait(cause: str, seconds: float) -> None:
    """Add ``seconds`` of waiting for ``cause`` to the op this code runs for (or the one it is about to start:
    a wait for the agent's turn comes before the op begins).  Does nothing outside the runtime."""
    if _sink is None or seconds <= 0.0:
        return
    account = _waits.get()
    if account is None:
        account = WaitAccount()
        _waits.set(account)
    account.add(cause, seconds)


# -- calls the runtime issues ahead of time (M4b 2b) --------------------------------------------
class IssueTicket:
    """The record of one call issued ahead of time, made when it is issued: its place in the
    order of the program (``seq``) and when it was issued.  ``after_failure`` is set by the
    runtime if an earlier call failed while this one was running."""

    __slots__ = ("seq", "issued", "kind", "workflow", "agent", "after_failure", "claimed")

    def __init__(self, seq: int, kind: str, workflow: str, agent: str) -> None:
        self.seq, self.kind, self.workflow, self.agent = seq, kind, workflow, agent
        self.issued = time.time()
        self.after_failure = False
        self.claimed = False


_issue: "contextvars.ContextVar[Optional[IssueTicket]]" = contextvars.ContextVar(
    "motif_issue_ticket", default=None)


def workflow_label(workflow: Any) -> str:
    """What ops are recorded under: the workflow's ``workflow_id`` (its name for instance 0)."""
    return getattr(workflow, "workflow_id", None) or getattr(workflow, "name", "") or ""


def new_issue(kind: str, workflow: Any, agent: str) -> Optional[IssueTicket]:
    """A ticket for a call about to be issued, or ``None`` when nothing is recorded."""
    sink = _sink
    if sink is None:
        return None
    try:
        return IssueTicket(sink.next_seq(), kind, workflow_label(workflow), agent)
    except Exception:                           # noqa: BLE001
        _failed("issue")
        return None


def bind_issue(ticket: Optional[IssueTicket]) -> None:
    """Make the next op started in this context the one ``ticket`` stands for."""
    _issue.set(ticket)


_data: "contextvars.ContextVar[tuple]" = contextvars.ContextVar("motif_data_from", default=())


def bind_data(call_ids: tuple) -> None:
    """The next op started in this context was given the results of these ops."""
    _data.set(tuple(call_ids))


def op_cancelled(ticket: Optional[IssueTicket]) -> None:
    sink = _sink
    if sink is None or ticket is None:
        return
    try:
        hook = getattr(sink, "op_cancelled", None)
        if hook is not None:
            hook(ticket)
    except Exception:                           # noqa: BLE001
        _failed("cancelled")


# The last op that returned to the code running here (this thread or task): the next op this
# code issues came after it, so it is its ``seq`` parent.  A context of its own per thread of
# control, which is why ops that return in a copy of the caller's context (``send`` runs in one)
# are marked by the caller (``mark_returned``).  Concurrent children of one caller each see the
# caller's value and none sees another's, so ops that overlapped are not linked as sequential.
_last_done: "contextvars.ContextVar[str]" = contextvars.ContextVar("motif_last_done", default="")


def mark_returned(call_id: Optional[str]) -> None:
    """An op returned to the code running here (a no-op unless something is recorded)."""
    if _sink is not None and call_id:
        _last_done.set(call_id)


# The service-node call the running code belongs to: an agent turn or service call made from
# inside a service has it as parent.
_service_op: "contextvars.ContextVar[str]" = contextvars.ContextVar("motif_service_op", default="")


class service_scope:
    """``with service_scope(token):`` makes the ops started inside children of a service call."""

    __slots__ = ("_call_id", "_reset", "_reset_last")

    def __init__(self, token: Optional[OpToken]) -> None:
        self._call_id = token.call_id if token is not None else ""
        self._reset = self._reset_last = None

    def __enter__(self) -> None:
        if self._call_id:
            self._reset = _service_op.set(self._call_id)
            self._reset_last = _last_done.set(self._call_id)    # inside, the service is "before"

    def __exit__(self, *exc) -> None:
        if self._reset is not None:
            _service_op.reset(self._reset)
            _last_done.reset(self._reset_last)


def current_service_op() -> str:
    """The id of the service op the code is running in ('' when it is not in one)."""
    return _service_op.get()


def op_begin(workflow: Any, kind: str, agent: str, call_id: str, parent_id: str = "") -> Optional[OpToken]:
    sink = _sink
    if sink is None:
        return None
    try:
        parent_id = parent_id or _service_op.get()
        ticket = _issue.get()
        if ticket is not None:
            _issue.set(None)                    # one ticket, one op: nested calls are their own
            if ticket.claimed:
                ticket = None
            else:
                ticket.claimed = True
        data = _data.get()
        if data:
            _data.set(())
        inner = sink.begin_op(workflow, kind, agent, call_id, parent_id, _last_done.get(), ticket,
                              data)
        if inner is None:
            return None
        account = _cpu.get() if kind.endswith("async") else None   # async: counted by cpu_timed
        token = OpToken(sink, inner, time.thread_time() if kind in ("send", "service") else None,
                        account, call_id, kind)
        waiting = _waits.get()                  # waits before the op began belong to it; a nested op has its own
        if waiting is None or waiting.claimed:
            token.waits_before, waiting = waiting, WaitAccount()
            _waits.set(waiting)
        waiting.claimed = True
        token.waits = waiting
        return token
    except Exception:                           # noqa: BLE001
        _failed("begin")
        return None


def op_service_inputs(token: Optional[OpToken], args: tuple, kwargs: dict) -> None:
    if token is None:
        return
    try:
        token.sink.service_inputs(token.inner, args, kwargs)
    except Exception:                           # noqa: BLE001
        _failed("service_inputs")


def op_prepared(token: Optional[OpToken], prepared: Any) -> None:
    if token is None or prepared is None:
        return
    try:
        token.sink.op_prepared(token.inner, prepared)
    except Exception:                           # noqa: BLE001
        _failed("prepared")


def op_media(token: Optional[OpToken], media: Any) -> None:
    """The media parts sent with the turn (before its input is reported)."""
    if token is None or not media:
        return
    try:
        token.sink.op_media(token.inner, media)
    except Exception:                           # noqa: BLE001
        _failed("media")


def op_input(token: Optional[OpToken], user_input: str) -> None:
    """The input of a turn that has no memory (a turn with memory reports it in ``op_prepared``)."""
    if token is None:
        return
    try:
        token.sink.op_input(token.inner, user_input)
    except Exception:                           # noqa: BLE001
        _failed("input")


def tool_io(call_id: str, tool_span: str, arguments: Any, result: str, failed: bool) -> None:
    """What a tool was called with and gave back, whole (the events carry only a preview), for a
    replay that answers the call from the record.  ``call_id`` is the agent call that asked."""
    sink = _sink
    if sink is None:
        return
    try:
        sink.tool_io(call_id, tool_span, arguments, result, failed)
    except Exception:                           # noqa: BLE001
        _failed("tool_io")


def store_opened(workflow: Any, store: Any) -> None:
    """A workflow opened (or was given) its memory store: where the store stood, so that a
    replay can fork it as the run first saw it."""
    sink = _sink
    if sink is None:
        return
    try:
        sink.store_opened(workflow, store)
    except Exception:                           # noqa: BLE001
        _failed("store")


def op_end(token: Optional[OpToken], workflow: Any, response: Any = None, prepared: Any = None,
           call: Any = None, error: Optional[BaseException] = None) -> None:
    if token is None:
        return
    try:
        if token.account is not None:
            cpu: Optional[float] = token.account.seconds
        elif token.cpu_start is not None:
            cpu = time.thread_time() - token.cpu_start
        else:
            cpu = None
        if token.waits is not None:
            seconds = token.waits.as_dict()
            if seconds:
                token.inner.waits = seconds
            _waits.set(token.waits_before)      # the next op of this code starts clean
        token.sink.end_op(token.inner, workflow, response, prepared, call, error, cpu)
        if token.kind.startswith("stream"):     # a stream ends in the consumer's own context
            _last_done.set(token.call_id)
    except Exception:                           # noqa: BLE001
        _failed("end")


def op_state_stored(call_id: str, usable: bool, recalled: bool, prompt_tokens: int,
                    completion_tokens: int, prepared: Any = None) -> None:
    sink = _sink
    if sink is None:
        return
    try:
        sink.state_stored(call_id, usable, recalled, prompt_tokens, completion_tokens, prepared)
    except Exception:                           # noqa: BLE001
        _failed("state_stored")


_warned = False


def _failed(where: str) -> None:
    global _warned
    if not _warned:
        _warned = True
        log.warning("the provenance recorder failed in %s; the application is not affected "
                    "(shown once)", where, exc_info=True)
