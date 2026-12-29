"""What answers the interrupts of a run under ``motif-ai run`` / ``resume`` (FR-HITL-01, -03, -07).

``Controller.obtain(key, payload)`` is called by the interrupt op (``core/interrupts.py``) when no
recorded answer exists.  It returns, in order:

1. the value given with ``--input KEY=JSON``;
2. a rejection (``HumanRejectedError``) for a key the resume was told to reject (``--reject-rest``);
3. in ``interactive`` mode, what a person types (one prompt at a time, the other work goes on);
4. otherwise it writes a ``P`` record (key and raw payload) to the run journal and raises
   ``RunSuspended``: the run ends ``suspended``, exit status 7, and ``resume`` supplies the answer.

``refuse`` (used by ``serve``, which cannot suspend) raises ``InterruptRequired`` at once: the call
that needed an answer fails and the server stays up.

``serve`` (used by ``motif-ai serve``, M8b) waits like ``ui`` but never suspends: the served turn that needs an answer
stays open until one arrives in the mailbox (``motif-ai answer``, the UI, or the opt-in ``motif_answer`` tool), the
time is up, the client cancels or goes away, or the server drains.  Then that call fails with ``InterruptRequired``
(the interrupt is expired, not resumable) and the server stays up; other sessions are never blocked.

``--hitl auto`` (the default) is ``interactive`` on a terminal and ``suspend`` otherwise.  ``ui`` waits for an
answer left in the run's mailbox (``motif-ai ui`` or ``motif-ai answer``, see :mod:`motif_ai.runtime.answers`) for
``hitl.ui_timeout_s`` seconds (the other ops go on), then suspends like ``suspend``: nothing is lost.
"""

from __future__ import annotations

import contextvars
import json
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from motif_ai.core.exceptions import HumanRejectedError, InterruptRequired
from motif_ai.core.interrupts import RunSuspended
from motif_ai.runtime import answers, codec

MODES = ("auto", "interactive", "suspend", "ui", "refuse", "serve")
POLL_S = 0.25


class CallScope:
    """One served call: its session and a flag the server sets when the client cancels or goes away.  ``serve``
    binds it in a context variable around the call, so a wait for an answer made anywhere under that call (the
    context is copied into every task and worker thread the call starts) can see it."""

    __slots__ = ("session", "cancel")

    def __init__(self, session: Optional[str]) -> None:
        self.session = session
        self.cancel = threading.Event()


current_call: "contextvars.ContextVar[Optional[CallScope]]" = contextvars.ContextVar(
    "motif_serve_call", default=None)


def served_interrupt_ended(key: str, payload: Any, reason: str) -> InterruptRequired:
    """What a served call fails with when its wait for an answer ends without one: an ``InterruptRequired`` that
    says why (the interrupt is expired, not resumable)."""
    exc = InterruptRequired(key, payload)
    exc.args = (f"interrupt {key!r} was not answered: {reason}",)
    exc.reason = reason                                 # type: ignore[attr-defined]
    return exc


class Waiting:
    """An interrupt a served call is waiting on (what the pending resource and ``motif_answer`` look at)."""

    __slots__ = ("key", "payload", "scope", "since")

    def __init__(self, key: str, payload: Any, scope: Optional[CallScope]) -> None:
        self.key, self.payload, self.scope, self.since = key, payload, scope, time.monotonic()

    @property
    def session(self) -> Optional[str]:
        return self.scope.session if self.scope is not None else None

    def kind(self) -> str:
        return "approval" if isinstance(self.payload, dict) and self.payload.get("approval") else "interrupt"

    def label(self) -> str:
        if self.kind() == "approval":
            return f"approval of {self.payload.get('tool', '?')} by {self.payload.get('agent', '?')}"
        return "an answer"


def resolve_mode(mode: str) -> str:
    if mode == "auto":
        return "interactive" if (sys.stdin is not None and sys.stdin.isatty()) else "suspend"
    return mode


class Controller:
    def __init__(self, mode: str, inputs: Optional[Dict[str, Any]] = None, journal: Any = None,
                 redact: Any = None, reject: Optional[Set[str]] = None, answers_dir: Optional[str] = None,
                 ui_timeout_s: int = 3600, inbox_dir: Optional[str] = None,
                 serve_timeout_s: float = 300.0) -> None:
        self.mode = resolve_mode(mode)
        self.inputs: Dict[str, Any] = dict(inputs or {})
        self.journal = journal
        self.redact = redact or (lambda value: value)
        self.reject: Set[str] = set(reject or ())
        self.pending: Dict[str, Any] = {}              # raised and not answered, by key
        self.used: Set[str] = set()
        self._prompt = threading.Lock()                # one prompt at a time
        self.answers_dir = answers_dir                 # the mailbox: answers left by `answer` or the UI
        self.inbox_dir = inbox_dir                     # a resume: the mailbox of the run being resumed
        self.ui_timeout_s = ui_timeout_s
        self.serve_timeout_s = serve_timeout_s
        self.stop = threading.Event()                  # the run is ending: stop waiting
        self.drain = threading.Event()                 # serve: the server is shutting down: stop waiting
        self.waiting: Dict[str, Waiting] = {}          # serve: the interrupts calls are waiting on, by key
        self._waiting_lock = threading.Lock()

    def obtain(self, key: str, payload: Any) -> Any:
        if key in self.inputs:
            self.used.add(key)
            answers.discard(self.answers_dir, key)        # an answer from a mailbox is used once
            answers.discard(self.inbox_dir, key)
            return self.inputs[key]
        if key in self.reject:
            raise HumanRejectedError(f"interrupt {key!r} was rejected (--reject-rest)", key=key)
        if self.mode == "interactive":
            answered, value = self._ask(key, payload)
            if answered:
                return value
        if self.mode == "ui":
            found, value = self._wait_for_answer(key, payload)
            if found:
                return value
        if self.mode == "serve":
            return self._serve_wait(key, payload)
        if self.mode == "refuse":                       # nobody can answer: nobody can answer, nothing may hang
            raise InterruptRequired(key, payload)
        return self._suspend(key, payload)

    def _ask(self, key: str, payload: Any):
        with self._prompt:
            shown = json.dumps(self.redact(payload), default=str)
            sys.stderr.write(f"[interrupt {key}] {shown}\nanswer (JSON) > ")
            sys.stderr.flush()
            line = sys.stdin.readline() if sys.stdin is not None else ""
        if not line:
            return False, None
        try:
            return True, json.loads(line)
        except ValueError:
            return True, line.strip()

    def _journal_pending(self, key: str, payload: Any) -> None:
        if self.journal is not None and not self.journal.failed:
            try:
                self.journal.write({"t": "P", "key": key, "payload": codec.encode(payload)})
            except Exception:                           # noqa: BLE001 - the question still stands
                pass

    def _await(self, key: str, payload: Any, timeout_s: float, cancel: Optional[threading.Event] = None
               ) -> Tuple[str, Any]:
        """Poll the mailbox for ``key``: ``("answered", value)``, or ``("timeout" | "stopped" | "drained" |
        "cancelled", None)``.  A bad answer is refused and the wait goes on."""
        self.pending[key] = payload
        limit = None if timeout_s <= 0 else time.monotonic() + timeout_s
        try:
            while True:
                if self.stop.is_set():
                    return "stopped", None
                if self.drain.is_set():
                    return "drained", None
                if cancel is not None and cancel.is_set():
                    return "cancelled", None
                got = answers.read(self.answers_dir, key)
                if got is not None:
                    value, source = got
                    try:
                        answers.check_answer(payload, value)
                    except answers.AnswerError as exc:   # a bad answer is refused, not delivered: ask again
                        answers.discard(self.answers_dir, key)
                        sys.stderr.write(f"motif-ai: the answer to interrupt {key!r} was refused ({exc}); "
                                         "still waiting\n")
                        sys.stderr.flush()
                        continue
                    answers.discard(self.answers_dir, key)
                    self.used.add(key)
                    from motif_ai import events
                    events.publish("custom", data={"name": "interrupt.answered", "key": key, "source": source})
                    return "answered", value
                if limit is not None and time.monotonic() >= limit:
                    return "timeout", None
                (cancel or self.stop).wait(POLL_S)
        finally:
            self.pending.pop(key, None)

    def _wait_for_answer(self, key: str, payload: Any):
        """``--hitl ui``: make the question visible (the journal's pending record, as for a suspended run), then
        poll the mailbox until an answer comes, the time is up (the caller suspends), or the run ends.  A
        question still unanswered when the wait ends stays in ``pending`` for the suspend that follows."""
        if self.answers_dir is None:
            return False, None
        self._journal_pending(key, payload)
        outcome, value = self._await(key, payload, self.ui_timeout_s)
        if outcome == "answered":
            return True, value
        self.pending[key] = payload
        return False, None

    def _serve_wait(self, key: str, payload: Any) -> Any:
        """``serve``: the call stays open until the question is answered (see the module note)."""
        scope = current_call.get()
        if self.answers_dir is None:
            raise served_interrupt_ended(key, payload, "this server has no answer mailbox")
        entry = Waiting(key, payload, scope)
        with self._waiting_lock:
            self.waiting[key] = entry
        self._journal_pending(key, payload)
        try:
            outcome, value = self._await(key, payload, self.serve_timeout_s,
                                         scope.cancel if scope is not None else None)
        finally:
            with self._waiting_lock:
                self.waiting.pop(key, None)
        if outcome == "answered":
            return value
        reason = {"timeout": f"no answer within {self.serve_timeout_s:g} s",
                  "cancelled": "the call was cancelled or the client went away",
                  "drained": "the server is shutting down",
                  "stopped": "the run is ending"}[outcome]
        raise served_interrupt_ended(key, payload, reason)

    def waiting_in(self, scope: CallScope) -> List[Waiting]:
        """The interrupts the one call ``scope`` waits on."""
        with self._waiting_lock:
            return [w for w in self.waiting.values() if w.scope is scope]

    def waiting_for(self, session: Optional[str] = None) -> List[Waiting]:
        """The interrupts calls wait on (those of ``session`` when given), the longest-waiting first."""
        with self._waiting_lock:
            rows = [w for w in self.waiting.values() if session is None or w.session == session]
        return sorted(rows, key=lambda w: w.since)

    def _suspend(self, key: str, payload: Any) -> Any:
        if self.journal is None or self.journal.failed:
            raise InterruptRequired(key, payload)       # nothing to resume from: say so, do not hang
        try:
            shown = codec.encode(payload)
        except Exception:                               # noqa: BLE001
            shown = repr(payload)
        self.journal.write({"t": "P", "key": key, "payload": shown})
        self.pending[key] = payload
        raise RunSuspended(key)

    def unused_inputs(self) -> Set[str]:
        return set(self.inputs) - self.used
