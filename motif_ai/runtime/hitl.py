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

``--hitl auto`` (the default) is ``interactive`` on a terminal and ``suspend`` otherwise.  ``ui`` waits for an
answer left in the run's mailbox (``motif-ai ui`` or ``motif-ai answer``, see :mod:`motif_ai.runtime.answers`) for
``hitl.ui_timeout_s`` seconds (the other ops go on), then suspends like ``suspend``: nothing is lost.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from typing import Any, Dict, Optional, Set

from motif_ai.core.exceptions import HumanRejectedError, InterruptRequired
from motif_ai.core.interrupts import RunSuspended
from motif_ai.runtime import answers, codec

MODES = ("auto", "interactive", "suspend", "ui", "refuse")


def resolve_mode(mode: str) -> str:
    if mode == "auto":
        return "interactive" if (sys.stdin is not None and sys.stdin.isatty()) else "suspend"
    return mode


class Controller:
    def __init__(self, mode: str, inputs: Optional[Dict[str, Any]] = None, journal: Any = None,
                 redact: Any = None, reject: Optional[Set[str]] = None, answers_dir: Optional[str] = None,
                 ui_timeout_s: int = 3600, inbox_dir: Optional[str] = None) -> None:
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
        self.stop = threading.Event()                  # the run is ending: stop waiting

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
        if self.mode == "refuse":                       # `serve`: nobody can answer, nothing may hang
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

    def _wait_for_answer(self, key: str, payload: Any):
        """``--hitl ui``: make the question visible (the journal's pending record, as for a suspended run), then
        poll the mailbox until an answer comes, the time is up (the caller suspends), or the run ends."""
        if self.answers_dir is None:
            return False, None
        if self.journal is not None and not self.journal.failed:
            try:
                self.journal.write({"t": "P", "key": key, "payload": codec.encode(payload)})
            except Exception:                           # noqa: BLE001 - the question still stands
                pass
        self.pending[key] = payload
        limit = None if self.ui_timeout_s <= 0 else time.monotonic() + self.ui_timeout_s
        while not self.stop.is_set():
            got = answers.read(self.answers_dir, key)
            if got is not None:
                value, source = got
                try:
                    answers.check_answer(payload, value)
                except answers.AnswerError as exc:       # a bad answer is refused, not delivered: ask again
                    answers.discard(self.answers_dir, key)
                    sys.stderr.write(f"motif-ai: the answer to interrupt {key!r} was refused ({exc}); still waiting\n")
                    sys.stderr.flush()
                    continue
                answers.discard(self.answers_dir, key)
                self.pending.pop(key, None)
                self.used.add(key)
                from motif_ai import events
                events.publish("custom", data={"name": "interrupt.answered", "key": key, "source": source})
                return True, value
            if limit is not None and time.monotonic() >= limit:
                return False, None
            self.stop.wait(0.25)
        return False, None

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
