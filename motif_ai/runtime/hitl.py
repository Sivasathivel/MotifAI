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

``--hitl auto`` (the default) is ``interactive`` on a terminal and ``suspend`` otherwise.  ``ui``
(answers from ``motif-ai ui``) needs the developer UI and is refused for now.
"""

from __future__ import annotations

import json
import sys
import threading
from typing import Any, Dict, Optional, Set

from motif_ai.core.exceptions import HumanRejectedError, InterruptRequired
from motif_ai.core.interrupts import RunSuspended
from motif_ai.runtime import codec

MODES = ("auto", "interactive", "suspend", "ui", "refuse")


def resolve_mode(mode: str) -> str:
    if mode == "auto":
        return "interactive" if (sys.stdin is not None and sys.stdin.isatty()) else "suspend"
    return mode


class Controller:
    def __init__(self, mode: str, inputs: Optional[Dict[str, Any]] = None, journal: Any = None,
                 redact: Any = None, reject: Optional[Set[str]] = None) -> None:
        self.mode = resolve_mode(mode)
        self.inputs: Dict[str, Any] = dict(inputs or {})
        self.journal = journal
        self.redact = redact or (lambda value: value)
        self.reject: Set[str] = set(reject or ())
        self.pending: Dict[str, Any] = {}              # raised and not answered, by key
        self.used: Set[str] = set()
        self._prompt = threading.Lock()                # one prompt at a time

    def obtain(self, key: str, payload: Any) -> Any:
        if key in self.inputs:
            self.used.add(key)
            return self.inputs[key]
        if key in self.reject:
            raise HumanRejectedError(f"interrupt {key!r} was rejected (--reject-rest)", key=key)
        if self.mode == "interactive":
            answered, value = self._ask(key, payload)
            if answered:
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
