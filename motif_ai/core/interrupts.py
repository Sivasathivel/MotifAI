"""Human-in-the-loop (FR-HITL-01, -03): ``interrupt(payload, key=)`` stops for an answer from a
person or another system, and returns it.

Under ``motif-ai run`` the answer comes from, in order: ``--input KEY=JSON``, a prompt in the
terminal (``--hitl interactive``, the default on a TTY), or, otherwise, the run **suspends**: the
pending interrupt is written to the run journal, the application is unwound (``RunSuspended``, a
``BaseException``, so ``except Exception`` cannot swallow it; ``finally`` blocks run), running work
drains, and the run ends ``suspended`` with exit status 7.  ``motif-ai interrupts RUN`` lists what
is pending and ``motif-ai resume RUN --input KEY=JSON`` supplies it: the application runs again,
everything that finished is answered from the journal, and ``interrupt()`` returns the value.

An interrupt is an op (a service node named ``interrupt:<key>``), so it is in the record, and a
recorded replay answers it from there.  ``key`` names it: give one that does not depend on the order
things happen in (``f"refund:{case_id}"``); without one, ``interrupt:<n>`` counts the calls of the
run, which is stable as long as the application calls them in the same order.

Without the CLI ``set_interrupt_handler(fn)`` installs ``fn(key, payload) -> value``; the default
asks on a terminal and otherwise raises ``InterruptRequired``.
"""

from __future__ import annotations

import sys
import threading
from typing import Any, Callable, Optional, Tuple

from motif_ai.core.exceptions import HumanRejectedError, InterruptRequired

Handler = Callable[[str, Any], Any]


class RunSuspended(BaseException):
    """The run stops here to wait for an answer (not an error; the launcher ends the run
    ``suspended``, exit status 7)."""

    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


_handler: Optional[Handler] = None
_controller: Any = None                 # runtime.hitl.Controller under motif-ai run
_lock = threading.Lock()
_counter = 0
_keys: set = set()
_anchor: Any = None


def set_interrupt_handler(handler: Optional[Handler]) -> None:
    """Answer interrupts with ``handler(key, payload)`` when the application runs without the CLI
    (``None`` restores the default)."""
    global _handler
    _handler = handler


def configure_controller(controller: Any) -> None:
    """The runtime installs what answers interrupts of a run (and removes it with ``None``)."""
    global _controller, _counter, _anchor
    with _lock:
        _controller, _counter, _anchor = controller, 0, None
        _keys.clear()


def _default_handler(key: str, payload: Any) -> Any:
    import json
    if not (sys.stdin and sys.stdin.isatty()):
        raise InterruptRequired(key, payload)
    sys.stderr.write(f"[interrupt {key}] {json.dumps(payload, default=str)}\nanswer (JSON) > ")
    sys.stderr.flush()
    line = sys.stdin.readline()
    if not line:
        raise InterruptRequired(key, payload)
    try:
        return json.loads(line)
    except ValueError:
        return line.strip()


def _answer(key: str, payload: Any) -> Any:
    controller = _controller
    if controller is not None:
        return controller.obtain(key, payload)
    return (_handler or _default_handler)(key, payload)


def _anchor_workflow():
    """Where an interrupt made outside any workflow is recorded."""
    global _anchor
    with _lock:
        if _anchor is None:
            from motif_ai.core.workflow import Workflow
            _anchor = Workflow("motif.interrupts", memory=None)
        return _anchor


def interrupt(payload: Any = None, *, key: Optional[str] = None, workflow: Any = None) -> Any:
    """Pause for an answer and return it (see the module note).  Raises ``HumanRejectedError`` when
    a person rejected it, ``InterruptRequired`` when nothing can answer."""
    global _counter
    with _lock:
        if key is None:
            _counter += 1
            key = f"interrupt:{_counter}"
        elif not isinstance(key, str) or not key:
            raise ValueError("an interrupt key is a non-empty string")
        elif key in _keys:
            raise ValueError(f"interrupt key {key!r} was already used in this run")
        _keys.add(key)
    from motif_ai.core.nodes import ServiceNode
    node = ServiceNode(None, f"interrupt:{key}", lambda data: _answer(key, data))
    return node.execute(workflow or _anchor_workflow(), payload)


def verdict(answer: Any) -> Tuple[str, Any, str]:
    """An answer to an escalation as ``(action, value, reason)``: ``approve``, ``reject`` or
    ``edit``.  ``true``/``"approve"`` approve, ``false``/``"reject"`` reject, and
    ``{"action": ..., "value": ..., "reason": ...}`` says it all."""
    if answer is True or answer in ("approve", "approved", "yes", "ok"):
        return "approve", None, ""
    if answer is False or answer in ("reject", "rejected", "no"):
        return "reject", None, ""
    if isinstance(answer, dict) and answer.get("action") in ("approve", "reject", "edit"):
        if answer["action"] == "edit" and "value" not in answer:
            raise HumanRejectedError("an edit needs a value")
        return answer["action"], answer.get("value"), str(answer.get("reason", ""))
    raise HumanRejectedError(f"not an answer to an escalation: {answer!r}")
