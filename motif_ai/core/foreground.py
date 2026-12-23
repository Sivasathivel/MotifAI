"""Which turns are in their CPU phase right now (process-wide).

Preparing a turn and finishing it are CPU work done in Python; the model call between them is
waiting.  Background work that is also Python (the run store's writer) competes with a turn for
the interpreter lock, so it asks :func:`wait_until_idle` before each slice of work and runs while
turns wait on their models instead (BM-06).  Waiting is bounded by the caller, so background
work is never held back for good.

``enter`` and ``leave`` are called by ``AgentMemory._foreground``; nothing else changes.
"""

from __future__ import annotations

import threading
import time

_lock = threading.Lock()
_active = 0


def enter() -> None:
    global _active
    with _lock:
        _active += 1


def leave() -> None:
    global _active
    with _lock:
        _active -= 1


def active() -> int:
    """Turns in their CPU phase now."""
    return _active


def wait_until_idle(deadline: float, poll_s: float = 0.001) -> bool:
    """Wait (until the monotonic time ``deadline``) for a moment with no turn in its CPU phase.
    The moment must last two polls, so the gap between two back-to-back turns does not count.
    Returns whether it came; the caller goes on either way."""
    quiet = 0
    while time.monotonic() < deadline:
        if _active == 0:
            quiet += 1
            if quiet >= 2:
                return True
        else:
            quiet = 0
        time.sleep(poll_s)
    return _active == 0
