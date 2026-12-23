"""How many background threads the SDK has running, by kind (FR-RES-04: the thread budget).

The SDK starts a thread per streamed turn (the reader that splits the visible reply from the state
block) and per vector search.  They are counted and the peak is kept, so that a run can report them
against the CPU and thread budget; they are not limited, because a limit could hold up a turn and
a run must never hang or fail because of one.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Dict

_lock = threading.Lock()
_counts: Dict[str, Dict[str, int]] = {}


@contextmanager
def track(kind: str):
    """Count the calling thread as running, for the length of the block."""
    with _lock:
        entry = _counts.setdefault(kind, {"now": 0, "peak": 0, "started": 0})
        entry["now"] += 1
        entry["started"] += 1
        entry["peak"] = max(entry["peak"], entry["now"])
    try:
        yield
    finally:
        with _lock:
            entry["now"] -= 1


def thread_counts() -> Dict[str, Dict[str, int]]:
    """``{kind: {"now", "peak", "started"}}``."""
    with _lock:
        return {kind: dict(entry) for kind, entry in _counts.items()}


def reset_thread_counts() -> None:
    with _lock:
        _counts.clear()
