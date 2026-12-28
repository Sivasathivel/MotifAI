"""CPU permits: how many turns do CPU-heavy memory work at the same moment (FR-SCH-03/04, FR-RES-04).

Preparing a turn (searching memory, embedding the question, storing it) and finishing it (reading
the state block, storing the reply) are CPU work; the model call between them is not.  Many agents
doing the CPU part at once only slow each other down, so when the runtime sets a budget this limits
them to ``count`` at a time, first come, first served.  Nothing is limited by default.

* The permit is held for the CPU part only, never across the model call, and never while waiting
  for something else (the agent's memory waits for the previous reply's state block *before* it
  takes the permit).
* Work started on behalf of a holder (the vector query of a ``prepare``) runs under the holder's
  permit and takes none of its own: a permit never waits for another permit.  Background work with
  no holder (the lagged search) takes its own.
* Every exit releases exactly once; ``in_use`` can be audited.
"""
from __future__ import annotations

import contextvars
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Deque, Dict, Optional

from motif_ai.core.provenance_sink import note_wait

_lock = threading.Lock()
_permits: Optional["_Permits"] = None
_holding: contextvars.ContextVar = contextvars.ContextVar("motif_holds_cpu_permit", default=False)


class _Waiter:
    __slots__ = ("event", "granted")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.granted = False


class _Permits:
    def __init__(self, count: int) -> None:
        self.count = count
        self._free = count
        self._lock = threading.Lock()
        self._waiters: Deque[_Waiter] = deque()
        self.peak = 0

    def in_use(self) -> int:
        with self._lock:
            return self.count - self._free

    def acquire(self) -> None:
        with self._lock:
            if self._free and not self._waiters:
                self._free -= 1
                self.peak = max(self.peak, self.count - self._free)
                return
            waiter = _Waiter()
            self._waiters.append(waiter)
        began = time.perf_counter()
        try:
            waiter.event.wait()
        except BaseException:
            self._abandon(waiter)
            raise
        note_wait("cpu", time.perf_counter() - began)

    def release(self) -> None:
        with self._lock:
            if self._waiters:
                waiter = self._waiters.popleft()
                waiter.granted = True           # the permit passes straight to the next in line
                self.peak = max(self.peak, self.count - self._free)
                waiter.event.set()
            else:
                self._free += 1

    def _abandon(self, waiter: _Waiter) -> None:
        with self._lock:
            if waiter in self._waiters:
                self._waiters.remove(waiter)
                return
            granted = waiter.granted
        if granted:
            self.release()


def configure_cpu_permits(count: Optional[int]) -> None:
    """Allow ``count`` turns to do CPU work at once, process-wide; ``None`` removes the limit.

    Work already holding a permit gives it back to the pool it took it from."""
    global _permits
    if count is not None and (not isinstance(count, int) or isinstance(count, bool) or count < 1):
        raise ValueError(f"count must be a positive integer or None, got {count!r}")
    with _lock:
        _permits = None if count is None else _Permits(count)


def cpu_permit_settings() -> Dict[str, Optional[int]]:
    """``count`` (``None``: unlimited), and how many are in use and the most ever in use."""
    with _lock:
        pool = _permits
    if pool is None:
        return {"count": None, "in_use": 0, "peak": 0}
    return {"count": pool.count, "in_use": pool.in_use(), "peak": pool.peak}


@contextmanager
def cpu_permit():
    """Hold one CPU permit while the block runs (nothing when unlimited, or already holding)."""
    with _lock:
        pool = _permits
    if pool is None or _holding.get():
        yield
        return
    pool.acquire()
    marker = _holding.set(True)
    try:
        yield
    finally:
        _holding.reset(marker)
        pool.release()
