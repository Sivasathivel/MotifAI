"""Per-agent first-come, first-served ordering of turns (FR-SCH-02, FR-SCH-03, FR-SCH-08).

Two calls to the same agent at once would each read the same head of the agent's state graph and
fork it.  When the runtime turns this on, a call to an agent waits behind the earlier calls to the
same agent, so they complete in the order they were issued; different agents are not affected.

* The queue holds waiting threads and waiting async tasks alike.  A task waits on a future of its
  event loop, never on a pool thread, so a long queue cannot use up the executor.
* A call that is cancelled or fails leaves the queue or passes its turn on: every exit releases
  exactly once.
* ``Workflow.send`` returns when the visible reply is ready (``early_return``), and the turn is
  released then; the state block that is still arriving is ordered by the agent's memory
  (``AgentMemory.wait_pending``), as before.
* A call made from inside a running call (a tool or an agent that calls ``wf.send``) runs inline
  and takes no turn (FR-SCH-05), so calls cannot wait on each other in a cycle.
* A call that has waited longer than ``timeout_s`` logs a warning and keeps waiting, or raises
  :class:`~motif_ai.core.exceptions.AgentQueueTimeoutError` (``on_timeout="raise"``), which
  leaves the queue and does not disturb the call that holds the turn.

* The runtime may take a place in the queue when a call is *issued* and use it later, from a
  worker thread (:func:`reserve_turn`, :class:`Ticket`, :func:`ticket_turn`): calls to one agent
  then run in the order the application issued them, although they start on other threads.

Off by default: without ``configure_agent_fifo(True)`` nothing here has any effect.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
import weakref
from collections import deque
from contextlib import contextmanager
from typing import Deque, Optional, Tuple

from motif_ai.core.exceptions import AgentQueueTimeoutError
from motif_ai.core.provenance_sink import note_wait

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 60.0

_settings_lock = threading.Lock()
_enabled = False
_timeout_s: Optional[float] = DEFAULT_TIMEOUT_S
_on_timeout = "warn"
_inside: contextvars.ContextVar = contextvars.ContextVar("motif_inside_turn", default=False)


def configure_agent_fifo(enabled: bool, timeout_s: Optional[float] = DEFAULT_TIMEOUT_S,
                         on_timeout: str = "warn") -> None:
    """Turn the per-agent ordering on or off.

    ``timeout_s``: how long a call waits for its turn before ``on_timeout`` applies; ``None`` or
    ``0`` waits for ever, without a warning.  ``on_timeout``: ``"warn"`` (log it and keep
    waiting, again after each further ``timeout_s``) or ``"raise"``.
    """
    global _enabled, _timeout_s, _on_timeout
    if on_timeout not in ("warn", "raise"):
        raise ValueError(f"on_timeout must be 'warn' or 'raise', got {on_timeout!r}")
    if timeout_s is not None and (isinstance(timeout_s, bool)
                                  or not isinstance(timeout_s, (int, float)) or timeout_s < 0):
        raise ValueError(f"timeout_s must be a number >= 0 or None, got {timeout_s!r}")
    with _settings_lock:
        _enabled = bool(enabled)
        _timeout_s = timeout_s or None
        _on_timeout = on_timeout


def agent_fifo_settings() -> dict:
    with _settings_lock:
        return {"enabled": _enabled, "timeout_s": _timeout_s, "on_timeout": _on_timeout}


def _current() -> Tuple[bool, Optional[float], str]:
    with _settings_lock:
        return _enabled, _timeout_s, _on_timeout


class _Waiter:
    __slots__ = ("event", "loop", "future", "granted")

    def __init__(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        self.granted = False
        if loop is None:
            self.event: Optional[threading.Event] = threading.Event()
            self.loop = self.future = None
        else:
            self.event = None
            self.loop = loop
            self.future = loop.create_future()

    def wake(self) -> bool:
        """Hand the turn over.  ``False`` if the waiter can no longer be woken (its loop closed)."""
        if self.event is not None:
            self.event.set()
            return True
        try:
            self.loop.call_soon_threadsafe(self._grant)
            return True
        except RuntimeError:
            return False

    def _grant(self) -> None:
        if not self.future.done():
            self.future.set_result(None)


class AgentFifo:
    """The queue of one agent."""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self._lock = threading.Lock()
        self._held = False
        self._queue: Deque[_Waiter] = deque()

    def _enter(self, waiter_factory) -> Optional[_Waiter]:
        # Nothing is allocated while the lock is held: a turn that is released by the garbage
        # collector (a stream dropped half-read) may run on a thread that is inside this very
        # lock, and the collector only runs when something is allocated.
        waiter = None
        while True:
            with self._lock:
                if not self._held and not self._queue:
                    self._held = True
                    return None
                if waiter is not None:
                    self._queue.append(waiter)
                    return waiter
            waiter = waiter_factory()

    def release(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._held = False
                    return
                waiter = self._queue.popleft()
                waiter.granted = True           # the turn is now this waiter's
            if waiter.wake():
                return

    def _abandon(self, waiter: _Waiter) -> None:
        """A waiter stops waiting (cancelled, timed out): leave the queue, or, if the turn had
        already been handed over, pass it on."""
        with self._lock:
            if waiter in self._queue:
                self._queue.remove(waiter)
                return
            granted = waiter.granted
        if granted:
            self.release()

    def _timed_out(self, waiter: _Waiter, timeout: float, on_timeout: str) -> None:
        if on_timeout == "raise":
            self._abandon(waiter)
            raise AgentQueueTimeoutError(self.name, timeout)
        logger.warning("A call to agent %r has waited %.0fs for its turn: an earlier call to the "
                       "same agent is still running. Still waiting.", self.name, timeout)

    def acquire(self, timeout: Optional[float], on_timeout: str) -> None:
        waiter = self._enter(_Waiter)
        if waiter is None:
            return
        began = time.perf_counter()
        try:
            while not waiter.event.wait(timeout):
                self._timed_out(waiter, timeout, on_timeout)
        except BaseException:
            self._abandon(waiter)
            raise
        note_wait("agent_fifo", time.perf_counter() - began)

    async def acquire_async(self, timeout: Optional[float], on_timeout: str) -> None:
        loop = asyncio.get_running_loop()
        waiter = self._enter(lambda: _Waiter(loop))
        if waiter is None:
            return
        began = time.perf_counter()
        try:
            while True:
                try:
                    await asyncio.wait_for(asyncio.shield(waiter.future), timeout)
                    note_wait("agent_fifo", time.perf_counter() - began)
                    return
                except asyncio.TimeoutError:
                    self._timed_out(waiter, timeout, on_timeout)
        except BaseException:
            self._abandon(waiter)
            raise


def _reset_inside(marker) -> None:
    try:
        _inside.reset(marker)
    except ValueError:              # released from another context than it was taken in
        _inside.set(False)


def mark_inside() -> None:
    """Mark the current context as inside a call: calls made from it take no turn.  A stream
    runs its body in a context of its own and marks that one, not the caller's."""
    _inside.set(True)


class Turn:
    """A turn taken by a stream, which holds it between pieces and so cannot use a ``with``.

    ``release`` is safe to call twice, and runs by itself if the stream is garbage-collected
    without being closed (a caller that dropped it half-read).
    """

    def __init__(self, fifo: AgentFifo) -> None:
        self._state = [True]
        weakref.finalize(self, _release_turn, fifo, self._state)
        self._fifo = fifo

    def release(self) -> None:
        _release_turn(self._fifo, self._state)


_turn_lock = threading.Lock()


def _release_turn(fifo: AgentFifo, state: list) -> None:
    with _turn_lock:
        if not state[0]:
            return
        state[0] = False
    fifo.release()


def acquire_turn(fifo: AgentFifo) -> Optional[Turn]:
    """Take ``fifo``'s turn and return it to release later; ``None`` when off or nested."""
    enabled, timeout, on_timeout = _current()
    if not enabled or _inside.get():
        return None
    fifo.acquire(timeout, on_timeout)
    return Turn(fifo)


async def acquire_turn_async(fifo: AgentFifo) -> Optional[Turn]:
    enabled, timeout, on_timeout = _current()
    if not enabled or _inside.get():
        return None
    await fifo.acquire_async(timeout, on_timeout)
    return Turn(fifo)


@contextmanager
def agent_turn(fifo: AgentFifo):
    """Hold ``fifo``'s turn while the block runs (does nothing when off, or when nested)."""
    enabled, timeout, on_timeout = _current()
    if not enabled or _inside.get():
        yield
        return
    warn_if_deferred_service()
    fifo.acquire(timeout, on_timeout)
    marker = _inside.set(True)
    try:
        yield
    finally:
        _reset_inside(marker)
        fifo.release()


class agent_turn_async:
    """Async form of :func:`agent_turn`: ``async with agent_turn_async(fifo): ...``."""

    def __init__(self, fifo: AgentFifo) -> None:
        self._fifo = fifo
        self._held = False
        self._marker = None

    async def __aenter__(self) -> None:
        enabled, timeout, on_timeout = _current()
        if not enabled or _inside.get():
            return
        await self._fifo.acquire_async(timeout, on_timeout)
        self._held = True
        self._marker = _inside.set(True)

    async def __aexit__(self, *exc) -> None:
        if self._held:
            self._held = False
            _reset_inside(self._marker)
            self._fifo.release()


# -- a place taken when the call is issued (M4b 2b) --------------------------------------------
# Set in the worker of a deferred service call: a service that calls an agent from there can be
# overtaken by a later-issued call to that agent, so it should declare ``effects=True``.
deferred_service: contextvars.ContextVar = contextvars.ContextVar(
    "motif_deferred_service", default="")
_warned_services: set = set()


def warn_if_deferred_service() -> None:
    name = deferred_service.get()
    if name and name not in _warned_services:
        _warned_services.add(name)
        logger.warning("Service %r called an agent while the runtime ran it ahead of the "
                       "statements after it; calls to that agent may then not keep the order of "
                       "the program.  Declare ServiceNode(..., effects=True) so it is completed "
                       "before the next statement.", name)


class Ticket:
    """A place in an agent's queue, taken by the code that issues a call and used by the worker
    that makes it.  Exactly one of :meth:`claim` (then :meth:`release`) or :meth:`cancel`
    gives the place back."""

    _RESERVED, _CLAIMED, _CANCELLED, _RELEASED = range(4)

    def __init__(self, fifo: AgentFifo, waiter: Optional[_Waiter]) -> None:
        self._fifo, self._waiter = fifo, waiter
        self._lock = threading.Lock()
        self._state = self._RESERVED

    def claim(self) -> bool:
        """Wait until it is this call's turn.  ``False`` if the ticket was cancelled meanwhile
        (the place is already given back); the same timeout rules as a plain call apply."""
        waiter = self._waiter
        if waiter is not None:
            _, timeout, on_timeout = _current()
            try:
                while not waiter.event.wait(timeout):
                    if self._state == self._CANCELLED:
                        break
                    self._fifo._timed_out(waiter, timeout, on_timeout)
            except BaseException:
                self.cancel()
                raise
        with self._lock:
            if self._state == self._CANCELLED:
                return False
            self._state = self._CLAIMED
            return True

    def release(self) -> None:
        with self._lock:
            if self._state != self._CLAIMED:
                return
            self._state = self._RELEASED
        self._fifo.release()

    def cancel(self) -> bool:
        """Give the place back without using it.  ``True`` if it was cancelled now, ``False`` if
        the worker already has it (or it was given back before)."""
        with self._lock:
            if self._state != self._RESERVED:
                return False
            self._state = self._CANCELLED
        waiter = self._waiter
        if waiter is None:
            self._fifo.release()            # the turn had been handed over at once
        else:
            self._fifo._abandon(waiter)     # leave the queue, or pass the turn on if granted
            waiter.event.set()              # wake the worker that waits on it
        return True


def reserve_turn(fifo: AgentFifo) -> Optional[Ticket]:
    """Take a place in ``fifo`` now; ``None`` when the queue is off or the caller is inside a
    call (such a call takes no turn)."""
    enabled, _, _ = _current()
    if not enabled or _inside.get():
        return None
    return Ticket(fifo, fifo._enter(_Waiter))


@contextmanager
def ticket_turn(ticket: Ticket):
    """Hold the turn of ``ticket`` while the block runs; yields ``False`` (and the block should
    do nothing) if the ticket had been cancelled.  Calls made inside run inline, as in
    :func:`agent_turn`."""
    if not ticket.claim():
        yield False
        return
    marker = _inside.set(True)
    try:
        yield True
    finally:
        _reset_inside(marker)
        ticket.release()
