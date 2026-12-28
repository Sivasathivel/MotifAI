"""Per-provider concurrency limits (FR-RES-03, FR-SCH-09).

A limit caps how many requests to one provider endpoint are in flight at once, so that many
agents cannot exceed the provider's quota.  Nothing is limited by default: ``provider_permit``
does nothing for an endpoint without a limit, and for a model with no endpoint (``CustomLLM``).

``LLM`` takes the permit around each request, retries included: a call that is backing off
after a 429 still counts against the limit, so the others do not pile on.  Because every
candidate of an ``LLMPool`` is an ``LLM`` that takes its own permit, a fallback releases one
provider's permit and takes the next one's.

The limits are set by ``configure_provider_limits`` -- the ``motif-ai run`` launcher does it from
``[runtime.providers]``.  A permit is acquired in the calling thread; it is released exactly once
by the ``with`` block, on success, failure or cancellation.

Adaptive limits (FR-RES-03, P1): an endpoint named as adaptive treats its ``max_concurrency`` as a
*ceiling*.  The limit in force starts at the ceiling and follows the provider:

* a 429 halves it (never below 1), at most once per cooldown so a burst of 429s counts once;
* the ``Retry-After`` of a 429 holds back *new* permits for that endpoint until it has passed;
* ``RECOVER_AFTER`` successes in a row after that give one permit back, up to the ceiling.

Every change is logged and published as a ``custom`` event named ``provider.limit``.  Endpoints that
are not adaptive keep their fixed limit and behave exactly as before.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import Any, Dict, Iterable, Mapping, Optional, Set

from motif_ai.core.provenance_sink import note_wait

log = logging.getLogger(__name__)

RECOVER_AFTER = 10            # successes in a row that give one permit back
COOLDOWN_S = 1.0              # a 429 within this time of the last cut does not cut again
MAX_HOLD_S = 300.0            # the longest a Retry-After holds new permits

_lock = threading.Lock()
_limits: Dict[str, int] = {}
_gates: Dict[str, Any] = {}
_adaptive: Set[str] = set()


def _key(endpoint: str) -> str:
    return endpoint.strip().rstrip("/")


def configure_provider_limits(limits: Optional[Mapping[str, int]],
                              adaptive: Optional[Iterable[str]] = None) -> None:
    """Replace the limits: ``{endpoint: max_concurrency}``.  An empty mapping or ``None``
    removes them.  ``adaptive`` names the endpoints whose limit follows the provider (see the
    module doc); each must have a limit, its ceiling.  Requests already holding a permit release
    it into the gate they took it from, so a change never loses or double-counts a permit."""
    new: Dict[str, int] = {}
    for endpoint, count in (limits or {}).items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError(f"max_concurrency for {endpoint!r} must be a positive integer, "
                             f"got {count!r}")
        new[_key(endpoint)] = count
    follow = {_key(e) for e in (adaptive or ())}
    if follow - set(new):
        raise ValueError("adaptive provider(s) without a max_concurrency (their ceiling): "
                         + ", ".join(sorted(follow - set(new))))
    with _lock:
        _limits.clear()
        _limits.update(new)
        _adaptive.clear()
        _adaptive.update(follow)
        _gates.clear()


def provider_limits() -> Dict[str, int]:
    """The limits now in force."""
    with _lock:
        return dict(_limits)


def provider_permit(endpoint: Optional[str]):
    """A context manager that holds one permit for ``endpoint`` while its block runs, waiting
    if the limit is reached.  It does nothing when the endpoint has no limit."""
    if not endpoint:
        return contextlib.nullcontext()
    key = _key(endpoint)
    with _lock:
        count = _limits.get(key)
        if count is None:
            return contextlib.nullcontext()
        gate = _gates.get(key)
        if gate is None:
            gate = _gates[key] = (_AdaptiveGate(key, count) if key in _adaptive
                                  else _Gate(count))
    return gate


class _Gate(threading.BoundedSemaphore):
    """A permit pool of a fixed size; a wait that really blocks is told to the op that waited (M8a)."""

    def __enter__(self) -> bool:
        if self.acquire(False):
            return True
        began = time.perf_counter()
        self.acquire()
        note_wait("provider", time.perf_counter() - began)
        return True


class _AdaptiveGate:
    """A gate whose limit moves between 1 and its ceiling.  ``with gate:`` takes a permit."""

    def __init__(self, endpoint: str, ceiling: int) -> None:
        self.endpoint, self.ceiling, self.limit = endpoint, ceiling, ceiling
        self._in_use = 0
        self._streak = 0
        self._hold_until = 0.0            # monotonic time before which no new permit is given
        self._cut_until = 0.0             # a 429 before this time does not cut again
        self._cond = threading.Condition()

    def __enter__(self) -> "_AdaptiveGate":
        began = None
        with self._cond:
            while True:
                wait = self._hold_until - time.monotonic()
                if wait <= 0 and self._in_use < self.limit:
                    self._in_use += 1
                    break
                if began is None:
                    began = time.perf_counter()
                self._cond.wait(timeout=wait if wait > 0 else None)
        if began is not None:
            note_wait("provider", time.perf_counter() - began)
        return self

    def __exit__(self, *exc: Any) -> None:
        with self._cond:
            self._in_use -= 1
            self._cond.notify_all()

    def throttled(self, retry_after: Optional[float]) -> None:
        now = time.monotonic()
        with self._cond:
            if retry_after:
                self._hold_until = max(self._hold_until, now + min(retry_after, MAX_HOLD_S))
            self._streak = 0
            before = self.limit
            if now >= self._cut_until and self.limit > 1:
                self.limit = max(1, self.limit // 2)
                self._cut_until = now + max(COOLDOWN_S, retry_after or 0.0)
            after, held = self.limit, retry_after
            self._cond.notify_all()
        if after != before:
            self._report(before, after, f"429{'' if not held else f', Retry-After {held:g}s'}")

    def succeeded(self) -> None:
        with self._cond:
            if self.limit >= self.ceiling:
                return
            self._streak += 1
            if self._streak < RECOVER_AFTER:
                return
            self._streak = 0
            before, self.limit = self.limit, self.limit + 1
            self._cond.notify_all()
            after = self.limit
        self._report(before, after, f"{RECOVER_AFTER} successes in a row")

    def _report(self, before: int, after: int, why: str) -> None:
        text = f"provider limit {self.endpoint}: {before} -> {after} (ceiling {self.ceiling}): {why}"
        (log.warning if after < before else log.info)(text)
        try:
            from motif_ai import events
            events.publish("custom", data={"name": "provider.limit", "endpoint": self.endpoint,
                                           "from": before, "to": after, "ceiling": self.ceiling,
                                           "reason": why})
        except Exception:                                    # noqa: BLE001
            pass


def provider_feedback(endpoint: Optional[str], status: int, retry_after: Any = None) -> None:
    """What a provider answered: ``429`` cuts the limit of an adaptive endpoint, a success
    (status below 400) counts towards giving permits back.  Does nothing for other endpoints."""
    if not endpoint or not _adaptive:
        return
    with _lock:
        gate = _gates.get(_key(endpoint))
    if not isinstance(gate, _AdaptiveGate):
        return
    if status == 429:
        try:
            hold: Optional[float] = max(float(retry_after), 0.0) if retry_after is not None else None
        except (TypeError, ValueError):
            hold = None                       # an HTTP date: no hold, the retry delay still applies
        gate.throttled(hold)
    elif status < 400:
        gate.succeeded()


def provider_state() -> Dict[str, Dict[str, int]]:
    """The limit in force for each adaptive endpoint that has been used: ``{endpoint:
    {"limit": n, "ceiling": m}}``."""
    with _lock:
        return {k: {"limit": g.limit, "ceiling": g.ceiling}
                for k, g in _gates.items() if isinstance(g, _AdaptiveGate)}
