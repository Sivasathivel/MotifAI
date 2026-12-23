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
"""
from __future__ import annotations

import contextlib
import threading
from typing import Dict, Mapping, Optional

_lock = threading.Lock()
_limits: Dict[str, int] = {}
_gates: Dict[str, threading.BoundedSemaphore] = {}


def _key(endpoint: str) -> str:
    return endpoint.strip().rstrip("/")


def configure_provider_limits(limits: Optional[Mapping[str, int]]) -> None:
    """Replace the limits: ``{endpoint: max_concurrency}``.  An empty mapping or ``None``
    removes them.  Requests already holding a permit release it into the gate they took it
    from, so a change never loses or double-counts a permit."""
    new: Dict[str, int] = {}
    for endpoint, count in (limits or {}).items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError(f"max_concurrency for {endpoint!r} must be a positive integer, "
                             f"got {count!r}")
        new[_key(endpoint)] = count
    with _lock:
        _limits.clear()
        _limits.update(new)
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
            gate = _gates[key] = threading.BoundedSemaphore(count)
    return gate
