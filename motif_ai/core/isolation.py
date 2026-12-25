"""Where a ``cpu_bound`` service call runs: a seam the runtime fills (FR-EXE-01).

``ServiceNode(..., cpu_bound=True)`` asks for the callable to run on a worker process, so that
CPU-bound Python does not hold the GIL against every other turn of the application.  The SDK
itself has no worker pool: without the runtime nothing is configured and the call is a plain
call, exactly as before.  ``motif-ai run`` sets a *runner* (``motif_ai.runtime.procpool``) with

* ``check(fn)``: ``None`` when ``fn`` can run on a worker, else the reason it cannot;
* ``run(name, fn, args, kwargs)``: the result, or an exception the callable raised;
  ``IsolationUnavailableError`` *before* anything ran when this call cannot go to a worker.
"""
from __future__ import annotations

import contextvars
from typing import Any, Callable, Optional, Protocol


class Runner(Protocol):
    def check(self, fn: Any) -> Optional[str]: ...

    def run(self, name: str, fn: Any, args: tuple, kwargs: dict) -> Any: ...


_runner: Optional[Runner] = None


def configure_isolation(runner: Optional[Runner]) -> None:
    """Set (or, with ``None``, remove) the runner.  The runtime does it at launch and at exit."""
    global _runner
    _runner = runner


def runner() -> Optional[Runner]:
    """The runner now in force, or ``None`` (every call runs in the calling thread)."""
    return _runner


# Who is told the CPU seconds a worker spent on the call this thread is making: the op of the call.
_charge: "contextvars.ContextVar[Optional[Callable[[float], None]]]" = contextvars.ContextVar(
    "motif_charge_worker_cpu", default=None)


def charge_to(account: Optional[Callable[[float], None]]):
    """``token = charge_to(fn)``: the runner reports worker CPU seconds to ``fn``; undo with
    ``reset_charge(token)``."""
    return _charge.set(account)


def reset_charge(token) -> None:
    _charge.reset(token)


def charge(seconds: float) -> None:
    """Called by the runner with the CPU time a worker spent on the call."""
    account = _charge.get()
    if account is not None:
        account(seconds)
