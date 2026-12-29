"""Dedicated thread pools for the SDK's async offloads (BUG-1).

``asyncio.to_thread`` uses the event loop's default executor, which holds ``min(32, CPUs + 4)``
threads and is shared with the application's own ``to_thread`` work.  Under ``send_async`` that
silently caps concurrency (24 agents on 8 CPUs ran in two waves) and lets slow model calls delay
memory writes.  The SDK therefore owns two bounded pools:

* ``model`` -- blocking model calls (``LLM.chat_async`` and the stream reader);
* ``work``  -- memory reads and writes, reference expansion, tool-journal writes.

Separate pools mean that slow model calls cannot starve the short memory work.  Both start
threads on demand, so the default size costs nothing until it is used.  A process that makes more than
``DEFAULT_WORKERS`` model calls at once (many ``serve`` sessions) runs the rest in waves: raise the size (the
runtime's ``runtime.max_inflight`` does) at about 75 KB per thread.  BM-20 measured calls within 1.3x of ideal up
to 64, and 1.7x at 256 and 3.3x at 1024 with the pool sized to match.

``offload`` and ``offload_model`` are drop-in replacements for ``asyncio.to_thread``: they copy
the caller's context variables (the current trace span, for example) into the worker thread and
pass keyword arguments through.
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Optional

from motif_ai.core.provenance_sink import cpu_account, measured

DEFAULT_WORKERS = 64        # max in-flight offloads per pool (spec section 10.3, max_inflight)

_lock = threading.Lock()
_sizes: Dict[str, int] = {"model": DEFAULT_WORKERS, "work": DEFAULT_WORKERS}
_pools: Dict[str, ThreadPoolExecutor] = {}


def configure_executor(*, model_workers: Optional[int] = None,
                       work_workers: Optional[int] = None) -> None:
    """Set the size of either pool.  Call it before the first offload: a pool that already
    exists keeps its size, and asking for a different one raises ``RuntimeError``."""
    wanted = {"model": model_workers, "work": work_workers}
    with _lock:
        for kind, count in wanted.items():
            if count is None:
                continue
            if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                raise ValueError(f"{kind}_workers must be a positive integer, got {count!r}")
            if kind in _pools and _sizes[kind] != count:
                raise RuntimeError(
                    f"the {kind} executor already exists with {_sizes[kind]} workers; "
                    "configure_executor() must run before the first async offload")
            _sizes[kind] = count


def executor_sizes() -> Dict[str, int]:
    """The configured size of each pool."""
    with _lock:
        return dict(_sizes)


def _pool(kind: str) -> ThreadPoolExecutor:
    with _lock:
        pool = _pools.get(kind)
        if pool is None:
            pool = _pools[kind] = ThreadPoolExecutor(
                max_workers=_sizes[kind], thread_name_prefix=f"motif-{kind}")
        return pool


async def _run(kind: str, function: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
    loop = asyncio.get_running_loop()
    context = contextvars.copy_context()
    account = cpu_account()             # an op that is counting CPU time (the runtime only)
    if account is None:
        call = functools.partial(context.run, function, *args, **kwargs)
    else:
        call = functools.partial(context.run, measured, account, function, args, kwargs)
    return await loop.run_in_executor(_pool(kind), call)


async def offload(function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Run memory or storage work in the SDK ``work`` pool (replaces ``asyncio.to_thread``)."""
    return await _run("work", function, args, kwargs)


async def offload_model(function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Run a blocking model call in the SDK ``model`` pool (replaces ``asyncio.to_thread``)."""
    return await _run("model", function, args, kwargs)
