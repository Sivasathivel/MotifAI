"""Where tool connections live.

An MCP, A2A or HTTP connection only works on the event loop that opened it.  Callers use any
loop (or none), so every agent's connections are opened, used and closed on one loop of the SDK's
own, in a background thread, and closed when the process exits.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import contextvars
import logging
import re
import threading
import time
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Coroutine, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_loop: Optional[asyncio.AbstractEventLoop] = None
_clients: "weakref.WeakSet[Any]" = weakref.WeakSet()      # to close at exit

_NOT_IN_A_NAME = re.compile(r"[^A-Za-z0-9_-]")


def safe_tool_name(name: str) -> str:
    """``name`` in the form model APIs accept: letters, digits, ``_`` and ``-``, at most 64."""
    return _NOT_IN_A_NAME.sub("_", name)[:64]


def _tool_loop() -> asyncio.AbstractEventLoop:
    global _loop
    with _lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, name="motif-tools", daemon=True).start()
            atexit.register(_close_all)
            _start_heartbeat(_loop)
        return _loop


# ---------------------------------------------------------------------------
# A limit on concurrent calls to one tool server (FR-SCH-10)
# ---------------------------------------------------------------------------

_gates: Dict[Tuple[Any, Any], asyncio.Semaphore] = {}      # used on the tool loop only
_in_flight: Dict[str, int] = {}                            # server -> calls running now
_window_servers: set = set()       # servers with a call running at any time since the last heartbeat


def check_max_concurrency(config: Dict[str, Any]) -> None:
    """Refuse a bad ``max_concurrency`` in a toolset entry (a positive integer, or absent)."""
    limit = config.get("max_concurrency")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise ValueError(f"toolset entry {config.get('name')!r}: max_concurrency must be a "
                         f"positive integer, got {limit!r}")


@contextlib.asynccontextmanager
async def tool_call(config: Dict[str, Any]):
    """Around one call to a tool server, on the tool loop: waits while the server's
    ``max_concurrency`` calls are running (calls of every agent that uses the same server share
    it), and keeps count of the calls in flight for the lag report.  No limit, no waiting."""
    limit = config.get("max_concurrency")
    gate = None
    if limit is not None:
        key = (config.get("type"), config.get("url"))
        gate = _gates.get(key)
        if gate is None:
            gate = _gates[key] = asyncio.Semaphore(limit)
    label = str(config.get("name") or config.get("url") or "?")
    if gate is not None:
        await gate.acquire()
    _in_flight[label] = _in_flight.get(label, 0) + 1
    _window_servers.add(label)
    try:
        yield
    finally:
        _in_flight[label] -= 1
        if not _in_flight[label]:
            del _in_flight[label]
        if gate is not None:
            gate.release()


# ---------------------------------------------------------------------------
# How late the tool loop runs (FR-SCH-10)
# ---------------------------------------------------------------------------
# Every connection of every agent shares this one loop.  A client that blocks it (a synchronous
# call, heavy parsing) freezes all tool calls at once, which looks like "the tools are slow".  A
# heartbeat asks the loop to wake every 100 ms and measures how late it was.

_HEARTBEAT_S = 0.1
_lag_warn_s: Optional[float] = None
_lag_samples: Deque[float] = deque(maxlen=2000)
_lag_spikes: Deque[Dict[str, Any]] = deque(maxlen=20)
_lag_max = 0.0
_heartbeat_running = False


def configure_tool_lag(warn_s: Optional[float]) -> None:
    """Measure the tool loop's lag and warn above ``warn_s`` seconds; ``None`` or ``0`` stops
    measuring.  Off by default."""
    global _lag_warn_s
    if warn_s is not None and (isinstance(warn_s, bool) or not isinstance(warn_s, (int, float))
                               or warn_s < 0):
        raise ValueError(f"warn_s must be a number >= 0 or None, got {warn_s!r}")
    with _lock:
        _lag_warn_s = warn_s or None
        loop = _loop
    if loop is not None and _lag_warn_s is not None:
        _start_heartbeat(loop)


def _start_heartbeat(loop: asyncio.AbstractEventLoop) -> None:
    global _heartbeat_running
    if _lag_warn_s is None or _heartbeat_running:
        return
    _heartbeat_running = True
    asyncio.run_coroutine_threadsafe(_heartbeat(), loop)


async def _heartbeat() -> None:
    global _heartbeat_running, _lag_max
    global _window_servers
    loop = asyncio.get_running_loop()
    try:
        while _lag_warn_s is not None:
            began = loop.time()
            _window_servers = set(_in_flight)
            await asyncio.sleep(_HEARTBEAT_S)
            lag = max(0.0, loop.time() - began - _HEARTBEAT_S)
            _lag_samples.append(lag)
            _lag_max = max(_lag_max, lag)
            limit = _lag_warn_s
            if limit is not None and lag > limit:
                # The stall is only seen once it is over, so the call that caused it may have
                # finished: the servers named are those with a call at any time during the window.
                servers = sorted(_window_servers | set(_in_flight))
                _lag_spikes.append({"at": time.time(), "lag_s": round(lag, 3), "servers": servers})
                logger.warning(
                    "The tool event loop was blocked for %.2fs while calls to %s were running. "
                    "A tool client is probably doing blocking work (a synchronous call or heavy "
                    "computation) on the loop; it stalls every agent's tool calls.",
                    lag, ", ".join(repr(name) for name in servers) or "no server")
    finally:
        _heartbeat_running = False


def tool_loop_lag() -> Dict[str, Any]:
    """What the heartbeat measured: ``samples``, ``max_s``, ``p95_s`` and the latest ``spikes``
    (each with the servers that had calls in flight, the candidates for the blocker)."""
    samples = sorted(_lag_samples)
    p95 = samples[min(len(samples) - 1, int(len(samples) * 0.95))] if samples else 0.0
    return {"enabled": _lag_warn_s is not None, "warn_s": _lag_warn_s, "samples": len(samples),
            "max_s": round(_lag_max, 4), "p95_s": round(p95, 4), "spikes": list(_lag_spikes)}


def reset_tool_lag() -> None:
    global _lag_max
    _lag_samples.clear()
    _lag_spikes.clear()
    _lag_max = 0.0


async def on_tool_loop(coroutine: Coroutine) -> Any:
    """Await ``coroutine`` on the tool loop, from any loop."""
    loop = _tool_loop()
    if asyncio.get_running_loop() is loop:
        return await coroutine
    return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coroutine, loop))


def run_sync(coroutine: Coroutine) -> Any:
    """Run ``coroutine`` to its end for a synchronous caller, also one inside a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    context = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as thread:
        return thread.submit(context.run, asyncio.run, coroutine).result()


def register(client: Any) -> None:
    _clients.add(client)


async def _close_clients() -> None:
    for client in list(_clients):
        try:
            await client.close()
        except Exception:
            logger.debug("Could not close a tool connection", exc_info=True)


def _close_all() -> None:
    try:
        asyncio.run_coroutine_threadsafe(_close_clients(), _loop).result(timeout=10)
    except Exception:
        logger.warning("Tool connections did not close in time", exc_info=True)
