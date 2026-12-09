"""Where tool connections live.

An MCP, A2A or HTTP connection only works on the event loop that opened it.  Callers use any
loop (or none), so every agent's connections are opened, used and closed on one loop of the SDK's
own, in a background thread, and closed when the process exits.
"""

from __future__ import annotations

import asyncio
import atexit
import contextvars
import logging
import re
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Coroutine, Optional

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
        return _loop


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
