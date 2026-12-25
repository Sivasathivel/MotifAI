"""``ps`` and ``stop``: the runs of this user that are active, and ending one.

``ps`` reads the run stores and never writes (a run whose process is gone is shown as such, not
marked crashed: that is done by the next ``run``).  ``stop`` signals a process only after it has
checked, against the start token the run recorded, that the pid is still that process (a pid can
be handed to an unrelated process once the first one is gone).  POSIX only.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import time
from typing import Any, Dict, List, Optional

from motif_ai.runtime import procinfo
from motif_ai.runtime.runstore import ACTIVE, open_all

POLL_S = 0.1


def _host(row: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return json.loads(row.get("host_json") or "{}")
    except ValueError:
        return {}


def classify(row: Dict[str, Any]) -> str:
    """What is known of the process of a run: ``running``, ``dead`` (gone, or its pid is another
    process now), ``other host`` or ``unknown`` (alive, but no token to prove it is the same)."""
    host = _host(row)
    pid = host.get("pid")
    if host.get("hostname") != socket.gethostname() or not isinstance(pid, int):
        return "other host"
    same = procinfo.same_process(pid, host.get("pid_start"))
    if same is True:
        return "running"
    if same is False:
        return "dead"
    return "unknown"


def list_runs(application: Optional[str] = None, include_finished: bool = False,
              limit: int = 100) -> List[Dict[str, Any]]:
    """The active runs (``include_finished``: recent runs of any status), newest first, with the
    state of their process and the number of ops they recorded."""
    out: List[Dict[str, Any]] = []
    for store in open_all(application):
        try:
            for row in store.list_runs():
                active = row["status"] in ACTIVE
                if not (active or include_finished):
                    continue
                host = _host(row)
                ops = store._query("SELECT COUNT(*) AS n FROM ops WHERE run_id=?",
                                   (row["run_id"],))[0]["n"]
                out.append({
                    "run_id": row["run_id"], "application_id": row["application_id"],
                    "status": row["status"], "started": row["started"], "pid": host.get("pid"),
                    "hostname": host.get("hostname"), "ops": ops,
                    "process": classify(row) if active else "-"})
        finally:
            store.close()
    out.sort(key=lambda r: r["started"], reverse=True)
    return out[:limit]


class StopRefused(Exception):
    """The run cannot be stopped from here; ``code`` is the exit status."""

    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


def _grace(row: Dict[str, Any]) -> float:
    try:
        return float(json.loads(row.get("config_json") or "{}")["runtime"]["shutdown_grace_s"])
    except (ValueError, KeyError, TypeError):
        return 10.0


def stop(row: Dict[str, Any], *, force: bool = False, wait: Optional[float] = None
         ) -> Dict[str, Any]:
    """End the process of an active run: SIGTERM (the runtime shuts down in order, FR-FT-01) and
    wait; with ``force``, SIGKILL.  Returns ``{"stopped": bool, "signal": name, "pid": pid}``;
    raises :class:`StopRefused` when it must not, or cannot, be done."""
    if sys.platform.startswith("win"):
        raise StopRefused("stop is not supported on Windows", 2)
    if row["status"] not in ACTIVE:
        raise StopRefused(f"run {row['run_id']} is not active (status {row['status']})", 2)
    host = _host(row)
    pid = host.get("pid")
    if host.get("hostname") != socket.gethostname() or not isinstance(pid, int):
        raise StopRefused(f"run {row['run_id']} was started on {host.get('hostname') or 'another host'}; "
                          "stop it there", 4)
    if not host.get("pid_start"):
        raise StopRefused(
            f"run {row['run_id']} was recorded without a process token, so its process cannot be "
            f"verified; its pid is {pid} (stop it yourself if it is the application)", 4)
    state = procinfo.same_process(pid, host["pid_start"])
    if state is False:
        raise StopRefused(f"the process of run {row['run_id']} is gone (pid {pid}); the run will "
                          "be marked crashed by the next run of the application", 2)
    if state is None:
        raise StopRefused(f"cannot verify that pid {pid} is still run {row['run_id']}", 4)
    deadline = time.monotonic() + (wait if wait is not None else _grace(row) + 5)
    sig = signal.SIGKILL if force else signal.SIGTERM
    if procinfo.same_process(pid, host["pid_start"]) is not True:   # checked again, just before
        raise StopRefused(f"pid {pid} is no longer run {row['run_id']}", 2)
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return {"stopped": True, "signal": sig.name, "pid": pid}
    except PermissionError:
        raise StopRefused(f"not allowed to signal pid {pid} (not your process)", 4) from None
    while time.monotonic() < deadline:
        if procinfo.same_process(pid, host["pid_start"]) is not True:
            return {"stopped": True, "signal": sig.name, "pid": pid}
        time.sleep(POLL_S)
    return {"stopped": False, "signal": sig.name, "pid": pid}
