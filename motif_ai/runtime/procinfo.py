"""Which process a recorded pid is (FR-FT-02, ``ps``, ``stop``).

A pid alone proves nothing once the process is gone: the number can be given to an unrelated
process.  So a run records a *start token* of its process (the kernel's start time of it) and
anything that acts on the pid, a signal above all, checks the token first.

* Linux: field 22 of ``/proc/<pid>/stat`` (start time in clock ticks since boot).
* macOS and other POSIX systems: ``ps -o lstart= -p <pid>``.
* Windows: no token (``None``); callers then refuse to signal.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Optional


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    if sys.platform.startswith("linux"):         # a zombie is dead; only its parent has not noticed
        try:
            with open(f"/proc/{pid}/stat", "rb") as handle:
                text = handle.read().decode("utf-8", "replace")
            return text[text.rindex(")") + 2:text.rindex(")") + 3] != "Z"
        except (OSError, ValueError):
            return True
    return True


def token(pid: int) -> Optional[str]:
    """The start token of process ``pid``; ``None`` when it is gone or cannot be read."""
    if sys.platform.startswith("win"):
        return None
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/stat", "rb") as handle:
                text = handle.read().decode("utf-8", "replace")
            fields = text[text.rindex(")") + 2:].split()      # after "pid (comm) "
            return fields[19]                                  # field 22: starttime
        except (OSError, ValueError, IndexError):
            return None
    try:
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True,
                             text=True, timeout=2, env={**os.environ, "LC_ALL": "C"})
    except (OSError, subprocess.SubprocessError):
        return None
    text = out.stdout.strip()
    return text or None


def same_process(pid: int, recorded: Optional[str]) -> Optional[bool]:
    """Whether ``pid`` is still the process that recorded ``recorded``: ``True``, ``False``
    (gone, or another process now), or ``None`` when that cannot be told (no token recorded, or
    the live token cannot be read)."""
    if not alive(pid):
        return False
    if not recorded:
        return None
    current = token(pid)
    if current is None:
        return None
    return current == recorded
