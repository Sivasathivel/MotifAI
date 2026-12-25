"""A worker process of the ``cpu_bound`` pool (FR-EXE-01).  Standard library only.

Started by ``procpool`` as ``python -I worker.py`` (``-I``: the folder of this file is not put on
``sys.path``, so the modules next to it cannot shadow the application's).  It never runs the
application's entry script: it imports the callable by name, runs it and answers.

Protocol, on the pipes (frames are ``8-byte little-endian length + pickle``):

* the parent sends once ``{"sys_path": [...]}``, then ``(fn, args, kwargs)`` per task;
* the worker answers each task with ``("ok", result, cpu_seconds)`` or
  ``("err", exception-or-None, "Type: message", traceback_text)``.

What the callable prints goes to stderr (stdout carries the frames).  SIGINT is ignored: the
parent decides what happens to the workers.  The worker ends when the parent closes the pipe.
"""
from __future__ import annotations

import os
import pickle
import signal
import struct
import sys
import time
import traceback

_HEAD = struct.Struct("<Q")


def _read(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, min(n - len(buf), 1 << 20))
        if not chunk:
            raise EOFError
        buf += chunk
    return bytes(buf)


def _write(fd: int, payload: bytes) -> None:
    data = memoryview(_HEAD.pack(len(payload)) + payload)
    while data:
        data = data[os.write(fd, data):]


def _failure(exc: BaseException) -> tuple:
    """The answer for a callable that raised: the exception itself when it survives a round trip
    through pickle (the parent then re-raises that one), else its text."""
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    try:
        blob = pickle.dumps(exc, pickle.HIGHEST_PROTOCOL)
        pickle.loads(blob)
    except BaseException:                                   # noqa: BLE001
        blob = None
    return ("err", blob, f"{type(exc).__name__}: {exc}", text)


def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    in_fd, out_fd = os.dup(0), os.dup(1)
    os.dup2(2, 1)                                            # print() must not corrupt the frames
    sys.stdout = sys.stderr
    try:
        (size,) = _HEAD.unpack(_read(in_fd, _HEAD.size))
        sys.path[:] = pickle.loads(_read(in_fd, size))["sys_path"]
    except EOFError:
        return
    while True:
        try:
            (size,) = _HEAD.unpack(_read(in_fd, _HEAD.size))
            blob = _read(in_fd, size)
        except EOFError:
            return                                           # the parent is gone or done
        cpu = time.process_time()
        try:
            fn, args, kwargs = pickle.loads(blob)
            result = fn(*args, **kwargs)
            answer = ("ok", result, time.process_time() - cpu)
            payload = pickle.dumps(answer, pickle.HIGHEST_PROTOCOL)
        except BaseException as exc:                         # noqa: BLE001
            payload = pickle.dumps(_failure(exc), pickle.HIGHEST_PROTOCOL)
        try:
            _write(out_fd, payload)
        except BrokenPipeError:
            return


if __name__ == "__main__":
    main()
