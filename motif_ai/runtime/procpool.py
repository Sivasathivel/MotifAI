"""The process pool behind ``ServiceNode(..., cpu_bound=True)`` (FR-EXE-01, FR-FT-03, spec 11.2).

Why not ``concurrent.futures.ProcessPoolExecutor``: when one of its workers dies it breaks the
whole pool and fails every call in flight (FR-FT-03 wants only the call of the dead worker to
fail), and a ``multiprocessing`` spawn worker re-runs the parent's ``__main__`` script (an
application without a ``__main__`` guard would run itself in every worker).  This pool starts each
worker as ``python -I worker.py`` -- it imports the callable by name and nothing else -- and talks to
it on pipes, one call at a time (BM-09: same throughput as the executor, a cheaper dispatch).

* Workers start on the first call, up to ``size``; an application that never uses the pool pays
  nothing.  A worker is replaced after ``max_tasks`` calls, or when it dies.
* The calling thread does the I/O: it takes an idle worker (or waits for one), sends the call and
  reads the answer.  No thread of its own, no queue between.
* A worker that dies fails only its call, with ``WorkerCrashedError``; the pool keeps going.
* With ``task_timeout_s`` a call that runs longer is stopped by killing its worker (a timer, so it works on every
  platform): that call fails with ``WorkerTimeoutError`` and the worker is replaced.
* ``close(grace_s)`` lets running calls finish for ``grace_s``, then kills the workers; a call
  that was waiting for a worker fails.  The workers also end by themselves when the parent dies.
"""
from __future__ import annotations

import logging
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
import time
from typing import Any, List, Optional, Set

from motif_ai.core.exceptions import IsolationUnavailableError, WorkerCrashedError, WorkerTimeoutError
from motif_ai.core import isolation

log = logging.getLogger("motif_ai.runtime")

_HEAD = struct.Struct("<Q")
_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")


class RemoteTraceback(Exception):
    """The traceback of an exception as it happened in the worker (the ``__cause__`` of the
    exception re-raised in the parent)."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.text = text

    def __str__(self) -> str:
        return "\n" + self.text


class _Worker:
    __slots__ = ("proc", "number", "tasks", "timed_out")

    def __init__(self, proc: "subprocess.Popen", number: int) -> None:
        self.proc = proc
        self.number = number
        self.tasks = 0
        self.timed_out = False

    def send(self, payload: bytes) -> None:
        data = memoryview(_HEAD.pack(len(payload)) + payload)
        fd = self.proc.stdin.fileno()
        while data:
            data = data[os.write(fd, data):]

    def recv(self) -> bytes:
        fd = self.proc.stdout.fileno()
        (size,) = _HEAD.unpack(self._read(fd, _HEAD.size))
        return self._read(fd, size)

    @staticmethod
    def _read(fd: int, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = os.read(fd, min(n - len(buf), 1 << 20))
            if not chunk:
                raise EOFError
            buf += chunk
        return bytes(buf)


class ProcessPool:
    """``size`` worker processes at most; see the module doc."""

    def __init__(self, size: int, max_tasks: int = 500, grace_s: float = 15.0,
                 task_timeout_s: float = 0.0) -> None:
        self.task_timeout_s = max(0.0, task_timeout_s)
        self.size = max(1, size)
        self.max_tasks = max(1, max_tasks)
        self.grace_s = grace_s
        self._idle: "queue.Queue[_Worker]" = queue.Queue()
        self._all: Set[_Worker] = set()
        self._live = 0                        # started or being started
        self._count = 0
        self._closed = False
        self._cond = threading.Condition()
        self.started = 0                      # workers started over the life of the pool

    # -- workers ------------------------------------------------------------------------------

    def _spawn(self) -> _Worker:
        proc = subprocess.Popen([sys.executable, "-I", _WORKER], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, bufsize=0)
        with self._cond:
            self._count += 1
            worker = _Worker(proc, self._count)
        try:
            worker.send(pickle.dumps({"sys_path": [p for p in sys.path if isinstance(p, str)]},
                                     pickle.HIGHEST_PROTOCOL))
        except OSError:
            self._kill(worker)
            raise
        with self._cond:
            self._all.add(worker)
            self.started += 1
        log.debug("process pool: worker %d started (pid %d)", worker.number, proc.pid)
        return worker

    def _take(self) -> _Worker:
        while True:
            try:
                worker = self._idle.get_nowait()
            except queue.Empty:
                worker = None
            if worker is not None:
                if worker.proc.poll() is None:
                    return worker
                self._drop(worker)             # died while idle: nothing was sent to it
                continue
            with self._cond:
                if self._closed:
                    raise RuntimeError("the process pool is closed")
                start = self._live < self.size
                if start:
                    self._live += 1
            if start:
                try:
                    return self._spawn()
                except BaseException:
                    with self._cond:
                        self._live -= 1
                        self._cond.notify_all()
                    raise
            try:
                return self._idle.get(timeout=0.05)
            except queue.Empty:
                pass

    def _drop(self, worker: _Worker) -> None:
        """Forget a worker (dead, retired or killed) and make room for a new one."""
        self._kill(worker)
        with self._cond:
            if worker in self._all:
                self._all.discard(worker)
                self._live -= 1
            self._cond.notify_all()

    @staticmethod
    def _kill(worker: _Worker) -> None:
        proc = worker.proc
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        finally:
            for pipe in (proc.stdin, proc.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass

    def _retire(self, worker: _Worker) -> None:
        """A clean end: closing its input makes it exit."""
        try:
            worker.proc.stdin.close()
        except OSError:
            pass
        try:
            worker.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        self._drop(worker)

    def _give_back(self, worker: _Worker) -> None:
        worker.tasks += 1
        with self._cond:
            closed = self._closed
        if closed or worker.tasks >= self.max_tasks:
            self._retire(worker)
        else:
            self._idle.put(worker)

    # -- a call -------------------------------------------------------------------------------

    def run(self, name: str, fn: Any, args: tuple, kwargs: dict) -> Any:
        try:
            payload = pickle.dumps((fn, args, kwargs), pickle.HIGHEST_PROTOCOL)
        except Exception as exc:                                           # noqa: BLE001
            raise IsolationUnavailableError(
                f"the call of {name!r} cannot be pickled: {type(exc).__name__}: {exc}") from exc
        worker = self._take()
        timer = None
        if self.task_timeout_s > 0:
            timer = threading.Timer(self.task_timeout_s, self._expire, (worker,))
            timer.daemon = True
            timer.start()
        try:
            worker.send(payload)
            reply = worker.recv()
        except (EOFError, OSError) as exc:
            if timer is not None:
                timer.cancel()
            if worker.timed_out:
                self._drop(worker)
                raise WorkerTimeoutError(
                    f"{name!r} ran longer than {self.task_timeout_s:g} s (runtime.process_task_timeout_s): "
                    f"its worker process {worker.number} was killed and replaced; only this call failed"
                ) from exc
            code = worker.proc.poll()
            if code is None:
                try:
                    code = worker.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    code = None
            self._drop(worker)
            closing = self._closed
            raise WorkerCrashedError(
                f"worker process {worker.number} {'was stopped at shutdown' if closing else 'died'} "
                f"while running {name!r} ({_describe_exit(code)}); only this call failed"
            ) from exc
        except BaseException:
            if timer is not None:
                timer.cancel()
            self._drop(worker)                  # interrupted in the middle of a call: not reusable
            raise
        if timer is not None:
            timer.cancel()
        if worker.timed_out:                    # the answer came as the time ran out: the worker is gone
            self._drop(worker)
        else:
            self._give_back(worker)
        return self._answer(name, reply)

    @staticmethod
    def _expire(worker: _Worker) -> None:
        """The call took too long: kill its worker; the calling thread then reads end-of-file."""
        worker.timed_out = True
        try:
            worker.proc.kill()
        except OSError:
            pass

    @staticmethod
    def _answer(name: str, reply: bytes) -> Any:
        try:
            answer = pickle.loads(reply)
        except Exception as exc:                                           # noqa: BLE001
            raise IsolationUnavailableError(
                f"the result of {name!r} cannot be unpickled here: {type(exc).__name__}: {exc}"
            ) from exc
        if answer[0] == "ok":
            isolation.charge(answer[2])            # the op's CPU time includes the worker's
            return answer[1]
        _, blob, text, trace = answer
        cause = RemoteTraceback(trace)
        if blob is not None:
            try:
                exc = pickle.loads(blob)
            except Exception:                                              # noqa: BLE001
                exc = None
            if isinstance(exc, BaseException):
                raise exc from cause
        raise RuntimeError(f"{name!r} failed in its worker process: {text}") from cause

    # -- the end ------------------------------------------------------------------------------

    def close(self, grace_s: Optional[float] = None) -> None:
        """Stop the pool: idle workers end now, running calls may finish for ``grace_s``
        seconds, then what is left is killed.  Calls still waiting for a worker fail."""
        grace = self.grace_s if grace_s is None else grace_s
        with self._cond:
            self._closed = True
        while True:
            try:
                self._retire(self._idle.get_nowait())
            except queue.Empty:
                break
        deadline = time.monotonic() + max(0.0, grace)
        with self._cond:
            while self._live > 0 and time.monotonic() < deadline:
                self._cond.wait(timeout=min(0.2, max(0.0, deadline - time.monotonic())))
            left: List[_Worker] = list(self._all)
        for worker in left:                     # still busy after the grace: its call fails
            self._kill(worker)
        if left:
            log.warning("process pool: %d worker(s) still running after %.1fs were killed",
                        len(left), grace)

    @property
    def live(self) -> int:
        with self._cond:
            return self._live


def _describe_exit(code: Optional[int]) -> str:
    if code is None:
        return "exit status unknown"
    if code < 0:
        return f"killed by signal {-code}"
    return f"exit code {code}"


class ProcessIsolation:
    """What ``motif_ai.core.isolation`` calls (the runner): the pool, made on the first call."""

    def __init__(self, size: int, max_tasks: int = 500, grace_s: float = 15.0,
                 task_timeout_s: float = 0.0) -> None:
        self.size, self.max_tasks, self.grace_s = size, max_tasks, grace_s
        self.task_timeout_s = task_timeout_s
        self._pool: Optional[ProcessPool] = None
        self._lock = threading.Lock()
        self._closed = False

    def check(self, fn: Any) -> Optional[str]:
        """``None`` if a worker can import ``fn`` by name, else why not."""
        if getattr(fn, "__module__", None) == "__main__":
            return ("it is defined in the entry script, which a worker does not run: move it "
                    "into a module the script imports")
        try:
            pickle.dumps(fn, pickle.HIGHEST_PROTOCOL)
        except Exception as exc:                                           # noqa: BLE001
            return ("it cannot be imported by name (a lambda, a nested function or a local "
                    f"class?): {type(exc).__name__}: {exc}")
        return None

    def pool(self) -> ProcessPool:
        with self._lock:
            if self._closed:
                raise RuntimeError("the process pool is closed")
            if self._pool is None:
                self._pool = ProcessPool(self.size, self.max_tasks, self.grace_s, self.task_timeout_s)
                log.debug("process pool: up to %d workers, replaced after %d calls",
                          self.size, self.max_tasks)
            return self._pool

    def run(self, name: str, fn: Any, args: tuple, kwargs: dict) -> Any:
        return self.pool().run(name, fn, args, kwargs)

    @property
    def started(self) -> bool:
        return self._pool is not None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()
