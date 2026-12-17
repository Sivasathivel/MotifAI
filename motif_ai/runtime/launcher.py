"""Launcher (FR-APP-01/02, FR-FT-01/02): run the entry script once, in this interpreter.

``sys.argv = [PATH, *ARGS]``, ``__name__ == "__main__"``, working directory and environment
unchanged, ``sys.path[0]`` the script's folder (as ``python PATH``).  No code is transformed in
M1.  The exit status is the application's: ``SystemExit`` code, 1 for an uncaught exception,
128+N for signal N (SIGINT 130, SIGTERM 143).
"""

from __future__ import annotations

import faulthandler
import hashlib
import logging
import os
import re
import runpy
import signal
import sys
import threading
import traceback
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence

from motif_ai.core.observability import set_run_trace
from motif_ai.runtime.config import Config, ConfigError, load_config
from motif_ai.runtime.identity import Identity, make_identity
from motif_ai.runtime.resources import Resources, discover
from motif_ai.runtime.runstore import RunStore, db_path_for


log = logging.getLogger("motif_ai.runtime")

# --print LEVEL -> logging level.  "all" adds debug detail.
PRINT_LEVELS = {"error": logging.ERROR, "warn": logging.WARNING, "info": logging.INFO,
                "all": logging.DEBUG}
DEFAULT_PRINT = "warn"


class LaunchError(Exception):
    """The application could not be started; ``code`` is the CLI exit status."""

    def __init__(self, message: str, code: int = 2):
        super().__init__(message)
        self.code = code


@dataclass
class RunContext:
    identity: Identity
    config: Config
    resources: Resources
    store: RunStore
    script: str
    project_root: str


_current: Optional[RunContext] = None


def current_run() -> Optional[RunContext]:
    """The active run, or None outside ``motif-ai run``."""
    return _current


class _SignalExit(BaseException):
    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.IGNORECASE)


def redact_argv(args: Sequence[str], env: Optional[Mapping[str, str]] = None) -> List[str]:
    """Best-effort: hide arguments equal to a secret-named environment variable's value, and
    the value of ``--flag=value`` when the flag name looks secret.  (M4's redactor supersedes.)"""
    env = os.environ if env is None else env
    secrets_ = {v for k, v in env.items() if _SECRET_NAME.search(k) and len(v) >= 4}
    out = []
    for arg in args:
        flag, eq, _ = arg.partition("=")
        if arg in secrets_ or (eq and flag.startswith("-") and _SECRET_NAME.search(flag)):
            out.append(flag + eq + "<redacted>" if eq else "<redacted>")
        else:
            out.append(arg)
    return out


def _enable_faulthandler(store: RunStore, run_id: str):
    """Write native-crash dumps (SIGSEGV, SIGABRT, ...) to a per-run file so a crashed run can
    carry them.  Skipped when something else already enabled faulthandler, or the store is
    unavailable."""
    if not store.available or faulthandler.is_enabled():
        log.debug("native-crash capture not enabled")
        return None
    try:
        fd = os.open(store.fault_path(run_id), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        handle = os.fdopen(fd, "w")
        faulthandler.enable(file=handle, all_threads=True)
        return handle
    except (OSError, RuntimeError, ValueError) as exc:
        log.debug("native-crash capture not enabled: %s", exc)
        return None


def _disable_faulthandler(handle, path: str) -> None:
    if handle is None:
        return
    faulthandler.disable()
    try:
        handle.close()
        os.unlink(path)                 # a clean exit leaves nothing worth keeping
    except OSError:
        pass


class _Printing:
    """Send the runtime's own diagnostics (logger ``motif_ai.runtime``) to stderr at the chosen
    level, for the duration of one run.  The application's own output is never touched."""

    def __init__(self, level: str):
        self.level = PRINT_LEVELS[level]
        self.handler = logging.StreamHandler(sys.stderr)
        self.handler.setFormatter(logging.Formatter("motif-ai: %(levelname)s: %(message)s"))
        self.handler.setLevel(self.level)
        self.saved = (log.level, log.propagate)

    def __enter__(self):
        log.addHandler(self.handler)
        log.setLevel(self.level)
        log.propagate = False
        return self

    def __exit__(self, *exc):
        log.removeHandler(self.handler)
        log.setLevel(self.saved[0])
        log.propagate = self.saved[1]


def _exit_code(code: Any) -> int:
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)
    return 1


def _trim(tb, script: str):
    """Drop launcher frames so a traceback starts at the application, as with ``python``."""
    node = tb
    while node is not None:
        if node.tb_frame.f_code.co_filename == script:
            return node
        node = node.tb_next
    return tb


class _Signals:
    """First SIGINT/SIGTERM unwinds the application (finally blocks run); a second one flushes
    the store and exits at once."""

    def __init__(self, ctx: RunContext):
        self.ctx = ctx
        self.hits = 0
        self.previous = {}

    def install(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for name, handler in (("SIGINT", self._on_int), ("SIGTERM", self._on_term)):
            signum = getattr(signal, name, None)
            if signum is not None:
                self.previous[signum] = signal.signal(signum, handler)

    def restore(self) -> None:
        for signum, handler in self.previous.items():
            try:
                signal.signal(signum, handler)
            except (ValueError, OSError):
                pass

    def _force(self, code: int) -> None:
        self.ctx.store.finish_run(self.ctx.identity.run_id, "interrupted", code)
        self.ctx.store.close()
        try:
            os.unlink(self.ctx.store.fault_path(self.ctx.identity.run_id))
        except OSError:
            pass
        os._exit(code)

    def _on_int(self, signum, frame) -> None:
        self.hits += 1
        if self.hits > 1:
            self._force(128 + signum)
        raise KeyboardInterrupt

    def _on_term(self, signum, frame) -> None:
        self.hits += 1
        if self.hits > 1:
            self._force(128 + signum)
        raise _SignalExit(signum)


def run_application(script: str, args: Sequence[str] = (), *,
                    config_file: Optional[str] = None,
                    overrides: Optional[Mapping[str, Any]] = None,
                    env: Optional[Mapping[str, str]] = None,
                    print_level: str = DEFAULT_PRINT) -> int:
    """Run ``script`` under the runtime and return its exit status.

    Raises ``LaunchError`` (status 2) when the script or configuration is unusable.
    ``print_level`` (error | warn | info | all) sets how much of the runtime's own diagnostics
    goes to stderr."""
    if print_level not in PRINT_LEVELS:
        raise LaunchError(f"--print must be one of {', '.join(PRINT_LEVELS)}")
    with _Printing(print_level):
        return _run_application(script, args, config_file, overrides, env)


def _run_application(script, args, config_file, overrides, env) -> int:
    global _current
    script = os.path.abspath(script)
    if not os.path.isfile(script):
        raise LaunchError(f"no such script: {script}")
    try:
        with open(script, "rb") as handle:
            code_hash = hashlib.sha256(handle.read()).hexdigest()
    except OSError as exc:
        raise LaunchError(f"cannot read {script}: {exc}") from None
    try:
        config, root = load_config(os.path.dirname(script), config_file=config_file,
                                   env=env, overrides=overrides)
    except ConfigError as exc:
        raise LaunchError(str(exc)) from None
    if config.hitl_declared():
        log.warning("[hitl] settings are not supported yet and are ignored")

    resources = discover()
    identity = make_identity(config.name, script, root, env)
    store = RunStore(db_path_for(identity.application_id), best_effort=True)
    ctx = RunContext(identity, config, resources, store, script, root)

    log.info("application %s, run %s", identity.application_id, identity.run_id)
    log.info("config sources: %s", ", ".join(config.sources) or "defaults only")
    log.debug("effective config: %s", config.to_dict())
    log.debug("resources: %s", resources.to_dict(config.cpu_reserve))
    log.info("run store: %s%s", store.path, "" if store.available else " (unavailable)")
    crashed = store.mark_crashed()                          # FR-FT-02
    if crashed:
        log.info("marked %d earlier run(s) as crashed: %s", len(crashed), ", ".join(crashed))
    pruned = store.prune(config.runs_keep)
    log.debug("pruned %d old run(s) (keep %d, source %s)", pruned, config.runs_keep,
              config.retention_source)
    store.begin_run(run_id=identity.run_id, application_id=identity.application_id,
                    argv=redact_argv([script, *args]), code_hash=code_hash,
                    config=config.to_dict(), host=resources.to_dict(config.cpu_reserve),
                    trace_id=identity.trace_id)
    log.info("trace %s%s", identity.trace_id,
             f" (parent span {identity.parent_span_id})" if identity.parent_span_id else "")

    saved_argv, saved_path = sys.argv, list(sys.path)
    signals = _Signals(ctx)
    status, code, error = "completed", 0, None
    fault_file = None
    _current = ctx
    try:
        signals.install()
        set_run_trace(identity.trace_id)                    # FR-OBS-01: one trace per run
        fault_file = _enable_faulthandler(store, identity.run_id)
        sys.argv = [script, *args]
        sys.path.insert(0, os.path.dirname(script))
        store.set_status(identity.run_id, "inprogress")
        log.info("application started")
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        code = _exit_code(exc.code)
        status = "completed" if code == 0 else "failed"
    except _SignalExit as exc:
        code, status = 128 + exc.signum, "interrupted"
    except KeyboardInterrupt:
        code, status = 130, "interrupted"
    except BaseException as exc:
        trimmed = _trim(exc.__traceback__, script)
        traceback.print_exception(type(exc), exc, trimmed)
        code, status = 1, "failed"
        error = {"type": type(exc).__qualname__, "message": str(exc),
                 "traceback": "".join(traceback.format_exception(type(exc), exc, trimmed))}
    finally:
        signals.restore()
        set_run_trace(None)
        _disable_faulthandler(fault_file, store.fault_path(identity.run_id))
        sys.argv, sys.path[:] = saved_argv, saved_path
        _current = None
        sys.stdout.flush()
        sys.stderr.flush()
        store.finish_run(identity.run_id, status, code, error)
        store.close()
        log.info("run %s: %s (exit %d)", identity.run_id, status, code)
    return code
