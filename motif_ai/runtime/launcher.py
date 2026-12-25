"""Launcher (FR-APP-01/02, FR-FT-01/02): run the entry script once, in this interpreter.

``sys.argv = [PATH, *ARGS]``, ``__name__ == "__main__"``, working directory and environment
unchanged, ``sys.path[0]`` the script's folder (as ``python PATH``).  No code is transformed in
M1.  The exit status is the application's: ``SystemExit`` code, 1 for an uncaught exception,
128+N for signal N (SIGINT 130, SIGTERM 143).
"""

from __future__ import annotations

import faulthandler
import hashlib
import json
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

from motif_ai.core.agent_fifo import configure_agent_fifo
from motif_ai.core.episode import configure_episode_concurrency
from motif_ai.core.cpu_permits import configure_cpu_permits
from motif_ai.core.embedding import set_embedder_threads
from motif_ai.core.executor import configure_executor
from motif_ai.core.memory import configure_vector_search
from motif_ai.core.observability import set_run_trace
from motif_ai.core.permits import configure_provider_limits
from motif_ai.core.provenance_sink import configure_sink
from motif_ai.core.tool_runtime import configure_tool_lag
from motif_ai.runtime.config import Config, ConfigError, load_config
from motif_ai.runtime.provenance import ProvenanceRecorder
from motif_ai.runtime.ordering import build_rule
from motif_ai.runtime.redact import build_redactor
from motif_ai.runtime.identity import Identity, make_identity
from motif_ai.runtime.resources import Resources, discover
from motif_ai.runtime.runstore import RunStore, db_path_for
from motif_ai.runtime.tuning import cpu_permit_count, plan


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


def _apply_limits(config: Config, resources: Resources) -> None:
    """Size the SDK executors from ``max_inflight`` (BUG-1), set the provider limits (FR-RES-03),
    and size the embedder and vector search from the CPUs (MEMCHG-1, MEMCHG-4).  A pool or an
    embedder that already exists in this process keeps its size."""
    try:
        configure_executor(model_workers=config.max_inflight, work_workers=config.max_inflight)
    except RuntimeError as exc:
        log.warning("executor size not applied: %s", exc)
    configure_provider_limits(config.providers)
    if config.providers:
        log.debug("provider limits: %s", dict(config.providers))
    threads, slots, busy = plan(resources, config.cpu_reserve,
                                threads=config.embedder_threads, slots=config.vector_slots)
    try:
        set_embedder_threads(threads)
    except RuntimeError as exc:
        log.warning("embedder threads not applied: %s", exc)
    configure_vector_search(slots, wait=config.vector_wait == "on",
                            timeout_floor=config.vector_timeout_s or None)
    configure_agent_fifo(config.agent_fifo == "on", config.agent_fifo_timeout_s,
                         config.agent_fifo_on_timeout)
    permits = cpu_permit_count(resources, config.cpu_reserve, setting=config.cpu_permits, load=busy)
    configure_cpu_permits(permits)
    configure_tool_lag(config.tool_loop_lag_warn_s)
    configure_episode_concurrency(config.episode_concurrency == "on", config.max_inflight)
    log.debug("embedder threads %d, vector slots %d (wait %s), cpu permits %s, "
              "%d CPU(s) busy at launch", threads, slots, config.vector_wait, permits, busy)


def _start_parallelism(config: Config, root: str, script: str, rule=None):
    """Tier S1 (spec 9.2): transform the application and let calls start early.  Returns the
    hook, or ``None`` when parallelism is off or cannot work."""
    if config.parallelism != "on":
        return None
    if config.agent_fifo != "on":
        log.warning("parallelism is on but agent_fifo is off: calls to one agent would not keep "
                    "their order, so calls are not started early")
        return None
    from motif_ai.core.datadir import data_dir
    from motif_ai.runtime import rt
    from motif_ai.runtime.importhook import ApplicationHook
    hook = ApplicationHook(root, script, config.include, config.exclude,
                           os.path.join(data_dir(), "transform-cache"))
    rt.configure(True, config.window, config.loops == "on", rule)
    hook.install()
    global _hook
    _hook = hook
    return hook


_hook = None


def _stop_parallelism(hook, store, run_id: str) -> None:
    global _hook
    hook = hook or _hook
    _hook = None
    if hook is None:
        return
    from motif_ai.runtime import rt
    hook.uninstall()
    try:
        rt.configure(False)
    finally:
        store.set_run_note(run_id, "transform", hook.summary())


def _reset_limits() -> None:
    """Give back every SDK setting :func:`_apply_limits` changed (the end of a run)."""
    configure_provider_limits(None)
    configure_vector_search()
    configure_agent_fifo(False)
    configure_cpu_permits(None)
    configure_tool_lag(None)
    configure_episode_concurrency(False)
    configure_sink(None)
    try:
        set_embedder_threads(None)              # no effect once the embedder is loaded
    except RuntimeError:
        pass


def _note_code(store: RunStore, run_id: str, root: str, script: str) -> None:
    """What a replay needs to know the code is the code of the run: the MotifAI version and a hash
    of each application file that was loaded (the script itself included)."""
    try:
        from motif_ai import __version__
        from motif_ai.runtime.replay import app_file_hashes
        files = app_file_hashes(root, sys.modules)
        real, base = os.path.realpath(script), os.path.realpath(root)
        if real.startswith(base + os.sep):
            with open(real, "rb") as handle:
                files[os.path.relpath(real, base)] = hashlib.sha256(handle.read()).hexdigest()
        store.set_run_note(run_id, "replay_code", {"motif_ai": __version__, "files": files})
    except Exception as exc:                                # noqa: BLE001 - never fail a run
        log.warning("code hashes for replay not recorded: %s", exc)


def current_run() -> Optional[RunContext]:
    """The active run, or None outside ``motif-ai run``."""
    return _current


class _SignalExit(BaseException):
    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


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


def _report_crash(exc: BaseException, script: str) -> dict:
    """Print an uncaught exception of the application and return its record."""
    trimmed = _trim(exc.__traceback__, script)
    traceback.print_exception(type(exc), exc, trimmed)
    return {"type": type(exc).__qualname__, "message": str(exc),
            "traceback": "".join(traceback.format_exception(type(exc), exc, trimmed))}


def _outcome(exc: BaseException):
    """``(code, status)`` for an exit the launcher treats alike in a run and a replay, or None."""
    if isinstance(exc, SystemExit):
        code = _exit_code(exc.code)
        return code, "completed" if code == 0 else "failed"
    if isinstance(exc, _SignalExit):
        return 128 + exc.signum, "interrupted"
    if isinstance(exc, KeyboardInterrupt):
        return 130, "interrupted"
    return None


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

    try:
        redactor = build_redactor(config.redact_patterns, env)     # Agent OS may supply it
        ordering_rule = build_rule(env)                            # so may the loop ordering rule
    except ConfigError as exc:
        raise LaunchError(str(exc)) from None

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
                    argv=redactor.redact_argv([script, *args]), code_hash=code_hash,
                    config=config.to_dict(), host=resources.to_dict(config.cpu_reserve),
                    trace_id=identity.trace_id)
    log.info("trace %s%s", identity.trace_id,
             f" (parent span {identity.parent_span_id})" if identity.parent_span_id else "")

    recorder = None
    if store.available:
        recorder = ProvenanceRecorder(store, identity.run_id, redactor, config.capture)

    saved_argv, saved_path = sys.argv, list(sys.path)
    hook = None
    signals = _Signals(ctx)
    status, code, error = "completed", 0, None
    fault_file = None
    _current = ctx
    try:
        signals.install()
        set_run_trace(identity.trace_id)                    # FR-OBS-01: one trace per run
        _apply_limits(config, resources)
        if recorder is not None:
            recorder.install()
        fault_file = _enable_faulthandler(store, identity.run_id)
        sys.argv = [script, *args]
        sys.path.insert(0, os.path.dirname(script))
        hook = _start_parallelism(config, root, script, ordering_rule)
        store.set_status(identity.run_id, "inprogress")
        log.info("application started")
        if hook is not None:
            hook.run_script(script)
        else:
            runpy.run_path(script, run_name="__main__")
    except BaseException as exc:
        outcome = _outcome(exc)
        if outcome is not None:
            code, status = outcome
        else:
            code, status, error = 1, "failed", _report_crash(exc, script)
    finally:
        _stop_parallelism(hook, store, identity.run_id)
        signals.restore()
        set_run_trace(None)
        _reset_limits()
        if recorder is not None:
            recorder.close()
            _note_code(store, identity.run_id, root, script)
        _disable_faulthandler(fault_file, store.fault_path(identity.run_id))
        sys.argv, sys.path[:] = saved_argv, saved_path
        _current = None
        sys.stdout.flush()
        sys.stderr.flush()
        store.finish_run(identity.run_id, status, code, error)
        store.close()
        log.info("run %s: %s (exit %d)", identity.run_id, status, code)
    return code


# -- recorded replay (FR-REP-02) -------------------------------------------------------------------
def replay_application(run_prefix: str, args: Optional[Sequence[str]] = None, *,
                       config_file: Optional[str] = None, force: bool = False,
                       allow_network: bool = False, keep_fork: bool = False,
                       plan: Optional[Any] = None,
                       env: Optional[Mapping[str, str]] = None,
                       print_level: str = DEFAULT_PRINT) -> "ReplayResult":
    """Run a recorded run's application again with every op answered from its record.

    Raises ``LaunchError`` with status 2 for a usage problem and 4 when the run cannot be replayed
    (nothing was run).  A replay that diverges returns ``ReplayResult(code=4, report=...)``."""
    if print_level not in PRINT_LEVELS:
        raise LaunchError(f"--print must be one of {', '.join(PRINT_LEVELS)}")
    with _Printing(print_level):
        return _replay_application(run_prefix, args, config_file, force, allow_network,
                                    keep_fork, env, plan)


@dataclass
class ReplayResult:
    code: int                                   # 0 faithful (the application's own status), 4 diverged
    run_id: str
    source_run_id: str
    status: str                                 # replayed | diverged | live (a branch)
    app_exit: Optional[int] = None
    report: Optional[dict] = None
    branch_id: Optional[str] = None
    answered: int = 0
    fork_paths: Optional[List[str]] = None
    blocked: Optional[List[str]] = None
    live_info: Optional[dict] = None


def _same_divergence(a: dict, b: dict) -> bool:
    keys = ("reason", "workflow_id", "node", "position")
    if any(a.get(k) != b.get(k) for k in keys):
        return False
    return ((a.get("actual") or {}).get("input_hash") == (b.get("actual") or {}).get("input_hash")
            and (a.get("actual") or {}).get("kind") == (b.get("actual") or {}).get("kind"))


def _known_branch(store: RunStore, source_id: str, report: dict) -> Optional[str]:
    """The branch id of an earlier replay of this run that diverged in the same place."""
    for row in store._query("SELECT branch_id, config_json FROM runs WHERE parent_run_id=? "
                            "AND branch_id IS NOT NULL ORDER BY started", (source_id,)):
        try:
            earlier = (json.loads(row["config_json"] or "{}").get("replay") or {}).get("report")
        except ValueError:
            continue
        if isinstance(earlier, dict) and _same_divergence(earlier, report):
            return row["branch_id"]
    return None


def _replay_application(run_prefix, args, config_file, force, allow_network, keep_fork, env,
                        plan) -> ReplayResult:
    from motif_ai import __version__
    from motif_ai.core.replay_hook import configure_replayer
    from motif_ai.runtime import replay as rp
    from motif_ai.runtime.identity import uuid7
    from motif_ai.runtime.runstore import AmbiguousRun, RunNotFound, find_run
    try:
        store, source = find_run(run_prefix)
    except (RunNotFound, AmbiguousRun) as exc:
        raise LaunchError(str(exc)) from None
    try:
        return _replay_in(store, source, args, config_file, force, allow_network, keep_fork,
                          env, plan, __version__, rp, configure_replayer, uuid7)
    finally:
        store.close()


def _replay_in(store, source, args, config_file, force, allow_network, keep_fork, env, plan,
               version, rp, configure_replayer, uuid7) -> ReplayResult:
    global _current
    try:
        recorded_argv = json.loads(source["argv_redacted"] or "[]")
    except ValueError:
        recorded_argv = []
    if not recorded_argv:
        raise LaunchError(f"run {source['run_id']} did not record its command line", 4)
    script = recorded_argv[0]
    if args is None:
        if any("[REDACTED" in str(a) for a in recorded_argv[1:]):
            raise LaunchError("the run's arguments were redacted in the record; give them after "
                              "-- (they must be the ones the run was started with)", 2)
        args = recorded_argv[1:]
    if not os.path.isfile(script):
        raise LaunchError(f"the run's script no longer exists: {script}", 4)
    with open(script, "rb") as handle:
        code_hash = hashlib.sha256(handle.read()).hexdigest()
    try:
        config, root = load_config(os.path.dirname(script), config_file=config_file, env=env,
                                   overrides={"runtime.parallelism": "off"})
        redactor = build_redactor(config.redact_patterns, env)
    except ConfigError as exc:
        raise LaunchError(str(exc)) from None
    identity = make_identity(config.name, script, root, env)
    if identity.application_id != source["application_id"]:
        raise LaunchError(
            f"run {source['run_id']} belongs to application {source['application_id']}; this "
            f"script is application {identity.application_id}", 4)
    problems = []
    if source.get("code_hash") and source["code_hash"] != code_hash:
        problems.append(f"{os.path.basename(script)}: changed since the run")
    problems += rp.compatibility(source, root, script, config.redact_patterns, version)
    if problems and not force:
        raise LaunchError("the application is not the one that was recorded (use --force to "
                          "replay anyway; expect a divergence):\n  " + "\n  ".join(problems), 4)
    try:
        replayer = rp.Replayer(store, source, redactor, plan)
    except rp.ReplayUnavailable as exc:
        raise LaunchError(str(exc), 4) from None
    replayer.keep_fork = keep_fork

    resources = discover()
    ctx = RunContext(identity, config, resources, store, script, root)
    branches = store._query("SELECT COUNT(*) AS n FROM runs WHERE parent_run_id=? AND "
                            "branch_id IS NOT NULL", (source["run_id"],))[0]["n"]
    store.begin_run(run_id=identity.run_id, application_id=identity.application_id,
                    argv=redactor.redact_argv([script, *args]), code_hash=code_hash,
                    config=config.to_dict(), host=resources.to_dict(config.cpu_reserve),
                    parent_run_id=source["run_id"], trace_id=identity.trace_id)
    log.info("replaying run %s as %s (%d recorded op(s), %d known branch(es))",
             source["run_id"], identity.run_id, replayer.total, branches)

    saved_argv, saved_path = sys.argv, list(sys.path)
    signals = _Signals(ctx)
    status, code, error = "completed", 0, None
    guard = None if allow_network else rp.NetworkGuard(replayer.blocked)
    recorder = None
    if replayer.plan.wanted and store.available:       # the live part is a run: record it
        recorder = ProvenanceRecorder(store, identity.run_id, redactor, config.capture)

    def went_live(info) -> None:
        if guard is not None:                          # models and tools are called from here on
            guard.__exit__(None, None, None)
        sys.stderr.write(f"motif-ai: live from {info['workflow_id']}:{info['node']} (call "
                         f"{info['position']}, {info['why']}): models and tools run for real\n")
        sys.stderr.flush()
    replayer.on_live = went_live
    _current = ctx
    try:
        signals.install()
        set_run_trace(identity.trace_id)
        _apply_limits(config, resources)
        configure_replayer(replayer)
        if recorder is not None:
            recorder.install()
        if guard is not None:
            guard.__enter__()
        sys.argv = [script, *args]
        sys.path.insert(0, os.path.dirname(script))
        store.set_status(identity.run_id, "inprogress")
        runpy.run_path(script, run_name="__main__")
    except BaseException as exc:
        outcome = _outcome(exc)
        if outcome is not None:
            code, status = outcome
        elif isinstance(exc, rp.ReplayStop):
            code, status = 1, "diverged"                    # the report is in the replayer
        else:
            code, status = 1, "failed"
            if replayer.stop is None:                       # a stop the application turned into
                error = _report_crash(exc, script)          # another error is still a divergence
    finally:
        configure_replayer(None)
        if guard is not None:
            guard.__exit__(None, None, None)
        signals.restore()
        set_run_trace(None)
        _reset_limits()
        if recorder is not None:
            recorder.close()
            _note_code(store, identity.run_id, root, script)
        sys.argv, sys.path[:] = saved_argv, saved_path
        _current = None
        sys.stdout.flush()
        sys.stderr.flush()
        replayer.cleanup()
    app_exit = code
    report = replayer.finish(status, code) if status in ("completed", "failed", "diverged") else None
    live = replayer.live
    if live:                                              # a branch: a run that went on for real
        stopped = replayer.stop is not None
        final = "interrupted" if status == "interrupted" else ("failed" if stopped or status == "failed" else "completed")
        result_code = 4 if stopped else code
        if stopped and error is None:
            error = {"type": "ReplayStop", "message": replayer.stop.report.get("reason", "")}
    elif status == "interrupted":
        final, result_code = "interrupted", code
    elif report is not None:
        final, result_code = "diverged", 4
    else:
        final, result_code = "replayed", code
    branch_id = None
    if final == "diverged":
        known = _known_branch(store, source["run_id"], report)
        if known:
            report["matches_branch"] = known
    if final == "diverged" or live:
        branch_id = uuid7()
        store.set_branch(identity.run_id, branch_id)
    if replayer.blocked:
        report = dict(report or {}, blocked_network=list(replayer.blocked))
    store.set_run_note(identity.run_id, "replay", {
        "of": source["run_id"], "mode": "live" if live else "recorded",
        "answered": replayer.answered, "recorded_ops": replayer.total,
        "report": report if (final == "diverged" or (live and report)) else None,
        "from": replayer.live_info,
        "followed_branch": replayer.followed, "tools": replayer.tool_log,
        "sets": _shown_sets(replayer, redactor) if live else None,
        "blocked_network": list(replayer.blocked), "app_exit": app_exit,
        "fork_kept": keep_fork, "forks": replayer.fork_paths if keep_fork else []})
    store.finish_run(identity.run_id, final, None if final == "diverged" else result_code, error)
    log.info("replay %s: %s (exit %d)", identity.run_id, final, result_code)
    return ReplayResult(result_code, identity.run_id, source["run_id"],
                        "live" if live and final != "interrupted" else final, app_exit, report,
                        branch_id, replayer.answered, list(replayer.fork_paths),
                        list(replayer.blocked), live_info=replayer.live_info)


def _shown_sets(replayer, redactor) -> dict:
    """What ``--set`` changed, as recorded: text values redacted."""
    def shown(value):
        if isinstance(value, str):
            return redactor.redact_text(value)
        if isinstance(value, dict):
            return {k: shown(v) for k, v in value.items()}
        return value
    return shown(replayer.plan.sets)
