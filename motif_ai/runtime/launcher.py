"""Launcher (FR-APP-01/02, FR-FT-01/02): run the entry script once, in this interpreter.

``sys.argv = [PATH, *ARGS]``, ``__name__ == "__main__"``, working directory and environment
unchanged, ``sys.path[0]`` the script's folder (as ``python PATH``).  No code is transformed in
M1.  The exit status is the application's: ``SystemExit`` code, 1 for an uncaught exception,
128+N for signal N (SIGINT 130, SIGTERM 143).
"""

from __future__ import annotations

import dataclasses
import faulthandler
import hashlib
import json
import logging
import os
import runpy
import signal
import sys
import threading
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from motif_ai.core.agent_fifo import configure_agent_fifo
from motif_ai.core.episode import configure_episode_concurrency
from motif_ai.core.cpu_permits import configure_cpu_permits
from motif_ai.core.embedding import set_embedder_threads
from motif_ai.core.executor import configure_executor
from motif_ai.core.exceptions import PolicyViolationError
from motif_ai.core.interrupts import RunSuspended
from motif_ai.core.memory import configure_vector_search
from motif_ai.core.observability import set_run_trace
from motif_ai.core.isolation import configure_isolation, runner as _isolation_runner
from motif_ai.core.permits import configure_provider_limits
from motif_ai.core.providers.mcp import set_allowed_connectors, set_allowed_hosts, set_auto_approve
from motif_ai.core.provenance_sink import configure_sink
from motif_ai.core.tool_runtime import configure_tool_lag
from motif_ai.runtime.config import Config, ConfigError, load_config
from motif_ai.core.pricing import validate_price
from motif_ai.runtime import coderef
from motif_ai.runtime.provenance import ProvenanceRecorder
from motif_ai.runtime.runjournal import RunJournal, rebuild_rows, unanswered
from motif_ai.runtime.ordering import build_rule
from motif_ai.runtime.redact import build_redactor
from motif_ai.runtime.identity import Identity, make_identity
from motif_ai.runtime import resources as _resources_module
from motif_ai.runtime.procpool import ProcessIsolation
from motif_ai.runtime.resources import Resources, cpu_permits, discover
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
    configure_provider_limits(config.providers, config.adaptive_providers)
    set_allowed_hosts(config.mcp_allowed_hosts)
    set_auto_approve(config.mcp_auto_approve)
    set_allowed_connectors(config.mcp_allowed_connectors)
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
    workers = (cpu_permits(resources.cpu_eff, config.cpu_reserve) if config.process_workers == "auto"
               else config.process_workers)
    configure_isolation(ProcessIsolation(workers, config.max_tasks_per_child, config.shutdown_grace_s,
                                         config.process_task_timeout_s))
    configure_tool_lag(config.tool_loop_lag_warn_s)
    configure_episode_concurrency(config.episode_concurrency == "on", config.max_inflight)
    log.debug("embedder threads %d, vector slots %d (wait %s), cpu permits %s, "
              "%d CPU(s) busy at launch", threads, slots, config.vector_wait, permits, busy)


def _start_transform(config: Config, root: str, script: str, rule=None, nondet: bool = False):
    """Load the application through the transformer: Tier S1 (spec 9.2, calls start early) with
    ``parallelism = "on"``, and the ``datetime`` rewrite that records the clock (FR-RSM-04) when
    ``nondet``.  Returns the hook, or ``None`` when there is nothing to rewrite."""
    s1 = config.parallelism == "on"
    if s1 and config.agent_fifo != "on":
        log.warning("parallelism is on but agent_fifo is off: calls to one agent would not keep "
                    "their order, so calls are not started early")
        s1 = False
    if not s1 and not nondet:
        return None
    from motif_ai.core.datadir import data_dir
    from motif_ai.runtime import rt
    from motif_ai.runtime.importhook import ApplicationHook
    hook = ApplicationHook(root, script, config.include, config.exclude,
                           os.path.join(data_dir(), "transform-cache"), s1=s1, nondet=nondet)
    if s1:
        rt.configure(True, config.window, config.loops == "on", rule)
    hook.install()
    global _hook
    _hook = hook
    return hook


_hook = None


@dataclass
class Hitl:
    """What a person asked for on the command line about interrupts and guardrails."""
    mode: Optional[str] = None                    # --hitl; None: the configuration's
    inputs: dict = None                           # --input KEY=JSON, parsed
    reject_rest: bool = False                     # resume: reject the interrupts left unanswered
    override_guardrails: bool = False             # --override-guardrails
    approve: tuple = ()                           # --approve SELECTOR (repeatable)
    pause_before: tuple = ()                      # --pause-before SELECTOR
    pause_after: tuple = ()                       # --pause-after SELECTOR
    pause_on: tuple = ()                          # --pause-on KIND
    events: Optional[str] = None                  # run --events FILE|-  (JSON lines, live)
    serve_timeout_s: float = 300.0                # serve: how long a call waits for an answer (0: no limit)

    def __post_init__(self) -> None:
        self.inputs = dict(self.inputs or {})


def _compile_guardrails(config: Config, env: Optional[Mapping[str, str]]):
    """The application-wide guardrails: Agent OS's (mandatory, first), then the configuration's."""
    from motif_ai.core import guardrails
    environment = os.environ if env is None else env
    guards, prompts = [], []
    raw = environment.get("MOTIF_AGENTOS_GUARDRAILS")
    try:
        if raw:
            try:
                spec = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"MOTIF_AGENTOS_GUARDRAILS is not JSON: {exc}") from None
            g, p = guardrails.compile_spec(spec, "agentos", mandatory=True)
            guards, prompts = guards + g, prompts + p
        g, p = guardrails.compile_spec(config.guardrails_spec() or None, "config")
        guards, prompts = guards + g, prompts + p
    except ValueError as exc:
        raise LaunchError(str(exc)) from None
    return guards, prompts


def _with_points(config: Config, hitl: Hitl) -> Config:
    """``config`` with the interrupt points of the command line added to those of the
    configuration (FR-HITL-06); the run records the union, so a resume applies the same."""
    def union(have, more):
        return tuple(dict.fromkeys((*have, *more)))
    return dataclasses.replace(
        config, hitl_approve=union(config.hitl_approve, hitl.approve),
        hitl_pause_before=union(config.hitl_pause_before, hitl.pause_before),
        hitl_pause_after=union(config.hitl_pause_after, hitl.pause_after),
        hitl_pause_on=union(config.hitl_pause_on, hitl.pause_on))


def _contracted(config: Config, resources: Resources, env):
    """``(resources, config)`` under the Agent OS Resource Contract (``MOTIF_AGENTOS_RESOURCES``):
    it only caps CPUs, memory, ``max_inflight`` and the provider limits (FR-AOS)."""
    res = _resources_module
    try:
        spec = res.parse_contract((os.environ if env is None else env).get(res.CONTRACT_ENV))
    except ValueError as exc:
        raise LaunchError(str(exc), 2) from None
    if not spec:
        return resources, config
    resources = res.apply_contract(resources, spec)
    changes: dict = {}
    cap = spec.get("max_inflight")
    if cap is not None and cap < config.max_inflight:
        resources.capped["max_inflight"] = {"from": config.max_inflight, "to": cap}
        changes["max_inflight"] = cap
    providers = dict(config.providers)
    for endpoint, limit in spec.get("providers", {}).items():
        have = providers.get(endpoint)
        if have is None or limit < have:
            providers[endpoint] = limit
            resources.capped.setdefault("providers", {})[endpoint] = {"from": have, "to": limit}
    if providers != dict(config.providers):
        changes["providers"] = providers
    return resources, (dataclasses.replace(config, **changes) if changes else config)


def _load_policy(config: Config, env):
    """The policy of the run: Agent OS's (``MOTIF_AGENTOS_POLICY``) and ``[policy]``, the
    stricter value of each key; ``None`` when neither is set."""
    from motif_ai.core import policy
    raw = (os.environ if env is None else env).get("MOTIF_AGENTOS_POLICY")
    merged = None
    try:
        if raw and raw.strip():
            try:
                spec = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"MOTIF_AGENTOS_POLICY is not JSON: {exc}") from None
            merged = policy.parse(spec, "MOTIF_AGENTOS_POLICY")
        local = config.policy_spec()
        if local:
            merged = policy.merge(merged, policy.parse(local, "[policy]"))
    except ValueError as exc:
        raise LaunchError(str(exc), 2) from None
    return merged


def _check_hitl(config: Config, hitl: Hitl, env) -> None:
    """Refuse what cannot work before anything is recorded (exit status 2)."""
    from motif_ai.core import pauses
    _compile_guardrails(config, env)
    try:
        pauses.configure(config.hitl_approve, config.hitl_pause_before, config.hitl_pause_after,
                         config.hitl_pause_on)
    except ValueError as exc:
        raise LaunchError(str(exc), 2) from None
    finally:
        pauses.configure()
    policy = _load_policy(config, env)
    if "budget" in config.hitl_pause_on and (policy is None or not policy.limited()):
        raise LaunchError("--pause-on budget needs a limit to pause at: set max_turns or "
                          "max_tokens in [policy] or in MOTIF_AGENTOS_POLICY", 2)


def _start_hitl(config: Config, hitl: Hitl, journal, redactor, env, reject=(), usage=(0, 0),
                answers_dir=None, inputs=None, inbox_dir=None):
    """Install the application-wide guardrails and what answers interrupts for one run."""
    from motif_ai.core import guardrails, interrupts, pauses, policy
    from motif_ai.runtime import hitl as hitl_module
    mode = hitl.mode or config.hitl_mode
    policy.configure(_load_policy(config, env), usage[0], usage[1],
                     pause_on_budget="budget" in config.hitl_pause_on)
    pauses.configure(config.hitl_approve, config.hitl_pause_before, config.hitl_pause_after,
                     config.hitl_pause_on)
    guards, prompts = _compile_guardrails(config, env)
    guardrails.configure(guards, prompts, hitl.override_guardrails, redactor.redact)
    guardrails.reset_counters()
    controller = hitl_module.Controller(mode, hitl.inputs if inputs is None else inputs, journal, redactor.redact,
                                        set(reject), answers_dir, config.hitl_ui_timeout_s, inbox_dir,
                                        hitl.serve_timeout_s)
    interrupts.configure_controller(controller)
    if hitl.override_guardrails:
        log.warning("--override-guardrails: guardrail blocks and escalations are let through "
                    "(each is recorded as overridden); Agent OS guardrails still apply")
    return controller


def _stop_hitl() -> None:
    from motif_ai.core import guardrails, interrupts, pauses, policy
    guardrails.configure()
    pauses.configure()
    policy.configure()
    controller = getattr(interrupts, "_controller", None)
    interrupts.configure_controller(None)
    if controller is not None and hasattr(controller, "stop"):
        controller.stop.set()                           # a wait for an answer ends with the run


def _open_events_target(hitl: Hitl):
    """Where ``--events`` writes: a file opened now (so a bad path is a usage error before
    anything runs) or standard output (``-``)."""
    if not hitl.events:
        return None
    if hitl.events == "-":
        return -1
    try:
        return open(hitl.events, "a", encoding="utf-8")
    except OSError as exc:
        raise LaunchError(f"--events {hitl.events}: {exc}", 2) from None


def _start_events(config: Config, run_id: str, recorder, redactor, target, identity):
    """Number the events of this run, keep them in the run store, and write them to ``--events``
    as they happen (redacted).  Returns what :func:`_stop_events` needs."""
    from motif_ai import events
    sink = recorder.record_event if (recorder is not None and config.events == "on") else None
    events.begin_run(run_id, sink)
    sub = None
    if target is not None:
        redact = redactor.redact

        def write(event):
            line = json.dumps({**event, "data": redact(event["data"])}, default=str) + "\n"
            if target == -1:
                os.write(1, line.encode("utf-8"))          # one write: a line is never split
            else:
                target.write(line)
                target.flush()
        sub = events.subscribe(write)
    events.publish("run.started", data={"application_id": identity.application_id,
                                        "trace_id": identity.trace_id})
    return sub, target


def _stop_events(handle, status: str, code: int) -> None:
    from motif_ai import events
    events.publish("run.finished", data={"status": status, "exit_code": code})
    events.end_run()
    sub, target = handle
    if sub is not None:
        sub.close()
    if target not in (None, -1):
        target.close()


def _note_policy_start(store, run_id: str, usage) -> None:
    """What the policy had counted when this run began (a resume carries its source's), so that a
    later resume can add up the whole run."""
    from motif_ai.core import policy
    if policy.active():
        store.set_run_note(run_id, "policy_start", {"turns": usage[0], "tokens": usage[1]})


def _resume_usage(store, source: dict):
    """``(turns, tokens)`` a run being resumed has already used: what it started with, plus the
    turns it finished and the tokens its recorded turns used (read from the store, so a crashed
    run counts too)."""
    try:
        notes = json.loads(source.get("config_json") or "{}")
    except ValueError:
        notes = {}
    start = notes.get("policy_start") if isinstance(notes.get("policy_start"), dict) else {}
    turns = int(start.get("turns", 0))
    tokens = int(start.get("tokens", 0))
    run_id = source["run_id"]
    turns += store._query("SELECT COUNT(*) AS n FROM ops WHERE run_id=? AND kind!='service' "
                          "AND state IN ('completed','failed')", (run_id,))[0]["n"]
    for row in store.iter_query("SELECT usage_json FROM turn_provenance WHERE run_id=?", (run_id,)):
        try:
            usage = json.loads(row["usage_json"] or "{}")
            tokens += int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
        except (ValueError, TypeError):
            continue
    return turns, tokens


def _unmatched_points(status: str, code: int, error):
    """A pause or approval that never happened in a run that completed is an error: it was asked
    for and silently did not take place (call before :func:`_stop_hitl`)."""
    from motif_ai.core import pauses
    if status != "completed":
        return status, code, error, None
    missed = pauses.unmatched()
    if not missed:
        return status, code, error, None
    message = ("declared but never reached in this run: " + ", ".join(repr(p) for p in missed)
               + " (a selector names a workflow, agent, node or tool by name; check the spelling)")
    return "failed", 1, {"type": "UnmatchedPausePoint", "message": message, "traceback": ""}, message


def _suspended(controller, status: str, code: int, error):
    """A run whose interrupts were not answered did not finish, however it ended."""
    if controller is not None and controller.pending and status in ("completed", "failed"):
        return "suspended", 7, None
    return status, code, error


def _start_nondet(config: Config, journal, *, answers=None, gates=None, replayer=None):
    """Record the clock, random numbers and uuids of application code (FR-RSM-04) and answer
    ``version_gate`` (FR-RSM-06) for the length of the run; with ``answers`` (a resume or a replay)
    answer them instead.  ``None`` when the run keeps no text (``capture=refs``)."""
    if config.capture != "full":
        return None
    from motif_ai.core.replay_hook import configure_gates
    from motif_ai.runtime import nondet
    state = nondet.NondetState(
        config.nondeterminism_cap, journal, answers, gates,
        on_mismatch=replayer.nondet_mismatch if replayer is not None else None,
        beyond_is_live=(lambda: replayer.resume) if replayer is not None else (lambda: True),
        live_probe=(lambda: replayer.live) if replayer is not None else (lambda: False))
    if replayer is not None:
        replayer.nondet = state
    nondet.install(state)
    configure_gates(state.gate)
    return state


def _link_gaps(hook, state) -> None:
    """A module that calls ``datetime.now()`` and could not be rewritten is a gap in the record:
    the run is marked as not exact the moment it is found."""
    if hook is not None and state is not None:
        hook.compiler.on_gap = lambda path, why: state.flag(f"transform {path}", why)


def _stop_nondet(state, store: RunStore, run_id: str) -> None:
    if state is None:
        return
    from motif_ai.core.replay_hook import configure_gates
    from motif_ai.runtime import nondet
    nondet.uninstall()
    configure_gates(None)
    note = state.note()
    try:
        blob = state.blob()
        if blob is not None and store.available:
            note["ref"] = store.put_run_blob(run_id, blob)
    except OSError as exc:
        state.flag("record", f"the record could not be stored: {exc}")
        note = state.note()
    store.set_run_note(run_id, "nondet", note)
    if not note["exact"]:
        log.warning("run %s cannot be resumed or replayed exactly: %s", run_id,
                    "; ".join(f"{k}: {v}" for k, v in note["flags"].items()))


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
    set_allowed_hosts(None)
    set_auto_approve(None)
    set_allowed_connectors(None)
    configure_vector_search()
    configure_agent_fifo(False)
    configure_cpu_permits(None)
    isolation = _isolation_runner()
    configure_isolation(None)
    if isolation is not None:
        isolation.close()                         # workers: running calls finish within the grace
    configure_tool_lag(None)
    configure_episode_concurrency(False)
    configure_sink(None)
    try:
        set_embedder_threads(None)              # no effect once the embedder is loaded
    except RuntimeError:
        pass


def _open_journal(store: RunStore, run_id: str, config: Config, application_id: str,
                  parent: Optional[str] = None) -> Optional[RunJournal]:
    """The run journal (FR-RSM-02), unless it is off or the run keeps no text (``capture=refs``:
    a journal holds the values themselves)."""
    if config.journal != "on":
        return None
    if config.capture != "full":
        log.info("run journal off: capture=%s keeps no text, so the run cannot be resumed",
                 config.capture)
        return None
    journal = RunJournal(store.journal_path(run_id), run_id, config.journal_fsync,
                         {"app": application_id, "parent": parent})
    return None if journal.failed else journal


def _close_journal(journal: Optional[RunJournal], status: str, store: RunStore,
                   run_id: str) -> None:
    """A run that completed needs no journal; one that did not keeps it for ``resume`` (and says
    when the journal itself could not be kept whole, so that a resume refuses it)."""
    if journal is None:
        return
    if status == "completed":
        journal.remove()
        return
    journal.close(status)
    store.set_run_note(run_id, "journal", {"complete": journal.failed is None,
                                           "why": journal.failed})


def _code_identity(script: str, config: Config):
    """``(code reference, diff text or None)`` of the repository the script lives in (M7d)."""
    return coderef.collect(os.path.dirname(os.path.abspath(script)), config.code_snapshot == "diff",
                           config.code_ignore)


def _keep_snapshot(store: RunStore, run_id: str, diff: Optional[str], redactor: Any) -> None:
    if diff and store.available:
        store.set_code_snapshot(run_id, redactor.redact_text(diff))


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
    if isinstance(exc, RunSuspended):
        return 7, "suspended"
    return None


def run_application(script: str, args: Sequence[str] = (), *,
                    config_file: Optional[str] = None,
                    overrides: Optional[Mapping[str, Any]] = None,
                    env: Optional[Mapping[str, str]] = None,
                    print_level: str = DEFAULT_PRINT, hitl: Optional[Hitl] = None,
                    entry: Any = None) -> int:
    """Run ``script`` under the runtime and return its exit status.  ``entry`` (``serve``) replaces
    running the script as ``__main__``: ``entry.check(config)`` may refuse a configuration and
    ``entry(ctx, load)`` runs, where ``load(name)`` runs the script as module ``name`` and returns
    its namespace.

    Raises ``LaunchError`` (status 2) when the script or configuration is unusable.
    ``print_level`` (error | warn | info | all) sets how much of the runtime's own diagnostics
    goes to stderr."""
    if print_level not in PRINT_LEVELS:
        raise LaunchError(f"--print must be one of {', '.join(PRINT_LEVELS)}")
    with _Printing(print_level):
        return _run_application(script, args, config_file, overrides, env, hitl or Hitl(), entry)


def _run_application(script, args, config_file, overrides, env, hitl, entry=None) -> int:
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
    config = _with_points(config, hitl)
    _check_hitl(config, hitl, env)
    if entry is not None:
        entry.check(config)
    events_target = _open_events_target(hitl)

    try:
        redactor = build_redactor(config.redact_patterns, env)     # Agent OS may supply it
        ordering_rule = build_rule(env)                            # so may the loop ordering rule
    except ConfigError as exc:
        raise LaunchError(str(exc)) from None

    resources, config = _contracted(config, discover(), env)
    identity = make_identity(config.name, script, root, env)
    code_ref, code_diff = _code_identity(script, config)
    store = RunStore(db_path_for(identity.application_id), best_effort=True)
    store.use_media_store(config.media_store, check=False)
    ctx = RunContext(identity, config, resources, store, script, root)

    log.info("application %s, run %s", identity.application_id, identity.run_id)
    log.info("config sources: %s", ", ".join(config.sources) or "defaults only")
    log.debug("effective config: %s", config.to_dict())
    log.debug("resources: %s", resources.to_dict(config.cpu_reserve))
    log.info("run store: %s%s", store.path, "" if store.available else " (unavailable)")
    crashed = store.mark_crashed()                          # FR-FT-02
    if crashed:
        log.info("marked %d earlier run(s) as crashed: %s", len(crashed), ", ".join(crashed))
        for dead in crashed:                                # what their journals know of their ops
            rebuild_rows(store, dead, store.journal_path(dead))
    pruned = store.prune(config.runs_keep)
    log.debug("pruned %d old run(s) (keep %d, source %s)", pruned, config.runs_keep,
              config.retention_source)
    store.begin_run(run_id=identity.run_id, application_id=identity.application_id,
                    argv=redactor.redact_argv([script, *args]), code_hash=code_hash,
                    config=config.to_dict(), host=resources.to_dict(config.cpu_reserve),
                    trace_id=identity.trace_id, code_ref=code_ref)
    _keep_snapshot(store, identity.run_id, code_diff, redactor)
    log.info("code %s", coderef.label(code_ref))
    log.info("trace %s%s", identity.trace_id,
             f" (parent span {identity.parent_span_id})" if identity.parent_span_id else "")

    recorder = None
    if store.available:
        journal = _open_journal(store, identity.run_id, config, identity.application_id)
        recorder = ProvenanceRecorder(store, identity.run_id, redactor, config.capture, journal,
                                     media=config.media, media_cap=config.media_cap_mb << 20,
                                     objective=config.objective, prices=config.prices)

    saved_argv, saved_path = sys.argv, list(sys.path)
    hook = None
    nd_state = None
    controller = None
    signals = _Signals(ctx)
    status, code, error = "completed", 0, None
    fault_file = None
    event_handle = None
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
        if recorder is not None:
            nd_state = _start_nondet(config, recorder.journal)
        controller = _start_hitl(config, hitl, recorder.journal if recorder is not None else None,
                                 redactor, env, answers_dir=store.answers_path(identity.run_id))
        _note_policy_start(store, identity.run_id, (0, 0))
        event_handle = _start_events(config, identity.run_id, recorder, redactor, events_target,
                                     identity)
        hook = _start_transform(config, root, script, ordering_rule, nondet=nd_state is not None)
        _link_gaps(hook, nd_state)
        store.set_status(identity.run_id, "inprogress")
        log.info("application started")
        if entry is not None:
            entry(ctx, (lambda name: hook.run_script(script, name)) if hook is not None
                  else (lambda name: runpy.run_path(script, run_name=name)))
        elif hook is not None:
            hook.run_script(script)
        else:
            runpy.run_path(script, run_name="__main__")
    except BaseException as exc:
        outcome = _outcome(exc)
        if outcome is not None:
            code, status = outcome
        else:
            code, status, error = (6 if isinstance(exc, PolicyViolationError) else 1, "failed",
                                   _report_crash(exc, script))
    finally:
        _stop_parallelism(hook, store, identity.run_id)
        signals.restore()
        set_run_trace(None)
        _reset_limits()
        _stop_nondet(nd_state, store, identity.run_id)
        status, code, error = _suspended(controller, status, code, error)
        status, code, error, missed = _unmatched_points(status, code, error)
        if missed:
            log.error("%s", missed)
        if event_handle is None and events_target not in (None, -1):
            events_target.close()
        if event_handle is not None:
            _stop_events(event_handle, status, code)
        _stop_hitl()
        if recorder is not None:
            recorder.close()
            _price_notice(recorder, root)
            _note_code(store, identity.run_id, root, script)
            _close_journal(recorder.journal, status, store, identity.run_id)
        _disable_faulthandler(fault_file, store.fault_path(identity.run_id))
        sys.argv, sys.path[:] = saved_argv, saved_path
        _current = None
        sys.stdout.flush()
        sys.stderr.flush()
        store.finish_run(identity.run_id, status, code, error)
        store.close()
        log.info("run %s: %s (exit %d)", identity.run_id, status, code)
    return code


def _price_notice(recorder: ProvenanceRecorder, root: str) -> None:
    """After a run: models that were called but have no price are named, and on a terminal the person is asked
    for one (blank skips; nothing is asked when input or output is not a terminal).  An answer is appended to
    ``motif-ai.toml`` as ``[prices."MODEL"]``, so the next run has a cost.  A cost is never made up."""
    if not recorder.unpriced:
        return
    names = sorted(recorder.unpriced)
    sys.stderr.write(f"motif-ai: no price for {', '.join(names)}: its cost is not shown (give "
                     "LLM(price={'input': ..., 'output': ...}) or [prices.\"MODEL\"] in motif-ai.toml; USD per "
                     "million tokens)\n")
    sys.stderr.flush()
    try:
        interactive = sys.stdin.isatty() and sys.stderr.isatty()
    except (AttributeError, ValueError):
        interactive = False
    if not interactive:
        return
    path = os.path.join(root, "motif-ai.toml")
    for model in names:
        if not model.isprintable() or '"' in model or "\\" in model:
            continue
        try:
            given = []
            for key in ("input", "output"):
                answer = input(f"price of {model}, {key} (USD per million tokens, blank to skip): ").strip()
                if not answer:
                    break
                given.append(float(answer))
            if len(given) < 2:
                continue
            price = validate_price({"input": given[0], "output": given[1]})
            with open(path, "a+", encoding="utf-8") as handle:
                handle.seek(0)
                if f'[prices."{model}"]' in handle.read():
                    continue
                handle.write(f'\n[prices."{model}"]\ninput = {price["input"]}\noutput = {price["output"]}\n')
            sys.stderr.write(f"motif-ai: saved the price of {model} in {path}\n")
        except (ValueError, EOFError, OSError) as exc:
            sys.stderr.write(f"motif-ai: price of {model} not saved ({exc})\n")
            break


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
    downstream: Optional[dict] = None           # --downstream: what ran live, what was answered, what was found late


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
    from motif_ai.runtime import replay as rp
    from motif_ai.runtime.identity import uuid7
    from motif_ai.runtime.runstore import AmbiguousRun, RunNotFound, find_run
    try:
        store, source = find_run(run_prefix)
    except (RunNotFound, AmbiguousRun) as exc:
        raise LaunchError(str(exc)) from None
    try:
        return _replay_in(store, source, args, config_file, force, allow_network, keep_fork,
                          env, plan, __version__, rp, uuid7)
    finally:
        store.close()


@dataclass
class _Target:
    script: str
    args: List[str]
    code_hash: str
    config: Config
    root: str
    redactor: Any
    identity: Identity
    code_ref: Dict[str, Any] = field(default_factory=dict)
    code_diff: Optional[str] = None


def _recorded_points(config: Config, source: dict) -> Config:
    """A replay or resume applies the interrupt points the run was recorded with (those of its
    command line included), not whatever the command line or the files say now: the ops of the
    pauses are in the record, and a run without them would diverge."""
    try:
        recorded = (json.loads(source.get("config_json") or "{}").get("hitl")) or {}
    except ValueError:
        recorded = {}
    if not recorded:
        return config
    return dataclasses.replace(
        config, hitl_approve=tuple(recorded.get("approve", ())),
        hitl_pause_before=tuple(recorded.get("pause_before", ())),
        hitl_pause_after=tuple(recorded.get("pause_after", ())),
        hitl_pause_on=tuple(recorded.get("pause_on", ())))


def _target(source: dict, args: Optional[Sequence[str]], config_file: Optional[str],
            env: Optional[Mapping[str, str]], overrides: Mapping[str, Any]) -> _Target:
    """What a replay or a resume of ``source`` runs: its script and arguments, the configuration
    and identity of the application, which must be the run's own."""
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
                                   overrides=overrides)
        redactor = build_redactor(config.redact_patterns, env)
    except ConfigError as exc:
        raise LaunchError(str(exc)) from None
    config = _recorded_points(config, source)
    identity = make_identity(config.name, script, root, env)
    if identity.application_id != source["application_id"]:
        raise LaunchError(
            f"run {source['run_id']} belongs to application {source['application_id']}; this "
            f"script is application {identity.application_id}", 4)
    code_ref, code_diff = _code_identity(script, config)
    return _Target(script, list(args), code_hash, config, root, redactor, identity, code_ref, code_diff)


def _code_problem(source: dict, target: "_Target") -> Optional[str]:
    """Whether the code differs from the run's: by git reference when both sides have one (the whole
    repository), else by the hash of the entry script."""
    verdict, message = coderef.compare(coderef.parse(source.get("code_ref")), target.code_ref)
    if verdict == "differs":
        return message
    if verdict == "unknown" and source.get("code_hash") and source["code_hash"] != target.code_hash:
        return f"{os.path.basename(target.script)}: changed since the run"
    return None


def _nondet_answers(store: RunStore, source: dict, note: dict):
    """What a replay answers the clock, random and uuid calls of application code with: the
    recorded calls and gates of ``source``; ``None`` for a run recorded before they were."""
    record = note.get("nondet")
    if not isinstance(record, dict):
        return None
    from motif_ai.runtime import nondet
    answers = []
    if record.get("ref"):
        try:
            answers = nondet.answers_from_blob(store.read_blob(record["ref"]))
        except (OSError, ValueError, KeyError) as exc:
            raise LaunchError(f"run {source['run_id']}'s record of clock/random calls cannot be "
                              f"read ({exc})", 4) from None
    return {"answers": answers, "gates": dict(record.get("gates") or {}), "journal": None}


def _nondet_problems(flags: dict, secrets: int = 0) -> List[str]:
    """Why a run cannot be resumed or replayed exactly (it is refused unless ``--force``)."""
    out = [f"not exactly repeatable ({name}): {detail}" for name, detail in flags.items()]
    if secrets:
        out.append(f"it made {secrets} os.urandom/secrets call(s), whose values are kept out of "
                   "the run store: they cannot be answered")
    return out


def _drive_replay(ctx: RunContext, replayer, script: str, args: Sequence[str], recorder,
                  guard, rule=None, nd: Optional[dict] = None, hitl: Optional[Hitl] = None,
                  redactor=None, env=None, journal=None, reject=(), usage=(0, 0)):
    """Run the application with ``replayer`` installed (a replay or a resume) and return
    ``(status, code, error)``.  A ``ReplayStop`` is status ``diverged``, code 1: the report is in
    the replayer.  ``nd`` (``answers``, ``gates``, ``journal``) answers the clock, random and uuid
    calls of the application from the record."""
    global _current
    from motif_ai.core.replay_hook import configure_replayer
    from motif_ai.runtime import replay as rp
    store, identity, config = ctx.store, ctx.identity, ctx.config
    saved_argv, saved_path = sys.argv, list(sys.path)
    signals = _Signals(ctx)
    status, code, error = "completed", 0, None
    hook = None
    state = None
    controller = None
    event_handle = None
    _current = ctx
    try:
        signals.install()
        set_run_trace(identity.trace_id)
        _apply_limits(config, ctx.resources)
        configure_replayer(replayer)
        if recorder is not None:
            recorder.install()
        if guard is not None:
            guard.__enter__()
        sys.argv = [script, *args]
        sys.path.insert(0, os.path.dirname(script))
        if nd is not None:
            state = _start_nondet(config, nd["journal"], answers=nd["answers"], gates=nd["gates"],
                                  replayer=replayer)
        controller = _start_hitl(config, hitl or Hitl(), journal, redactor, env, reject, usage,
                                 answers_dir=store.answers_path(identity.run_id),
                                 inbox_dir=store.answers_path(replayer.run_id))
        _note_policy_start(store, identity.run_id, usage)
        event_handle = _start_events(config, identity.run_id, recorder, redactor, None, identity)
        hook = _start_transform(config, ctx.project_root, script, rule, nondet=state is not None)
        _link_gaps(hook, state)
        store.set_status(identity.run_id, "inprogress")
        if hook is not None:
            hook.run_script(script)
        else:
            runpy.run_path(script, run_name="__main__")
    except BaseException as exc:
        outcome = _outcome(exc)
        if outcome is not None:
            code, status = outcome
        elif isinstance(exc, rp.ReplayStop):
            code, status = 1, "diverged"
        else:
            code, status = (6 if isinstance(exc, PolicyViolationError) else 1), "failed"
            if replayer.stop is None:                       # a stop the application turned into
                error = _report_crash(exc, script)          # another error is still a divergence
    finally:
        configure_replayer(None)
        if guard is not None:
            guard.__exit__(None, None, None)
        _stop_parallelism(hook, store, identity.run_id)
        signals.restore()
        set_run_trace(None)
        _reset_limits()
        _stop_nondet(state, store, identity.run_id)
        status, code, error, missed = _unmatched_points(*_suspended(controller, status, code, error))
        if missed:
            log.error("%s", missed)
        if event_handle is not None:
            _stop_events(event_handle, status, code)
        _stop_hitl()
        if recorder is not None:
            recorder.close()
            _note_code(store, identity.run_id, ctx.project_root, script)
        sys.argv, sys.path[:] = saved_argv, saved_path
        _current = None
        sys.stdout.flush()
        sys.stderr.flush()
        replayer.cleanup()
    return status, code, error


def _refuse_served(source: dict, what: str) -> None:
    """A ``serve`` run took its inputs from clients, not from the script: there is nothing to
    replay or resume (recorded, deferred: replaying client-driven runs needs recorded requests)."""
    try:
        served = (json.loads(source.get("config_json") or "{}")).get("served")
    except ValueError:
        served = None
    if served:
        raise LaunchError(f"run {source['run_id']} was a 'motif-ai serve' run: its inputs came from "
                          f"clients, so it cannot be {what}", 4)


def _replay_in(store, source, args, config_file, force, allow_network, keep_fork, env, plan,
               version, rp, uuid7) -> ReplayResult:
    _refuse_served(source, "replayed")
    target = _target(source, args, config_file, env, {"runtime.parallelism": "off"})
    script, args, code_hash = target.script, target.args, target.code_hash
    config, root, redactor, identity = target.config, target.root, target.redactor, target.identity
    problems = []
    changed_code = _code_problem(source, target)
    if changed_code:
        problems.append(changed_code)
    problems += rp.compatibility(source, root, script, config.redact_patterns, version)
    _check_hitl(config, Hitl(), env)
    notes = json.loads(source.get("config_json") or "{}")
    recorded_nd = notes.get("nondet") if isinstance(notes.get("nondet"), dict) else {}
    problems += _nondet_problems(recorded_nd.get("flags") or {}, recorded_nd.get("secret", 0))
    if problems and not force:
        raise LaunchError("the application is not the one that was recorded (use --force to "
                          "replay anyway; expect a divergence):\n  " + "\n  ".join(problems), 4)
    try:
        replayer = rp.Replayer(store, source, redactor, plan)
    except rp.ReplayUnavailable as exc:
        raise LaunchError(str(exc), 4) from None
    replayer.keep_fork = keep_fork

    resources, config = _contracted(config, discover(), env)
    store.use_media_store(config.media_store, check=False)
    ctx = RunContext(identity, config, resources, store, script, root)
    branches = store._query("SELECT COUNT(*) AS n FROM runs WHERE parent_run_id=? AND "
                            "branch_id IS NOT NULL", (source["run_id"],))[0]["n"]
    store.begin_run(run_id=identity.run_id, application_id=identity.application_id,
                    argv=redactor.redact_argv([script, *args]), code_hash=code_hash,
                    config=config.to_dict(), host=resources.to_dict(config.cpu_reserve),
                    parent_run_id=source["run_id"], trace_id=identity.trace_id,
                    code_ref=target.code_ref)
    _keep_snapshot(store, identity.run_id, target.code_diff, redactor)
    log.info("replaying run %s as %s (%d recorded op(s), %d known branch(es))",
             source["run_id"], identity.run_id, replayer.total, branches)

    guard = None if allow_network else rp.NetworkGuard(replayer.blocked)
    recorder = None
    if replayer.plan.wanted and store.available:       # the live part is a run: record it
        recorder = ProvenanceRecorder(store, identity.run_id, redactor, config.capture,
                                     media=config.media, media_cap=config.media_cap_mb << 20,
                                     objective=config.objective, prices=config.prices)

    def went_live(info) -> None:
        if guard is not None:                          # models and tools are called from here on
            guard.__exit__(None, None, None)
        sys.stderr.write(f"motif-ai: live from {info['workflow_id']}:{info['node']} (call "
                         f"{info['position']}, {info['why']}): models and tools run for real\n")
        sys.stderr.flush()
        if recorder is not None:                       # a live call answered by another model version is noted
            recorder.expect_models(rp.recorded_models(store, source["run_id"]))
    replayer.on_live = went_live
    status, code, error = _drive_replay(ctx, replayer, script, args, recorder, guard,
                                        nd=_nondet_answers(store, source, notes),
                                        redactor=redactor, env=env)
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
        "from": replayer.live_info, "downstream": replayer.downstream_report(),
        "followed_branch": replayer.followed, "tools": replayer.tool_log,
        "sets": _shown_sets(replayer, redactor) if live else None,
        "blocked_network": list(replayer.blocked), "app_exit": app_exit,
        "fork_kept": keep_fork, "forks": replayer.fork_paths if keep_fork else []})
    store.finish_run(identity.run_id, final, None if final == "diverged" else result_code, error)
    log.info("replay %s: %s (exit %d)", identity.run_id, final, result_code)
    return ReplayResult(result_code, identity.run_id, source["run_id"],
                        "live" if live and final != "interrupted" else final, app_exit, report,
                        branch_id, replayer.answered, list(replayer.fork_paths),
                        list(replayer.blocked), live_info=replayer.live_info,
                        downstream=replayer.downstream_report())


def _shown_sets(replayer, redactor) -> dict:
    """What ``--set`` changed, as recorded: text values redacted."""
    def shown(value):
        if isinstance(value, str):
            return redactor.redact_text(value)
        if isinstance(value, dict):
            return {k: shown(v) for k, v in value.items()}
        return value
    return shown(replayer.plan.sets)


# -- resume (FR-RSM-01) --------------------------------------------------------------------------
def resume_application(run_prefix: str, args: Optional[Sequence[str]] = None, *,
                       config_file: Optional[str] = None, force: bool = False,
                       from_divergence: bool = False, retry_effects: Sequence[str] = (),
                       parallelism: str = "off", env: Optional[Mapping[str, str]] = None,
                       print_level: str = DEFAULT_PRINT,
                       hitl: Optional[Hitl] = None) -> "ReplayResult":
    """Continue a run that did not finish: the application runs again, every call the run finished
    is answered from its journal and the rest run for real, against the run's own memory.

    Raises ``LaunchError`` with status 2 for a usage problem and 4 when the run cannot be resumed
    (nothing was run).  A resume that stops on a divergence or a refusal returns
    ``ReplayResult(code=4, report=...)``; the new run keeps the journal and can be resumed."""
    if print_level not in PRINT_LEVELS:
        raise LaunchError(f"--print must be one of {', '.join(PRINT_LEVELS)}")
    if parallelism not in ("on", "off"):
        raise LaunchError("--parallelism is on or off")
    from motif_ai.runtime.runstore import AmbiguousRun, RunNotFound, find_run
    try:
        store, source = find_run(run_prefix)
    except (RunNotFound, AmbiguousRun) as exc:
        raise LaunchError(str(exc)) from None
    try:
        for dead in store.mark_crashed():                   # a run whose process is gone (FR-FT-02)
            rebuild_rows(store, dead, store.journal_path(dead))
        source = store.find_runs(source["run_id"])[0]
        with _Printing(print_level):
            return _resume_in(store, source, args, config_file, force, from_divergence,
                              list(retry_effects), parallelism, env, hitl or Hitl())
    finally:
        store.close()


def _resume_in(store, source, args, config_file, force, from_divergence, retry_effects,
               parallelism, env, hitl) -> ReplayResult:
    _refuse_served(source, "resumed")
    from motif_ai import __version__
    from motif_ai.runtime import replay as rp
    from motif_ai.runtime.identity import uuid7
    from motif_ai.runtime.runjournal import read_journal
    old_path = store.journal_path(source["run_id"])
    try:
        journal = read_journal(old_path)
    except FileNotFoundError:
        raise LaunchError(
            f"run {source['run_id']} has no journal to resume from: it completed, it was "
            "recorded with capture=refs or runs.journal=off, or its journal was removed", 4
        ) from None
    target = _target(source, args, config_file, env, {"runtime.parallelism": parallelism})
    script, args, code_hash = target.script, target.args, target.code_hash
    config, root, redactor, identity = target.config, target.root, target.redactor, target.identity
    blocking, changed = rp.compatibility(source, root, script, config.redact_patterns,
                                         __version__, split=True)
    changed_code = _code_problem(source, target)
    if changed_code:
        changed.insert(0, changed_code)
    blocking += _nondet_problems(journal.flags)
    _check_hitl(config, hitl, env)
    waiting = unanswered(journal)                      # interrupts the run is waiting for
    from motif_ai.runtime import answers as _answers
    left = _answers.waiting(store.answers_path(source["run_id"]), waiting)           # left by `answer` or the UI
    hitl = dataclasses.replace(hitl, inputs={**{k: v for k, (v, _) in left.items()}, **hitl.inputs})   # --input wins
    missing = sorted(set(waiting) - set(hitl.inputs))
    if missing and not hitl.reject_rest:
        raise LaunchError(
            f"run {source['run_id']} is waiting for {len(waiting)} answer(s); missing --input for: "
            + ", ".join(missing) + " (or --reject-rest to reject the ones left)", 2)
    if blocking and not force:
        raise LaunchError("the run cannot be resumed as it was recorded (use --force to "
                          "resume anyway):\n  " + "\n  ".join(blocking), 4)
    if changed:
        log.warning("code changed since the run (a call that no longer matches stops the "
                    "resume):\n  %s", "\n  ".join(changed))
    plan = rp.LivePlan(on_divergence=from_divergence, retry_effects=retry_effects)
    try:
        replayer = rp.Resumer(store, source, redactor, journal, plan)
    except rp.ReplayUnavailable as exc:
        raise LaunchError(str(exc), 4) from None
    replayer.unordered = config.parallelism == "on"
    if config.parallelism == "on" and config.agent_fifo != "on":
        raise LaunchError("resuming with parallelism on needs agent_fifo on", 2)

    resources, config = _contracted(config, discover(), env)
    store.use_media_store(config.media_store, check=False)
    ctx = RunContext(identity, config, resources, store, script, root)
    store.begin_run(run_id=identity.run_id, application_id=identity.application_id,
                    argv=redactor.redact_argv([script, *args]), code_hash=code_hash,
                    config=config.to_dict(), host=resources.to_dict(config.cpu_reserve),
                    parent_run_id=source["run_id"], trace_id=identity.trace_id,
                    code_ref=target.code_ref)
    _keep_snapshot(store, identity.run_id, target.code_diff, redactor)
    # the new run continues the journal: one file always holds the whole run
    new_path = store.journal_path(identity.run_id)
    try:
        os.rename(old_path, new_path)
    except OSError as exc:
        store.finish_run(identity.run_id, "failed", 4, {"type": "OSError", "message": str(exc)})
        raise LaunchError(f"cannot take over the journal of run {source['run_id']}: {exc}", 4
                          ) from None
    store.set_run_note(source["run_id"], "resumed_by", identity.run_id)
    out = RunJournal(new_path, identity.run_id, config.journal_fsync,
                     {"app": identity.application_id, "parent": source["run_id"]})
    recorder = None
    if store.available:
        recorder = ProvenanceRecorder(store, identity.run_id, redactor, config.capture, out,
                                     media=config.media, media_cap=config.media_cap_mb << 20,
                                     objective=config.objective, prices=config.prices)
    log.info("resuming run %s as %s: %d call(s) finished, %d to run", source["run_id"],
             identity.run_id, sum(1 for e in journal.ops if e["outcome"]),
             sum(1 for e in journal.ops if not e["outcome"]))

    def went_live(info) -> None:
        sys.stderr.write(f"motif-ai: resuming live from {info['workflow_id']}:{info['node']} "
                         f"(call {info['position']}, {info['why']})\n")
        sys.stderr.flush()
        if recorder is not None:
            recorder.expect_models(rp.recorded_models(store, source["run_id"]))
    replayer.on_live = went_live
    rule = build_rule(env) if config.parallelism == "on" else None
    nd = None
    if journal.header.get("nd"):                    # a journal written before records: none to answer
        nd = {"answers": journal.nondet, "gates": journal.gates, "journal": out}
    status, code, error = _drive_replay(ctx, replayer, script, args, recorder, None, rule, nd,
                                        hitl, redactor, env, out, missing if hitl.reject_rest else (),
                                        _resume_usage(store, source))
    report = replayer.finish(status, code) if status in ("completed", "failed", "diverged") else None
    stopped = replayer.stop is not None
    if stopped:
        final, result_code = "failed", 4
        error = error or {"type": "ReplayStop", "message": replayer.stop.report.get("reason", "")}
    else:
        final, result_code = status, code
    _close_journal(out, final, store, identity.run_id)
    store.set_run_note(identity.run_id, "replay", {
        "of": source["run_id"], "mode": "resume", "answered": replayer.answered,
        "report": report, "from": replayer.live_info, "code_changes": changed,
        "parallelism": config.parallelism, "retry_effects": retry_effects})
    store.finish_run(identity.run_id, final, result_code, error)
    log.info("resume %s: %s (exit %d)", identity.run_id, final, result_code)
    return ReplayResult(result_code, identity.run_id, source["run_id"],
                        "diverged" if stopped else "resumed", code, report, None,
                        replayer.answered, [], list(replayer.blocked), live_info=replayer.live_info)
