"""Run one generated program sequentially and under the runtime, and say what differs
(T-INF-DIFF).  Models and services are deterministic functions of their input, so any change in
the order of an agent's calls shows in a value; each call also sleeps for a few milliseconds
that depend on its input and the program's seed, so the order calls finish in is shuffled."""

from __future__ import annotations

import faulthandler
import hashlib
import os
import random
import shutil
import tempfile
import threading
import time
from typing import Any, Dict, List, Tuple

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, ServiceNode, Workflow
from motif_ai.core.agent_fifo import agent_fifo_settings, configure_agent_fifo
from motif_ai.runtime import rt
from motif_ai.runtime.provenance import ProvenanceRecorder
from motif_ai.runtime.redact import build_redactor
from motif_ai.runtime.runstore import RunStore
from motif_ai.runtime.transform import transform_source

from .diff_programs import AGENTS, MARK, Program

MAX_DELAY_S = 0.008


def _delay(seed: int, *key: Any) -> float:
    return random.Random(f"{seed}/{'/'.join(map(str, key))}").random() * MAX_DELAY_S


def _tag(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:6]


class Env:
    """A workflow with three agents and three services, and what they were asked to do."""

    def __init__(self, seed: int) -> None:
        self.calls: Dict[str, List[Tuple[int, str, str]]] = {a: [] for a in AGENTS}
        self.effects: List[str] = []
        self.service_calls: Dict[str, List[str]] = {"pure": [], "eff": [], "boom": []}
        self._lock = threading.Lock()
        self.wf = Workflow("diff", memory=MemoryConfig(
            durable=False, require_vectors=False, pre_retrieval=False, ledger_tokens=0,
            maintenance=MaintenanceConfig(enabled=False)))
        for name in AGENTS:
            AgentNode(self.wf, name, role=f"agent {name}", llm=CustomLLM(self._model(name, seed)))
        ServiceNode(self.wf, "pure", self._service("pure", seed, effect=False))
        ServiceNode(self.wf, "eff", self._service("eff", seed, effect=True), effects=True)
        ServiceNode(self.wf, "boom", self._service("boom", seed, effect=False))

    def _model(self, name: str, seed: int):
        count = [0]

        def generate(prompt, context=None, **kw):
            text = context[-1].content.split("\n\n")[0]
            with self._lock:
                count[0] += 1
                n = count[0]
            time.sleep(_delay(seed, name, text, n))
            if MARK in text:
                raise RuntimeError(f"{name} failed on {text}")
            reply = f"{name}{n}:{_tag(text)}"
            with self._lock:
                self.calls[name].append((n, text, reply))
            return reply
        return generate

    def _service(self, name: str, seed: int, effect: bool):
        def run(text):
            with self._lock:
                self.service_calls[name].append(text)            # in the order the calls began
            time.sleep(_delay(seed, name, text))
            if name == "boom" or effect:
                if MARK in text:
                    raise RuntimeError(f"{name} failed on {text}")
            if effect:
                with self._lock:
                    self.effects.append(text)
            return f"{name}({text})"
        return run

    def history(self) -> Dict[str, List[Tuple[str, str]]]:
        return {a: [(m.role, m.content) for m in self.wf.get_history(a)] for a in AGENTS}


def _ops(store: RunStore) -> List[Tuple[str, str, str, int]]:
    assert store.flush(10)
    rows = store._query("SELECT kind, node_id, state, after_failure FROM ops ORDER BY seq")
    return [(r["kind"], r["node_id"], r["state"], r["after_failure"]) for r in rows]


def run_once(program: Program, transformed: bool) -> Dict[str, Any]:
    """Run ``program`` on a fresh workflow, as written or through the transformer and ``rt``."""
    env = Env(program.seed)
    folder = tempfile.mkdtemp(prefix="diff-")
    store = RunStore(os.path.join(folder, "r.db"))
    store.begin_run(run_id="r", application_id="diff", argv=["a"], code_hash="h", config={}, host={})
    recorder = ProvenanceRecorder(store, "r", build_redactor(env={}), "refs")
    recorder.install()
    old = agent_fifo_settings()
    result = transform_source(program.source, "prog.py") if transformed else None
    # A source with nothing to start early is run as written, as the import hook does.
    code = (result.compile() if result is not None and result.tree is not None
            else compile(program.source, "prog.py", "exec", dont_inherit=True))
    import types
    state: Dict[str, Any] = {"k": [], "d": {}, "s": set(), "n": {"0": 0, "1": 0, "2": 0}, "g": {},
                             "r": [], "o": types.SimpleNamespace(count=0)}
    namespace: Dict[str, Any] = {"LOCK": threading.Lock(), "STATE": state}
    exec(code, namespace)
    log: List[Any] = []
    # A run that does not end (a deadlock in the runtime) is reported with every thread's stack.
    faulthandler.dump_traceback_later(float(os.environ.get("MOTIF_DIFF_WATCHDOG_S", "120")),
                                      exit=True)
    try:
        if transformed:
            configure_agent_fifo(True)
            rt.configure(True, program.window)
        try:
            value, error = namespace["run"](env.wf, log), None
        except BaseException as exc:                        # noqa: BLE001
            value, error = None, (type(exc).__name__, str(exc))
        finally:
            rt.configure(False)
            configure_agent_fifo(old["enabled"], old["timeout_s"], old["on_timeout"])
        return {"value": value, "log": log, "error": error, "calls": env.calls, "state": state, "service_calls": env.service_calls,
                "effects": env.effects, "history": env.history(), "ops": _ops(store)}
    finally:
        faulthandler.cancel_dump_traceback_later()
        recorder.uninstall()
        env.wf.close_sync()
        store.close()
        shutil.rmtree(folder, ignore_errors=True)


def differences(program: Program) -> List[str]:
    """What differs between the sequential run and the runtime run (empty: equivalent)."""
    sequential = run_once(program, transformed=False)
    runtime = run_once(program, transformed=True)
    found: List[str] = []
    if program.loop:
        return _loop_differences(sequential, runtime)
    if sequential["error"] != runtime["error"]:
        found.append(f"error: {sequential['error']} != {runtime['error']}")
    if sequential["error"] is None:
        for key in ("value", "calls", "effects", "history"):
            if sequential[key] != runtime[key]:
                found.append(f"{key}: {sequential[key]!r} != {runtime[key]!r}")
        seq_ops = [o[:3] for o in sequential["ops"]]
        run_ops = [o[:3] for o in runtime["ops"]]
        if seq_ops != run_ops:
            found.append(f"ops: {seq_ops} != {run_ops}")
        return found
    return found + _after_failure(sequential, runtime)


def _after_failure(sequential: Dict[str, Any], runtime: Dict[str, Any]) -> List[str]:
    """After a failure the runtime may have done more than the program would (running calls
    finish), never less and never differently up to the failure: spec 9.5, with the effects a
    program would not have reached held to exactly what it did."""
    found: List[str] = []
    seq_ops = [o[:3] for o in sequential["ops"]]
    ran = [o for o in runtime["ops"] if o[2] != "cancelled"]
    if [o[:3] for o in ran[:len(seq_ops)]] != seq_ops:
        found.append(f"ops up to the failure: {seq_ops} != {[o[:3] for o in ran[:len(seq_ops)]]}")
    for later in ran[len(seq_ops):]:
        if later[3] != 1 and later[2] == "running":
            found.append(f"a call after the failure was left running: {later}")
    if sequential["effects"] != runtime["effects"]:
        found.append(f"effects after a failure: {sequential['effects']} != {runtime['effects']}")
    for agent in AGENTS:
        mine, theirs = sequential["history"][agent], runtime["history"][agent]
        if theirs[:len(mine)] != mine:
            found.append(f"history of {agent} is not an extension of the sequential one")
        done = sequential["calls"][agent]
        if runtime["calls"][agent][:len(done)] != done:
            found.append(f"calls of {agent} differ before the failure")
    return found


def _loop_differences(sequential: Dict[str, Any], runtime: Dict[str, Any]) -> List[str]:
    """A loop's iterations overlap, so the ops are not in the order of a sequential run: what must
    be equal is the outcome (value, the reductions in ``log`` and ``STATE``, effects, each agent's
    calls and history) and the ops as a set.  After a failure the runtime may have started more
    calls of later iterations (they were already running), so calls and histories may extend the
    sequential ones; the reductions of the iterations before the failure, and of the failing one up
    to it, and the effects, must be exactly the sequential ones."""
    found: List[str] = []
    if sequential["error"] != runtime["error"]:
        found.append(f"error: {sequential['error']} != {runtime['error']}")
    for key in ("log", "state", "effects"):
        if sequential[key] != runtime[key]:
            found.append(f"{key}: {sequential[key]!r} != {runtime[key]!r}")
    if sequential["error"] is None:
        for key in ("value", "calls", "history", "service_calls"):
            if sequential[key] != runtime[key]:
                found.append(f"{key}: {sequential[key]!r} != {runtime[key]!r}")
        seq_ops = sorted(o[:3] for o in sequential["ops"])
        run_ops = sorted(o[:3] for o in runtime["ops"])
        if seq_ops != run_ops:
            found.append(f"ops: {seq_ops} != {run_ops}")
        return found
    for later in runtime["ops"]:
        if later[2] == "running":
            found.append(f"a call was left running after the failure: {later}")
    for service, done in sequential["service_calls"].items():
        if runtime["service_calls"][service][:len(done)] != done:
            found.append(f"calls of the service {service} differ before the failure")
    for agent in AGENTS:
        mine, theirs = sequential["history"][agent], runtime["history"][agent]
        if theirs[:len(mine)] != mine:
            found.append(f"history of {agent} is not an extension of the sequential one")
        done = sequential["calls"][agent]
        if runtime["calls"][agent][:len(done)] != done:
            found.append(f"calls of {agent} differ before the failure")
    return found
