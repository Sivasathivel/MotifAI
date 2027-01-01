"""Contracts for integrating a model trainer and inference server (M11a).

A MotifAI application produces interaction data and consumes models; a *trainer* fine-tunes a model from that
data, and an *inference server* serves the result.  This module is the **seam** between the application and
those systems — not the systems themselves.  When Agent OS exists it drives this seam at scale (it owns the
trainer, the inference server and the applications); everything here is shaped so Agent OS, or any trainer
reached over MCP, gRPC or a websocket, plugs in as a backend, exactly as a ``MediaStore`` or an ``LLM``
provider does.

What is here:

* ``TrainingBackend`` — submit a job, follow it, get a versioned ``ModelHandle``; ``register_trainer`` selects
  one by name (config ``training.backend``).  Transport-agnostic: MCP / gRPC / websocket are implementations.
* ``ModelHandle`` — an opaque, **versioned** reference with provenance (which job produced it, from which base,
  whether it carries only a weights **delta**), so any deployed model is identifiable and reversible.
* ``InferenceBinding`` — which model version is *currently served* for each logical model id, with the history
  needed to **roll back**, and a pause/stop control.  Inference itself reuses the ordinary ``LLM`` interface
  (point it at the inference server); this only tracks and controls what is live.
* Signals — ``training.epoch``, ``training.completed``, ``model.deployed``, ``model.rolled_back`` and
  ``loop.control`` events on the run's event bus, so applications and the control plane can react.
* ``PromotionPolicy`` — a control-plane hook consulted before a freshly trained model becomes the served one
  (require an eval, bound the change, canary).  The default allows promotion; Agent OS or an enterprise sets a
  stricter one.
* ``export_training_data`` — the data socket: recorded runs → a redacted dataset (SFT pairs, or RL trajectories).

**Boundaries (by design).** Nothing here lets an application train or promote *itself*: submitting a job and
promoting a model are control-plane actions, never an agent tool.  The hot path — serve a weights delta the
moment training finishes — is supported (``ModelHandle.is_delta``), but a promotion still passes through
``PromotionPolicy`` and every served version is kept for rollback and can be paused or stopped.  Those controls
are what keep a continuous train -> serve loop *improving* rather than drifting into model collapse or reward
hacking; they live at the control-plane layer, not in the application.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

# event names on the run's event bus (motif_ai.events); data never carries secrets or weights
EVENT_EPOCH = "training.epoch"
EVENT_COMPLETED = "training.completed"
EVENT_DEPLOYED = "model.deployed"
EVENT_ROLLED_BACK = "model.rolled_back"
EVENT_LOOP = "loop.control"

MODES = ("sft", "rl")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")      # backend names, model ids, versions


class TrainingError(Exception):
    """A training job or backend that cannot be used; the message says why."""


class PromotionRefused(TrainingError):
    """A ``PromotionPolicy`` refused to make a trained model the served one."""


# -- the model a job produces ------------------------------------------------------------------
@dataclass(frozen=True)
class ModelHandle:
    """An opaque, versioned reference to a model the inference server can serve.  Carries provenance so a
    deployed model is identifiable and reversible; ``is_delta`` with ``base`` marks a weights delta (the hot
    path transfers only the delta, not the whole model)."""

    model_id: str
    version: str
    backend: str
    is_delta: bool = False
    base: Optional[str] = None                       # ref() of the base a delta applies to
    provenance: Mapping[str, Any] = field(default_factory=dict)   # job id, mode, metrics — never secrets/weights

    def __post_init__(self) -> None:
        for name, value in (("model_id", self.model_id), ("version", self.version), ("backend", self.backend)):
            if not (isinstance(value, str) and _NAME.fullmatch(value)):
                raise ValueError(f"ModelHandle.{name} must be letters, digits, _ . : - (got {value!r})")

    def ref(self) -> str:
        return f"model:{self.backend}:{self.model_id}:{self.version}"

    def to_dict(self) -> Dict[str, Any]:
        return {"model_id": self.model_id, "version": self.version, "backend": self.backend,
                "is_delta": self.is_delta, "base": self.base, "provenance": dict(self.provenance)}

    @classmethod
    def parse(cls, data: Mapping[str, Any]) -> "ModelHandle":
        return cls(model_id=data["model_id"], version=data["version"], backend=data["backend"],
                   is_delta=bool(data.get("is_delta")), base=data.get("base"),
                   provenance=dict(data.get("provenance") or {}))


@dataclass
class JobSpec:
    """A training job: fine-tune ``base_model`` on ``dataset`` into the logical model ``model_id``."""

    model_id: str
    base_model: str
    dataset: str                                     # a path or an opaque reference the backend understands
    mode: str = "sft"
    hyperparams: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> "JobSpec":
        for name, value in (("model_id", self.model_id), ("base_model", self.base_model)):
            if not (isinstance(value, str) and _NAME.fullmatch(value)):
                raise TrainingError(f"JobSpec.{name} must be letters, digits, _ . : - (got {value!r})")
        if not (isinstance(self.dataset, str) and self.dataset):
            raise TrainingError("JobSpec.dataset must be a non-empty path or reference")
        if self.mode not in MODES:
            raise TrainingError(f"JobSpec.mode {self.mode!r}: use one of {', '.join(MODES)}")
        if not isinstance(self.hyperparams, Mapping):
            raise TrainingError("JobSpec.hyperparams must be a mapping")
        return self


@dataclass
class JobStatus:
    """Where a job is.  ``model`` is set once ``state`` is ``completed``."""

    job_id: str
    state: str                                       # queued | running | completed | failed | cancelled
    epoch: int = 0
    epochs_total: Optional[int] = None
    metrics: Mapping[str, Any] = field(default_factory=dict)
    model: Optional[ModelHandle] = None
    error: Optional[str] = None

    @property
    def done(self) -> bool:
        return self.state in ("completed", "failed", "cancelled")

    def to_dict(self) -> Dict[str, Any]:
        return {"job_id": self.job_id, "state": self.state, "epoch": self.epoch,
                "epochs_total": self.epochs_total, "metrics": dict(self.metrics),
                "model": self.model.to_dict() if self.model else None, "error": self.error}


# -- the trainer backend -----------------------------------------------------------------------
class TrainingBackend:
    """Base class of a trainer.  A backend reaches a real platform over MCP, gRPC or a websocket; its methods
    may block and must be safe to call from several threads.  Subclass it and register it with
    :func:`register_trainer`."""

    name = "base"

    def submit(self, spec: JobSpec) -> str:
        """Start a job for ``spec`` and return its id."""
        raise NotImplementedError

    def status(self, job_id: str) -> JobStatus:
        raise NotImplementedError

    def result(self, job_id: str) -> ModelHandle:
        """Block until the job is done (default: via :meth:`status`) and return its model, or raise."""
        status = self.status(job_id)
        if status.state != "completed" or status.model is None:
            raise TrainingError(f"job {job_id!r} is {status.state}, not completed"
                                + (f": {status.error}" if status.error else ""))
        return status.model

    def cancel(self, job_id: str) -> None:
        """Ask the backend to stop a job (best effort)."""

    def stream_metrics(self, job_id: str) -> Iterator[Mapping[str, Any]]:
        """Metrics as the job runs; the default yields the final status' metrics once."""
        yield dict(self.status(job_id).metrics)


class NoOpTrainer(TrainingBackend):
    """The default (``training.backend = none``): there is no trainer.  It refuses clearly rather than
    pretending, so a misconfiguration fails loudly."""

    name = "none"

    def submit(self, spec: JobSpec) -> str:
        raise TrainingError("no training backend is configured (training.backend is 'none'); register one "
                            "with register_trainer(name, backend) and set training.backend")

    def status(self, job_id: str) -> JobStatus:
        raise TrainingError("no training backend is configured (training.backend is 'none')")


class FixtureTrainer(TrainingBackend):
    """A deterministic in-memory trainer for tests and local trials.  It trains nothing: a job completes at
    once, producing a versioned delta ``ModelHandle``."""

    name = "fixture"

    def __init__(self, epochs: int = 1) -> None:
        self.epochs = epochs
        self._jobs: Dict[str, JobStatus] = {}
        self._versions: Dict[str, int] = {}
        self._lock = threading.Lock()

    def submit(self, spec: JobSpec) -> str:
        spec.validate()
        with self._lock:
            n = len(self._jobs) + 1
            v = self._versions[spec.model_id] = self._versions.get(spec.model_id, 0) + 1
            job_id = f"fixture-{n}"
            handle = ModelHandle(model_id=spec.model_id, version=f"v{v}", backend=self.name, is_delta=True,
                                 base=spec.base_model, provenance={"job_id": job_id, "mode": spec.mode})
            self._jobs[job_id] = JobStatus(job_id=job_id, state="completed", epoch=self.epochs,
                                           epochs_total=self.epochs, metrics={"loss": 0.0}, model=handle)
        return job_id

    def status(self, job_id: str) -> JobStatus:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise TrainingError(f"no job {job_id!r}") from None

    def cancel(self, job_id: str) -> None:
        with self._lock:
            status = self._jobs.get(job_id)
            if status is not None and not status.done:
                self._jobs[job_id] = replace(status, state="cancelled", model=None)


_lock = threading.Lock()
_trainers: Dict[str, TrainingBackend] = {"none": NoOpTrainer()}


def register_trainer(name: str, backend: TrainingBackend, replace: bool = False) -> None:
    """Make ``backend`` available as ``training.backend = name``.  ``none`` is built in and cannot be replaced."""
    if not (isinstance(name, str) and _NAME.fullmatch(name)):
        raise ValueError("a trainer name is letters, digits, _ . : - and starts with one")
    if name == "none":
        raise ValueError("'none' is the built-in no-op trainer")
    if not isinstance(backend, TrainingBackend):
        raise TypeError("a trainer is an instance of TrainingBackend")
    with _lock:
        if name in _trainers and not replace:
            raise ValueError(f"a trainer named {name!r} is already registered (replace=True to replace it)")
        _trainers[name] = backend


def get_trainer(name: str) -> TrainingBackend:
    with _lock:
        backend = _trainers.get(name or "none")
    if backend is None:
        raise TrainingError(f"no trainer named {name!r} is registered "
                            f"(known: {', '.join(known_trainers())}); register one with register_trainer()")
    return backend


def known_trainers() -> List[str]:
    with _lock:
        return sorted(_trainers)


# -- promotion policy: the control-plane gate --------------------------------------------------
class PromotionPolicy:
    """Consulted before a trained model becomes the served one.  The default allows every promotion; Agent OS
    or an enterprise installs a stricter one (require an eval pass, bound the change, run a canary).  The
    application does not set this and does not promote itself."""

    def allow(self, handle: ModelHandle, status: JobStatus) -> Tuple[bool, str]:
        """Return ``(True, "")`` to promote, or ``(False, reason)`` to refuse."""
        return True, ""


_policy_lock = threading.Lock()
_policy: PromotionPolicy = PromotionPolicy()


def set_promotion_policy(policy: Optional[PromotionPolicy]) -> None:
    """Install the promotion gate (``None`` restores the permissive default)."""
    if policy is not None and not isinstance(policy, PromotionPolicy):
        raise TypeError("a promotion policy is an instance of PromotionPolicy")
    global _policy
    with _policy_lock:
        _policy = policy or PromotionPolicy()


def get_promotion_policy() -> PromotionPolicy:
    with _policy_lock:
        return _policy


# -- signals -----------------------------------------------------------------------------------
def _signal(name: str, data: Dict[str, Any]) -> None:
    """Emit one event on the run's bus (a no-op outside a run).  Carries ids, versions and metrics only."""
    from motif_ai import events
    events.emit(name, data)


def signal_epoch(job_id: str, epoch: int, metrics: Optional[Mapping[str, Any]] = None) -> None:
    _signal(EVENT_EPOCH, {"job_id": job_id, "epoch": epoch, "metrics": dict(metrics or {})})


def signal_completed(job_id: str, handle: ModelHandle) -> None:
    _signal(EVENT_COMPLETED, {"job_id": job_id, "model": handle.ref(), "is_delta": handle.is_delta})


def signal_deployed(handle: ModelHandle) -> None:
    _signal(EVENT_DEPLOYED, {"model_id": handle.model_id, "version": handle.version, "ref": handle.ref(),
                             "is_delta": handle.is_delta, "base": handle.base})


def signal_rolled_back(model_id: str, to_version: str, from_version: Optional[str]) -> None:
    _signal(EVENT_ROLLED_BACK, {"model_id": model_id, "to_version": to_version, "from_version": from_version})


def signal_loop(model_id: str, action: str) -> None:
    _signal(EVENT_LOOP, {"model_id": model_id, "action": action})


# -- what is served now, and rolling it back ---------------------------------------------------
class InferenceBinding:
    """Tracks the currently-served version of each logical model id, with the history needed to roll back and
    a pause/stop control.  The actual serving happens on the inference server; this is the control surface the
    application queries and the control plane drives.  It is **not** a security boundary."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current: Dict[str, ModelHandle] = {}
        self._history: Dict[str, List[ModelHandle]] = {}
        self._paused: Dict[str, bool] = {}

    def deploy(self, handle: ModelHandle, status: Optional[JobStatus] = None,
               policy: Optional[PromotionPolicy] = None) -> ModelHandle:
        """Make ``handle`` the served version of its model id, if the promotion policy allows and the model is
        not stopped.  Raises :class:`PromotionRefused` otherwise.  Emits ``model.deployed``."""
        if self.is_paused(handle.model_id):
            raise PromotionRefused(f"model {handle.model_id!r} is paused/stopped; resume it before deploying")
        gate = policy or get_promotion_policy()
        ok, why = gate.allow(handle, status or JobStatus(job_id="", state="completed", model=handle))
        if not ok:
            raise PromotionRefused(f"promotion of {handle.ref()} refused by policy: {why or 'no reason given'}")
        with self._lock:
            self._current[handle.model_id] = handle
            self._history.setdefault(handle.model_id, []).append(handle)
        signal_deployed(handle)
        return handle

    def current(self, model_id: str) -> Optional[ModelHandle]:
        with self._lock:
            return self._current.get(model_id)

    def history(self, model_id: str) -> List[ModelHandle]:
        with self._lock:
            return list(self._history.get(model_id, ()))

    def models(self) -> List[str]:
        with self._lock:
            return sorted(self._current)

    def rollback(self, model_id: str, to_version: Optional[str] = None) -> ModelHandle:
        """Make a previous version current again: the one before the current (default), or the named
        ``to_version``.  Emits ``model.rolled_back``.  Rollback is allowed even when paused."""
        with self._lock:
            history = self._history.get(model_id, [])
            if len(history) < (1 if to_version else 2):
                raise TrainingError(f"model {model_id!r} has no earlier version to roll back to")
            if to_version is not None:
                target = next((h for h in reversed(history) if h.version == to_version), None)
                if target is None:
                    raise TrainingError(f"model {model_id!r} has no version {to_version!r}")
            else:
                target = history[-2]
            from_version = self._current.get(model_id)
            self._current[model_id] = target
            self._history.setdefault(model_id, []).append(target)
        signal_rolled_back(model_id, target.version, from_version.version if from_version else None)
        return target

    def pause(self, model_id: str) -> None:
        """Hold the loop for this model: ``deploy`` is refused until ``resume``.  Emits ``loop.control``."""
        with self._lock:
            self._paused[model_id] = True
        signal_loop(model_id, "paused")

    def resume(self, model_id: str) -> None:
        with self._lock:
            self._paused[model_id] = False
        signal_loop(model_id, "resumed")

    def stop(self, model_id: str) -> None:
        """Stop the loop for this model (pause and say so).  The controller honours it."""
        with self._lock:
            self._paused[model_id] = True
        signal_loop(model_id, "stopped")

    def is_paused(self, model_id: str) -> bool:
        with self._lock:
            return self._paused.get(model_id, False)


_binding = InferenceBinding()


def inference_binding() -> InferenceBinding:
    """The process-wide binding of currently-served models (Agent OS supplies its own at scale)."""
    return _binding


# -- the data socket: recorded runs -> a dataset -----------------------------------------------
def export_training_data(store: Any, *, run_ids: Optional[Sequence[str]] = None, mode: str = "sft",
                         redact: Optional[Any] = None, out: Optional[str] = None,
                         agent: Optional[str] = None) -> Dict[str, Any]:
    """Turn recorded turns into a training dataset.  ``mode="sft"`` emits ``{messages, completion}`` pairs;
    ``mode="rl"`` emits ``{state, action, reward}`` steps, the reward read from recorded episode events when
    present (``rewards_present`` says whether any were found).  Text is already redacted at capture; ``redact``
    (a ``text -> text`` callable) is applied again as a belt-and-suspenders pass.  Writes JSON Lines to ``out``
    (or returns the records under ``"records_list"`` when ``out`` is ``None``).  Reads the store only."""
    from motif_ai.runtime.inspection import _json, _text
    from motif_ai.runtime.runstore import ACTIVE
    if mode not in MODES:
        raise TrainingError(f"mode {mode!r}: use one of {', '.join(MODES)}")
    clean = redact if callable(redact) else (lambda s: s)

    chosen = list(run_ids) if run_ids else [r["run_id"] for r in store.list_runs()
                                            if r.get("status") not in ACTIVE]
    rewards_present = False
    records: List[Dict[str, Any]] = []
    runs_used = 0
    for run_id in chosen:
        rewards = _run_rewards(store, run_id) if mode == "rl" else {}
        used = False
        turns = store._query(
            "SELECT op_id, agent_id, system_prompt, phases_json, reply_text FROM turn_provenance "
            "WHERE run_id=? ORDER BY op_id", (run_id,))
        for turn in turns:
            if agent and turn.get("agent_id") != agent:
                continue
            phases = _json(store, turn.get("phases_json")) or {}
            user_input = phases.get("input")
            reply = _text(store, turn.get("reply_text"))
            if not user_input or not reply:
                continue
            used = True
            system = _text(store, turn.get("system_prompt"))
            base = {"run_id": run_id, "op_id": turn["op_id"], "agent": turn.get("agent_id")}
            if mode == "sft":
                messages = ([{"role": "system", "content": clean(system)}] if system else []) + \
                           [{"role": "user", "content": clean(user_input)}]
                records.append({**base, "messages": messages, "completion": clean(reply)})
            else:
                reward = rewards.get(turn.get("agent_id"))
                rewards_present = rewards_present or reward is not None
                records.append({**base, "state": clean(user_input), "action": clean(reply), "reward": reward})
        runs_used += 1 if used else 0

    summary = {"mode": mode, "records": len(records), "runs": runs_used,
               "rewards_present": rewards_present if mode == "rl" else None, "path": out}
    if out is not None:
        import json
        with open(out, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    else:
        summary["records_list"] = records
    return summary


def _run_rewards(store: Any, run_id: str) -> Dict[str, float]:
    """The last reward recorded per agent in a run's episode events (best effort; empty when none).  The full
    per-step episode->store reward trail is completed when the real episode path is exercised (ledger M11a-b)."""
    import json
    out: Dict[str, float] = {}
    try:
        rows = store._query("SELECT agent_id, data FROM events WHERE run_id=? ORDER BY seq", (run_id,))
    except Exception:                                   # noqa: BLE001 - a store without the events table
        return out
    for row in rows:
        try:
            data = json.loads(row.get("data") or "{}")
        except (ValueError, TypeError):
            continue
        rewards = data.get("rewards") if isinstance(data, dict) else None
        if isinstance(rewards, Mapping):
            for name, value in rewards.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    out[name] = float(value)
    return out
