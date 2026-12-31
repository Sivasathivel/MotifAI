"""The provenance recorder (FR-OBS-02..05, spec 13.2/13.3).

It implements the sink contract of :mod:`motif_ai.core.provenance_sink` and writes into the run
store.  The design goal is that recording never costs a turn more than building a small record
and queueing it:

* **Caller's thread** (:meth:`begin_op`, :meth:`op_prepared`, :meth:`end_op`, :meth:`on_event`):
  take references and copies of small things, queue a closure.  No JSON, no redaction, no file
  I/O.  The one exception is the state snapshot (FR-OBS-05), which must be taken then, because
  the state keeps changing; it is capped and skipped when the queue is filling or capture is
  ``refs``.
* **Writer thread** (the closures): redact (``redact.SafeRedactor``, replaceable by Agent OS),
  serialise, move values over 64 KiB to blob files, return the rows.
* **Pressure**: payload goes before structure.  Above 80 % of the queue, new turns are recorded
  without their text (ids, versions, scores, timings, usage stay); only a full queue drops
  records.  Both are counted and written to the run (``config_json["provenance"]``).
* **Failure**: nothing here raises into the application; a record that cannot be built or
  written is counted and logged once.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import itertools
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from motif_ai import events as _events
from motif_ai.core import policy as _policy
from motif_ai.core import pricing as _pricing
from motif_ai.core.provenance_sink import configure_sink, workflow_label
from motif_ai.core.interrupts import RunSuspended
from motif_ai.core.replay_hook import take_superseded
from motif_ai.runtime import codec, nondet
from motif_ai.runtime.redact import SafeRedactor
from motif_ai.core.providers.media import media_key as _media_key, parts_digest
from motif_ai.runtime.runstore import BLOB_LIMIT, RunStore

log = logging.getLogger("motif_ai.runtime.provenance")
OBJECTIVE_CHARS = 200
MAX_NOTES = 20
MAX_FEEDBACK = 1000

STATE_CAP = 64 * 1024            # FR-OBS-05: snapshot size cap (bytes of JSON)
LOSSY_CHARS = 2000               # an object that is not JSON is stored as its repr, this long
CAPTURE_MODES = ("full", "refs")



def _note(value: Any) -> str:
    return f"<not serialisable: {type(value).__name__}>"


def _cpu_basis(cpu: Optional[float], op: "_Op") -> Optional[str]:
    """How an op's CPU time was measured: its own threads' time, plus what a worker process reported."""
    if cpu is None:
        return None
    return "thread_time+worker" if op.worker_cpu_s else "thread_time"


class _Op:
    """What the recorder knows of a running turn."""

    __slots__ = ("call_id", "seq", "kind", "workflow", "agent", "issued", "worker", "events",
                 "first", "lock", "ended", "late", "late_written", "service", "started", "ticket",
                 "nested", "media", "waits", "worker_cpu_s")

    def __init__(self, call_id, seq, kind, workflow, agent, issued, worker,
                 started=None, ticket=None) -> None:
        self.started = issued if started is None else started
        self.ticket = ticket
        self.waits: Optional[Dict[str, float]] = None  # seconds waited, by cause (M8a)
        self.worker_cpu_s = 0.0                       # CPU seconds a worker process spent for this op
        self.nested: Optional[str] = None             # the op whose code made this call
        self.media: Optional[List[Any]] = None        # the media parts sent with the turn (immutable objects)
        self.service = kind.startswith("service")      # then ``agent`` is the node's name
        self.call_id, self.seq = call_id, seq
        self.kind = "service" if self.service else kind
        self.workflow, self.agent = workflow, agent
        self.issued, self.worker = issued, worker
        self.events: List[tuple] = []
        self.first: Optional[Dict[str, Any]] = None
        self.lock = threading.Lock()          # orders the end of the turn and a late state block
        self.ended = False
        self.late: Optional[Dict[str, Any]] = None
        self.late_written: Optional[Dict[str, Any]] = None


class ProvenanceRecorder:
    def __init__(self, store: RunStore, run_id: str, redactor: SafeRedactor,
                 capture: str = "full", journal: Any = None, media: str = "store",
                 media_cap: int = 256 << 20, objective: Optional[str] = None,
                 prices: Optional[Dict[str, Any]] = None) -> None:
        if capture not in CAPTURE_MODES:
            raise ValueError(f"capture must be one of {CAPTURE_MODES}")
        if media not in ("store", "drop"):
            raise ValueError("media must be 'store' or 'drop'")
        self.store = store
        self.run_id = run_id
        self.redactor = redactor
        self.capture = capture
        self.media = media                               # store: keep the bytes of media; drop: summaries only
        self.media_cap = media_cap                       # bytes of media one run keeps
        self.media_bytes = 0                             # writer thread only
        self.media_dropped = 0
        self.journal = journal                           # FR-RSM-02: written on the caller's thread
        self.errors = 0
        self.snapshots_skipped = 0
        self._seq = itertools.count(1)
        self._open: Dict[str, _Op] = {}
        self._last: Dict[Tuple[str, str], str] = {}
        self._seen: Dict[str, str] = {}                  # writer thread only: raw digest -> stored id
        self._warned = False
        self._objective_spec = objective                # "module:function" or None (opt-in)
        self._objective_fn: Any = None                  # loaded on first use, on the writer thread
        self._objective_failed = False
        self._notes: Dict[str, int] = {}                # annotations written per op
        self._feedback_count = 0
        self._notes_lock = threading.Lock()
        self.cost_usd = 0.0                              # estimated, from the prices there are
        self.unpriced: Dict[str, int] = {}               # model -> requests with tokens and no price
        self._prices = prices
        self._expected: Dict[Tuple[str, str], str] = {}  # replay/resume: the version of the recorded calls
        self._noted: set = set()
        self.version_changes: List[Dict[str, Any]] = []
        self._cuts: Dict[str, int] = {}                  # workflow name -> store seq at first open
        self._stores: Dict[str, Any] = {}                # workflow name -> its store (for the end)

    # -- install ---------------------------------------------------------------------------
    def install(self) -> None:
        _pricing.set_default_prices(self._prices)       # the models the configuration prices
        configure_sink(self)

    def uninstall(self) -> None:
        configure_sink(None)
        _pricing.set_default_prices(None)

    def close(self, timeout: float = 5.0) -> None:
        """Stop recording, let the writer finish, and note on the run what was recorded."""
        self.uninstall()
        self.store.flush(timeout)
        self.store.set_run_note(self.run_id, "provenance", self.summary())
        self.store.set_run_note(self.run_id, "replay_record", {
            "codec": codec.CODEC, "memory_cuts": dict(self._cuts),
            "memory_ends": self._memory_ends()})

    def summary(self) -> Dict[str, Any]:
        return {"capture": self.capture, "redactor": self.redactor.source,
                "redaction_failures": self.redactor.failures,
                "dropped": self.store.dropped, "degraded": self.store.degraded,
                "failed_records": self.store.failed_jobs, "recorder_errors": self.errors,
                "in_flight_at_end": len(self._open),
                "model_version_changes": list(self.version_changes),
                "cost_usd": round(self.cost_usd, 8) if (self.cost_usd or not self.unpriced) else None,
                "unpriced_models": dict(self.unpriced),
                "media": {"mode": self.media, "stored_bytes": self.media_bytes,
                          "not_stored": self.media_dropped},
                "complete": not (self.store.dropped or self.store.degraded
                                 or self.store.failed_jobs or self.errors)}

    # -- sink contract: called on the application's threads ----------------------------------
    def next_seq(self) -> int:
        return next(self._seq)

    # -- the event stream (FR-EVT): what the recorder knows, as events ------------------------
    def identity(self, call_id: str) -> Dict[str, Any]:
        """The identity fields of an open op, for an event emitted inside it."""
        op = self._open.get(call_id)
        return {} if op is None else self._ids(op)

    def last_op(self, workflow: str, agent: str) -> Optional[str]:
        """The latest op of an agent: the turn a stream being read belongs to."""
        return self._last.get((workflow, agent))

    @staticmethod
    def _ids(op: "_Op") -> Dict[str, Any]:
        return {"op_id": op.call_id, "workflow_id": op.workflow,
                "agent_id": None if op.service else op.agent, "node_id": op.agent}

    def record_event(self, event: Dict[str, Any]) -> None:
        """The event stream's sink: every event but ``token`` is kept in the run store (secrets
        redacted on the writer thread, off the caller's)."""
        run_id, redact = self.run_id, self.redactor.redact

        def job():
            body = {"ts": event["ts"], "parents": event["parents"], "data": redact(event["data"])}
            return [("events", {
                "run_id": run_id, "seq": event["seq"], "op_id": event["op_id"],
                "workflow_id": event["workflow_id"], "agent_id": event["agent_id"],
                "node_id": event["node_id"], "kind": event["kind"],
                "data": json.dumps(body, default=_note)})]
        self.store.enqueue_job(job)

    def _began(self, op: "_Op", now: float, parents: List[tuple]) -> None:
        ids, order = self._ids(op), [pid for pid, _ in parents]
        _events.publish("op.issued", parents=order, ts=op.issued,
                        data={"seq": op.seq, "kind": op.kind}, **ids)
        _events.publish("op.started", ts=now, data={"worker": op.worker}, **ids)
        if op.service and op.agent.startswith("interrupt:"):
            _events.publish("interrupt.raised", data={"key": op.agent[len("interrupt:"):]}, **ids)

    def _ended(self, op: "_Op", response, error, ended: float, usage: Dict[str, Any]) -> None:
        ids = self._ids(op)
        _events.publish("op.phase", ts=op.started, **ids,
                        data={"name": "queued", "start": op.issued, "end": op.started})
        _events.publish("op.phase", ts=ended, **ids,
                        data={"name": "run", "start": op.started, "end": ended})
        if op.service and op.agent.startswith("guard:") and isinstance(response, dict):
            _, agent, phase, _ = (op.agent.split(":", 3) + ["", "", "", ""])[:4]
            _events.publish("guard.decision", ts=ended, **ids, data={
                "guard": response.get("guard"), "decision": response.get("decision"),
                "phase": phase, "agent": agent, "overridden": "overridden" in response})
        if op.service and op.agent.startswith("interrupt:") and not isinstance(error, RunSuspended):
            _events.publish("interrupt.resolved", ts=ended, **ids, data={
                "key": op.agent[len("interrupt:"):], "rejected": error is not None})
        data = {"state": "failed" if error is not None else "completed",
                "latency_s": round(ended - op.started, 6)}
        if error is not None:
            data["error"] = type(error).__name__
        if not op.service:
            data.update({k: usage.get(k, 0) for k in
                         ("prompt_tokens", "completion_tokens", "llm_calls", "tool_calls")})
        _events.publish("op.finished", ts=ended, **ids, data=data)

    def op_cancelled(self, ticket) -> None:
        """A call issued ahead of time and cancelled before it started (spec 9.5)."""
        run_id, ended = self.run_id, time.time()
        service = ticket.kind.startswith("service")
        call_id = f"cancelled-{ticket.seq}"

        def job():
            return [("ops", {
                "run_id": run_id, "op_id": call_id, "seq": ticket.seq,
                "kind": "service" if service else ticket.kind, "workflow_id": ticket.workflow,
                "agent_id": None if service else ticket.agent, "node_id": ticket.agent,
                "state": "cancelled", "issued": ticket.issued, "ended": ended, "attempt": 0,
                "after_failure": 1})]
        self.store.enqueue_job(job)

    def begin_op(self, workflow, kind: str, agent: str, call_id: str, parent_id: str = "",
                 after_id: str = "", issue=None, data=()):
        name = workflow_label(workflow)
        now = time.time()
        if issue is None:
            op = _Op(call_id, next(self._seq), kind, name, agent, now,
                     threading.current_thread().name)
        else:                                  # issued ahead of time: its place is that of the issue
            op = _Op(call_id, issue.seq, kind, name, agent, issue.issued,
                     threading.current_thread().name, started=now, ticket=issue)
        self._open[call_id] = op
        nondet.enter(call_id, kind.endswith("async"))                  # calls made inside this op belong to it
        parents = [(pid, "data") for pid in dict.fromkeys(data) if pid != call_id]
        if op.service:
            if parent_id:
                parents.append((parent_id, "call"))     # the op whose code made the call
                op.nested = parent_id
        else:
            previous = self._last.get((name, agent))
            self._last[(name, agent)] = call_id
            if previous:
                parents.append((previous, "fifo"))      # the agent's turns run in issue order
            if parent_id:
                made_by = self._open.get(parent_id)     # a service call, or an episode step
                parents.append((parent_id, "call" if made_by is not None and made_by.service
                                else "episode"))
                if made_by is not None and made_by.service:
                    op.nested = parent_id
        if after_id and after_id != call_id and all(after_id != pid for pid, _ in parents):
            parents.append((after_id, "seq"))           # issued after that op returned here
        run_id = self.run_id
        agent_id = None if op.service else agent
        if _events.active():
            self._began(op, now, parents)

        def job():
            rows: List[tuple] = [("ops", {
                "run_id": run_id, "op_id": call_id, "seq": op.seq, "kind": kind,
                "workflow_id": name, "agent_id": agent_id, "node_id": agent, "state": "running",
                "issued": op.issued, "started": now, "worker": op.worker, "attempt": 1,
                "after_failure": 0})]
            rows += [("op_parents", {"run_id": run_id, "op_id": call_id, "parent_id": pid,
                                     "kind": pk}) for pid, pk in parents]
            return rows
        self.store.enqueue_job(job)
        return op

    def service_inputs(self, op: _Op, args: tuple, kwargs: dict) -> None:
        """What a service node was called with.  Kept by reference and written when the call
        ends, so a value the service changes in place is recorded as it was left."""
        op.first = {"args": args, "kwargs": kwargs}
        if self.journal is not None:
            self._journal_issue(op, codec.encode({"args": list(args), "kwargs": dict(kwargs)}))

    def op_prepared(self, op: _Op, prepared) -> None:
        """Take what the first request is made of.  Copies of small lists only."""
        op.first = {
            "turn": prepared.turn, "conversation_id": prepared.conversation_id,
            "user_input": prepared.user_input, "system_prompt": prepared.system_prompt, "context": list(prepared.context),
            "shown": list(prepared.shown_nodes), "refs": list(prepared.refs),
            "store_seq": getattr(prepared, "store_seq", 0),
        }
        if self.journal is not None:
            self._journal_issue(op, prepared.user_input + _media_key(op.media))

    def op_media(self, op: _Op, media: List[Any]) -> None:
        """The media sent with the turn: kept by reference (the parts are immutable) and written when the turn
        ends, on the writer thread.  Called before the turn's input, so the journal can tell it apart."""
        op.media = list(media)

    def op_input(self, op: _Op, user_input: str) -> None:
        """A turn without memory: its input is all there is to take (no prompt, no notes)."""
        if op.first is None:
            op.first = {"user_input": user_input}
            if self.journal is not None:
                self._journal_issue(op, user_input + _media_key(op.media))

    def _memory_ends(self) -> Dict[str, int]:
        """Where each store stood at the end of the run (a live replay that starts after the last
        recorded turn begins its memory from there)."""
        ends: Dict[str, int] = {}
        for name, store in self._stores.items():
            try:
                ends[name] = int(store.current_seq)
            except Exception:                               # noqa: BLE001
                continue
        self._stores.clear()
        return ends

    def tool_io(self, call_id: str, tool_span: str, arguments, result: str, failed: bool) -> None:
        """A tool call's arguments and result whole (kept only with ``capture=full``)."""
        op = self._open.get(call_id)
        if op is not None and self.capture == "full":
            op.events.append(("tool_io", tool_span, arguments, result, failed))

    def store_opened(self, workflow, store) -> None:
        """Where the workflow's store stood when the run first opened it (first call wins)."""
        name = getattr(workflow, "name", "")
        self._cuts.setdefault(name, int(getattr(store, "current_seq", 0)))
        self._stores[name] = store

    def _journal_issue(self, op: _Op, value: Any) -> None:
        try:
            self.journal.issue(op.call_id, op.seq, op.kind, op.workflow, op.agent, value,
                               op.nested)
            old = take_superseded(op.workflow, op.agent)       # a resume ran this op again
            if old:
                self.journal.write({"t": "X", "op": old, "by": op.call_id})
        except Exception:                               # noqa: BLE001 - never fail the application
            self.errors += 1

    def _journal_outcome(self, op: _Op, response, error) -> None:
        """The outcome of the op, durable before its result goes back to the application."""
        if isinstance(error, RunSuspended):      # the run stops here to wait: the op is not finished
            return
        try:
            if error is not None:
                self.journal.outcome(op.call_id, "failed", err={
                    "type": type(error).__name__, "message": str(error),
                    **codec.error_record(error)})
            elif op.service:
                self.journal.outcome(op.call_id, "completed", out=codec.encode(response))
            else:
                out: Dict[str, Any] = {"text": getattr(response, "content", None)}
                made = getattr(response, "parts", None)
                if made:                                  # media the model made, whole (or what was kept of it)
                    out["parts"] = codec.encode([p.to_record() for p in made]) if self.media == "store" \
                        else [dict(p.summary(), stored="dropped") for p in made]
                self.journal.outcome(op.call_id, "completed", out=out)
        except Exception:                               # noqa: BLE001
            self.errors += 1

    def end_op(self, op: _Op, workflow, response, prepared, call, error, cpu) -> None:
        nondet.leave(op.call_id)
        if self.journal is not None:
            self._journal_outcome(op, response, error)
        ended = time.time()
        pressure = self.store.under_pressure()
        text = self.capture == "full" and not pressure
        if self.capture == "full" and pressure:
            self.store.degraded += 1                    # counted: this turn is recorded without text
        state_text = self._snapshot(workflow) if text and not op.service else None
        usage = {"prompt_tokens": getattr(call, "prompt_tokens", 0),
                 "completion_tokens": getattr(call, "completion_tokens", 0),
                 "llm_calls": getattr(call, "llm_calls", 0),
                 "tool_calls": getattr(call, "tool_calls", 0)}
        first = op.first
        if _events.active():
            self._ended(op, response, error, ended, usage)
        final = None
        if prepared is not None:
            final = {"retrievals": list(prepared.retrievals), "recalls": list(prepared.recalls),
                     "fallback": prepared.vector_fallback, "turn": prepared.turn,
                     "conversation_id": prepared.conversation_id,
                     "recall_prompt": prepared.system_prompt if prepared.recalls else None}
        events = tuple(op.events)
        reply = getattr(response, "content", None)       # the visible reply, without the block
        media = (op.media, getattr(response, "parts", None)) if (op.media or getattr(response, "parts", None)) \
            else None
        written = self._take_written(prepared)
        prompt_hash = None if op.service else self._prompt_hash(workflow, op.agent)
        failure = None if error is None else (type(error).__name__, str(error),
                                              codec.error_record(error) if text else None)
        run_id, started = self.run_id, op.started
        if op.service:
            first = op.first
            with op.lock:
                op.ended = True
                self.store.enqueue_job(lambda: self._service_rows(
                    run_id, op, started, ended, text, first, response, failure, cpu))
            self._open.pop(op.call_id, None)
            return
        with op.lock:
            op.ended = True
            if op.late is not None:                      # the state block came before the end
                usage = op.late
                written = op.late_written or written
            self.store.enqueue_job(lambda: self._end_rows(
                run_id, op, started, ended, text, state_text, usage, first, final, events,
                failure, cpu, reply, written, media, prompt_hash))
        self._open.pop(op.call_id, None)

    @staticmethod
    def _prompt_hash(workflow, agent: str) -> Optional[str]:
        """sha256 of the agent's own system prompt (what the developer wrote, not the prompt the SDK builds around
        it with notes and instructions, which changes every turn): the same text gives the same hash in every run."""
        try:
            prompt = workflow._get_agent_state(agent).agent.system_prompt
        except Exception:                                # noqa: BLE001
            return None
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest() if isinstance(prompt, str) and prompt else None

    def state_stored(self, call_id: str, usable: bool, recalled: bool, prompt_tokens: int,
                     completion_tokens: int, prepared=None) -> None:
        """With early return the state block arrives after the reply: the whole call's usage,
        and the node the turn finally wrote (``prepared``)."""
        run_id = self.run_id
        written = self._take_written(prepared)
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                 "state_usable": usable, "recalled": recalled, "complete": True}
        op = self._open.get(call_id)
        if _events.active():
            ids = self._ids(op) if op is not None else {"op_id": call_id}
            _events.publish("state.stored", data={
                "usable": usable, "recalled": recalled, "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens}, **ids)
        if op is not None:
            with op.lock:
                if not op.ended:                         # the turn has not ended: it will use this
                    op.late, op.late_written = usage, written
                    return
        full = self.capture == "full" and not self.store.under_pressure()

        def job():
            rows: List[tuple] = []
            sets, values = "usage_json=?", [json.dumps(usage)]
            if written is not None:
                sets += ", written_json=?"
                values.append(self._dump(rows, self._written_view(written, full)))
            rows.append(("sql", f"UPDATE turn_provenance SET {sets} WHERE run_id=? AND op_id=?",
                         (*values, run_id, call_id)))
            return rows
        self.store.enqueue_job(job)

    def annotate(self, call_id: str, values: Dict[str, Any]) -> None:
        """Labels from ``motif_ai.annotate`` for the op ``call_id``: written with the run, redacted, at most
        ``MAX_NOTES`` keys per op (the rest are dropped, with a warning)."""
        run_id = self.run_id
        with self._notes_lock:
            have = self._notes.get(call_id, 0)
            take = dict(list(values.items())[:max(MAX_NOTES - have, 0)])
            self._notes[call_id] = have + len(take)
        if len(take) < len(values):
            log.warning("annotate: an op keeps at most %d labels; %d dropped", MAX_NOTES, len(values) - len(take))
        if not take:
            return
        redact = self.redactor.redact

        def job():
            return [("op_annotations", {"run_id": run_id, "op_id": call_id, "key": key,
                                        "value": json.dumps(redact(value), default=str)})
                    for key, value in take.items()]
        self.store.enqueue_job(job)

    def feedback(self, op_id: str, key: str, score: Optional[float], comment: Optional[str]) -> None:
        """Feedback from ``motif_ai.feedback`` on an op of this run: written with the run (comment redacted),
        and published as a ``feedback`` event.  At most ``MAX_FEEDBACK`` pieces per run; more are dropped."""
        run_id = self.run_id
        with self._notes_lock:
            if self._feedback_count >= MAX_FEEDBACK:
                over = True
            else:
                over = False
                self._feedback_count += 1
        if over:
            log.warning("feedback: a run keeps at most %d pieces; the rest are dropped", MAX_FEEDBACK)
            return
        redact = self.redactor.redact
        ts = time.time()
        fid = f"{time.time_ns():x}{os.urandom(3).hex()}"

        def job():
            return [("feedback", {"run_id": run_id, "fid": fid, "op_id": op_id, "key": key, "score": score,
                                  "comment": redact(comment) if comment else None, "ts": ts, "source": "code"})]
        self.store.enqueue_job(job)
        _events.publish("feedback", data={"key": key, "score": score}, **(self.identity(op_id) or {"op_id": op_id}))

    def _objective(self, user_input: Optional[str], written: Any, full: bool) -> Optional[Dict[str, Any]]:
        """What the turn was for: the user's own words (not the prompt the SDK builds around them), cut, with
        what the agent believed it was about (its state block's topic and intent, which the model wrote as part
        of its reply: no extra call).  With ``observability.objective`` set, that function's answer is the text
        (``source`` ``hook``).  Never raises: a failing hook is noted and the words are used."""
        if not full or not user_input:
            return None
        out: Dict[str, Any] = {"text": " ".join(user_input.split())[:OBJECTIVE_CHARS], "source": "prompt"}
        node = written["node"] if written else None
        belief = ({k: getattr(node, k) for k in ("topic", "intent") if getattr(node, k, "")}
                  if node is not None and not node.provisional else {})
        if belief:
            out["belief"] = belief
        if self._objective_spec and not self._objective_failed:
            try:
                if self._objective_fn is None:
                    module, _, name = self._objective_spec.partition(":")
                    self._objective_fn = getattr(importlib.import_module(module), name)
                got = self._objective_fn(user_input, dict(belief))
                if isinstance(got, str) and got.strip():
                    out.update(text=" ".join(got.split())[:OBJECTIVE_CHARS], source="hook")
            except Exception as exc:                       # noqa: BLE001
                self._objective_failed = True              # not retried every turn
                log.warning("observability.objective %s failed (%s: %s); the prompt itself is recorded",
                            self._objective_spec, type(exc).__name__, exc)
        return out

    def _tally_cost(self, event) -> None:
        """The run's estimated cost so far, and the models that have tokens but no price."""
        with self._notes_lock:
            if event.cost_usd is not None:
                self.cost_usd += event.cost_usd
            elif (event.prompt_tokens or event.completion_tokens):
                name = event.served_model or event.model or "?"
                self.unpriced[name] = self.unpriced.get(name, 0) + 1

    def expect_models(self, models: Dict[Tuple[str, str], str]) -> None:
        """The model version each agent of the run being replayed or resumed was answered by (workflow, agent ->
        the server's name for it).  A live call of that agent that is answered by another is noted once."""
        self._expected = dict(models)

    def _check_version(self, op: "_Op", served: str) -> None:
        recorded = self._expected.get((op.workflow, op.agent))
        if not served or not recorded or served == recorded or (op.workflow, op.agent) in self._noted:
            return
        self._noted.add((op.workflow, op.agent))
        change = {"workflow_id": op.workflow, "agent": op.agent, "recorded": recorded, "now": served}
        self.version_changes.append(change)
        log.warning("model version changed: %s:%s was answered by %r in the recorded run and now by %r; the live "
                    "part may not behave like the recorded part (LLM(model_version=...) pins a version)",
                    op.workflow, op.agent, recorded, served)
        _events.publish("custom", data={"name": "model.version_changed", **change}, **self._ids(op))

    def on_event(self, event) -> None:
        op = self._open.get(event.span_id) or self._open.get(event.parent_span_id)
        if op is None:
            return
        kind = event.event_type
        if kind == "llm_request_start":
            op.events.append(("req", event.timestamp, event.endpoint, event.model, event.attempt))
        elif kind == "llm_request_end":
            if _policy.active():
                _policy.charge((event.prompt_tokens or 0) + (event.completion_tokens or 0))
            op.events.append(("req_end", event.timestamp, event.attempt, event.status_code,
                              event.latency_s, event.prompt_tokens, event.completion_tokens,
                              event.finish_reason, event.stream, event.ttft_s, event.served_model,
                              event.cost_usd))
            self._tally_cost(event)
            self._check_version(op, event.served_model)
        elif kind == "llm_retry":
            op.events.append(("retry", event.timestamp, event.attempt, event.status_code,
                              event.reason, event.delay_s))
        elif kind == "tool_call_start":
            op.events.append(("tool", event.timestamp, event.span_id, event.tool_name,
                              event.arguments_preview))
            if _events.active():
                _events.publish("tool.call", ts=event.timestamp, **self._ids(op),
                                data={"name": event.tool_name, "call": event.span_id})
        elif kind == "tool_call_end":
            op.events.append(("tool_end", event.timestamp, event.span_id, event.latency_s,
                              event.is_error, event.result_preview))
            if _events.active():
                _events.publish("tool.result", ts=event.timestamp, **self._ids(op), data={
                    "name": event.tool_name, "call": event.span_id,
                    "is_error": event.is_error, "latency_s": event.latency_s})

    # -- the state snapshot, the one thing taken on the caller's thread (FR-OBS-05) ----------
    def _snapshot(self, workflow) -> Optional[str]:
        try:
            state = workflow.state
            beliefs = workflow.beliefs.snapshot()
            text = json.dumps({"state": state, "beliefs": beliefs}, default=_note)
            if len(text) > STATE_CAP:
                self.snapshots_skipped += 1
                text = json.dumps({"_truncated": True, "bytes": len(text),
                                   "keys": sorted(map(str, state))[:50]})
            return text
        except Exception as exc:                        # noqa: BLE001 - mutated meanwhile, cyclic...
            self.snapshots_skipped += 1
            return json.dumps({"_error": type(exc).__name__})

    # -- on the writer thread -----------------------------------------------------------------
    def _blob(self, rows: List[tuple], text: Optional[str]) -> Optional[str]:
        """Redacted text; a value over BLOB_LIMIT is stored as a blob file and replaced by its
        reference."""
        if text is None:
            return None
        return self._spill(rows, self.redactor.redact_text(text))

    def _spill(self, rows: List[tuple], text: str) -> str:
        """Text that is already redacted, or its blob reference when it is over BLOB_LIMIT."""
        if len(text) <= BLOB_LIMIT // 4 or len(text.encode("utf-8", "replace")) <= BLOB_LIMIT:
            return text                                  # (a character takes at most 4 bytes)
        try:
            ref = self.store.put_blob(text)
        except OSError as exc:
            self.store.failed_jobs += 1
            return f"[blob not stored: {type(exc).__name__}]"
        rows.append(("run_blobs", {"run_id": self.run_id, "sha256": ref.rsplit(":", 1)[1]}))
        return ref

    def _dump(self, rows: List[tuple], value: Any) -> Optional[str]:
        if value is None:
            return None
        # One pass: the structure is redacted (strings, keys, header values); what is not JSON
        # is written as its repr, redacted where it is made, so the text is not scanned again.
        safe = self.redactor.redact(value)
        return self._spill(rows, json.dumps(safe, default=self._lossy_safe))

    def _lossy_safe(self, value: Any) -> Any:
        return {"_lossy": self.redactor.redact_text(repr(value)[:LOSSY_CHARS])}

    # -- what repeats from turn to turn is recorded once (BM-06) -------------------------------
    @staticmethod
    def _key(*parts: Any) -> str:
        """A digest of the raw values, for this recorder's memory only (never written).  The
        hash runs in C and lets go of the interpreter lock for large texts."""
        digest = hashlib.sha256()
        for part in parts:
            data = part.encode("utf-8", "replace") if isinstance(part, str) else repr(part).encode()
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(data)
        return digest.hexdigest()

    def _message_id(self, rows: List[tuple], message) -> str:
        """The id a context message is stored under (``run_messages``).  A conversation sends
        its whole history with every turn, so a message seen before costs one lookup, not a new
        redaction, serialisation and write.  The id is the digest of the redacted body, so what
        is stored reveals nothing the body does not."""
        calls = getattr(message, "tool_calls", None)
        key = self._key(getattr(message, "role", None), getattr(message, "tool_call_id", None),
                        getattr(message, "content", None),
                        [(c.tool_call_id, c.tool_name, c.arguments) for c in calls or ()])
        known = self._seen.get(key)
        if known is not None:
            return known
        body = self._dump(rows, self._message(message))
        stored = hashlib.sha256((body or "").encode("utf-8", "replace")).hexdigest()
        rows.append(("run_messages", {"run_id": self.run_id, "sha256": stored, "body": body}))
        self._seen[key] = stored
        return stored

    def _prompt(self, rows: List[tuple], text: Optional[str]) -> Optional[str]:
        """The system prompt, redacted once per distinct text (it changes only when the notes do)."""
        if text is None:
            return None
        key = self._key(text)
        known = self._seen.get(key)
        if known is None:
            known = self._seen[key] = self._blob(rows, text) or ""
        return known

    @staticmethod
    def _take_written(prepared) -> Optional[Dict[str, Any]]:
        """The node a turn wrote, as it is now (a copy, for the writer thread to serialise)."""
        node = getattr(prepared, "written_node", None)
        if node is None:
            return None
        try:
            copy = dataclasses.replace(
                node, parent_node_ids=list(node.parent_node_ids), refs=list(node.refs),
                beliefs=dict(node.beliefs), state_variables=dict(node.state_variables))
        except Exception:                                # noqa: BLE001
            return None
        return {"node": copy, "problems": list(getattr(prepared, "state_problems", ()))}

    @staticmethod
    def _written_view(written: Dict[str, Any], full: bool) -> Dict[str, Any]:
        """What ``inspect`` shows of the node a turn wrote.  Ids, versions and the state block's
        problems always; the text of the node only with full capture."""
        node = written["node"]
        view: Dict[str, Any] = {
            "node_id": node.node_id, "version": node.version, "seq": node.seq,
            "parent_node_ids": list(node.parent_node_ids), "conversation_id": node.conversation_id,
            "turn_start": node.turn_start, "turn_end": node.turn_end,
            "provisional": node.provisional, "problems": written["problems"],
            # ok: the model's own node; unusable: a block that could not be read (problems say
            # why); missing: no block at all, so the node is an excerpt of the reply
            "state_block": ("ok" if not node.provisional
                            else "unusable" if written["problems"] else "missing")}
        if full:
            view.update(topic=node.topic, intent=node.intent, summary=node.summary,
                        beliefs=node.beliefs, state_variables=node.state_variables)
        return view

    def _error_json(self, failure) -> str:
        """The error of an op: its type, the redacted message, and (full capture) where its
        class lives and its redacted arguments, so a replay can raise it again."""
        name, message, record = failure
        if self.capture == "refs":
            return json.dumps({"type": name})
        body = {"type": name, "message": self.redactor.redact_text(message)}
        if record is not None:
            body.update(self.redactor.redact(record))
        return json.dumps(body, default=self._lossy_safe)

    def _service_rows(self, run_id, op, started, ended, full, inputs, result, failure,
                      cpu) -> List[tuple]:
        """The end of a service-node call: the op, and what went in and came out (FR-APP-05).
        Without full capture only the types are kept."""
        rows: List[tuple] = []
        error_json = None
        if failure is not None:
            error_json = self._error_json(failure)
        rows.append(("ops", {
            "run_id": run_id, "op_id": op.call_id, "seq": op.seq, "kind": "service",
            "workflow_id": op.workflow, "agent_id": None, "node_id": op.agent,
            "state": "failed" if failure is not None else "completed", "issued": op.issued,
            "started": started, "ended": ended, "worker": op.worker, "attempt": 1,
            "after_failure": int(op.ticket is not None and op.ticket.after_failure), "error_json": error_json,
            "cpu_time_s": cpu, "cpu_basis": _cpu_basis(cpu, op),
            "permits_waited_json": json.dumps(op.waits) if op.waits else None}))
        args, kwargs = ((), {}) if inputs is None else (inputs["args"], inputs["kwargs"])
        if full:
            inputs_json = self._dump(rows, codec.encode({"args": list(args),
                                                         "kwargs": dict(kwargs)}))
            # a completed op with no output stored returned None
            outputs_json = None if failure is not None else self._dump(rows, codec.encode(result))
        else:
            inputs_json = json.dumps({"args": [type(a).__name__ for a in args],
                                      "kwargs": {k: type(v).__name__ for k, v in kwargs.items()}})
            outputs_json = None if failure is not None else json.dumps(type(result).__name__)
        rows.append(("service_io", {
            "run_id": run_id, "op_id": op.call_id, "workflow_id": op.workflow,
            "node_id": op.agent, "inputs": inputs_json, "outputs": outputs_json,
            "codec": codec.CODEC}))
        return rows

    def _media_records(self, rows: List[tuple], parts: List[Any], full: bool, whole: bool) -> List[Dict[str, Any]]:
        """What the record holds of media parts: each part's summary and, where the run keeps the bytes,
        the reference to the file that holds them (``stored``: ``true``, or why not).  ``whole`` also keeps a
        url or file id as it is (a reply's, which a replay must give back)."""
        out: List[Dict[str, Any]] = []
        for part in parts:
            record = part.summary()
            if whole:
                record.update(url=part.url, file_id=part.file_id)
            if part.data is None:
                record["stored"] = True                      # nothing to keep: it is an address
            elif not full or self.media == "drop":
                record["stored"] = "dropped"
            elif self.media_bytes + len(part.data) > self.media_cap:
                record["stored"] = "over_cap"
            else:
                try:
                    ref = self.store.put_media(part.data, run_id=self.run_id, kind=part.kind,
                                                mime=part.mime_type or "")
                except OSError as exc:
                    self.store.failed_jobs += 1
                    record["stored"] = f"failed: {type(exc).__name__}"
                else:
                    rows.append(("run_blobs", {"run_id": self.run_id, "sha256": self.store.blob_key(ref)}))
                    self.media_bytes += len(part.data)
                    record.update(stored=True, ref=ref)
            if record["stored"] is not True:
                self.media_dropped += 1
            out.append(record)
        return out

    def _end_rows(self, run_id, op, started, ended, text, state_text, usage, first, final,
                  events, failure, cpu, reply=None, written=None, media=None,
                  prompt_hash=None) -> List[tuple]:
        rows: List[tuple] = []
        error_json = None
        if failure is not None:
            error_json = self._error_json(failure)
        state_json = None
        if state_text is not None:
            try:
                state_json = self._dump(rows, json.loads(state_text))
            except ValueError:
                state_json = self._blob(rows, state_text)
        rows.append(("ops", {
            "run_id": run_id, "op_id": op.call_id, "seq": op.seq, "kind": op.kind,
            "workflow_id": op.workflow, "agent_id": op.agent, "node_id": op.agent,
            "state": "failed" if failure is not None else "completed", "issued": op.issued,
            "started": started, "ended": ended, "worker": op.worker, "attempt": 1,
            "after_failure": int(op.ticket is not None and op.ticket.after_failure), "error_json": error_json, "state_json": state_json,
            "cpu_time_s": cpu, "cpu_basis": _cpu_basis(cpu, op),
            "permits_waited_json": json.dumps(op.waits) if op.waits else None}))
        if first is None and final is None:
            return rows                                  # a turn with no memory: no prompt to record
        first = first or {}
        final = final or {}
        full = text
        retrievals = final.get("retrievals", [])
        if not full:
            retrievals = [{k: v for k, v in r.items() if k != "query"} for r in retrievals]
        context = None
        if full and first.get("context") is not None:
            context = {"messages": [self._message_id(rows, m) for m in first["context"]]}
        recalls = final.get("recalls", [])
        phases = {"kind": op.kind, "issued": started, "ended": ended,
                  "latency_s": round(ended - started, 6),
                  "vector_fallback": final.get("fallback"),
                  "recalls": recalls if full else len(recalls),
                  "tools": self._tools(events, full), "call_id": op.call_id,
                  "recall_system_prompt": final.get("recall_prompt") if full else None,
                  "input": first.get("user_input") if full else None,
                  "store_seq": first.get("store_seq")}
        if prompt_hash:
            phases["prompt_hash"] = prompt_hash
        objective = self._objective(first.get("user_input"), written, bool(full))
        if objective is not None:
            phases["objective"] = objective
        if media is not None:
            sent, made = media
            if sent:                                       # what went in, and a digest a replay matches on
                phases["media_in"] = self._media_records(rows, sent, full, False)
                phases["media_digest"] = parts_digest(sent)
            if made:                                       # what the model made: a replay gives it back
                phases["media_out"] = self._media_records(rows, made, full, True)
        rows.append(("turn_provenance", {
            "run_id": run_id, "op_id": op.call_id, "workflow_id": op.workflow,
            "agent_id": op.agent, "conversation_id": final.get("conversation_id")
            or first.get("conversation_id"), "turn": final.get("turn", first.get("turn")),
            "call_id": op.call_id,
            "system_prompt": self._prompt(rows, first.get("system_prompt")) if full else None,
            "context_json": json.dumps(context) if context is not None else None,
            "shown_json": self._dump(rows, {"shown": first.get("shown", []),
                                            "refs": first.get("refs", [])}),
            "retrieval_json": self._dump(rows, retrievals),
            "model_json": self._dump(rows, self._requests(events, len(recalls))),
            "usage_json": json.dumps(usage),
            "phases_json": self._dump(rows, phases),
            "reply_text": self._blob(rows, reply) if full else None,
            "written_json": None if written is None
            else self._dump(rows, self._written_view(written, bool(full)))}))
        return rows

    @staticmethod
    def _message(message) -> Dict[str, Any]:
        out: Dict[str, Any] = {"role": getattr(message, "role", None),
                               "content": getattr(message, "content", None)}
        if getattr(message, "tool_call_id", None):
            out["tool_call_id"] = message.tool_call_id
        calls = getattr(message, "tool_calls", None)
        if calls:
            out["tool_calls"] = [{"id": c.tool_call_id, "name": c.tool_name,
                                  "arguments": c.arguments} for c in calls]
        return out

    @staticmethod
    def _tools(events: tuple, full: bool) -> List[Dict[str, Any]]:
        tools: Dict[str, Dict[str, Any]] = {}
        for e in events:
            if e[0] == "tool":
                tools[e[2]] = {"name": e[3], "started": e[1]}
                if full:
                    tools[e[2]]["arguments"] = e[4]
            elif e[0] == "tool_end" and e[2] in tools:
                tools[e[2]].update(latency_s=e[3], is_error=e[4])
                if full:
                    tools[e[2]]["result"] = e[5]
            elif e[0] == "tool_io" and e[1] in tools and full:
                tools[e[1]].update(arguments_full=e[2], result_full=e[3], failed=e[4])
        return list(tools.values())

    @staticmethod
    def _requests(events: tuple, recalls: int) -> List[Dict[str, Any]]:
        """FR-OBS-04: every model request with its attempt and the reason it was made."""
        out: List[Dict[str, Any]] = []
        tools_since, loops, recalled = 0, 0, 0
        for e in events:
            kind = e[0]
            if kind == "tool_end":
                tools_since += 1
            elif kind == "req":
                _, ts, endpoint, model, attempt = e
                if attempt > 0:
                    reason = f"retry {attempt}"
                elif not out:
                    reason = "first"
                elif tools_since:
                    loops += 1
                    reason, tools_since = f"tool-loop {loops}", 0
                elif recalled < recalls:
                    recalled += 1
                    reason = "recall"
                else:
                    reason = "next"
                host = ""
                try:
                    host = urlparse(endpoint).hostname or ""
                except ValueError:
                    pass
                out.append({"n": len(out) + 1, "reason": reason, "attempt": attempt,
                            "endpoint_host": host, "model": model, "started": ts})
            elif out and kind == "req_end":
                out[-1].update(status=e[3], latency_s=e[4], prompt_tokens=e[5],
                               completion_tokens=e[6], finish_reason=e[7], stream=e[8],
                               ttft_s=e[9], served=e[10] if len(e) > 10 else "",
                               cost_usd=e[11] if len(e) > 11 else None)
            elif out and kind == "retry":
                out[-1].update(failed_status=e[3], retry_reason=e[4], delay_s=e[5])
        return out
