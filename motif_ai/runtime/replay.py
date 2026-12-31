"""Recorded replay (FR-REP-02, spec 14): run the application again with every op answered from
the run record, so that no model or tool is called.

The application's code runs; only its ops (``send``, ``stream`` and service-node calls) are
answered from the record.  Each call is matched to the record by the workflow instance
(``workflow_id``), the agent or service node, the kind, its position among that node's calls and
the (redacted) input, and the run must belong to the same application.  Anything that does not
match stops the replay with a report (a *divergence*); nothing is guessed:

* a value the record cannot restore exactly (see :mod:`motif_ai.runtime.codec`),
* a record made without text (``capture=refs``), with dropped or degraded records, or without
  the replay marker,
* an op the run never finished, a call the run never made, a call it made that the replay does
  not.

The memory a workflow opens is replaced by a fork of it as the run first saw it (MEMCHG-5), so the
application's own reads and ``remember()`` calls see the same state and write to a copy.  Outbound
network connections (other than to this machine) are refused while it runs.

A replay that diverges is kept as a branch of the run it replayed: a run row with the report, its
``parent_run_id`` and a ``branch_id``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import socket
import sys
import threading
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

from motif_ai.core.exceptions import ForkUnavailableError
from motif_ai.core.llm import Message
from motif_ai.core.providers.media import MediaPart, marker_suffix, media_key as _media_key, media_key_of as _media_key_of
from motif_ai.core.replay_hook import LIVE, Live, supersede
from motif_ai.runtime import codec
from motif_ai.runtime.inspection import _json, _text
from motif_ai.runtime.runjournal import VERSION, JournalOps
from motif_ai.runtime.runstore import RunStore

log = logging.getLogger("motif_ai.runtime")

EXCERPT = 160
AGENT_KINDS = ("send", "send_async", "stream", "stream_async")
SERVICE_KINDS = ("service", "service_async")
LOOPBACK = ("127.", "::1", "localhost")
REDACTED = re.compile(r"\[REDACTED(?::[^\]\s]{1,80})?\]")


class ReplayUnavailable(Exception):
    """The run cannot be replayed at all (exit status 4)."""


class ReplayStop(BaseException):
    """Raised inside the application when the record cannot answer: a ``BaseException`` so that
    ``except Exception`` in application code does not swallow it.  ``report`` says why."""

    def __init__(self, report: Dict[str, Any]) -> None:
        super().__init__(report.get("reason", "replay stopped"))
        self.report = report


class ReplayDivergence(ReplayStop):
    pass


class ReplayNetworkBlocked(ConnectionError):
    """An outbound connection was attempted during a recorded replay."""


def recorded_models(store: RunStore, run_id: str) -> Dict[Tuple[str, str], str]:
    """The model version the server named for each agent's calls in a run: ``(workflow_id, agent) -> name`` of
    the last request that said (a run written before this was recorded has none: nothing to compare)."""
    found: Dict[Tuple[str, str], str] = {}
    for turn in store.iter_query(
            "SELECT t.workflow_id, t.agent_id, t.model_json FROM turn_provenance t JOIN ops o ON "
            "o.run_id=t.run_id AND o.op_id=t.op_id WHERE t.run_id=? ORDER BY o.seq", (run_id,)):
        for request in _json(store, turn["model_json"]) or []:
            if isinstance(request, dict) and request.get("served"):
                found[(turn["workflow_id"], turn["agent_id"])] = request["served"]
    return found


def _excerpt(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = text.replace("\n", "\\n")
    return text if len(text) <= EXCERPT else text[:EXCERPT] + f"... [{len(text)} chars]"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


class LivePlan:
    """What a live replay is asked to do (all ``None``/empty for a recorded replay)."""

    def __init__(self, selector: Optional[str] = None, on_divergence: bool = False,
                 sets: Optional[Dict[str, Any]] = None, branch: Optional[str] = None,
                 reuse: Sequence[str] = (), rerun: Sequence[str] = (),
                 allow_effects: Sequence[str] = (), retry_effects: Sequence[str] = (),
                 downstream: bool = False) -> None:
        self.selector = selector                 # --from: where the live part starts
        self.downstream = downstream             # --downstream: only the ops that depend on --from run live
        self.on_divergence = on_divergence       # --live: from the first divergence
        self.sets = dict(sets or {})             # --set: input, system_prompt, model, param.X
        self.branch = branch                     # --branch: a branch of the run, or "trunk"
        self.reuse, self.rerun, self.allow_effects = list(reuse), list(rerun), list(allow_effects)
        self.retry_effects = list(retry_effects)  # resume: service nodes with effects to run again
        for name, sels in (("--reuse", self.reuse), ("--rerun", self.rerun),
                           ("--allow-effects", self.allow_effects)):
            for sel in sels:
                if not sel or sel.count(":") > 2:
                    raise ReplayUnavailable(f"{name} {sel!r}: use TOOL, AGENT:TOOL, WF:AGENT:TOOL, "
                                            "effects or all")
        both = set(self.reuse) & set(self.rerun)
        if both:
            raise ReplayUnavailable(f"{', '.join(sorted(both))} is in both --reuse and --rerun")

    @property
    def wanted(self) -> bool:
        return self.selector is not None or self.on_divergence


def parse_sets(items: Sequence[str]) -> Dict[str, Any]:
    """``--set KEY=VALUE`` items: ``input``, ``system_prompt`` (``@file`` reads a file),
    ``model``, ``tool_result`` (the answer of the first tool call of the op), ``param.NAME`` (a JSON
    value, else text)."""
    out: Dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ReplayUnavailable(f"--set is KEY=VALUE, got {item!r}")
        if value.startswith("@"):
            try:
                with open(value[1:], encoding="utf-8") as handle:
                    value = handle.read()
            except OSError as exc:
                raise ReplayUnavailable(f"--set {key}: cannot read {value[1:]}: {exc}") from None
        if key in ("input", "system_prompt", "model", "tool_result"):
            out[key] = value
        elif key.startswith("param.") and len(key) > 6:
            try:
                out.setdefault("params", {})[key[6:]] = json.loads(value)
            except ValueError:
                out.setdefault("params", {})[key[6:]] = value
        else:
            raise ReplayUnavailable(
                f"--set {key}: not an override (use input, system_prompt, model, tool_result, param.NAME)")
    return out


class Replayer:
    """Answers the ops of one recorded run.  Thread-safe; installed with
    :func:`motif_ai.core.replay_hook.configure_replayer`.

    With a :class:`LivePlan` the ops before the start of the live part are answered and, from
    there on, calls run for real (``answer`` returns ``Live``)."""

    def __init__(self, store: RunStore, run: Dict[str, Any], redactor: Any,
                 plan: Optional[LivePlan] = None) -> None:
        self._setup(store, run, redactor, plan)
        note = self._notes()
        self.cuts: Dict[str, int] = dict((note.get("replay_record") or {}).get("memory_cuts") or {})
        self.ends: Dict[str, int] = dict((note.get("replay_record") or {}).get("memory_ends") or {})
        self._check_record(note)
        self._index()
        self._find_branches()
        if self.plan.downstream and self.plan.selector is None:
            raise ReplayUnavailable("--downstream needs --from: it says which op the others depend on")
        if self.plan.downstream and (self._notes().get("replay") or {}).get("mode") == "live":
            raise ReplayUnavailable(
                f"run {self.run_id} is itself a branch: --downstream replays a run that was recorded "
                "by 'motif-ai run' (replay the run it came from)")
        if self.plan.selector is not None:
            self._resolve_from()
            if self.plan.downstream:
                self._find_downstream()
        elif self.plan.sets:
            raise ReplayUnavailable("--set needs --from: it changes the op the live part starts at")

    def _setup(self, store: RunStore, run: Dict[str, Any], redactor: Any,
               plan: Optional[LivePlan]) -> None:
        self.store, self.run, self.redactor = store, run, redactor
        self.plan = plan or LivePlan()
        self.run_id = run["run_id"]
        self._lock = threading.RLock()
        self.stop: Optional[ReplayStop] = None
        self.answered = 0
        self.blocked: List[str] = []
        self._forks: List[Tuple[Any, str, Any, bool]] = []   # fork, branch id, source, we opened it
        self._fork_workflows: Dict[str, int] = {}            # workflow id -> forks opened
        self.keep_fork = False
        self.fork_paths: List[str] = []
        self.live = False
        self.downstream_ops: set = set()                     # --downstream: the ops that depend on --from
        self.live_ops: List[str] = []                        # --downstream: ops that ran live
        self.late: List[Dict[str, Any]] = []                 # --downstream: ops found live by their input
        self.skipped: List[str] = []                         # --downstream: recorded ops never issued
        self._turns: Optional[List[Tuple[str, str, str, int, str]]] = None
        self.live_info: Optional[Dict[str, Any]] = None      # where the live part started
        self.followed: Optional[str] = None                  # branch run id being followed
        self._answered_in: Dict[str, int] = {}               # workflow id -> ops answered
        self.on_live = None                                  # called once when the live part starts
        self._tool_pool: Optional[List[Dict[str, Any]]] = None     # recorded tool calls, unused
        self._tool_override_used = False
        self.tool_log: List[Dict[str, Any]] = []             # what each tool call of the live part did
        self.feeds_history = self.plan.wanted                # memoryless agents keep the exchanges
        self.raw = False                                     # values are the application's own
        self.resume = False                                  # the run is being continued
        self.nondet: Any = None                              # runtime.nondet.NondetState, if the run has one
        self.unordered = False                               # resume with parallelism on
        self._used: Dict[Tuple[str, str], set] = {}
        self._by_input_keys: set = set()

    def _text(self, value: str) -> str:
        """A text as the record holds it (redacted, unless the record is the raw journal)."""
        return value if self.raw else self.redactor.redact_text(value)

    def _value(self, value: Any) -> Any:
        return value if self.raw else self.redactor.redact(value)

    # -- the record -------------------------------------------------------------------------
    def _notes(self, run: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        try:
            return json.loads((run or self.run).get("config_json") or "{}")
        except ValueError:
            return {}

    def _check_record(self, note: Dict[str, Any], run: Optional[Dict[str, Any]] = None) -> None:
        run = run or self.run
        rid = run["run_id"]
        marker = note.get("replay_record")
        if not isinstance(marker, dict) or marker.get("codec") != codec.CODEC:
            raise ReplayUnavailable(
                f"run {rid} was recorded without replay support (its values are not "
                "written in a form that can be restored exactly); record it again with "
                "'motif-ai run'")
        if (note.get("replay") or {}).get("mode") == "resume":
            raise ReplayUnavailable(
                f"run {rid} continues run {(note['replay'] or {}).get('of')}: its own record holds "
                "only the calls made after the resume, so it cannot be replayed whole")
        capture = (note.get("observability") or {}).get("capture", "full")
        if capture != "full":
            raise ReplayUnavailable(
                f"run {rid} was recorded with capture={capture}: its inputs and outputs "
                "were not kept, so it cannot be replayed (nothing is guessed)")
        provenance = note.get("provenance") or {}
        if not provenance.get("complete", False):
            raise ReplayUnavailable(
                f"run {rid} has an incomplete record (dropped "
                f"{provenance.get('dropped')}, degraded {provenance.get('degraded')}, failed "
                f"{provenance.get('failed_records')}, recorder errors "
                f"{provenance.get('recorder_errors')}), so it cannot be replayed")
        if run.get("dropped"):
            raise ReplayUnavailable(f"run {rid} dropped {run['dropped']} records")
        if run["status"] in ("starting", "inprogress", "running", "draining"):
            raise ReplayUnavailable(f"run {rid} is still active")

    def _run_ops(self, run: Dict[str, Any]) -> Dict[Tuple[str, str], List[Tuple]]:
        """The ops of one run to answer, per ``(workflow_id, node)`` in issue order, as
        ``(op_id, seq, kind, state, run_id)``.  An op with a ``call`` parent was made inside another
        op, which is answered whole: it is not issued again.  A branch is its parent's ops up to
        where it went live, then its own."""
        rid = run["run_id"]
        info = (self._notes(run).get("replay") or {})
        out: Dict[Tuple[str, str], List[Tuple]] = {}
        if info.get("mode") == "live" and run.get("parent_run_id"):
            parent = self.store._query("SELECT * FROM runs WHERE run_id=?",
                                       (run["parent_run_id"],))
            if not parent:
                raise ReplayUnavailable(f"run {rid} is a branch of run {run['parent_run_id']}, "
                                        "which is no longer in the run store")
            self._check_record(self._notes(parent[0]), parent[0])
            before = {(w, n): int(c) for w, n, c in (info.get("from") or {}).get("prefix", [])}
            for key, ops in self._run_ops(parent[0]).items():
                if before.get(key):
                    out[key] = ops[:before[key]]
        covered = {r["op_id"] for r in self.store.iter_query(
            "SELECT DISTINCT op_id FROM op_parents WHERE run_id=? AND kind='call'", (rid,))}
        for op in self.store.iter_query(
                "SELECT op_id, seq, kind, workflow_id, agent_id, node_id, state FROM ops "
                "WHERE run_id=? ORDER BY seq, op_id", (rid,)):
            if op["op_id"] in covered or op["state"] == "cancelled":
                continue
            who = op["agent_id"] if op["kind"] in AGENT_KINDS else op["node_id"]
            out.setdefault((op["workflow_id"] or "", who or ""), []).append(
                (op["op_id"], op["seq"], op["kind"], op["state"], rid))
        return out

    def _index(self) -> None:
        self.expected = self._run_ops(self.run)
        self.total = sum(len(v) for v in self.expected.values())
        self._next: Dict[Tuple[str, str], int] = {key: 0 for key in self.expected}

    def _find_branches(self) -> None:
        """Branches of this run that continue it live, by the call where each went live."""
        self.branch_points: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
        for child in self.store._query(
                "SELECT * FROM runs WHERE parent_run_id=? AND branch_id IS NOT NULL ORDER BY started",
                (self.run_id,)):
            info = self._notes(child).get("replay") or {}
            start = info.get("from") or {}
            if info.get("mode") != "live" or not start or info.get("downstream"):
                continue                                  # a --downstream branch holds only some ops
            self.branch_points.setdefault(
                (start["workflow_id"], start["node"], int(start["position"])), []).append(child)
        known = {c["run_id"] for kids in self.branch_points.values() for c in kids}
        if self.plan.branch not in (None, "trunk") and \
                self.plan.branch not in known and not any(
                    k.startswith(self.plan.branch) for k in known):
            raise ReplayUnavailable(
                f"{self.plan.branch!r} is not a branch of run {self.run_id}"
                + (f" (its branches: {', '.join(sorted(known))})" if known else " (it has none)"))

    def _resolve_from(self) -> None:
        """``--from``: the one op of the run where the live part starts."""
        from motif_ai.runtime import inspection
        sel = self.plan.selector
        try:
            hits = (inspection.find_by_turn(self.store, self.run_id, sel)
                    if ":" in sel and not sel.startswith("op:")
                    else inspection.find_by_op(self.store, self.run_id, sel))
        except inspection.InspectError as exc:
            raise ReplayUnavailable(f"--from: {exc}") from None
        if not hits:
            raise ReplayUnavailable(f"--from {sel}: no such op or turn in run {self.run_id}")
        if len(hits) > 1:
            raise ReplayUnavailable(
                f"--from {sel} fits {len(hits)} ops ({', '.join(h['op_id'] for h in hits[:5])}); "
                "name one with op:ID")
        op = hits[0]
        for key, ops in self.expected.items():
            for pos, item in enumerate(ops):
                if item[0] == op["op_id"]:
                    self.from_key, self.from_pos, self.from_op = key, pos, item
                    self._check_overrides(op)
                    return
        raise ReplayUnavailable(f"--from {sel}: that op was made inside another op, which is "
                                "answered whole; start from the op that contains it")

    def _find_downstream(self) -> None:
        """``--downstream``: every op that depends on the ``--from`` op, by the causal edges the run recorded
        (``fifo``, ``call``, ``episode``, ``seq``): its children, theirs in turn, and the op that contains
        (``call``) any of them, since an op is answered or run whole."""
        children: Dict[str, List[str]] = {}
        container: Dict[str, List[str]] = {}
        for edge in self.store.iter_query(
                "SELECT op_id, parent_id, kind FROM op_parents WHERE run_id=?", (self.run_id,)):
            children.setdefault(edge["parent_id"], []).append(edge["op_id"])
            if edge["kind"] == "call":
                container.setdefault(edge["op_id"], []).append(edge["parent_id"])
        found = {self.from_op[0]}
        queue = [self.from_op[0]]
        while queue:
            op_id = queue.pop()
            for nxt in children.get(op_id, []) + container.get(op_id, []):
                if nxt not in found:
                    found.add(nxt)
                    queue.append(nxt)
        self.downstream_ops = found

    def _recorded_turns(self) -> List[Tuple[str, str, str, int, str]]:
        """``(workflow, agent, conversation, turn, op_id)`` of every agent turn the run recorded."""
        if self._turns is None:
            self._turns = [(r["workflow_id"], r["agent_id"], r["conversation_id"], int(r["turn"]),
                            r["op_id"]) for r in self.store.iter_query(
                "SELECT workflow_id, agent_id, conversation_id, turn, op_id FROM turn_provenance "
                "WHERE run_id=? AND conversation_id IS NOT NULL AND turn IS NOT NULL", (self.run_id,))]
        return self._turns

    def _check_overrides(self, op: Dict[str, Any]) -> None:
        sets = self.plan.sets
        agent_only = [k for k in ("input", "system_prompt", "model", "params", "tool_result")
                      if k in sets]
        if agent_only and op["kind"] not in AGENT_KINDS:
            raise ReplayUnavailable(f"--set {', '.join(agent_only)} needs an agent turn; "
                                    f"{op['op_id']} is a {op['kind']} call")

    # -- stopping ---------------------------------------------------------------------------
    def _diverge(self, reason: str, workflow_id: str, who: str, **detail: Any) -> ReplayDivergence:
        with self._lock:
            if self.stop is not None:
                raise self.stop
            key = (workflow_id, who)
            recorded = self.expected.get(key, [])
            at = self._next.get(key, 0)
            report = {"reason": reason, "workflow_id": workflow_id, "node": who,
                      "position": at, "recorded_ops_of_node": len(recorded),
                      "ops_answered": self.answered, **detail}
            report["nearby_recorded"] = [
                {"position": i, "op_id": o[0], "kind": o[2], "state": o[3]}
                for i, o in enumerate(recorded) if abs(i - at) <= 2]
            self.stop = ReplayDivergence(report)
            raise self.stop

    def nondet_mismatch(self, reason: str, **detail: Any) -> bool:
        """A recorded clock, random or uuid call does not match what the application does
        (FR-RSM-05): stop with a report, or with ``--from-divergence`` go on live from here."""
        with self._lock:
            if self.stop is not None:
                raise self.stop
            if self.plan.on_divergence:
                log.warning("nondeterminism diverged (%s): continuing live", reason)
                return True
        raise self._diverge(reason, "-", "nondeterminism", **detail)

    def _nondet_left(self) -> Optional[ReplayDivergence]:
        """Recorded calls the application never made: the end of a divergence like any other."""
        left = self.nondet.unconsumed() if self.nondet is not None else 0
        if not left:
            return None
        self.stop = ReplayDivergence({
            "reason": f"the application ended before making {left} recorded clock/random/uuid "
                      "call(s)", "workflow_id": "-", "node": "nondeterminism",
            "ops_answered": self.answered})
        return self.stop

    def _refuse(self, reason: str, **detail: Any) -> ReplayStop:
        """Stop the replay for a reason that is not a divergence (the live part cannot be placed,
        a tool is not allowed)."""
        with self._lock:
            if self.stop is None:
                self.stop = ReplayStop({"reason": reason, "ops_answered": self.answered, **detail})
            raise self.stop

    def finish(self, status: str, exit_code: int) -> Optional[Dict[str, Any]]:
        """After the application ended: the report of a divergence, or ``None`` for a faithful
        replay.  Recorded ops the application never issued, and a different exit status, are
        divergences too.  In a live replay the recorded part has no more to say once it ended."""
        with self._lock:
            if self.stop is not None:
                return self.stop.report
            if self.live:
                if self.plan.downstream:
                    self.skipped = [op[0] for key, ops in self.expected.items()
                                    for op in ops[self._next[key]:]]
                return None
            unissued = [(key, ops[self._next[key]:]) for key, ops in self.expected.items()
                        if self._next[key] < len(ops)]
            if unissued:
                key, ops = unissued[0]
                total = sum(len(o) for _, o in unissued)
                self.stop = ReplayDivergence({
                    "reason": f"the application ended before issuing {total} recorded op(s)",
                    "workflow_id": key[0], "node": key[1], "position": self._next[key],
                    "recorded_ops_of_node": len(self.expected[key]), "ops_answered": self.answered,
                    "first_unissued": {"op_id": ops[0][0], "kind": ops[0][2]}})
                return self.stop.report
            if self._nondet_left() is not None:
                return self.stop.report
            recorded = self.run.get("exit_code")
            if recorded is not None and recorded != exit_code:
                self.stop = ReplayDivergence({
                    "reason": f"the application ended with status {exit_code}; the run ended "
                              f"with {recorded}",
                    "ops_answered": self.answered})
                return self.stop.report
            return None

    # -- the live part ----------------------------------------------------------------------
    def _enter_live(self, workflow, who: str, kind: str, why: str, user_input: str,
                    detail: Optional[Dict[str, Any]] = None) -> Live:
        """The call being made is the first one to run for real."""
        key = (workflow.workflow_id, who)
        if self.followed is not None:
            raise self._refuse(
                "the live part cannot start inside a branch: its memory is not kept (replay the "
                "run it came from, or start live before the branch point)", workflow_id=key[0],
                node=who)
        if self._forks:
            raise self._refuse(
                "the application opened memory before the live part, so memory cannot be put "
                "as it was at the live part (open it from the first live call on)",
                workflow_id=key[0], node=who)
        self.live = True
        if why == "from":
            self.live_ops.append(self.from_op[0])
        position = self._next.get(key, 0)
        self.live_info = {
            "workflow_id": key[0], "node": who, "kind": kind, "position": position, "why": why,
            "op_id": self.from_op[0] if why == "from" else None,
            "prefix": [[w, n, c] for (w, n), c in sorted(self._next.items()) if c],
            **(detail or {})}
        if why == "from" and kind in AGENT_KINDS:
            user_input = self._apply_sets(workflow, who, user_input)
        if self.on_live is not None:
            self.on_live(self.live_info)
        return Live(user_input)

    def _apply_sets(self, workflow, who: str, user_input: str) -> str:
        sets = self.plan.sets
        agent = workflow._get_agent_state(who).agent
        if "system_prompt" in sets:
            agent.system_prompt = sets["system_prompt"]
        llm = agent.llm
        if "model" in sets:
            if not hasattr(llm, "model"):
                raise self._refuse(f"--set model: the LLM of agent {who!r} "
                                   f"({type(llm).__name__}) has no model setting")
            llm.model = sets["model"]
        for name, value in (sets.get("params") or {}).items():
            if name.startswith("_") or not hasattr(llm, name) or callable(getattr(llm, name)):
                options = sorted(n for n in vars(llm) if not n.startswith("_")
                                 and not callable(getattr(llm, n))) if llm is not None else []
                raise self._refuse(f"--set param.{name}: the LLM of agent {who!r} has no such "
                                   f"setting (it has: {', '.join(options) or 'none'})")
            setattr(llm, name, value)
        return sets.get("input", user_input)

    def check_ephemeral(self, workflow) -> None:
        """A workflow whose memory lives in memory is opened: after recorded turns of it were
        answered the live part could not see what they wrote, so the replay stops."""
        with self._lock:
            if self.live and self._answered_in.get(workflow.workflow_id):
                raise self._refuse(
                    "the memory of this workflow lives only in memory, so what its recorded turns "
                    "wrote cannot be put back for the live part", workflow_id=workflow.workflow_id)

    # -- answering --------------------------------------------------------------------------
    def _mismatch(self, reason: str, workflow, who: str, kind: str, user_input: str, **detail):
        """The application did something the record does not hold.  Normally a divergence; with
        ``--live`` the live part starts here."""
        if self.plan.on_divergence and self.plan.selector is None and not self.live \
                and self.stop is None:
            return None, self._enter_live(workflow, who, kind, "divergence", user_input,
                                          {"divergence": {"reason": reason, **{
                                              k: v for k, v in detail.items()
                                              if k in ("expected", "actual")}}})
        raise self._diverge(reason, workflow.workflow_id, who, **detail)

    def _take(self, kind: str, workflow, who: str, actual: Dict[str, Any], user_input: str,
              effectful: bool = False):
        """The next recorded op of this node, checked against what is being issued.  Returns
        ``((op_id, state, row), None)``, or ``(None, Live)`` when the live part starts here.
        Raises a divergence when it does not fit."""
        workflow_id = workflow.workflow_id
        key = (workflow_id, who)
        with self._lock:
            if self.stop is not None:
                raise self.stop
            if self.live and not self.plan.downstream:
                return None, Live(user_input)
            at = self._position(key, kind, actual, effectful)
            ops = self.expected.get(key, [])
            if not self.live and self.plan.selector is not None and key == self.from_key \
                    and at == self.from_pos:
                entered = self._enter_live(workflow, who, kind, "from", user_input)
                if self.plan.downstream:           # the call the live part starts at is this recorded op
                    self._consume(key, at)
                return None, entered
            if not self.live and (workflow_id, who, at) in self.branch_points:
                self._choose_branch(workflow, who, kind, user_input, actual)
                ops = self.expected.get(key, [])
            if at >= len(ops) and self.resume:
                self._consume(key, at, self._by_input(kind, effectful))
                # a call the run never got to: it runs now
                return None, Live(user_input)
            if self.live and at >= len(ops):
                return self._found_live(None, workflow_id, who, "the application made a call the run never made",
                                        user_input)
            if self.live and ops[at][0] in self.downstream_ops:
                self._consume(key, at)
                self.live_ops.append(ops[at][0])
                return None, Live(user_input)
            if at >= len(ops):
                return self._mismatch(
                    "the application issued a call the run never made", workflow, who, kind,
                    user_input, actual={"kind": kind, **actual})
            op_id, seq, recorded_kind, state, run_id = ops[at]
            if self.live and recorded_kind != kind:
                return self._found_live(op_id, workflow_id, who,
                                        f"the run made a {recorded_kind!r} call here; the application made {kind!r}",
                                        user_input)
            if recorded_kind != kind:
                return self._mismatch(
                    f"the run made a {recorded_kind!r} call here; the application made {kind!r}",
                    workflow, who, kind, user_input,
                    expected={"op_id": op_id, "kind": recorded_kind},
                    actual={"kind": kind, **actual})
            row = self._row(op_id, recorded_kind, run_id)
            expected_input = row["input"]
            if expected_input is None:
                raise self._diverge(
                    "the run kept no text for this call (the run store was under pressure), so "
                    "it cannot be replayed", workflow_id, who, expected={"op_id": op_id})
            if self.live and row["input_norm"] != actual["input_norm"]:
                self._consume(key, at)
                return self._found_live(op_id, workflow_id, who,
                                        "its input differs from the record: it depends on what changed",
                                        user_input)
            if row["input_norm"] != actual["input_norm"]:
                return self._mismatch(
                    "the application's input differs from the recorded input", workflow, who,
                    kind, user_input,
                    expected={"op_id": op_id, "kind": recorded_kind,
                              "input": _excerpt(row["input_show"]),
                              "input_hash": _digest(row["input_norm"])},
                    actual={"kind": kind, "input": _excerpt(actual["input_show"]),
                            "input_hash": _digest(actual["input_norm"])})
            if state not in ("completed", "failed") and self.resume:
                if effectful and not self._may_retry(who):
                    raise self._refuse(
                        f"service {who!r} has effects and the run died while it was running: it "
                        "may have done its work, so it is not run again (--retry-effects "
                        f"{who} runs it again)", workflow_id=workflow_id, node=who,
                        op_id=op_id)
                self._consume(key, at, self._by_input(kind, effectful))
                # the call the run died in: it runs now
                supersede(op_id, workflow_id, who)
                return None, Live(user_input)
            if self.live and state not in ("completed", "failed"):
                self._consume(key, at)
                return self._found_live(op_id, workflow_id, who,
                                        f"the run stopped while this call was {state}", user_input)
            if state not in ("completed", "failed"):
                return self._mismatch(
                    f"the run stopped while this call was {state}; it has no result to give",
                    workflow, who, kind, user_input,
                    expected={"op_id": op_id, "kind": recorded_kind})
            self._consume(key, at, self._by_input(kind, effectful))
            self.answered += 1
            self._answered_in[workflow_id] = self._answered_in.get(workflow_id, 0) + 1
            self._answered_op(op_id)
            return (op_id, state, row), None

    def _found_live(self, op_id: Optional[str], workflow_id: str, who: str, why: str, user_input: str):
        """``--downstream``: a call the causal edges did not mark as depending on the changed op runs live
        after all; the report names it, so the edges can be judged."""
        self.late.append({"op_id": op_id, "workflow_id": workflow_id, "node": who, "why": why})
        if op_id is not None:
            self.live_ops.append(op_id)
        return None, Live(user_input)

    def _choose_branch(self, workflow, who: str, kind: str, user_input: str,
                       actual: Dict[str, Any]) -> None:
        """The run has branches that went live at this call.  Follow the one the application's
        call belongs to: the one whose first call is this input, or the run itself when its own
        call is.  When that is not clear the replay stops and lists them (``--branch`` chooses)."""
        key = (workflow.workflow_id, who)
        at = self._next.get(key, 0)
        candidates = self.branch_points[(key[0], key[1], at)]
        choice = self.plan.branch
        if choice == "trunk":
            return
        if choice is not None:
            picked = [c for c in candidates if c["run_id"].startswith(choice)]
            if not picked:
                return                                   # a branch of another point: go on
            self._follow(picked[0], key, at)
            return
        trunk = self.expected.get(key, [])
        matches = []
        if at < len(trunk) and trunk[at][2] == kind:
            row = self._row(trunk[at][0], kind, trunk[at][4])
            if row["input_norm"] == actual["input_norm"]:
                matches.append(None)                     # the run itself
        for child in candidates:
            theirs = self._run_ops(child).get(key, [])      # the run's calls before, then its own
            if len(theirs) > at and theirs[at][2] == kind:
                row = self._row(theirs[at][0], kind, child["run_id"])
                if row["input_norm"] == actual["input_norm"]:
                    matches.append(child)
        if len(matches) == 1:
            if matches[0] is not None:
                self._follow(matches[0], key, at)
            return
        options = ["trunk"] + [c["run_id"] for c in candidates]
        if not matches:
            return                                        # nothing it knows: a divergence follows
        raise self._refuse(
            f"the run has {len(candidates)} branch(es) at this call and the application's call "
            "fits more than one; choose with --branch (" + ", ".join(options) + ")",
            workflow_id=key[0], node=who, branches=options)

    def _follow(self, child: Dict[str, Any], key, at: int) -> None:
        """From this call the ops are the branch's: rebuild the lists as parent-so-far plus the
        branch (whose own list starts with the parent's calls before it went live)."""
        self.followed = child["run_id"]
        ops = self._run_ops(child)
        done = dict(self._next)
        for other in set(self.expected) | set(ops):
            self.expected[other] = ops.get(other, self.expected.get(other, [])[:done.get(other, 0)])
            self._next.setdefault(other, 0)
        self.total = sum(len(v) for v in self.expected.values())

    def _row(self, op_id: str, kind: str, run_id: Optional[str] = None) -> Dict[str, Any]:
        """What the record holds of one op, read when it is answered."""
        store, run_id = self.store, run_id or self.run_id
        op = store._query("SELECT error_json FROM ops WHERE run_id=? AND op_id=?",
                          (run_id, op_id))[0]
        row: Dict[str, Any] = {"error": _json(store, op["error_json"])}
        if kind in SERVICE_KINDS:
            io = (store._query("SELECT inputs, outputs FROM service_io WHERE run_id=? AND "
                               "op_id=?", (run_id, op_id)) or [{}])[0]
            raw = _text(store, io.get("inputs"))
            row["input"] = raw
            data = json.loads(raw) if raw is not None else None
            row["input_norm"] = json.dumps(codec.normalise(data), sort_keys=True)
            row["input_show"] = raw
            row["outputs"] = _text(store, io.get("outputs"))
            return row
        turn = (store._query("SELECT phases_json, reply_text FROM turn_provenance WHERE "
                             "run_id=? AND op_id=?", (run_id, op_id)) or [{}])[0]
        phases = _json(store, turn.get("phases_json")) or {}
        row["input"] = row["input_show"] = phases.get("input")
        row["input_norm"] = phases.get("input")
        if phases.get("media_digest") and phases.get("input") is not None:
            row["input_norm"] = phases["input"] + _media_key_of(phases["media_digest"])
        row["parts"] = phases.get("media_out")
        row["reply"] = _text(store, turn.get("reply_text"))
        row["store_seq"] = phases.get("store_seq")
        return row

    def _by_input(self, kind: str, effectful: bool) -> bool:
        """Whether calls of this kind are matched on their input, not their place: a service call
        in a resume with parallelism on (calls to one service node may arrive out of order)."""
        return self.resume and self.unordered and kind == "service" and not effectful

    def _position(self, key, kind: str, actual: Dict[str, Any], effectful: bool = False) -> int:
        """Which recorded call of this node the call being made is: the next one, or (see
        :meth:`_by_input`) the first not yet used whose input is the same."""
        if not self._by_input(kind, effectful):
            return self._next.get(key, 0)
        ops, used = self.expected.get(key, []), self._used.setdefault(key, set())
        for index, op in enumerate(ops):
            if index not in used and self._row(op[0], op[2], op[4])["input_norm"] == \
                    actual["input_norm"]:
                return index
        return len(ops)

    def _left(self, key, index: int) -> bool:
        """Whether the recorded call at ``index`` of this node has not been met yet."""
        if key in self._by_input_keys:
            return index not in self._used.get(key, set())
        return index >= self._next.get(key, 0)

    def _consume(self, key, at: int, by_input: bool = False) -> None:
        if by_input:
            self._by_input_keys.add(key)
            self._used.setdefault(key, set()).add(at)
        else:
            self._next[key] = max(self._next.get(key, 0), at + 1)

    def _answered_op(self, op_id: str) -> None:
        """An op was answered from the record (a resume writes it into its own journal)."""

    def _unmasked(self, text: Optional[str], workflow_id: str, who: str, op_id: str) -> None:
        """A recorded value that was redacted cannot be given back: it would be a guess at what
        the application saw."""
        if not self.raw and text and REDACTED.search(text):
            raise self._diverge(
                "the recorded value was redacted when the run was recorded, so it cannot be "
                "given back exactly", workflow_id, who, expected={"op_id": op_id})

    def _may_retry(self, node: str) -> bool:
        allowed = getattr(self.plan, "retry_effects", ())
        return "all" in allowed or node in allowed

    def _raise_recorded(self, row: Dict[str, Any], workflow_id: str, who: str, op_id: str) -> None:
        error = row["error"]
        if not isinstance(error, dict):
            raise self._diverge("the run recorded a failure without its details", workflow_id,
                                who, expected={"op_id": op_id})
        try:
            exc = codec.rebuild_error(error.get("type", "?"), error, error.get("message", ""))
        except codec.NotRestorable as exc_:
            raise self._diverge(f"the recorded error cannot be raised again: {exc_.what}",
                                workflow_id, who, expected={"op_id": op_id}) from None
        raise exc

    def answer(self, workflow, kind: str, agent_name: str, user_input: str, parts=None):
        """The reply to a call to an agent: a ``Message``, a raised error, or ``Live``.  ``parts``: the
        media the call was made with; the record holds the input as the turn stored it (the words and a
        marker per part) and a digest of the media, and both must match."""
        marked = user_input + marker_suffix(parts)
        redacted = self._text(marked)
        taken, live = self._take(kind, workflow, agent_name,
                                 {"input_norm": redacted + _media_key(parts), "input_show": redacted},
                                 user_input)
        if live is not None:
            return live
        op_id, state, row = taken
        if state == "failed":
            self._unmasked(json.dumps(row["error"], default=str), workflow.workflow_id,
                           agent_name, op_id)
            self._raise_recorded(row, workflow.workflow_id, agent_name, op_id)
        self._unmasked(row.get("reply"), workflow.workflow_id, agent_name, op_id)
        message = Message(role="assistant", content=row.get("reply"), call_id=op_id,
                          parts=self._recorded_parts(row, workflow.workflow_id, agent_name, op_id))
        if self.feeds_history:                # the agent's own history, for the live part to read
            agent = workflow._get_agent_state(agent_name)
            if agent.memory is None:
                agent.history.append(Message(role="user", content=marked))
                agent.record_response(message, 0.0, 0.0)
        return message

    def _recorded_parts(self, row: Dict[str, Any], workflow_id: str, agent: str, op_id: str):
        """The media the model made in a recorded reply, given back whole; a reply whose media the run did
        not keep (``runs.media=drop`` or over the cap) cannot be replayed exactly, and the replay stops."""
        records = row.get("parts")
        if not records:
            return None
        out = []
        for record in records:
            if record.get("stored") is not True:
                raise self._diverge(
                    "the recorded reply holds media the run did not keep "
                    f"({record.get('stored')}: set runs.media=store and runs.media_cap_mb to keep it), so it "
                    "cannot be replayed exactly", workflow_id, agent, expected={"op_id": op_id})
            data = record.get("data")
            if data is None and record.get("ref"):
                try:
                    data = self.store.read_media(record["ref"], record.get("sha256"))
                except OSError as exc:
                    raise self._diverge(f"the recorded media cannot be read ({exc})", workflow_id, agent,
                                        expected={"op_id": op_id}) from None
            out.append(MediaPart.from_record({**record, "data": data}))
        return out

    def service(self, workflow, kind: str, node, args: tuple, kwargs: dict) -> Any:
        encoded = self._value(codec.encode({"args": list(args), "kwargs": dict(kwargs)}))
        shown = json.dumps(encoded, default=str)
        norm = json.dumps(codec.normalise(encoded), sort_keys=True)
        kind = "service"                         # the record does not tell sync from async calls
        taken, live = self._take(kind, workflow, node.name,
                                 {"input_norm": norm, "input_show": shown}, "",
                                 effectful=bool(getattr(node, "effects", False)))
        if live is not None:
            return LIVE
        op_id, state, row = taken
        if state == "failed":
            self._unmasked(json.dumps(row["error"], default=str), workflow.workflow_id,
                           node.name, op_id)
            self._raise_recorded(row, workflow.workflow_id, node.name, op_id)
        outputs = row.get("outputs")
        self._unmasked(outputs, workflow.workflow_id, node.name, op_id)
        if outputs is None:
            return None                          # nothing stored: the call returned None
        try:
            data = json.loads(outputs)
            return codec.decode(data)
        except (codec.NotRestorable, ValueError) as exc:
            what = exc.what if isinstance(exc, codec.NotRestorable) else "unreadable record"
            raise self._diverge(f"the recorded result cannot be given back exactly: {what}",
                                workflow.workflow_id, node.name,
                                expected={"op_id": op_id}) from None

    # -- tools of the live part -------------------------------------------------------------
    @staticmethod
    def _selected(selectors: Sequence[str], workflow_id: str, agent: str, tool: str,
                  effectful: bool) -> bool:
        for sel in selectors:
            if sel == "all" or (sel == "effects" and effectful) or sel == tool:
                return True
            parts = sel.split(":")
            if len(parts) == 2 and parts == [agent, tool]:
                return True
            if len(parts) == 3 and parts == [workflow_id, agent, tool]:
                return True
        return False

    def _pool(self) -> List[Dict[str, Any]]:
        """The tool calls the run recorded (whole), in issue order, each used at most once."""
        if self._tool_pool is None:
            pool: List[Dict[str, Any]] = []
            runs = [self.run_id] + ([self.followed] if self.followed else [])
            for rid in runs:
                for turn in self.store.iter_query(
                        "SELECT t.workflow_id, t.agent_id, t.phases_json, o.seq FROM "
                        "turn_provenance t JOIN ops o ON o.run_id=t.run_id AND o.op_id=t.op_id "
                        "WHERE t.run_id=? ORDER BY o.seq", (rid,)):
                    phases = _json(self.store, turn["phases_json"]) or {}
                    for call in phases.get("tools") or []:
                        pool.append({"workflow_id": turn["workflow_id"],
                                     "agent": turn["agent_id"], "name": call.get("name"),
                                     "arguments": call.get("arguments_full"),
                                     "result": call.get("result_full"),
                                     "failed": call.get("failed", call.get("is_error")),
                                     "whole": "arguments_full" in call})
            self._tool_pool = pool
        return self._tool_pool

    def tool(self, agent, tool_name: str, arguments: Any) -> Any:
        """A tool call made by a live turn.  Answered from the record (``--reuse``), run
        (``--rerun``; by default a tool without effects), or refused (a tool with effects that
        ``--allow-effects`` does not name): nothing is run that was not asked for."""
        with self._lock:
            if not self.live:
                return LIVE
            sets = self.plan.sets
            if "tool_result" in sets and not self._tool_override_used:
                self._tool_override_used = True
                self._log_tool(agent, tool_name, "set", None)
                return sets["tool_result"]
            workflow = getattr(agent, "workflow", None)
            wid = getattr(workflow, "workflow_id", "")
            effectful = bool(agent.tool_has_effects(tool_name))
            args = (wid, agent.name, tool_name, effectful)
            plan = self.plan
            if self._selected(plan.reuse, *args):
                mode = "reuse"
            elif self._selected(plan.rerun, *args):
                mode = "rerun"
            else:
                mode = "deny" if effectful else "rerun"
            if mode == "deny":
                raise self._refuse(
                    f"tool {tool_name!r} of agent {agent.name!r} has effects and the live part "
                    f"may not run it: name it in --allow-effects with --rerun to run it, or in "
                    f"--reuse to answer it from the record", workflow_id=wid, node=agent.name,
                    tool=tool_name)
            if mode == "rerun":
                if effectful and not self._selected(plan.allow_effects, *args):
                    raise self._refuse(
                        f"tool {tool_name!r} of agent {agent.name!r} has effects: --rerun needs "
                        f"--allow-effects {tool_name} as well", workflow_id=wid,
                        node=agent.name, tool=tool_name)
                self._log_tool(agent, tool_name, "rerun", None)
                return LIVE
            wanted = json.dumps(arguments, sort_keys=True, default=str)
            for entry in self._pool():
                if entry["name"] != tool_name or entry["agent"] != agent.name \
                        or entry["workflow_id"] != wid:
                    continue
                if not entry["whole"]:
                    raise self._refuse(
                        f"the run kept only a preview of its call of tool {tool_name!r} (it was "
                        "recorded by an older version), so it cannot be answered from the record",
                        workflow_id=wid, node=agent.name, tool=tool_name)
                if json.dumps(entry["arguments"], sort_keys=True, default=str) != wanted:
                    continue
                if entry["failed"]:
                    raise self._refuse(
                        f"the recorded call of tool {tool_name!r} with these arguments failed; "
                        "its error cannot be raised again from the record (use --rerun)",
                        workflow_id=wid, node=agent.name, tool=tool_name)
                self._tool_pool.remove(entry)
                self._log_tool(agent, tool_name, "reuse", None)
                return entry["result"]
            raise self._refuse(
                f"--reuse {tool_name}: the run has no unused call of {tool_name!r} with "
                f"these arguments ({_excerpt(arguments)}); use --rerun {tool_name} to run it",
                workflow_id=wid, node=agent.name, tool=tool_name)

    def _log_tool(self, agent, tool_name: str, how: str, note: Optional[str]) -> None:
        self.tool_log.append({"agent": agent.name, "tool": tool_name, "how": how})

    # -- memory -----------------------------------------------------------------------------
    def downstream_report(self) -> Optional[Dict[str, Any]]:
        """What a ``--downstream`` replay did, for the run's record and the command's output."""
        if not self.plan.downstream:
            return None
        return {"live": list(self.live_ops), "answered": self.answered, "found_by_input": list(self.late),
                "skipped": list(self.skipped), "depends_on": sorted(self.downstream_ops)}

    def _downstream_memory(self, workflow) -> Optional[Tuple[int, List[Tuple[str, str, str, int]]]]:
        """``(cut, turns)`` for the fork of a workflow in a ``--downstream`` replay: its memory as it stood
        when its first dependent turn began, plus every turn of it the run recorded that does not depend on
        the changed op (those are answered from the record, so they write nothing: their rows are put in the
        fork).  ``None`` when the workflow has no dependent turn."""
        wid = workflow.workflow_id
        cuts = []
        for (w, _), ops in self.expected.items():
            if w != wid:
                continue
            for op in ops:
                if op[0] in self.downstream_ops and op[2] in AGENT_KINDS:
                    seq = self._row(op[0], op[2], op[4]).get("store_seq")
                    if seq is not None:
                        cuts.append(int(seq))
        if not cuts:
            return None
        turns = [(w, a, c, t) for (w, a, c, t, op_id) in self._recorded_turns()
                 if w == wid and op_id not in self.downstream_ops]
        return min(cuts), turns

    def _live_cut(self, workflow) -> int:
        """Where this workflow's memory stood when the live part started: the sequence number the
        next recorded turn of it began at (it saw everything before), else where its memory ended
        in the run."""
        wid = workflow.workflow_id
        waiting = sorted((ops[self._next[key]][1], ops[self._next[key]][0], ops[self._next[key]][4])
                         for key, ops in self.expected.items()
                         if key[0] == wid and self._next[key] < len(ops))
        for _, op_id, run_id in waiting:
            if run_id != self.run_id:
                break
            seq = self._row(op_id, "send", run_id).get("store_seq")
            if seq is not None:
                return int(seq)
        end = self.ends.get(workflow.name)
        if end is None:
            raise self._refuse(
                "the run does not say where this workflow's memory ended, so the live part "
                "cannot be placed (record the run again with this version)",
                workflow_id=wid)
        return int(end)

    def fork_store(self, workflow, source, close_source: bool):
        """The store a workflow of the replay uses: a fork of ``source`` as the run first saw it
        (as it stood when the live part starts, in a live replay).  ``source`` is only read; it is
        closed afterwards when ``close_source`` (a store the replay opened itself), and never when
        the application passed it in."""
        with self._lock:
            also: List[Tuple[str, str, str, int]] = []
            planned = self._downstream_memory(workflow) if self.live and self.plan.downstream else None
            if planned is not None:
                cut, also = planned
            elif self.live:
                cut = self._live_cut(workflow)
            else:
                cut = self.cuts.get(workflow.name)
            if cut is None:
                raise self._diverge(
                    "the application opened memory the run did not", workflow.workflow_id,
                    workflow.name, actual={"workflow": workflow.name})
            if cut > source.current_seq:
                raise self._diverge(
                    f"memory no longer holds what the run started with (it is at {source.current_seq}, "
                    f"the run started at {cut})", workflow.workflow_id, workflow.name)
            branch = f"replay-{self.run_id[:8]}-{len(self._forks) + 1}-{uuid.uuid4().hex[:6]}"
            try:
                fork = source.fork(cut, branch, None, also) if also else source.fork(cut, branch)
            except ForkUnavailableError as exc:
                if not also:
                    raise
                raise self._refuse(
                    "memory cannot be put as it was for a --downstream replay: the memory backend cannot copy "
                    f"the turns that do not depend on the changed op into a fork ({exc}); replay "
                    "without --downstream", workflow_id=workflow.workflow_id, node=workflow.name) from None
            path = getattr(fork.backend, "db_path", None)
            self._forks.append((fork, branch, source, close_source))
            self._fork_workflows[workflow.workflow_id] = len(self._forks)
            if path and path != ":memory:":
                self.fork_paths.append(path)
            return fork

    def cleanup(self) -> None:
        """Close the forks and delete them unless ``keep_fork``; close the sources the replay
        opened itself (they were only read)."""
        for fork, branch, source, opened_here in self._forks:
            try:
                fork.close()
            except Exception as exc:                        # noqa: BLE001
                log.warning("closing the replay's memory failed: %s", exc)
            if not self.keep_fork:
                try:
                    source.drop_fork(branch)
                except Exception as exc:                    # noqa: BLE001
                    log.warning("deleting the replay's memory failed: %s", exc)
            if opened_here:
                try:
                    source.close()
                except Exception as exc:                    # noqa: BLE001
                    log.warning("closing the source memory store failed: %s", exc)
        self._forks.clear()


RESUMABLE = ("crashed", "interrupted", "failed", "suspended")


class Resumer(Replayer):
    """Continues a run that did not finish (FR-RSM-01): the application runs again, each call is
    answered from the run journal when the run finished it, and runs for real when the run died in
    it or never got to it.  The journal holds the application's own values, so nothing is masked
    and a call is matched on exactly what the application passes.  Memory is the run's own (not a
    fork): what the finished turns wrote is there, and a turn the run died in is completed by
    memory's interrupted-turn handling.  The new run continues the journal of the run it resumes,
    so a resume that dies in turn can itself be resumed from that one journal."""

    def __init__(self, store: RunStore, run: Dict[str, Any], redactor: Any, journal: JournalOps,
                 plan: Optional[LivePlan] = None) -> None:
        self._setup(store, run, redactor, plan)
        self.raw, self.resume, self.feeds_history = True, True, True
        self.journal = journal
        self.cuts, self.ends = {}, {}
        self.branch_points = {}
        self._check_resumable()
        self._index()

    def _check_resumable(self) -> None:
        rid, status = self.run_id, self.run["status"]
        if status not in RESUMABLE:
            raise ReplayUnavailable(
                f"run {rid} is {status}: only a run that crashed, failed, was interrupted or is "
                "suspended can be resumed")
        note = self._notes()
        if note.get("resumed_by"):
            raise ReplayUnavailable(f"run {rid} was already resumed as run {note['resumed_by']}: "
                                    "resume that one")
        kept = note.get("journal")
        if isinstance(kept, dict) and kept.get("complete") is False:
            raise ReplayUnavailable(f"run {rid}'s journal could not be kept whole "
                                    f"({kept.get('why')}), so it cannot be resumed")
        if self.journal.damaged:
            raise ReplayUnavailable(f"run {rid}'s journal is damaged in the middle (not only at "
                                    "its end), so it cannot be resumed")
        if self.journal.header.get("v") != VERSION:
            raise ReplayUnavailable(f"run {rid}'s journal is of another version")

    def _run_ops(self, run: Dict[str, Any]) -> Dict[Tuple[str, str], List[Tuple]]:
        self._by_op = {e["issue"]["op"]: e for e in self.journal.ops}
        done = {op for op, e in self._by_op.items() if e["outcome"] is not None}
        out: Dict[Tuple[str, str], List[Tuple]] = {}
        for entry in self.journal.ops:
            issue, outcome = entry["issue"], entry["outcome"]
            if issue.get("nested") in done:           # made inside a call that finished: answered whole
                continue
            out.setdefault((issue["wf"], issue["node"]), []).append(
                (issue["op"], issue["seq"], issue["kind"],
                 outcome["state"] if outcome else "unfinished", self.run_id))
        return out

    def _find_branches(self) -> None:
        self.branch_points = {}

    def _row(self, op_id: str, kind: str, run_id: Optional[str] = None) -> Dict[str, Any]:
        entry = self._by_op[op_id]
        issue, outcome = entry["issue"], entry["outcome"] or {}
        row: Dict[str, Any] = {"error": outcome.get("err")}
        if kind in SERVICE_KINDS:
            row["input"] = row["input_show"] = json.dumps(issue["in"], default=str)
            row["input_norm"] = json.dumps(codec.normalise(issue["in"]), sort_keys=True)
            out = outcome.get("out")
            row["outputs"] = None if out is None else json.dumps(out)
        else:
            row["input"] = row["input_norm"] = row["input_show"] = issue["in"]
            row["reply"] = (outcome.get("out") or {}).get("text")
            made = (outcome.get("out") or {}).get("parts")
            row["parts"] = None
            if made:
                decoded = codec.decode(made) if isinstance(made, (dict, list)) else None
                row["parts"] = [dict(r, stored=r.get("stored", True)) for r in decoded or []]
        return row

    def finish(self, status: str, exit_code: int) -> Optional[Dict[str, Any]]:
        """A recorded op the application never issued is a divergence (an op the run died in is
        not: it has no outcome to give)."""
        with self._lock:
            if self.stop is not None:
                return self.stop.report
            if self.live:
                return None
            unissued = [(key, [o for i, o in enumerate(ops) if self._left(key, i)
                               and o[3] in ("completed", "failed")])
                        for key, ops in self.expected.items()]
            unissued = [(key, ops) for key, ops in unissued if ops]
            if unissued:
                key, ops = unissued[0]
                total = sum(len(o) for _, o in unissued)
                self.stop = ReplayDivergence({
                    "reason": f"the application ended before issuing {total} finished op(s) of "
                              "the run", "workflow_id": key[0], "node": key[1],
                    "position": self._next.get(key, 0),
                    "recorded_ops_of_node": len(self.expected[key]), "ops_answered": self.answered,
                    "first_unissued": {"op_id": ops[0][0], "kind": ops[0][2]}})
                return self.stop.report
            if self._nondet_left() is not None:
                return self.stop.report
            return None

    def tool(self, agent, tool_name: str, arguments: Any) -> Any:
        return LIVE                       # the run's own tool journal keeps effects from repeating

    def fork_store(self, workflow, source, close_source: bool):
        return source                     # the run's own memory, not a copy

    def check_ephemeral(self, workflow) -> None:
        with self._lock:
            if self._answered_in.get(workflow.workflow_id):
                raise self._refuse(
                    "the memory of this workflow lives only in memory, so what its finished turns "
                    "wrote is gone: the run cannot be resumed", workflow_id=workflow.workflow_id)


# -- the network guard ---------------------------------------------------------------------------
def _is_local(address: Any) -> bool:
    if isinstance(address, (str, bytes)):            # a unix socket path
        return True
    host = address[0] if isinstance(address, tuple) and address else ""
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    return host.startswith(LOOPBACK) or host in ("", "0.0.0.0", "::")


class NetworkGuard:
    """While active, a connection to an address that is not this machine raises
    :class:`ReplayNetworkBlocked` and is counted.  Replaces ``connect``, ``connect_ex`` and
    ``sendto`` of ``socket.socket``; undone on exit."""

    def __init__(self, sink: List[str]) -> None:
        self.sink = sink
        self._saved: Dict[str, Any] = {}

    def __enter__(self) -> "NetworkGuard":
        sink = self.sink

        def guarded(name: str, index: int):
            original = getattr(socket.socket, name)
            self._saved[name] = original

            def wrapper(sock, *args, **kwargs):
                address = args[index] if args and len(args) > index else kwargs.get("address")
                if not _is_local(address):
                    sink.append(f"{name} {address}")
                    raise ReplayNetworkBlocked(
                        f"outbound connection to {address!r} refused: a recorded replay makes "
                        "no calls outside this machine (pass --allow-network to allow them)")
                return original(sock, *args, **kwargs)
            setattr(socket.socket, name, wrapper)
        guarded("connect", 0)
        guarded("connect_ex", 0)
        guarded("sendto", -1)                  # sendto(data, address) or sendto(data, flags, address)
        return self

    def __exit__(self, *exc) -> None:
        for name, original in self._saved.items():
            setattr(socket.socket, name, original)
        self._saved.clear()


# -- checks before launching ----------------------------------------------------------------------
def app_file_hashes(root: str, modules: Optional[Any] = None) -> Dict[str, str]:
    """``{path relative to root: sha256}`` of the application's Python files that are loaded:
    files under ``root`` that are not in a virtual environment or ``site-packages``."""
    root = os.path.realpath(root)
    out: Dict[str, str] = {}
    for module in list((modules if modules is not None else sys.modules).values()):
        path = getattr(module, "__file__", None)
        if not path or not path.endswith(".py"):
            continue
        real = os.path.realpath(path)
        if not (real == root or real.startswith(root + os.sep)):
            continue
        rel = os.path.relpath(real, root)
        if "site-packages" in rel.split(os.sep) or any(p.startswith(".venv") or p == "venv"
                                                       for p in rel.split(os.sep)):
            continue
        try:
            with open(real, "rb") as handle:
                out[rel] = hashlib.sha256(handle.read()).hexdigest()
        except OSError:
            continue
    return out


def compatibility(run: Dict[str, Any], root: str, script: str, current_patterns: Any,
                  version: str, split: bool = False):
    """What differs between the run and now, as sentences; empty when the replay can proceed.
    With ``split``: ``(blocking, code_changes)``: a resume goes on with changed code (that is what
    it is for) but not with another MotifAI or other redaction patterns."""
    note = json.loads(run.get("config_json") or "{}")
    problems: List[str] = []
    changed: List[str] = []
    marker = note.get("replay_code") or {}
    recorded_version = marker.get("motif_ai")
    if recorded_version and recorded_version != version:
        problems.append(f"MotifAI {recorded_version} recorded the run; this is {version}")
    for rel, digest in sorted((marker.get("files") or {}).items()):
        path = os.path.join(root, rel)
        try:
            with open(path, "rb") as handle:
                now = hashlib.sha256(handle.read()).hexdigest()
        except OSError:
            changed.append(f"{rel}: no longer exists")
            continue
        if now != digest:
            changed.append(f"{rel}: changed since the run")
    recorded_patterns = (note.get("observability") or {}).get("redact_patterns")
    if recorded_patterns is not None and list(recorded_patterns) != list(current_patterns or []):
        problems.append("the redaction patterns differ from those of the run, so recorded "
                        "inputs cannot be compared")
    return (problems, changed) if split else problems + changed


def report_text(report: Dict[str, Any]) -> str:
    lines = [f"replay diverged: {report.get('reason')}"]
    where = report.get("node")
    if where:
        lines.append(f"  at        {report.get('workflow_id') or '-'}:{where}  position "
                     f"{report.get('position')} of {report.get('recorded_ops_of_node')} recorded")
    for label, key in (("expected", "expected"), ("actual", "actual")):
        item = report.get(key)
        if item:
            parts = [f"{k}={v}" for k, v in item.items()]
            lines.append(f"  {label:<9} " + "  ".join(parts))
    for near in report.get("nearby_recorded") or []:
        lines.append(f"  recorded  #{near['position']} op:{near['op_id']} {near['kind']} "
                     f"{near['state']}")
    if report.get("matches_branch"):
        lines.append(f"  this is the divergence recorded as branch {report['matches_branch']}")
    lines.append(f"  ops answered before the stop: {report.get('ops_answered')}")
    return "\n".join(lines)
