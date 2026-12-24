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
import socket
import sys
import threading
import uuid
from typing import Any, Dict, Generator, List, Optional, Tuple

from motif_ai.core.llm import Message
from motif_ai.runtime import codec
from motif_ai.runtime.inspection import _json, _text
from motif_ai.runtime.runstore import RunStore

log = logging.getLogger("motif_ai.runtime")

EXCERPT = 160
AGENT_KINDS = ("send", "send_async", "stream", "stream_async")
SERVICE_KINDS = ("service", "service_async")
LOOPBACK = ("127.", "::1", "localhost")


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


def _excerpt(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = text.replace("\n", "\\n")
    return text if len(text) <= EXCERPT else text[:EXCERPT] + f"... [{len(text)} chars]"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


class Replayer:
    """Answers the ops of one recorded run.  Thread-safe; installed with
    :func:`motif_ai.core.replay_hook.configure_replayer`."""

    def __init__(self, store: RunStore, run: Dict[str, Any], redactor: Any) -> None:
        self.store, self.run, self.redactor = store, run, redactor
        self.run_id = run["run_id"]
        self._lock = threading.RLock()
        self.stop: Optional[ReplayStop] = None
        self.answered = 0
        self.blocked: List[str] = []
        self._forks: List[Tuple[Any, str, Any, bool]] = []   # fork, branch id, source, we opened it
        self.keep_fork = False
        self.fork_paths: List[str] = []
        note = self._notes()
        self.cuts: Dict[str, int] = dict((note.get("replay_record") or {}).get("memory_cuts") or {})
        self._check_record(note)
        self._index()

    # -- the record -------------------------------------------------------------------------
    def _notes(self) -> Dict[str, Any]:
        try:
            return json.loads(self.run.get("config_json") or "{}")
        except ValueError:
            return {}

    def _check_record(self, note: Dict[str, Any]) -> None:
        marker = note.get("replay_record")
        if not isinstance(marker, dict) or marker.get("codec") != codec.CODEC:
            raise ReplayUnavailable(
                f"run {self.run_id} was recorded without replay support (its values are not "
                "written in a form that can be restored exactly); record it again with "
                "'motif-ai run'")
        capture = (note.get("observability") or {}).get("capture", "full")
        if capture != "full":
            raise ReplayUnavailable(
                f"run {self.run_id} was recorded with capture={capture}: its inputs and outputs "
                "were not kept, so it cannot be replayed (nothing is guessed)")
        provenance = note.get("provenance") or {}
        if not provenance.get("complete", False):
            raise ReplayUnavailable(
                f"run {self.run_id} has an incomplete record (dropped "
                f"{provenance.get('dropped')}, degraded {provenance.get('degraded')}, failed "
                f"{provenance.get('failed_records')}, recorder errors "
                f"{provenance.get('recorder_errors')}), so it cannot be replayed")
        if self.run.get("dropped"):
            raise ReplayUnavailable(f"run {self.run_id} dropped {self.run['dropped']} records")
        if self.run["status"] in ("starting", "inprogress", "running", "draining"):
            raise ReplayUnavailable(f"run {self.run_id} is still active")

    def _index(self) -> None:
        """The ops to answer, per ``(workflow_id, node)`` in issue order.  An op with a ``call``
        parent was made inside another op, which is answered whole: it is not issued again."""
        covered = {r["op_id"] for r in self.store.iter_query(
            "SELECT DISTINCT op_id FROM op_parents WHERE run_id=? AND kind='call'",
            (self.run_id,))}
        self.expected: Dict[Tuple[str, str], List[Tuple[str, int, str, str]]] = {}
        self.total = 0
        for op in self.store.iter_query(
                "SELECT op_id, seq, kind, workflow_id, agent_id, node_id, state FROM ops "
                "WHERE run_id=? ORDER BY seq, op_id", (self.run_id,)):
            if op["op_id"] in covered or op["state"] == "cancelled":
                continue
            who = op["agent_id"] if op["kind"] in AGENT_KINDS else op["node_id"]
            self.expected.setdefault((op["workflow_id"] or "", who or ""), []).append(
                (op["op_id"], op["seq"], op["kind"], op["state"]))
            self.total += 1
        self._next: Dict[Tuple[str, str], int] = {key: 0 for key in self.expected}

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

    def finish(self, status: str, exit_code: int) -> Optional[Dict[str, Any]]:
        """After the application ended: the report of a divergence, or ``None`` for a faithful
        replay.  Recorded ops the application never issued, and a different exit status, are
        divergences too."""
        with self._lock:
            if self.stop is not None:
                return self.stop.report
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
            recorded = self.run.get("exit_code")
            if recorded is not None and recorded != exit_code:
                self.stop = ReplayDivergence({
                    "reason": f"the application ended with status {exit_code}; the run ended "
                              f"with {recorded}",
                    "ops_answered": self.answered})
                return self.stop.report
            return None

    # -- answering --------------------------------------------------------------------------
    def _take(self, kind: str, workflow, who: str, actual: Dict[str, Any]
              ) -> Tuple[str, str, Dict[str, Any]]:
        """The next recorded op of this node, checked against what is being issued.  Returns
        ``(op_id, state, row)``.  Raises a divergence when it does not fit."""
        workflow_id = workflow.workflow_id
        key = (workflow_id, who)
        with self._lock:
            if self.stop is not None:
                raise self.stop
            ops = self.expected.get(key, [])
            at = self._next.get(key, 0)
            if at >= len(ops):
                raise self._diverge(
                    "the application issued a call the run never made", workflow_id, who,
                    actual={"kind": kind, **actual})
            op_id, seq, recorded_kind, state = ops[at]
            if recorded_kind != kind:
                raise self._diverge(
                    f"the run made a {recorded_kind!r} call here; the application made {kind!r}",
                    workflow_id, who, expected={"op_id": op_id, "kind": recorded_kind},
                    actual={"kind": kind, **actual})
            row = self._row(op_id, recorded_kind)
            expected_input = row["input"]
            if expected_input is None:
                raise self._diverge(
                    "the run kept no text for this call (the run store was under pressure), so "
                    "it cannot be replayed", workflow_id, who, expected={"op_id": op_id})
            if row["input_norm"] != actual["input_norm"]:
                raise self._diverge(
                    "the application's input differs from the recorded input", workflow_id, who,
                    expected={"op_id": op_id, "kind": recorded_kind,
                              "input": _excerpt(row["input_show"]),
                              "input_hash": _digest(row["input_norm"])},
                    actual={"kind": kind, "input": _excerpt(actual["input_show"]),
                            "input_hash": _digest(actual["input_norm"])})
            if state not in ("completed", "failed"):
                raise self._diverge(
                    f"the run stopped while this call was {state}; it has no result to give",
                    workflow_id, who, expected={"op_id": op_id, "kind": recorded_kind})
            self._next[key] = at + 1
            self.answered += 1
            return op_id, state, row

    def _row(self, op_id: str, kind: str) -> Dict[str, Any]:
        """What the record holds of one op, read when it is answered."""
        store, run_id = self.store, self.run_id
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
        row["input"] = row["input_norm"] = row["input_show"] = phases.get("input")
        row["reply"] = _text(store, turn.get("reply_text"))
        return row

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

    def send(self, workflow, kind: str, agent_name: str, user_input: str) -> Message:
        redacted = self.redactor.redact_text(user_input)
        op_id, state, row = self._take(
            kind, workflow, agent_name,
            {"input_norm": redacted, "input_show": redacted})
        if state == "failed":
            self._raise_recorded(row, workflow.workflow_id, agent_name, op_id)
        return Message(role="assistant", content=row.get("reply"), call_id=op_id)

    def stream(self, workflow, kind: str, agent_name: str, user_input: str
               ) -> Generator[str, None, Message]:
        message = self.send(workflow, kind, agent_name, user_input)
        if message.content:
            yield message.content
        return message

    def service(self, workflow, kind: str, node, args: tuple, kwargs: dict) -> Any:
        encoded = self.redactor.redact(codec.encode({"args": list(args), "kwargs": dict(kwargs)}))
        shown = json.dumps(encoded, default=str)
        norm = json.dumps(codec.normalise(encoded), sort_keys=True)
        kind = "service"                         # the record does not tell sync from async calls
        op_id, state, row = self._take(kind, workflow, node.name,
                                       {"input_norm": norm, "input_show": shown})
        if state == "failed":
            self._raise_recorded(row, workflow.workflow_id, node.name, op_id)
        outputs = row.get("outputs")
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

    # -- memory -----------------------------------------------------------------------------
    def fork_store(self, workflow, source, close_source: bool):
        """The store a workflow of the replay uses: a fork of ``source`` as the run first saw it.
        ``source`` is only read; it is closed afterwards when ``close_source`` (a store the
        replay opened itself), and never when the application passed it in."""
        with self._lock:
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
            fork = source.fork(cut, branch)
            path = getattr(fork.backend, "db_path", None)
            self._forks.append((fork, branch, source, close_source))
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
                  version: str) -> List[str]:
    """What differs between the run and now, as sentences; empty when the replay can proceed."""
    note = json.loads(run.get("config_json") or "{}")
    problems: List[str] = []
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
            problems.append(f"{rel}: no longer exists")
            continue
        if now != digest:
            problems.append(f"{rel}: changed since the run")
    recorded_patterns = (note.get("observability") or {}).get("redact_patterns")
    if recorded_patterns is not None and list(recorded_patterns) != list(current_patterns or []):
        problems.append("the redaction patterns differ from those of the run, so recorded "
                        "inputs cannot be compared")
    return problems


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
