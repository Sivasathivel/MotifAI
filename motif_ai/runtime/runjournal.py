"""The run journal (FR-RSM-02): what resuming a run needs, written before a result is returned.

One append-only file per run, ``<runs dir>/<run_id>.journal``, mode 0600: a JSON line per op issued
and per op ended, each behind a CRC-32 of the line, written by the thread that makes the call.  A
line is one ``write`` of an ``O_APPEND`` file, so a process that is killed leaves whole lines and at
most a torn last one, which the reader drops.  ``runs.fsync = never`` (default) survives the death
of the process; ``op`` also syncs each line, to survive the machine's.

It holds the *raw* inputs and outputs of the run (a resume must hand the application exactly what
it saw), so it is kept only while it is needed: removed when the run completes, kept for a run
that did not (failed, interrupted, crashed) until that run is resumed to completion or pruned.  A
run recorded with ``capture=refs``, which keeps no text, keeps no journal either.

Records (``t``): ``H`` header, ``I`` issue (``op``, ``seq``, ``kind``, ``wf``, ``node``, ``in``,
``nested`` = the op whose code made this call), ``O`` outcome (``op``, ``state``, ``out``/``err``),
``X`` an unfinished op that a resume ran again (``op`` is superseded by ``by``), ``E`` end of
the run (``status``), ``N`` a nondeterministic call of application code (``k`` kind, ``s`` site,
``v`` value, ``o`` the op it was made in, if any; FR-RSM-04), ``G`` a version gate (``name``,
``v``; FR-RSM-06), ``P`` an interrupt the run is waiting for (``key``, ``payload``; FR-HITL-01),
``F`` a flag: the run is not exactly resumable (``flag``, ``detail``).  A resume continues the journal of the run it resumes (the file is renamed
to the new run's id), so one journal always holds the whole run.  Values are written with :mod:`motif_ai.runtime.codec`.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import zlib
from typing import Any, Dict, List, Optional

log = logging.getLogger("motif_ai.runtime")

VERSION = 1
FSYNC = ("never", "op")


def journal_path(db_path: str, run_id: str) -> str:
    return os.path.join(os.path.dirname(db_path), f"{run_id}.journal")


def _line(record: Dict[str, Any]) -> bytes:
    body = json.dumps(record, separators=(",", ":"), default=str)
    return f"{zlib.crc32(body.encode('utf-8')):08x} {body}\n".encode("utf-8")


class RunJournal:
    """The writer.  Never raises into the application: a journal that cannot be written is
    closed, the run goes on without being resumable, and ``failed`` says so."""

    def __init__(self, path: str, run_id: str, fsync: str = "never",
                 header: Optional[Dict[str, Any]] = None) -> None:
        if fsync not in FSYNC:
            raise ValueError(f"runs.fsync must be one of {FSYNC}")
        self.path, self.run_id, self.fsync = path, run_id, fsync
        self.failed: Optional[str] = None
        self._lock = threading.Lock()
        self._fd: Optional[int] = None
        try:
            self._fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        except OSError as exc:
            self._fail(f"cannot open {path}: {exc}")
            return
        self.write({"t": "H", "v": VERSION, "nd": 1, "run": run_id, **(header or {})})

    def _fail(self, why: str) -> None:
        if self.failed is None:
            self.failed = why
            log.warning("run journal stopped (%s): this run cannot be resumed", why)

    def write(self, record: Dict[str, Any]) -> None:
        if self._fd is None:
            return
        data = _line(record)
        with self._lock:
            if self._fd is None:
                return
            try:
                os.write(self._fd, data)
                if self.fsync == "op":
                    os.fsync(self._fd)
            except OSError as exc:
                self._fail(f"write failed: {exc}")
                self._close_fd()

    def issue(self, op: str, seq: int, kind: str, workflow: str, node: str, value: Any,
              nested: Optional[str]) -> None:
        self.write({"t": "I", "op": op, "seq": seq, "kind": kind, "wf": workflow, "node": node,
                    "in": value, "nested": nested})

    def outcome(self, op: str, state: str, out: Any = None, err: Any = None) -> None:
        record: Dict[str, Any] = {"t": "O", "op": op, "state": state}
        if err is not None:
            record["err"] = err
        else:
            record["out"] = out
        self.write(record)

    def _close_fd(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def close(self, status: Optional[str] = None) -> None:
        if status is not None:
            self.write({"t": "E", "status": status})
        with self._lock:
            self._close_fd()

    def remove(self) -> None:
        self.close()
        try:
            os.unlink(self.path)
        except OSError:
            pass


class JournalOps:
    """What a journal holds, read back: ``ops`` in issue order (each ``{"issue", "outcome"}``),
    the header, and how it ended."""

    def __init__(self) -> None:
        self.header: Dict[str, Any] = {}
        self.ops: List[Dict[str, Any]] = []
        self.ended: Optional[str] = None
        self.nondet: List[Dict[str, Any]] = []      # N records, in order, as the answers of a resume
        self.gates: Dict[str, bool] = {}
        self.flags: Dict[str, Any] = {}
        self.pending: Dict[str, Any] = {}           # P records: interrupts raised, by key
        self.torn = 0                    # lines dropped: a damaged line, or a torn last one
        self.damaged = False             # a damaged line that was not the last


def read_journal(path: str) -> JournalOps:
    """Read a journal.  A line that fails its checksum is dropped; if it was not the last line the
    journal is ``damaged`` and a resume refuses it (a hole in the middle is not a torn tail)."""
    out = JournalOps()
    by_op: Dict[str, Dict[str, Any]] = {}
    superseded: Dict[str, Optional[str]] = {}
    try:
        with open(path, "rb") as handle:
            raw = handle.read().split(b"\n")
    except OSError as exc:
        raise FileNotFoundError(f"cannot read the journal {path}: {exc}") from None
    if raw and raw[-1] == b"":
        raw.pop()
    for index, line in enumerate(raw):
        record = None
        try:
            crc, _, body = line.partition(b" ")
            if int(crc, 16) == zlib.crc32(body):
                record = json.loads(body)
        except (ValueError, TypeError):
            record = None
        if not isinstance(record, dict):
            out.torn += 1
            if index != len(raw) - 1:
                out.damaged = True
            continue
        kind = record.get("t")
        if kind == "H":
            out.header = record
        elif kind == "I":
            entry = {"issue": record, "outcome": None}
            by_op[record["op"]] = entry
            out.ops.append(entry)
        elif kind == "O" and record.get("op") in by_op:
            by_op[record["op"]]["outcome"] = record
        elif kind == "X":
            superseded[record.get("op")] = record.get("by")
        elif kind == "E":
            out.ended = record.get("status")
        elif kind == "N":
            out.nondet.append({"k": record.get("k"), "s": record.get("s"), "v": record.get("v"),
                               "o": record.get("o")})
        elif kind == "P":
            out.pending[str(record.get("key"))] = record.get("payload")
        elif kind == "G":
            out.gates[str(record.get("name"))] = bool(record.get("v"))
        elif kind == "F":
            out.flags[str(record.get("flag"))] = record.get("detail")
    out.ops = [e for e in out.ops if e["issue"]["op"] not in superseded]
    for entry in out.ops:                          # work made inside a call that was run again
        nested, hops = entry["issue"].get("nested"), 0
        while nested in superseded and hops < 100:
            nested, hops = superseded[nested], hops + 1
        entry["issue"]["nested"] = nested
    out.ops.sort(key=lambda e: e["issue"].get("seq", 0))
    return out


def unanswered(data: "JournalOps") -> Dict[str, Any]:
    """The interrupts a run is waiting for: raised (``P``) and with no finished
    ``interrupt:<key>`` op in the journal."""
    answered = {e["issue"].get("node") for e in data.ops if e["outcome"] is not None}
    return {k: v for k, v in data.pending.items() if f"interrupt:{k}" not in answered}


def rebuild_rows(store, run_id: str, path: str) -> int:
    """For a run that died (``crashed``): put the ops its journal knows into the run store, which
    the buffered writer never got to.  Rows that exist are left; their state is corrected from the
    journal.  Returns how many rows were added."""
    try:
        data = read_journal(path)
    except FileNotFoundError:
        return 0
    have = {r["op_id"]: r for r in store._query("SELECT op_id, state FROM ops WHERE run_id=?",
                                                (run_id,))}
    added = 0
    for entry in data.ops:
        issue, outcome = entry["issue"], entry["outcome"]
        state = (outcome or {}).get("state") if outcome else "outcome_unknown"
        service = issue["kind"].startswith("service")
        row = have.get(issue["op"])
        if row is None:
            store._guard("rebuild op", lambda: store._conn.execute(
                "INSERT OR IGNORE INTO ops(run_id, op_id, seq, kind, workflow_id, agent_id, "
                "node_id, state, attempt, after_failure) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (run_id, issue["op"], issue["seq"], "service" if service else issue["kind"],
                 issue["wf"], None if service else issue["node"], issue["node"], state, 1, 0)))
            added += 1
        elif row["state"] in ("running", "starting"):
            store._guard("rebuild op", lambda: store._conn.execute(
                "UPDATE ops SET state=? WHERE run_id=? AND op_id=?",
                (state, run_id, issue["op"])))
    return added
