"""Per-application run store (spec section 13.2): SQLite via APSW, WAL, owner-only.

M1 creates every table of the specification but only writes ``runs``.  Run start and finish are
direct writes; bulk records (later milestones) go through a bounded queue and one writer thread
and are dropped and counted on overflow, so a turn is never blocked (FR-OBS-03).  Write methods
are best effort: a store failure is logged once and never fails the application.  Read methods
raise.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import re
import shutil
import socket
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import apsw

from motif_ai.core import foreground
from motif_ai.core.datadir import data_dir
from motif_ai.runtime import media_store, procinfo

log = logging.getLogger("motif_ai.runtime.runstore")

# "inprogress" is the status while the application executes; "running" is accepted for rows
# written by earlier versions.
ACTIVE = ("starting", "inprogress", "running", "draining")
_ACTIVE_SQL = ",".join("?" * len(ACTIVE))
QUEUE_SIZE = 10_000
_BUSY_TIMEOUT_MS = 5000

_DDL = """
CREATE TABLE IF NOT EXISTS runs(
  run_id TEXT PRIMARY KEY, application_id TEXT NOT NULL, started REAL NOT NULL, ended REAL,
  status TEXT NOT NULL, argv_redacted TEXT, code_hash TEXT, config_json TEXT, host_json TEXT,
  parent_run_id TEXT, branch_id TEXT, exit_code INTEGER, dropped INTEGER NOT NULL DEFAULT 0,
  error_json TEXT, trace_id TEXT, kind TEXT, code_ref TEXT, code_snapshot TEXT);
CREATE TABLE IF NOT EXISTS ops(
  run_id TEXT NOT NULL, op_id TEXT NOT NULL, seq INTEGER, kind TEXT, workflow_id TEXT,
  agent_id TEXT, node_id TEXT, state TEXT, issued REAL, started REAL, ended REAL,
  permits_waited_json TEXT, worker TEXT, attempt INTEGER, after_failure INTEGER, error_json TEXT,
  state_json TEXT, cpu_time_s REAL, cpu_basis TEXT,
  PRIMARY KEY(run_id, op_id));
CREATE TABLE IF NOT EXISTS run_blobs(
  run_id TEXT NOT NULL, sha256 TEXT NOT NULL, PRIMARY KEY(run_id, sha256));
CREATE TABLE IF NOT EXISTS op_parents(
  run_id TEXT NOT NULL, op_id TEXT NOT NULL, parent_id TEXT NOT NULL, kind TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS turn_provenance(
  run_id TEXT NOT NULL, op_id TEXT NOT NULL, workflow_id TEXT, agent_id TEXT,
  conversation_id TEXT, turn INTEGER, store_path TEXT, call_id TEXT, system_prompt TEXT,
  context_json TEXT, shown_json TEXT, retrieval_json TEXT, model_json TEXT, usage_json TEXT,
  phases_json TEXT, reply_text TEXT, written_json TEXT, PRIMARY KEY(run_id, op_id));
CREATE TABLE IF NOT EXISTS run_messages(
  run_id TEXT NOT NULL, sha256 TEXT NOT NULL, body TEXT, PRIMARY KEY(run_id, sha256));
CREATE TABLE IF NOT EXISTS op_annotations(
  run_id TEXT NOT NULL, op_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT,
  PRIMARY KEY(run_id, op_id, key));
CREATE TABLE IF NOT EXISTS feedback(
  run_id TEXT NOT NULL, fid TEXT NOT NULL, op_id TEXT NOT NULL, key TEXT NOT NULL, score REAL,
  comment TEXT, ts REAL, source TEXT, PRIMARY KEY(run_id, fid));
CREATE INDEX IF NOT EXISTS feedback_by_op ON feedback(run_id, op_id);
CREATE TABLE IF NOT EXISTS eval_cases(
  run_id TEXT NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL, mode TEXT, case_run_id TEXT,
  duration_s REAL, details_json TEXT, PRIMARY KEY(run_id, name));
CREATE TABLE IF NOT EXISTS service_io(
  run_id TEXT NOT NULL, op_id TEXT NOT NULL, workflow_id TEXT, node_id TEXT, inputs TEXT,
  outputs TEXT, codec TEXT, PRIMARY KEY(run_id, op_id));
CREATE TABLE IF NOT EXISTS events(
  run_id TEXT NOT NULL, seq INTEGER NOT NULL, op_id TEXT, workflow_id TEXT, agent_id TEXT,
  node_id TEXT, kind TEXT, data TEXT, PRIMARY KEY(run_id, seq));
CREATE INDEX IF NOT EXISTS runs_by_started ON runs(started);
CREATE INDEX IF NOT EXISTS ops_by_agent ON ops(run_id, workflow_id, agent_id);
CREATE TABLE IF NOT EXISTS deployments(
  deploy_id TEXT PRIMARY KEY, created_at REAL NOT NULL, ref TEXT, commit_id TEXT NOT NULL, run_id TEXT NOT NULL,
  target TEXT NOT NULL, workflow TEXT, image TEXT, image_digest TEXT, base_image TEXT, plan_json TEXT,
  status TEXT NOT NULL, note TEXT, sbom_sha256 TEXT, sbom_json TEXT, signed INTEGER NOT NULL DEFAULT 0, signature_ref TEXT);
CREATE INDEX IF NOT EXISTS ops_by_node ON ops(run_id, workflow_id, node_id);
CREATE INDEX IF NOT EXISTS prov_by_agent ON turn_provenance(run_id, workflow_id, agent_id);
CREATE INDEX IF NOT EXISTS sio_by_node ON service_io(run_id, workflow_id, node_id);
CREATE INDEX IF NOT EXISTS events_by_agent ON events(run_id, workflow_id, agent_id);
CREATE INDEX IF NOT EXISTS events_by_node ON events(run_id, workflow_id, node_id);
CREATE INDEX IF NOT EXISTS op_parents_by_op ON op_parents(run_id, op_id);
"""
_RUN_TABLES = ("ops", "op_parents", "turn_provenance", "service_io", "events", "run_blobs",
               "run_messages", "op_annotations", "feedback", "eval_cases")
SCHEMA_VERSION = 10
DEFER_S = 0.25             # the writer lets turns finish their CPU phase, for this long at most
SLICE_JOBS = 16            # jobs built between two looks at whether a turn is in its CPU phase
SHED_AT = 0.8              # payload is shed (text left out, ids kept) above this share of the queue
BLOB_LIMIT = 64 * 1024     # a value over this many bytes is stored as a blob file (spec 13.2)
BLOB_GRACE_S = 600.0       # an unreferenced blob younger than this may belong to a run being written
WRITE_ATTEMPTS = 2
DISABLE_AFTER = 5          # consecutive failed batches before the store stops recording
BLOB_PREFIX = "blob:sha256:"
MEDIA_PREFIX = "media:sha256:"     # the bytes of a picture, a sound...: a file named by its hash, kept with the run
_OPS_ADDED_COLUMNS = {"state_json": "TEXT", "cpu_time_s": "REAL", "cpu_basis": "TEXT"}
_PROVENANCE_ADDED_COLUMNS = {"reply_text": "TEXT", "written_json": "TEXT"}
_DEPLOYMENTS_ADDED_COLUMNS = {"sbom_sha256": "TEXT", "sbom_json": "TEXT", "signed": "INTEGER NOT NULL DEFAULT 0",
                              "signature_ref": "TEXT"}
_JOB = "\0job"
_RUNS_ADDED_COLUMNS = {"exit_code": "INTEGER", "dropped": "INTEGER NOT NULL DEFAULT 0",
                       "error_json": "TEXT", "trace_id": "TEXT", "kind": "TEXT",
                       "code_ref": "TEXT", "code_snapshot": "TEXT"}


class RunNotFound(LookupError):
    pass


class AmbiguousRun(LookupError):
    pass


def runs_dir() -> str:
    return os.path.join(data_dir(), "runs")


def db_path_for(application_id: str) -> str:
    digest = hashlib.sha256(application_id.encode("utf-8")).hexdigest()[:16]
    return os.path.join(runs_dir(), f"{digest}.db")


def iter_db_paths() -> List[str]:
    try:
        return sorted(os.path.join(runs_dir(), n) for n in os.listdir(runs_dir())
                      if n.endswith(".db"))
    except OSError:
        return []


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class RunStore:
    """One application's run store.  ``create=False`` opens an existing file for reading;
    ``best_effort=True`` turns an open failure into a disabled store (``available`` False)."""

    def __init__(self, path: str, *, create: bool = True, best_effort: bool = False):
        self.path = path
        self.available = False
        self._flushing = 0      # callers waiting in flush(): the writer does not defer to turns
        self.dropped = 0        # records lost: queue full, store failing, or a job that raised
        self.degraded = 0       # records written without their text because the queue was filling
        self.failed_jobs = 0
        self._warned_media = False
        self.media_store: Optional[str] = None   # the registered store that keeps media bytes (None: files)
        self._lock = threading.RLock()
        self._queue: "queue.Queue[Optional[Tuple[str, Dict[str, Any]]]]" = \
            queue.Queue(maxsize=QUEUE_SIZE)
        self._writer: Optional[threading.Thread] = None
        self._columns: Dict[str, List[str]] = {}
        self._warned = False
        try:
            self._conn = self._open(create)
            self.available = True
        except (OSError, apsw.Error) as exc:
            if not best_effort:
                raise
            self._conn = None  # type: ignore[assignment]
            self._warn(f"run store unavailable ({exc}); this run will not be recorded")

    # -- opening -----------------------------------------------------------------------------
    def _open(self, create: bool) -> "apsw.Connection":
        if create:
            folder = os.path.dirname(self.path)
            os.makedirs(folder, mode=0o700, exist_ok=True)
            try:
                os.chmod(folder, 0o700)
            except OSError:
                pass
            # Create the file owner-only before SQLite does; WAL files inherit its mode.
            os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
            flags = apsw.SQLITE_OPEN_READWRITE | apsw.SQLITE_OPEN_CREATE
        else:
            flags = apsw.SQLITE_OPEN_READWRITE
        conn = apsw.Connection(self.path, flags=flags)
        conn.set_busy_timeout(_BUSY_TIMEOUT_MS)
        if create:
            conn.execute("PRAGMA journal_mode=WAL")
            with conn:
                for statement in _split(_DDL):
                    conn.execute(statement)
                have = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
                for column, kind in _RUNS_ADDED_COLUMNS.items():     # older stores
                    if column not in have:
                        conn.execute(f"ALTER TABLE runs ADD COLUMN {column} {kind}")
                have_ops = {row[1] for row in conn.execute("PRAGMA table_info(ops)")}
                for column, kind in _OPS_ADDED_COLUMNS.items():
                    if column not in have_ops:
                        conn.execute(f"ALTER TABLE ops ADD COLUMN {column} {kind}")
                have_prov = {row[1] for row in conn.execute("PRAGMA table_info(turn_provenance)")}
                for column, kind in _PROVENANCE_ADDED_COLUMNS.items():
                    if column not in have_prov:
                        conn.execute(f"ALTER TABLE turn_provenance ADD COLUMN {column} {kind}")
                have_dep = {row[1] for row in conn.execute("PRAGMA table_info(deployments)")}
                for column, kind in _DEPLOYMENTS_ADDED_COLUMNS.items():
                    if have_dep and column not in have_dep:                  # a schema 9 table
                        conn.execute(f"ALTER TABLE deployments ADD COLUMN {column} {kind}")
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        return conn

    def _warn(self, message: str) -> None:
        if not self._warned:
            self._warned = True
            log.warning("%s", message)

    def _guard(self, action: str, fn, *args):
        """Run a write; on failure log once, disable the store, never raise."""
        if not self.available:
            return None
        try:
            with self._lock:
                return fn(*args)
        except (OSError, apsw.Error) as exc:
            self.available = False
            self._warn(f"run store write failed during {action} ({exc}); recording stopped")
            return None

    # -- writes ------------------------------------------------------------------------------
    def begin_run(self, *, run_id: str, application_id: str, argv: Sequence[str],
                  code_hash: Optional[str], config: Dict[str, Any], host: Dict[str, Any],
                  parent_run_id: Optional[str] = None, branch_id: Optional[str] = None,
                  trace_id: Optional[str] = None, kind: Optional[str] = None,
                  code_ref: Optional[Dict[str, Any]] = None) -> None:
        host = dict(host, pid=os.getpid(), hostname=socket.gethostname(),
                    pid_start=procinfo.token(os.getpid()))

        def go():
            self._conn.execute(
                "INSERT INTO runs(run_id, application_id, started, status, argv_redacted,"
                " code_hash, config_json, host_json, parent_run_id, branch_id, trace_id, kind, code_ref)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, application_id, time.time(), "starting", json.dumps(list(argv)),
                 code_hash, json.dumps(config), json.dumps(host), parent_run_id, branch_id,
                 trace_id, kind, json.dumps(code_ref) if code_ref else None))
        self._guard("begin_run", go)

    def set_code_snapshot(self, run_id: str, text: str) -> None:
        """Keep the (redacted) diff of the working tree the run started from, as a blob of the run."""
        def go():
            ref = self.put_run_blob(run_id, text)
            self._conn.execute("UPDATE runs SET code_snapshot=? WHERE run_id=?", (ref, run_id))
        self._guard("code snapshot", go)

    def set_status(self, run_id: str, status: str) -> None:
        self._guard("set_status", lambda: self._conn.execute(
            "UPDATE runs SET status=? WHERE run_id=?", (status, run_id)))

    def set_branch(self, run_id: str, branch_id: str) -> None:
        """Mark a run as a branch of the run it was started from (``parent_run_id``)."""
        self._guard("set_branch", lambda: self._conn.execute(
            "UPDATE runs SET branch_id=? WHERE run_id=?", (branch_id, run_id)))

    def finish_run(self, run_id: str, status: str, exit_code: Optional[int],
                   error: Optional[Dict[str, Any]] = None) -> None:
        """``error`` is ``{"type", "message", "traceback"}`` of an uncaught exception."""
        self.flush(timeout=2.0)
        self._guard("finish_run", lambda: self._conn.execute(
            "UPDATE runs SET status=?, ended=?, exit_code=?, dropped=?, error_json=?"
            " WHERE run_id=?",
            (status, time.time(), exit_code, self.dropped,
             json.dumps(error) if error else None, run_id)))

    def mark_crashed(self) -> List[str]:
        """FR-FT-02: a run with no terminal record whose process is gone is ``crashed``.
        Only runs of this host are judged; a run's ``ended`` stays empty (end is unknown)."""
        marked: List[str] = []

        def go():
            rows = self._conn.execute(
                f"SELECT run_id, host_json FROM runs WHERE ended IS NULL AND status IN ({_ACTIVE_SQL})",
                ACTIVE).fetchall()
            for run_id, host_json in rows:
                try:
                    host = json.loads(host_json or "{}")
                except ValueError:
                    continue
                pid = host.get("pid")
                if (host.get("hostname") == socket.gethostname() and isinstance(pid, int)
                        and procinfo.same_process(pid, host.get("pid_start")) is False):
                    self._conn.execute("UPDATE runs SET status='crashed', error_json=? "
                                       "WHERE run_id=?", (self._native_crash(run_id), run_id))
                    marked.append(run_id)
        self._guard("mark_crashed", go)
        return marked

    def journal_path(self, run_id: str) -> str:
        """Where the run journal of ``run_id`` is (it may not exist)."""
        return os.path.join(os.path.dirname(self.path), f"{run_id}.journal")

    def answers_path(self, run_id: str) -> str:
        """The answer mailbox of ``run_id`` (a folder; it may not exist): see :mod:`motif_ai.runtime.answers`."""
        return os.path.join(os.path.dirname(self.path), f"{run_id}.answers")

    def fault_path(self, run_id: str) -> str:
        """Where the launcher's faulthandler writes a native crash dump for ``run_id``."""
        return os.path.join(os.path.dirname(self.path), f"{run_id}.fault")

    def _native_crash(self, run_id: str) -> Optional[str]:
        """The faulthandler dump of a crashed run as ``error_json`` (None if the process was
        killed without one), removing the dump file either way."""
        path = self.fault_path(run_id)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                text = handle.read().strip()
            os.unlink(path)
        except OSError:
            return None
        if not text:
            return None
        first = text.splitlines()[0]
        return json.dumps({"type": "NativeCrash", "message": first, "traceback": text})

    def add_feedback(self, run_id: str, op_id: str, key: str, score: Optional[float],
                     comment: Optional[str], source: str = "cli") -> str:
        """Write one piece of feedback on an op of a finished run (``motif-ai feedback``).  The table is made
        here when the store is older than schema 6, so an old store is migrated by its first feedback."""
        fid = f"{time.time_ns():x}{os.urandom(3).hex()}"

        def go():
            with self._conn:
                for statement in _split(_DDL):
                    if "feedback" in statement:
                        self._conn.execute(statement)
                self._conn.execute(
                    "INSERT INTO feedback(run_id, fid, op_id, key, score, comment, ts, source)"
                    " VALUES (?,?,?,?,?,?,?,?)", (run_id, fid, op_id, key, score, comment, time.time(), source))
        self._guard("feedback", go)
        return fid

    def op_load(self, run_id: str, limit: int = 200_000) -> List[Tuple[float, float, float]]:
        """``(started, ended, cpu_time_s)`` of the ops of a run that used CPU: what ``motif-ai deploy`` sizes a service from."""
        try:
            rows = self._conn.execute(
                "SELECT started, ended, cpu_time_s FROM ops WHERE run_id=? AND cpu_time_s > 0 AND started IS NOT NULL"
                " AND ended IS NOT NULL AND ended > started LIMIT ?", (run_id, limit)).fetchall()
        except apsw.Error:
            return []
        return [(float(a), float(b), float(c)) for a, b, c in rows]

    def add_deployment(self, record: Dict[str, Any]) -> str:
        """One deployment built from a promoted run (``motif-ai deploy build``).  The table is made here when the store
        is older than schema 9 (or lacks the columns of schema 10).  ``record`` holds ref, commit, run_id, target, workflow, image,
        image_digest, base_image, plan (a dict), status, note, sbom_sha256, sbom_json, signed and signature_ref; no secret ever."""
        deploy_id = f"{time.time_ns():x}{os.urandom(3).hex()}"

        def go():
            with self._conn:
                for statement in _split(_DDL):
                    if "deployments" in statement:
                        self._conn.execute(statement)
                have = {row[1] for row in self._conn.execute("PRAGMA table_info(deployments)")}
                for column, kind in _DEPLOYMENTS_ADDED_COLUMNS.items():       # a table made by schema 9
                    if column not in have:
                        self._conn.execute(f"ALTER TABLE deployments ADD COLUMN {column} {kind}")
                self._conn.execute(
                    "INSERT INTO deployments(deploy_id, created_at, ref, commit_id, run_id, target, workflow, image,"
                    " image_digest, base_image, plan_json, status, note, sbom_sha256, sbom_json, signed, signature_ref)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (deploy_id, time.time(), record.get("ref"), record["commit"], record["run_id"], record["target"],
                     record.get("workflow"), record.get("image"), record.get("image_digest"), record.get("base_image"),
                     json.dumps(record.get("plan") or {}, default=str), record["status"], record.get("note"),
                     record.get("sbom_sha256"), record.get("sbom_json"), 1 if record.get("signed") else 0,
                     record.get("signature_ref")))
        self._guard("deployment", go)
        return deploy_id

    def deployments(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Deployments, newest first; empty for a store without the table."""
        try:
            return self._query("SELECT * FROM deployments ORDER BY created_at DESC LIMIT ?", (limit,))
        except apsw.SQLError:
            return []

    def deployment(self, prefix: str) -> Optional[Dict[str, Any]]:
        """The one deployment whose id starts with ``prefix`` (hex digits); None when none or several do."""
        if not re.fullmatch(r"[0-9a-f]{1,32}", prefix or ""):
            return None
        try:
            rows = self._query("SELECT * FROM deployments WHERE deploy_id LIKE ? ORDER BY created_at DESC LIMIT 2",
                               (prefix + "%",))
        except apsw.SQLError:
            return None
        return rows[0] if len(rows) == 1 else None

    def add_eval_case(self, run_id: str, name: str, status: str, mode: Optional[str],
                      case_run_id: Optional[str], duration_s: float, details: Dict[str, Any]) -> None:
        """One case result of an eval run.  Created here when the store is older than schema 7."""
        def go():
            with self._conn:
                for statement in _split(_DDL):
                    if "eval_cases" in statement:
                        self._conn.execute(statement)
                self._conn.execute(
                    "INSERT OR REPLACE INTO eval_cases(run_id, name, status, mode, case_run_id, duration_s,"
                    " details_json) VALUES (?,?,?,?,?,?,?)",
                    (run_id, name, status, mode, case_run_id, duration_s, json.dumps(details, default=str)))
        self._guard("eval case", go)

    def eval_cases_of(self, run_id: str) -> List[Dict[str, Any]]:
        try:
            return self._query("SELECT * FROM eval_cases WHERE run_id=? ORDER BY rowid", (run_id,))
        except apsw.SQLError:
            return []

    def feedback_of(self, run_id: str, op_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """The feedback of a run (of one op with ``op_id``), oldest first; empty for a store without the table."""
        sql, params = "SELECT * FROM feedback WHERE run_id=?", [run_id]
        if op_id is not None:
            sql += " AND op_id=?"
            params.append(op_id)
        try:
            return self._query(sql + " ORDER BY ts, fid", params)
        except apsw.SQLError:
            return []

    def prune(self, keep: int) -> int:
        """Delete all but the newest ``keep`` finished runs (running ones are never pruned)."""
        removed = 0

        def go():
            nonlocal removed
            rows = self._conn.execute(
                f"SELECT run_id FROM runs WHERE status NOT IN ({_ACTIVE_SQL}) ORDER BY started DESC",
                ACTIVE).fetchall()
            try:                                   # a run a deployment was promoted from is the evidence for it
                promoted = {r[0] for r in self._conn.execute("SELECT run_id FROM deployments")}
            except apsw.SQLError:                  # a store older than schema 9
                promoted = set()
            doomed = [r[0] for r in rows[keep:] if r[0] not in promoted]
            external: List[str] = []
            with self._conn:
                for run_id in doomed:
                    external.extend(r[0] for r in self._conn.execute(
                        "SELECT sha256 FROM run_blobs WHERE run_id=? AND sha256 LIKE 'ext:%'", (run_id,)))
                    for table in _RUN_TABLES:
                        self._conn.execute(f"DELETE FROM {table} WHERE run_id=?", (run_id,))
                    self._conn.execute("DELETE FROM runs WHERE run_id=?", (run_id,))
                    for path in (self.fault_path(run_id), self.journal_path(run_id)):
                        try:
                            os.unlink(path)
                        except OSError:
                            pass
                    shutil.rmtree(self.answers_path(run_id), ignore_errors=True)
                still = {r[0] for r in self._conn.execute(
                    "SELECT DISTINCT sha256 FROM run_blobs WHERE sha256 LIKE 'ext:%'")}
            removed = len(doomed)
            self._delete_external([ref for ref in dict.fromkeys(external) if ref not in still])
        self._guard("prune", go)
        self._guard("blob cleanup", self._collect_blobs)
        return removed

    def _delete_external(self, refs: List[str]) -> None:
        """Tell external media stores which references no run uses any more (best effort, after the commit)."""
        by_store: Dict[str, List[str]] = {}
        for ref in refs:
            parts = media_store.split_ref(ref)
            if parts is not None:
                by_store.setdefault(parts[0], []).append(parts[1])
        for name, inner in by_store.items():
            store = media_store.get_media_store(name)
            if store is None:
                log.warning("media store %r is not registered: %d media reference(s) left in it", name, len(inner))
                continue
            try:
                store.delete(inner)
            except Exception as exc:
                log.warning("media store %r could not delete %d reference(s) (%s)", name, len(inner),
                            type(exc).__name__)

    # -- queued records ----------------------------------------------------------------------
    def _start_writer(self) -> None:
        if self._writer is None:
            with self._lock:
                if self._writer is None:
                    self._writer = threading.Thread(target=self._drain, daemon=True,
                                                    name="motif-runstore-writer")
                    self._writer.start()

    def enqueue(self, table: str, row: Dict[str, Any]) -> bool:
        """Queue a record; never blocks.  Returns False (and counts) when dropped."""
        if not self.available or table not in _RUN_TABLES:
            return False
        try:
            self._queue.put_nowait((table, row))
        except queue.Full:
            self.dropped += 1
            return False
        self._start_writer()
        return True

    def under_pressure(self) -> bool:
        """The queue is filling up: callers should leave bulky text out of what they queue."""
        return self._queue.qsize() >= SHED_AT * self._queue.maxsize

    def enqueue_job(self, job) -> bool:
        """Queue work for the writer thread: ``job()`` returns the records to write, each
        ``(table, row)`` or ``("sql", statement, parameters)``.  Run there, off the caller's
        thread, so serialising, redacting and writing blobs cost a turn nothing.  Never blocks;
        False (counted) when the store is down or the queue is full."""
        if not self.available:
            self.dropped += 1
            return False
        try:
            self._queue.put_nowait((_JOB, job))
        except queue.Full:
            self.dropped += 1
            return False
        self._start_writer()
        return True

    def _table_columns(self, table: str) -> List[str]:
        if table not in self._columns:
            self._columns[table] = [r[1] for r in
                                    self._conn.execute(f"PRAGMA table_info({table})")]
        return self._columns[table]

    def _resolve(self, batch) -> List[Tuple[str, Sequence[Any]]]:
        """The statements of a batch.  A job that raises is counted and skipped; nothing it
        raises reaches the application."""
        statements: List[Tuple[str, Sequence[Any]]] = []
        for entry in batch:
            if entry is None:
                continue
            if entry[0] == _JOB:
                try:
                    produced = entry[1]() or ()
                except Exception as exc:                # noqa: BLE001
                    self.failed_jobs += 1
                    self.dropped += 1
                    self._warn(f"a provenance record could not be built "
                               f"({type(exc).__name__}: {exc}); it was dropped")
                    continue
            else:
                produced = (entry,)
            for item in produced:
                try:
                    if item[0] == "sql":
                        statements.append((item[1], item[2]))
                        continue
                    table, row = item
                    cols = [c for c in row if c in self._table_columns(table)]
                    statements.append((
                        f"INSERT OR REPLACE INTO {table}({','.join(cols)}) "
                        f"VALUES ({','.join('?' * len(cols))})", [row[c] for c in cols]))
                except Exception as exc:                # noqa: BLE001
                    self.dropped += 1
                    self._warn(f"a record could not be written ({type(exc).__name__}: {exc})")
        return statements

    def _write(self, statements) -> bool:
        for attempt in range(WRITE_ATTEMPTS):
            try:
                with self._lock:
                    with self._conn:
                        for sql, params in statements:
                            self._conn.execute(sql, params)
                return True
            except (OSError, apsw.Error) as exc:
                last = exc
                time.sleep(0.05 * (attempt + 1))
        self._warn(f"run store write failed ({last}); the batch was dropped")
        return False

    def _resolve_politely(self, batch) -> List[Tuple[str, Sequence[Any]]]:
        """:meth:`_resolve`, in slices, each after a moment when no turn is in its CPU phase.
        Building the records is Python work that would compete with a turn for the interpreter
        lock; the model call of a turn is the time it can run without that.  Never longer than
        ``DEFER_S`` for a batch, never when someone waits for a flush, never at the end."""
        deadline = time.monotonic() + DEFER_S
        statements: List[Tuple[str, Sequence[Any]]] = []
        for start in range(0, len(batch), SLICE_JOBS):
            if not self._flushing and not any(b is None for b in batch):
                foreground.wait_until_idle(deadline)
            statements.extend(self._resolve(batch[start:start + SLICE_JOBS]))
        return statements

    def _drain(self) -> None:
        failures = 0
        while True:
            item = self._queue.get()
            batch = [item]
            while len(batch) < 500:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            stop = any(b is None for b in batch)
            try:
                statements = self._resolve_politely(batch)
                if statements and self.available:
                    if self._write(statements):
                        failures = 0
                    else:
                        failures += 1
                        self.dropped += sum(1 for b in batch if b is not None)
                        if failures >= DISABLE_AFTER:
                            self.available = False
                            self._warn("run store failed repeatedly; recording stopped")
            except Exception as exc:                     # noqa: BLE001 - the writer must not die
                self.dropped += sum(1 for b in batch if b is not None)
                self._warn(f"run store writer error ({type(exc).__name__}: {exc})")
            finally:
                for _ in batch:
                    self._queue.task_done()
            if stop:
                return

    # -- blobs: values over BLOB_LIMIT are files, named by their hash -------------------------
    @property
    def blob_dir(self) -> str:
        return (self.path[:-3] if self.path.endswith(".db") else self.path) + ".blobs"

    def put_blob(self, text: str) -> str:
        """Store ``text`` as a blob file (once, whatever its users) and return its reference."""
        data = text.encode("utf-8", "replace")
        digest = hashlib.sha256(data).hexdigest()
        dest = os.path.join(self.blob_dir, digest)
        if not os.path.exists(dest):
            os.makedirs(self.blob_dir, mode=0o700, exist_ok=True)
            tmp = f"{dest}.{os.getpid()}.{threading.get_ident()}.tmp"
            fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                os.replace(tmp, dest)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        return BLOB_PREFIX + digest

    def put_run_blob(self, run_id: str, text: str) -> str:
        """A blob that belongs to a run (so that it is kept while the run is, and removed with it)."""
        ref = self.put_blob(text)
        digest = ref[len(BLOB_PREFIX):]
        self._guard("run blob", lambda: self._conn.execute(
            "INSERT OR IGNORE INTO run_blobs(run_id, sha256) VALUES (?,?)", (run_id, digest)))
        return ref

    def use_media_store(self, name: Optional[str], check: bool = True) -> None:
        """Keep the bytes of media in the registered store ``name`` (``None`` or ``files``: files beside this
        store).  ``check`` raises ``ValueError`` for a name nobody registered; the launcher does not check,
        because the application registers its store when its script is imported, after the run began (a store
        still missing at the first part costs that part's bytes, with a log line)."""
        if name in (None, "", "files"):
            self.media_store = None
            return
        if check and media_store.get_media_store(name) is None:
            known = ", ".join(["files"] + media_store.known())
            raise ValueError(f"no media store named {name!r} is registered (known: {known})")
        self.media_store = name

    @staticmethod
    def blob_key(ref: str) -> str:
        """What ``run_blobs`` holds for a media reference: the hash of a file, the whole reference of an
        external one."""
        return ref if ref.startswith(media_store.EXT_PREFIX) else ref.rsplit(":", 1)[1]

    def put_media(self, data: bytes, *, run_id: str = "", kind: str = "", mime: str = "") -> str:
        """Keep media bytes; returns the reference.  A file named by the hash of the bytes (once, whatever its
        users): ``media:sha256:<hash>``; or, with an external store, ``ext:<store>:<reference>``.  The caller
        records that the run uses it (``run_blobs``).  Raises ``OSError`` when the bytes cannot be kept."""
        if self.media_store is not None:
            return self._put_external(self.media_store, data, run_id, kind, mime)
        digest = hashlib.sha256(data).hexdigest()
        dest = os.path.join(self.blob_dir, digest)
        if not os.path.exists(dest):
            os.makedirs(self.blob_dir, mode=0o700, exist_ok=True)
            tmp = f"{dest}.{os.getpid()}.{threading.get_ident()}.tmp"
            fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                os.replace(tmp, dest)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        return MEDIA_PREFIX + digest

    def _put_external(self, name: str, data: bytes, run_id: str, kind: str, mime: str) -> str:
        store = media_store.get_media_store(name)
        if store is None:
            if not self._warned_media:
                self._warned_media = True
                log.error("runs.media_store is %r but no media store of that name is registered "
                          "(register_media_store): media bytes are not kept", name)
            raise OSError(f"media store {name!r} is not registered")
        try:
            ref = store.put(data, run_id=run_id, kind=kind, mime=mime)
        except Exception as exc:             # a store's failure costs the part's bytes, never the turn
            raise OSError(f"media store {name!r} failed to keep the bytes ({type(exc).__name__})") from None
        if not isinstance(ref, str) or not ref or len(ref) > media_store.MAX_REF or not ref.isprintable():
            raise OSError(f"media store {name!r} returned a bad reference")
        return f"{media_store.EXT_PREFIX}{name}:{ref}"

    def read_media(self, ref: str, sha256: Optional[str] = None) -> bytes:
        """The bytes a media reference stands for.  Raises ``OSError`` for bytes that are gone or whose
        content is not what their name (a file's) or ``sha256`` (an external store's: required) says."""
        parts = media_store.split_ref(ref)
        if parts is not None:
            name, inner = parts
            store = media_store.get_media_store(name)
            if store is None:
                raise OSError(f"media store {name!r} is not registered")
            if not (isinstance(sha256, str) and re.fullmatch(r"[0-9a-f]{64}", sha256)):
                raise OSError("media kept in an external store can only be read with the hash it was recorded with")
            try:
                data = store.get(inner)
            except Exception as exc:
                raise OSError(f"media store {name!r} failed to give the bytes ({type(exc).__name__})") from None
            if not isinstance(data, (bytes, bytearray)) or hashlib.sha256(data).hexdigest() != sha256:
                raise OSError(f"media store {name!r} gave bytes that do not match their hash")
            return bytes(data)
        digest = ref[len(MEDIA_PREFIX):] if isinstance(ref, str) and ref.startswith(MEDIA_PREFIX) else ""
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise OSError(f"bad media reference {ref!r}")
        with open(os.path.join(self.blob_dir, digest), "rb") as handle:
            data = handle.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise OSError("a stored media file does not match its hash")
        return data

    def read_blob(self, ref: str) -> str:
        """The text a blob reference stands for; a value that is not a reference is returned
        as it is.  Raises ``OSError`` for a blob that is gone."""
        if not isinstance(ref, str) or not ref.startswith(BLOB_PREFIX):
            return ref
        digest = ref[len(BLOB_PREFIX):]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise OSError(f"bad blob reference {ref!r}")
        with open(os.path.join(self.blob_dir, digest), "rb") as handle:
            return handle.read().decode("utf-8", "replace")

    def _collect_blobs(self) -> None:
        """Delete blob files no run refers to.  A young file is kept: its run may not have
        committed the reference yet."""
        try:
            names = os.listdir(self.blob_dir)
        except OSError:
            return
        used = {row[0] for row in self._conn.execute("SELECT DISTINCT sha256 FROM run_blobs")}
        now = time.time()
        for name in names:
            if name in used:
                continue
            path = os.path.join(self.blob_dir, name)
            try:
                if now - os.path.getmtime(path) > BLOB_GRACE_S:
                    os.unlink(path)
            except OSError:
                pass

    def set_run_note(self, run_id: str, key: str, value: Any) -> None:
        """Merge ``{key: value}`` into the run's ``config_json`` (what the run recorded about
        itself: redactor, capture mode, drops)."""
        def go():
            row = self._conn.execute("SELECT config_json FROM runs WHERE run_id=?",
                                     (run_id,)).fetchone()
            if row is None:
                return
            try:
                config = json.loads(row[0] or "{}")
            except ValueError:
                config = {}
            config[key] = value
            self._conn.execute("UPDATE runs SET config_json=? WHERE run_id=?",
                               (json.dumps(config), run_id))
        self._guard("set_run_note", go)

    def flush(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        self._flushing += 1                               # the writer stops being polite
        try:
            while self._queue.unfinished_tasks and time.monotonic() < deadline:
                time.sleep(0.005)
            return not self._queue.unfinished_tasks
        finally:
            self._flushing -= 1

    def close(self) -> None:
        if self._writer is not None:
            self.flush(2.0)
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._writer.join(timeout=2.0)
        if self._conn is not None:
            try:
                self._conn.close()
            except apsw.Error:
                pass
            self._conn = None  # type: ignore[assignment]
        self.available = False

    # -- reads (raise on failure) ------------------------------------------------------------
    def _query(self, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(sql, params)
            try:                                  # only available while rows are pending
                names = [d[0] for d in cur.description]
            except apsw.ExecutionCompleteError:   # no rows at all
                names = []
            rows = cur.fetchall()
        return [dict(zip(names, row)) for row in rows]

    def iter_query(self, sql: str, params: Sequence[Any] = ()) -> Iterator[Dict[str, Any]]:
        """Rows one at a time, so a large run is read in constant memory.  For the read-only
        commands: the store's lock is held while the generator is open (it is re-entrant, so the
        loop may run other reads), and the generator must be exhausted or closed."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(sql, params)
            names: Optional[List[str]] = None
            for row in cur:
                if names is None:
                    names = [d[0] for d in cur.getdescription()]
                yield dict(zip(names, row))

    def list_runs(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM runs ORDER BY started DESC"
        return self._query(sql + (f" LIMIT {int(limit)}" if limit else ""))

    def find_runs(self, prefix: str) -> List[Dict[str, Any]]:
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return self._query("SELECT * FROM runs WHERE run_id LIKE ? ESCAPE '\\'",
                           (escaped + "%",))

    def ops_summary(self, run_id: str, workflow: Optional[str] = None,
                    agent: Optional[str] = None, node: Optional[str] = None
                    ) -> List[Dict[str, Any]]:
        """Per workflow and agent/service node: ops, failures, total latency in seconds."""
        where, params = ["run_id=?"], [run_id]
        for column, value in (("workflow_id", workflow), ("agent_id", agent),
                              ("node_id", node)):
            if value is not None:
                where.append(f"{column}=?")
                params.append(value)
        return self._query(
            "SELECT workflow_id, agent_id, node_id, COUNT(*) AS ops,"
            " SUM(CASE WHEN state IN ('failed','outcome_unknown') THEN 1 ELSE 0 END) AS errors,"
            " SUM(CASE WHEN ended IS NOT NULL AND started IS NOT NULL THEN ended-started"
            "     ELSE 0 END) AS latency_s"
            f" FROM ops WHERE {' AND '.join(where)}"
            " GROUP BY workflow_id, agent_id, node_id ORDER BY workflow_id, agent_id, node_id",
            params)


def _split(script: str) -> Iterator[str]:
    for statement in script.split(";"):
        if statement.strip():
            yield statement.strip()


def open_all(application: Optional[str] = None) -> Iterator[RunStore]:
    """Open each existing run store read/write without creating files.  With ``application``,
    only the store of that application id.  The caller closes each store."""
    paths = [db_path_for(application)] if application else iter_db_paths()
    for path in paths:
        if not os.path.exists(path):
            continue
        try:
            yield RunStore(path, create=False)
        except (OSError, apsw.Error) as exc:
            log.warning("cannot open run store %s: %s", path, exc)


def find_run(prefix: str, application: Optional[str] = None) -> Tuple[RunStore, Dict[str, Any]]:
    """Locate a run by id or unique id prefix across stores.  Returns the open store and row;
    the caller closes the store.  Raises ``RunNotFound`` / ``AmbiguousRun``."""
    if not re.fullmatch(r"[0-9A-Za-z-]+", prefix or ""):
        raise RunNotFound(f"no such run: {prefix!r}")
    hits: List[Tuple[RunStore, Dict[str, Any]]] = []
    for store in open_all(application):
        found = store.find_runs(prefix)
        if found:
            hits.extend((store, row) for row in found)
        else:
            store.close()
    if not hits:
        raise RunNotFound(f"no such run: {prefix}")
    if len(hits) > 1:
        for store, _ in hits:
            store.close()
        raise AmbiguousRun(f"run id prefix {prefix!r} matches {len(hits)} runs; use more characters")
    return hits[0]
