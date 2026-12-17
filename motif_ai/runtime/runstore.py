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
import socket
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import apsw

from motif_ai.core.datadir import data_dir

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
  error_json TEXT, trace_id TEXT);
CREATE TABLE IF NOT EXISTS ops(
  run_id TEXT NOT NULL, op_id TEXT NOT NULL, seq INTEGER, kind TEXT, workflow_id TEXT,
  agent_id TEXT, node_id TEXT, state TEXT, issued REAL, started REAL, ended REAL,
  permits_waited_json TEXT, worker TEXT, attempt INTEGER, after_failure INTEGER, error_json TEXT,
  PRIMARY KEY(run_id, op_id));
CREATE TABLE IF NOT EXISTS op_parents(
  run_id TEXT NOT NULL, op_id TEXT NOT NULL, parent_id TEXT NOT NULL, kind TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS turn_provenance(
  run_id TEXT NOT NULL, op_id TEXT NOT NULL, workflow_id TEXT, agent_id TEXT,
  conversation_id TEXT, turn INTEGER, store_path TEXT, call_id TEXT, system_prompt TEXT,
  context_json TEXT, shown_json TEXT, retrieval_json TEXT, model_json TEXT, usage_json TEXT,
  phases_json TEXT, PRIMARY KEY(run_id, op_id));
CREATE TABLE IF NOT EXISTS service_io(
  run_id TEXT NOT NULL, op_id TEXT NOT NULL, workflow_id TEXT, node_id TEXT, inputs TEXT,
  outputs TEXT, codec TEXT, PRIMARY KEY(run_id, op_id));
CREATE TABLE IF NOT EXISTS events(
  run_id TEXT NOT NULL, seq INTEGER NOT NULL, op_id TEXT, workflow_id TEXT, agent_id TEXT,
  node_id TEXT, kind TEXT, data TEXT, PRIMARY KEY(run_id, seq));
CREATE INDEX IF NOT EXISTS runs_by_started ON runs(started);
CREATE INDEX IF NOT EXISTS ops_by_agent ON ops(run_id, workflow_id, agent_id);
CREATE INDEX IF NOT EXISTS ops_by_node ON ops(run_id, workflow_id, node_id);
CREATE INDEX IF NOT EXISTS prov_by_agent ON turn_provenance(run_id, workflow_id, agent_id);
CREATE INDEX IF NOT EXISTS sio_by_node ON service_io(run_id, workflow_id, node_id);
CREATE INDEX IF NOT EXISTS events_by_agent ON events(run_id, workflow_id, agent_id);
CREATE INDEX IF NOT EXISTS events_by_node ON events(run_id, workflow_id, node_id);
CREATE INDEX IF NOT EXISTS op_parents_by_op ON op_parents(run_id, op_id);
"""
_RUN_TABLES = ("ops", "op_parents", "turn_provenance", "service_io", "events")
SCHEMA_VERSION = 2
_RUNS_ADDED_COLUMNS = {"exit_code": "INTEGER", "dropped": "INTEGER NOT NULL DEFAULT 0",
                       "error_json": "TEXT", "trace_id": "TEXT"}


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
        self.dropped = 0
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
                  trace_id: Optional[str] = None) -> None:
        host = dict(host, pid=os.getpid(), hostname=socket.gethostname())

        def go():
            self._conn.execute(
                "INSERT INTO runs(run_id, application_id, started, status, argv_redacted,"
                " code_hash, config_json, host_json, parent_run_id, branch_id, trace_id)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, application_id, time.time(), "starting", json.dumps(list(argv)),
                 code_hash, json.dumps(config), json.dumps(host), parent_run_id, branch_id,
                 trace_id))
        self._guard("begin_run", go)

    def set_status(self, run_id: str, status: str) -> None:
        self._guard("set_status", lambda: self._conn.execute(
            "UPDATE runs SET status=? WHERE run_id=?", (status, run_id)))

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
                        and not pid_alive(pid)):
                    self._conn.execute("UPDATE runs SET status='crashed', error_json=? "
                                       "WHERE run_id=?", (self._native_crash(run_id), run_id))
                    marked.append(run_id)
        self._guard("mark_crashed", go)
        return marked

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

    def prune(self, keep: int) -> int:
        """Delete all but the newest ``keep`` finished runs (running ones are never pruned)."""
        removed = 0

        def go():
            nonlocal removed
            rows = self._conn.execute(
                f"SELECT run_id FROM runs WHERE status NOT IN ({_ACTIVE_SQL}) ORDER BY started DESC",
                ACTIVE).fetchall()
            doomed = [r[0] for r in rows[keep:]]
            with self._conn:
                for run_id in doomed:
                    for table in _RUN_TABLES:
                        self._conn.execute(f"DELETE FROM {table} WHERE run_id=?", (run_id,))
                    self._conn.execute("DELETE FROM runs WHERE run_id=?", (run_id,))
                    try:
                        os.unlink(self.fault_path(run_id))
                    except OSError:
                        pass
            removed = len(doomed)
        self._guard("prune", go)
        return removed

    # -- queued records (used from M2 on) ----------------------------------------------------
    def enqueue(self, table: str, row: Dict[str, Any]) -> bool:
        """Queue a record; never blocks.  Returns False (and counts) when dropped."""
        if not self.available or table not in _RUN_TABLES:
            return False
        try:
            self._queue.put_nowait((table, row))
        except queue.Full:
            self.dropped += 1
            return False
        if self._writer is None:
            with self._lock:
                if self._writer is None:
                    self._writer = threading.Thread(target=self._drain, daemon=True,
                                                    name="motif-runstore-writer")
                    self._writer.start()
        return True

    def _table_columns(self, table: str) -> List[str]:
        if table not in self._columns:
            self._columns[table] = [r[1] for r in
                                    self._conn.execute(f"PRAGMA table_info({table})")]
        return self._columns[table]

    def _drain(self) -> None:
        while True:
            item = self._queue.get()
            batch = [item]
            while len(batch) < 500:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            stop = any(b is None for b in batch)

            def go():
                with self._conn:
                    for entry in batch:
                        if entry is None:
                            continue
                        table, row = entry
                        cols = [c for c in row if c in self._table_columns(table)]
                        self._conn.execute(
                            f"INSERT OR REPLACE INTO {table}({','.join(cols)}) "
                            f"VALUES ({','.join('?' * len(cols))})", [row[c] for c in cols])
            self._guard("write batch", go)
            for _ in batch:
                self._queue.task_done()
            if stop:
                return

    def flush(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.005)
        return not self._queue.unfinished_tasks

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
