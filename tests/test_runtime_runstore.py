import json
import os
import stat
import subprocess
import sys
import time

import pytest

from motif_ai.runtime import runstore
from motif_ai.runtime.runstore import RunStore, find_run, AmbiguousRun, RunNotFound


def _store(tmp_path, name="s.db", **kw):
    return RunStore(str(tmp_path / name), **kw)


def _begin(store, run_id, app="app", started=None):
    store.begin_run(run_id=run_id, application_id=app, argv=["a"], code_hash="h",
                    config={}, host={})
    if started is not None:
        store._conn.execute("UPDATE runs SET started=? WHERE run_id=?", (started, run_id))


def test_lifecycle_and_permissions(tmp_path):
    store = _store(tmp_path)
    _begin(store, "r1")
    store.set_status("r1", "running")
    assert store.list_runs()[0]["status"] == "running"
    store.finish_run("r1", "completed", 0)
    row = store.list_runs()[0]
    assert row["status"] == "completed" and row["exit_code"] == 0 and row["ended"]
    assert stat.S_IMODE(os.stat(store.path).st_mode) == 0o600
    store.close()


def test_data_dir_layout_is_owner_only(tmp_path):
    path = runstore.db_path_for("my-app")
    store = RunStore(path)
    store.close()
    assert stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode) == 0o700


def test_mark_crashed_only_for_dead_pids(tmp_path):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    store = _store(tmp_path)
    _begin(store, "alive")
    _begin(store, "dead")
    _begin(store, "foreign")
    for rid, pid, host in (("dead", dead.pid, None), ("foreign", dead.pid, "other-host")):
        h = json.loads(store._query("SELECT host_json FROM runs WHERE run_id=?", (rid,))[0]["host_json"])
        h["pid"] = pid
        if host:
            h["hostname"] = host
        store._conn.execute("UPDATE runs SET host_json=? WHERE run_id=?", (json.dumps(h), rid))
    assert store.mark_crashed() == ["dead"]
    status = {r["run_id"]: r["status"] for r in store.list_runs()}
    assert status == {"alive": "starting", "dead": "crashed", "foreign": "starting"}
    store.close()


def test_prune_keeps_newest_and_active(tmp_path):
    store = _store(tmp_path)
    now = time.time()
    for i in range(5):
        _begin(store, f"r{i}", started=now + i)
        store.finish_run(f"r{i}", "completed", 0)
    _begin(store, "live", started=now - 100)              # oldest, but still active
    store._conn.execute("INSERT INTO ops(run_id, op_id) VALUES ('r0','x')")
    assert store.prune(2) == 3
    ids = {r["run_id"] for r in store.list_runs()}
    assert ids == {"r3", "r4", "live"}
    assert store._query("SELECT * FROM ops") == []
    store.close()


def test_queue_writes_drops_and_never_blocks(tmp_path, monkeypatch):
    store = _store(tmp_path)
    _begin(store, "r")
    assert store.enqueue("ops", {"run_id": "r", "op_id": "o1", "seq": 1, "kind": "turn",
                                 "workflow_id": "wf", "agent_id": "a", "state": "failed",
                                 "started": 1.0, "ended": 3.0, "bogus": 1})
    assert store.flush()
    summary = store.ops_summary("r")
    assert summary == [{"workflow_id": "wf", "agent_id": "a", "node_id": None, "ops": 1,
                        "errors": 1, "latency_s": 2.0}]
    assert store.ops_summary("r", agent="zzz") == []
    assert not store.enqueue("runs", {"run_id": "x"})          # only run tables are queueable
    # overflow: stall the writer by holding the lock, fill the queue, count drops
    monkeypatch.setattr(runstore, "QUEUE_SIZE", 3)
    small = _store(tmp_path, "small.db")
    import queue
    small._queue = queue.Queue(maxsize=2)
    small._writer = object()                                   # no writer thread: queue fills
    results = [small.enqueue("events", {"run_id": "r", "seq": i}) for i in range(4)]
    assert results == [True, True, False, False] and small.dropped == 2
    store.close()


def test_write_failure_is_swallowed_once(tmp_path, caplog):
    store = _store(tmp_path)
    store._conn.close()
    _begin(store, "r")                                         # must not raise
    assert not store.available
    store.finish_run("r", "failed", 1)
    assert sum("run store" in r.message for r in caplog.records) == 1


def test_unavailable_store_best_effort(tmp_path):
    bad = str(tmp_path / "file")
    open(bad, "w").close()
    store = RunStore(os.path.join(bad, "x.db"), best_effort=True)
    assert not store.available
    _begin(store, "r")
    with pytest.raises(OSError):
        RunStore(os.path.join(bad, "x.db"))


def test_find_run_prefix(tmp_path):
    for app, rid in (("a", "0aaa1"), ("b", "0aaa2"), ("b", "0bbb1")):
        s = RunStore(runstore.db_path_for(app))
        _begin(s, rid, app)
        s.close()
    store, row = find_run("0bbb")
    assert row["run_id"] == "0bbb1"
    store.close()
    with pytest.raises(AmbiguousRun):
        find_run("0aaa")
    with pytest.raises(RunNotFound):
        find_run("zzz")
    with pytest.raises(RunNotFound):
        find_run("a'; drop")


def test_old_store_is_migrated(tmp_path):
    import apsw
    path = str(tmp_path / "old.db")
    conn = apsw.Connection(path)
    conn.execute("CREATE TABLE runs(run_id TEXT PRIMARY KEY, application_id TEXT NOT NULL,"
                 " started REAL NOT NULL, ended REAL, status TEXT NOT NULL, argv_redacted TEXT,"
                 " code_hash TEXT, config_json TEXT, host_json TEXT, parent_run_id TEXT,"
                 " branch_id TEXT)")
    conn.close()
    store = RunStore(path)
    _begin(store, "r")
    store.finish_run("r", "failed", 1, {"type": "E", "message": "m", "traceback": "t"})
    assert json.loads(store.list_runs()[0]["error_json"])["type"] == "E"
    store.close()


def test_inprogress_is_active_for_crash_and_prune(tmp_path):
    store = _store(tmp_path)
    _begin(store, "r", started=1.0)
    store.set_status("r", "inprogress")
    assert store.prune(0) == 0                                  # never pruned while in progress
    store.close()
