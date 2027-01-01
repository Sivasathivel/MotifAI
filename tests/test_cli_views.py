"""``trace``, ``graph``, ``logs``, ``diff``, ``export`` (M6-1): read-only views of a run."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import threading
import time

import pytest

from motif_ai import ServiceNode, Workflow
from motif_ai.cli import main
from motif_ai.runtime import views
from motif_ai.runtime.runstore import BLOB_LIMIT, RunStore, db_path_for, find_run

from test_cli_inspect import _fake_embedder, agent_workflow, recorded  # noqa: F401  (fixtures)


def cli(capsys, *args):
    code = main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def two_sends():
    wf = agent_workflow()
    wf.send("A", "first question")
    wf.send("A", "second question")


def set_capture(capture):
    store = RunStore(db_path_for("app"))
    store._conn.execute("UPDATE runs SET config_json=?",
                        (json.dumps({"observability": {"capture": capture}}),))
    store.close()


# -- trace -------------------------------------------------------------------------------------
def test_trace_text_lists_ops_in_issue_order_with_their_requests(recorded, capsys):
    run = recorded(two_sends)
    code, out, err = cli(capsys, "trace", run)
    assert code == 0 and err == ""
    lines = out.splitlines()
    assert lines[0].startswith(f"run {run}")
    ops = [l for l in lines if re.match(r"\+\s*[\d.]+s\s+send", l)]
    assert len(ops) == 2 and "wf:A" in ops[0] and "completed" in ops[0]


def add_requests(run):
    """The test model makes no HTTP request, so give each turn the request and tool records a
    live model would leave."""
    store = RunStore(db_path_for("app"))
    for row in store._query("SELECT op_id FROM ops"):
        op = store._query("SELECT started FROM ops WHERE op_id=?", (row["op_id"],))[0]
        at = op["started"]
        store._conn.execute(
            "UPDATE turn_provenance SET model_json=?, phases_json=? WHERE op_id=?",
            (json.dumps([{"n": 1, "reason": "first", "attempt": 0, "model": "m", "started": at,
                          "latency_s": 0.002, "status": 200, "prompt_tokens": 5,
                          "completion_tokens": 7, "finish_reason": "stop"}]),
             json.dumps({"input": "i", "tools": [{"name": "lookup", "started": at + 0.001,
                                                  "latency_s": 0.001, "is_error": False}]}),
             row["op_id"]))
    store.close()


def test_requests_and_tool_calls_appear_in_every_view(recorded, capsys):
    run = recorded(two_sends)
    add_requests(run)
    _, out, _ = cli(capsys, "trace", run)
    assert "model 1 (first)" in out and "tool lookup" in out
    _, chrome, _ = cli(capsys, "trace", run, "--format", "chrome")
    cats = {e.get("cat") for e in json.loads(chrome)["traceEvents"]}
    assert {"model", "tool"} <= cats
    _, otlp, _ = cli(capsys, "trace", run, "--format", "otlp")
    names = [s["name"] for s in json.loads(otlp)["resourceSpans"][0]["scopeSpans"][0]["spans"]]
    assert "model 1 (first)" in names and "tool lookup" in names
    _, logs, _ = cli(capsys, "logs", run, "--json")
    kinds = [json.loads(l)["kind"] for l in logs.splitlines()]
    assert {"model.request", "model.response", "tool.call", "tool.result"} <= set(kinds)
    assert kinds.count("model.response") == 2


def test_trace_filters_to_a_node(recorded, capsys):
    def body():
        wf = agent_workflow()
        ServiceNode(wf, "ask", lambda q: wf.send("A", q).content)
        wf.call("ask", "x")
    run = recorded(body)
    _, out, _ = cli(capsys, "trace", run, "--node", "ask")
    ops = [l for l in out.splitlines() if re.match(r"\+\s*[\d.]+s\s+\w", l)]
    assert len(ops) == 1 and "service" in ops[0]
    _, out, _ = cli(capsys, "trace", run, "--agent", "A")
    assert " service " not in out


def test_trace_chrome_is_trace_event_json(recorded, capsys):
    run = recorded(two_sends)
    code, out, _ = cli(capsys, "trace", run, "--format", "chrome")
    doc = json.loads(out)
    events = doc["traceEvents"]
    complete = [e for e in events if e["ph"] == "X"]
    assert code == 0 and {e["cat"] for e in complete} >= {"op"}
    assert all(e["dur"] >= 0 and e["ts"] >= 0 for e in complete)
    names = {e["args"]["name"] for e in events if e["ph"] == "M"}
    assert {"wf", "A"} <= names


def test_trace_otlp_has_one_trace_and_parent_links(recorded, capsys):
    run = recorded(two_sends)
    code, out, _ = cli(capsys, "trace", run, "--format", "otlp")
    spans = json.loads(out)["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert code == 0
    assert len({s["traceId"] for s in spans}) == 1 and len(spans[0]["traceId"]) == 32
    ids = {s["spanId"] for s in spans}
    assert len(ids) == len(spans) and all(len(i) == 16 for i in ids)
    assert all(s["parentSpanId"] in ids for s in spans[1:])
    op_spans = [s for s in spans if s["name"].startswith("send")]
    keys = {a["key"] for a in op_spans[0]["attributes"]}
    assert {"motif.workflow.id", "motif.agent.id", "motif.op.id"} <= keys


def test_an_unfinished_op_is_marked(recorded, capsys):
    run = recorded(two_sends)
    store = RunStore(db_path_for("app"))
    store._conn.execute("UPDATE ops SET ended=NULL, state='running' WHERE seq=(SELECT MAX(seq) "
                        "FROM ops)")
    store.close()
    _, out, _ = cli(capsys, "trace", run)
    assert "(not finished)" in out


# -- graph -------------------------------------------------------------------------------------
def test_graph_draws_ops_and_their_edges(recorded, capsys):
    run = recorded(two_sends)
    code, out, _ = cli(capsys, "graph", run, "--format", "json")
    data = json.loads(out)
    assert code == 0 and len(data["nodes"]) == 2 and data["omitted"] == 0
    assert [e["kind"] for e in data["edges"]] == ["fifo"]
    _, mermaid, _ = cli(capsys, "graph", run)
    assert mermaid.startswith("flowchart TD") and "-->|fifo|" in mermaid
    _, dot, _ = cli(capsys, "graph", run, "--format", "dot")
    assert dot.startswith("digraph run {") and '[label="fifo"]' in dot and dot.rstrip().endswith("}")


def test_graph_caps_the_ops_and_says_so(recorded, capsys):
    run = recorded(two_sends)
    code, out, err = cli(capsys, "graph", run, "--format", "json", "--max-ops", "1")
    data = json.loads(out)
    assert code == 0 and len(data["nodes"]) == 1 and data["omitted"] == 1 and data["edges"] == []
    assert "1 more ops are not drawn" in err
    assert cli(capsys, "graph", run, "--max-ops", "0")[0] == 2


# -- logs --------------------------------------------------------------------------------------
def test_logs_are_in_time_order_with_every_kind_of_event(recorded, capsys):
    run = recorded(two_sends)
    code, out, _ = cli(capsys, "logs", run, "--json")
    events = [json.loads(line) for line in out.splitlines()]
    assert code == 0
    assert [e["ts"] for e in events] == sorted(e["ts"] for e in events)
    kinds = [e["kind"] for e in events]
    assert kinds.count("op.issued") == 2 and kinds.count("op.finished") == 2
    _, text, _ = cli(capsys, "logs", run)
    assert "op.finished" in text and "wf:A" in text


def test_logs_show_a_failed_op_with_its_error_type(recorded, capsys):
    def boom():
        raise ValueError("bad input")

    def body():
        wf = Workflow("wf", memory=None)
        ServiceNode(wf, "boom", boom)
        with pytest.raises(ValueError):
            wf.call("boom")
    run = recorded(body)
    _, out, _ = cli(capsys, "logs", run, "--json", "--node", "boom")
    finished = [json.loads(l) for l in out.splitlines() if "op.finished" in l][0]
    assert finished["data"] == {"state": "failed", "error": "ValueError"}


def test_follow_ends_with_a_finished_run_and_sends_each_event_once(recorded):
    run = recorded(two_sends)
    store, _ = find_run(run)
    try:
        followed = list(views.follow_logs(store, run, poll=0.01))
        every = list(views.iter_logs(store, run))
    finally:
        store.close()
    key = lambda e: (e["op_id"], e["kind"], e["ts"])
    assert sorted(map(key, followed)) == sorted(map(key, every))


def test_follow_waits_for_a_run_that_is_still_active():
    store = RunStore(db_path_for("app"))
    store.begin_run(run_id="live", application_id="app", argv=[], code_hash="h", config={},
                    host={})
    store.flush(5)
    got = []

    def writer():
        time.sleep(0.15)
        store._conn.execute(
            "INSERT OR REPLACE INTO ops(run_id, op_id, seq, kind, workflow_id, agent_id, "
            "node_id, state, issued, started) VALUES('live','o1',1,'send','wf','A','A',"
            "'running',?,?)", (time.time(), time.time()))
        time.sleep(0.15)
        store._conn.execute(
            "INSERT OR REPLACE INTO ops(run_id, op_id, seq, kind, workflow_id, agent_id, "
            "node_id, state, issued, started, ended) VALUES('live','o1',1,'send','wf','A','A',"
            "'completed',?,?,?)", (time.time(), time.time(), time.time()))
        time.sleep(0.1)
        store.finish_run("live", "completed", 0)

    reader = RunStore(db_path_for("app"))
    thread = threading.Thread(target=writer)
    thread.start()
    try:
        for event in views.follow_logs(reader, "live", poll=0.02):
            got.append(event["kind"])
    finally:
        thread.join(10)
        reader.close()
        store.close()
    assert got == ["op.issued", "op.started", "op.finished"]


# -- diff --------------------------------------------------------------------------------------
def test_identical_runs_do_not_differ(recorded, capsys):
    a = recorded(two_sends, run_id="run-a")
    b = recorded(two_sends, run_id="run-b")
    code, out, _ = cli(capsys, "diff", a, b)
    assert code == 0 and "matched 2   different 0" in out and "no difference" in out


def test_a_changed_reply_is_reported_where_it_changed(recorded, capsys):
    a = recorded(two_sends, run_id="run-a")

    def other():
        wf = agent_workflow(reply=lambda n: f"changed {n}")
        wf.send("A", "first question")
        wf.send("A", "second question changed")
    b = recorded(other, run_id="run-b")
    code, out, _ = cli(capsys, "diff", a, b)
    assert code == 1
    assert "wf:A#0" in out and "output" in out and "changed 1" in out
    assert "wf:A#1" in out and "input" in out and "second question changed" in out
    _, js, _ = cli(capsys, "diff", a, b, "--json")
    doc = json.loads(js)
    assert doc["identical"] is False and doc["counts"]["different"] == 2


def test_ops_in_only_one_run_are_listed(recorded, capsys):
    a = recorded(two_sends, run_id="run-a")
    b = recorded(lambda: agent_workflow().send("A", "first question"), run_id="run-b")
    code, out, _ = cli(capsys, "diff", a, b)
    assert code == 1 and "only in A 1" in out and "wf:A#1" in out


def test_diff_does_not_pair_ops_of_different_agents(recorded, capsys):
    a = recorded(two_sends, run_id="run-a")
    b = recorded(lambda: agent_workflow(name="other").send("A", "first question"),
                 run_id="run-b")
    _, js, _ = cli(capsys, "diff", a, b, "--json")
    counts = json.loads(js)["counts"]
    assert counts["matched"] == 0 and counts["only_a"] == 2 and counts["only_b"] == 1


def test_a_value_not_recorded_in_one_run_is_said_so(recorded, capsys):
    a = recorded(two_sends, run_id="run-a")
    b = recorded(two_sends, capture="refs", run_id="run-b")
    _, out, _ = cli(capsys, "diff", a, b)
    assert "(not recorded in B)" in out


def test_diff_of_an_unknown_run_is_a_usage_error(recorded, capsys):
    a = recorded(two_sends, run_id="run-a")
    code, _, err = cli(capsys, "diff", a, "nope")
    assert code == 2 and "no such run" in err


# -- export ------------------------------------------------------------------------------------
def read_bundle(path):
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    lines = raw.splitlines(keepends=True)
    return [json.loads(l) for l in lines], b"".join(lines[:-1])


def test_a_full_capture_run_is_not_exported_without_consent(recorded, capsys, tmp_path):
    run = recorded(two_sends)
    set_capture("full")
    out = tmp_path / "x.gz"
    code, _, err = cli(capsys, "export", run, "-o", str(out))
    assert code == 2 and "--include-values" in err and not out.exists()


def test_an_export_has_a_manifest_the_rows_and_a_matching_checksum(recorded, capsys, tmp_path):
    run = recorded(two_sends)
    set_capture("full")
    out = tmp_path / "bundle.gz"
    code, _, err = cli(capsys, "export", run, "-o", str(out), "--include-values")
    assert code == 0 and run in err
    lines, body = read_bundle(out)
    manifest, end = lines[0], lines[-1]
    assert manifest["type"] == "manifest" and manifest["run_id"] == run
    assert manifest["values_included"] is True and manifest["counts"]["ops"] == 2
    assert end["type"] == "end" and end["sha256"] == hashlib.sha256(body).hexdigest()
    rows = [l for l in lines if "table" in l]
    assert rows[0]["table"] == "runs"
    for table, count in manifest["counts"].items():
        assert sum(1 for r in rows if r["table"] == table) == count
    assert (os.stat(out).st_mode & 0o777) == 0o600
    assert not [n for n in os.listdir(tmp_path) if n.startswith(".motif-export-")]


def test_a_refs_run_exports_without_the_flag(recorded, capsys, tmp_path):
    run = recorded(two_sends, capture="refs")
    set_capture("refs")
    out = tmp_path / "bundle.gz"
    code, _, _ = cli(capsys, "export", run, "-o", str(out))
    lines, _ = read_bundle(out)
    assert code == 0 and lines[0]["values_included"] is True and lines[0]["capture"] == "refs"


def test_blobs_are_inlined_and_the_missing_and_oversized_are_counted(recorded, capsys, tmp_path):
    big = "x" * (BLOB_LIMIT + 10)
    run = recorded(lambda: agent_workflow(reply=lambda n: big).send("A", "go"))
    set_capture("full")
    out = tmp_path / "bundle.gz"
    code, _, err = cli(capsys, "export", run, "-o", str(out), "--include-values")
    lines, _ = read_bundle(out)
    inlined = [v for l in lines if "row" in l for v in l["row"].values()
               if isinstance(v, dict) and "$blob" in v]
    assert code == 0 and inlined and all("text" in v for v in inlined)
    # now a limit below the blob, and a blob file that is gone
    out2 = tmp_path / "small.gz"
    code, _, err = cli(capsys, "export", run, "-o", str(out2), "--include-values",
                       "--blob-limit", "100")
    lines, _ = read_bundle(out2)
    assert lines[-1]["omitted_blobs"] >= 1 and "over --blob-limit" in err
    store, _row = find_run(run)
    blob = os.path.join(store.blob_dir, os.listdir(store.blob_dir)[0])
    store.close()
    os.unlink(blob)
    out3 = tmp_path / "gone.gz"
    code, _, err = cli(capsys, "export", run, "-o", str(out3), "--include-values")
    lines, _ = read_bundle(out3)
    assert code == 0 and lines[-1]["missing_blobs"] >= 1 and "missing" in err


def test_an_export_to_standard_output_is_streamed(recorded, tmp_path):
    run = recorded(two_sends, capture="refs")
    set_capture("refs")
    import subprocess
    import sys
    env = dict(os.environ, MOTIF_AI_DATA_DIR=os.environ["MOTIF_AI_DATA_DIR"])
    out = subprocess.run([sys.executable, "-m", "motif_ai", "export", run, "-o", "-"],
                         capture_output=True, env=env, timeout=60)
    assert out.returncode == 0
    lines = [json.loads(l) for l in gzip.decompress(out.stdout).splitlines()]
    assert lines[0]["type"] == "manifest" and lines[-1]["type"] == "end"


# -- the views read, and write nothing; size ---------------------------------------------------
def test_views_leave_the_store_unchanged(recorded, capsys):
    run = recorded(two_sends)
    store, _ = find_run(run)
    before = [store._query(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"]
              for t in ("runs", "ops", "op_parents", "turn_provenance", "events")]
    store.close()
    for args in (("trace", run), ("graph", run), ("logs", run), ("diff", run, run)):
        cli(capsys, *args)
    store, _ = find_run(run)
    after = [store._query(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"]
             for t in ("runs", "ops", "op_parents", "turn_provenance", "events")]
    assert not store._query("SELECT name FROM sqlite_temp_master WHERE name='motif_log'")
    store.close()
    assert before == after


def test_a_large_run_is_read_in_bounded_time_and_memory(capsys):
    import tracemalloc
    store = RunStore(db_path_for("app"))
    store.begin_run(run_id="big", application_id="app", argv=[], code_hash="h", config={},
                    host={})
    store.flush(5)
    n, base = 30_000, time.time()
    with store._conn:
        store._conn.executemany(
            "INSERT INTO ops(run_id, op_id, seq, kind, workflow_id, agent_id, node_id, state, "
            "issued, started, ended) VALUES('big',?,?, 'send','wf','A','A','completed',?,?,?)",
            [(f"op{i}", i, base + i * 0.01, base + i * 0.01, base + i * 0.01 + 0.005)
             for i in range(n)])
        store._conn.executemany(
            "INSERT INTO op_parents(run_id, op_id, parent_id, kind) VALUES('big',?,?, 'fifo')",
            [(f"op{i}", f"op{i - 1}") for i in range(1, n)])
    store.close()
    store, row = find_run("big")
    try:
        already = tracemalloc.is_tracing()          # other tests may leave it on
        if not already:
            tracemalloc.start()
        tracemalloc.reset_peak()
        baseline = tracemalloc.get_traced_memory()[0]
        began = time.time()
        lines = sum(1 for _ in views.trace_text(store, row))
        events = sum(1 for _ in views.iter_logs(store, "big"))
        data = views.graph_data(store, "big", 2000)
        result = views.diff_runs(store, "big", store, "big")
        took = time.time() - began
        peak = tracemalloc.get_traced_memory()[1] - baseline
        if not already:
            tracemalloc.stop()
    finally:
        store.close()
    assert lines == n + 1 and events == 3 * n          # issued, started, finished
    assert data["omitted"] == n - 2000 and len(data["edges"]) == 1999
    assert result["identical"] and result["counts"]["matched"] == n
    # `took` is a no-hang ceiling that still catches an order-of-magnitude (e.g. O(n^2)) regression
    # on 30k ops; it is not a latency target (that is the BM-* benchmarks' job). Memory stays strict.
    assert took < 180 and peak < 100 * 1024 * 1024
