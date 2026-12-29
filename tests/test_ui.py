"""M7c-2: the read-only UI server: its checks (token, host, origin, methods, headers) and what it serves."""
from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading

import pytest

from motif_ai.cli.ui import api, server as ui_server
from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)
from test_eval import APP

STATIC = os.path.join(os.path.dirname(ui_server.__file__), "static")


@pytest.fixture
def served(tmp_path, env, monkeypatch):
    script = tmp_path / "app.py"
    script.write_text(APP)
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    run_id = store_of(tmp_path).list_runs()[0]["run_id"]
    suite = tmp_path / "s.toml"
    suite.write_text(f'[[case]]\nname="c"\nsource="{run_id}"\n[case.expect]\noutput={{contains=["escalated"]}}\n')
    assert motif(tmp_path, env, "eval", str(suite)).returncode == 0
    monkeypatch.setenv("MOTIF_AI_DATA_DIR", env["MOTIF_AI_DATA_DIR"])
    monkeypatch.chdir(tmp_path)
    server = ui_server.UIServer(0, token="t" * 40)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    yield server, run_id
    server.shutdown()
    server.server_close()


def call(server, path, *, token="t" * 40, host=None, method="GET", headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
    hdrs = dict(headers or {})
    if token is not None:
        hdrs["X-Motif-Token"] = token
    if host is not None:
        hdrs["Host"] = host
    conn.request(method, path, headers=hdrs)
    resp = conn.getresponse()
    body = resp.read()
    out = (resp.status, dict(resp.getheaders()), body)
    conn.close()
    return out


def jcall(server, path, **kw):
    status, headers, body = call(server, path, **kw)
    return status, json.loads(body)


def test_page_is_served_without_a_token_with_strict_headers(served):
    server, _ = served
    status, headers, body = call(server, "/", token=None)
    assert status == 200 and b"motif-ai" in body
    assert "default-src 'none'" in headers["Content-Security-Policy"] and headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Cache-Control"] == "no-store" and headers["Referrer-Policy"] == "no-referrer"
    assert "Access-Control-Allow-Origin" not in headers and "Set-Cookie" not in headers
    assert call(server, "/app.js", token=None)[0] == 200 and call(server, "/style.css", token=None)[0] == 200


def test_the_api_needs_the_token(served):
    server, _ = served
    assert call(server, "/api/runs", token=None)[0] == 401
    assert call(server, "/api/runs", token="wrong")[0] == 401
    assert call(server, "/api/runs")[0] == 200


def test_host_and_origin_are_checked(served):
    server, _ = served
    assert call(server, "/api/runs", host="evil.example")[0] == 403                       # DNS rebinding
    assert call(server, "/", token=None, host="evil.example:1")[0] == 403
    assert call(server, "/api/runs", host=f"localhost:{server.server_port}")[0] == 200
    assert call(server, "/api/runs", headers={"Origin": "http://evil.example"})[0] == 403
    assert call(server, "/api/runs", headers={"Origin": f"http://127.0.0.1:{server.server_port}"})[0] == 200


def test_only_get_and_known_paths(served):
    server, _ = served
    for method in ("POST", "PUT", "DELETE", "PATCH"):
        assert call(server, "/api/runs", method=method)[0] == 405
    assert call(server, "/static/../index.html", token=None)[0] == 404
    assert call(server, "/..%2f..%2fetc/passwd", token=None)[0] == 404
    assert call(server, "/api/nothing")[0] == 404
    assert call(server, "/api/run/..%2f..")[0] in (400, 404)


def test_runs_run_op_timeline_graph(served):
    server, run_id = served
    status, data = jcall(server, "/api/runs?kind=run")
    assert status == 200 and run_id in [r["run_id"] for r in data["runs"]]        # and the eval's replay
    assert [r["kind"] for r in jcall(server, "/api/runs?kind=eval")[1]["runs"]] == ["eval"]
    assert jcall(server, "/api/runs?kind=bad")[0] == 400 and jcall(server, "/api/runs?limit=0")[0] == 400
    status, run = jcall(server, f"/api/run/{run_id[:12]}")
    assert status == 200 and run["totals"]["turns"] == 2 and run["run"]["run_id"] == run_id
    status, tl = jcall(server, f"/api/run/{run_id}/timeline")
    ops = [s for s in tl["spans"] if s["cat"] == "op"]
    assert status == 200 and len(ops) == 3
    status, g = jcall(server, f"/api/run/{run_id}/graph?max_ops=10")
    assert status == 200 and len(g["nodes"]) == 3
    status, view = jcall(server, f"/api/run/{run_id}/op/{ops[0]['op_id']}")
    assert status == 200 and view["op_id"] == ops[0]["op_id"]
    assert jcall(server, f"/api/run/{run_id}/op/nope")[0] == 404
    assert jcall(server, "/api/run/zzzzzzzz")[0] == 404


def test_eval_run_shows_its_cases(served):
    server, _ = served
    eval_id = jcall(server, "/api/runs?kind=eval")[1]["runs"][0]["run_id"]
    status, data = jcall(server, f"/api/run/{eval_id}")
    assert status == 200 and data["eval_cases"][0]["name"] == "c" and data["eval_cases"][0]["status"] == "passed"


def test_diff_stats_sessions_prompts(served):
    server, run_id = served
    status, d = jcall(server, f"/api/diff?a={run_id}&b={run_id}")
    assert status == 200 and d["identical"] is True
    assert jcall(server, f"/api/diff?a={run_id}")[0] == 400
    status, s = jcall(server, "/api/stats?by=agent")
    assert status == 200 and {g["key"] for g in s["groups"]} == {"Router", "QA"}
    assert jcall(server, "/api/stats?by=nope")[0] == 400 and jcall(server, "/api/stats?since=x")[0] == 400
    assert jcall(server, "/api/prompts")[0] == 200 and jcall(server, "/api/sessions")[0] == 200


def test_event_stream_of_a_finished_run_ends(served):
    server, run_id = served
    status, headers, body = call(server, f"/api/run/{run_id}/events")
    assert status == 200 and headers["Content-Type"].startswith("text/event-stream")
    text = body.decode()
    assert "data: " in text and text.rstrip().endswith("data: {}") and "event: end" in text
    kinds = {json.loads(line[6:])["kind"] for line in text.splitlines() if line.startswith("data: {\"")}
    assert "run.started" in kinds or "op.finished" in kinds
    assert call(server, f"/api/run/{run_id}/events", token=None)[0] == 401


def test_the_page_never_builds_markup_from_data():
    for name in ("app.js", "index.html"):
        text = open(os.path.join(STATIC, name), encoding="utf-8").read()
        for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            assert bad not in text, (name, bad)
    assert "http://" not in open(os.path.join(STATIC, "app.js")).read().replace("http://www.w3.org/2000/svg", "")
    assert not re.search(r"https?://", open(os.path.join(STATIC, "index.html")).read())      # no CDN


def test_cli_prints_an_address_with_the_token_after_the_hash(tmp_path, env):
    ready = tmp_path / "ready.json"
    proc = subprocess.Popen([sys.executable, "-m", "motif_ai", "ui", "--ready-file", str(ready)], env=env, cwd=str(tmp_path),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = proc.stdout.readline()
        assert re.fullmatch(r"motif-ai ui: http://127\.0\.0\.1:\d+/#token=[A-Za-z0-9_-]{40,}\n", line), line
        info = json.loads(ready.read_text())
        assert oct(ready.stat().st_mode & 0o777) == "0o600" and info["url"] in line
        conn = http.client.HTTPConnection("127.0.0.1", info["port"], timeout=10)
        conn.request("GET", "/api/runs")
        assert conn.getresponse().status == 401
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_api_helpers_validate():
    with pytest.raises(api.ApiError):
        api._id("../x", "run")
    with pytest.raises(api.ApiError):
        api._int({"limit": "abc"}, "limit", 5)
    assert api.dispatch("/api/none", {}) is None


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page")
def test_every_view_of_the_page_renders(served, tmp_path):
    server, _ = served
    ready = tmp_path / "ready.json"
    ready.write_text(json.dumps({"url": server.url, "port": server.server_port}))
    here = os.path.dirname(os.path.abspath(__file__))
    done = subprocess.run(["node", os.path.join(here, "ui_smoke.js"), str(ready), os.path.join(STATIC, "app.js")],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count("ok ") == 21 and "!! " not in done.stdout


def test_runs_carry_their_cost_and_can_be_searched(served):
    server, run_id = served
    _, data = jcall(server, "/api/runs")
    mine = next(r for r in data["runs"] if r["run_id"] == run_id)
    assert set(mine["cost"]) == {"turns", "cost_usd", "unpriced", "estimated"} and mine["cost"]["turns"] == 2
    assert jcall(server, f"/api/runs?q={run_id[:10].upper()}")[1]["total"] >= 1          # case ignored
    none = jcall(server, "/api/runs?q=no-such-text-anywhere")[1]
    assert none["runs"] == [] and none["total"] == 0
    assert jcall(server, "/api/runs?q=" + "x" * 201)[0] == 400


def test_a_run_splits_its_cost_by_agent_and_model(served):
    server, run_id = served
    _, run = jcall(server, f"/api/run/{run_id}")
    split = run["cost_split"]
    assert sum(g["turns"] for g in split["agent"]) == 2 and sum(g["turns"] for g in split["model"]) == 2
    assert jcall(server, "/api/stats?by=run")[1]["groups"][0]["key"]


def test_the_ops_of_a_run_can_be_searched_and_filtered_by_state(served):
    server, run_id = served
    _, everything = jcall(server, f"/api/run/{run_id}/ops")
    assert everything["total"] == len(everything["ops"]) == 3
    who = everything["ops"][0]["who"]
    _, found = jcall(server, f"/api/run/{run_id}/ops?q={who.upper()}")
    assert found["total"] >= 1 and all(who in o["who"] for o in found["ops"])
    assert jcall(server, f"/api/run/{run_id}/ops?q=zzzz")[1]["ops"] == []
    assert jcall(server, f"/api/run/{run_id}/ops?state=failed")[1]["total"] == 0
    assert len(jcall(server, f"/api/run/{run_id}/ops?limit=1")[1]["ops"]) == 1
    assert jcall(server, f"/api/run/{run_id}/ops?limit=0")[0] == 400


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page")
def test_the_graph_is_laid_out_by_dependency_not_by_op_count():
    here = os.path.dirname(os.path.abspath(__file__))
    done = subprocess.run(["node", os.path.join(here, "ui_layout.js"), os.path.join(STATIC, "app.js")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stdout + done.stderr
