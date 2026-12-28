"""M7c-3: the answer mailbox, `motif-ai answer`, `--hitl ui`, resume using waiting answers, answers from the UI."""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from motif_ai.cli.ui import server as ui_server
from motif_ai.runtime import answers
from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)

ASK = '''
import motif_ai
from motif_ai.core.interrupts import verdict
answer = motif_ai.interrupt({"question": "ship it?"}, key="ship")
print("ANSWER", answer, flush=True)
'''

APPROVE = '''
import motif_ai
from motif_ai.core.interrupts import verdict
answer = motif_ai.interrupt({"agent": "A", "tool": "refund", "arguments": {"amount": 5}, "approval": True}, key="appr")
print("VERDICT", verdict(answer), flush=True)
'''


# -- the mailbox ------------------------------------------------------------------------------
def test_post_read_discard_and_first_answer_wins(tmp_path):
    folder = str(tmp_path / "r.answers")
    answers.post(folder, "k:1", {"a": 1}, "cli")
    assert oct(os.stat(folder).st_mode & 0o777) == "0o700"
    assert oct(os.stat(os.path.join(folder, os.listdir(folder)[0])).st_mode & 0o777) == "0o600"
    assert answers.read(folder, "k:1") == ({"a": 1}, "cli") and answers.read(folder, "other") is None
    with pytest.raises(answers.AnswerError) as err:
        answers.post(folder, "k:1", "again", "ui")
    assert err.value.status == 409 and answers.read(folder, "k:1")[0] == {"a": 1}
    assert answers.waiting(folder) == {"k:1": ({"a": 1}, "cli")} and answers.waiting(folder, ["x"]) == {}
    answers.discard(folder, "k:1")
    assert answers.read(folder, "k:1") is None and os.listdir(folder) == []
    answers.discard(None, "k")                                                  # nothing to do, no error


def test_limits_and_shapes(tmp_path):
    folder = str(tmp_path / "x")
    with pytest.raises(answers.AnswerError) as err:
        answers.check_answer({}, "x" * (answers.MAX_ANSWER_BYTES + 1))
    assert err.value.status == 413
    with pytest.raises(answers.AnswerError):
        answers.check_answer({}, {1, 2})
    for bad in ("", None, "k" * 501):
        with pytest.raises(answers.AnswerError):
            answers.post(folder, bad, 1)
    with pytest.raises(answers.AnswerError):
        answers.post(folder, "k", 1, source="web")
    approval = {"approval": True, "tool": "t", "arguments": {}}
    answers.check_answer(approval, "approve")
    answers.check_answer(approval, {"action": "edit", "value": {"a": 1}})
    for bad in ({"action": "edit", "value": [1]}, {"action": "edit"}, "maybe", 7):
        with pytest.raises(answers.AnswerError):
            answers.check_answer(approval, bad)
    answers.check_answer({"question": "q"}, "anything at all")


def test_go_live_contract():
    assert answers.go_live_key("op1") == "replay:go_live:op1"
    payload = answers.go_live_payload("op1", "w", "A", 3, {"reply": "x"})
    assert payload["go_live"] and payload["answers"] == ["continue", "live"]
    assert answers.parse_go_live("live") == ("live", {}) and answers.parse_go_live("continue") == ("continue", {})
    assert answers.parse_go_live({"action": "live", "set": {"model": "m", "param.temperature": "0"}})[1]["model"] == "m"
    for bad in ("maybe", {"action": "live", "set": {"nope": "x"}}, {"action": "continue", "set": {"model": "m"}},
                {"action": "live", "set": {"model": 3}}, None, True):
        with pytest.raises(answers.AnswerError):
            answers.parse_go_live(bad)


# -- a live run that waits (--hitl ui) -----------------------------------------------------------
def start(tmp_path, env, source, *flags, **extra):
    script = tmp_path / "app.py"
    script.write_text(source)
    return subprocess.Popen([sys.executable, "-m", "motif_ai", "run", str(script), "--hitl", "ui", *flags],
                            env=dict(env, **extra), cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def waiting_run(tmp_path, env, key, timeout=30):
    """The id of the run that is waiting on ``key``."""
    end = time.time() + timeout
    while time.time() < end:
        done = motif(tmp_path, env, "runs", "list", "--json")
        for run in json.loads(done.stdout)["runs"] if done.returncode == 0 else []:
            seen = motif(tmp_path, env, "interrupts", run["run_id"], "--json")
            if seen.returncode == 0 and any(i["key"] == key for i in json.loads(seen.stdout)["interrupts"]):
                return run["run_id"]
        time.sleep(0.3)
    raise AssertionError("the run never asked")


def test_hitl_ui_run_takes_an_answer_from_the_cli(tmp_path, env):
    proc = start(tmp_path, env, ASK)
    try:
        run = waiting_run(tmp_path, env, "ship")
        assert motif(tmp_path, env, "answer", run, "nope", "--json", '"x"').returncode == 2         # not waiting on it
        assert motif(tmp_path, env, "answer", run, "ship", "--json", "{bad").returncode == 2        # not JSON
        done = motif(tmp_path, env, "answer", run, "ship", "--json", '"yes, ship"')
        assert done.returncode == 0, done.stderr
        out, err = proc.communicate(timeout=60)
    finally:
        proc.kill()
    assert proc.returncode == 0, err
    assert "ANSWER yes, ship" in out
    folder = store_of(tmp_path).answers_path(run)
    assert not os.path.isdir(folder) or os.listdir(folder) == []                                   # used once, then gone
    kinds = [e["kind"] for e in store_of(tmp_path)._query("SELECT kind FROM events WHERE run_id=?", (run,))]
    assert "interrupt.raised" in kinds


def test_approval_answers(tmp_path, env):
    for flags, want in ((["--approve"], "approve"), (["--reject", "too much"], "reject"), (["--edit", '{"amount": 1}'], "edit")):
        proc = start(tmp_path, env, APPROVE)
        try:
            run = _newest_waiting(tmp_path, env, "appr")
            assert motif(tmp_path, env, "answer", run, "appr", *flags).returncode == 0
            out, err = proc.communicate(timeout=60)
        finally:
            proc.kill()
        assert f"VERDICT ('{want}'" in out, (out, err)
    bad = start(tmp_path, env, APPROVE)
    try:
        run = _newest_waiting(tmp_path, env, "appr")
        refused = motif(tmp_path, env, "answer", run, "appr", "--edit", "[1, 2]")
        assert refused.returncode == 2 and "object" in refused.stderr
        assert motif(tmp_path, env, "answer", run, "appr", "--approve").returncode == 0
        bad.communicate(timeout=60)
    finally:
        bad.kill()


def _newest_waiting(tmp_path, env, key, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        done = motif(tmp_path, env, "runs", "list", "--json")
        for run in json.loads(done.stdout)["runs"] if done.returncode == 0 else []:
            if run["status"] in ("inprogress", "running", "starting"):
                seen = motif(tmp_path, env, "interrupts", run["run_id"], "--json")
                if seen.returncode == 0 and any(i["key"] == key for i in json.loads(seen.stdout)["interrupts"]):
                    return run["run_id"]
        time.sleep(0.3)
    raise AssertionError("the run never asked")


def test_unanswered_hitl_ui_suspends_after_the_time_and_resume_uses_a_waiting_answer(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(ASK)
    done = motif(tmp_path, env, "run", str(script), "--hitl", "ui", MOTIF_AI_HITL_UI_TIMEOUT_S="1")
    assert done.returncode == 7, done.stderr                                                       # suspended, resumable
    run = store_of(tmp_path).list_runs()[0]["run_id"]
    shown = motif(tmp_path, env, "interrupts", run)
    assert "ship" in shown.stdout and "motif-ai answer" in shown.stdout and "answer left" not in shown.stdout
    assert motif(tmp_path, env, "resume", run).returncode == 2                                     # still missing an answer
    assert motif(tmp_path, env, "answer", run, "ship", "--json", '"later"').returncode == 0
    listed = json.loads(motif(tmp_path, env, "interrupts", run, "--json").stdout)["interrupts"]
    assert listed[0]["answer_left"] is True
    resumed = motif(tmp_path, env, "resume", run)
    assert resumed.returncode == 0, resumed.stderr
    assert "ANSWER later" in resumed.stdout
    assert not os.path.isdir(store_of(tmp_path).answers_path(run)) or os.listdir(store_of(tmp_path).answers_path(run)) == []


def test_explicit_input_wins_over_a_waiting_answer(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(ASK)
    assert motif(tmp_path, env, "run", str(script), "--hitl", "ui", MOTIF_AI_HITL_UI_TIMEOUT_S="1").returncode == 7
    run = store_of(tmp_path).list_runs()[0]["run_id"]
    assert motif(tmp_path, env, "answer", run, "ship", "--json", '"from the mailbox"').returncode == 0
    resumed = motif(tmp_path, env, "resume", run, "--input", 'ship="from the command line"')
    assert resumed.returncode == 0 and "ANSWER from the command line" in resumed.stdout


# -- answers from the UI -------------------------------------------------------------------------
@pytest.fixture
def ui(tmp_path, env, monkeypatch):
    script = tmp_path / "app.py"
    script.write_text(ASK)
    assert motif(tmp_path, env, "run", str(script), "--hitl", "ui", MOTIF_AI_HITL_UI_TIMEOUT_S="1").returncode == 7
    run = store_of(tmp_path).list_runs()[0]["run_id"]
    monkeypatch.setenv("MOTIF_AI_DATA_DIR", env["MOTIF_AI_DATA_DIR"])
    monkeypatch.chdir(tmp_path)
    servers = []

    def make(allow):
        server = ui_server.UIServer(0, token="t" * 40, allow_answers=allow)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        servers.append(server)
        return server
    yield make, run, tmp_path, env
    for server in servers:
        server.shutdown()
        server.server_close()


def post(server, body, *, raw=None, token="t" * 40, ctype="application/json", host=None, origin=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
    data = raw if raw is not None else json.dumps(body).encode()
    headers = {"X-Motif-Token": token, "Content-Type": ctype}
    if host:
        headers["Host"] = host
    if origin:
        headers["Origin"] = origin
    conn.request("POST", "/api/answer", body=data, headers=headers)
    resp = conn.getresponse()
    out = (resp.status, json.loads(resp.read() or b"{}"))
    conn.close()
    return out


def test_the_ui_answers_only_when_allowed_and_checks_everything(ui):
    make, run, tmp_path, env = ui
    readonly = make(False)
    assert post(readonly, {"run": run, "key": "ship", "answer": "x"})[0] == 405
    server = make(True)
    ok = dict(run=run, key="ship", answer="yes")
    assert post(server, ok, token="wrong")[0] == 401
    assert post(server, ok, host="evil.example")[0] == 403
    assert post(server, ok, origin="http://evil.example")[0] == 403
    assert post(server, ok, ctype="text/plain")[0] == 415
    assert post(server, None, raw=b"not json")[0] == 400
    assert post(server, None, raw=b"[1]")[0] == 400
    assert post(server, None, raw=b"x" * (ui_server.MAX_POST + 1))[0] == 413
    assert post(server, {"run": run, "key": "nope", "answer": 1})[0] == 409
    assert post(server, {"run": run, "key": "ship"})[0] == 400
    assert post(server, {"run": "../x", "key": "ship", "answer": 1})[0] == 400
    assert not os.path.isdir(store_of(tmp_path).answers_path(run))                           # nothing written so far
    status, body = post(server, ok)
    assert status == 200 and body["ok"] is True
    assert post(server, ok)[0] == 409                                                         # the first answer won
    assert answers.read(store_of(tmp_path).answers_path(run), "ship") == ("yes", "ui")
    resumed = motif(tmp_path, env, "resume", run)
    assert resumed.returncode == 0 and "ANSWER yes" in resumed.stdout


def test_pending_view_lists_what_waits(ui):
    make, run, tmp_path, env = ui
    server = make(True)
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
    conn.request("GET", "/api/pending", headers={"X-Motif-Token": "t" * 40})
    data = json.loads(conn.getresponse().read())
    assert data["answers_allowed"] is True
    mine = [r for r in data["pending"] if r["run_id"] == run][0]
    assert mine["status"] == "suspended" and mine["interrupts"][0]["key"] == "ship"
    conn.request("GET", f"/api/run/{run}", headers={"X-Motif-Token": "t" * 40})
    assert json.loads(conn.getresponse().read())["pending"][0]["key"] == "ship"
