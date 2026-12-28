"""M7b-7b: feedback on ops (code and CLI), sessions across runs with replays marked."""
from __future__ import annotations

import json

import pytest

import motif_ai
from motif_ai.events import check_feedback
from motif_ai.runtime.sessions import list_sessions, runs_of_session
from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)

APP = '''
import motif_ai
from motif_ai import AgentNode, CustomLLM, ServiceNode, Workflow

def model(prompt, context=None, **kw):
    motif_ai.annotate(session="s-42")
    motif_ai.feedback("helpful", 1, comment="solved it, Bearer abcdefgh12345678")
    return "answer"

def double(x):
    motif_ai.feedback("size", 2.5)
    return x * 2

wf = Workflow("w")
AgentNode(wf, "A", role="Helper.", llm=CustomLLM(model))
print("OUT", wf.send("A", "hello").content)
print("OUT", ServiceNode(wf, "S", double).execute(wf, 4))
motif_ai.feedback("outside", 1)                       # not in an op: ignored
wf.close_sync()
'''


def test_check_feedback_rules():
    assert check_feedback("k", 1, None) == 1.0
    assert check_feedback("k", None, "text") is None
    for args in (("bad key", 1, None), ("k", True, None), ("k", float("nan"), None), ("k", "x", None),
                 ("k", None, None), ("k", None, ""), ("k", 1, 5), ("k", 1, "x" * 2001)):
        with pytest.raises(ValueError):
            check_feedback(*args)


def test_feedback_outside_runtime_is_ignored_but_validated():
    motif_ai.feedback("k", 1)
    with pytest.raises(ValueError):
        motif_ai.feedback("bad key", 1)


@pytest.fixture
def recorded(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    return store, store.list_runs()[0]["run_id"]


def test_code_feedback_is_recorded_redacted_and_shown(tmp_path, env, recorded):
    store, run_id = recorded
    given = store.feedback_of(run_id)
    assert sorted(f["key"] for f in given) == ["helpful", "size"]
    helpful = next(f for f in given if f["key"] == "helpful")
    assert helpful["score"] == 1.0 and helpful["source"] == "code"
    assert "abcdefgh12345678" not in helpful["comment"]                  # redacted like the rest of the record
    kinds = [e["kind"] for e in store._query("SELECT kind FROM events WHERE run_id=?", (run_id,))]
    assert kinds.count("feedback") == 2
    op = helpful["op_id"]
    done = motif(tmp_path, env, "inspect", run_id, "--op", op)
    assert done.returncode == 0 and "feedback  helpful 1" in done.stdout


def test_cli_feedback_on_a_finished_run(tmp_path, env, recorded):
    store, run_id = recorded
    op = store.feedback_of(run_id)[0]["op_id"]
    done = motif(tmp_path, env, "feedback", run_id, op[:10], "--key", "rating", "--score", "0",
                 "--comment", "wrong plan", "--json")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["score"] == 0.0
    mine = [f for f in store.feedback_of(run_id, op) if f["source"] == "cli"]
    assert len(mine) == 1 and mine[0]["comment"] == "wrong plan"
    bad = motif(tmp_path, env, "feedback", run_id, op, "--key", "bad key", "--score", "1")
    assert bad.returncode == 2
    none = motif(tmp_path, env, "feedback", run_id, op)
    assert none.returncode == 2 and "score or a comment" in none.stderr


def test_old_store_is_migrated_by_first_feedback(tmp_path, env, recorded):
    store, run_id = recorded
    store._conn.execute("DROP TABLE feedback")
    assert store.feedback_of(run_id) == []                        # an older store reads as empty
    op = store._query("SELECT op_id FROM ops WHERE run_id=?", (run_id,))[0]["op_id"]
    store.add_feedback(run_id, op, "k", 1.0, None)
    assert len(store.feedback_of(run_id)) == 1


def test_sessions_group_runs_and_mark_replays(tmp_path, env, recorded):
    store, run_id = recorded
    done = motif(tmp_path, env, "replay", run_id)
    assert done.returncode == 0, done.stderr
    found = list_sessions(store)
    mine = next(e for e in found if e["session"] == "s-42")
    assert len(mine["runs"]) == 2
    assert [r["replay_of"] for r in mine["runs"]].count(run_id) == 1
    assert sorted(runs_of_session(store, "s-42")) == sorted(r["run_id"] for r in mine["runs"])
    shown = motif(tmp_path, env, "sessions", "--session", "s-42")
    assert shown.returncode == 0 and f"replay of {run_id}" in shown.stdout
    listed = motif(tmp_path, env, "sessions", "--json")
    assert any(e["session"] == "s-42" for e in json.loads(listed.stdout)["sessions"])
    only = motif(tmp_path, env, "runs", "list", "--session", "s-42", "--json")
    assert len(json.loads(only.stdout)["runs"]) == 2
    none = motif(tmp_path, env, "runs", "list", "--session", "nobody", "--json")
    assert json.loads(none.stdout)["runs"] == []
    gone = motif(tmp_path, env, "sessions", "--session", "nobody")
    assert gone.returncode == 2


def test_trace_of_one_session(tmp_path, env, recorded):
    store, run_id = recorded
    ops = len(store._query("SELECT op_id FROM ops WHERE run_id=?", (run_id,)))
    full = motif(tmp_path, env, "trace", run_id)
    only = motif(tmp_path, env, "trace", run_id, "--session", "s-42")
    assert full.returncode == 0 and only.returncode == 0
    assert full.stdout.count("op:") == ops and only.stdout.count("op:") == 1
