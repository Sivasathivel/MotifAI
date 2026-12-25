"""Live and modified replay (M6-4a, FR-REP-03/05): the ops before the start of the live part are
answered from the record, the rest run for real against a copy of memory as it was there."""
from __future__ import annotations

import json
import os

import pytest

from test_replay import calls, env, motif, store_of  # noqa: F401  (fixtures and helpers)

APP = '''
import os, sys
from motif_ai import AgentNode, CustomLLM, MemoryConfig, Workflow

def model(prompt, context=None, **kw):
    with open(os.environ["CALLS_FILE"], "a") as f:
        f.write("model:" + str(prompt)[-20:].replace("\\n", " ").replace(" ", "_") + "\\n")
    seen = len(context or [])
    return f"answer{seen} <motif_state>" + '{"summary": "s", "topic": "t"}' + "</motif_state>"

mem = os.environ.get("MEM") == "1"
wf = Workflow("lw", memory=MemoryConfig(durable=True, min_similarity=None) if mem else None)
AgentNode(wf, "A", role="r", llm=CustomLLM(model))
for text in ["one", "two", os.environ.get("THIRD", "three")]:
    print("OUT", wf.send("A", text).content)
if mem:
    wf.close_sync()
'''


ORIGINAL = {}


def record(tmp_path, env, **extra):
    script = tmp_path / "app.py"
    script.write_text(APP)
    done = motif(tmp_path, env, "run", str(script), **extra)
    assert done.returncode == 0, done.stderr
    ORIGINAL[str(tmp_path)] = done.stdout
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    ops = [r["op_id"] for r in store._query("SELECT op_id FROM ops ORDER BY seq")]
    store.close()
    return script, run, ops


def branches(tmp_path, run):
    store = store_of(tmp_path)
    rows = [r for r in store.list_runs() if r["parent_run_id"] == run]
    store.close()
    return rows


def test_live_from_an_op_answers_before_and_runs_after(tmp_path, env):
    script, run, ops = record(tmp_path, env)
    before = calls(env)
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[1]}")
    assert done.returncode == 0, done.stderr
    new = calls(env)[len(before):]
    assert len(new) == 2 and all(c.startswith("model:") for c in new)     # turns two and three
    # the live agent saw the recorded first exchange as its history, so it answers as it did
    assert done.stdout == ORIGINAL[str(tmp_path)]
    assert "live from lw:A" in done.stderr
    (row,) = branches(tmp_path, run)
    assert row["status"] == "completed" and row["branch_id"]
    note = json.loads(row["config_json"])
    assert note["replay"]["mode"] == "live" and note["replay"]["from"]["position"] == 1
    store = store_of(tmp_path)
    assert len(store._query("SELECT * FROM ops WHERE run_id=?", (row["run_id"],))) == 2
    store.close()


def test_set_input_and_system_prompt_change_the_op_the_live_part_starts_at(tmp_path, env):
    script, run, ops = record(tmp_path, env)
    before = len(calls(env))
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[1]}", "--set",
                 "input=changed question", "--set", "system_prompt=be brief")
    assert done.returncode == 0, done.stderr
    assert any("changed_question" in c for c in calls(env)[before:])
    (row,) = branches(tmp_path, run)
    sets = json.loads(row["config_json"])["replay"]["sets"]
    assert sets == {"input": "changed question", "system_prompt": "be brief"}


def test_set_needs_from_and_rejects_unknown_keys(tmp_path, env):
    script, run, ops = record(tmp_path, env)
    assert motif(tmp_path, env, "replay", run, "--set", "input=x").returncode == 2
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[1]}", "--set", "color=red")
    assert done.returncode == 4 and "not an override" in done.stderr
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[1]}", "--set", "model=gpt-x")
    assert done.returncode == 4 and "no model setting" in done.stderr


def test_live_from_the_first_divergence(tmp_path, env):
    script, run, ops = record(tmp_path, env)
    before = len(calls(env))
    done = motif(tmp_path, env, "replay", run, "--live", THIRD="a different third")
    assert done.returncode == 0, done.stderr
    assert len(calls(env)) == before + 1 and "a_different_third" in calls(env)[-1]
    (row,) = branches(tmp_path, run)
    info = json.loads(row["config_json"])["replay"]
    assert info["from"]["why"] == "divergence" and info["from"]["position"] == 2
    assert "differs" in info["from"]["divergence"]["reason"]


def test_unknown_or_ambiguous_from_is_refused(tmp_path, env):
    script, run, ops = record(tmp_path, env)
    assert motif(tmp_path, env, "replay", run, "--from", "op:nope").returncode == 4
    done = motif(tmp_path, env, "replay", run, "--from", "A:9")
    assert done.returncode == 4


def memory_rows(tmp_path):
    """Every row of the history tables of every memory file (not the run store).  Embedding chunks
    are derived data that opening a store fills in for messages the run had not embedded yet, as
    any open of it does; they are not history."""
    import sqlite3
    out = {}
    for root, _, files in os.walk(tmp_path / "data"):
        for name in files:
            if name.endswith(".db") and "runs" not in root:
                con = sqlite3.connect(f"file:{os.path.join(root, name)}?mode=ro", uri=True)
                tables = [t for (t,) in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                    "AND name NOT LIKE '%vec%' AND name NOT LIKE '%fts%' AND name NOT LIKE '%chunk%'")]
                out[name] = {t: con.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
                             for t in tables}
                con.close()
    return out


@pytest.mark.parametrize("start", [1, 2])
def test_the_source_memory_is_untouched_and_the_live_part_sees_it_as_it_was(tmp_path, env, start):
    script, run, ops = record(tmp_path, env, MEM="1")
    before = memory_rows(tmp_path)
    assert before and any(rows for tables in before.values() for rows in tables.values())
    seen = len(calls(env))
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[start]}", MEM="1")
    assert done.returncode == 0, done.stderr
    assert len(calls(env)) == seen + 3 - start
    assert memory_rows(tmp_path) == before             # FR-REP-05: the original is unchanged
    assert done.stdout == ORIGINAL[str(tmp_path)]      # it saw the memory as the run did
    (row,) = branches(tmp_path, run)
    assert row["status"] == "completed"


def test_replaying_the_branch_follows_it_and_a_second_branch_is_chosen_by_input(tmp_path, env):
    script, run, ops = record(tmp_path, env)
    first = motif(tmp_path, env, "replay", run, "--from", f"op:{ops[2]}", "--set",
                  "input=branch alpha")
    assert first.returncode == 0, first.stderr
    n = len(calls(env))
    # the same application, now sending what the branch sent: the run's branch is followed
    done = motif(tmp_path, env, "replay", run, THIRD="branch alpha")
    assert done.returncode == 0, done.stderr
    assert len(calls(env)) == n                          # nothing called: answered from the branch
    assert done.stdout.splitlines()[-1] == first.stdout.splitlines()[-1]
    # the run's own input still follows the run
    assert motif(tmp_path, env, "replay", run).returncode == 0
    # an input neither knows is a divergence at that call
    other = motif(tmp_path, env, "replay", run, THIRD="never seen")
    assert other.returncode == 4 and "differs" in other.stderr
    # two branches with the same input: the replay stops and lists them
    assert motif(tmp_path, env, "replay", run, "--from", f"op:{ops[2]}", "--set",
                 "input=branch alpha").returncode == 0
    amb = motif(tmp_path, env, "replay", run, THIRD="branch alpha")
    assert amb.returncode == 4 and "--branch" in amb.stderr
    ids = [r["run_id"] for r in branches(tmp_path, run) if
           json.loads(r["config_json"])["replay"]["mode"] == "live"]
    chosen = motif(tmp_path, env, "replay", run, "--branch", ids[0], THIRD="branch alpha")
    assert chosen.returncode == 0, chosen.stderr
    assert motif(tmp_path, env, "replay", run, "--branch", "nope").returncode == 4
