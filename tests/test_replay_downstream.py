"""Selective re-execution (M8c): ``replay RUN --from OP --downstream`` runs live only the ops that depend on OP;
the others are answered from the record, and their memory is put in the fork."""
from __future__ import annotations

import json
import sqlite3


from test_replay import calls, env, motif, store_of  # noqa: F401  (fixtures and helpers)

APP = '''
import asyncio, os
from motif_ai import AgentNode, CustomLLM, MemoryConfig, Workflow

def model(prompt, context=None, **kw):
    user = [m.content for m in (context or []) if m.role == "user"][-1].split("\\n")[0][:40]
    with open(os.environ["CALLS_FILE"], "a") as f:
        f.write("model:" + user.replace(" ", "_") + "\\n")
    return "r(" + user.replace(" ", "_") + ') <motif_state>{"summary": "s", "topic": "t"}</motif_state>'

wf = Workflow("fan", memory=MemoryConfig(durable=True, min_similarity=None))
for name in ("Pre", "P", "X", "Y", "Z", "Last"):
    AgentNode(wf, name, role="r", llm=CustomLLM(model))
mode = os.environ.get("MODE", "fan")

async def fan():
    pre = await wf.send_async("Pre", os.environ.get("PRE", "setup"))
    async def one():
        p = await wf.send_async("P", "plan")
        return await wf.send_async("X", "x:" + p.content)
    async def two():
        y = await wf.send_async("Y", "y fixed")
        return await wf.send_async("Z", "z:" + y.content)
    a, b = await asyncio.gather(one(), two())
    last = await wf.send_async("Last", "last:" + a.content)
    print("OUT", a.content, b.content, last.content)

async def dependent():                     # Y depends on P through a shared variable, not through a call
    shared, ready = {}, asyncio.Event()
    async def one():
        p = await wf.send_async("P", "plan")
        shared["p"] = p.content
        ready.set()
    async def two():
        await ready.wait()
        y = await wf.send_async("Y", "y:" + shared["p"])
        print("OUT", y.content)
    await asyncio.gather(one(), two())

async def chain():
    a = await wf.send_async("P", "plan")
    b = await wf.send_async("X", "x:" + a.content)
    c = await wf.send_async("Y", "y:" + b.content)
    print("OUT", c.content)

asyncio.run({"fan": fan, "dependent": dependent, "chain": chain}[mode]())
wf.close_sync()
'''


def record(tmp_path, env, **extra):
    script = tmp_path / "app.py"
    script.write_text(APP)
    done = motif(tmp_path, env, "run", str(script), **extra)
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    ops = {r["agent_id"]: r["op_id"] for r in store._query("SELECT op_id, agent_id FROM ops")}
    store.close()
    return run, ops, done.stdout


def branch_note(tmp_path, run):
    store = store_of(tmp_path)
    try:
        (row,) = [r for r in store.list_runs() if r["parent_run_id"] == run]
        return row, json.loads(row["config_json"])["replay"]
    finally:
        store.close()


def payload(done):
    """The JSON of ``replay --json``: it follows the application's own output."""
    text = done.stdout
    start = 0 if text.startswith("{") else text.index("\n{") + 1
    return json.loads(text[start:])


def agents_of(env, before=0):
    return [c.split(":", 1)[1] for c in calls(env)[before:]]


def test_only_the_ops_that_depend_on_the_changed_one_run_live(tmp_path, env):
    run, ops, out = record(tmp_path, env)
    before = len(calls(env))
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops['P']}", "--downstream", "--json",
                 "--set", "input=plan again")
    assert done.returncode == 0, done.stderr
    ran = agents_of(env, before)
    # P, then X (it follows P), then Last (its input holds X's answer): three live calls; Pre, Y, Z are recorded
    assert ran[0] == "plan_again" and ran[1].startswith("x:r(plan_again") and ran[2].startswith("last:")
    assert len(ran) == 3
    report = payload(done)["downstream"]
    assert set(report["live"]) == {ops["P"], ops["X"], ops["Last"]}
    assert ops["Y"] not in report["live"] and ops["Z"] not in report["live"] and ops["Pre"] not in report["live"]
    # Last follows the whole gather in the code but the record has no edge from the gathered calls to it: it is
    # found by its changed input (the answer of X), which is exactly the dependence that matters
    assert [late["node"] for late in report["found_by_input"]] == ["Last"] and report["skipped"] == []
    assert report["answered"] == 3
    row, note = branch_note(tmp_path, run)
    assert row["status"] == "completed" and note["mode"] == "live" and note["downstream"]["live"] == report["live"]


def test_the_memory_of_the_ops_answered_from_the_record_is_in_the_fork(tmp_path, env):
    run, ops, out = record(tmp_path, env)
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops['P']}", "--downstream", "--keep-fork",
                 "--json")
    assert done.returncode == 0, done.stderr
    forks = payload(done)["forks"]
    assert len(forks) == 1
    db = sqlite3.connect(forks[0])
    agents = {r[0] for r in db.execute("SELECT DISTINCT agent_id FROM messages")}
    # Pre (before), Y and Z (answered from the record, written after the cut) are there; P, X, Last again, live
    assert {"Pre", "P", "X", "Y", "Z", "Last"} <= agents
    per_agent = dict(db.execute("SELECT agent_id, COUNT(DISTINCT turn) FROM messages "
                                "WHERE role != 'conversation_start' GROUP BY agent_id"))
    assert all(count == 1 for count in per_agent.values()), per_agent      # no turn twice
    seqs = [r[0] for r in db.execute("SELECT seq FROM messages")]
    assert len(seqs) == len(set(seqs))
    # the independent turns' state nodes came with them
    nodes = {r[0] for r in db.execute("SELECT DISTINCT agent_id FROM nodes")}
    assert {"Y", "Z"} <= nodes
    db.close()


def test_a_sequential_chain_is_all_live_after_the_changed_op(tmp_path, env):
    run, ops, out = record(tmp_path, env, MODE="chain")
    before = len(calls(env))
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops['X']}", "--downstream", "--json",
                 MODE="chain")
    assert done.returncode == 0, done.stderr
    assert len(agents_of(env, before)) == 2                         # X and Y; P came from the record
    assert set(payload(done)["downstream"]["live"]) == {ops["X"], ops["Y"]}
    assert done.returncode == 0 and "OUT" in done.stdout


def test_an_op_the_edges_missed_runs_live_when_its_input_changes_and_is_reported(tmp_path, env):
    run, ops, out = record(tmp_path, env, MODE="dependent")
    before = len(calls(env))
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops['P']}", "--downstream", "--set",
                 "input=plan changed", "--json", MODE="dependent")
    assert done.returncode == 0, done.stderr
    report = payload(done)["downstream"]
    assert len(agents_of(env, before)) == 2                         # P, and Y by its changed input
    assert [late["node"] for late in report["found_by_input"]] == ["Y"]
    assert "differs from the record" in report["found_by_input"][0]["why"]
    assert set(report["live"]) == {ops["P"], ops["Y"]}


def test_downstream_needs_from_and_a_run_that_is_not_a_branch(tmp_path, env):
    run, ops, out = record(tmp_path, env)
    assert motif(tmp_path, env, "replay", run, "--downstream").returncode == 2
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops['P']}", "--downstream")
    assert done.returncode == 0, done.stderr
    row, _ = branch_note(tmp_path, run)
    again = motif(tmp_path, env, "replay", row["run_id"], "--from", f"op:{ops['X']}", "--downstream")
    assert again.returncode == 4 and "itself a branch" in again.stderr


def test_a_downstream_branch_does_not_disturb_replaying_the_run_it_came_from(tmp_path, env):
    run, ops, out = record(tmp_path, env)
    assert motif(tmp_path, env, "replay", run, "--from", f"op:{ops['P']}", "--downstream").returncode == 0
    before = len(calls(env))
    done = motif(tmp_path, env, "replay", run)
    assert done.returncode == 0, done.stderr
    assert len(calls(env)) == before and done.stdout == out         # recorded replay: nothing called


def test_a_change_before_the_changed_op_is_still_a_divergence(tmp_path, env):
    run, ops, out = record(tmp_path, env)
    before = len(calls(env))
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops['P']}", "--downstream", PRE="other setup")
    assert done.returncode == 4 and "differs from the recorded input" in done.stderr
    assert len(calls(env)) == before


def test_the_summary_says_what_ran_live_and_what_was_found_by_input(tmp_path, env):
    run, ops, out = record(tmp_path, env, MODE="dependent")
    done = motif(tmp_path, env, "replay", run, "--from", f"op:{ops['P']}", "--downstream", "--set",
                 "input=plan changed", MODE="dependent")
    assert done.returncode == 0, done.stderr
    assert "2 op(s) ran live; 1 found by a changed input" in done.stderr
    assert "live by input: fan:Y" in done.stderr
