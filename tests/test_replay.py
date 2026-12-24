"""Recorded replay (M6-3, FR-REP-02, T-REP-02): the application runs again, every op answered
from the record; no model or tool is called."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from motif_ai.runtime.runstore import RunStore

APP = '''
import json, os, sys
from motif_ai import AgentNode, CustomLLM, MemoryConfig, ServiceNode, Workflow

COUNT = os.environ["CALLS_FILE"]
def bump(what):
    with open(COUNT, "a") as f:
        f.write(what + "\\n")

def model(prompt, context=None, **kw):
    bump("model")
    return "reply to " + str(prompt)[-12:]

def fetch(x, opts=None):
    bump("tool")
    return {"x": x, "pair": (1, 2), "tags": {"a", "b"}}

def boom(x):
    bump("boom")
    raise ValueError("bad " + str(x))

wf = Workflow("w", memory=None)
AgentNode(wf, "A", role="r", llm=CustomLLM(model))
fetch_node = ServiceNode(wf, "fetch", fetch)
boom_node = ServiceNode(wf, "boom", boom)
topic = os.environ.get("TOPIC", "steel")
out = wf.send("A", "tell me about " + topic)
print("OUT", out.content)
got = fetch_node.execute(wf, topic, opts={"k": 1})
print("GOT", sorted(got["tags"]), got["pair"])
try:
    boom_node.execute(wf, topic)
except ValueError as exc:
    print("CAUGHT", exc)
chunks = list(wf.stream("A", "again " + topic))
print("STREAM", "".join(chunks))
sys.exit(int(os.environ.get("EXIT", "0")))
'''


@pytest.fixture
def env(tmp_path):
    return dict(os.environ, MOTIF_AI_DATA_DIR=str(tmp_path / "data"),
                CALLS_FILE=str(tmp_path / "calls.txt"))


def motif(tmp_path, env, *args, **extra):
    return subprocess.run([sys.executable, "-m", "motif_ai", *args], capture_output=True,
                          text=True, env=dict(env, **extra), cwd=str(tmp_path))


def calls(env):
    path = env["CALLS_FILE"]
    return open(path).read().split() if os.path.exists(path) else []


def store_of(tmp_path):
    runs = tmp_path / "data" / "runs"
    path = [str(runs / n) for n in os.listdir(runs) if n.endswith(".db")][0]
    return RunStore(path, create=False)


@pytest.fixture
def recorded_run(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    store.close()
    return script, run


def test_replay_makes_no_model_or_tool_calls_and_gives_the_same_output(tmp_path, env, recorded_run):
    script, run = recorded_run
    first_out = motif(tmp_path, env, "run", str(script)).stdout     # a second recording, for comparison
    assert calls(env).count("model") == 4 and calls(env).count("tool") == 2
    before = len(calls(env))
    done = motif(tmp_path, env, "replay", run)
    assert done.returncode == 0, done.stderr
    assert len(calls(env)) == before                        # nothing was called (T-REP-02)
    assert done.stdout == first_out                         # the same output, incl. tuple/set/error
    assert "CAUGHT bad steel" in done.stdout
    store = store_of(tmp_path)
    rows = [r for r in store.list_runs() if r["parent_run_id"] == run]
    assert len(rows) == 1 and rows[0]["status"] == "replayed" and rows[0]["branch_id"] is None
    assert json.loads(rows[0]["config_json"])["replay"]["answered"] == 4
    store.close()


def test_replay_exits_with_the_applications_status(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    assert motif(tmp_path, env, "run", str(script), EXIT="3").returncode == 3
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    store.close()
    done = motif(tmp_path, env, "replay", run, EXIT="3")
    assert done.returncode == 3, done.stderr


def test_a_changed_input_diverges_and_is_kept_as_a_branch(tmp_path, env, recorded_run):
    script, run = recorded_run
    done = motif(tmp_path, env, "replay", run, "--force", TOPIC="copper")
    assert done.returncode == 4
    assert "replay diverged" in done.stderr and "input differs" in done.stderr
    assert "steel" in done.stderr and "copper" in done.stderr
    store = store_of(tmp_path)
    rows = [r for r in store.list_runs() if r["parent_run_id"] == run]
    assert rows[0]["status"] == "diverged" and rows[0]["branch_id"]
    note = json.loads(rows[0]["config_json"])["replay"]
    assert note["report"]["workflow_id"] == "w" and note["report"]["position"] == 0
    store.close()
    again = motif(tmp_path, env, "replay", run, "--force", "--json", TOPIC="copper")
    doc = json.loads(again.stdout)
    assert doc["status"] == "diverged" and doc["report"]["matches_branch"]


def test_a_modified_script_is_refused_unless_forced(tmp_path, env, recorded_run):
    script, run = recorded_run
    script.write_text(APP + "\n# edited\n")
    done = motif(tmp_path, env, "replay", run)
    assert done.returncode == 4 and "changed since the run" in done.stderr and "--force" in done.stderr
    forced = motif(tmp_path, env, "replay", run, "--force")
    assert forced.returncode == 0, forced.stderr             # a comment changes no call


def test_an_extra_call_is_a_divergence(tmp_path, env, recorded_run):
    script, run = recorded_run
    script.write_text(APP.replace("sys.exit(", "wf.send('A', 'one more')\nsys.exit("))
    done = motif(tmp_path, env, "replay", run, "--force")
    assert done.returncode == 4 and "never made" in done.stderr


def test_a_missing_call_is_a_divergence(tmp_path, env, recorded_run):
    script, run = recorded_run
    script.write_text(APP.replace('chunks = list(wf.stream("A", "again " + topic))', "chunks = []"))
    done = motif(tmp_path, env, "replay", run, "--force")
    assert done.returncode == 4 and "before issuing 1 recorded op" in done.stderr


def test_a_refs_run_cannot_be_replayed(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    assert motif(tmp_path, env, "run", str(script), "--capture", "refs").returncode == 0
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    store.close()
    done = motif(tmp_path, env, "replay", run)
    assert done.returncode == 4 and "capture=refs" in done.stderr


def test_unknown_run_is_a_usage_error(tmp_path, env):
    done = motif(tmp_path, env, "replay", "nope")
    assert done.returncode == 2


def test_outbound_connections_are_refused_during_a_replay(tmp_path, env):
    app = APP.replace("sys.exit(", '''import socket
try:
    socket.create_connection(("203.0.113.9", 9), timeout=1)
except ConnectionError as exc:
    print("BLOCKED", type(exc).__name__)
except OSError as exc:
    print("OSERR", type(exc).__name__)
sys.exit(''')
    script = tmp_path / "app.py"
    script.write_text(app)
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    store.close()
    done = motif(tmp_path, env, "replay", run)
    assert "BLOCKED ReplayNetworkBlocked" in done.stdout and done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    row = [r for r in store.list_runs() if r["parent_run_id"] == run][0]
    assert json.loads(row["config_json"])["replay"]["blocked_network"]
    store.close()


ASYNC_APP = '''
import asyncio, os
from motif_ai import AgentNode, CustomLLM, ServiceNode, Workflow

def bump(what):
    with open(os.environ["CALLS_FILE"], "a") as f:
        f.write(what + "\\n")

def model(prompt, context=None, **kw):
    bump("model")
    return "ok " + str(prompt)[-6:]

async def lookup(x):
    bump("tool")
    return b"bytes-" + x.encode()

wf = Workflow("aw", memory=None)
AgentNode(wf, "A", role="r", llm=CustomLLM(model))
node = ServiceNode(wf, "lookup", lookup)

async def main():
    a = await wf.send_async("A", "one")
    b = await node.execute_async(wf, "two")
    pieces = [p async for p in wf.stream_async("A", "three")]
    print("RESULT", a.content, b, "".join(pieces))
asyncio.run(main())
'''


def test_async_calls_replay_from_the_record(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(ASYNC_APP)
    first = motif(tmp_path, env, "run", str(script))
    assert first.returncode == 0, first.stderr
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    store.close()
    before = len(calls(env))
    done = motif(tmp_path, env, "replay", run)
    assert done.returncode == 0, done.stderr
    assert len(calls(env)) == before and done.stdout == first.stdout
    assert "bytes-two" in done.stdout


MEMORY_APP = '''
import os
from motif_ai import AgentNode, CustomLLM, MemoryConfig, Workflow

def model(prompt, context=None, **kw):
    with open(os.environ["CALLS_FILE"], "a") as f:
        f.write("model\\n")
    return "noted <motif_state>" + '{"summary": "s", "topic": "steel"}' + "</motif_state>"

wf = Workflow("mw", memory=MemoryConfig(durable=True, min_similarity=None))
AgentNode(wf, "A", role="r", llm=CustomLLM(model))
wf.remember("A", "note", "kept by the application")
print("REPLY", wf.send("A", "remember the steel tariff").content)
wf.close_sync()
'''


def test_replay_writes_to_a_copy_of_memory_and_leaves_the_original(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(MEMORY_APP)
    first = motif(tmp_path, env, "run", str(script))
    assert first.returncode == 0, first.stderr
    store = store_of(tmp_path)
    run = store.list_runs()[0]["run_id"]
    store.close()

    def snapshot():
        out = {}
        for root, _, files in os.walk(tmp_path / "data"):
            for n in files:
                if n.endswith(".db") and "runs" not in root:
                    out[n] = os.path.getsize(os.path.join(root, n))
        return out
    before = snapshot()
    assert before, "the run should have made a durable memory file"
    done = motif(tmp_path, env, "replay", run)
    assert done.returncode == 0, done.stderr
    assert done.stdout == first.stdout and len(calls(env)) == 1
    assert snapshot() == before                              # no fork left behind, source untouched
    kept = motif(tmp_path, env, "replay", run, "--keep-fork")
    assert kept.returncode == 0, kept.stderr
    after = snapshot()
    assert len(after) == len(before) + 1 and any("~fork~" in n for n in after)
