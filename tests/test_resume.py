"""Resume (M6b-1, FR-RSM-01/02/03, T-RSM-01/02): a run that did not finish is continued from its
journal; nothing it finished is done again."""
from __future__ import annotations

import json
import os

import pytest

from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)

APP = '''
import os, signal, sys, time
from motif_ai import AgentNode, CustomLLM, MemoryConfig, ServiceNode, Workflow

LOG = os.environ["LOG"]
def log(what):
    with open(LOG, "a") as f:
        f.write(what + "\\n")

KILL = os.environ.get("KILL", "")          # e.g. "model:2", "after:2", "charge", "effect"
count = {"model": 0, "ops": 0}

def die():
    os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(30)                                  # delivery is asynchronous: never run on

def model(prompt, context=None, **kw):
    count["model"] += 1
    log("model " + str(prompt)[-12:].replace(chr(10), " "))
    if KILL == f"model:{count['model']}":
        die()
    return "re: " + str(prompt)[-12:].replace(chr(10), " ") + " <motif_state>" + '{"summary": "s"}' + "</motif_state>"

def charge(amount):
    log(f"charge {amount}")
    if KILL == "charge":
        die()                                       # the effect happened, the outcome is lost
    return {"paid": amount}

mem = os.environ.get("MEM") == "1"
wf = Workflow("rw", memory=MemoryConfig(durable=True, min_similarity=None) if mem else None)
AgentNode(wf, "A", role="r", llm=CustomLLM(model))
pay = ServiceNode(wf, "charge", charge, effects=True)

def step(text):
    out = wf.send("A", text)
    print("OUT", out.content, flush=True)
    count["ops"] += 1
    if KILL == f"after:{count['ops']}":
        die()

step("first")
step("second")
print("PAID", pay.execute(wf, 5), flush=True)
count["ops"] += 1
if KILL == f"after:{count['ops']}":
    die()
step(os.environ.get("THIRD", "third"))
if mem:
    wf.close_sync()
'''


@pytest.fixture
def app(tmp_path, env):
    env["LOG"] = str(tmp_path / "log.txt")
    script = tmp_path / "app.py"
    script.write_text(APP)
    return script, env


def log_of(env):
    path = env["LOG"]
    return open(path).read().splitlines() if os.path.exists(path) else []


def run_ids(tmp_path):
    store = store_of(tmp_path)
    rows = store.list_runs()
    store.close()
    return {r["run_id"]: r for r in rows}


def journal_files(tmp_path):
    return [n for n in os.listdir(tmp_path / "data" / "runs") if n.endswith(".journal")]


def killed(tmp_path, script, env, kill, **extra):
    done = motif(tmp_path, env, "run", str(script), KILL=kill, **extra)
    assert done.returncode in (-9, 137), (done.returncode, done.stderr)
    runs = run_ids(tmp_path)
    return list(runs)[0] if len(runs) == 1 else sorted(runs, key=lambda r: runs[r]["started"])[-1]


def uninterrupted(tmp_path, script, env):
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_a_completed_run_leaves_no_journal_and_cannot_be_resumed(app, tmp_path):
    script, env = app
    uninterrupted(tmp_path, script, env)
    assert journal_files(tmp_path) == []
    run = list(run_ids(tmp_path))[0]
    done = motif(tmp_path, env, "resume", run)
    assert done.returncode == 4 and "completed" in done.stderr


@pytest.mark.parametrize("kill", ["after:1", "after:2", "after:3"])
def test_a_kill_between_ops_resumes_without_repeating_anything(app, tmp_path, kill):
    """T-RSM-01 (op boundaries) and T-RSM-02: an outcome is durable the moment its result is
    returned, so a kill right after it loses nothing."""
    script, env = app
    expected = uninterrupted(tmp_path, script, env)
    full = log_of(env)
    os.unlink(env["LOG"])
    run = killed(tmp_path, script, env, kill)
    assert len(journal_files(tmp_path)) == 1
    done = motif(tmp_path, env, "resume", run)
    assert done.returncode == 0, done.stderr
    assert done.stdout == expected
    assert log_of(env) == full                    # every model call and charge happened once
    assert journal_files(tmp_path) == []          # finished: nothing to keep
    child = [r for r in run_ids(tmp_path).values() if r["parent_run_id"] == run][0]
    assert child["status"] == "completed"
    assert json.loads(child["config_json"])["replay"]["mode"] == "resume"


def test_a_kill_in_the_middle_of_a_model_call_runs_that_call_again_once(app, tmp_path):
    script, env = app
    expected = uninterrupted(tmp_path, script, env)
    full = log_of(env)
    os.unlink(env["LOG"])
    run = killed(tmp_path, script, env, "model:2")
    before = log_of(env)
    assert [l.split()[0] for l in before] == ["model", "model"]       # the second one died
    done = motif(tmp_path, env, "resume", run)
    assert done.returncode == 0, done.stderr
    assert done.stdout == expected
    after = log_of(env)[len(before):]
    assert after == full[1:]                      # the first call was not made again


def test_an_effect_with_an_unknown_outcome_is_not_repeated_unless_asked(app, tmp_path):
    script, env = app
    run = killed(tmp_path, script, env, "charge")
    before = log_of(env)
    assert before.count("charge 5") == 1
    refused = motif(tmp_path, env, "resume", run)
    assert refused.returncode == 4 and "charge" in refused.stderr and "--retry-effects" in refused.stderr
    assert log_of(env) == before                  # nothing ran
    # a refused resume leaves a run that holds the journal: that is the one to resume next
    # (test_resume_after_a_refusal_continues_the_same_journal)


def test_resume_after_a_refusal_continues_the_same_journal(app, tmp_path):
    script, env = app
    run = killed(tmp_path, script, env, "charge")
    refused = motif(tmp_path, env, "resume", run)
    assert refused.returncode == 4
    child = [r for r in run_ids(tmp_path).values() if r["parent_run_id"] == run][0]
    assert child["status"] == "failed" and len(journal_files(tmp_path)) == 1
    again = motif(tmp_path, env, "resume", child["run_id"], "--retry-effects", "charge")
    assert again.returncode == 0, again.stderr
    assert log_of(env).count("charge 5") == 2     # run again because it was asked
    assert journal_files(tmp_path) == []
    assert motif(tmp_path, env, "resume", run).returncode == 4      # already resumed


def test_a_second_crash_during_a_resume_can_be_resumed_again(app, tmp_path):
    script, env = app
    expected = uninterrupted(tmp_path, script, env)
    full = log_of(env)
    os.unlink(env["LOG"])
    run = killed(tmp_path, script, env, "after:1")
    second = motif(tmp_path, env, "resume", run, KILL="after:2")
    assert second.returncode in (-9, 137)
    # a crashed resume is found by the next start of the application
    child = sorted(run_ids(tmp_path).values(), key=lambda r: r["started"])[-1]["run_id"]
    third = motif(tmp_path, env, "resume", child)
    assert third.returncode == 0, third.stderr
    assert third.stdout == expected
    assert log_of(env) == full


def test_changed_code_resumes_and_a_changed_input_stops(app, tmp_path):
    script, env = app
    run = killed(tmp_path, script, env, "after:2")
    script.write_text(APP + "\n# a comment, as a fix would be\n")
    done = motif(tmp_path, env, "resume", run, "-p", "warn")
    assert done.returncode == 0, done.stderr
    assert "changed since the run" in done.stderr

    run2 = killed(tmp_path, script, env, "after:2")
    script.write_text(APP.replace('step("second")', 'step("changed second")'))
    diverged = motif(tmp_path, env, "resume", run2)
    assert diverged.returncode == 4 and "differs" in diverged.stderr
    child = [r for r in run_ids(tmp_path).values() if r["parent_run_id"] == run2][0]
    assert child["status"] == "failed" and len(journal_files(tmp_path)) == 1
    before = len([l for l in log_of(env) if l.startswith("model")])
    cont = motif(tmp_path, env, "resume", child["run_id"], "--from-divergence")
    assert cont.returncode == 0, cont.stderr
    assert len([l for l in log_of(env) if l.startswith("model")]) > before   # live from there


def test_resume_with_memory_uses_the_runs_own_memory(app, tmp_path):
    script, env = app
    uninterrupted(tmp_path, script, env)
    os.unlink(env["LOG"])
    mem_env = dict(env, MEM="1")
    run = killed(tmp_path, script, mem_env, "model:2", MEM="1")
    done = motif(tmp_path, mem_env, "resume", run)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert [l.split()[0] for l in lines] == ["OUT", "OUT", "PAID", "OUT"]


def test_resume_with_parallelism_on_gives_the_same_result(app, tmp_path):
    script, env = app
    expected = uninterrupted(tmp_path, script, env)
    full = log_of(env)
    os.unlink(env["LOG"])
    run = killed(tmp_path, script, env, "after:2")
    done = motif(tmp_path, env, "resume", run, "--parallelism", "on")
    assert done.returncode == 0, done.stderr
    assert done.stdout == expected and log_of(env) == full


def test_capture_refs_keeps_no_journal(app, tmp_path):
    script, env = app
    done = motif(tmp_path, env, "run", str(script), "--capture", "refs", KILL="after:1")
    assert done.returncode in (-9, 137)
    assert journal_files(tmp_path) == []
    run = list(run_ids(tmp_path))[0]
    assert motif(tmp_path, env, "resume", run).returncode == 4


def test_a_crashed_runs_ops_are_rebuilt_from_its_journal(app, tmp_path):
    script, env = app
    run = killed(tmp_path, script, env, "after:2")
    assert motif(tmp_path, env, "run", str(script)).returncode == 0     # the next start marks it
    store = store_of(tmp_path)
    states = [r["state"] for r in store._query(
        "SELECT state FROM ops WHERE run_id=? ORDER BY seq", (run,))]
    status = [r["status"] for r in store.list_runs() if r["run_id"] == run][0]
    store.close()
    assert status == "crashed" and states.count("completed") >= 2


def test_a_damaged_journal_is_refused(app, tmp_path):
    script, env = app
    run = killed(tmp_path, script, env, "after:2")
    path = tmp_path / "data" / "runs" / f"{run}.journal"
    lines = path.read_text().splitlines()
    lines[2] = lines[2][:-3] + "xyz"                  # damage a line in the middle
    path.write_text("\n".join(lines) + "\n")
    done = motif(tmp_path, env, "resume", run)
    assert done.returncode == 4 and "damaged" in done.stderr


def test_a_torn_last_line_is_dropped(app, tmp_path):
    script, env = app
    expected = uninterrupted(tmp_path, script, env)
    os.unlink(env["LOG"])
    run = killed(tmp_path, script, env, "after:2")
    path = tmp_path / "data" / "runs" / f"{run}.journal"
    with open(path, "ab") as handle:
        handle.write(b'0badc0de {"t":"I","op":"x"')       # a write the kill cut short
    done = motif(tmp_path, env, "resume", run)
    assert done.returncode == 0, done.stderr
    assert done.stdout == expected


def test_replay_does_not_hand_back_a_redacted_value(app, tmp_path):
    """M6-3 hardening: a recorded value that was masked is not the application's value."""
    script, env = app
    script.write_text(APP.replace('return "re: "', 'return os.environ["MY_API_KEY"] + " re: "'))
    env["MY_API_KEY"] = "canary-secret-value-123456"
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    run = list(run_ids(tmp_path))[0]
    done = motif(tmp_path, env, "replay", run)
    assert done.returncode == 4 and "redacted" in done.stderr
