"""Nondeterministic calls of application code (M6b-2, FR-RSM-04/05/06, T-RSM-04/05): recorded the
first time, answered on resume and replay; version gates; the gaps are named, not guessed."""
from __future__ import annotations

import ast
import json
import os
import random
import time
import uuid
from datetime import date, datetime, timezone

import pytest
from hypothesis import given, settings, strategies as st

from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)
from motif_ai import version_gate
from motif_ai.runtime import nondet, nondet_transform

APP = '''
import os, random, secrets, signal, sys, time, uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from motif_ai import ServiceNode, Workflow, version_gate

KILL = os.environ.get("KILL", "")
wf = Workflow("nd", memory=None)
echo = ServiceNode(wf, "echo", lambda x: x)

@dataclass
class Stamp:
    at: float = field(default_factory=time.time)

def show(label, value):
    print(label, value, flush=True)

def phase_one():
    show("time", time.time())
    show("ns", time.time_ns())
    show("now", datetime.now())
    show("utc", datetime.now(timezone.utc).isoformat())
    show("today", date.today())
    show("random", random.random())
    show("randint", random.randint(1, 10**9))
    show("choice", random.choice(["x", "y", "z", "w"]))
    items = list(range(10))
    random.shuffle(items)
    show("shuffle", items)
    show("sample", random.sample(range(100), 3))
    show("uuid", uuid.uuid4())
    show("stamp", Stamp().at)
    show("localtime", time.strftime("%H:%M:%S"))
    show("rng", random.Random().random())
    if os.environ.get("SECRET") == "1":
        show("token", secrets.token_hex(8))
    show("echo", echo.execute(wf, "one"))

def phase_two():
    show("time2", time.time())
    show("uuid2", uuid.uuid4())
    show("gate", version_gate("fast-path"))
    show("echo2", echo.execute(wf, "two"))

phase_one()
if KILL == "one":
    os.kill(os.getpid(), signal.SIGKILL); time.sleep(30)
phase_two()
if os.environ.get("LATE"):
    show("late", version_gate("late-feature"))
'''


@pytest.fixture
def app(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    return script, env


def run_ids(tmp_path):
    store = store_of(tmp_path)
    rows = store.list_runs()
    store.close()
    return {r["run_id"]: r for r in rows}


def note_of(tmp_path, run_id, key):
    return json.loads(run_ids(tmp_path)[run_id]["config_json"])[key]


def only_run(tmp_path):
    runs = run_ids(tmp_path)
    return sorted(runs, key=lambda r: runs[r]["started"])[-1]


def lines(text):
    return [l for l in text.splitlines() if l and not l.startswith("motif-ai")]


# -- recorded replay ---------------------------------------------------------------------------
def test_a_replay_gives_the_application_the_clock_and_random_values_of_the_run(app, tmp_path):
    script, env = app
    first = motif(tmp_path, env, "run", str(script))
    assert first.returncode == 0, first.stderr
    run = only_run(tmp_path)
    nd = note_of(tmp_path, run, "nondet")
    assert nd["exact"] and nd["recorded"] >= 15 and nd["secret"] == 0
    time.sleep(0.05)
    again = motif(tmp_path, env, "replay", run)
    assert again.returncode == 0, again.stderr
    assert lines(again.stdout)[:len(lines(first.stdout))] == lines(first.stdout)


def test_a_replay_that_makes_a_call_the_run_did_not_make_diverges(app, tmp_path):
    script, env = app
    motif(tmp_path, env, "run", str(script))
    run = only_run(tmp_path)
    script.write_text(APP.replace('show("random", random.random())', 'show("random", time.time())'))
    done = motif(tmp_path, env, "replay", run, "--force")
    assert done.returncode == 4, done.stderr
    assert "random" in done.stderr or "time" in done.stderr


# -- resume ------------------------------------------------------------------------------------
def test_a_resume_answers_the_calls_made_before_the_crash_and_runs_the_rest(app, tmp_path):
    script, env = app
    killed = motif(tmp_path, env, "run", str(script), KILL="one")
    assert killed.returncode in (-9, 137)
    run = only_run(tmp_path)
    time.sleep(0.05)
    done = motif(tmp_path, env, "resume", run)
    assert done.returncode == 0, done.stderr
    before, after = lines(killed.stdout), lines(done.stdout)
    assert after[:len(before)] == before            # every value of phase one is the one it had
    assert any(l.startswith("time2 ") for l in after)
    assert after[-1].startswith("echo2")


def test_a_resumed_run_that_dies_again_still_answers_the_first_values(app, tmp_path):
    script, env = app
    killed = motif(tmp_path, env, "run", str(script), KILL="one")
    run = only_run(tmp_path)
    second = motif(tmp_path, env, "resume", run, KILL="one")
    assert second.returncode in (-9, 137), second.stderr
    child = only_run(tmp_path)
    done = motif(tmp_path, env, "resume", child)
    assert done.returncode == 0, done.stderr
    assert lines(done.stdout)[:len(lines(killed.stdout))] == lines(killed.stdout)


def test_a_resume_of_changed_code_that_calls_something_else_stops_unless_asked(app, tmp_path):
    script, env = app
    motif(tmp_path, env, "run", str(script), KILL="one")
    run = only_run(tmp_path)
    script.write_text(APP.replace('show("random", random.random())', 'show("random", time.time())'))
    stopped = motif(tmp_path, env, "resume", run)
    assert stopped.returncode == 4, stopped.stderr
    assert "diverge" in stopped.stderr.lower() or "random" in stopped.stderr
    go = motif(tmp_path, env, "resume", run, "--from-divergence")
    assert go.returncode in (0, 4), go.stderr


# -- version gates -----------------------------------------------------------------------------
def test_a_version_gate_is_true_in_a_new_run_and_what_the_run_saw_in_a_resume(app, tmp_path):
    script, env = app
    first = motif(tmp_path, env, "run", str(script), KILL="one", LATE="")
    run = only_run(tmp_path)
    done = motif(tmp_path, env, "resume", run, LATE="1")
    assert done.returncode == 0, done.stderr
    out = lines(done.stdout)
    assert "gate False" in out                    # phase two had not run when it was killed
    assert "late False" in out                    # a gate the run never saw is False
    fresh = motif(tmp_path, env, "run", str(script), LATE="1")
    assert "gate True" in lines(fresh.stdout) and "late True" in lines(fresh.stdout)


def test_a_gate_the_run_took_stays_true_when_it_is_resumed(tmp_path, env):
    script = tmp_path / "gate.py"
    script.write_text('''
import os, signal, time
from motif_ai import version_gate
print("g", version_gate("new-path"), flush=True)
if os.environ.get("KILL"):
    os.kill(os.getpid(), signal.SIGKILL); time.sleep(30)
print("again", version_gate("new-path"), version_gate("other"), flush=True)
''')
    killed = motif(tmp_path, env, "run", str(script), KILL="1")
    run = only_run(tmp_path)
    done = motif(tmp_path, env, "resume", run)
    assert done.returncode == 0, done.stderr
    assert lines(done.stdout) == ["g True", "again True False"]


def test_version_gate_is_true_outside_a_run_and_needs_a_name():
    assert version_gate("anything") is True
    with pytest.raises(ValueError):
        version_gate("")


# -- the gaps ----------------------------------------------------------------------------------
def test_a_source_that_cannot_be_recorded_makes_the_run_inexact_and_it_is_refused(tmp_path, env):
    script = tmp_path / "gap.py"
    script.write_text('''
import os, random, signal, time
rng = random.SystemRandom()
print("x", rng.random() >= 0, flush=True)
if os.environ.get("KILL"):
    os.kill(os.getpid(), signal.SIGKILL); time.sleep(30)
''')
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    run = only_run(tmp_path)
    assert note_of(tmp_path, run, "nondet")["exact"] is False
    refused = motif(tmp_path, env, "replay", run)
    assert refused.returncode == 4 and "SystemRandom" in refused.stderr
    forced = motif(tmp_path, env, "replay", run, "--force")
    assert forced.returncode in (0, 4)
    killed = motif(tmp_path, env, "run", str(script), KILL="1")
    crashed = [r for r in run_ids(tmp_path) if r != run][0]
    refused = motif(tmp_path, env, "resume", crashed)
    assert refused.returncode == 4 and "SystemRandom" in refused.stderr


def test_the_cap_stops_recording_and_says_the_run_is_not_exact(tmp_path, env):
    script = tmp_path / "many.py"
    script.write_text("import time\nfor _ in range(20):\n    time.time()\n")
    done = motif(tmp_path, env, "run", str(script), MOTIF_AI_RUNS_NONDETERMINISM_CAP="5")
    assert done.returncode == 0, done.stderr
    nd = note_of(tmp_path, only_run(tmp_path), "nondet")
    assert nd["recorded"] == 5 and nd["exact"] is False and "capped" in nd["flags"]


def test_calls_by_more_than_one_thread_between_ops_are_not_exact(tmp_path, env):
    script = tmp_path / "threads.py"
    script.write_text('''
import threading, time
def work():
    for _ in range(3):
        time.time()
ts = [threading.Thread(target=work) for _ in range(2)]
[t.start() for t in ts]; [t.join() for t in ts]
''')
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    nd = note_of(tmp_path, only_run(tmp_path), "nondet")
    assert nd["exact"] is False and "threads" in nd["flags"]


def test_library_calls_are_counted_not_recorded(tmp_path, env):
    script = tmp_path / "lib.py"
    script.write_text("import logging, queue\nlogging.basicConfig()\nlogging.getLogger().warning('hi')\n"
                      "q = queue.Queue()\ntry:\n    q.get(timeout=0.01)\nexcept queue.Empty:\n    pass\n")
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    nd = note_of(tmp_path, only_run(tmp_path), "nondet")
    assert nd["recorded"] == 0 and nd["exact"] is True


def test_a_module_that_cannot_be_rewritten_is_a_gap(tmp_path, env, monkeypatch):
    from motif_ai.runtime.importhook import Compiler
    compiler = Compiler(None, nondet=True)
    seen = []
    compiler.on_gap = lambda path, why: seen.append(path)
    monkeypatch.setattr(nondet_transform, "transform", lambda *a, **k: 1 / 0)
    code = compiler.code_for("/x/app.py", b"from datetime import datetime\nx = datetime.now()\n")
    assert code is not None and seen == ["/x/app.py"]
    assert compiler.failed[0]["gap"] is True


# -- secrets -----------------------------------------------------------------------------------
def test_secret_values_are_not_kept_in_the_run_store_and_a_replay_refuses(app, tmp_path):
    script, env = app
    done = motif(tmp_path, env, "run", str(script), SECRET="1")
    assert done.returncode == 0, done.stderr
    token = [l for l in lines(done.stdout) if l.startswith("token ")][0].split()[1]
    run = only_run(tmp_path)
    assert note_of(tmp_path, run, "nondet")["secret"] == 1
    blob_dir = tmp_path / "data" / "runs"
    for root, _dirs, files in os.walk(tmp_path / "data"):
        for name in files:
            if name.endswith((".journal",)):
                continue
            with open(os.path.join(root, name), "rb") as handle:
                assert token.encode() not in handle.read(), name
    refused = motif(tmp_path, env, "replay", run)
    assert refused.returncode == 4 and "urandom" in refused.stderr


def test_a_secret_is_answered_from_the_journal_on_resume(tmp_path, env):
    script = tmp_path / "sec.py"
    script.write_text('''
import os, secrets, signal, time
print("t", secrets.token_hex(8), flush=True)
if os.environ.get("KILL"):
    os.kill(os.getpid(), signal.SIGKILL); time.sleep(30)
''')
    killed = motif(tmp_path, env, "run", str(script), KILL="1")
    run = only_run(tmp_path)
    done = motif(tmp_path, env, "resume", run)
    assert done.returncode == 0, done.stderr
    assert lines(done.stdout) == lines(killed.stdout)


# -- the runtime itself ------------------------------------------------------------------------
def _recorded(program):
    """Run ``program`` recording; return its results and the state."""
    state = nondet.NondetState()
    nondet.install(state)
    try:
        return program(), state
    finally:
        nondet.uninstall()


def _answered(program, state):
    answers = nondet.answers_from_blob(state.blob() or "[]")
    again = nondet.NondetState(answers=answers, gates={})
    nondet.install(again)
    try:
        return program(), again
    finally:
        nondet.uninstall()


def _every_kind():
    pool = [10, 20, 30, 40, 50]
    deck = list(range(8))
    random.shuffle(deck)
    return [time.time(), time.time_ns(), nondet.dt('s', datetime, 'now'), nondet.dt('s', datetime, 'utcnow'),
            nondet.dt('s', datetime, 'now', timezone.utc), nondet.dt('s', date, 'today'), random.random(), random.uniform(1, 2), random.randint(0, 99),
            random.randrange(0, 100, 5), random.choice(pool), random.choices(pool, k=3),
            random.sample(pool, 2), deck, random.gauss(0, 1), random.getrandbits(40),
            random.randbytes(4), uuid.uuid4(), uuid.uuid1(), random.Random().random(),
            time.strftime("%Y-%m-%d %H:%M:%S"), time.localtime(), time.ctime()]


def test_every_recorded_kind_is_answered_with_the_value_it_had():
    first, state = _recorded(_every_kind)
    assert state.note()["recorded"] >= 20 and state.exact
    time.sleep(0.01)
    second, again = _answered(_every_kind, state)
    assert second == first and again.unconsumed() == 0 and again.answered == state.count


@settings(max_examples=60, deadline=None)
@given(st.lists(st.sampled_from(["time", "now", "random", "choice", "uuid", "sample", "shuffle",
                                 "randint", "today", "ns"]), min_size=0, max_size=40))
def test_programs_that_use_the_clock_and_random_repeat_exactly(kinds):
    """T-RSM-04: any sequence of such calls, answered from its record, gives the same results."""
    def program():
        out = []
        for kind in kinds:
            if kind == "time":
                out.append(time.time())
            elif kind == "ns":
                out.append(time.time_ns())
            elif kind == "now":
                out.append(nondet.dt('s', datetime, 'now'))
            elif kind == "today":
                out.append(nondet.dt('s', date, 'today'))
            elif kind == "random":
                out.append(random.random())
            elif kind == "randint":
                out.append(random.randint(0, 10**6))
            elif kind == "choice":
                out.append(random.choice("abcdefgh"))
            elif kind == "sample":
                out.append(random.sample(range(50), 4))
            elif kind == "shuffle":
                deck = list(range(12))
                random.shuffle(deck)
                out.append(deck)
            else:
                out.append(uuid.uuid4())
        return out
    first, state = _recorded(program)
    second, _ = _answered(program, state)
    assert second == first


def test_a_different_kind_of_call_is_a_mismatch():
    _, state = _recorded(lambda: time.time())
    answers = nondet.answers_from_blob(state.blob())
    seen = []
    again = nondet.NondetState(answers=answers, on_mismatch=lambda reason, **d: seen.append(reason) or True)
    nondet.install(again)
    try:
        random.random()
    finally:
        nondet.uninstall()
    assert seen and "time.time" in seen[0]


def test_calls_inside_an_op_are_not_answered_in_order():
    state = nondet.NondetState()
    nondet.install(state)
    try:
        time.time()
        nondet.enter("op1")
        random.random()                              # made inside a service function
        nondet.leave("op1")
        time.time()
    finally:
        nondet.uninstall()
    kept = nondet.answers_from_blob(state.blob())
    assert [a["k"] for a in kept] == ["time.time", "random.random", "time.time"]
    again = nondet.NondetState(answers=kept)
    assert [a["k"] for a in again._answers] == ["time.time", "time.time"]


def test_original_functions_are_back_after_uninstall():
    before = (time.time, random.random, uuid.uuid4, os.urandom, random.Random.__init__)
    _recorded(lambda: (time.time(), random.random()))
    assert (time.time, random.random, uuid.uuid4, os.urandom, random.Random.__init__) == before


# -- the datetime rewrite ----------------------------------------------------------------------
def test_the_rewrite_changes_only_now_utcnow_and_today_calls():
    source = ("from datetime import datetime as dt\nimport datetime\n"
              "a = dt.now()\nb = datetime.datetime.utcnow()\nc = datetime.date.today()\n"
              "d = dt.now(tz=None)\ne = obj.other()\n")
    tree = ast.parse(source)
    assert nondet_transform.transform(tree, "x.py") == 4
    text = ast.unparse(tree)
    assert text.count("__motif_nd__.dt(") == 4 and "obj.other()" in text


def test_a_now_on_something_else_is_called_as_written():
    class Clock:
        def now(self, x=1):
            return ("mine", x)
    assert nondet.dt("s", Clock(), "now", 7) == ("mine", 7)
    assert isinstance(nondet.dt("s", datetime, "now"), datetime)


def test_the_loader_rewrites_datetime_calls_of_the_application(tmp_path):
    from motif_ai.runtime.importhook import Compiler
    compiler = Compiler(None, nondet=True, s1=False)
    source = b"from datetime import datetime\nstamp = datetime.now()\n"
    code = compiler.code_for(str(tmp_path / "m.py"), source)
    assert "dt" in code.co_names or any("dt" in str(c) for c in code.co_consts) or "__motif_nd__" in code.co_names
    namespace: dict = {}
    state = nondet.NondetState()
    nondet.install(state)
    try:
        exec(code, namespace)
    finally:
        nondet.uninstall()
    assert state.count == 1 and isinstance(namespace["stamp"], datetime)


def test_a_call_while_an_async_op_is_open_on_the_thread_is_not_exact():
    state = nondet.NondetState()
    nondet.install(state)
    try:
        nondet.enter("a1", True)                     # other tasks run on this thread meanwhile
        time.time()
        nondet.leave("a1")
        time.time()                                  # after it: fine
    finally:
        nondet.uninstall()
    assert "async" in state.flags and state.count == 2
