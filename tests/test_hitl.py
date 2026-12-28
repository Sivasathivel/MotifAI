"""Interrupts and guardrail escalation under the runtime (M6c-1, FR-HITL-01/03/04/07, FR-GRD-02,
T-HITL-01/03): the run suspends, says what it waits for, and resumes without redoing anything."""
from __future__ import annotations

import json
import os

import pytest

from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)

APP = '''
import os, sys
from motif_ai import AgentNode, CustomLLM, HumanRejectedError, ServiceNode, Workflow, interrupt

LOG = os.environ["LOG"]
def log(what):
    with open(LOG, "a") as f:
        f.write(what + "\\n")

def model(prompt, context=None, **kw):
    log("model " + str(prompt)[-14:].replace(chr(10), " "))
    return "reply to " + str(prompt)[-14:].replace(chr(10), " ")

wf = Workflow("h", memory=None)
AgentNode(wf, "A", role="r", llm=CustomLLM(model))
ServiceNode(wf, "pay", lambda x: (log("pay " + str(x)) or {"paid": x}), effects=True)

print("A", wf.send("A", "first").content, flush=True)
print("PAID", wf.call("pay", 1), flush=True)
mode = os.environ.get("MODE", "one")
if mode == "one":
    answer = interrupt({"question": "refund 500?"}, key="refund")
    print("ANSWER", answer, flush=True)
elif mode == "two":
    import threading
    def ask(key):
        try:
            print("GOT", key, interrupt({"k": key}, key=key), flush=True)
        except HumanRejectedError as exc:
            print("REJECTED", key, flush=True)
    ts = [threading.Thread(target=ask, args=(k,)) for k in ("a", "b")]
    [t.start() for t in ts]; [t.join() for t in ts]
elif mode == "auto":
    print("ANSWER", interrupt("no key"), interrupt("second"), flush=True)
print("PAID", wf.call("pay", 2), flush=True)
print("B", wf.send("A", "second").content, flush=True)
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


def runs(tmp_path):
    store = store_of(tmp_path)
    rows = store.list_runs()
    store.close()
    return sorted(rows, key=lambda r: r["started"])


def lines(text):
    return [l for l in text.splitlines() if l]


def test_an_interrupt_suspends_the_run_and_resume_continues_it(app, tmp_path):
    script, env = app
    first = motif(tmp_path, env, "run", str(script))
    assert first.returncode == 7, first.stderr
    run = runs(tmp_path)[-1]
    assert run["status"] == "suspended" and run["exit_code"] == 7
    assert "ANSWER" not in first.stdout
    before = log_of(env)
    listing = motif(tmp_path, env, "interrupts", run["run_id"], "--json")
    pending = json.loads(listing.stdout)["interrupts"]
    assert [p["key"] for p in pending] == ["refund"]
    assert pending[0]["payload"] == {"question": "refund 500?"}
    # nothing is supplied: resume refuses and says what is missing
    refused = motif(tmp_path, env, "resume", run["run_id"])
    assert refused.returncode == 2 and "refund" in refused.stderr
    done = motif(tmp_path, env, "resume", run["run_id"], "--input", 'refund={"approved": true}')
    assert done.returncode == 0, done.stderr
    assert "ANSWER {'approved': True}" in done.stdout
    after = log_of(env)[len(before):]
    assert len(after) == 2 and after[0] == "pay 2" and after[1].startswith("model")
    assert log_of(env).count("pay 1") == 1                                   # nothing was redone
    assert len([l for l in log_of(env) if l.startswith("model")]) == 2       # one call per question
    assert not [f for f in os.listdir(tmp_path / "data" / "runs") if f.endswith(".journal")]


def test_an_answer_given_up_front_does_not_suspend(app, tmp_path):
    script, env = app
    done = motif(tmp_path, env, "run", str(script), "--input", 'refund="yes"')
    assert done.returncode == 0, done.stderr
    assert "ANSWER yes" in done.stdout


def test_the_answers_of_a_finished_run_are_replayed_from_its_record(app, tmp_path):
    script, env = app
    motif(tmp_path, env, "run", str(script), "--input", 'refund="yes"')
    run = runs(tmp_path)[-1]
    calls = len(log_of(env))
    again = motif(tmp_path, env, "replay", run["run_id"])
    assert again.returncode == 0, again.stderr
    assert "ANSWER yes" in again.stdout and len(log_of(env)) == calls


def test_every_pending_interrupt_needs_an_answer_or_a_rejection(app, tmp_path):
    script, env = app
    first = motif(tmp_path, env, "run", str(script), MODE="two")
    assert first.returncode == 7, first.stderr
    run = runs(tmp_path)[-1]
    pending = json.loads(motif(tmp_path, env, "interrupts", run["run_id"], "--json").stdout)["interrupts"]
    assert sorted(p["key"] for p in pending) == ["a", "b"]
    partial = motif(tmp_path, env, "resume", run["run_id"], "--input", "a=1", MODE="two")
    assert partial.returncode == 2 and "b" in partial.stderr
    done = motif(tmp_path, env, "resume", run["run_id"], "--input", "a=1", "--reject-rest", MODE="two")
    assert done.returncode == 0, done.stderr
    assert "GOT a 1" in done.stdout and "REJECTED b" in done.stdout


def test_interrupts_without_a_key_are_numbered_in_order(app, tmp_path):
    script, env = app
    first = motif(tmp_path, env, "run", str(script), MODE="auto")
    run = runs(tmp_path)[-1]
    pending = json.loads(motif(tmp_path, env, "interrupts", run["run_id"], "--json").stdout)["interrupts"]
    assert [p["key"] for p in pending] == ["interrupt:1"]
    second = motif(tmp_path, env, "resume", run["run_id"], "--input", 'interrupt:1="x"', MODE="auto")
    assert second.returncode == 7, second.stderr             # the second one is waiting now
    child = runs(tmp_path)[-1]
    done = motif(tmp_path, env, "resume", child["run_id"], "--input", 'interrupt:2="y"', MODE="auto")
    assert done.returncode == 0, done.stderr
    assert "ANSWER x y" in done.stdout


def test_a_bad_input_is_a_usage_error(app, tmp_path):
    script, env = app
    assert motif(tmp_path, env, "run", str(script), "--input", "nokey").returncode == 2
    assert motif(tmp_path, env, "run", str(script), "--input", "k=notjson").returncode == 2


def test_hitl_ui_waits_for_an_answer_then_suspends(app, tmp_path):
    """``--hitl ui`` (M7c-3) waits for an answer in the run's mailbox; with none it suspends after the time."""
    script, env = app
    done = motif(tmp_path, env, "run", str(script), "--hitl", "ui", MOTIF_AI_HITL_UI_TIMEOUT_S="1")
    assert done.returncode == 7                                                  # suspended: resumable, nothing lost


# -- guardrails under the runtime -------------------------------------------------------------------
GUARDED = '''
import os
from motif_ai import AgentNode, CustomLLM, Escalate, GuardBlockedError, HumanRejectedError, Workflow

LOG = os.environ["LOG"]
def model(prompt, context=None, **kw):
    open(LOG, "a").write("model " + str(prompt)[-30:].replace(chr(10), " ") + "\\n")
    return "reply"

def review(ctx):
    return Escalate({"why": "needs a look"}) if "wire" in ctx.value else None

wf = Workflow("gw", memory=None, guardrails={"input_guardrails": [{"type": "regex_deny", "patterns": ["badword"]}]})
AgentNode(wf, "A", role="r", llm=CustomLLM(model), guardrails={"input_guardrails": [review]})
for text in ("hello", "badword here", "wire the money"):
    try:
        print("OK", wf.send("A", text).content, flush=True)
    except GuardBlockedError as exc:
        print("BLOCKED", exc.guard, flush=True)
    except HumanRejectedError:
        print("REJECTED", flush=True)
'''


@pytest.fixture
def guarded(tmp_path, env):
    env["LOG"] = str(tmp_path / "log.txt")
    script = tmp_path / "guarded.py"
    script.write_text(GUARDED)
    return script, env


def test_guard_decisions_are_ops_of_the_run(guarded, tmp_path):
    script, env = guarded
    done = motif(tmp_path, env, "run", str(script), "--input",
                 'guardrail:A:input:agent:A.0:1={"action": "approve"}')
    assert done.returncode in (0, 7), done.stderr
    run = runs(tmp_path)[-1]
    store = store_of(tmp_path)
    nodes = [r["node_id"] for r in store._query("SELECT node_id FROM ops WHERE run_id=?", (run["run_id"],))]
    store.close()
    assert any(n.startswith("guard:A:input:workflow.0") for n in nodes)
    assert any(n.startswith("guard:A:input:agent:A.0") for n in nodes)


def test_an_escalation_suspends_and_a_person_can_edit_the_input(guarded, tmp_path):
    script, env = guarded
    first = motif(tmp_path, env, "run", str(script))
    assert first.returncode == 7, first.stderr
    assert "OK reply" in first.stdout and "BLOCKED workflow.0" in first.stdout
    run = runs(tmp_path)[-1]
    pending = json.loads(motif(tmp_path, env, "interrupts", run["run_id"], "--json").stdout)["interrupts"]
    assert len(pending) == 1 and pending[0]["payload"]["escalation"] == {"why": "needs a look"}
    key = pending[0]["key"]
    done = motif(tmp_path, env, "resume", run["run_id"], "--input",
                 key + '={"action": "edit", "value": "send a letter"}')
    assert done.returncode == 0, done.stderr
    assert [l for l in log_of(env) if "send a letter" in l]
    assert not [l for l in log_of(env) if "wire the money" in l]       # the model never saw the original


def test_a_person_can_reject_an_escalation(guarded, tmp_path):
    script, env = guarded
    motif(tmp_path, env, "run", str(script))
    run = runs(tmp_path)[-1]
    key = json.loads(motif(tmp_path, env, "interrupts", run["run_id"], "--json").stdout)["interrupts"][0]["key"]
    done = motif(tmp_path, env, "resume", run["run_id"], "--input", key + '="reject"')
    assert done.returncode == 0 and "REJECTED" in done.stdout


def test_forcing_the_run_on_is_recorded(guarded, tmp_path):
    script, env = guarded
    done = motif(tmp_path, env, "run", str(script), "--override-guardrails")
    assert done.returncode == 0, done.stderr
    assert "BLOCKED" not in done.stdout and done.stdout.count("OK reply") == 3
    run = runs(tmp_path)[-1]
    store = store_of(tmp_path)
    outputs = [r["outputs"] for r in store._query(
        "SELECT outputs FROM service_io WHERE run_id=? AND node_id LIKE 'guard:%'", (run["run_id"],))]
    store.close()
    assert any("overridden" in (o or "") for o in outputs)


def test_guardrails_from_the_configuration_apply_to_the_whole_application(tmp_path, env):
    (tmp_path / "motif-ai.toml").write_text(
        'schema = 1\n[guardrails]\nprompt = ["Be brief."]\n'
        'input_guardrails = [{type = "regex_deny", patterns = ["forbidden"]}]\n')
    script = tmp_path / "plain.py"
    script.write_text("""
from motif_ai import AgentNode, CustomLLM, GuardBlockedError, Workflow
wf = Workflow("p", memory=None)
AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **k: "fine"))
print("PROMPT", "Be brief." in wf.nodes["A"].system_prompt)
try:
    wf.send("A", "a forbidden thing")
except GuardBlockedError as exc:
    print("BLOCKED", exc.guard)
""")
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    assert "PROMPT True" in done.stdout and "BLOCKED config.0" in done.stdout


def test_agent_os_guardrails_come_first_and_cannot_be_overridden(tmp_path, env):
    script = tmp_path / "aos.py"
    script.write_text("""
from motif_ai import AgentNode, CustomLLM, GuardBlockedError, Workflow
wf = Workflow("p", memory=None)
AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **k: "fine"))
try:
    wf.send("A", "a forbidden thing")
except GuardBlockedError as exc:
    print("BLOCKED", exc.guard)
""")
    policy = json.dumps({"input_guardrails": [{"type": "regex_deny", "patterns": ["forbidden"]}]})
    done = motif(tmp_path, env, "run", str(script), "--override-guardrails",
                 MOTIF_AGENTOS_GUARDRAILS=policy)
    assert done.returncode == 0, done.stderr
    assert "BLOCKED agentos.0" in done.stdout
    bad = motif(tmp_path, env, "run", str(script), MOTIF_AGENTOS_GUARDRAILS="{not json")
    assert bad.returncode == 2 and "MOTIF_AGENTOS_GUARDRAILS" in bad.stderr


def test_an_escalation_in_an_async_turn_suspends_and_resumes(tmp_path, env):
    env["LOG"] = str(tmp_path / "log.txt")
    script = tmp_path / "async_app.py"
    script.write_text('''
import asyncio, os
from motif_ai import AgentNode, CustomLLM, Escalate, Workflow

def model(prompt, context=None, **kw):
    open(os.environ["LOG"], "a").write("model\\n")
    return "reply"

wf = Workflow("as", memory=None)
AgentNode(wf, "A", role="r", llm=CustomLLM(model),
          guardrails={"output_guardrails": [lambda ctx: Escalate({"reply": ctx.value})]})

async def main():
    print("DONE", (await wf.send_async("A", "go")).content, flush=True)
asyncio.run(main())
''')
    first = motif(tmp_path, env, "run", str(script))
    assert first.returncode == 7, first.stderr
    run = runs(tmp_path)[-1]
    key = json.loads(motif(tmp_path, env, "interrupts", run["run_id"], "--json").stdout)["interrupts"][0]["key"]
    done = motif(tmp_path, env, "resume", run["run_id"], "--input", key + "=true")
    assert done.returncode == 0, done.stderr
    assert "DONE reply" in done.stdout
    # the reply was recorded before the output guardrail escalated: the resume does not ask again
    assert len(log_of(env)) == 1
