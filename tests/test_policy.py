"""Agent OS Resource and Policy contracts, ``[policy]``, and the budget and error pauses (M7-2,
FR-AOS-01/02, T-AOS-01): limits and denials fail the op with ``PolicyViolationError`` (exit 6), a
resume counts what the run already used, and nothing is ignored silently."""
from __future__ import annotations

import json

import pytest

from test_hitl import log_of, runs
from test_replay import env, motif  # noqa: F401  (fixtures and helpers)

APP = '''
import asyncio, os, sys
from motif_ai import AgentNode, Workflow
from motif_ai.core.llm import Message, ToolCallMessage, ToolCallRequest
from motif_ai.core.observability import LLMRequestEnd, _safe_emit, current_call

LOG = os.environ["LOG"]
def log(what):
    with open(LOG, "a") as f:
        f.write(what + "\\n")

def count(name):
    """How many times ``name`` was called before (a file per name), then one more."""
    path = LOG + "." + name
    n = int(open(path).read()) if os.path.exists(path) else 0
    open(path, "w").write(str(n + 1))
    return n

def usage(tokens):
    call = current_call()
    if call is not None and tokens:
        call.add_usage(tokens, 0)
        _safe_emit(call.hook, LLMRequestEnd(
            trace_id=call.trace_id, span_id=call.span_id, endpoint="e", model="m", attempt=1,
            status_code=200, latency_s=0.0, prompt_tokens=tokens, completion_tokens=0,
            finish_reason="stop"))

class Model:
    supports_streaming = False
    def chat(self, messages, **kw):
        if os.environ.get("MODEL_FAILS") and count("model") < int(os.environ["MODEL_FAILS"]):
            raise RuntimeError("model down")
        log("model")
        usage(int(os.environ.get("TOKENS", "0")))
        return Message(role="assistant", content="reply")
    async def chat_async(self, messages, tools=None, **kw):
        if tools is not None and messages[-1].role != "tool":
            log("model ask")
            return ToolCallMessage(role="assistant", content="", tool_calls=[ToolCallRequest(
                tool_call_id="c1", tool_name="refund", arguments={"amount": 5})])
        log("model final")
        text = messages[-1].content if messages[-1].role == "tool" else "reply"
        return Message(role="assistant", content="said: " + text)

wf = Workflow("pol", memory=None)
entry = {"name": "bank"}
if os.environ.get("EFFECTS"):
    entry["effects"] = ["refund"]
agent = AgentNode(wf, "A", role="r", llm=Model(), toolset=[entry] if os.environ.get("MODE") == "tool" else None)

async def schemas():
    agent._tool_owner = {"refund": "bank"}
    return []
async def call(name, arguments):
    log("tool")
    if os.environ.get("TOOL_FAILS") and count("tool") < int(os.environ["TOOL_FAILS"]):
        raise RuntimeError("boom")
    return "refunded %s" % arguments["amount"]
agent.get_tool_schemas, agent._invoke_tool = schemas, call

mode = os.environ.get("MODE", "turns")
if mode == "tool":
    print("DONE", asyncio.run(wf.send_async("A", "go")).content, flush=True)
else:
    for i in range(int(os.environ.get("TURNS", "3"))):
        if os.environ.get("DIE") and i == 1:
            sys.exit(1)
        print("TURN", i, wf.send("A", "go %d" % i).content, flush=True)
    print("DONE", flush=True)
'''


@pytest.fixture
def app(tmp_path, env):
    env["LOG"] = str(tmp_path / "log.txt")
    script = tmp_path / "app.py"
    script.write_text(APP)
    return script, env


def policy(env, **spec):
    env["MOTIF_AGENTOS_POLICY"] = json.dumps(spec)


def pending(tmp_path, env):
    run = runs(tmp_path)[-1]["run_id"]
    found = json.loads(motif(tmp_path, env, "interrupts", run, "--json").stdout)["interrupts"]
    return run, found


# -- the policy --------------------------------------------------------------------------------
def test_a_denied_tool_fails_the_turn_and_the_run_exits_6(tmp_path, app):
    script, env = app
    env["MODE"] = "tool"
    policy(env, deny_tools=["refund"])
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 6, done.stderr
    assert "PolicyViolationError" in done.stderr and "refund" in done.stderr
    assert "tool" not in log_of(env) and runs(tmp_path)[-1]["status"] == "failed"


def test_an_effect_tool_outside_the_allow_list_is_refused_and_one_inside_runs(tmp_path, app):
    script, env = app
    env["MODE"], env["EFFECTS"] = "tool", "1"
    policy(env, allow_effect_tools=["other"])
    assert motif(tmp_path, env, "run", str(script)).returncode == 6
    policy(env, allow_effect_tools=["refund"])
    ok = motif(tmp_path, env, "run", str(script))
    assert ok.returncode == 0, ok.stderr
    assert "said: refunded 5" in ok.stdout


def test_max_turns_stops_the_turn_after_the_limit(tmp_path, app):
    script, env = app
    policy(env, max_turns=2)
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 6 and "max_turns" in done.stderr
    assert done.stdout.count("TURN") == 2 and log_of(env).count("model") == 2


def test_max_tokens_is_checked_before_the_next_call_so_one_call_can_overshoot(tmp_path, app):
    script, env = app
    env["TOKENS"] = "60"
    policy(env, max_tokens=100)
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 6 and "max_tokens" in done.stderr
    assert done.stdout.count("TURN") == 2               # 60, then 120 (over), then refused


def test_the_configuration_policy_is_merged_with_the_stricter_value(tmp_path, app):
    script, env = app
    (tmp_path / "motif-ai.toml").write_text("[policy]\nmax_turns = 1\n")
    policy(env, max_turns=3)
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 6 and done.stdout.count("TURN") == 1


def test_merge_takes_the_stricter_value_of_each_key():
    from motif_ai.core import policy as p
    a = p.parse({"deny_tools": ["x"], "max_turns": 5, "allow_effect_tools": ["a", "b"], "pause_at": 0.9}, "a")
    b = p.parse({"deny_tools": ["y"], "max_tokens": 9, "allow_effect_tools": ["b", "c"], "pause_at": 0.5}, "b")
    m = p.merge(a, b)
    assert m.deny_tools == {"x", "y"} and m.allow_effect_tools == {"b"}
    assert (m.max_turns, m.max_tokens, m.pause_at) == (5, 9, 0.5)
    assert p.merge(None, b) is b and p.merge(a, None) is a


@pytest.mark.parametrize("raw,word", [
    ("{not json", "not JSON"), ('{"nope": 1}', "unknown policy key"), ('{"max_turns": 0}', "max_turns"),
    ('{"deny_tools": "x"}', "deny_tools"), ('{"pause_at": 1.5}', "pause_at"), ('[1]', "JSON object")])
def test_a_bad_policy_is_refused_before_anything_runs(tmp_path, app, raw, word):
    script, env = app
    env["MOTIF_AGENTOS_POLICY"] = raw
    bad = motif(tmp_path, env, "run", str(script))
    assert bad.returncode == 2 and word in bad.stderr and log_of(env) == []


def test_nothing_changes_without_a_policy(tmp_path, app):
    script, env = app
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0 and done.stdout.count("TURN") == 3


def test_a_resume_counts_what_the_run_already_used(tmp_path, app):
    script, env = app
    policy(env, max_turns=2)
    env["DIE"] = "1"
    assert motif(tmp_path, env, "run", str(script)).returncode == 1       # one turn, then it dies
    run = runs(tmp_path)[-1]["run_id"]
    del env["DIE"]
    done = motif(tmp_path, env, "resume", run)
    assert done.returncode == 6, done.stderr           # turn 0 (answered), turn 1, then turn 2 refused
    assert done.stdout.count("TURN") == 2              # the application prints turn 0 again


# -- --pause-on budget -------------------------------------------------------------------------
def test_pause_on_budget_asks_once_at_the_pause_point(tmp_path, app):
    script, env = app
    policy(env, max_turns=5, pause_at=0.4)
    first = motif(tmp_path, env, "run", str(script), "--pause-on", "budget")
    assert first.returncode == 7, first.stderr
    run, found = pending(tmp_path, env)
    assert [f["key"] for f in found] == ["budget:turns:1"]
    assert found[0]["payload"]["used"] == 2 and found[0]["payload"]["limit"] == 5
    done = motif(tmp_path, env, "resume", run, "--input", "budget:turns:1=true")
    assert done.returncode == 0, done.stderr
    assert "DONE" in done.stdout and log_of(env).count("model") == 3


def test_a_budget_pause_answered_no_stops_with_a_policy_violation(tmp_path, app):
    script, env = app
    policy(env, max_turns=5, pause_at=0.4)
    assert motif(tmp_path, env, "run", str(script), "--pause-on", "budget").returncode == 7
    run, _ = pending(tmp_path, env)
    done = motif(tmp_path, env, "resume", run, "--input", "budget:turns:1=false")
    assert done.returncode == 6 and "budget pause" in done.stderr


def test_pause_on_budget_without_a_limit_is_refused(tmp_path, app):
    script, env = app
    bad = motif(tmp_path, env, "run", str(script), "--pause-on", "budget")
    assert bad.returncode == 2 and "needs a limit" in bad.stderr and log_of(env) == []


# -- --pause-on error --------------------------------------------------------------------------
def error_run(tmp_path, script, env):
    first = motif(tmp_path, env, "run", str(script), "--pause-on", "error")
    assert first.returncode == 7, first.stderr
    run, found = pending(tmp_path, env)
    assert len(found) == 1 and found[0]["key"].startswith("error:")
    return run, found[0]


def test_a_failed_tool_can_be_retried(tmp_path, app):
    script, env = app
    env["MODE"], env["TOOL_FAILS"] = "tool", "1"
    run, item = error_run(tmp_path, script, env)
    assert item["payload"]["error"] == "RuntimeError" and item["payload"]["call"] == "refund"
    done = motif(tmp_path, env, "resume", run, "--input", item["key"] + '="retry"')
    assert done.returncode == 0, done.stderr
    assert "said: refunded 5" in done.stdout and log_of(env).count("tool") == 2


def test_a_failed_tool_can_be_carried_on_past_and_the_model_is_told(tmp_path, app):
    script, env = app
    env["MODE"], env["TOOL_FAILS"] = "tool", "5"
    run, item = error_run(tmp_path, script, env)
    done = motif(tmp_path, env, "resume", run, "--input", item["key"] + '="continue"')
    assert done.returncode == 0, done.stderr
    assert "Tool error: RuntimeError: boom" in done.stdout and log_of(env).count("tool") == 1


def test_a_failed_tool_can_be_aborted(tmp_path, app):
    script, env = app
    env["MODE"], env["TOOL_FAILS"] = "tool", "5"
    run, item = error_run(tmp_path, script, env)
    done = motif(tmp_path, env, "resume", run, "--input", item["key"] + '="abort"')
    assert done.returncode == 1 and "boom" in done.stderr


def test_a_tool_with_effects_is_never_retried_by_the_pause(tmp_path, app):
    script, env = app
    env["MODE"], env["TOOL_FAILS"], env["EFFECTS"] = "tool", "1", "1"
    run, item = error_run(tmp_path, script, env)
    done = motif(tmp_path, env, "resume", run, "--input", item["key"] + '="retry"')
    assert done.returncode == 1 and "has effects" in done.stderr
    assert log_of(env).count("tool") == 1


def test_a_failed_model_call_can_be_retried_without_repeating_what_finished(tmp_path, app):
    script, env = app
    env["MODEL_FAILS"], env["TURNS"] = "1", "2"
    run, item = error_run(tmp_path, script, env)
    assert item["payload"]["call"] == "model"
    done = motif(tmp_path, env, "resume", run, "--input", item["key"] + '="retry"')
    assert done.returncode == 0, done.stderr
    assert log_of(env).count("model") == 2                   # one call per turn, none repeated


def test_an_answer_that_is_not_retry_continue_or_abort_is_refused(tmp_path, app):
    script, env = app
    env["MODE"], env["TOOL_FAILS"] = "tool", "5"
    run, item = error_run(tmp_path, script, env)
    done = motif(tmp_path, env, "resume", run, "--input", item["key"] + '="later"')
    assert done.returncode != 0 and "not an answer to an error pause" in done.stderr


# -- the Resource Contract ---------------------------------------------------------------------
def test_the_resource_contract_only_caps(tmp_path, app):
    script, env = app
    env["MOTIF_AGENTOS_RESOURCES"] = json.dumps({
        "cpu": 1, "memory_bytes": 1 << 30, "max_inflight": 3, "providers": {"http://m:1": 2}})
    shown = motif(tmp_path, env, "resources", "--json")
    data = json.loads(shown.stdout)
    assert data["cpu_eff"] == 1 and data["memory_bytes"] <= 1 << 30
    assert data["contract"]["max_inflight"] == 3
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    run = runs(tmp_path)[-1]
    config = json.loads(run["config_json"])
    assert config["runtime"]["max_inflight"] == 3
    assert config["runtime"]["providers"] == {"http://m:1": {"max_concurrency": 2}}


def test_a_contract_never_raises_a_limit(tmp_path, app):
    script, env = app
    (tmp_path / "motif-ai.toml").write_text("[runtime]\nmax_inflight = 4\n")
    env["MOTIF_AGENTOS_RESOURCES"] = json.dumps({"max_inflight": 100})
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    assert json.loads(runs(tmp_path)[-1]["config_json"])["runtime"]["max_inflight"] == 4


@pytest.mark.parametrize("raw,word", [
    ("{nope", "not JSON"), ('{"gpu": 1}', "unknown key"), ('{"cpu": 0}', "cpu"),
    ('{"max_inflight": 1.5}', "integer"), ('{"providers": {"a": 0}}', "providers"), ("[]", "JSON object")])
def test_a_bad_contract_is_refused(tmp_path, app, raw, word):
    script, env = app
    env["MOTIF_AGENTOS_RESOURCES"] = raw
    bad = motif(tmp_path, env, "run", str(script))
    assert bad.returncode == 2 and word in bad.stderr and log_of(env) == []
