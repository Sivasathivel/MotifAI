"""M7c-1b: approval steps in a trajectory, the judge's usage and cost, a judge per case, cases at once, and
`eval diff`."""
from __future__ import annotations

import json
import threading
import time

import pytest

from motif_ai.runtime import eval as ev
from test_eval import APP, suite  # noqa: F401
from test_pause_points import app  # noqa: F401
from test_replay import env, motif, store_of  # noqa: F401


# -- approval steps ---------------------------------------------------------------------------------------------

def test_an_approval_step_is_read_and_checked():
    assert ev._step({"tool": "refund", "approval": True}, "c") == ("approved_tool", "refund")
    for bad in ({"tool": "refund", "approval": False}, {"tool": "t", "approval": "yes"},
                {"agent": "A", "approval": True}):
        with pytest.raises(ev.EvalError):
            ev._step(bad, "c")


def test_the_tool_of_an_approval_is_found_in_its_key():
    assert ev._approved_tool("interrupt:approve:wf1:Billing:refund:1") == "refund"
    assert ev._approved_tool("interrupt:approve:wf1:Billing:mcp:label.pay:3") == "label.pay"   # cut at the last colon
    assert ev._approved_tool("interrupt:ask:x") is None and ev._approved_tool("Shout") is None


def _record(steps, approved):
    return ev.Record(steps=steps, tokens=0, cost_usd=None, unpriced=[], duration_s=None, replies={}, variables={},
                     approved=frozenset(approved))


def test_a_step_matches_only_a_call_a_person_approved():
    record = _record([("agent", "A"), ("tool", "refund"), ("tool", "refund")], {1})
    assert ev.check_trajectory(record, [("any", "A"), ("approved_tool", "refund")], "subsequence").ok
    assert not ev.check_trajectory(record, [("approved_tool", "refund"), ("approved_tool", "refund")], "subsequence").ok
    plain = _record([("agent", "A"), ("tool", "refund")], set())
    bad = ev.check_trajectory(plain, [("approved_tool", "refund")], "subsequence")
    assert not bad.ok and "(approved)" in bad.message
    assert ev.check_trajectory(_record([("tool", "refund")], {0}), [("approved_tool", "refund")], "exact").ok


class FakeStore:
    def __init__(self, ops, turns):
        self.ops, self.turns = ops, turns

    def _query(self, sql, params=()):
        if "FROM ops" in sql:
            return self.ops
        if "turn_provenance" in sql:
            return [t for t in self.turns if t["op_id"] == params[1]]
        return [{"started": 1.0, "ended": 2.0}]


def test_read_record_counts_approvals_that_were_not_rejected():
    ops = [{"kind": "agent", "op_id": "a1", "agent_id": "A"},
           {"kind": "service", "op_id": "s1", "node_id": "interrupt:approve:w:A:refund:1", "error_json": None},
           {"kind": "service", "op_id": "s2", "node_id": "interrupt:approve:w:A:refund:2", "error_json": '{"x": 1}'}]
    turns = [{"op_id": "a1", "phases_json": json.dumps({"tools": [{"name": "refund"}, {"name": "refund"}]}),
              "model_json": "[]", "reply_text": "ok", "written_json": "{}"}]
    record = ev.read_record(FakeStore(ops, turns), "r")
    assert [s for s in record.steps if s[0] == "tool"] == [("tool", "refund")] * 2
    assert len(record.approved) == 1                         # one approval was answered yes, one was rejected


def test_a_case_with_an_approval_step_loads(tmp_path):
    path = suite(tmp_path, '[[case]]\nname = "a"\nsource = "x"\n[case.expect]\n'
                           'trajectory = ["A", {tool = "refund", approval = true}]\n')
    assert ev.load_suite(path).cases[0].expect["trajectory"] == [("any", "A"), ("approved_tool", "refund")]


# -- the judge: per case, and what it costs ---------------------------------------------------------------------

def _judge_for(log, cost=0.25, tokens=10):
    def make(model):
        def judge(rubric, text):
            log.append((model, rubric))
            return 1.0, "fine", {"judge_model": model, "prompt": "p", "reply": "r", "prompt_tokens": tokens,
                                 "completion_tokens": 2, "cost_usd": cost}
        return judge
    return make


def test_a_judge_for_a_case_needs_a_rubric(tmp_path):
    bad = suite(tmp_path, '[[case]]\nname = "a"\nsource = "x"\n[case.expect]\noutput = {judge = "m"}\n')
    with pytest.raises(ev.EvalError, match="give a rubric"):
        ev.load_suite(bad)
    ok = suite(tmp_path, '[[case]]\nname = "a"\nsource = "x"\n[case.expect]\noutput = {rubric = "r", judge = "m"}\n')
    assert ev.load_suite(ok).cases[0].expect["output"]["judge"] == "m"


def _runner(tmp_path, mode="live", **kw):
    path = suite(tmp_path, '[[case]]\nname = "a"\nsource = "x"\n[case.expect]\n'
                           'output = {rubric = "polite", judge = "case-model"}\n')
    return ev.Runner(ev.load_suite(path), mode, **kw)


def test_the_case_judge_wins_and_its_cost_counts(tmp_path):
    log = []
    runner = _runner(tmp_path, judge=lambda *a: (_ for _ in ()).throw(AssertionError("run-level judge used")),
                     judge_for=_judge_for(log))
    case = runner.suite.cases[0]
    result = runner._finish(ev.CaseResult("a", "passed", "live"), case, None, "an answer")
    assert result.status == "passed" and log == [("case-model", "polite")]
    assert result.cost_usd == 0.25 and runner.spent == 0.25
    assert json.loads(result.message)["judge"][0]["prompt_tokens"] == 10
    runner._finish(ev.CaseResult("a", "passed", "live"), case, None, "again")
    assert len(runner._judges) == 1 and runner.spent == 0.5          # one judge per model, cost each time


def test_a_judge_call_without_a_price_is_named_not_free(tmp_path):
    def make(model):
        return lambda rubric, text: (1.0, "ok", {"judge_model": model, "prompt": "p", "reply": "r",
                                                 "prompt_tokens": 5, "completion_tokens": 1})
    runner = _runner(tmp_path, judge_for=make)
    result = runner._finish(ev.CaseResult("a", "passed", "live"), runner.suite.cases[0], None, "x")
    assert result.cost_usd is None and runner.spent == 0.0 and runner.unpriced_spend == ["case-model"]


def test_the_run_level_judge_is_used_without_a_case_judge_and_none_in_recorded_mode(tmp_path):
    path = suite(tmp_path, '[[case]]\nname = "a"\nsource = "x"\n[case.expect]\noutput = {rubric = "r"}\n')
    seen = []

    def judge(rubric, text):
        seen.append(rubric)
        return 1.0, "ok", {"judge_model": "m", "prompt": "p", "reply": "r"}
    runner = ev.Runner(ev.load_suite(path), "live", judge=judge)
    assert runner._finish(ev.CaseResult("a", "passed", "live"), runner.suite.cases[0], None, "x").status == "passed"
    assert seen == ["r"]
    rec = _runner(tmp_path, mode="recorded", judge_for=_judge_for([]))
    out = rec._finish(ev.CaseResult("a", "passed", "recorded"), rec.suite.cases[0], None, "x")
    assert out.status == "failed" and any("needs --mode live" in c.message for c in out.checks)


def test_the_judge_reports_the_tokens_and_cost_of_its_call(monkeypatch):
    from motif_ai.core.llm import LLM
    from motif_ai.core.observability import LLMRequestEnd, current_call

    def fake(self, prompt, context=None, **kw):
        call = current_call()
        call.hook.on_event(LLMRequestEnd(trace_id="", span_id="", model="m", prompt_tokens=100,
                                         completion_tokens=20, cost_usd=None))
        return '{"score": 0.9, "reason": "good"}'
    monkeypatch.setattr(LLM, "generate", fake)
    prices = {"m": {"input": 1.0, "output": 2.0}}
    score, reason, trace = ev.llm_judge("m", prices)("rubric", "text")
    assert score == 0.9 and trace["prompt_tokens"] == 100 and trace["completion_tokens"] == 20
    assert trace["cost_usd"] == pytest.approx(140 / 1_000_000)
    _, _, free = ev.llm_judge("m")("rubric", "text")
    assert "cost_usd" not in free and free["prompt_tokens"] == 100


# -- cases at once ----------------------------------------------------------------------------------------------

def test_jobs_are_checked(tmp_path):
    path = suite(tmp_path, '[[case]]\nname = "a"\nsource = "x"\n')
    for bad in (0, 17, True, "2"):
        with pytest.raises(ev.EvalError, match="--jobs"):
            ev.Runner(ev.load_suite(path), "recorded", jobs=bad)


def test_cases_run_at_once_and_results_keep_the_order(tmp_path, monkeypatch):
    body = "".join(f'[[case]]\nname = "c{i}"\nsource = "x"\n' for i in range(6))
    runner = ev.Runner(ev.load_suite(suite(tmp_path, body)), "recorded", jobs=4)
    live, peak, lock = [0], [0], threading.Lock()

    def slow(case, number):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.1 * (6 - number))                      # the early cases finish last
        with lock:
            live[0] -= 1
        return ev.CaseResult(case.name, "passed", "recorded")
    monkeypatch.setattr(runner, "run_case", slow)
    results = runner.run()
    assert [r.name for r in results] == [f"c{i}" for i in range(6)] and 1 < peak[0] <= 4


def test_max_cost_stops_new_cases_in_parallel_runs_too(tmp_path, monkeypatch):
    body = "".join(f'[[case]]\nname = "c{i}"\nentry = "x"\n' for i in range(4))
    runner = ev.Runner(ev.load_suite(suite(tmp_path, body)), "live", jobs=1, max_cost=0.5)

    def spend(case, number):
        runner._spend(0.6)
        return ev.CaseResult(case.name, "passed", "live")
    monkeypatch.setattr(runner, "run_case", spend)
    statuses = [r.status for r in runner.run()]
    assert statuses == ["passed", "skipped", "skipped", "skipped"] and runner.spent == pytest.approx(0.6)


def test_spending_is_safe_from_many_threads(tmp_path):
    runner = ev.Runner(ev.load_suite(suite(tmp_path, '[[case]]\nname = "a"\nsource = "x"\n')), "live")
    threads = [threading.Thread(target=lambda: [runner._spend(0.001, ["m"]) for _ in range(500)]) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert runner.spent == pytest.approx(4.0) and runner.unpriced_spend == ["m"]


def test_a_real_eval_with_jobs(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    run_id = store_of(tmp_path).list_runs()[0]["run_id"]
    body = "".join(f'[[case]]\nname = "c{i}"\nsource = "{run_id}"\n[case.expect]\noutput = {{ contains = ["escalated"] }}\n'
                   for i in range(3))
    done = motif(tmp_path, env, "eval", suite(tmp_path, body), "--jobs", "3", "--json")
    assert done.returncode == 0, done.stdout + done.stderr
    data = json.loads(done.stdout)
    assert [c["name"] for c in data["cases"]] == ["c0", "c1", "c2"] and data["summary"]["passed"] == 3
    bad = motif(tmp_path, env, "eval", suite(tmp_path, body), "--jobs", "99")
    assert bad.returncode != 0 and "--jobs" in bad.stderr


# -- eval diff --------------------------------------------------------------------------------------------------

def _row(name, status, cost=None, duration=1.0, mode="recorded"):
    return {"name": name, "status": status, "mode": mode, "duration_s": duration, "case_run_id": None,
            "details_json": json.dumps({"cost_usd": cost})}


def test_diff_names_what_got_worse_and_better():
    before = [_row("a", "passed", 0.1, 1.0), _row("b", "failed"), _row("c", "passed"), _row("gone", "passed"),
              _row("s", "skipped"), _row("e", "error")]
    after = [_row("a", "failed", 0.3, 3.0), _row("b", "passed"), _row("c", "passed"), _row("new-bad", "failed"),
             _row("new-ok", "passed"), _row("s", "failed"), _row("e", "failed")]
    diff = ev.diff_evals(before, after)
    assert diff["regressions"] == ["a", "new-bad", "s"] and diff["fixes"] == ["b"]
    assert diff["added"] == ["new-bad", "new-ok"] and diff["removed"] == ["gone"] and diff["unchanged"] == 1
    a = next(c for c in diff["cases"] if c["name"] == "a")
    assert a["cost_usd_change"] == pytest.approx(0.2) and a["duration_s_change"] == pytest.approx(2.0)


def test_diff_of_a_damaged_row_does_not_fail():
    bad = {"name": "a", "status": "passed", "mode": None, "duration_s": None, "case_run_id": None,
           "details_json": "{not json"}
    assert ev.diff_evals([bad], [bad])["unchanged"] == 1


def test_eval_diff_from_the_command_line(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    assert motif(tmp_path, env, "run", str(script)).returncode == 0
    run_id = store_of(tmp_path).list_runs()[0]["run_id"]

    def run_suite(word):
        path = suite(tmp_path, f'[[case]]\nname = "x"\nsource = "{run_id}"\n[case.expect]\n'
                               f'output = {{ contains = ["{word}"] }}\n')
        done = motif(tmp_path, env, "eval", path, "--json")
        return json.loads(done.stdout)["eval_run_id"]
    good, bad = run_suite("escalated"), run_suite("nonsense-word")
    worse = motif(tmp_path, env, "eval", "diff", good[:12], bad[:12])
    assert worse.returncode == 1 and "REGRESSED" in worse.stdout and "passed -> failed" in worse.stdout
    better = motif(tmp_path, env, "eval", "diff", bad[:12], good[:12], "--json")
    assert better.returncode == 0 and json.loads(better.stdout)["fixes"] == ["x"]
    same = motif(tmp_path, env, "eval", "diff", good[:12], good[:12])
    assert same.returncode == 0 and "0 regressed" in same.stdout
    assert motif(tmp_path, env, "eval", "diff", good[:12]).returncode != 0
    plain = motif(tmp_path, env, "eval", "diff", good[:12], run_id[:12])
    assert plain.returncode != 0 and "not an eval run" in plain.stderr


def test_a_real_approved_tool_call_is_found_in_the_record(tmp_path, app):
    from test_pause_points import suspend
    from test_replay import store_of as stores
    script, env_ = app
    env_["MODE"] = "tool"
    run, key, _ = suspend(tmp_path, script, env_, "--approve", "effects")
    done = motif(tmp_path, env_, "resume", run, "--input", key + "=true")
    assert done.returncode == 0, done.stderr
    store = stores(tmp_path)
    try:
        found = {}
        for row in store.list_runs():
            record = ev.read_record(store, row["run_id"])
            found[row["run_id"]] = record
        approved = [r for r in found.values() if r.approved]
        assert approved, {k: v.steps for k, v in found.items()}
        record = approved[0]
        assert [record.steps[i] for i in record.approved] == [("tool", "refund")]
        assert ev.check_trajectory(record, [("approved_tool", "refund")], "subsequence").ok
    finally:
        store.close()
