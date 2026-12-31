"""M7c-1: eval cases, suites, recorded and live modes, capture, JUnit, results as runs of kind eval."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import pytest

from motif_ai.runtime import eval as ev
from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)

APP = '''
import sys
from motif_ai import AgentNode, CustomLLM, ServiceNode, Workflow

def one(prompt, context=None, **kw):
    return "billing says: escalated"

def two(prompt, context=None, **kw):
    return '{"verdict": "ok", "n": 2}'

def shout(x):
    return x.upper()

wf = Workflow("w")
AgentNode(wf, "Router", role="Route.", llm=CustomLLM(one))
AgentNode(wf, "QA", role="Check.", llm=CustomLLM(two))
first = wf.send("Router", "refund please").content
ServiceNode(wf, "Shout", shout).execute(wf, first)
second = wf.send("QA", first).content
print("RESULT", first, "TAG" if "--tag" in sys.argv else "")
print(second)
wf.close_sync()
'''


@pytest.fixture
def recorded(tmp_path, env):
    script = tmp_path / "app.py"
    script.write_text(APP)
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    return script, store, store.list_runs()[0]["run_id"]


def suite(tmp_path, body):
    path = tmp_path / "suite.toml"
    path.write_text(body)
    return str(path)


def test_loading_is_strict(tmp_path):
    bad = [
        ('[[case]]\nname="a"\n', "source"),
        ('[[case]]\nname="a"\nsource="x"\nbogus=1\n', "unknown key"),
        ('[[case]]\nname="a"\nsource="x"\n[case.expect]\norder="zigzag"\n', "order"),
        ('[[case]]\nname="a"\nsource="x"\n[case.expect]\ntrajectory=[{tool="t", approval=false}]\n', "approval must be true"),
        ('[[case]]\nname="a"\nsource="x"\n[case.expect]\noutput={regex="("}\n', "regex"),
        ('[[case]]\nname="a"\nsource="x"\n[case.expect]\nbudget={cost="1"}\n', "budget"),
        ('[[case]]\nname="a"\nsource="x"\n[[case]]\nname="a"\nsource="y"\n', "two cases"),
        ('stray = 1\n', "unknown top-level"),
    ]
    for number, (body, word) in enumerate(bad):
        path = tmp_path / f"bad{number}.toml"
        path.write_text(body)
        with pytest.raises(ev.EvalError, match=word):
            ev.load_suite(str(path))
    with pytest.raises(ev.EvalError):
        ev.load_suite(str(tmp_path / "missing.toml"))


def test_schema_subset_checks():
    schema = {"type": "object", "required": ["verdict"], "properties": {"verdict": {"enum": ["ok"]},
                                                                         "n": {"type": "integer", "minimum": 1}}}
    assert ev._subset({"verdict": "ok", "n": 2}, schema, "$") == []
    assert ev._subset({"n": 0}, schema, "$")
    assert ev._subset({"verdict": "ok", "n": True}, schema, "$")


def test_trajectory_orders():
    record = ev.Record(steps=[("agent", "A"), ("tool", "t"), ("node", "N"), ("agent", "B")], tokens=0, cost_usd=None,
                       unpriced=[], duration_s=None, replies={}, variables={})
    steps = [("any", "A"), ("tool", "t"), ("any", "B")]
    assert ev.check_trajectory(record, steps, "subsequence").ok
    assert not ev.check_trajectory(record, steps, "exact").ok
    assert ev.check_trajectory(record, steps + [("any", "N")], "set").ok
    assert not ev.check_trajectory(record, [("any", "B"), ("any", "A")], "subsequence").ok
    assert not ev.check_trajectory(record, [("agent", "N")], "subsequence").ok          # N is a node, not an agent


def test_budget_unknown_cost_is_not_a_pass():
    record = ev.Record(steps=[], tokens=10, cost_usd=None, unpriced=["m"], duration_s=2.0, replies={}, variables={})
    checks = ev.check_budget(record, {"tokens": 5, "cost_usd": 1, "latency_s": 3}, None)
    by = {c.name: c for c in checks}
    assert not by["budget tokens"].ok and not by["budget cost_usd"].ok and by["budget latency_s"].ok


def test_recorded_eval_passes_and_is_stored(tmp_path, env, recorded):
    _, store, run_id = recorded
    path = suite(tmp_path, f'''
[[case]]
name = "refund-escalates"
source = "{run_id}"
[case.expect]
trajectory = ["Router", {{node = "Shout"}}, "QA"]
output = {{ contains = ["escalated"], regex = "RESULT .*escalated" }}
budget = {{ latency_s = 60 }}

[[case]]
name = "qa-json"
source = "{run_id}"
[case.expect]
output = {{ agent = "QA", schema = {{ type = "object", required = ["verdict"] }} }}

[[case]]
name = "live-only"
entry = "app.py"
''')
    junit = tmp_path / "out.xml"
    done = motif(tmp_path, env, "eval", path, "--junit", str(junit), "--json")
    assert done.returncode == 0, done.stdout + done.stderr
    data = json.loads(done.stdout)
    status = {c["name"]: c["status"] for c in data["cases"]}
    assert status == {"refund-escalates": "passed", "qa-json": "passed", "live-only": "skipped"}
    root = ET.parse(junit).getroot()
    assert root.get("tests") == "3" and root.get("skipped") == "1" and root.get("failures") == "0"
    listed = motif(tmp_path, env, "runs", "list", "--kind", "eval", "--json")
    kinds = [r["kind"] for r in json.loads(listed.stdout)["runs"]]
    assert kinds == ["eval"]
    shown = motif(tmp_path, env, "eval", "show", data["eval_run_id"][:12])
    assert shown.returncode == 0 and "PASSED  refund-escalates" in shown.stdout
    assert motif(tmp_path, env, "runs", "list", "--kind", "run", "--json").stdout.count('"kind": "eval"') == 0


def test_recorded_eval_fails_on_wrong_expectations(tmp_path, env, recorded):
    _, _, run_id = recorded
    path = suite(tmp_path, f'''
[[case]]
name = "wrong"
source = "{run_id}"
[case.expect]
trajectory = ["QA", "Router"]
output = {{ contains = ["refunded"] }}
budget = {{ tokens = 0, cost_usd = 1 }}
exit_code = 3
''')
    done = motif(tmp_path, env, "eval", path, "--junit", str(tmp_path / "j.xml"))
    assert done.returncode == 1
    for word in ("trajectory", "not in the output", "exit code", "budget cost_usd"):
        assert word in done.stdout
    root = ET.parse(tmp_path / "j.xml").getroot()
    assert root.get("failures") == "1" and root.find("testcase/failure") is not None


def test_changed_logic_that_breaks_the_output_is_caught_and_divergence_fails(tmp_path, env, recorded):
    script, _, run_id = recorded
    path = suite(tmp_path, f'''
[[case]]
name = "keeps-printing-result"
source = "{run_id}"
[case.expect]
output = {{ contains = ["RESULT"] }}
''')
    assert motif(tmp_path, env, "eval", path).returncode == 0
    script.write_text(APP.replace('print("RESULT"', 'print("OTHER"'))                # application logic changed
    done = motif(tmp_path, env, "eval", path)
    assert done.returncode == 1 and "not in the output" in done.stdout
    script.write_text(APP.replace('"refund please"', '"something else"'))              # a call the record lacks
    done = motif(tmp_path, env, "eval", path)
    assert done.returncode == 1 and "diverged" in done.stdout


def test_live_eval_runs_the_script_and_judges_its_run(tmp_path, env, recorded):
    script, _, _ = recorded
    path = suite(tmp_path, f'''
[[case]]
name = "live"
entry = "{script}"
args = ["--tag"]
[case.expect]
trajectory = ["Router", "QA"]
output = {{ contains = ["TAG"], rubric = "mentions escalation" }}
''')
    done = motif(tmp_path, env, "eval", path, "--mode", "live", "--json")
    data = json.loads(done.stdout)
    case = data["cases"][0]
    assert case["run_id"] and not any(not c["ok"] and c["name"] != "output rubric" for c in case["checks"])
    rubric = [c for c in case["checks"] if c["name"] == "output rubric"][0]
    assert not rubric["ok"] and "judge" in rubric["message"]                            # no judge given: not a pass
    assert done.returncode == 1


def test_rubric_with_a_judge(tmp_path):
    seen = []

    def judge(rubric, text):
        seen.append(rubric)
        return 0.9, "fine", {"prompt": "p", "reply": "r"}
    judged = []
    checks = ev.check_output("an answer", {"rubric": "be nice"}, lambda s: s, "live", judge, 0.7, judged)
    assert checks[0].ok and judged and seen == ["be nice"]
    low = ev.check_output("x", {"rubric": "r"}, lambda s: s, "live", lambda r, t: (0.2, "meh", {}), 0.7, [])
    assert not low[0].ok
    boom = ev.check_output("x", {"rubric": "r"}, lambda s: s, "live", lambda r, t: 1 / 0, 0.7, [])
    assert not boom[0].ok and "judge failed" in boom[0].message
    assert not ev.check_output("x", {"rubric": "r"}, lambda s: s, "recorded", judge, 0.7, [])[0].ok


def test_max_cost_requires_live_and_cases_can_be_chosen(tmp_path, env, recorded):
    _, _, run_id = recorded
    path = suite(tmp_path, f'[[case]]\nname = "a"\nsource = "{run_id}"\n[[case]]\nname = "b"\nsource = "{run_id}"\n')
    assert motif(tmp_path, env, "eval", path, "--max-cost", "1").returncode == 2
    done = motif(tmp_path, env, "eval", path, "--case", "b", "--json")
    assert [c["name"] for c in json.loads(done.stdout)["cases"]] == ["b"]
    assert motif(tmp_path, env, "eval", path, "--case", "nope").returncode == 2


def test_capture_writes_a_case_and_never_overwrites(tmp_path, env, recorded):
    _, _, run_id = recorded
    out = tmp_path / "captured.toml"
    done = motif(tmp_path, env, "eval", "capture", run_id, "--out", str(out))
    assert done.returncode == 0, done.stderr
    suite_ = ev.load_suite(str(out))
    case = suite_.cases[0]
    assert case.source == run_id and [n for _, n in case.expect["trajectory"]] == ["Router", "Shout", "QA"]
    assert "output" not in case.expect                                                  # never guessed
    assert motif(tmp_path, env, "eval", "capture", run_id, "--out", str(out)).returncode == 2
    first_op = json.loads(motif(tmp_path, env, "graph", run_id, "--format", "json").stdout)["nodes"][0]["id"]
    one = motif(tmp_path, env, "eval", "capture", run_id, "--op", first_op)
    assert one.returncode == 0 and "Router" in one.stdout
    # a captured case, once the output is filled in, passes in recorded mode
    out.write_text(out.read_text().replace("# output = {", "output = {").replace('contains = [""]', 'contains = ["escalated"]'))
    assert motif(tmp_path, env, "eval", str(out)).returncode == 0


def test_eval_show_refuses_a_plain_run(tmp_path, env, recorded):
    _, _, run_id = recorded
    assert motif(tmp_path, env, "eval", "show", run_id).returncode == 2


def test_junit_cleans_control_characters():
    result = ev.CaseResult("c\x01ase", "error", "recorded", message="bad \x00 text")
    ET.fromstring(ev.junit_xml("s", [result]))


def test_an_eval_with_only_output_checks_is_still_stored(tmp_path, env, recorded):
    _, _, run_id = recorded
    path = suite(tmp_path, f'[[case]]\nname = "o"\nsource = "{run_id}"\n[case.expect]\noutput = {{ contains = ["RESULT"] }}\n')
    done = motif(tmp_path, env, "eval", path, "--json")
    assert json.loads(done.stdout)["eval_run_id"]
