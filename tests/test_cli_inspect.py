"""``motif-ai inspect`` (FR-REP-01, T-REP-01): what a run recorded of one op or turn."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from motif_ai import AgentNode, CustomLLM, MemoryConfig, ServiceNode, Workflow
from motif_ai.cli import main
from motif_ai.core import memory, provenance_sink
from motif_ai.runtime.provenance import ProvenanceRecorder
from motif_ai.runtime.redact import build_redactor
from motif_ai.runtime.runstore import BLOB_LIMIT, RunStore, db_path_for
from test_memory import FakeEmbedder

CANARY = "canary-5d2e8a7c91b4"


@pytest.fixture(autouse=True)
def _fake_embedder(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


@pytest.fixture
def recorded():
    """Record a run into the store the CLI reads, as ``motif-ai run`` does."""
    made = []

    def record(body, capture="full", run_id="run-inspect-1"):
        store = RunStore(db_path_for("app"))
        store.begin_run(run_id=run_id, application_id="app", argv=["a"], code_hash="h",
                        config={}, host={})
        recorder = ProvenanceRecorder(store, run_id, build_redactor(env={"OPENAI_API_KEY": CANARY}), capture)
        recorder.install()
        made.append((store, recorder))
        try:
            body()
        finally:
            recorder.close()
            store.finish_run(run_id, "completed", 0)
            recorder.uninstall()
        store.flush(10)
        return run_id
    yield record
    for store, recorder in made:
        recorder.uninstall()
        store.close()


def agent_workflow(reply=None, name="wf", **config):
    options = dict(durable=False, min_similarity=None, hot_node_cap=2, retrieval_limit=3)
    options.update(config)
    count = {"n": 0}

    def generate(prompt, context=None, **kw):
        count["n"] += 1
        if reply:
            return reply(count["n"])
        return ("the answer is %d <motif_state>" % count["n"]
                + json.dumps({"summary": f"s{count['n']}", "topic": "tariffs"}) + "</motif_state>")

    wf = Workflow(name, memory=MemoryConfig(**options))
    AgentNode(wf, "A", role="the role", llm=CustomLLM(generate))
    return wf


def inspect(capsys, *args):
    code = main(["inspect", *args])
    out = capsys.readouterr()
    return code, out.out, out.err


# -- a recorded turn ---------------------------------------------------------------------------
def test_a_turn_is_shown_from_input_to_the_node_it_wrote(recorded, capsys):
    ids = []
    run = recorded(lambda: ids.extend(
        [agent_workflow().send("A", "tariff on steel").call_id]))
    code, out, err = inspect(capsys, run, "--op", ids[0])
    assert code == 0 and err == ""
    for heading in ("INPUT", "tariff on steel", "SYSTEM PROMPT", "REPLY",
                    "the answer is 1", "MEMORY NODE WRITTEN", "tariffs", "USAGE"):
        assert heading in out
    assert out.index("INPUT") < out.index("SYSTEM PROMPT") < out.index("REPLY") \
        < out.index("MEMORY NODE WRITTEN")
    assert "<motif_state>" not in out.split("REPLY")[1].split("MEMORY NODE")[0]


def test_json_has_the_same_facts_and_a_schema(recorded, capsys):
    ids = []
    run = recorded(lambda: ids.append(agent_workflow().send("A", "tariff on steel").call_id))
    code, out, _ = inspect(capsys, run, "--op", ids[0], "--json")
    doc = json.loads(out)
    assert code == 0 and doc["schema"] == 1 and doc["run_id"] == run
    view, = doc["ops"]
    turn = view["turn"]
    assert (view["op_id"], view["kind"], view["state"]) == (ids[0], "send", "completed")
    assert turn["input"] == "tariff on steel" and turn["reply"].startswith("the answer is 1")
    assert turn["written"]["topic"] == "tariffs" and turn["written"]["summary"] == "s1"
    assert turn["written"]["node_id"] and turn["written"]["version"] >= 1
    assert turn["written"]["problems"] == []


def test_a_reply_without_a_state_block_shows_the_problem(recorded, capsys):
    ids = []
    run = recorded(lambda: ids.append(
        agent_workflow(reply=lambda n: "plain reply, no block").send("A", "hi").call_id))
    _, out, _ = inspect(capsys, run, "--op", ids[0], "--json")
    written = json.loads(out)["ops"][0]["turn"]["written"]
    assert written["provisional"] is True and written["state_block"] == "missing"
    _, text, _ = inspect(capsys, run, "--op", ids[0])
    assert "state block missing" in text and "excerpt of the reply" in text


def test_a_state_block_that_cannot_be_read_is_unusable_with_its_reason(recorded, capsys):
    ids = []
    run = recorded(lambda: ids.append(agent_workflow(
        reply=lambda n: "text <motif_state>{not json</motif_state>").send("A", "hi").call_id))
    _, out, _ = inspect(capsys, run, "--op", ids[0], "--json")
    written = json.loads(out)["ops"][0]["turn"]["written"]
    assert written["state_block"] == "unusable" and written["problems"]
    _, text, _ = inspect(capsys, run, "--op", ids[0])
    assert "state block unusable" in text


def test_a_good_block_is_ok(recorded, capsys):
    ids = []
    run = recorded(lambda: ids.append(agent_workflow().send("A", "hi").call_id))
    _, out, _ = inspect(capsys, run, "--op", ids[0], "--json")
    assert json.loads(out)["ops"][0]["turn"]["written"]["state_block"] == "ok"
    assert "state block" not in inspect(capsys, run, "--op", ids[0])[1].split("MEMORY NODE")[1].split("\n")[0]


def test_a_missing_turn_lists_the_turns_the_run_holds(recorded, capsys):
    def body():
        wf = agent_workflow()
        wf.send("A", "one")
        wf.remember("A", "note", "kept")                    # takes a turn number of its own
        wf.send("A", "two")
    run = recorded(body)
    code, _, err = inspect(capsys, run, "--turn", "A:7")
    assert code == 2 and "turns of 'A'" in err and "wf:A:0" in err and "wf:A:2" in err
    assert "need not be consecutive" in err
    code, _, err = inspect(capsys, run, "--turn", "Nobody:7")
    assert code == 2 and "no turn of agent 'Nobody'" in err


def test_refs_capture_shows_ids_but_no_text(recorded, capsys):
    ids = []
    run = recorded(lambda: ids.append(agent_workflow().send("A", "private words").call_id),
                   capture="refs")
    _, out, _ = inspect(capsys, run, "--op", ids[0], "--json")
    turn = json.loads(out)["ops"][0]["turn"]
    assert turn["reply"] is None and turn["system_prompt"] is None
    assert "private words" not in out and "the answer is" not in out
    assert turn["written"]["node_id"] and "summary" not in turn["written"]


def test_a_turn_without_early_return_shows_its_node(recorded, capsys):
    ids = []

    def body():
        wf = agent_workflow()
        ids.append(wf.send("A", "hello").call_id)
    run = recorded(body)
    _, out, _ = inspect(capsys, run, "--op", ids[0], "--json")
    assert json.loads(out)["ops"][0]["turn"]["written"]["node_id"]


# -- finding ops -------------------------------------------------------------------------------
def test_op_accepts_a_prefix_and_the_op_colon_form(recorded, capsys):
    ids = []
    run = recorded(lambda: ids.append(agent_workflow().send("A", "x").call_id))
    for ref in (ids[0][:6], f"op:{ids[0]}", f"op:{ids[0][:6]}"):
        code, out, _ = inspect(capsys, run, "--op", ref, "--json")
        assert code == 0 and json.loads(out)["ops"][0]["op_id"] == ids[0]


def test_an_unknown_or_ambiguous_op_is_a_usage_error(recorded, capsys):
    run = recorded(lambda: [agent_workflow().send("A", "x"), agent_workflow().send("A", "y")])
    code, _, err = inspect(capsys, run, "--op", "zzzz-none")
    assert code == 2 and "nothing recorded" in err
    code, _, err = inspect(capsys, run, "--op", "")
    assert code == 2
    code, _, err = inspect(capsys, "no-such-run", "--op", "abc")
    assert code == 2 and "no such run" in err


def test_turn_by_agent_and_number_finds_it_in_every_workflow(recorded, capsys):
    ids = {}

    def body():
        for name in ("W1", "W2"):
            ids[name] = agent_workflow(name=name).send("A", f"in {name}").call_id
    run = recorded(body)
    code, out, _ = inspect(capsys, run, "--turn", "A:0", "--json")
    found = {v["workflow_id"]: v["op_id"] for v in json.loads(out)["ops"]}
    assert code == 0 and found == ids                         # all of them, none refused
    code, out, _ = inspect(capsys, run, "--turn", "A:0")
    assert "2 turns fit" in out and "in W1" in out and "in W2" in out
    code, out, _ = inspect(capsys, run, "--turn", "W2:A:0", "--json")
    assert [v["workflow_id"] for v in json.loads(out)["ops"]] == ["W2"]


def test_turn_with_a_conversation_and_a_missing_turn(recorded, capsys):
    ids = []
    run = recorded(lambda: ids.append(agent_workflow().send("A", "x").call_id))
    _, out, _ = inspect(capsys, run, "--turn", "A:0", "--json")
    conv = json.loads(out)["ops"][0]["turn"]["conversation_id"]
    for spec in (f"wf:A:{conv}:0", f"A:{conv}:0", "wf:A:0"):
        code, out, _ = inspect(capsys, run, "--turn", spec, "--json")
        assert code == 0 and [v["op_id"] for v in json.loads(out)["ops"]] == ids, spec
    code, _, err = inspect(capsys, run, "--turn", "A:9")
    assert code == 2 and "nothing recorded" in err
    code, _, err = inspect(capsys, run, "--turn", "A:x")
    assert code == 2 and "turn number" in err


# -- long values -------------------------------------------------------------------------------
def test_long_values_are_cut_with_a_warning_unless_full(recorded, capsys):
    ids = []
    big = "word " * 1000                                       # 5000 characters
    run = recorded(lambda: ids.append(agent_workflow().send("A", big).call_id))
    code, out, err = inspect(capsys, run, "--op", ids[0])
    assert code == 0 and "more characters; --full shows them" in out
    assert big not in out
    assert "warning" in err and "--full" in err and "were cut" in err or "was cut" in err
    code, out, err = inspect(capsys, run, "--op", ids[0], "--full")
    assert big.strip() in out and err == ""
    code, out, err = inspect(capsys, run, "--op", ids[0], "--json")
    assert big in json.loads(out)["ops"][0]["turn"]["input"] and err == ""


def test_short_output_gives_no_warning(recorded, capsys):
    ids = []
    run = recorded(lambda: ids.append(agent_workflow().send("A", "short").call_id))
    assert inspect(capsys, run, "--op", ids[0])[2] == ""


def test_a_blob_value_is_read_back(recorded, capsys):
    ids = []
    huge = "x" * (BLOB_LIMIT + 100)
    run = recorded(lambda: ids.append(agent_workflow().send("A", huge).call_id))
    _, out, _ = inspect(capsys, run, "--op", ids[0], "--json")
    assert json.loads(out)["ops"][0]["turn"]["input"] == huge


# -- service ops and links ---------------------------------------------------------------------
def test_a_service_op_shows_inputs_output_and_one_hop_each_way(recorded, capsys):
    def body():
        wf = agent_workflow()
        ServiceNode(wf, "ask", lambda q: wf.send("A", q).content)
        wf.call("ask", "tariffs?")
    run = recorded(body)
    _, out, _ = inspect(capsys, run, "--turn", "A:0", "--json")
    turn_view, = json.loads(out)["ops"]
    parent, = turn_view["links"]["parents"]
    assert parent["edge"] == "call" and parent["node_id"] == "ask" and parent["kind"] == "service"
    _, out, _ = inspect(capsys, run, "--op", parent["op_id"], "--json")
    service, = json.loads(out)["ops"]
    assert service["service"]["inputs"] == {"args": ["tariffs?"], "kwargs": {}}
    assert "the answer is 1" in service["service"]["outputs"]
    assert [c["op_id"] for c in service["links"]["children"]] == [turn_view["op_id"]]
    _, text, _ = inspect(capsys, run, "--op", parent["op_id"])
    assert "INPUTS" in text and "OUTPUT" in text and "BEFORE (children)" in text


def test_a_failed_op_shows_its_error(recorded, capsys):
    def boom():
        raise ValueError("bad input")

    def body():
        wf = Workflow("wf", memory=None)
        ServiceNode(wf, "boom", boom)
        with pytest.raises(ValueError):
            wf.call("boom")
    run = recorded(body)
    from motif_ai.runtime.runstore import find_run
    store, _row = find_run(run)
    op_id = store._query("SELECT op_id FROM ops")[0]["op_id"]
    store.close()
    _, text, _ = inspect(capsys, run, "--op", op_id)
    assert "failed" in text and "ERROR" in text and "bad input" in text


# -- no application code, no second redaction --------------------------------------------------
def test_inspect_runs_no_application_code(recorded, tmp_path):
    marker = tmp_path / "marker"
    ids = []
    run = recorded(lambda: ids.append(agent_workflow().send("A", "x").call_id))
    (tmp_path / "app.py").write_text(f"open({str(marker)!r}, 'a').write('x')")
    import os
    env = dict(os.environ, MOTIF_AI_DATA_DIR=os.environ["MOTIF_AI_DATA_DIR"],
               PYTHONPATH=str(tmp_path))
    trace = ("import sys, runpy\n"
             "sys.argv=['motif-ai','inspect',%r,'--op',%r]\n"
             "runpy.run_module('motif_ai', run_name='__main__')\n" % (run, ids[0]))
    result = subprocess.run([sys.executable, "-c", trace], env=env, cwd=str(tmp_path),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not marker.exists()
    imported = subprocess.run(
        [sys.executable, "-c",
         "import sys; from motif_ai.cli import main; main(['inspect', %r, '--op', %r]);"
         "print(sorted(m for m in sys.modules if m == 'app'))" % (run, ids[0])],
        env=env, cwd=str(tmp_path), capture_output=True, text=True)
    assert imported.stdout.strip().endswith("[]")


def test_a_secret_never_reaches_the_output(recorded, capsys):
    ids = []
    run = recorded(lambda: ids.append(agent_workflow().send("A", f"my key is {CANARY}").call_id))
    for extra in ([], ["--full"], ["--json"]):
        _, out, err = inspect(capsys, run, "--op", ids[0], *extra)
        assert CANARY not in out + err
