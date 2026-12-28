"""M7b-7a-1: what a turn was for (objective), the agent's own prompt (hash), labels (``--tag``, ``annotate``)."""
from __future__ import annotations

import hashlib
import json

import pytest

from motif_ai.runtime.config import ConfigError, load_config, parse_tags
from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)

APP = '''
import motif_ai
from motif_ai import AgentNode, CustomLLM, MemoryConfig, ServiceNode, Workflow

def model(prompt, context=None, **kw):
    motif_ai.annotate(customer="acme", plan="pro", n=3)
    return "answer <motif_state>" + '{"summary": "s", "topic": "pricing", "intent": "find a plan"}' + "</motif_state>"

def plain(prompt, context=None, **kw):
    return "plain answer"

def double(x):
    motif_ai.annotate(step="doubling")
    return x * 2

wf = Workflow("w", memory=MemoryConfig(durable=True, min_similarity=None))
AgentNode(wf, "A", role="You are the pricing helper.", llm=CustomLLM(model))
AgentNode(wf, "P", role="Plain agent.", llm=CustomLLM(plain))
print("OUT", wf.send("A", "  Which   plan\\nis best for ten users?  ").content)
print("OUT", wf.send("P", "hello").content)
print("OUT", ServiceNode(wf, "S", double).execute(wf, 4))
motif_ai.annotate(outside="any op")                    # not inside an op: dropped, no error
wf.close_sync()
'''

HOOK = '''
def objective(prompt, belief):
    return "HOOK: " + prompt.upper()[:20] + " / " + str(sorted(belief))
'''


def run_app(tmp_path, env, *flags, hook=False):
    script = tmp_path / "app.py"
    script.write_text(APP)
    if hook:
        (tmp_path / "hooks.py").write_text(HOOK)
    done = motif(tmp_path, env, "run", str(script), *flags)
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    run = store.list_runs()[0]
    return store, run


def own_prompt_hash(name, role):
    """The hash of the prompt AgentNode builds from a role: only what the developer wrote, never the notes and
    instructions the SDK adds to it per turn."""
    from motif_ai import AgentNode, CustomLLM, Workflow
    agent = AgentNode(Workflow("h"), name, role=role, llm=CustomLLM(lambda p, **k: ""))
    return hashlib.sha256(agent.system_prompt.encode("utf-8")).hexdigest()


def turn(store, run_id, agent):
    return store._query("SELECT t.*, o.op_id AS oid FROM turn_provenance t JOIN ops o ON o.run_id=t.run_id AND "
                        "o.op_id=t.op_id WHERE t.run_id=? AND t.agent_id=?", (run_id, agent))[0]


def test_a_turn_records_the_users_words_the_belief_and_the_hash_of_the_agents_own_prompt(tmp_path, env):
    store, run = run_app(tmp_path, env)
    phases = json.loads(turn(store, run["run_id"], "A")["phases_json"])
    assert phases["objective"] == {"text": "Which plan is best for ten users?", "source": "prompt",
                                   "belief": {"topic": "pricing", "intent": "find a plan"}}
    assert phases["prompt_hash"] == own_prompt_hash("A", "You are the pricing helper.")
    plain = json.loads(turn(store, run["run_id"], "P")["phases_json"])
    assert plain["objective"] == {"text": "hello", "source": "prompt"}                   # no memory: no belief
    assert plain["prompt_hash"] == own_prompt_hash("P", "Plain agent.")
    assert phases["prompt_hash"] != plain["prompt_hash"]
    store.close()


def test_the_objective_hook_names_the_objective_and_a_broken_one_falls_back(tmp_path, env):
    store, run = run_app(tmp_path, env, hook=True)
    store.close()
    # a hook is opt-in configuration: the key and the environment variable both reach the recorder
    script = tmp_path / "app.py"
    done = motif(tmp_path, env, "run", str(script), MOTIF_AI_OBJECTIVE="hooks:objective")
    assert done.returncode == 0, done.stderr
    store = store_of(tmp_path)
    newest = store.list_runs()[0]
    objective = json.loads(turn(store, newest["run_id"], "A")["phases_json"])["objective"]
    assert objective["source"] == "hook" and objective["text"].startswith("HOOK: WHICH PLAN IS BE") \
        and "['intent', 'topic']" in objective["text"]
    store.close()
    done = motif(tmp_path, env, "run", str(script), MOTIF_AI_OBJECTIVE="nothere:missing")
    assert done.returncode == 0, done.stderr                       # the run is never failed by a hook
    store = store_of(tmp_path)
    objective = json.loads(turn(store, store.list_runs()[0]["run_id"], "A")["phases_json"])["objective"]
    assert objective["source"] == "prompt" and "observability.objective nothere:missing failed" in done.stderr
    store.close()


def test_annotations_are_kept_with_the_op_they_were_made_in_and_inspect_shows_them(tmp_path, env):
    store, run = run_app(tmp_path, env)
    op = turn(store, run["run_id"], "A")["oid"]
    notes = {r["key"]: json.loads(r["value"]) for r in store._query(
        "SELECT key, value FROM op_annotations WHERE run_id=? AND op_id=?", (run["run_id"], op))}
    assert notes == {"customer": "acme", "plan": "pro", "n": 3}
    service = store._query("SELECT key, value FROM op_annotations a JOIN ops o ON o.run_id=a.run_id AND "
                           "o.op_id=a.op_id WHERE a.run_id=? AND o.kind='service'", (run["run_id"],))
    assert [(r["key"], json.loads(r["value"])) for r in service] == [("step", "doubling")]       # a service call too
    store.close()
    shown = motif(tmp_path, env, "inspect", run["run_id"], "--op", op)
    assert shown.returncode == 0, shown.stderr
    assert 'labels    customer="acme"  n=3  plan="pro"' in shown.stdout
    assert "objective Which plan is best for ten users?   [prompt]" in shown.stdout
    assert "prompt    " in shown.stdout


def test_annotate_checks_what_it_is_given_and_does_nothing_outside_a_run():
    import motif_ai
    motif_ai.annotate(fine="yes")                                  # no runtime: nothing, no error
    with pytest.raises(ValueError, match="annotation key"):
        motif_ai.annotate(**{"bad key": 1})
    with pytest.raises(ValueError, match="not JSON"):
        motif_ai.annotate(x=object())
    with pytest.raises(ValueError, match="over 2000"):
        motif_ai.annotate(x="y" * 3000)


def test_tags_label_a_run_and_runs_list_finds_it_by_them(tmp_path, env):
    store, first = run_app(tmp_path, env, "--tag", "team=search", "--tag", "env=test")
    store.close()
    store, second = run_app(tmp_path, env, "--tag", "team=other")
    store.close()
    listed = motif(tmp_path, env, "runs", "list", "--json", "--tag", "team=search")
    runs = json.loads(listed.stdout)["runs"]
    assert [r["run_id"] for r in runs] == [first["run_id"]]
    both = json.loads(motif(tmp_path, env, "runs", "list", "--json", "--tag", "team=search", "--tag", "env=test").stdout)
    assert len(both["runs"]) == 1
    none = json.loads(motif(tmp_path, env, "runs", "list", "--json", "--tag", "team=search", "--tag", "env=prod").stdout)
    assert none["runs"] == []
    bad = motif(tmp_path, env, "runs", "list", "--tag", "nokey")
    assert bad.returncode != 0 and "--tag" in bad.stderr
    config = json.loads(first["config_json"])["observability"]
    assert config["tags"] == ["team=search", "env=test"]


def test_tag_rules_and_configuration(tmp_path, monkeypatch):
    assert parse_tags(["a=b", "c=d=e", "a=z"]) == {"a": "z", "c": "d=e"}
    for bad, why in ((["nokey"], "key=value"), (["bad key=1"], "key=value"), ([f"k={'v' * 201}"], "over 200"),
                     ([f"k{i}=1" for i in range(21)], "at most 20")):
        with pytest.raises(ValueError, match=why):
            parse_tags(bad)
    (tmp_path / "motif-ai.toml").write_text('[observability]\ntags = ["team=a"]\nobjective = "hooks:objective"\n')
    monkeypatch.delenv("MOTIF_AI_TAGS", raising=False)
    config, _ = load_config(str(tmp_path))
    assert config.tags == ("team=a",) and config.objective == "hooks:objective"
    monkeypatch.setenv("MOTIF_AI_TAGS", "x=1, y=2")
    assert load_config(str(tmp_path))[0].tags == ("x=1", "y=2")
    (tmp_path / "motif-ai.toml").write_text('[observability]\nobjective = "not a hook"\n')
    with pytest.raises(ConfigError, match='module:function'):
        load_config(str(tmp_path))
