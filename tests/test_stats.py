"""M7b-7c: stats, prompts, OTLP content and attributes, OpenAI cached tokens."""
from __future__ import annotations

import json
import time

import pytest

from motif_ai.core.providers import OpenAIChat
from motif_ai.runtime import stats
from motif_ai.runtime.config import ConfigError, load_config
from motif_ai.runtime.runstore import RunStore
from motif_ai.runtime.views import trace_otlp
from test_replay import env, motif  # noqa: F401  (fixtures and helpers)

NOW = time.time()


def seed(tmp_path):
    store = RunStore(str(tmp_path / "s.db"), create=True)
    store.begin_run(run_id="r1", application_id="app", argv=[], code_hash="h",
                    config={"observability": {"tags": ["env=ci"]}}, host={})
    conn = store._conn

    def turn(op, agent, model, cost, prompt_hash, state="done", at=NOW, tokens=(1000, 500)):
        conn.execute("INSERT INTO ops(run_id, op_id, seq, kind, workflow_id, agent_id, state, issued, started, ended)"
                     " VALUES ('r1',?,1,'agent','w',?,?,?,?,?)", (op, agent, state, at, at, at + 1))
        request = {"n": 1, "model": model, "served": model, "started": at, "latency_s": 1.0,
                   "prompt_tokens": tokens[0], "completion_tokens": tokens[1], "cost_usd": cost}
        conn.execute("INSERT INTO turn_provenance(run_id, op_id, workflow_id, agent_id, conversation_id, turn,"
                     " model_json, phases_json, reply_text, system_prompt) VALUES ('r1',?,'w',?,'c',1,?,?,?,?)",
                     (op, agent, json.dumps([request]),
                      json.dumps({"prompt_hash": prompt_hash, "objective": {"text": "o" * 300, "source": "prompt"}}),
                      "r" * 300, "sys"))
    turn("o1", "A", "m1", 0.5, "a" * 64)
    turn("o2", "A", "m2", None, "a" * 64)                                 # recorded with no price
    turn("o3", "B", "m1", 0.25, "b" * 64, state="failed", at=NOW - 10 * 86400)
    conn.execute("INSERT INTO feedback(run_id, fid, op_id, key, score, ts, source) VALUES ('r1','f1','o1','k',1,1,'code')")
    conn.execute("INSERT INTO feedback(run_id, fid, op_id, key, score, ts, source) VALUES ('r1','f2','o1','k',0,1,'code')")
    return store


def test_stats_by_agent_model_prompt_day(tmp_path):
    store = seed(tmp_path)
    by_agent = {g["key"]: g for g in stats.collect(store, "agent")}
    assert by_agent["A"]["turns"] == 2 and by_agent["A"]["cost_usd"] == 0.5 and by_agent["A"]["unpriced"] == 1
    assert by_agent["A"]["feedback_avg"] == 0.5 and by_agent["B"]["failed"] == 1
    by_model = {g["key"]: g for g in stats.collect(store, "model")}
    assert by_model["m1"]["requests"] == 2 and by_model["m1"]["cost_usd"] == 0.75
    assert by_model["m2"]["cost_usd"] is None and by_model["m2"]["unpriced"] == 1       # never shown as free
    assert {g["key"] for g in stats.collect(store, "prompt")} == {"a" * 12, "b" * 12}
    assert len(stats.collect(store, "day")) == 2
    with pytest.raises(stats.StatsError):
        stats.collect(store, "nope")


def test_stats_since_agent_and_price_filled_late(tmp_path):
    store = seed(tmp_path)
    recent = stats.collect(store, "agent", since=stats.parse_since("2d"))
    assert [g["key"] for g in recent] == ["A"]
    assert [g["key"] for g in stats.collect(store, "agent", agent="B")] == ["B"]
    priced = {g["key"]: g for g in stats.collect(store, "model", prices={"m2": {"input": 1.0, "output": 2.0}})}
    assert priced["m2"]["cost_usd"] == pytest.approx(0.002) and priced["m2"]["estimated"] == 1
    for bad in ("x", "7w", "2024-13-40"):
        with pytest.raises(stats.StatsError):
            stats.parse_since(bad)
    assert stats.parse_since(None) is None


def test_prompts(tmp_path):
    store = seed(tmp_path)
    rows = {r["hash"][:1]: r for r in stats.prompts(store)}
    assert rows["a"]["turns"] == 2 and rows["a"]["cost_usd"] == 0.5 and rows["a"]["feedback_avg"] == 0.5
    assert [r["agent"] for r in stats.prompts(store, "B")] == ["B"]


def test_otlp_content_levels_and_attributes(tmp_path):
    store = seed(tmp_path)
    run = store.list_runs()[0]

    def text(content):
        return "".join(trace_otlp(store, run, content=content))
    off, preview, full = text("off"), text("preview"), text("full")
    for body in (off, preview, full):
        assert "motif.cost_usd" in body and "motif.prompt_hash" in body and "motif.session" in body
        assert "motif.tag.env" in body
    assert "motif.objective" not in off and "motif.reply" not in off
    assert "o" * 200 in preview and "o" * 201 not in preview and "motif.system_prompt" not in preview
    assert "r" * 300 in full and "motif.system_prompt" in full


def test_otlp_content_configuration(tmp_path):
    (tmp_path / "motif-ai.toml").write_text('[observability]\notlp_content = "full"\n')
    assert load_config(str(tmp_path), env={})[0].otlp_content == "full"
    (tmp_path / "motif-ai.toml").write_text('[observability]\notlp_content = "all"\n')
    with pytest.raises(ConfigError):
        load_config(str(tmp_path), env={})
    (tmp_path / "motif-ai.toml").write_text("")
    assert load_config(str(tmp_path), env={})[0].otlp_content == "preview"


def test_cli_stats_prompts_and_trace_content(tmp_path, env):
    store = seed(tmp_path)
    store.close()
    env = dict(env, MOTIF_AI_DATA_DIR=str(tmp_path / "data"))
    import os, shutil
    os.makedirs(tmp_path / "data" / "runs")
    shutil.copy(tmp_path / "s.db", tmp_path / "data" / "runs" / "s.db")
    done = motif(tmp_path, env, "stats", "--by", "model", "--json")
    assert done.returncode == 0, done.stderr
    assert {g["key"] for g in json.loads(done.stdout)["groups"]} == {"m1", "m2"}
    csv = motif(tmp_path, env, "stats", "--csv")
    assert csv.stdout.splitlines()[0].startswith("agent,turns,runs")
    assert motif(tmp_path, env, "stats", "--since", "x").returncode == 2
    assert "a" * 12 in motif(tmp_path, env, "prompts").stdout
    assert motif(tmp_path, env, "trace", "r1", "--content", "full").returncode == 2        # text format
    out = motif(tmp_path, env, "trace", "r1", "--format", "otlp", "--content", "off")
    assert out.returncode == 0 and "motif.objective" not in out.stdout


# -- OpenAI cached tokens (so a cost is not overstated when caching hits) --------------------------
def test_openai_chat_cached_tokens_in_meta():
    from motif_ai.core.llm import LLM
    llm = LLM(model="gpt-4o", provider="openai", api_key="k")
    body = {"id": "x", "model": "gpt-4o", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 60}}}
    reply = OpenAIChat().parse_reply(llm, body, {})
    assert reply.meta["cached_tokens"] == 60
    body["usage"].pop("prompt_tokens_details")
    assert "cached_tokens" not in OpenAIChat().parse_reply(llm, body, {}).meta
    body["usage"]["prompt_tokens_details"] = {"cached_tokens": 0}
    assert "cached_tokens" not in OpenAIChat().parse_reply(llm, body, {}).meta


def test_openai_responses_and_streams_cached_tokens():
    from motif_ai.core.llm import LLM
    from motif_ai.core.providers import OpenAIResponses
    from motif_ai.core.pricing import cost_usd
    llm = LLM(model="gpt-4o", provider="openai-responses", api_key="k")
    body = {"id": "x", "model": "gpt-4o", "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "hi"}]}],
            "usage": {"input_tokens": 100, "output_tokens": 5, "input_tokens_details": {"cached_tokens": 40}}}
    reply = OpenAIResponses().parse_reply(llm, body, {})
    assert reply.meta["cached_tokens"] == 40
    price = {"input": 10.0, "output": 0.0, "cached_input": 1.0}
    assert cost_usd(price, reply.prompt_tokens, 0, reply.meta) == pytest.approx((60 * 10 + 40 * 1) / 1e6)

    done = {"type": "response.completed", "response": {"model": "gpt-4o", "usage": {
        "input_tokens": 9, "output_tokens": 1, "input_tokens_details": {"cached_tokens": 4}}}}
    gen = OpenAIResponses().parse_stream(llm, ["data: " + json.dumps(done)])
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        assert stop.value.meta["cached_tokens"] == 4


def test_stats_by_run_and_for_chosen_runs_only(tmp_path):
    store = seed(tmp_path)
    store.begin_run(run_id="r2", application_id="app", argv=[], code_hash="h", config={}, host={})
    store._conn.execute("INSERT INTO ops(run_id, op_id, seq, kind, workflow_id, agent_id, state, issued, started, ended)"
                        " VALUES ('r2','p1',1,'agent','w','A','done',?,?,?)", (NOW, NOW, NOW + 1))
    store._conn.execute("INSERT INTO turn_provenance(run_id, op_id, workflow_id, agent_id, conversation_id, turn,"
                        " model_json, phases_json, reply_text, system_prompt) VALUES ('r2','p1','w','A','c',1,?,?,'r','s')",
                        (json.dumps([{"n": 1, "model": "m1", "served": "m1", "prompt_tokens": 1, "completion_tokens": 1,
                                      "cost_usd": 2.0}]), json.dumps({})))
    every = {g["key"]: g for g in stats.collect(store, "run")}
    assert every["r1"]["turns"] == 3 and every["r1"]["cost_usd"] == 0.75 and every["r2"]["cost_usd"] == 2.0
    only = stats.collect(store, "run", runs={"r2"})
    assert [g["key"] for g in only] == ["r2"]
    assert [g["key"] for g in stats.collect(store, "agent", runs={"r1"})] == ["A", "B"]
    assert stats.collect(store, "run", runs=set()) == []
