"""MEMCHG-3 / TD-3: PreparedTurn says what the prompt was built from (shown nodes with versions,
every search with its hits, scores, channels and fallback reason).  Filled always, stored never."""
from __future__ import annotations

import json
import threading
import time

import pytest

from motif_ai import AgentNode, CustomLLM, MemoryConfig, Workflow
from motif_ai.core import memory
from motif_ai.core.agent_memory import PreparedTurn
from motif_ai.core.memory import MemoryStore, configure_vector_search
from test_memory import FakeEmbedder


@pytest.fixture(autouse=True)
def _fake(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)
    configure_vector_search()
    yield
    configure_vector_search()


TOPICS = ["tariff on steel", "shipping schedule", "customs paperwork", "refund policy",
          "warehouse audit", "tariff on aluminium"]


def _workflow(**config):
    counter = {"n": 0}

    def generate(prompt, context=None, **kw):
        counter["n"] += 1
        return "ok <motif_state>" + json.dumps({"summary": f"summary {counter['n']}",
                                                "topic": "t"}) + "</motif_state>"

    options = dict(durable=False, min_similarity=None, hot_node_cap=2, retrieval_limit=3)
    options.update(config)
    wf = Workflow("prov", memory=MemoryConfig(**options))
    AgentNode(wf, "A", role="r", llm=CustomLLM(generate))
    agent = wf.agent_states["A"].memory
    prepared = []
    original = agent.prepare

    def capture(*a, **k):
        result = original(*a, **k)
        prepared.append(result)
        return result
    agent.prepare = capture
    return wf, agent, prepared


def _talk(wf, agent, count=6, last="what about the tariff on steel?"):
    for i, topic in enumerate(TOPICS[:count - 1]):
        wf.send("A", f"turn {i}: {topic}")
        agent.wait_pending(10)
        wf.memory_store.wait_for_embeddings(10)         # a slow runner has not embedded yet
    wf.send("A", last)
    agent.wait_pending(10)
    wf.memory_store.wait_for_embeddings(10)


def test_shown_nodes_carry_the_version_of_each_hot_node():
    wf, agent, prepared = _workflow()
    _talk(wf, agent)
    last = prepared[-1]
    hot = {n["node_id"]: n for n in last.shown_nodes if n["kind"] == "hot"}
    assert hot and all(isinstance(n["version"], int) for n in hot.values())
    assert {n["agent_id"] for n in hot.values()} == {"A"}
    assert set(hot) <= last.shown_ids
    current = {n.node_id: n.version for n in agent.live_nodes()}
    for node_id, entry in hot.items():
        assert entry["version"] <= current.get(node_id, entry["version"])
    wf.close_sync()


def test_a_search_records_every_hit_with_similarity_channels_and_outcome():
    wf, agent, prepared = _workflow()
    _talk(wf, agent)
    last = prepared[-1]
    search = next(r for r in last.retrievals if r["phase"] == "pre")
    assert search["query"].startswith("what about the tariff")
    assert search["fallback"] is None and search["hits"]
    for hit in search["hits"]:
        assert set(hit) == {"agent_id", "node_id", "version", "similarity", "channels", "outcome"}
        assert hit["outcome"] in {"used", "already-shown", "over-limit"}
        assert set(hit["channels"]) <= {"keyword", "vector"} and hit["channels"]
    used = {h["node_id"] for h in search["hits"] if h["outcome"] == "used"}
    assert used and used <= last.shown_ids              # what the prompt got is what was recorded
    assert any(h["similarity"] is not None for h in search["hits"])
    wf.close_sync()


def test_hits_beyond_the_limit_are_recorded_as_such():
    wf, agent, prepared = _workflow(retrieval_limit=1)
    _talk(wf, agent, last="tariff steel shipping customs refund warehouse aluminium")
    hits = next(r for r in prepared[-1].retrievals if r["phase"] == "pre")["hits"]
    assert [h["outcome"] for h in hits].count("used") == 1
    assert "over-limit" in {h["outcome"] for h in hits}
    wf.close_sync()


def test_a_turn_without_a_search_has_an_empty_record_and_no_fallback():
    wf, agent, prepared = _workflow()
    wf.send("A", "first words")                         # an empty store: nothing to search
    first = prepared[0]
    assert first.retrievals == [] and first.vector_fallback is None
    wf2, agent2, prepared2 = _workflow(retrieval_limit=0)
    _talk(wf2, agent2)
    assert all(h["hits"] == [] for r in prepared2[-1].retrievals for h in [r])
    wf.close_sync()
    wf2.close_sync()


def test_lagged_retrieval_records_the_search_of_the_previous_turn():
    wf, agent, prepared = _workflow(retrieval_mode="lagged")
    for i, topic in enumerate(TOPICS):
        wf.send("A", f"turn {i}: {topic}")
        agent.wait_pending(10)
        time.sleep(0.05)                                # let the background search finish
    searches = [r for p in prepared for r in p.retrievals]
    assert searches and all(r["phase"] == "lagged" for r in searches)
    queries = [p.user_input for p in prepared]
    assert all(r["query"] in queries[:-1] for r in searches)   # always an earlier turn's input
    wf.close_sync()


def test_a_recall_adds_its_own_record_and_leaves_the_first_alone():
    wf, agent, prepared = _workflow()
    _talk(wf, agent)
    before = prepared[-1]
    after = agent.recall_turn(before, "tariff on aluminium")
    assert [r["phase"] for r in after.retrievals] == [r["phase"] for r in before.retrievals] + ["recall"]
    assert after.retrievals[-1]["query"] == "tariff on aluminium" and after.retrievals[-1]["hits"]
    assert len(before.retrievals) == len(after.retrievals) - 1       # the original is not mutated
    wf.close_sync()


# -- TD-3: why a search used keywords only ----------------------------------------------------
class SlowEmbedder(FakeEmbedder):
    delay = 0.0

    def embed_query(self, text):
        time.sleep(self.delay)
        return super().embed_query(text)


class BrokenEmbedder(FakeEmbedder):
    broken = False

    def embed_query(self, text):
        if self.broken:
            raise RuntimeError("model unavailable")
        return super().embed_query(text)


def _store(embedder, **kw):
    store = MemoryStore(embedder=embedder, require_vectors=True, **kw)
    return store


def test_the_store_reports_each_reason_for_the_calling_thread():
    slow = SlowEmbedder()
    slow.delay = 0.3
    store = _store(slow, vector_timeout=0.05)
    store.search("w", "a", "tariff")
    assert store.last_search_fallback() == "timeout"
    store.search("w", "a", "tariff")
    store.vector_timeout = None
    slow.delay = 0.0
    store.search("w", "a", "tariff")
    assert store.last_search_fallback() is None            # reset by the next search

    broken = BrokenEmbedder()
    store = _store(broken, vector_timeout=2.0)
    broken.broken = True                                # fails after the warm-up, as a model can
    store.search("w", "a", "tariff")
    assert store.last_search_fallback() == "error"

    configure_vector_search(slots=1, wait=False)
    gate = SlowEmbedder()
    gate.delay = 0.4
    store = _store(gate, vector_timeout=2.0)
    holder = threading.Thread(target=lambda: store.search("w", "a", "tariff"))
    holder.start()
    time.sleep(0.1)
    store.search("w", "a", "tariff")
    assert store.last_search_fallback() == "busy"
    holder.join(5)


def test_the_reason_belongs_to_the_thread_that_searched():
    slow = SlowEmbedder()
    slow.delay = 0.3
    store = _store(slow, vector_timeout=0.05)
    seen = {}

    def other():
        seen["before"] = store.last_search_fallback()
        store.search("w", "a", "tariff")
        seen["after"] = store.last_search_fallback()
    store.search("w", "a", "tariff")                    # this thread fell back
    t = threading.Thread(target=other)
    t.start()
    t.join(5)
    assert seen["before"] is None and seen["after"] == "timeout"
    assert store.last_search_fallback() == "timeout"


def test_a_prepared_turn_names_the_fallback_of_its_search(monkeypatch):
    wf, agent, prepared = _workflow()
    store = wf.memory_store
    _talk(wf, agent, count=4)
    original = store._embedder.embed_query
    monkeypatch.setattr(store._embedder, "embed_query",
                        lambda text: (time.sleep(0.5), original(text))[1])
    store.vector_timeout = 0.05
    wf.send("A", "tariff on steel again")
    agent.wait_pending(10)
    last = prepared[-1]
    assert last.vector_fallback == "timeout"
    assert [r["fallback"] for r in last.retrievals] == ["timeout"]
    assert last.retrievals[0]["hits"]                   # keywords still answered
    wf.close_sync()


def test_the_new_fields_are_optional_and_nothing_else_changes():
    plain = PreparedTurn(1, "c", "hi", "sys", [])
    assert plain.shown_nodes == [] and plain.retrievals == [] and plain.vector_fallback is None
    first = PreparedTurn(1, "c", "hi", "sys", [], retrievals=[{"fallback": None}, {"fallback": "busy"},
                                                              {"fallback": "error"}])
    assert first.vector_fallback == "busy"              # the first reason seen


def test_provenance_is_not_stored_by_memory():
    wf, agent, prepared = _workflow()
    _talk(wf, agent)
    store = wf.memory_store
    stored = json.dumps([m.content for m in store.get_messages("prov", "A")])
    assert "already-shown" not in stored and "channels" not in stored
    nodes = json.dumps({k: v.state_variables for k, v in store.replay("prov", "A").items()})
    assert "retrievals" not in nodes
    wf.close_sync()
