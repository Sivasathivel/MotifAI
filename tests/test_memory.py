"""Tests for motif_ai.core.memory (storage layer)."""

import hashlib
import logging
import re
import threading

import pytest

from motif_ai import (
    MemoryStore,
    MemoryStoreError,
    MessageRecord,
    SQLiteBackend,
    StateNode,
    strip_control_blocks,
)
from motif_ai.core import memory
from motif_ai.core.embedding import split_by_token_offsets


class FakeEmbedder:
    """Deterministic bag-of-words vectors; "duty" and "tariff" are synonyms."""

    model_id, model_version, dimension = "fake", "1", 64
    max_tokens, symmetric = 512, True
    synonyms = {"duty": "tariff", "levy": "tariff"}

    def __init__(self):
        self.document_texts = []

    def chunk(self, text):
        return [text[i:i + 200] for i in range(0, len(text), 200)]

    def _vector(self, text):
        vector = [0.0] * self.dimension
        vector[0] = 0.01  # never a zero vector
        for word in re.findall(r"\w+", text.lower()):
            word = self.synonyms.get(word, word)
            vector[1 + int(hashlib.md5(word.encode()).hexdigest(), 16) % 63] += 1.0
        return vector

    def embed_documents(self, texts):
        self.document_texts.extend(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture(autouse=True)
def fake_default_embedder(monkeypatch):
    """Keep the tests independent of the real model."""
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


@pytest.fixture(params=[":memory:", "file"])
def db_path(request, tmp_path):
    return ":memory:" if request.param == ":memory:" else str(tmp_path / "memory.db")


@pytest.fixture
def store(db_path):
    with MemoryStore(db_path, vector_timeout=5) as s:
        yield s


def _node(**kwargs):
    return StateNode(**{"workflow_id": "wf", "agent_id": "a", **kwargs})


def _msg(turn, content, role="user", agent_id="a"):
    return MessageRecord("wf", agent_id, "c1", turn, role, content)


class GatedBackend(SQLiteBackend):
    """Holds every write until ``gate`` is set."""

    def __init__(self):
        super().__init__(":memory:")
        self.gate = threading.Event()

    def write(self, nodes, messages):
        assert self.gate.wait(5)
        super().write(nodes, messages)


class FailingBackend(SQLiteBackend):
    def write(self, nodes, messages):
        raise RuntimeError("disk full")


class TestStateNode:
    def test_json_round_trip(self):
        node = _node(parent_node_ids=["p"], refs=[{"agent_id": "b", "node_id": "n"}])
        node.set_belief("rate", 0.1, confidence=0.5, decay=0.9)
        node.set_agent_belief("Canada", "rate", 0.2, decay=0.8)
        node.set_state("floor", 3, pinned=True)
        assert StateNode.from_json(node.to_json()) == node

    def test_invalid_status_rejected(self):
        with pytest.raises(ValueError):
            _node(status="warm")

    def test_pinned_survives_value_change(self):
        node = _node()
        node.set_state("k", 1, pinned=True)
        node.set_state("k", 2)
        assert node.state_variables["k"] == {"value": 2, "pinned": True}
        node.set_state("k", 3, pinned=False)
        assert node.state_variables["k"]["pinned"] is False


class TestVersioning:
    def test_commit_assigns_increasing_seq_and_version(self, store):
        message, node = _msg(0, "hi"), _node()
        store.commit(nodes=[node], messages=[message])
        assert (message.seq, node.seq, node.version) == (1, 2, 1)
        store.commit(nodes=[node])
        assert (node.seq, node.version) == (3, 2)

    def test_earlier_versions_are_kept(self, store):
        node = _node(summary="first")
        store.commit(nodes=[node])
        node.summary = "second"
        store.commit(nodes=[node])
        history = store.node_history("wf")
        assert [(n.version, n.summary) for n in history] == [(1, "first"), (2, "second")]
        assert store.get_node("wf", node.node_id).summary == "second"

    def test_updated_seq_changes_only_for_rewritten_entries(self, store):
        node = _node()
        node.set_state("kept", 1)
        node.set_state("changed", 1)
        node.set_belief("b", "x")
        node.set_agent_belief("other", "b", "y")
        store.commit(nodes=[node])
        first = node.seq
        node.set_state("changed", 2)
        store.commit(nodes=[node])
        saved = store.get_node("wf", node.node_id)
        assert saved.state_variables["kept"]["updated_seq"] == first
        assert saved.state_variables["changed"]["updated_seq"] == node.seq
        assert saved.beliefs["level1"]["b"]["updated_seq"] == first
        assert saved.beliefs["level2"]["other"]["b"]["updated_seq"] == first

    def test_mutation_after_commit_does_not_leak(self, store):
        node = _node()
        node.set_state("k", [1])
        store.commit(nodes=[node])
        node.state_variables["k"]["value"].append(2)
        assert store.get_node("wf", node.node_id).state_variables["k"]["value"] == [1]

    def test_unserialisable_value_queues_nothing(self, store):
        good, bad = _node(), _node()
        bad.set_state("k", object())
        with pytest.raises(MemoryStoreError):
            store.commit(nodes=[good, bad], messages=[_msg(0, "hi")])
        assert store.node_history("wf") == []
        assert store.get_messages("wf", "a") == []

    def test_missing_node_is_none(self, store):
        assert store.get_node("wf", "nope") is None


class TestMessages:
    def test_content_stored_verbatim_and_linked_to_node(self, store):
        raw = 'answer\n<motif_state>{"topic": "x"}</motif_state>'
        messages = [_msg(t, f"turn {t}") for t in range(3)] + [_msg(1, raw, "assistant")]
        node = _node(conversation_id="c1", turn_start=1, turn_end=1)
        store.commit(nodes=[node], messages=messages)
        assert [m.content for m in store.messages_for_node(node)] == ["turn 1", raw]

    def test_scoped_by_agent(self, store):
        store.commit(messages=[_msg(0, "mine"), _msg(0, "theirs", agent_id="b")])
        assert [m.content for m in store.get_messages("wf", "a")] == ["mine"]


class TestSearch:
    def test_finds_by_topic_and_summary(self, store):
        tariff = _node(topic="tariffs", summary="steel duty set to ten percent")
        dairy = _node(topic="dairy", summary="supply management")
        store.commit(nodes=[tariff, dairy])
        store.flush()
        found = store.search_nodes("wf", "a", "what was the steel duty?")
        assert [n.node_id for n in found] == [tariff.node_id]

    def test_scoped_by_agent_and_workflow(self, store):
        store.commit(nodes=[_node(agent_id="b", topic="steel"),
                            _node(workflow_id="other", topic="steel")])
        store.flush()
        assert store.search_nodes("wf", "a", "steel") == []

    def test_superseded_versions_and_merged_nodes_excluded(self, store):
        node = _node(topic="steel")
        store.commit(nodes=[node])
        node.topic = "aluminium"
        store.commit(nodes=[node])
        store.flush()
        assert store.search_nodes("wf", "a", "steel") == []
        assert len(store.search_nodes("wf", "a", "aluminium")) == 1
        node.status, node.merged_into = "merged", "child"
        store.commit(nodes=[node])
        store.flush()
        assert store.search_nodes("wf", "a", "aluminium") == []

    @pytest.mark.parametrize("query", ["", "?!", 'steel" OR (', "NOT AND NEAR *", "col:steel -x"])
    def test_user_input_is_never_fts_syntax(self, store, query):
        store.commit(nodes=[_node(topic="steel")], messages=[_msg(0, "steel")])
        store.flush()
        store.search_nodes("wf", "a", query)
        store.search_messages("wf", "a", query)

    def test_search_messages(self, store):
        store.commit(messages=[_msg(0, "my account number is 4471"), _msg(1, "thanks")])
        store.flush()
        assert [m.turn for m in store.search_messages("wf", "a", "account number")] == [0]


class TestWriteBehind:
    def test_commit_does_not_wait_and_node_is_readable(self):
        backend = GatedBackend()
        with MemoryStore(backend=backend) as store:
            node = _node(summary="queued")
            store.commit(nodes=[node])  # would deadlock if it waited for the write
            assert store.get_node("wf", node.node_id).summary == "queued"
            with pytest.raises(MemoryStoreError, match="timed out"):
                store.flush(timeout=0.05)
            backend.gate.set()
            store.flush(timeout=5)
            assert backend.get_node("wf", node.node_id).summary == "queued"

    def test_failed_write_is_reported_and_node_stays_readable(self):
        store = MemoryStore(backend=FailingBackend())
        node = _node()
        store.commit(nodes=[node])
        with pytest.raises(MemoryStoreError, match="disk full"):
            store.flush(timeout=5)
        assert store.get_node("wf", node.node_id) is not None
        store.close()

    def test_close_reports_unflushed_failure(self):
        store = MemoryStore(backend=FailingBackend())
        store.commit(nodes=[_node()])
        with pytest.raises(MemoryStoreError, match="disk full"):
            store.close()

    def test_backend_write_is_atomic(self, db_path):
        backend = SQLiteBackend(db_path)
        node = _node()
        node.seq, node.version = 2, 1
        message = _msg(0, "steel")
        message.seq = 1
        with pytest.raises(Exception):
            backend.write([node, node], [message])  # the second node insert collides
        assert backend.max_seq() == 0
        assert backend.search_messages("wf", "a", "steel") == []
        backend.close()

    def test_unopenable_database_raises_memory_error(self, tmp_path):
        with pytest.raises(MemoryStoreError, match="Could not open"):
            MemoryStore(str(tmp_path / "missing" / "m.db"))

    def test_commit_after_close_rejected(self):
        store = MemoryStore()
        store.close()
        store.close()  # idempotent
        with pytest.raises(MemoryStoreError, match="closed"):
            store.commit(nodes=[_node()])

    def test_concurrent_commits(self, store):
        def worker(agent_id):
            for turn in range(25):
                store.commit(
                    nodes=[_node(agent_id=agent_id)],
                    messages=[_msg(turn, "x", agent_id=agent_id)],
                )

        threads = [threading.Thread(target=worker, args=(f"a{i}",)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        nodes = store.node_history("wf")
        assert len(nodes) == 100
        assert len({n.seq for n in nodes}) == 100
        assert len(store.get_messages("wf", "a0")) == 25


class TestReplayAndPersistence:
    def test_replay_returns_latest_and_point_in_time(self, store):
        root = _node(summary="v1")
        store.commit(nodes=[root])
        checkpoint = root.seq
        child = _node(parent_node_ids=[root.node_id])
        root.summary = "v2"
        store.commit(nodes=[root, child])
        assert store.replay("wf") == {root.node_id: root, child.node_id: child}
        past = store.replay("wf", up_to_seq=checkpoint)
        assert [n.summary for n in past.values()] == ["v1"]

    def test_state_survives_reopen(self, tmp_path):
        path = str(tmp_path / "memory.db")
        node = _node(summary="before restart")
        with MemoryStore(path) as store:
            store.commit(nodes=[node], messages=[_msg(0, "hi")])
        with MemoryStore(path) as store:
            assert store.replay("wf")[node.node_id].summary == "before restart"
            store.commit(nodes=[node])
            store.flush()
            assert node.version == 2
            assert node.seq == 3

    def test_edges_recorded_once(self):
        backend = SQLiteBackend()
        with MemoryStore(backend=backend) as store:
            node = _node(node_id="n", parent_node_ids=["p"],
                         refs=[{"agent_id": "b", "node_id": "r"}])
            store.commit(nodes=[node])
            store.commit(nodes=[node])
            store.flush()
            rows = backend._read(
                "SELECT src_node_id, dst_agent_id, dst_node_id, kind FROM edges ORDER BY kind"
            )
        assert rows == [("n", "a", "p", "parent"), ("n", "b", "r", "ref")]


def _turn(store, turn, user, reply="ok", agent_id="a", **node_fields):
    """Commit one exchange and the node that links to it."""
    node = _node(agent_id=agent_id, conversation_id="c1",
                 turn_start=turn, turn_end=turn, **node_fields)
    store.commit(
        nodes=[node],
        messages=[_msg(turn, user, agent_id=agent_id),
                  _msg(turn, reply, "assistant", agent_id=agent_id)],
    )
    return node


class TestIntentAndStateSearch:
    @pytest.mark.parametrize("query", [
        "retaliate",           # intent
        "account number",      # state variable key
        "4471",                # state variable value
        "supply management",   # first-order belief value
        "Canada quota",        # second-order belief
    ])
    def test_keyword_search_covers_all_node_text(self, store, query):
        node = _node(intent="avoid having to retaliate")
        node.set_state("account_number", "4471")
        node.set_belief("dairy", "supply management")
        node.set_agent_belief("Canada", "quota", "firm")
        store.commit(nodes=[node, _node(topic="unrelated")])
        store.flush()
        assert [n.node_id for n in store.search_nodes("wf", "a", query)] == [node.node_id]

    def test_stemming(self, store):
        store.commit(nodes=[_node(summary="they are negotiating")])
        store.flush()
        assert len(store.search_nodes("wf", "a", "negotiate")) == 1

    def test_stopwords_alone_match_nothing(self, store):
        store.commit(nodes=[_node(summary="what is the plan")])
        store.flush()
        assert store.search_nodes("wf", "a", "what is the") == []


class TestCurrentState:
    def test_latest_write_wins_across_nodes(self, store):
        first, second = _node(), _node()
        first.set_state("rate", 1, pinned=True)
        first.set_state("floor", 5)
        first.set_belief("mood", "calm", confidence=0.4, decay=0.9)
        first.set_agent_belief("Canada", "stance", "firm", decay=0.8)
        store.commit(nodes=[first])
        checkpoint = first.seq
        second.set_state("rate", 2, pinned=True)
        store.commit(nodes=[second])

        state = store.current_state("wf", "a")
        assert state["state_variables"]["rate"] == {
            "value": 2, "pinned": True, "updated_seq": second.seq}
        assert state["state_variables"]["floor"]["value"] == 5
        assert state["beliefs"]["level1"]["mood"]["confidence"] == 0.4
        assert state["beliefs"]["level1_decay"] == {"mood": 0.9}
        assert state["beliefs"]["level2"]["Canada"]["stance"]["value"] == "firm"
        assert state["beliefs"]["level2_decay"] == {"Canada": {"stance": 0.8}}
        past = store.current_state("wf", "a", up_to_seq=checkpoint)
        assert past["state_variables"]["rate"]["value"] == 1

    def test_carried_entry_does_not_override_a_later_write(self, store):
        old = _node()
        old.set_state("k", "old")
        store.commit(nodes=[old])
        newer = _node()
        newer.set_state("k", "new")
        store.commit(nodes=[newer])
        carrier = _node()  # as a merge would: copies the entry with its seq
        carrier.state_variables["k"] = dict(old.state_variables["k"])
        store.commit(nodes=[carrier])
        assert store.current_state("wf", "a")["state_variables"]["k"]["value"] == "new"

    def test_survives_reopen_and_is_scoped_by_agent(self, tmp_path):
        path = str(tmp_path / "m.db")
        mine, theirs = _node(), _node(agent_id="b")
        mine.set_state("k", {"nested": [1]})
        theirs.set_state("other", 1)
        with MemoryStore(path) as store:
            store.commit(nodes=[mine, theirs])
        with MemoryStore(path) as store:
            variables = store.current_state("wf", "a")["state_variables"]
        assert list(variables) == ["k"]
        assert variables["k"]["value"] == {"nested": [1]}


class TestHybridSearch:
    def test_vector_finds_different_wording(self, store):
        target = _turn(store, 0, "the duty")
        _turn(store, 1, "dairy quota")
        store.wait_for_embeddings(5)
        top = store.search("wf", "a", "tariff", limit=1)[0]
        assert (top.node.node_id, top.sources) == (target.node_id, ("vector",))

    def test_hit_found_by_both_channels_ranks_first(self, store):
        _turn(store, 0, "dairy quota")
        target = _turn(store, 1, "steel tariff", summary="steel tariff")
        store.wait_for_embeddings(5)
        top = store.search("wf", "a", "steel tariff")[0]
        assert top.node.node_id == target.node_id
        assert top.sources == ("keyword", "vector")

    def test_follows_merged_into(self, store):
        old = _turn(store, 0, "the duty is ten percent")
        child = _turn(store, 1, "dairy quota", parent_node_ids=[old.node_id])
        old.status, old.merged_into = "merged", child.node_id
        store.commit(nodes=[old])
        store.wait_for_embeddings(5)
        hits = store.search("wf", "a", "tariff percent")
        assert [h.node.node_id for h in hits] == [child.node_id]

    def test_merge_cycle_does_not_hang(self, store):
        node = _turn(store, 0, "steel")
        node.status, node.merged_into = "merged", node.node_id
        store.commit(nodes=[node])
        store.wait_for_embeddings(5)
        assert store.search("wf", "a", "steel") == []

    def test_agents_and_workflows_are_isolated(self, store):
        _turn(store, 0, "steel tariff", agent_id="b")
        store.wait_for_embeddings(5)
        assert store.search("wf", "a", "steel tariff") == []
        assert store.search("other", "b", "steel tariff") == []

    def test_empty_query_and_zero_limit(self, store):
        _turn(store, 0, "steel")
        assert store.search("wf", "a", "   ") == []
        assert store.search("wf", "a", "steel", limit=0) == []


class TestEmbedding:
    def test_state_block_is_not_embedded_but_is_stored(self):
        embedder = FakeEmbedder()
        raw = 'Hello <motif_state>{"topic": "secret"}</motif_state>'
        with MemoryStore(embedder=embedder) as store:
            store.commit(messages=[_msg(0, raw, "assistant"), _msg(0, "tool out", "tool")])
            store.wait_for_embeddings(5)
            assert embedder.document_texts == ["Hello"]
            assert store.get_messages("wf", "a")[0].content == raw

    def test_strip_control_blocks(self):
        assert strip_control_blocks("<motif_recall>q</motif_recall>a") == "a"
        assert strip_control_blocks('{"x": 1}\n<motif_state>{') == '{"x": 1}'

    def test_long_message_is_chunked_and_deduplicated(self):
        with MemoryStore(vector_timeout=5) as store:
            store.commit(messages=[_msg(0, "steel " * 200)])
            store.wait_for_embeddings(5)
            vector = FakeEmbedder().embed_query("steel")
            assert store.backend._read("SELECT COUNT(*) FROM message_chunks")[0][0] > 1
            assert len(store.backend.vector_search("wf", "a", vector, 10)) == 1

    def test_query_vector_is_reused_for_the_stored_message(self):
        embedder = FakeEmbedder()
        with MemoryStore(embedder=embedder, vector_timeout=5) as store:
            store.search("wf", "a", "what is the duty")
            store.commit(messages=[_msg(0, "what is the duty")])
            store.wait_for_embeddings(5)
        assert embedder.document_texts == []

    def test_missing_vectors_are_backfilled_and_models_kept_apart(self, tmp_path):
        path = str(tmp_path / "m.db")
        with MemoryStore(path) as store:
            store.commit(messages=[_msg(0, "steel")])
            store.wait_for_embeddings(5)
        newer = FakeEmbedder()
        newer.model_version = "2"
        with MemoryStore(path, embedder=newer) as store:
            store.wait_for_embeddings(5)
            assert newer.document_texts == ["steel"]
            counts = store.backend._read(
                "SELECT COUNT(*) FROM message_chunks GROUP BY model_key")
        assert counts == [(1,), (1,)]
        same = FakeEmbedder()
        with MemoryStore(path, embedder=same) as store:
            store.wait_for_embeddings(5)
        assert same.document_texts == []

    def test_embedding_failure_does_not_fail_writes(self, caplog):
        class Broken(FakeEmbedder):
            def embed_documents(self, texts):
                raise RuntimeError("model crashed")

        with MemoryStore(embedder=Broken()) as store:
            store.commit(messages=[_msg(0, "steel"), _msg(1, "dairy")])
            store.wait_for_embeddings(5)
            assert len(store.get_messages("wf", "a")) == 2
        assert [r for r in caplog.records if "model crashed" in r.message]
        assert len(caplog.records) == 1  # repeats are suppressed

    def test_split_by_token_offsets(self):
        text = "abcdefghij"
        offsets = [(i, i + 1) for i in range(10)]
        assert split_by_token_offsets(text, offsets, 20, 2) == [text]
        assert split_by_token_offsets(text, offsets, 4, 1) == ["abcd", "defg", "ghij"]
        assert split_by_token_offsets("  ", [], 4, 1) == []
        with pytest.raises(ValueError):
            split_by_token_offsets(text, offsets, 2, 2)


def _broken_model():
    raise ImportError("no model files")


class TestRequireVectors:
    def test_default_raises_with_cause_and_remedy(self, monkeypatch):
        monkeypatch.setattr(memory, "default_embedder", _broken_model)
        with pytest.raises(MemoryStoreError, match="no model files.*require_vectors=False"):
            MemoryStore()

    def test_false_uses_keywords_only_and_warns_once(self, monkeypatch, caplog):
        monkeypatch.setattr(memory, "default_embedder", _broken_model)
        with caplog.at_level(logging.WARNING):
            with MemoryStore(require_vectors=False) as store:
                assert not store.vectors_enabled
                node = _turn(store, 0, "steel")
                store.wait_for_embeddings(5)
                for _ in range(3):
                    hits = store.search("wf", "a", "steel")
        assert [(h.node.node_id, h.sources) for h in hits] == [(node.node_id, ("keyword",))]
        assert len(caplog.records) == 1

    def test_wrong_dimension_is_a_startup_failure(self):
        class Wrong(FakeEmbedder):
            def embed_query(self, text):
                return [1.0]

        with pytest.raises(MemoryStoreError, match="expected 64"):
            MemoryStore(embedder=Wrong())

    def test_backend_without_vector_support(self):
        class KeywordOnly:
            def __init__(self):
                self._inner = SQLiteBackend()

            def __getattr__(self, name):
                if name == "enable_vectors":
                    raise AttributeError(name)
                return getattr(self._inner, name)

        with pytest.raises(MemoryStoreError, match="does not support vector search"):
            MemoryStore(backend=KeywordOnly())
        with MemoryStore(backend=KeywordOnly(), require_vectors=False) as store:
            assert not store.vectors_enabled

    @pytest.mark.parametrize("require_vectors", [True, False])
    def test_query_failure_during_a_turn_never_raises(self, require_vectors, caplog):
        class FailsLater(FakeEmbedder):
            def embed_query(self, text):
                if text != "warm up":
                    raise RuntimeError("query failed")
                return super().embed_query(text)

        with MemoryStore(embedder=FailsLater(), require_vectors=require_vectors) as store:
            node = _turn(store, 0, "steel")
            store.wait_for_embeddings(5)
            hits = store.search("wf", "a", "steel")
        assert [h.node.node_id for h in hits] == [node.node_id]
        assert "keyword search only" in caplog.text

    def test_slow_vector_search_times_out_and_is_bounded(self, caplog):
        release = threading.Event()

        class Slow(FakeEmbedder):
            def embed_query(self, text):
                if text != "warm up":
                    release.wait(5)
                return super().embed_query(text)

        with MemoryStore(embedder=Slow(), vector_timeout=0.05) as store:
            node = _turn(store, 0, "steel")
            store.wait_for_embeddings(5)
            results = [store.search("wf", "a", "steel") for _ in range(6)]
            stuck = [t for t in threading.enumerate() if t.name == "motif-memory-query"]
            release.set()
        assert all([h.node.node_id for h in r] == [node.node_id] for r in results)
        assert len(stuck) <= 4
        assert "exceeded" in caplog.text and "busy" in caplog.text


@pytest.mark.parametrize("version, hinted", [("13.6.1", True), ("14.0", False), ("", False)])
def test_old_macos_hint(version, hinted):
    import platform
    from unittest import mock

    with mock.patch.object(platform, "mac_ver", return_value=(version, ("", "", ""), "")):
        assert bool(memory._old_macos_hint()) is hinted


# ---------------------------------------------------------------------------
# Reads do not do the writing
# ---------------------------------------------------------------------------

def test_reads_do_not_wait_for_queued_writes_and_still_see_them(monkeypatch):
    store = MemoryStore(embedder=FakeEmbedder())
    gate = threading.Event()
    real = store.backend.write

    def held(nodes, messages):
        assert gate.wait(10)
        real(nodes, messages)

    monkeypatch.setattr(store.backend, "write", held)
    for turn, value in enumerate(("old", "new")):
        node = StateNode(workflow_id="w", agent_id="a", conversation_id="c",
                         turn_start=turn, turn_end=turn)
        node.set_state("k", value, pinned=True)
        store.commit(nodes=[node],
                     messages=[MessageRecord("w", "a", "c", turn, "user", value)])
    result = {}

    def read():
        result["state"] = store.current_state("w", "a")
        result["messages"] = store.get_messages("w", "a")

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    thread.join(2)
    blocked = thread.is_alive()
    gate.set()
    thread.join(10)
    assert not blocked, "a read waited for the queued writes"
    assert result["state"]["state_variables"]["k"]["value"] == "new"
    assert [m.content for m in result["messages"]] == ["old", "new"]
    store.flush()
    assert store.current_state("w", "a") == result["state"]
    assert [m.content for m in store.get_messages("w", "a")] == ["old", "new"]
    store.close()
