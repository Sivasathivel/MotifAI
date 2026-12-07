"""Retries, vector similarity, and a Workflow running against a fake AgentOS."""

import grpc
import pytest

from motif_ai import (
    AgentNode,
    CustomLLM,
    MemoryConfig,
    MemoryStore,
    MemoryStoreError,
    MessageRecord,
    RetryPolicy,
    StateNode,
    Workflow,
)
from motif_ai.agentos import GrpcMemoryBackend
from motif_ai.agentos.memory_client import message_from_proto, message_to_proto
from motif_ai.core import memory
from test_agentos import (  # noqa: F401  (fixtures are used by name)
    EmbedderService,
    StateService,
    agentos,
    clean_environment,
    plaintext,
)
from test_memory import FakeEmbedder


class FlakyState(StateService):
    """Fails the first ``failures`` calls of MaxSeq with ``code``."""

    def __init__(self, failures, code=grpc.StatusCode.UNAVAILABLE, **kwargs):
        super().__init__(**kwargs)
        self.failures, self.code, self.attempts = failures, code, 0

    def MaxSeq(self, request, context):
        self.attempts += 1
        if self.attempts <= self.failures:
            context.abort(self.code, "try later")
        return super().MaxSeq(request, context)


FAST = RetryPolicy(max_attempts=3, initial_delay=0.01, max_delay=0.02)


# ---------------------------------------------------------------------------
# RetryPolicy
# ---------------------------------------------------------------------------

def test_default_policy_is_no_retries():
    assert RetryPolicy().max_attempts == 1


def test_policy_is_validated_and_backs_off():
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(initial_delay=-1)
    policy = RetryPolicy(max_attempts=5, initial_delay=0.1, max_delay=0.5)
    assert [policy.delay(n) for n in (1, 2, 3, 4)] == [0.1, 0.2, 0.4, 0.5]


def _serve_flaky(agentos, monkeypatch, **kwargs):
    service = FlakyState(**kwargs)
    port, _ = agentos(state=service)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)
    return service


def test_without_a_policy_a_transient_failure_is_raised(agentos, plaintext, monkeypatch):
    service = _serve_flaky(agentos, monkeypatch, failures=1)
    with pytest.raises(MemoryStoreError, match="UNAVAILABLE"):
        MemoryStore()
    assert service.attempts == 1


def test_a_policy_retries_transient_failures(agentos, plaintext, monkeypatch):
    service = _serve_flaky(agentos, monkeypatch, failures=2)
    with MemoryStore(retry=FAST) as store:
        assert store.backend.max_seq() == 0
    assert service.attempts == 4  # two failures, the success, and the call just above


def test_retries_stop_after_the_last_attempt(agentos, plaintext, monkeypatch):
    service = _serve_flaky(agentos, monkeypatch, failures=99)
    with pytest.raises(MemoryStoreError, match="after 3 attempts"):
        MemoryStore(retry=FAST)
    assert service.attempts == 3


def test_other_errors_are_not_retried(agentos, plaintext, monkeypatch):
    service = _serve_flaky(agentos, monkeypatch, failures=99,
                           code=grpc.StatusCode.INVALID_ARGUMENT)
    with pytest.raises(MemoryStoreError, match="INVALID_ARGUMENT"):
        MemoryStore(retry=FAST)
    assert service.attempts == 1
    assert RetryPolicy(retry_on=("INVALID_ARGUMENT",)).retry_on == ("INVALID_ARGUMENT",)


# ---------------------------------------------------------------------------
# Vector similarity
# ---------------------------------------------------------------------------

def _store_with_two_messages(**kwargs):
    store = MemoryStore(embedder=FakeEmbedder(), vector_timeout=5, **kwargs)
    for turn, text in enumerate(["The steel tariff is ten percent.", "Please draft a poem about autumn."]):
        node = StateNode("wf", "a", conversation_id="c", turn_start=turn, turn_end=turn)
        store.commit(nodes=[node], messages=[MessageRecord("wf", "a", "c", turn, "user", text)])
    store.wait_for_embeddings(10)
    return store


def test_search_reports_similarity_and_can_drop_weak_matches():
    with _store_with_two_messages() as store:
        hits = store.search("wf", "a", "what is the steel duty")
        assert hits and hits[0].similarity is not None and 0.0 < hits[0].similarity <= 1.0
        assert all(h.similarity is None or h.similarity <= 1.0 for h in hits)
        strict = store.search("wf", "a", "what is the steel duty", min_similarity=0.999)
        assert all("vector" not in h.sources for h in strict)
        loose = store.search("wf", "a", "what is the steel duty", min_similarity=0.0)
        assert [h.node.node_id for h in loose][:1] == [hits[0].node.node_id]


def test_identical_text_has_similarity_one():
    with _store_with_two_messages() as store:
        query = FakeEmbedder().embed_query("The steel tariff is ten percent.")
        found = store.backend.vector_search("wf", "a", query, 2)
        assert found[0].similarity == pytest.approx(1.0, abs=1e-4)
        assert found[0].similarity > found[1].similarity


def test_similarity_travels_over_grpc_and_is_not_part_of_equality():
    record = MessageRecord("wf", "a", "c", 1, "user", "x", created_at=5.0, similarity=0.8)
    assert message_from_proto(message_to_proto(record)).similarity == 0.8
    plain = MessageRecord("wf", "a", "c", 1, "user", "x", created_at=5.0)
    assert message_from_proto(message_to_proto(plain)).similarity is None
    assert record == plain


def test_vector_search_through_agentos_reports_similarity(agentos, plaintext, monkeypatch):
    port, _ = agentos(state=StateService())
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    with _store_with_two_messages() as store:
        assert isinstance(store.backend, GrpcMemoryBackend)
        found = store.backend.vector_search(
            "wf", "a", FakeEmbedder().embed_query("steel tariff"), 2)
        assert found and found[0].similarity is not None


# ---------------------------------------------------------------------------
# A Workflow on AgentOS
# ---------------------------------------------------------------------------

def _workflow(**kwargs):
    seen = []

    def generate(prompt, context=None, **kw):
        seen.append(context)
        n = len(seen)
        return (f"Answer {n}. <motif_state>{{\"topic\": \"t{n}\", \"summary\": \"s{n}\","
                f"\"state_variables\": {{\"k\": {{\"value\": {n}, \"pinned\": true}}}}}}</motif_state>")

    class W(Workflow):
        def __init__(self):
            super().__init__("wf", **kwargs)
            self.agent = AgentNode(self, "A", role="r", llm=CustomLLM(generate))

    return W(), seen


def test_a_workflow_stores_its_memory_in_agentos(agentos, plaintext, monkeypatch):
    state, embedder = StateService(), EmbedderService()
    state_port, _ = agentos(state=state)
    embedder_port, _ = agentos(embedder=embedder)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{state_port}")
    monkeypatch.setenv("MOTIF_AGENTOS_EMBEDDER_BACKEND", f"grpc://127.0.0.1:{embedder_port}")
    wf, seen = _workflow(memory=MemoryConfig(min_similarity=None))
    for i in range(6):
        reply = wf.send("A", f"message {i}")
    assert reply.content == "Answer 6."
    wf.memory_store.flush()
    assert len(state.backend.latest_nodes("wf", "A")) == 6
    assert len(state.backend.get_messages("wf", "A")) == 12
    assert "k = 5" in seen[-1][0].content                 # pinned value, from the node
    assert [m.content for m in wf.get_history("A")][:2] == ["message 0", "Answer 1."]
    wf.close_sync()


def test_workflow_retry_setting_reaches_agentos(agentos, plaintext, monkeypatch):
    service = FlakyState(failures=2)
    port, _ = agentos(state=service)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)
    wf, _ = _workflow(memory=MemoryConfig(retry=FAST))
    assert wf.send("A", "hello").content == "Answer 1."
    wf.close_sync()

    service = FlakyState(failures=2)
    port, _ = agentos(state=service)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    wf, _ = _workflow()                                   # default: no retries
    with pytest.raises(MemoryStoreError, match="UNAVAILABLE"):
        wf.send("A", "hello")


def test_the_sdks_maintenance_leaves_state_held_by_agentos_alone(agentos, plaintext, monkeypatch):
    from motif_ai import MaintenanceConfig
    from motif_ai.core.maintenance import MaintenanceDaemon
    state = StateService()
    port, _ = agentos(state=state)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)
    wf, _ = _workflow(memory=MemoryConfig(
        min_similarity=None, maintenance=MaintenanceConfig(interval=0.05, min_new_turns=1)))
    for i in range(30):
        wf.send("A", f"message {i}")
    agent_memory = wf.agent_states["A"].memory
    assert agent_memory not in MaintenanceDaemon.instance().registered()
    assert wf.run_maintenance() == {"A": {"skipped": "the state service maintains its own state"}}
    assert len(agent_memory.graph) == 30                  # nothing was merged
    wf.memory_store.flush()
    assert not [n for n in state.backend.node_rows("wf", "A") if n.status == "merged"]
    wf.close_sync()
