"""The embedding work of a send: done once, not competing with itself, ready at startup."""

import collections
import threading
import time

import pytest

from motif_ai import AgentNode, CustomLLM, MemoryConfig, MemoryStore, MessageRecord, Workflow
from motif_ai.core import memory
from test_memory import FakeEmbedder


class Counting(FakeEmbedder):
    """Slow enough for overlaps to show; counts every text and how many run at once."""

    def __init__(self):
        super().__init__()
        self.seen = collections.Counter()
        self.queries = []
        self.running = self.most = 0
        self._count = threading.Lock()

    def _work(self, texts):
        with self._count:
            self.seen.update(texts)
            self.running += 1
            self.most = max(self.most, self.running)
        time.sleep(0.03)
        with self._count:
            self.running -= 1

    def embed_documents(self, texts):
        self._work(texts)
        return super().embed_documents(texts)

    def embed_query(self, text):
        self.queries.append(text)
        self._work([text])
        return super().embed_query(text)


def long_text(tag):
    return " ".join(f"{tag}{i:04d}" for i in range(80))        # several 200-character chunks


@pytest.fixture
def workflow():
    emb = Counting()
    store = MemoryStore(embedder=emb, vector_timeout=5)
    wf = Workflow("w", memory=MemoryConfig(store=store))
    AgentNode(wf, "a", role="r", llm=CustomLLM(lambda p, context=None, **kw: "ok"))
    for i in range(5):                                        # enough for a search to be made
        wf.send("a", f"turn {i}")
    store.flush()
    store.wait_for_embeddings(20)
    emb.seen.clear()
    emb.queries.clear()
    emb.most = 0
    yield wf, store, emb
    wf.close_sync()
    store.close()


@pytest.mark.parametrize("text", ["a short question", long_text("q")], ids=["short", "long"])
def test_an_input_is_embedded_once_for_search_and_storage(workflow, text):
    wf, store, emb = workflow
    wf.send("a", text)
    store.flush()
    store.wait_for_embeddings(20)
    assert {chunk: emb.seen[chunk] for chunk in emb.chunk(text)} == {c: 1 for c in emb.chunk(text)}


def test_a_long_input_is_searched_by_its_last_piece(workflow):
    wf, store, emb = workflow
    text = long_text("z")
    wf.send("a", text)
    assert emb.queries == [emb.chunk(text)[-1]]


def test_background_embedding_does_not_run_beside_a_search(workflow):
    wf, store, emb = workflow
    wf.send("a", long_text("m"))
    store.flush()
    store.wait_for_embeddings(20)
    assert emb.most == 1


def test_the_model_is_loading_before_the_first_send(monkeypatch):
    loaded = threading.Event()

    def load():
        loaded.set()
        return FakeEmbedder()

    monkeypatch.setattr(memory, "default_embedder", load)
    wf = Workflow("w", memory=MemoryConfig(durable=False))
    assert loaded.wait(5)
    wf.close_sync()


def test_a_model_that_cannot_load_does_not_break_the_constructor(monkeypatch):
    def load():
        raise RuntimeError("no model")

    monkeypatch.setattr(memory, "default_embedder", load)
    Workflow("w", memory=MemoryConfig(durable=False)).close_sync()
    Workflow("w", memory=None).close_sync()


# ---------------------------------------------------------------------------
# The embedding queue: bounded, reported, retried
# ---------------------------------------------------------------------------

class Held(FakeEmbedder):
    """Background embedding waits for ``gate``; chosen texts fail some or all of the time."""

    def __init__(self, fail=None):
        super().__init__()
        self.gate = threading.Event()
        self.fail = dict(fail or {})             # text -> how many more times it fails

    def embed_documents(self, texts):
        assert self.gate.wait(20)
        for text in texts:
            if self.fail.get(text, 0):
                self.fail[text] -= 1
                raise RuntimeError("embedder unavailable")
        return super().embed_documents(texts)


def commit_turns(store, texts):
    for turn, text in enumerate(texts):
        store.commit(messages=[MessageRecord("w", "a", "c", turn, "user", text)])
    store.flush()


def test_the_queue_is_bounded_and_nothing_is_lost():
    emb = Held()
    store = MemoryStore(embedder=emb, embedding_queue_size=3)
    texts = [f"message {i}" for i in range(20)]
    start = time.monotonic()
    commit_turns(store, texts)
    assert time.monotonic() - start < 5                       # a full queue blocks nobody
    status = store.embedding_status()
    assert status["limit"] == 3 and status["pending"] <= 3 and status["deferred"] >= 17
    emb.gate.set()
    store.wait_for_embeddings(20)
    assert set(texts) <= set(emb.document_texts)
    assert store.backend.unembedded_messages() == []
    assert store.embedding_status()["pending"] == 0
    store.close()


def test_a_failed_embedding_is_retried_and_does_not_take_others_with_it():
    emb = Held(fail={"flaky": 1, "broken": 100})
    emb.gate.set()
    store = MemoryStore(embedder=emb, embedding_retries=2)
    store.commit(messages=[MessageRecord("w", "a", "c", i, "user", t)
                           for i, t in enumerate(["flaky", "broken", "fine"])])
    store.wait_for_embeddings(30)
    assert [m.content for m in store.backend.unembedded_messages()] == ["broken"]
    assert emb.fail["broken"] == 100 - 3                      # the first try and two retries
    assert store.embedding_status()["failed"] == 1
    store.close()


def test_the_queue_settings_reach_the_store_from_the_workflow_config():
    wf = Workflow("w", memory=MemoryConfig(durable=False, embedding_queue_size=7))
    assert wf.memory_store.embedding_status()["limit"] == 7
    wf.close_sync()
    unlimited = MemoryStore(embedder=FakeEmbedder(), embedding_queue_size=None)
    assert unlimited.embedding_status()["limit"] is None
    unlimited.close()
    with pytest.raises(ValueError, match="embedding_queue_size"):
        MemoryConfig(embedding_queue_size=0)
