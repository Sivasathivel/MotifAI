"""Memory tests that use the real bundled embedding model."""

import random
import socket

import pytest

from motif_ai import FastEmbedEmbedder, MemoryStore, MessageRecord, StateNode


@pytest.fixture(scope="module")
def embedder():
    return FastEmbedEmbedder()


def test_model_loads_and_runs_without_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    model = FastEmbedEmbedder()
    assert len(model.embed_query("hello")) == model.dimension


def test_query_and_document_vectors_match(embedder):
    """``symmetric`` allows a query vector to be reused for the stored message."""
    query = embedder.embed_query("what is the tariff rate")
    document = embedder.embed_documents(["what is the tariff rate"])[0]
    assert embedder.symmetric
    assert list(query) == pytest.approx(list(document), abs=1e-5)


def test_every_chunk_fits_the_model(embedder):
    text = "The tariff schedule, item 4471-B, changes on 2027-03-01. " * 300
    chunks = embedder.chunk(text)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(embedder._tokenizer.encode(chunk).ids) <= embedder.max_tokens
    assert text.startswith(chunks[0]) and text.rstrip().endswith(chunks[-1])


@pytest.mark.parametrize("seed", range(5))
def test_chunks_of_messy_text_fit_the_model(embedder, seed):
    rng = random.Random(seed)
    words = ["internationalisation", "x", "4471-B", "naïveté", "http://a.io/p?q=1",
             "snake_case_name", "...", "€12,500.75", "antidisestablishmentarianism"]
    text = " ".join(rng.choice(words) for _ in range(2000))
    for chunk in embedder.chunk(text):
        assert len(embedder._tokenizer.encode(chunk).ids) <= embedder.max_tokens


def test_finds_a_reworded_fact(embedder):
    facts = ["My daughter is allergic to peanuts.",
             "The nightly backup failed because the disk was full.",
             "Our meeting moved to Thursday."]
    with MemoryStore(embedder=embedder, vector_timeout=None) as store:
        nodes = []
        for turn, fact in enumerate(facts):
            node = StateNode("wf", "a", conversation_id="c", turn_start=turn, turn_end=turn)
            store.commit(nodes=[node],
                         messages=[MessageRecord("wf", "a", "c", turn, "user", fact)])
            nodes.append(node.node_id)
        store.wait_for_embeddings(60)
        top = store.search("wf", "a", "Which foods are unsafe for my child?", limit=1)[0]
    assert top.node.node_id == nodes[0]
