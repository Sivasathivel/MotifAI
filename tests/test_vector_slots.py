"""MEMCHG-1 / MEMCHG-4: waiting for a vector slot, the fallback counter, embedder threads."""
from __future__ import annotations

import logging
import threading
import time

import pytest

from motif_ai.core import embedding
from motif_ai.core.memory import (MemoryStore, MessageRecord, StateNode, configure_vector_search)


class SlowEmbedder:
    """A fixed-dimension embedder whose query embedding takes ``delay`` seconds."""
    model_id, model_version, dimension, max_tokens, symmetric = "slow", "1", 4, 512, False

    def __init__(self, delay=0.0):
        self.delay, self.running, self.peak, self.lock = delay, 0, 0, threading.Lock()

    def chunk(self, text):
        return [text]

    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_query(self, text):
        with self.lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
        time.sleep(self.delay)
        with self.lock:
            self.running -= 1
        return [0.1, 0.2, 0.3, 0.4]


@pytest.fixture(autouse=True)
def _defaults():
    configure_vector_search()
    yield
    configure_vector_search()


def _store(embedder, **kw):
    store = MemoryStore(embedder=embedder, require_vectors=True, **kw)
    store.embedder_for_test = embedder
    return store


def _search_together(store, count):
    barrier = threading.Barrier(count)
    answers = []

    def go():
        barrier.wait()
        answers.append(store.search("w", "a", "delivery schedule", limit=3))
    ts = [threading.Thread(target=go) for _ in range(count)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert len(answers) == count


def test_default_behaviour_is_unchanged_busy_searches_skip_and_are_counted():
    embedder = SlowEmbedder(delay=0.3)
    store = _store(embedder, vector_timeout=1.0)
    try:
        _search_together(store, 8)                       # only 4 slots: the others skip at once
        assert embedder.peak <= 4
        assert store.vector_fallbacks() >= 4
    finally:
        store.close()


def test_waiting_searches_queue_for_a_slot_and_none_falls_back_within_the_timeout():
    embedder = SlowEmbedder(delay=0.05)
    store = _store(embedder, vector_slots=2, wait_for_slot=True, vector_timeout=5.0)
    try:
        _search_together(store, 8)
        assert embedder.peak == 2                        # the slot limit held
        assert store.vector_fallbacks() == 0             # all eight waited and were answered
    finally:
        store.close()


def test_a_search_that_waits_longer_than_the_timeout_falls_back_and_is_counted():
    embedder = SlowEmbedder(delay=0.4)
    store = _store(embedder, vector_slots=1, wait_for_slot=True, vector_timeout=0.1)
    try:
        _search_together(store, 3)
        assert store.vector_fallbacks() >= 2             # one holds the slot, the others give up
        # nothing leaked: the slot is free again and the in-flight bookkeeping is empty
        time.sleep(0.6)
        assert store._searches == 0 and not store._in_flight
        assert store._query_slots.acquire(blocking=False)
        store._query_slots.release()
    finally:
        store.close()


def test_the_process_wide_pool_is_shared_by_every_store():
    configure_vector_search(slots=1, wait=True)
    embedder = SlowEmbedder(delay=0.1)
    one, two = _store(embedder, vector_timeout=5.0), _store(embedder, vector_timeout=5.0)
    try:
        assert one._query_slots is two._query_slots
        threads = [threading.Thread(target=lambda s=s: s.search("w", "a", "q", limit=3))
                   for s in (one, two, one, two)]
        [t.start() for t in threads]
        [t.join(30) for t in threads]
        assert embedder.peak == 1
    finally:
        one.close()
        two.close()


def test_an_explicit_vector_slots_wins_over_the_shared_pool():
    configure_vector_search(slots=1, wait=True)
    store = _store(SlowEmbedder(), vector_slots=3)
    try:
        assert store._query_slots._value == 3
    finally:
        store.close()


def test_bad_values_are_refused():
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            configure_vector_search(slots=bad)
        with pytest.raises(ValueError):
            MemoryStore(vector_slots=bad)


def test_the_default_logs_are_unchanged(caplog):
    embedder = SlowEmbedder(delay=0.3)
    store = _store(embedder, vector_timeout=1.0)
    try:
        with caplog.at_level(logging.WARNING):
            _search_together(store, 8)
        assert "Vector search is busy; using keyword search only." in caplog.text
    finally:
        store.close()


# ---- MEMCHG-4: the embedder thread hint ----

@pytest.fixture
def fake_embedder(monkeypatch):
    made = []

    class Fake:
        def __init__(self, threads=None):
            made.append(threads)
    monkeypatch.setattr(embedding, "FastEmbedEmbedder", Fake)
    monkeypatch.setattr(embedding, "_default_embedder", None)
    monkeypatch.setattr(embedding, "_default_embedder_threads", None)
    monkeypatch.setattr(embedding, "_embedder_threads", None)
    return made


def test_default_embedder_passes_no_threads_unless_asked(fake_embedder):
    embedding.default_embedder()
    assert fake_embedder == [None]


def test_the_process_wide_hint_is_used_for_the_first_load(fake_embedder):
    embedding.set_embedder_threads(3)
    first = embedding.default_embedder()
    assert fake_embedder == [3] and embedding.default_embedder() is first


def test_the_argument_wins_over_the_hint_and_is_ignored_after_loading(fake_embedder):
    embedding.set_embedder_threads(3)
    embedding.default_embedder(threads=2)
    embedding.default_embedder(threads=5)
    assert fake_embedder == [2]


def test_changing_the_hint_after_loading_raises_but_the_same_value_is_fine(fake_embedder):
    embedding.default_embedder(threads=2)
    embedding.set_embedder_threads(2)
    with pytest.raises(RuntimeError):
        embedding.set_embedder_threads(4)


def test_bad_thread_values_are_refused(fake_embedder):
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            embedding.set_embedder_threads(bad)
        with pytest.raises(ValueError):
            embedding.default_embedder(threads=bad)


def test_overlapping_agents_under_the_runtime_defaults_lose_no_search_to_a_busy_pool(tmp_path):
    """Episode rounds run agents together, so more searches than slots overlap.  Under the
    runtime's defaults they queue (no keyword-only answer); with waiting off they are skipped."""
    from motif_ai.runtime import launcher
    from motif_ai.runtime.config import Config
    from motif_ai.runtime.resources import discover
    resources = discover(str(tmp_path), system="linux", cpu_count=8, allowed=8)

    def fallbacks(config):
        launcher._apply_limits(config, resources)
        store = _store(SlowEmbedder(delay=0.05), vector_timeout=5.0)
        try:
            _search_together(store, 6)
            return store.vector_fallbacks()
        finally:
            launcher._reset_limits()

    assert fallbacks(Config(vector_slots=2)) == 0                      # defaults: wait
    assert fallbacks(Config(vector_slots=2, vector_wait="off")) >= 1   # the old policy skips


# -- the timeout floor ---------------------------------------------------------------------------

def test_the_floor_raises_a_short_timeout_and_never_lowers_or_adds_one():
    configure_vector_search(timeout_floor=0.5)
    try:
        assert _store(SlowEmbedder(), vector_timeout=0.15).vector_timeout == 0.5     # raised
        assert _store(SlowEmbedder(), vector_timeout=2.0).vector_timeout == 2.0      # kept
        assert _store(SlowEmbedder(), vector_timeout=None).vector_timeout is None    # no limit stays
    finally:
        configure_vector_search()
    assert _store(SlowEmbedder(), vector_timeout=0.15).vector_timeout == 0.15        # plain mode


def test_a_queued_search_that_needs_more_than_the_original_timeout_succeeds_with_the_floor():
    configure_vector_search(slots=1, wait=True, timeout_floor=2.0)
    try:
        store = _store(SlowEmbedder(delay=0.2), vector_timeout=0.15)
        _search_together(store, 3)                       # the third waits ~0.4 s for the slot
        assert store.vector_fallbacks() == 0
    finally:
        configure_vector_search()
    configure_vector_search(slots=1, wait=True)
    try:
        store = _store(SlowEmbedder(delay=0.2), vector_timeout=0.15)
        _search_together(store, 3)
        assert store.vector_fallbacks() >= 1             # without it they time out, as before
    finally:
        configure_vector_search()


@pytest.mark.parametrize("bad", [0, -1, True, "x"])
def test_a_bad_floor_is_refused(bad):
    with pytest.raises(ValueError):
        configure_vector_search(timeout_floor=bad)
    assert configure_vector_search() is None


def test_settings_report_the_floor():
    configure_vector_search(timeout_floor=0.5)
    try:
        from motif_ai.core.memory import vector_search_settings
        assert vector_search_settings()["timeout_floor"] == 0.5
    finally:
        configure_vector_search()
