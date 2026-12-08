"""Cleaning up an abandoned workflow must never stop the shared daemon thread.

The garbage collector runs a workflow's cleanup on whatever thread happens to trigger it,
including the daemon while it is writing that workflow's memory.
"""

import gc
import threading

import pytest

from motif_ai import MemoryConfig, MessageRecord, Workflow
from motif_ai.core import memory
from motif_ai.core.maintenance import MaintenanceDaemon
from test_memory import FakeEmbedder


@pytest.fixture(autouse=True)
def fake_default_embedder(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


def message(turn):
    return MessageRecord("w", "a", "c", turn, "user", f"message {turn}")


def written(store, timeout=5):
    done = threading.Event()

    def wait():
        with store._lock:
            if store._written.wait_for(lambda: store._completed >= store._submitted, timeout):
                done.set()

    threading.Thread(target=wait, daemon=True).start()
    return done.wait(timeout + 1)


@pytest.mark.parametrize("durable", [False, True])
def test_a_workflow_collected_while_the_daemon_writes_for_it(durable):
    holder = [Workflow("abandoned", memory=MemoryConfig(durable=durable))]
    store = holder[0].memory_store
    real, collected = store.backend.write, threading.Event()

    def write(nodes, messages):
        if threading.current_thread().name == "motif-maintenance" and holder:
            holder.clear()
            gc.collect()                       # the cleanup runs here, on the daemon
            collected.set()
        return real(nodes, messages)

    store.backend.write = write
    other = Workflow("other", memory=MemoryConfig(durable=False))
    second = other.memory_store
    store.commit(messages=[message(0)])
    assert collected.wait(5), "the cleanup never returned: the daemon is stuck"
    second.commit(messages=[message(1)])
    assert written(second), "the daemon no longer writes for other workflows"
    closed = threading.Event()

    def wait_closed():
        while not store._closed:
            closed.wait(0.01)
        closed.set()

    threading.Thread(target=wait_closed, daemon=True).start()
    assert closed.wait(5)
    assert any(t.name == "motif-maintenance" and t.is_alive() for t in threading.enumerate())
    other.close_sync()
