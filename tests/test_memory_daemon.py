"""The maintenance daemon as the writer of a store's queue (phase 6a, step 2)."""

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from motif_ai import MemoryStore, MemoryStoreError, MessageRecord, SQLiteBackend, StateNode
from motif_ai.core.maintenance import MaintenanceDaemon


class TinyEmbedder:
    model_id, model_version, dimension = "tiny", "1", 4
    max_tokens, symmetric = 512, True

    def chunk(self, text):
        return [text]

    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_query(self, text):
        return [0.1, 0.2, 0.3, 0.4]


def store_on(daemon, path=":memory:", **kwargs):
    store = MemoryStore(str(path), embedder=TinyEmbedder(), **kwargs)
    store.attach_daemon(daemon)
    return store


def turn(store, i, agent="A"):
    node = StateNode(workflow_id="wf", agent_id=agent, conversation_id="c", turn_start=i,
                     turn_end=i, summary=f"s{i}")
    store.commit(nodes=[node], messages=[
        MessageRecord("wf", agent, "c", i, "user", f"q{i}"),
        MessageRecord("wf", agent, "c", i, "assistant", f"a{i}")])


def writer_threads():
    return [t for t in threading.enumerate() if t.name == "motif-memory-writer"]


def wait_for(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture
def daemon():
    return MaintenanceDaemon()


def test_attaching_retires_the_stores_own_writer_thread(daemon):
    before = len(writer_threads())
    store = MemoryStore(":memory:", embedder=TinyEmbedder())
    assert len(writer_threads()) == before + 1
    store.attach_daemon(daemon)
    assert len(writer_threads()) == before
    store.close()


def test_a_commit_is_written_by_the_daemon_without_a_flush(daemon):
    store = store_on(daemon)
    turn(store, 0)
    assert wait_for(lambda: store._completed == store._submitted)       # no flush called
    assert [m.content for m in store.backend.get_messages("wf", "A")] == ["q0", "a0"]
    store.close()


def test_work_queued_before_attaching_is_written_first():
    store = MemoryStore(":memory:", embedder=TinyEmbedder())
    for i in range(20):
        turn(store, i)
    store.attach_daemon(MaintenanceDaemon())
    assert len(store.backend.get_messages("wf", "A")) == 40
    store.close()


def test_flush_writes_on_the_calling_thread(daemon):
    store = store_on(daemon)
    gate = threading.Event()                 # keep the daemon busy so flush has to do the work
    real = store.backend.write
    seen = []

    def slow(nodes, messages):
        seen.append(threading.current_thread().name)
        if threading.current_thread().name == "motif-maintenance":
            gate.wait(2)
        real(nodes, messages)

    store.backend.write = slow
    turn(store, 0)
    assert wait_for(lambda: seen)            # the daemon has the first batch, and waits
    turn(store, 1)
    threading.Timer(0.3, gate.set).start()
    store.flush()
    assert len(store.backend.get_messages("wf", "A")) == 4
    store.close()


def test_order_is_kept_with_many_threads_and_flushes(daemon):
    store = store_on(daemon)
    errors = []

    def work(agent):
        try:
            for i in range(60):
                turn(store, i, agent)
                if i % 7 == 0:
                    store.flush()
        except Exception as exc:             # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(f"A{n}",)) for n in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    store.flush()
    assert not errors
    rows = store.backend._read("SELECT seq FROM messages ORDER BY rowid")
    seqs = [r[0] for r in rows]
    assert seqs == sorted(seqs) and len(seqs) == 6 * 60 * 2
    for n in range(6):
        messages = store.get_messages("wf", f"A{n}")
        assert [m.content for m in messages] == [
            c for i in range(60) for c in (f"q{i}", f"a{i}")]
    store.close()


def test_close_writes_what_is_left(daemon):
    store = store_on(daemon)
    for i in range(30):
        turn(store, i)
    store.close()
    assert store._completed == store._submitted == 30


def test_a_failed_write_is_raised_by_flush(daemon, monkeypatch):
    store = store_on(daemon)
    monkeypatch.setattr(SQLiteBackend, "write", lambda self, n, m: 1 / 0)
    turn(store, 0)
    with pytest.raises(MemoryStoreError, match="Background memory write failed"):
        store.flush()
    store.flush()                            # reported once
    monkeypatch.undo()
    store.close()


def test_the_daemon_ends_when_nothing_is_registered(daemon):
    store = store_on(daemon)
    assert daemon._thread is not None and daemon._thread.is_alive()
    thread = daemon._thread
    store.close()
    daemon.wake()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_the_daemon_holds_stores_weakly(daemon):
    import gc
    store = store_on(daemon)
    assert daemon.stores() == [store]
    store.close()
    del store
    gc.collect()
    assert daemon.stores() == []


def test_a_store_in_agentos_is_not_attached(daemon):
    class Owned(SQLiteBackend):
        owns_maintenance = True
    store = MemoryStore(backend=Owned(), embedder=TinyEmbedder())
    store.attach_daemon(daemon)
    assert daemon.stores() == [] and store._thread is not None
    store.close()


def test_attaching_twice_changes_nothing(daemon):
    store = store_on(daemon)
    store.attach_daemon(daemon)
    store.attach_daemon(MaintenanceDaemon())
    assert store._daemon is daemon
    turn(store, 0)
    store.flush()
    store.close()


def test_a_closed_store_cannot_be_attached(daemon):
    store = MemoryStore(":memory:", embedder=TinyEmbedder())
    store.close()
    store.attach_daemon(daemon)
    assert daemon.stores() == []


def test_a_commit_after_close_still_raises(daemon):
    store = store_on(daemon)
    store.close()
    with pytest.raises(MemoryStoreError, match="closed"):
        turn(store, 0)


def test_the_journal_works_with_the_daemon(daemon, tmp_path):
    db = tmp_path / "m.db"
    store = store_on(daemon, db, journal=True)
    for i in range(10):
        turn(store, i)
    store.close()
    assert os.path.getsize(str(db) + ".motif-journal") == 8
    with MemoryStore(str(db), journal=True, embedder=TinyEmbedder()) as again:
        assert len(again.get_messages("wf", "A")) == 20


CHILD = textwrap.dedent("""
    import os, signal, sys, threading
    from motif_ai import MemoryStore, MessageRecord, SQLiteBackend, StateNode
    from motif_ai.core.maintenance import MaintenanceDaemon

    class Tiny:
        model_id, model_version, dimension = "tiny", "1", 4
        max_tokens, symmetric = 512, True
        def chunk(self, text): return [text]
        def embed_documents(self, texts): return [[0.1, 0.2, 0.3, 0.4] for _ in texts]
        def embed_query(self, text): return [0.1, 0.2, 0.3, 0.4]

    path = sys.argv[1]
    store = MemoryStore(path, journal=True, embedder=Tiny())
    store.attach_daemon(MaintenanceDaemon())
    real = SQLiteBackend.write
    count = [0]
    def slow(self, nodes, messages):          # the daemon is always far behind
        count[0] += 1
        if count[0] > 3:
            threading.Event().wait()
        real(self, nodes, messages)
    SQLiteBackend.write = slow
    for i in range(40):
        node = StateNode(workflow_id="wf", agent_id="A", conversation_id="c",
                         turn_start=i, turn_end=i, summary=f"s{i}")
        store.commit(nodes=[node], messages=[
            MessageRecord("wf", "A", "c", i, "user", f"q{i}"),
            MessageRecord("wf", "A", "c", i, "assistant", f"a{i}")])
    print("committed", flush=True)
    os.kill(os.getpid(), signal.SIGKILL)
""")


@pytest.mark.skipif(sys.platform == "win32", reason="uses SIGKILL")
def test_a_kill_with_the_daemon_far_behind_loses_nothing(tmp_path):
    db = tmp_path / "m.db"
    child = subprocess.run([sys.executable, "-I", "-c", CHILD, str(db)], capture_output=True,
                           text=True, timeout=60,
                           env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert child.returncode == -signal.SIGKILL, child.stderr
    with MemoryStore(str(db), journal=True, embedder=TinyEmbedder()) as store:
        assert [m.content for m in store.get_messages("wf", "A")] == [
            c for i in range(40) for c in (f"q{i}", f"a{i}")]


def test_a_workflow_store_is_written_by_the_daemon():
    from motif_ai import AgentNode, CustomLLM, MemoryConfig, Workflow

    class W(Workflow):
        def __init__(self):
            super().__init__("wf-daemon", memory=MemoryConfig(require_vectors=False))
            self.n = AgentNode(self, "A", role="r", llm=CustomLLM(lambda prompt, context=None, **k: "hi"))

    wf = W()
    before = len(writer_threads())
    wf.send("A", "hello")
    store = wf.memory_store
    assert store._thread is None and store._daemon is MaintenanceDaemon.instance()
    assert len(writer_threads()) == before
    assert [m.role for m in wf.get_history("A")][:2] == ["user", "assistant"]
    wf.close_sync()


def test_a_store_can_be_unregistered_by_the_thread_that_is_walking_the_registry(daemon):
    """The garbage collector can close a store (a workflow's finalizer) while the daemon
    walks its weak set; that must not deadlock on the registry's own lock."""
    store = store_on(daemon)
    result = []

    def walk():
        with daemon._guard:                  # as inside stores() / registered()
            daemon.unregister_store(store)
            result.append("done")

    thread = threading.Thread(target=walk, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert result == ["done"]
    store.close()


def test_closing_many_workflows_by_garbage_collection_never_hangs():
    import gc
    from motif_ai import AgentNode, CustomLLM, MemoryConfig, Workflow

    def build(i):
        class W(Workflow):
            def __init__(self):
                super().__init__(f"gc-{i}", memory=MemoryConfig(require_vectors=False))
                self.n = AgentNode(self, "A", role="r",
                                   llm=CustomLLM(lambda prompt, context=None, **k: "hi"))
        wf = W()
        wf.send("A", "hello")

    done = threading.Event()

    def run():
        for i in range(40):
            build(i)                         # dropped without close(): the finalizer closes it
            if i % 5 == 0:
                gc.collect()
        done.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert done.wait(60), "workflows closed by the garbage collector deadlocked"
