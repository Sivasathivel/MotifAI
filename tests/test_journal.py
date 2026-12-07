"""Tests for motif_ai.core.journal and the journal in MemoryStore (crash safety of commits)."""

import os
import signal
import subprocess
import sys
import textwrap

import pytest

from motif_ai import MemoryStore, MemoryStoreError, MessageRecord, SQLiteBackend, StateNode
from motif_ai.core.journal import Journal


class TinyEmbedder:
    model_id, model_version, dimension = "tiny", "1", 4
    max_tokens, symmetric = 512, True

    def chunk(self, text):
        return [text]

    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_query(self, text):
        return [0.1, 0.2, 0.3, 0.4]


def open_store(path, **kwargs):
    kwargs.setdefault("embedder", TinyEmbedder())
    return MemoryStore(str(path), journal=True, **kwargs)


def commit_turn(store, i, conversation="c1"):
    node = StateNode(workflow_id="wf", agent_id="A", conversation_id=conversation,
                     turn_start=i, turn_end=i, topic=f"t{i}", summary=f"summary {i}")
    node.set_state("k", i)
    store.commit(nodes=[node], messages=[
        MessageRecord("wf", "A", conversation, i, "user", f"question {i}"),
        MessageRecord("wf", "A", conversation, i, "assistant", f"answer {i}"),
    ])
    return node


# ---------------------------------------------------------------------------
# The journal file
# ---------------------------------------------------------------------------

def test_records_come_back_in_order(tmp_path):
    journal = Journal(str(tmp_path / "j"))
    for i in range(5):
        journal.append({"i": i})
    journal.close()
    again = Journal(str(tmp_path / "j"))
    assert [r["i"] for r in again.read()] == [0, 1, 2, 3, 4]
    again.close()


def test_a_torn_last_record_is_dropped_and_appends_continue_cleanly(tmp_path):
    path = str(tmp_path / "j")
    journal = Journal(path)
    for i in range(3):
        journal.append({"i": i})
    journal.close()
    size = os.path.getsize(path)
    with open(path, "r+b") as f:
        f.truncate(size - 5)                 # the crash cut the last record
    journal = Journal(path)
    assert [r["i"] for r in journal.read()] == [0, 1]
    journal.append({"i": 9})
    journal.close()
    journal = Journal(path)
    assert [r["i"] for r in journal.read()] == [0, 1, 9]
    journal.close()


def test_a_damaged_record_ends_the_journal(tmp_path):
    path = str(tmp_path / "j")
    journal = Journal(path)
    for i in range(3):
        journal.append({"i": i})
    journal.close()
    data = bytearray(open(path, "rb").read())
    data[-3] ^= 0xFF                         # flip a byte in the last record
    open(path, "wb").write(bytes(data))
    journal = Journal(path)
    assert [r["i"] for r in journal.read()] == [0, 1]
    journal.close()


def test_a_second_owner_is_refused(tmp_path):
    first = Journal(str(tmp_path / "j"))
    with pytest.raises(MemoryStoreError, match="in use"):
        Journal(str(tmp_path / "j"))
    first.close()
    Journal(str(tmp_path / "j")).close()     # free again once closed


def test_a_file_that_is_not_a_journal_is_refused(tmp_path):
    path = tmp_path / "j"
    path.write_bytes(b"this is not a journal")
    with pytest.raises(MemoryStoreError, match="not a memory journal"):
        Journal(str(path)).read()


def test_a_journal_of_a_newer_version_is_refused(tmp_path):
    path = tmp_path / "j"
    path.write_bytes(b"MOTIFJ" + bytes([99]) + b"\n")
    with pytest.raises(MemoryStoreError, match="newer version"):
        Journal(str(path)).read()


def test_reset_empties_it(tmp_path):
    journal = Journal(str(tmp_path / "j"), fsync="commit")
    journal.append({"i": 1})
    journal.reset()
    journal.append({"i": 2})
    assert [r["i"] for r in journal.read()] == [2]
    journal.close()


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

def test_a_journal_needs_a_database_file():
    with pytest.raises(MemoryStoreError, match="database file"):
        MemoryStore(":memory:", journal=True, embedder=TinyEmbedder())


def test_a_clean_close_leaves_an_empty_journal(tmp_path):
    db = tmp_path / "m.db"
    with open_store(db) as store:
        for i in range(3):
            commit_turn(store, i)
    assert os.path.getsize(str(db) + ".motif-journal") == 8        # the header only
    with open_store(db) as store:
        assert len(store.get_messages("wf", "A")) == 6


def test_batches_the_database_lacks_are_written_from_the_journal(tmp_path, monkeypatch):
    db = tmp_path / "m.db"
    store = open_store(db)
    monkeypatch.setattr(SQLiteBackend, "write", lambda self, nodes, messages: 1 / 0)
    for i in range(4):
        commit_turn(store, i)
    with pytest.raises(MemoryStoreError):
        store.close()                                # the writes failed; the journal is kept
    monkeypatch.undo()
    with open_store(db) as reopened:
        messages = reopened.get_messages("wf", "A")
        assert [m.content for m in messages] == [
            c for i in range(4) for c in (f"question {i}", f"answer {i}")]
        # sequence numbers continue after the 12 replayed (4 turns x 2 messages + 1 node)
        node = commit_turn(reopened, 4)
        assert node.seq == 15 and node.version == 1


def test_a_batch_already_in_the_database_is_not_written_twice(tmp_path):
    db = tmp_path / "m.db"
    store = open_store(db)
    for i in range(3):
        commit_turn(store, i)
    store.flush()
    # leave without a clean close: the journal still holds the three batches
    store._journal.close()
    store.backend.close()
    store._closed = True
    with open_store(db) as reopened:
        assert len(reopened.get_messages("wf", "A")) == 6


def test_node_versions_replayed_from_the_journal_keep_their_numbers(tmp_path, monkeypatch):
    db = tmp_path / "m.db"
    store = open_store(db)
    node = commit_turn(store, 0)
    store.flush()
    monkeypatch.setattr(SQLiteBackend, "write", lambda self, nodes, messages: 1 / 0)
    node.summary = "changed"
    store.commit(nodes=[node])                       # version 2, only in the journal
    with pytest.raises(MemoryStoreError):
        store.close()
    monkeypatch.undo()
    with open_store(db) as reopened:
        latest = reopened.get_node("wf", node.node_id)
        assert latest.version == 2 and latest.summary == "changed"


def test_two_stores_cannot_share_a_file(tmp_path):
    db = tmp_path / "m.db"
    with open_store(db):
        with pytest.raises(MemoryStoreError, match="in use"):
            open_store(db)


def test_a_commit_that_cannot_be_journaled_raises_and_queues_nothing(tmp_path, monkeypatch):
    with open_store(tmp_path / "m.db") as store:
        def broken(payload):
            raise MemoryStoreError("disk full")
        monkeypatch.setattr(store._journal, "append", broken)
        with pytest.raises(MemoryStoreError, match="disk full"):
            commit_turn(store, 0)
        store.flush()
        assert store.get_messages("wf", "A") == []


def test_the_journal_is_trimmed_when_the_writer_is_idle(tmp_path, monkeypatch):
    from motif_ai.core import memory
    monkeypatch.setattr(memory, "_JOURNAL_TRIM_BYTES", 2000)
    db = tmp_path / "m.db"
    with open_store(db) as store:
        for i in range(60):
            commit_turn(store, i)
            store.flush()
        assert os.path.getsize(str(db) + ".motif-journal") < 3000


# ---------------------------------------------------------------------------
# A real crash
# ---------------------------------------------------------------------------

CHILD = textwrap.dedent("""
    import os, signal, sys
    from motif_ai import MemoryStore, MessageRecord, SQLiteBackend, StateNode

    class Tiny:
        model_id, model_version, dimension = "tiny", "1", 4
        max_tokens, symmetric = 512, True
        def chunk(self, text): return [text]
        def embed_documents(self, texts): return [[0.1, 0.2, 0.3, 0.4] for _ in texts]
        def embed_query(self, text): return [0.1, 0.2, 0.3, 0.4]

    path, mode, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
    store = MemoryStore(path, journal=True, fsync=mode, embedder=Tiny())
    if "stall" in sys.argv:
        import threading
        gate = threading.Event()
        SQLiteBackend.write = lambda self, nodes, messages: gate.wait()   # never writes
    for i in range(count):
        node = StateNode(workflow_id="wf", agent_id="A", conversation_id="c1",
                         turn_start=i, turn_end=i, summary=f"summary {i}")
        store.commit(nodes=[node], messages=[
            MessageRecord("wf", "A", "c1", i, "user", f"question {i}"),
            MessageRecord("wf", "A", "c1", i, "assistant", f"answer {i}")])
    print("committed", flush=True)
    os.kill(os.getpid(), signal.SIGKILL)
""")


@pytest.mark.skipif(sys.platform == "win32", reason="uses SIGKILL")
@pytest.mark.parametrize("mode", ["never", "commit"])
@pytest.mark.parametrize("stall", [True, False])
def test_every_commit_survives_a_kill(tmp_path, mode, stall):
    """Whether the writer had nothing done (stall) or was part way, a process killed straight
    after commit() returned loses nothing."""
    db = tmp_path / "m.db"
    args = [sys.executable, "-I", "-c", CHILD, str(db), mode, "25"] + (["stall"] if stall else [])
    child = subprocess.run(args, capture_output=True, text=True, timeout=60,
                           env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert child.returncode == -signal.SIGKILL, child.stderr
    assert "committed" in child.stdout
    with open_store(db) as store:
        messages = store.get_messages("wf", "A")
        assert [m.content for m in messages] == [
            c for i in range(25) for c in (f"question {i}", f"answer {i}")]
        assert store.get_node("wf", store.backend.latest_nodes("wf", "A")[-1].node_id).summary \
            == "summary 24"
