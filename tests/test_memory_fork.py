"""Memory forks (MEMCHG-5, T-MEM-5): a copy of the store as of a sequence number, for replay."""
from __future__ import annotations

import json
import os

import apsw
import pytest

from motif_ai import (AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, MemoryStore,
                      MemoryStoreError, MessageRecord, StateNode, Workflow)
from motif_ai.core import memory
from motif_ai.core.datadir import check_branch_id, fork_db_path
from motif_ai.core.exceptions import ForkUnavailableError

from test_memory import FakeEmbedder


@pytest.fixture(autouse=True)
def _fake_embedder(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


TABLES = ("messages", "nodes", "state_entries", "edges", "node_relevance")


def dump(path):
    """Every row of the tables a fork must leave alone, from a separate read-only connection."""
    conn = apsw.Connection(path, flags=apsw.SQLITE_OPEN_READONLY)
    try:
        return {t: conn.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall() for t in TABLES}
    finally:
        conn.close()


def node(agent, turn, summary, conv="c1", parents=(), workflow="wf", **state):
    n = StateNode(workflow_id=workflow, agent_id=agent, conversation_id=conv, turn_start=turn,
                  turn_end=turn, topic="t", summary=summary, parent_node_ids=list(parents))
    for key, value in state.items():
        n.set_state(key, value)
    return n


def say(store, agent, turn, text, conv="c1", workflow="wf", reply=True):
    messages = [MessageRecord(workflow, agent, conv, turn, "user", text)]
    if reply:
        messages.append(MessageRecord(workflow, agent, conv, turn, "assistant", "re " + text))
    store.commit(messages=messages)


@pytest.fixture
def store(tmp_path):
    with MemoryStore(str(tmp_path / "m.db"), require_vectors=True, journal="auto") as s:
        yield s


def populate(store):
    """Three turns for A and two for B, interleaved; returns the sequence number after each."""
    marks = []
    for turn, agent in enumerate(("A", "B", "A", "B", "A")):
        t = turn // 2 if agent == "A" else turn // 2
        say(store, agent, t, f"{agent} says tariff {turn}")
        n = node(agent, t, f"{agent} summary {turn}", budget=turn)
        store.commit(nodes=[n])
        marks.append(store.current_seq)
    store.flush()
    return marks


# -- what a fork holds -------------------------------------------------------------------------
def test_a_fork_holds_what_the_store_held_at_the_cut(store):
    marks = populate(store)
    cut = marks[2]
    fork = store.fork(cut, "b1")
    try:
        source = dump(store.backend.db_path)
        assert fork.current_seq <= cut
        mine = dump(fork.backend.db_path)
        for table in ("messages", "nodes", "state_entries"):
            assert mine[table] == [r for r in source[table] if r[0] <= cut], table
        assert {r[3] for r in mine["nodes"]} == {r[3] for r in source["nodes"] if r[0] <= cut}
    finally:
        fork.close()


def test_the_fork_is_a_file_next_to_the_source_and_never_over_another(store):
    populate(store)
    fork = store.fork(store.current_seq, "keep.me-1")
    fork.close()
    expected = fork_db_path(store.backend.db_path, "keep.me-1")
    assert os.path.exists(expected) and "~fork~keep.me-1" in expected
    assert (os.stat(expected).st_mode & 0o777) == 0o600
    with pytest.raises(ForkUnavailableError, match="already exists"):
        store.fork(store.current_seq, "keep.me-1")
    assert not [n for n in os.listdir(os.path.dirname(expected)) if n.endswith(".tmp")]


def test_refs_and_parents_keep_their_ids_and_edges(store):
    first = node("A", 0, "first")
    store.commit(nodes=[first])
    second = node("A", 1, "second", parents=[first.node_id])
    second.refs = [{"agent_id": "A", "node_id": first.node_id}]
    store.commit(nodes=[second])
    later = node("A", 2, "later", parents=[second.node_id])
    store.commit(nodes=[later])
    store.flush()
    fork = store.fork(second.seq, "edges")
    try:
        conn = apsw.Connection(fork.backend.db_path, flags=apsw.SQLITE_OPEN_READONLY)
        edges = {(r[2], r[4], r[5]) for r in conn.execute("SELECT * FROM edges")}
        conn.close()
        assert edges == {(second.node_id, first.node_id, "parent"),
                         (second.node_id, first.node_id, "ref")}
        assert fork.get_node("wf", later.node_id) is None
        assert fork.get_node("wf", second.node_id).parent_node_ids == [first.node_id]
    finally:
        fork.close()


def test_a_turn_still_open_at_the_cut_is_left_out(store):
    say(store, "A", 0, "answered")
    store.commit(nodes=[node("A", 0, "done")])
    say(store, "A", 1, "in flight", reply=False)                 # input stored, no reply yet
    store.flush()
    cut = store.current_seq
    say(store, "A", 1, "ignored", reply=False)
    fork = store.fork(cut, "open")
    try:
        texts = [m.content for m in fork.get_messages("wf", "A", "c1")]
        assert "in flight" not in texts and "answered" in texts
        assert fork.resume_info("wf", "A", 2)["next_turn"] == 1
        assert fork.resume_info("wf", "A", 2)["open_turn"] is None
    finally:
        fork.close()


def test_only_the_workflows_asked_for_are_copied(store):
    say(store, "A", 0, "one", workflow="wf")
    say(store, "A", 0, "two", workflow="wf/1")
    store.flush()
    fork = store.fork(store.current_seq, "some", workflow_ids=["wf/1"])
    try:
        assert [m.content for m in fork.get_messages("wf/1", "A", "c1")][0] == "two"
        assert fork.get_messages("wf", "A", "c1") == []
    finally:
        fork.close()


# -- the source is untouched, and the fork is independent -------------------------------------
def test_the_source_is_unchanged_by_forking_and_by_writes_to_the_fork(store):
    populate(store)
    store.flush()
    before = dump(store.backend.db_path)
    fork = store.fork(store.current_seq, "iso")
    try:
        say(fork, "A", 9, "only in the fork")
        fork.commit(nodes=[node("A", 9, "fork node")])
        fork.flush()
        assert any(r[6] == "only in the fork" for r in dump(fork.backend.db_path)["messages"])
    finally:
        fork.close()
    assert dump(store.backend.db_path) == before
    store.fork(store.current_seq, "again").close()           # forking twice reads the same
    assert dump(store.backend.db_path) == before


def test_forks_of_one_store_are_independent_of_each_other(store):
    populate(store)
    a, b = store.fork(store.current_seq, "a"), store.fork(store.current_seq, "b")
    try:
        say(a, "A", 7, "in a")
        a.flush()
        assert [m.content for m in b.get_messages("wf", "A", "c1")].count("in a") == 0
    finally:
        a.close()
        b.close()


def test_a_fork_of_a_store_in_memory_is_in_memory():
    with MemoryStore(":memory:", require_vectors=False) as source:
        say(source, "A", 0, "hello")
        source.commit(nodes=[node("A", 0, "n")])
        source.flush()
        fork = source.fork(source.current_seq, "mem")
        try:
            assert fork.backend.db_path == ":memory:"
            assert [m.content for m in fork.get_messages("wf", "A", "c1")][0] == "hello"
            say(fork, "A", 1, "fork only")
            fork.flush()
            assert [m.content for m in source.get_messages("wf", "A", "c1")].count("fork only") == 0
        finally:
            fork.close()


# -- vectors -----------------------------------------------------------------------------------
def test_vectors_are_copied_so_the_fork_finds_the_same_messages(store):
    populate(store)
    store.wait_for_embeddings(30)
    fork = store.fork(store.current_seq, "vec")
    try:
        assert fork.vectors_enabled
        fork.wait_for_embeddings(30)
        conn = apsw.Connection(fork.backend.db_path, flags=apsw.SQLITE_OPEN_READONLY)
        copied = conn.execute("SELECT COUNT(*) FROM message_chunks").fetchone()[0]
        conn.close()
        assert copied >= 5
        found = fork.search("wf", "A", "levy on goods", limit=3)
        assert found and {h.node.agent_id for h in found} == {"A"}
        assert "vector" in {s for h in found for s in h.sources}
        assert fork.embedding_status()["pending"] in (0, None)       # nothing to embed again
    finally:
        fork.close()


def test_a_store_without_vectors_forks_without_loading_an_embedder(tmp_path, monkeypatch):
    with MemoryStore(str(tmp_path / "k.db"), require_vectors=False, vectors=False) as source:
        say(source, "A", 0, "hello")
        source.flush()
        monkeypatch.setattr(memory, "default_embedder",
                            lambda: (_ for _ in ()).throw(AssertionError("embedder loaded")))
        fork = source.fork(source.current_seq, "kw")
        try:
            assert not fork.vectors_enabled
        finally:
            fork.close()


# -- refusals and failure ----------------------------------------------------------------------
@pytest.mark.parametrize("branch", ["", "a/b", "../x", "a b", "x" * 65, ".hidden", None, 3])
def test_a_bad_branch_id_is_refused(store, branch):
    populate(store)
    with pytest.raises(ValueError):
        store.fork(1, branch)
    with pytest.raises(ValueError):
        check_branch_id(branch)


@pytest.mark.parametrize("cut", [-1, True, 1.5, "3"])
def test_a_bad_cut_is_refused(store, cut):
    populate(store)
    with pytest.raises(ValueError):
        store.fork(cut, "x")


def test_a_cut_beyond_the_newest_write_is_refused(store):
    populate(store)
    with pytest.raises(ValueError, match="beyond"):
        store.fork(store.current_seq + 1, "x")


def test_a_backend_that_cannot_fork_says_so(store):
    store.backend = object()
    with pytest.raises(ForkUnavailableError, match="cannot fork"):
        store.fork(0, "x")
    store.backend = None                                     # nothing to close on exit
    store._closed = True


def test_a_failed_fork_leaves_no_file(store, monkeypatch):
    populate(store)

    def boom(self, dest, up_to_seq, workflow_ids=None):
        dest.execute("INSERT INTO messages (seq, workflow_id, agent_id, conversation_id, turn, "
                     "role, content, created_at) VALUES (1,'w','a','c',0,'user','x',0)")
        raise RuntimeError("disk full")

    monkeypatch.setattr(memory.SQLiteBackend, "copy_as_of", boom)
    folder = os.path.dirname(store.backend.db_path)
    before = sorted(os.listdir(folder))
    with pytest.raises(RuntimeError, match="disk full"):
        store.fork(store.current_seq, "bad")
    assert sorted(os.listdir(folder)) == before


def test_a_fork_after_close_is_refused(tmp_path):
    s = MemoryStore(str(tmp_path / "c.db"), require_vectors=False)
    say(s, "A", 0, "x")
    s.close()
    with pytest.raises(MemoryStoreError, match="closed"):
        s.fork(0, "x")


# -- the fork resumes (a workflow runs on it) --------------------------------------------------
class Model:
    def __init__(self):
        self.calls = []

    def llm(self):
        def generate(prompt, context=None, **kw):
            self.calls.append((prompt, [m.content for m in context]))
            n = len(self.calls)
            state = {"topic": f"topic {n}", "summary": f"summary of turn {n}"}
            return f"Answer {n}. <motif_state>{json.dumps(state)}</motif_state>"
        return CustomLLM(generate)


def workflow(store=None, name="fork-wf", **config):
    model = Model()
    options = dict(require_vectors=False, maintenance=MaintenanceConfig(enabled=False))
    options.update(config)
    if store is not None:
        options.update(store=store, resume=True)

    class W(Workflow):
        def __init__(self):
            super().__init__(name, memory=MemoryConfig(**options))
            self.a = AgentNode(self, "A", role="r", llm=model.llm())
            self.b = AgentNode(self, "B", role="r", llm=model.llm())
    return W(), model


def users(wf, agent="A"):
    return [m.content for m in wf.get_history(agent) if m.role == "user"]


def test_a_workflow_on_a_fork_carries_on_from_the_cut(tmp_path):
    wf, _ = workflow()
    for i in range(4):
        wf.send("A", f"question {i}")
        if i == 1:
            wf.agent_states["A"].memory.wait_pending()
            cut = wf.memory_store.current_seq
    wf.send("B", "to b")
    wf.agent_states["A"].memory.wait_pending()
    wf.agent_states["B"].memory.wait_pending()
    fork = wf.memory_store.fork(cut, "run1")
    path = wf.memory_store.backend.db_path
    wf.close_sync()                          # a replay runs in a process of its own: the same ids
    source_before = dump(path)
    try:
        replay, model = workflow(store=fork)
        assert users(replay) == ["question 0", "question 1"]        # as of the cut
        assert users(replay, "B") == []
        replay.send("A", "different question")
        prompt, context = model.calls[0]
        assert "summary of turn" in prompt
        assert any("question 1" in c for c in context[1:])
        assert users(replay) == ["question 0", "question 1", "different question"]
        replay.agent_states["A"].memory.wait_pending()
        replay.close_sync()
    finally:
        fork.close()
    assert dump(path) == source_before                              # the original never moved
    again, _ = workflow()
    assert users(again) == [f"question {i}" for i in range(4)]
    assert users(again, "B") == ["to b"]
    again.close_sync()


def test_adopting_a_named_conversation_carries_on_that_one(tmp_path):
    wf, _ = workflow()
    wf.send("A", "old talk")
    old = wf.agent_states["A"].memory.conversation_id
    wf.clear_history("A")
    wf.send("A", "new talk")
    wf.agent_states["A"].memory.wait_pending()
    wf.close_sync()
    again, _ = workflow()
    again.agent_states["A"].memory.adopt_conversation(old)
    assert users(again) == ["old talk"]
    assert again.agent_states["A"].memory.conversation_id == old
    again.send("A", "back to the old one")
    assert users(again) == ["old talk", "back to the old one"]
    again.close_sync()


def test_adopting_a_conversation_that_does_not_exist_starts_empty():
    wf, _ = workflow()
    wf.send("A", "x")
    wf.agent_states["A"].memory.wait_pending()
    wf.close_sync()
    again, _ = workflow()
    again.agent_states["A"].memory.adopt_conversation("no-such")
    assert users(again) == []
    again.close_sync()


def test_adopting_after_the_first_call_is_refused():
    wf, _ = workflow()
    wf.send("A", "x")
    with pytest.raises(MemoryStoreError, match="already taken up"):
        wf.agent_states["A"].memory.adopt_conversation("c")
    wf.close_sync()


# -- the cut is recorded on every turn ---------------------------------------------------------
def test_a_prepared_turn_knows_where_the_store_stood():
    wf, _ = workflow()
    wf.send("A", "one")
    wf.agent_states["A"].memory.wait_pending()
    seq = wf.memory_store.current_seq
    prepared = wf.agent_states["A"].memory.prepare("two", "base")
    assert prepared.store_seq == seq
    wf.close_sync()


def test_provenance_records_the_cut(tmp_path):
    from test_cli_inspect import recorded, agent_workflow   # noqa: F401
    ids = []

    def body():
        wf = agent_workflow()
        wf.send("A", "one")
        wf.agent_states["A"].memory.wait_pending()
        ids.append(wf.memory_store.current_seq)
        wf.send("A", "two")
    from motif_ai.runtime.runstore import RunStore, db_path_for
    from motif_ai.runtime.provenance import ProvenanceRecorder
    from motif_ai.runtime.redact import build_redactor
    from motif_ai.core import provenance_sink
    store = RunStore(db_path_for("app"))
    store.begin_run(run_id="r1", application_id="app", argv=[], code_hash="h", config={}, host={})
    recorder = ProvenanceRecorder(store, "r1", build_redactor(env={}), "full")
    recorder.install()
    try:
        body()
    finally:
        recorder.close()
        store.finish_run("r1", "completed", 0)
        recorder.uninstall()
    store.flush(10)
    rows = store._query("SELECT phases_json FROM turn_provenance ORDER BY turn")
    store.close()
    cuts = [json.loads(r["phases_json"])["store_seq"] for r in rows]
    assert cuts[0] == 0 and cuts[1] == ids[0]


def test_forking_a_large_store_is_fast_and_reads_in_batches(tmp_path):
    import time
    import tracemalloc
    with MemoryStore(str(tmp_path / "big.db"), require_vectors=False, vectors=False) as source:
        nodes = 3000
        for i in range(nodes):
            source.commit(messages=[
                MessageRecord("wf", "A", "c1", i, "user", f"question {i} " + "x" * 200),
                MessageRecord("wf", "A", "c1", i, "assistant", f"answer {i} " + "y" * 400)],
                nodes=[node("A", i, f"summary {i}", n=i)])
        source.flush()
        already = tracemalloc.is_tracing()          # other tests may leave it on
        if not already:
            tracemalloc.start()
        tracemalloc.reset_peak()
        baseline = tracemalloc.get_traced_memory()[0]
        began = time.perf_counter()
        fork = source.fork(source.current_seq, "big")
        took = time.perf_counter() - began
        peak = tracemalloc.get_traced_memory()[1] - baseline
        if not already:
            tracemalloc.stop()
        try:
            conn = apsw.Connection(fork.backend.db_path, flags=apsw.SQLITE_OPEN_READONLY)
            assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 2 * nodes
            assert conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == nodes
            conn.close()
        finally:
            fork.close()
    print(f"fork of {2 * nodes} messages and {nodes} nodes: {took:.2f}s, peak {peak >> 20} MiB")
    assert took < 10 and peak < 64 * 1024 * 1024


# -- turns written after the cut (selective replay, M8c) ---------------------------------------
def test_a_fork_can_hold_chosen_turns_written_after_the_cut(store):
    marks = populate(store)                         # turns: A0 B0 A1 B1 A2 (seq order)
    cut = marks[1]                                  # A0 and B0
    fork = store.fork(cut, "b-also", None, [("wf", "B", "c1", 1), ("wf", "A", "c1", 1)])
    try:
        source = dump(store.backend.db_path)
        mine = dump(fork.backend.db_path)
        turns = lambda rows: sorted({(r[2], r[4]) for r in rows})          # noqa: E731 (agent, turn)
        assert turns(mine["messages"]) == [("A", 0), ("A", 1), ("B", 0), ("B", 1)]
        for table in ("messages", "nodes", "state_entries"):
            wanted = [r for r in source[table] if r[0] <= cut or r[0] in {m[0] for m in mine[table]}]
            assert mine[table] == wanted, table
        assert max(r[0] for r in mine["messages"]) <= store.current_seq
        assert fork.current_seq == max(max(r[0] for r in mine["messages"]),
                                       max(r[0] for r in mine["nodes"]))
        edges = {tuple(r) for r in mine["edges"]}
        assert {tuple(r) for r in source["edges"]} >= edges
        say(fork, "A", 2, "a new turn after the copied ones")       # the fork goes on from its newest write
        assert fork.current_seq > max(r[0] for r in mine["messages"])
    finally:
        fork.close()


def test_a_turn_already_in_the_fork_is_not_copied_twice(store):
    marks = populate(store)
    fork = store.fork(marks[2], "b-twice", None, [("wf", "A", "c1", 0), ("wf", "A", "c1", 1)])
    try:
        mine = dump(fork.backend.db_path)
        seqs = [r[0] for r in mine["messages"]]
        assert len(seqs) == len(set(seqs))
        assert fork.current_seq == marks[2]
    finally:
        fork.close()
