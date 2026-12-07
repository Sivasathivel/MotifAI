"""Maintenance inside a Workflow: merging, the hot set, the daemon, and that no fact is lost."""

import json
import random
import threading
import time

import pytest

from motif_ai import AgentNode, CustomLLM, MemoryConfig, MemoryStoreError, MaintenanceConfig, Workflow
from motif_ai.core import memory
from motif_ai.core.maintenance import MaintenanceDaemon
from test_memory import FakeEmbedder


@pytest.fixture(autouse=True)
def fake_default_embedder(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


MANUAL = MaintenanceConfig(enabled=False)      # tests run maintenance themselves


def block(**fields):
    return f"<motif_state>{json.dumps(fields)}</motif_state>"


def make(plan=None, maintenance=MANUAL, agents=("A",), **cfg):
    """A workflow whose model answers with a state block.  ``plan(n)`` gives the block's fields."""
    counters = {name: 0 for name in agents}
    # These tests are about the notes and retrieval; the ledger of everything the user said
    # (tests/test_ledger.py) would put every old statement in the prompt.
    cfg.setdefault("ledger_tokens", 0)

    def reply_for(name):
        def reply(prompt, context=None, **kw):
            counters[name] += 1
            n = counters[name]
            fields = {"topic": f"t{n}", "summary": f"summary {n}"}
            if plan is not None:
                fields.update(plan(n))
            return f"Reply {n}. " + block(**fields)
        return reply

    class W(Workflow):
        def __init__(self):
            super().__init__("wf", memory=MemoryConfig(durable=False, min_similarity=None, maintenance=maintenance, **cfg))
            for name in agents:
                setattr(self, name, AgentNode(self, name, role=f"role {name}", llm=CustomLLM(reply_for(name))))

    return W()


def talk(wf, count, name="A", text=lambda i: f"message {i} about shipping"):
    for i in range(count):
        wf.send(name, text(i))


def mem(wf, name="A"):
    return wf.agent_states[name].memory


def live_nodes(wf, name="A"):
    """The nodes that are not merged away, from storage (``replay`` also lists merged ones)."""
    wf.memory_store.flush()
    return {k: v for k, v in wf.memory_store.replay("wf", name).items() if v.status != "merged"}


def merged_ids(wf, name="A"):
    """The nodes storage holds as merged (the daemon writes them a little after the notes fold)."""
    wf.memory_store.flush()
    return {r.node_id for r in wf.memory_store.backend.node_rows("wf", name) if r.status == "merged"}


def check_invariants(wf, name="A"):
    """What must hold after any amount of maintenance (looked at between two passes)."""
    memory_ = mem(wf, name)
    with memory_._maintain_lock:            # the daemon may be running: a merge is atomic, a look is not
        memory_._persist_folds(wf.memory_store)    # storage catches up with the notes first
        _check_invariants(wf, name)


def _check_invariants(wf, name):
    memory_ = mem(wf, name)
    store = wf.memory_store
    store.flush()
    # (older conversations stay in storage as they were; only the current one is maintained)
    all_live = live_nodes(wf, name)
    stored_live = {k: v for k, v in all_live.items() if v.conversation_id == memory_.conversation_id}
    assert set(stored_live) == set(memory_.graph), "the in-memory graph differs from storage"
    versions = {}
    for row in store.backend.node_rows("wf", name):
        versions[row.node_id] = row                                  # the latest version of each
    merged = {n for n, row in versions.items() if row.status == "merged"}

    def resolve(node_id):
        seen = set()
        while node_id in merged:
            assert node_id not in seen, "a merge loop"
            seen.add(node_id)
            node_id = versions[node_id].merged_into
        assert node_id in all_live, f"{node_id} does not lead to a live node"
        return node_id

    for node_id in merged:
        resolve(node_id)
    for node in all_live.values():                                # parents lead somewhere, no cycles
        for parent in node.parent_node_ids:
            if parent in versions:
                resolve(parent)
    colour = {}

    def visit(node_id):
        if colour.get(node_id) == 1:
            raise AssertionError("a cycle in the graph")
        if colour.get(node_id) == 2 or node_id not in versions:
            return
        colour[node_id] = 1
        for parent in versions[node_id].parent_node_ids:
            visit(parent)
        colour[node_id] = 2

    for node_id in all_live:
        visit(node_id)
    conversation = memory_.conversation_id
    for turn in range(memory_.turn):                                 # every turn still has a live node
        found = store.backend.node_id_for_turn("wf", name, conversation, turn)
        if found is not None:
            resolve(found)


# ---------------------------------------------------------------------------
# Folding up a long conversation
# ---------------------------------------------------------------------------

def test_a_long_conversation_folds_into_the_oldest_hot_node():
    wf = make()
    talk(wf, 40)
    memory_ = mem(wf)
    assert len(memory_.graph) == 40
    report = wf.run_maintenance()["A"]
    cap = wf.memory_config.hot_node_cap
    assert report["merged"] == 40 - cap and len(memory_.graph) == cap == 3
    nodes = sorted(memory_.graph.values(), key=lambda n: n.turn_start)
    archive = nodes[0]
    assert archive.turn_start == 0 and archive.turn_end == 37          # one node covers the old turns
    assert all(n.turn_start == n.turn_end for n in nodes[1:])          # the two newest are untouched
    assert nodes[-1].turn_end == 39 and memory_.head.turn_end == 39
    assert archive.summary == "summary 38"                             # the child's rolling summary
    assert [n.node_id for n in memory_.hot] == [n.node_id for n in nodes]
    check_invariants(wf)


def test_only_the_oldest_hot_node_is_rewritten_and_the_others_are_new_versions_not_edits():
    wf = make()
    talk(wf, 10)
    store = wf.memory_store
    store.flush()
    versions_before = {}
    for row in store.backend.node_rows("wf", "A"):
        versions_before[row.node_id] = versions_before.get(row.node_id, 0) + 1
    ordered = sorted(mem(wf).graph.values(), key=lambda n: n.turn_start)
    wf.run_maintenance()
    store.flush()
    versions_after = {}
    for row in store.backend.node_rows("wf", "A"):
        versions_after[row.node_id] = versions_after.get(row.node_id, 0) + 1
    changed = {n for n in versions_after if versions_after[n] != versions_before.get(n)}
    assert changed == {n.node_id for n in ordered[:8]} | {ordered[7].node_id}   # 7 merged + the one rewritten
    assert versions_after[ordered[7].node_id] == versions_before[ordered[7].node_id] + 1
    assert all(versions_after[n.node_id] == versions_before[n.node_id] for n in ordered[8:])  # newest 2 untouched


def test_running_it_again_changes_nothing():
    wf = make()
    talk(wf, 40)
    wf.run_maintenance()
    graph = dict(mem(wf).graph)
    again = wf.run_maintenance()["A"]
    assert again["merged"] == 0 and mem(wf).graph.keys() == graph.keys()
    check_invariants(wf)


def test_nodes_within_the_hot_set_are_never_merged():
    wf = make()
    talk(wf, 3)
    assert wf.run_maintenance()["A"]["merged"] == 0 and len(mem(wf).graph) == 3
    talk(wf, 2)
    assert wf.run_maintenance()["A"]["merged"] == 2 and len(mem(wf).graph) == 3


def test_a_hot_node_cap_of_one_keeps_only_the_newest_node():
    wf = make(hot_node_cap=1)
    talk(wf, 6)
    wf.run_maintenance()
    assert len(mem(wf).graph) == 1 and mem(wf).head.turn_start == 0 and mem(wf).head.turn_end == 5
    check_invariants(wf)


def test_a_leaf_that_is_not_the_head_is_left_alone():
    wf = make()
    talk(wf, 3)
    memory_ = mem(wf)
    with memory_._lock:
        memory_.turn += 100                      # everything is now very old
    wf.run_maintenance()
    assert memory_.head is not None and memory_.head.node_id in memory_.graph   # the newest survives
    assert len(memory_.graph) >= 1
    check_invariants(wf)


def test_maintenance_never_changes_the_state_variables():
    def plan(n):
        fields = {}
        if n == 2:
            fields["state_variables"] = {"budget": {"value": 4000, "pinned": True}}
        if n == 3:
            fields["state_variables"] = {"note": {"value": "keep me", "pinned": False}}
        if n == 5:
            fields["state_variables"] = {"budget": {"value": 4500}}      # an update: stays pinned
        return fields
    wf = make(plan)
    talk(wf, 40)
    before = wf.get_memory_state("A")
    variables = {k: dict(v) for k, v in mem(wf).variables.items()}
    wf.run_maintenance()
    assert wf.get_memory_state("A") == before
    assert mem(wf).variables == variables
    assert variables["budget"]["value"] == 4500 and variables["budget"]["pinned"] is True
    assert "budget = 4500" in wf.agent_states["A"].memory.prepare("hi", "base").system_prompt
    # the unpinned variable lives on in the merged node that now holds it
    assert any("note" in n.state_variables for n in mem(wf).graph.values())


def test_replay_at_an_earlier_point_is_exactly_what_it_was():
    wf = make()
    talk(wf, 40)
    store = wf.memory_store
    store.flush()
    cut = store.backend.max_seq()
    before = {k: v.to_json() for k, v in store.replay("wf", "A", up_to_seq=cut).items()}
    wf.run_maintenance()
    after = {k: v.to_json() for k, v in store.replay("wf", "A", up_to_seq=cut).items()}
    assert before == after and len(before) == 40
    assert len(live_nodes(wf)) < 40                                       # while "now" has folded up
    assert [r for r in store.backend.node_rows("wf", "A") if r.status == "merged"]


def test_merged_nodes_are_marked_and_point_to_the_node_that_took_over():
    wf = make()
    talk(wf, 40)
    wf.run_maintenance()
    store = wf.memory_store
    rows = {}
    for row in store.backend.node_rows("wf", "A"):
        rows[row.node_id] = row
    merged = [r for r in rows.values() if r.status == "merged"]
    assert merged and all(r.merged_into in rows for r in merged)
    check_invariants(wf)


# ---------------------------------------------------------------------------
# Nothing is lost
# ---------------------------------------------------------------------------

FACTS = {
    3: "The steel duty is fixed at ten percent.",
    6: "Priya approves all purchases above 500 euros.",
    9: "The client's headquarters moved to Lisbon.",
}


def fact_text(i):
    return FACTS.get(i, f"Please draft section {i} of the shipping document.")


def test_every_raw_message_is_still_stored_and_every_user_message_can_be_found():
    wf = make()
    talk(wf, 45, text=fact_text)
    wf.run_maintenance()
    store = wf.memory_store
    assert len(store.get_messages("wf", "A")) == 90
    assert [m.content for m in wf.get_history("A")][::2] == [fact_text(i) for i in range(45)]
    for text in FACTS.values():
        hits = store.search("wf", "A", text.split()[1], limit=3)             # a distinctive word
        assert any(text in [m.content for m in h.messages] for h in hits), text
    check_invariants(wf)


def test_a_retrieved_old_fact_quotes_the_message_that_matched():
    wf = make()
    talk(wf, 45, text=fact_text)
    wf.run_maintenance()
    wf.memory_store.wait_for_embeddings(20)
    prepared = mem(wf).prepare("What is the levy on steel?", "base")
    system = prepared.system_prompt
    assert FACTS[3] in system                                       # the right message
    assert "Please draft section 0" not in system                    # not the oldest of the node's range


def test_two_facts_folded_into_one_node_can_both_be_asked_for():
    wf = make()
    talk(wf, 45, text=fact_text)
    wf.run_maintenance()
    wf.memory_store.wait_for_embeddings(20)
    archive = min(mem(wf).graph.values(), key=lambda n: n.turn_start)
    assert archive.turn_start <= 3 and archive.turn_end >= 9        # both facts live in the one node
    assert archive.node_id in {n.node_id for n in mem(wf).hot}     # which is among the hot ones
    for question, fact in (("Who signs off on big orders?", FACTS[6]),
                           ("Which city is the customer in now?", FACTS[9])):
        assert fact in mem(wf).prepare(question + " Priya Lisbon", "base").system_prompt


def test_a_search_for_a_fact_works_the_same_before_and_after():
    def found(wf):
        out = {}
        for text in FACTS.values():
            hits = wf.memory_store.search("wf", "A", text.split()[1], limit=3)
            out[text] = any(text in [m.content for m in h.messages] for h in hits)
        return out
    wf = make()
    talk(wf, 45, text=fact_text)
    wf.memory_store.wait_for_embeddings(20)
    before = found(wf)
    wf.run_maintenance()
    assert before == found(wf) == {t: True for t in FACTS.values()}


# ---------------------------------------------------------------------------
# Relevance, retrieval and the hot set
# ---------------------------------------------------------------------------

def test_a_strong_belief_is_carried_into_the_node_that_takes_over():
    def plan(n):
        return {"beliefs": {"level1": {"firm": {"value": "yes", "confidence": 1.0}}}} if n == 5 else {}
    wf = make(plan)
    talk(wf, 14)
    memory_ = mem(wf)
    wf.run_maintenance()
    archive = min(memory_.graph.values(), key=lambda n: n.turn_start)
    assert archive.beliefs["level1"]["firm"]["value"] == "yes"       # confidence 0.9 ** 6 is above 0.2
    status = {}
    for row in wf.memory_store.backend.node_rows("wf", "A"):
        status[row.node_id] = row.status
    assert sum(1 for s in status.values() if s == "hot") == len(memory_.hot) == 3
    assert sum(1 for s in status.values() if s == "merged") == 11


def test_a_belief_that_has_faded_is_not_carried_but_stays_in_the_merged_node():
    def plan(n):
        return {"beliefs": {"level1": {"mood": {"value": "calm", "confidence": 1.0}}}} if n == 1 else {}
    wf = make(plan)
    talk(wf, 30)
    wf.run_maintenance()
    assert all("mood" not in n.beliefs["level1"] for n in mem(wf).graph.values())
    old = [r for r in wf.memory_store.backend.node_rows("wf", "A") if r.status == "merged"
           and "mood" in r.beliefs["level1"]]
    assert old                                                      # still stored, in the merged version


def test_fading_beliefs_leave_the_notes_that_are_sent_to_the_model():
    def plan(n):
        return {"beliefs": {"level1": {"mood": {"value": "calm", "confidence": 1.0}}}} if n == 1 else {}
    wf = make(plan, hot_node_cap=50)
    wf.send("A", "hello")
    assert "believes mood=calm" in mem(wf).prepare("next", "base").system_prompt
    talk(wf, 14)                                                    # 0.9 ** 15 is below the threshold
    assert "mood=calm" not in mem(wf).prepare("next", "base").system_prompt


def test_the_relevance_is_stored_for_every_live_node():
    wf = make()
    talk(wf, 30)
    wf.run_maintenance()
    stored = wf.memory_store.backend.get_relevance("wf", "A")
    assert set(stored) == set(mem(wf).graph) and all(0.0 <= v[0] <= 1.0 for v in stored.values())


def test_a_rolling_summary_is_kept_and_nothing_cuts_it():
    from motif_ai import StateProtocolConfig
    long = " ".join(f"fact{i}" for i in range(150))                 # longer than the old cap of 600
    wf = make(lambda n: {"summary": f"{long} up to {n}"},
              protocol=StateProtocolConfig(max_summary_chars=3000, max_block_chars=6000))
    talk(wf, 10)
    wf.run_maintenance()
    archive = min(mem(wf).graph.values(), key=lambda n: n.turn_start)
    assert archive.summary.endswith("up to 8") and long in archive.summary


def test_no_model_is_called_by_maintenance():
    calls = []
    wf = make(lambda n: calls.append(n) or {})
    talk(wf, 20)
    seen = len(calls)
    wf.run_maintenance()
    assert len(calls) == seen


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------

def test_a_failed_write_changes_nothing():
    wf = make()
    talk(wf, 40)
    memory_ = mem(wf)
    before = dict(memory_.graph)
    store = wf.memory_store
    original = store.commit
    store.commit = lambda **kw: (_ for _ in ()).throw(MemoryStoreError("disk full"))
    report = wf.run_maintenance()["A"]
    store.commit = original
    assert report["merged"] == 0 and memory_.graph == before
    check_invariants(wf)
    assert wf.run_maintenance()["A"]["merged"] > 0                  # and it works once the store does


def test_a_node_whose_block_is_still_arriving_is_not_touched():
    from test_workflow_streaming import StreamLLM
    gate = threading.Event()
    llm = StreamLLM(gate=gate)

    class W(Workflow):
        def __init__(self):
            super().__init__("wf", memory=MemoryConfig(durable=False, min_similarity=None, maintenance=MANUAL))
            self.agent = AgentNode(self, "A", role="r", llm=llm)
    wf = W()
    gate.set()
    talk(wf, 3)                                   # blocks arrive at once
    memory_ = mem(wf)
    gate.clear()
    wf.send("A", "one more")                      # returns early; its block waits for the gate
    pending = memory_._pending[0].node.node_id
    with memory_._lock:
        memory_.turn += 100
    memory_._maintain(wf.memory_store, MANUAL)    # does not wait for the block
    assert pending in memory_.graph
    gate.set()
    memory_.wait_pending(10)
    assert memory_.head.node_id == pending


def test_two_agents_in_a_workflow_are_maintained_separately():
    wf = make(agents=("A", "B"))
    talk(wf, 40, "A")
    talk(wf, 5, "B")
    report = wf.run_maintenance()
    assert report["A"]["merged"] == 37 and report["B"]["merged"] == 2
    check_invariants(wf, "A"), check_invariants(wf, "B")
    assert len(mem(wf, "A").graph) == len(mem(wf, "B").graph) == 3


def test_maintenance_on_a_workflow_without_memory_does_nothing():
    class W(Workflow):
        def __init__(self):
            super().__init__("plain", memory=None)
            self.a = AgentNode(self, "A", role="r", llm=CustomLLM(lambda p, **kw: "x"))
    assert W().run_maintenance() == {}


def test_new_conversation_starts_with_an_empty_graph_and_old_nodes_stay_stored():
    wf = make()
    talk(wf, 40)
    wf.run_maintenance()
    stored_before = len(wf.memory_store.backend.node_rows("wf", "A"))
    wf.clear_history("A")
    assert mem(wf).graph == {} and mem(wf).children == {}
    talk(wf, 3)
    assert len(mem(wf).graph) == 3
    assert len(wf.memory_store.backend.node_rows("wf", "A")) >= stored_before
    check_invariants(wf)


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------

def test_sending_while_maintenance_runs_loses_nothing():
    wf = make()
    stop, errors = threading.Event(), []

    def maintain_forever():
        try:
            while not stop.is_set():
                mem(wf).maintain()
        except Exception as exc:  # pragma: no cover - fails the test below
            errors.append(exc)

    worker = threading.Thread(target=maintain_forever)
    talk(wf, 5)
    worker.start()
    for i in range(80):                       # a sender with the small gaps of a real one
        wf.send("A", f"message {i} about shipping")
        time.sleep(0.004)
    stop.set()
    worker.join(10)
    assert not errors
    merged_during = len(merged_ids(wf))
    assert len(wf.get_history("A")) == 170 and len(wf.memory_store.get_messages("wf", "A")) == 170
    check_invariants(wf)
    assert merged_during > 0                  # maintenance did run alongside the sends
    wf.run_maintenance()
    check_invariants(wf)


def test_parallel_agents_and_a_manual_pass_agree_with_storage():
    wf = make(agents=("A", "B", "C"))
    threads = [threading.Thread(target=talk, args=(wf, 50, n)) for n in ("A", "B", "C")]
    [t.start() for t in threads]
    for _ in range(20):
        wf.run_maintenance()
    [t.join(20) for t in threads]
    wf.run_maintenance()
    for name in ("A", "B", "C"):
        check_invariants(wf, name)


def test_random_conversations_never_lose_a_turn_a_fact_or_a_variable():
    for seed in range(16):
        rng = random.Random(seed)
        words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]

        def plan(n, rng=rng):
            fields = {}
            if rng.random() < 0.3:
                fields["state_variables"] = {rng.choice(["a", "b", "c"]): {
                    "value": rng.choice([1, 2, None]), "pinned": rng.random() < 0.5}}
            if rng.random() < 0.3:
                fields["beliefs"] = {"level1": {rng.choice(["x", "y"]): {
                    "value": rng.choice([1, 2]), "confidence": rng.random()}}}
            return fields
        wf = make(plan, hot_node_cap=rng.randint(1, 4))
        if seed % 2:
            mem(wf)._merging = True          # half of them fold as they go, as with the daemon
        texts = []
        for turn in range(rng.randint(20, 50)):
            text = f"turn {turn} {rng.choice(words)} {rng.choice(words)} unique{seed}x{turn}x"
            texts.append(text)
            wf.send("A", text)
            if rng.random() < 0.3:
                state = wf.get_memory_state("A")
                wf.run_maintenance()
                assert wf.get_memory_state("A") == state, f"seed {seed}: the state changed"
        wf.run_maintenance()
        check_invariants(wf)
        store = wf.memory_store
        assert len(store.get_messages("wf", "A")) == 2 * len(texts)
        for text in texts:
            token = text.split()[-1]
            hits = store.search("wf", "A", token, limit=5)
            assert any(text in [m.content for m in h.messages] for h in hits), f"seed {seed}: lost {text!r}"


# ---------------------------------------------------------------------------
# The daemon
# ---------------------------------------------------------------------------

def wait_for(condition, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


FAST = MaintenanceConfig(interval=0.05, min_new_turns=1)


def test_one_daemon_thread_maintains_every_agent_of_every_workflow():
    first = make(maintenance=FAST)
    second = make(maintenance=FAST, agents=("B", "C"))
    talk(first, 40)
    talk(second, 40, "B")
    talk(second, 40, "C")
    assert wait_for(lambda: not mem(first)._marks and not mem(second, "B")._marks
                    and not mem(second, "C")._marks)             # written to storage by the daemon
    assert merged_ids(first) and merged_ids(second, "B") and merged_ids(second, "C")
    daemons = [t for t in threading.enumerate() if t.name == "motif-maintenance"]
    assert len(daemons) == 1 and daemons[0].daemon
    for wf, name in ((first, "A"), (second, "B"), (second, "C")):
        check_invariants(wf, name)


def test_the_daemon_waits_for_enough_new_turns():
    wf = make(maintenance=MaintenanceConfig(interval=0.05, min_new_turns=1000))
    talk(wf, 40)
    time.sleep(0.4)
    assert len(mem(wf)._marks) == 37 and not merged_ids(wf)     # folded in the notes, not yet written


def test_disabled_maintenance_is_never_run_by_the_daemon():
    wf = make(maintenance=MaintenanceConfig(enabled=False, interval=0.05, min_new_turns=1))
    talk(wf, 40)
    time.sleep(0.4)
    assert len(mem(wf).graph) == 40 and mem(wf) not in MaintenanceDaemon.instance().registered()


def test_closing_a_workflow_takes_its_agents_off_the_daemon():
    wf = make(maintenance=FAST)
    wf.send("A", "hello")
    assert mem(wf) in MaintenanceDaemon.instance().registered()
    wf.close_sync()
    assert mem(wf) not in MaintenanceDaemon.instance().registered()


def test_the_daemon_does_not_keep_a_workflow_alive():
    import gc
    wf = make(maintenance=FAST)
    wf.send("A", "hello")
    memory_ = mem(wf)
    registered_before = len(MaintenanceDaemon.instance().registered())
    del wf, memory_
    gc.collect()
    assert wait_for(lambda: len(MaintenanceDaemon.instance().registered()) < registered_before)


def test_a_daemon_with_nobody_to_look_after_ends_its_thread_and_restarts_when_needed():
    class Fake:
        def __init__(self):
            self.config = MemoryConfig(durable=False, maintenance=MaintenanceConfig(interval=0.02))
            self.calls = 0

        def maintain_if_due(self):
            self.calls += 1
    daemon = MaintenanceDaemon()
    one = Fake()
    daemon.register(one)
    assert wait_for(lambda: one.calls >= 2)
    thread = daemon._thread
    daemon.unregister(one)
    thread.join(5)
    assert not thread.is_alive()
    two = Fake()
    daemon.register(two)
    assert wait_for(lambda: two.calls >= 1) and daemon._thread is not thread
    daemon.unregister(two)


def test_a_failing_agent_does_not_stop_the_daemon():
    class Broken:
        def __init__(self):
            self.config = MemoryConfig(durable=False, maintenance=MaintenanceConfig(interval=0.02))

        def maintain_if_due(self):
            raise RuntimeError("bug")

    class Fine(Broken):
        calls = 0

        def maintain_if_due(self):
            Fine.calls += 1
    daemon = MaintenanceDaemon()
    broken, fine = Broken(), Fine()
    daemon.register(broken)
    daemon.register(fine)
    assert wait_for(lambda: Fine.calls >= 3)
    daemon.unregister(broken), daemon.unregister(fine)


def test_maintenance_does_not_slow_sending_down():
    def timed(maintenance):
        wf = make(maintenance=maintenance)
        samples = []
        for i in range(120):
            start = time.perf_counter()
            wf.send("A", f"message {i} about shipping schedules")
            samples.append(time.perf_counter() - start)
        return sorted(samples)[len(samples) // 2]
    quiet = timed(MaintenanceConfig(enabled=False))
    busy = timed(MaintenanceConfig(interval=0.01, min_new_turns=1))
    assert busy < quiet * 2 + 0.005, (quiet, busy)


def test_maintenance_waits_while_a_send_is_in_its_critical_part():
    wf = make(maintenance=MaintenanceConfig(interval=60, min_new_turns=30))   # due, but not overdue
    talk(wf, 29)                                 # 26 nodes waiting: not due yet, whoever looks
    memory_ = mem(wf)
    with memory_._foreground():
        talk(wf, 5)                              # 31 waiting while a send is in its critical part
        before = len(memory_._marks)
        assert before == 31
        memory_.maintain_if_due()                # the daemon's entry point: it stands back
        assert len(memory_._marks) == before
    memory_.maintain_if_due()
    assert wait_for(lambda: len(memory_._marks) < before)   # by this call or by the daemon itself


def test_a_pass_that_is_waiting_for_a_send_goes_on_after_a_limited_time(monkeypatch):
    wf = make()
    talk(wf, 40)
    memory_ = mem(wf)
    with memory_._lock:
        memory_._busy = 1                        # a send that never ends
    start = time.monotonic()
    memory_._wait_until_idle(limit=0.05)
    assert 0.04 <= time.monotonic() - start < 1.0
    with memory_._lock:
        memory_._busy = 0


def test_an_agent_that_is_called_back_to_back_is_still_maintained():
    wf = make(maintenance=MaintenanceConfig(interval=0.02, min_new_turns=2))
    stop = threading.Event()

    def never_idle():                       # holds the "a send is in its critical part" mark
        memory_ = mem(wf)
        while not stop.is_set():
            with memory_._foreground():
                time.sleep(0.001)
    talk(wf, 60)
    holder = threading.Thread(target=never_idle)
    holder.start()
    try:
        assert wait_for(lambda: bool(merged_ids(wf)), timeout=15)
    finally:
        stop.set()
        holder.join(5)
    check_invariants(wf)


# ---------------------------------------------------------------------------
# One graph per workflow, or one per agent
# ---------------------------------------------------------------------------

def test_the_agents_of_a_workflow_share_one_graph_by_default():
    wf = make(agents=("A", "B"))
    talk(wf, 4, "A")
    talk(wf, 2, "B")
    graph = wf.memory_graph()
    assert graph is wf.memory_graph("A") is wf.memory_graph("B")
    assert sorted(graph.agents()) == ["A", "B"]
    assert len(graph.nodes()) == 6 and len(graph.nodes("A")) == 4 and len(graph.nodes("B")) == 2
    node = mem(wf, "A").head
    assert graph.get(node.node_id) is node                              # found by id, from any agent
    assert graph.get("no-such-node") is None


def test_each_agent_still_has_its_own_hot_set_and_branch_in_a_shared_graph():
    wf = make(agents=("A", "B"))
    talk(wf, 40, "A")
    talk(wf, 5, "B")
    wf.run_maintenance()
    assert len(mem(wf, "A").hot) == len(mem(wf, "B").hot) == 3         # hot_node_cap is per agent
    assert {n.agent_id for n in mem(wf, "A").hot} == {"A"}
    assert len(wf.memory_graph().nodes()) == 6
    for name in ("A", "B"):
        check_invariants(wf, name)


def test_a_workflow_can_keep_one_graph_per_agent():
    wf = make(agents=("A", "B"), graph="agent")
    talk(wf, 4, "A")
    talk(wf, 2, "B")
    assert wf.memory_graph("A") is not wf.memory_graph("B")
    assert len(wf.memory_graph("A").nodes()) == 4 and len(wf.memory_graph("B").nodes()) == 2
    assert wf.memory_graph("A").get(mem(wf, "B").head.node_id) is None
    with pytest.raises(Exception):
        wf.memory_graph()                                              # which agent?


def test_the_graph_setting_is_validated():
    with pytest.raises(ValueError):
        MemoryConfig(graph="everyone")
    with pytest.raises(ValueError):
        MemoryConfig(hot_node_cap=0)
    assert MemoryConfig().graph == "workflow"


def test_a_merged_node_is_no_longer_in_the_graph_but_its_id_still_resolves_in_storage():
    wf = make()
    talk(wf, 10)
    first = min(mem(wf).graph.values(), key=lambda n: n.turn_start)
    wf.run_maintenance()
    assert wf.memory_graph().get(first.node_id) is None
    wf.memory_store.flush()
    stored = wf.memory_store.get_node("wf", first.node_id)
    assert stored.status == "merged" and stored.merged_into in mem(wf).graph


def test_a_fact_in_a_node_that_is_folded_but_not_yet_written_can_still_be_retrieved():
    wf = make()
    mem(wf)._merging = True                      # as when the daemon is looking after the agent
    talk(wf, 12, text=fact_text)                 # folded in memory, nothing written yet
    wf.memory_store.wait_for_embeddings(20)
    assert len(mem(wf).hot) == 3 and mem(wf)._marks         # folded in the notes, not yet written
    assert not any(n.turn_start == n.turn_end == 6 for n in mem(wf).hot)   # it is inside a hot node
    system = mem(wf).prepare("Who signs off on big orders? Priya", "base").system_prompt
    assert FACTS[6] in system                    # quoted although the node is already in the notes


# ---------------------------------------------------------------------------
# The compactor: the foreground folds in memory, the daemon only writes
# ---------------------------------------------------------------------------

def eager(wf, name="A"):
    mem(wf, name)._merging = True               # as when the daemon looks after the agent
    return wf


def test_the_notes_show_exactly_the_hot_nodes_at_once_without_any_write():
    wf = eager(make())
    store = wf.memory_store
    talk(wf, 30)
    memory_ = mem(wf)
    assert len(memory_.hot) == len(memory_.graph) == 3 and len(memory_._marks) == 27
    assert not merged_ids(wf)                                    # nothing was written for the folds
    archive = memory_.hot[0]
    assert archive.turn_start == 0 and archive.turn_end == 27    # the oldest hot node holds the rest
    assert memory_.head.turn_end == 29
    prompt = memory_.prepare("next", "base").system_prompt
    assert prompt.count("\n- ") <= 3 + 3                         # the hot nodes, plus a few retrieved lines


def test_the_daemons_write_gives_the_same_nodes_as_folding_in_one_batch():
    folded_as_you_go = eager(make())
    folded_in_a_batch = make()
    for wf in (folded_as_you_go, folded_in_a_batch):
        talk(wf, 25, text=fact_text)
    folded_as_you_go.run_maintenance()
    folded_in_a_batch.run_maintenance()

    def shape(wf):
        return sorted((n.turn_start, n.turn_end, n.topic, n.summary, json.dumps(n.state_variables, sort_keys=True),
                       json.dumps(n.beliefs, sort_keys=True)) for n in mem(wf).graph.values())
    assert shape(folded_as_you_go) == shape(folded_in_a_batch)
    assert not mem(folded_as_you_go)._marks
    check_invariants(folded_as_you_go)


def test_storage_ends_up_exactly_as_the_notes_were():
    wf = eager(make())
    talk(wf, 30, text=fact_text)
    memory_ = mem(wf)
    in_notes = {n.node_id: n.to_json() for n in memory_.graph.values()}
    memory_.persist_folds()
    wf.memory_store.flush()
    in_storage = {k: v.to_json() for k, v in live_nodes(wf).items()}
    assert set(in_storage) == set(in_notes)
    for node_id, node in live_nodes(wf).items():
        mine = memory_.graph[node_id]
        assert (node.turn_start, node.turn_end, node.summary, node.state_variables, node.beliefs) == \
            (mine.turn_start, mine.turn_end, mine.summary, mine.state_variables, mine.beliefs)
    assert len(merged_ids(wf)) == 27


def test_closing_a_workflow_writes_the_folds_that_are_left():
    wf = eager(make())
    talk(wf, 20)
    store = wf.memory_store
    assert not merged_ids(wf)
    memory_ = mem(wf)
    memory_.stop_maintenance()
    assert not memory_._marks and len(merged_ids(wf)) == 17


def test_a_fold_into_a_node_whose_block_is_still_arriving_keeps_what_was_folded():
    from test_workflow_streaming import StreamLLM
    gate = threading.Event()
    llm = StreamLLM(gate=gate)

    class W(Workflow):
        def __init__(self):
            super().__init__("wf", memory=MemoryConfig(durable=False, min_similarity=None, maintenance=MANUAL, hot_node_cap=1))
            self.agent = AgentNode(self, "A", role="r", llm=llm)
    wf = eager(W())
    gate.set()
    talk(wf, 3)
    memory_ = mem(wf)
    gate.clear()
    wf.send("A", "one more")                      # returns early: its node is provisional, the old one folded into it
    assert memory_._pending and memory_.head.turn_start == 0 and memory_.head.turn_end == 3
    gate.set()
    memory_.wait_pending(10)
    head = memory_.head
    assert not head.provisional and head.turn_start == 0 and head.turn_end == 3   # the final node kept it
    memory_.persist_folds()
    check_invariants(wf)
    assert len(live_nodes(wf)) == 1


def test_a_daemon_that_never_runs_costs_the_notes_nothing():
    wf = eager(make(maintenance=MaintenanceConfig(interval=3600, min_new_turns=10_000)))
    talk(wf, 100)
    memory_ = mem(wf)
    sizes = [len(memory_.prepare("q", "base").system_prompt)]
    talk(wf, 50)
    sizes.append(len(memory_.prepare("q", "base").system_prompt))
    assert len(memory_.hot) == 3 and abs(sizes[1] - sizes[0]) < 400    # the notes do not grow with the backlog
