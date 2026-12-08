"""References between agents, per-agent graphs and search across a shared graph (phase 6c)."""

import asyncio
import json
import logging

import pytest

from motif_ai import (
    AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, MemoryStore, MessageRecord, StateNode,
    Workflow,
)
from motif_ai.core import memory
from motif_ai.core.exceptions import WorkflowError
from test_memory import FakeEmbedder


@pytest.fixture(autouse=True)
def fake_default_embedder(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


class Model:
    """Answers with a state block that says what the turn was about; keeps what it was shown."""

    def __init__(self):
        self.calls = []

    def llm(self, who):
        def generate(prompt, context=None, **kwargs):
            self.calls.append((who, context[0].content, [m.content for m in context[1:]]))
            n = sum(1 for call in self.calls if call[0] == who)
            said = context[-1].content.split("\n")[0]
            state = {"topic": f"{who} {n}", "summary": f"{who} noted: {said}"}
            return f"Answer. <motif_state>{json.dumps(state)}</motif_state>"
        return CustomLLM(generate)

    def system(self, who, index=-1):
        return [c for c in self.calls if c[0] == who][index][1]


def build(agents=("A", "B"), graph_override=None, **config):
    model = Model()
    config.setdefault("durable", False)
    config.setdefault("min_similarity", None)
    config.setdefault("maintenance", MaintenanceConfig(enabled=False))

    class W(Workflow):
        def __init__(self, name="refs-wf"):
            super().__init__(name, memory=MemoryConfig(**config))
            for who in agents:
                setattr(self, f"agent_{who}", AgentNode(
                    self, who, role=f"role of {who}", llm=model.llm(who),
                    graph=(graph_override or {}).get(who)))

    return W(), model


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------

def test_a_reference_by_agent_name_puts_its_newest_note_in_front_of_the_other_agent():
    wf, model = build()
    wf.send("A", "the vault code is 4711")
    wf.send("B", "hello")
    assert "Referenced notes" not in model.system("B")
    wf.send("B", "what did A learn?", refs=["A"])
    system = model.system("B")
    assert "Referenced notes" in system and "(from A)" in system
    assert "A noted: the vault code is 4711" in system
    wf.send("B", "and now?")
    assert "Referenced notes" not in model.system("B")          # for that turn only


def test_a_reference_by_node_and_by_latest_node():
    wf, model = build()
    wf.send("A", "first fact")
    ref = wf.latest_node("A")
    assert set(ref) == {"agent_id", "node_id"} and ref["agent_id"] == "A"
    wf.send("A", "second fact")
    wf.send("B", "x", refs=[ref])                               # the first one, by pointer
    assert "A noted: first fact" in model.system("B")
    node = wf.memory_store.get_node("refs-wf", ref["node_id"])
    wf.send("B", "y", refs=[node])                              # a node stands for itself
    assert "A noted: first fact" in model.system("B")
    assert wf.latest_node("B")["agent_id"] == "B"


def test_the_node_made_by_the_turn_points_to_what_it_was_given():
    wf, _ = build()
    wf.send("A", "a fact")
    pointer = wf.latest_node("A")
    wf.send("B", "use it", refs=["A"])
    head = wf.agent_states["B"].memory.head
    assert head.refs == [pointer]
    wf.agent_states["B"].memory.wait_pending()
    wf.memory_store.flush()
    edges = wf.memory_store.backend._read(
        "SELECT src_agent_id, dst_agent_id, dst_node_id, kind FROM edges WHERE kind = 'ref'")
    assert ("B", "A", pointer["node_id"], "ref") in edges


def test_a_node_that_was_merged_away_is_followed_to_the_node_that_holds_it():
    wf, model = build(hot_node_cap=1, maintenance=MaintenanceConfig(interval=3600))
    wf.send("A", "alpha fact")
    old = wf.latest_node("A")
    for i in range(3):
        wf.send("A", f"later {i}")
    wf.run_maintenance("A")
    assert wf.memory_store.get_node("refs-wf", old["node_id"]).status == "merged"
    wf.send("B", "what was it?", refs=[old])
    assert "refs-wf" and "(from A)" in model.system("B")


def test_a_reference_that_cannot_be_resolved_leaves_no_trace():
    wf, model = build()
    wf.send("B", "one")
    turn_before = wf.agent_states["B"].memory.turn
    with pytest.raises(WorkflowError, match="cannot be resolved"):
        wf.send("B", "two", refs=[{"agent_id": "A", "node_id": "no-such-node"}])
    with pytest.raises(WorkflowError, match="no notes yet"):
        wf.send("B", "three", refs=["A"])
    assert wf.agent_states["B"].memory.turn == turn_before
    assert [m.content for m in wf.get_history("B") if m.role == "user"] == ["one"]
    with pytest.raises(WorkflowError, match="A reference is"):
        wf.send("B", "four", refs=[42])


def test_a_node_of_another_workflow_is_refused():
    one, _ = build()
    two, _ = build()
    two.name = "other-wf"
    one.send("A", "a fact")
    foreign = one.latest_node("A")
    other = build()[0]
    other.send("B", "x")
    with pytest.raises(WorkflowError, match="cannot be resolved"):
        other.send("B", "y", refs=[{"agent_id": "A", "node_id": foreign["node_id"]}])


def test_references_need_memory():
    wf = Workflow("plain", memory=None)
    AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **k: "x"))
    with pytest.raises(WorkflowError, match="memory=None"):
        wf.send("A", "hi", refs=["A"])


def test_references_are_always_included_and_counted_against_the_budget(caplog):
    wf, model = build(token_budget=30)
    wf.send("A", "x" * 400)
    with caplog.at_level(logging.WARNING, logger="motif_ai.core.agent_memory"):
        wf.send("B", "hi", refs=["A"])
        wf.send("B", "again", refs=["A"])
    assert "A noted: xxx" in model.system("B")                  # over the budget, kept anyway
    assert sum("referenced for agent 'B'" in r.getMessage() for r in caplog.records) == 1


def test_latest_node_does_not_wait_for_a_state_block_that_is_still_arriving():
    wf, _ = build()
    wf.send("A", "a fact")
    memory_ = wf.agent_states["A"].memory

    def never(*a, **k):
        raise AssertionError("waited")
    memory_.wait_pending = never
    assert wf.latest_node("A")["agent_id"] == "A"


def test_references_work_with_send_async_and_stream():
    wf, model = build()
    wf.send("A", "async fact")
    asyncio.run(wf.send_async("B", "one", refs=["A"]))
    assert "A noted: async fact" in model.system("B")
    "".join(wf.stream("B", "two", refs=["A"]))
    assert "A noted: async fact" in model.system("B")

    async def run():
        return [piece async for piece in wf.stream_async("B", "three", refs=["A"])]
    asyncio.run(run())
    assert "A noted: async fact" in model.system("B")


def test_references_work_when_each_agent_has_its_own_graph():
    wf, model = build(graph="agent")
    wf.send("A", "separate graphs")
    wf.send("B", "x", refs=["A"])
    assert "A noted: separate graphs" in model.system("B")


# ---------------------------------------------------------------------------
# One graph or several
# ---------------------------------------------------------------------------

def test_an_agent_can_have_a_graph_of_its_own_in_a_shared_workflow():
    wf, _ = build(agents=("A", "B", "C"), graph_override={"C": "agent"})
    assert wf.memory_graph("A") is wf.memory_graph("B")
    assert wf.memory_graph("C") is not wf.memory_graph("A")
    assert wf.memory_graph("C").agents() == ["C"]
    assert sorted(wf.memory_graph("A").agents()) == ["A", "B"]


def test_an_agent_can_share_the_graph_when_the_default_is_one_each():
    wf, _ = build(agents=("A", "B", "C"), graph="agent", graph_override={"A": "workflow", "B": "workflow"})
    assert wf.memory_graph("A") is wf.memory_graph("B")
    assert wf.memory_graph("C").agents() == ["C"]
    with pytest.raises(WorkflowError, match="Name an agent"):
        wf.memory_graph()


def test_a_bad_graph_setting_is_refused():
    wf = Workflow("w", memory=None)
    with pytest.raises(ValueError, match="graph must be"):
        AgentNode(wf, "A", role="r", graph="everyone")
    with pytest.raises(ValueError, match="search_scope"):
        MemoryConfig(search_scope="all")


# ---------------------------------------------------------------------------
# Search across the agents of a graph
# ---------------------------------------------------------------------------

def test_search_can_reach_the_notes_of_the_other_agents_of_the_graph():
    wf, model = build(search_scope="graph")
    wf.send("A", "the vault code is 4711 and the colour is purple")
    for i in range(4):
        wf.send("A", f"filler talk number {i} about nothing")
    wf.memory_store.flush()     # a search sees what is written; writing is behind the send
    wf.send("B", "what is the vault code colour")
    system = model.system("B")
    assert "(from A)" in system and "4711" in system


def test_search_stays_with_the_agent_by_default():
    wf, model = build()
    wf.send("A", "the vault code is 4711 and the colour is purple")
    for i in range(4):
        wf.send("A", f"filler talk number {i} about nothing")
    wf.send("B", "what is the vault code colour")
    assert "4711" not in model.system("B")


def test_search_does_not_cross_into_a_graph_of_its_own():
    wf, model = build(search_scope="graph", graph_override={"A": "agent"})
    wf.send("A", "the vault code is 4711 and the colour is purple")
    wf.send("B", "what is the vault code colour")
    assert "4711" not in model.system("B")


def test_store_search_across_agents_finds_each_agents_notes_and_names_whose():
    with MemoryStore(":memory:", embedder=FakeEmbedder()) as store:
        for agent, text in (("A", "the tariff on steel is high"), ("B", "the duty on lumber is low")):
            node = StateNode(workflow_id="w", agent_id=agent, conversation_id="c", turn_start=0,
                             turn_end=0, topic="trade", summary=text)
            store.commit(nodes=[node], messages=[
                MessageRecord("w", agent, "c", 0, "user", text)])
        store.flush()
        store.wait_for_embeddings(10)
        alone = store.search("w", "A", "duty on lumber")
        assert all(hit.node.agent_id == "A" for hit in alone)
        both = store.search("w", "A", "duty on lumber", also_agents=["B"])
        assert both and both[0].node.agent_id == "B"
        assert {hit.node.agent_id for hit in store.search("w", "A", "tariff duty", also_agents=["B"])} \
            == {"A", "B"}
