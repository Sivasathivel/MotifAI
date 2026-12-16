"""Tests for agent memory inside a Workflow (phase 3)."""

import asyncio
import dataclasses
import json
import logging
import threading
import time

import pytest

from motif_ai import (
    AgentNode,
    MaintenanceConfig,
    CustomLLM,
    MemoryConfig,
    MemoryStore,
    MemoryStoreError,
    Workflow,
)
from motif_ai.core import memory
from motif_ai.core.exceptions import WorkflowError
from motif_ai.core.llm import Message, ToolCallMessage, ToolCallRequest
from test_memory import FakeEmbedder


@pytest.fixture(autouse=True)
def fake_default_embedder(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


def block(**fields):
    return f"<motif_state>{json.dumps(fields)}</motif_state>"


class Script:
    """A fake model: records every call and answers from a function of the turn number."""

    def __init__(self, reply=None):
        self.calls = []  # list of message lists, as the model saw them
        self._reply = reply or (lambda n, messages: (
            f"Answer {n}. " + block(topic=f"t{n}", summary=f"summary {n}")))

    def llm(self):
        def generate(prompt, context=None, **kwargs):
            self.calls.append(list(context))
            return self._reply(len(self.calls), context)
        return CustomLLM(generate)

    def system(self, call=-1):
        return self.calls[call][0].content

    def text(self, call=-1):
        return "\n".join(m.content or "" for m in self.calls[call])


def make(script=None, agents=("A",), durable=False, **kwargs):
    script = script or Script()
    # These tests are about the turn itself; maintenance (on by default) has its own tests and
    # would make the stored nodes depend on timing.
    config = kwargs.setdefault("memory", MemoryConfig())
    if isinstance(config, MemoryConfig) and config.maintenance == MaintenanceConfig():
        kwargs["memory"] = dataclasses.replace(config, maintenance=MaintenanceConfig(enabled=False))
    if isinstance(kwargs["memory"], MemoryConfig) and durable is False:
        kwargs["memory"] = dataclasses.replace(kwargs["memory"], durable=False)

    class W(Workflow):
        def __init__(self):
            super().__init__("wf", **kwargs)
            self.nodes_by_name = {name: AgentNode(self, name, role=f"role of {name}",
                                                  llm=script.llm()) for name in agents}

    return W(), script


# ---------------------------------------------------------------------------
# Memory off: unchanged behaviour
# ---------------------------------------------------------------------------

def test_memory_off_sends_the_full_history_and_changes_nothing():
    wf, script = make(Script(lambda n, m: f"Plain {n}. " + block(topic="x")), memory=None)
    for i in range(5):
        reply = wf.send("A", f"question {i}")
    assert reply.content.endswith("</motif_state>")  # nothing parsed or stripped
    last = script.calls[-1]
    assert [m.role for m in last] == ["system"] + ["user", "assistant"] * 4 + ["user"]
    assert "motif_state" not in last[0].content  # no instruction added
    assert len(wf.get_history("A")) == 10
    with pytest.raises(WorkflowError):
        wf.remember("A", "k", "v")
    with pytest.raises(WorkflowError):
        wf.memory_store


# ---------------------------------------------------------------------------
# Memory on: the context
# ---------------------------------------------------------------------------

def test_context_is_system_memory_recent_turns_and_input():
    wf, script = make()
    for i in range(6):
        wf.send("A", f"question {i}")
    last = script.calls[-1]
    assert [m.role for m in last] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert [m.content for m in last[1:5:2]] == ["question 3", "question 4"]
    assert last[5].content.startswith("question 5")          # plus the reminder, see below
    system = last[0].content
    assert system.startswith("Role of A") or "role of A" in system
    assert "<motif_state>" in system                  # the instruction
    assert "Recent notes:" in system and "summary 5" in system   # the memory section


def test_the_agents_own_prompt_is_never_changed():
    wf, script = make()
    agent = wf.agent_states["A"].agent
    before = agent.system_prompt
    wf.send("A", "hi")
    wf.send("A", "again")
    assert agent.system_prompt == before and "motif_state" not in before


def test_reply_is_stripped_but_the_raw_reply_is_stored():
    wf, script = make()
    reply = wf.send("A", "hi")
    assert reply.content == "Answer 1."
    stored = wf.memory_store.get_messages("wf", "A")
    assert [m.role for m in stored] == ["user", "assistant"]
    assert "<motif_state>" in stored[1].content          # raw, with the block
    assert [m.content for m in wf.get_history("A")] == ["hi", "Answer 1."]
    assert wf.get_history("A")[1].call_id == reply.call_id


def test_nodes_are_stored_and_chained():
    wf, script = make(Script(lambda n, m: "ok " + block(
        topic=f"t{n}", summary=f"s{n}", state_variables={f"k{n}": {"value": n}})))
    for i in range(3):
        wf.send("A", f"q{i}")
    graph = wf.memory_store.replay("wf", "A")
    nodes = sorted(graph.values(), key=lambda n: n.turn_start)
    assert [n.topic for n in nodes] == ["t1", "t2", "t3"]
    assert nodes[1].parent_node_ids == [nodes[0].node_id]
    assert nodes[2].parent_node_ids == [nodes[1].node_id]
    assert [n.turn_start for n in nodes] == [0, 1, 2]
    assert wf.get_memory_state("A")["state_variables"]["k3"]["value"] == 3


def test_context_stays_bounded_while_full_history_grows():
    def size(wf, script):
        for i in range(40):
            wf.send("A", f"This is question number {i} with some padding words to make it longer.")
        return sum(len(m.content or "") for m in script.calls[-1])

    on = size(*make(memory=MemoryConfig(ledger_tokens=0)))
    off = size(*make(memory=None))
    assert on < off / 2     # the fixed instruction and reminder cost a few hundred characters
    wf, script = make(memory=MemoryConfig(ledger_tokens=0))
    wf.send("A", "q")
    first = sum(len(m.content or "") for m in script.calls[-1])
    for i in range(40):
        wf.send("A", f"This is question number {i} with some padding words to make it longer.")
    assert sum(len(m.content or "") for m in script.calls[-1]) < first * 6


def test_hot_nodes_are_capped():
    wf, script = make(memory=MemoryConfig(hot_node_cap=2, pre_retrieval=False))
    for i in range(10):
        wf.send("A", f"q{i}")
    system = script.system()
    assert [f"summary {n}" in system for n in (6, 7, 8, 9)] == [False, False, True, True]   # the cap counts the newest


def test_token_budget_limits_the_memory_section():
    wf, script = make(Script(lambda n, m: "ok " + block(summary="word " * 60 + str(n))),
                      memory=MemoryConfig(token_budget=120, pre_retrieval=False))
    for i in range(6):
        wf.send("A", f"q{i}")
    section = script.system().split("Memory (")[1].split("End every reply")[0]
    assert len(section) / 4 < 160
    assert section.count("- ") <= 2


def test_pinned_values_are_kept_even_over_the_budget(caplog):
    wf, script = make(Script(lambda n, m: "ok " + block(
        state_variables={"big": {"value": "x" * 190, "pinned": True},
                         "other": {"value": "y" * 190, "pinned": True}} if n == 1 else {})),
        memory=MemoryConfig(token_budget=20))
    wf.send("A", "remember these")
    with caplog.at_level(logging.WARNING):
        wf.send("A", "next")
        wf.send("A", "again")
    assert "x" * 190 in script.system() and "y" * 190 in script.system()
    assert sum("over the memory budget" in r.message for r in caplog.records) == 1


# ---------------------------------------------------------------------------
# Not forgetting
# ---------------------------------------------------------------------------

FACT = "The steel duty is fixed at ten percent."


def test_a_pinned_fact_survives_many_turns():
    def reply(n, messages):
        if n == 1:
            return "Noted. " + block(state_variables={"steel_duty": {"value": "10%", "pinned": True}})
        return f"ok {n} " + block(summary=f"filler {n}")
    wf, script = make(Script(reply))
    wf.send("A", FACT)
    for i in range(35):
        wf.send("A", f"filler {i}")
    assert "steel_duty = 10%" in script.system()


def test_an_old_unpinned_fact_is_found_again_by_search():
    wf, script = make(Script(lambda n, m: f"ok {n} " + block(summary=f"filler {n}")),
                      memory=MemoryConfig(min_similarity=None))
    wf.send("A", FACT)
    for i in range(30):
        wf.send("A", f"Please draft section {i} of the document.")
    wf.memory_store.wait_for_embeddings(20)
    wf.send("A", "What is the levy on steel?")        # worded differently from the fact
    system = script.system()
    assert "Possibly relevant earlier notes" in system
    assert FACT in system                               # the user's own words were added
    recent = script.calls[-1][1:]                       # the turns sent verbatim
    assert not any("steel" in (m.content or "") for m in recent[:-1])  # it was not among them


def test_irrelevant_notes_are_not_retrieved_with_a_similarity_floor():
    wf, script = make(Script(lambda n, m: f"ok {n} " + block(summary=f"filler {n}")),
                      memory=MemoryConfig(min_similarity=0.9))
    wf.send("A", FACT)
    for i in range(10):
        wf.send("A", f"Please draft section {i} of the document.")
    wf.memory_store.wait_for_embeddings(20)
    wf.send("A", "Completely unrelated question about gardening")
    assert "Possibly relevant" not in script.system()


def test_remember_pins_a_value_for_every_later_turn():
    wf, script = make()
    wf.send("A", "hello")
    node = wf.remember("A", "budget", 4000)
    assert node.state_variables["budget"]["value"] == 4000
    assert node.state_variables["budget"]["pinned"] is True
    for i in range(15):
        wf.send("A", f"q{i}")
    assert "budget = 4000" in script.system()
    assert wf.get_memory_state("A")["state_variables"]["budget"]["pinned"] is True
    wf.remember("A", "note", "not pinned", pin=False)
    assert wf.get_memory_state("A")["state_variables"]["note"]["pinned"] is False
    with pytest.raises(TypeError):
        wf.remember("A", "bad", object())


def test_a_model_can_remove_a_pinned_value_only_on_purpose():
    def reply(n, m):
        if n == 1:
            return "ok " + block(state_variables={"k": {"value": "v", "pinned": True}})
        if n == 2:
            return "ok " + block(state_variables={"k": None})          # careless
        if n == 3:
            return "ok " + block(state_variables={"k": {"value": None, "pinned": False}})
        return "ok " + block(summary=f"s{n}")
    wf, script = make(Script(reply))
    for i in range(4):
        wf.send("A", f"q{i}")
    assert "k = v" in script.text(2)      # still there after the careless null
    assert "k = v" not in script.system(3)  # gone after the deliberate removal
    assert "k = v" not in script.system(-1)


# ---------------------------------------------------------------------------
# Failures never break a turn
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    "Just text, no block.",
    "Text <motif_state>{broken json</motif_state>",
    "Text <motif_state>{\"topic\": \"cut off",
    "",
])
def test_a_missing_or_broken_block_gives_a_provisional_node(reply):
    wf, script = make(Script(lambda n, m: reply))
    result = wf.send("A", "hi")
    assert "motif_state" not in (result.content or "")
    node = next(iter(wf.memory_store.replay("wf", "A").values()))
    assert node.provisional is True
    assert wf.send("A", "again") is not None    # and the next turn works


def test_a_model_error_records_nothing_and_the_next_turn_works():
    def reply(n, m):
        if n == 2:
            raise RuntimeError("model down")
        return f"ok {n} " + block(summary=f"s{n}")
    wf, script = make(Script(reply))
    wf.send("A", "one")
    with pytest.raises(RuntimeError):
        wf.send("A", "two")
    wf.send("A", "three")
    assert [m.content for m in wf.get_history("A")] == ["one", "ok 1", "three", "ok 3"]
    assert [n.turn_start for n in sorted(wf.memory_store.replay("wf", "A").values(),
                                        key=lambda n: n.turn_start)] == [0, 2]


def test_a_store_that_cannot_start_is_reported_at_the_first_use(monkeypatch):
    def broken():
        raise RuntimeError("no model")
    monkeypatch.setattr(memory, "default_embedder", broken)
    wf, script = make()                         # building the workflow still works
    with pytest.raises(MemoryStoreError, match="Vector search could not start"):
        wf.send("A", "hi")
    wf, script = make(memory=MemoryConfig(require_vectors=False))
    assert wf.send("A", "hi").content == "Answer 1."


def test_a_failing_store_never_fails_a_turn(monkeypatch, caplog):
    wf, script = make()
    wf.send("A", "hi")
    store = wf.memory_store
    monkeypatch.setattr(store, "commit", lambda **kw: (_ for _ in ()).throw(MemoryStoreError("disk full")))
    monkeypatch.setattr(store, "search", lambda *a, **kw: (_ for _ in ()).throw(MemoryStoreError("down")))
    with caplog.at_level(logging.WARNING):
        for i in range(8):
            assert wf.send("A", f"q{i}").content.startswith("Answer")
    assert sum("Could not store the turn" in r.message for r in caplog.records) == 1


# ---------------------------------------------------------------------------
# Conversations, history, sharing
# ---------------------------------------------------------------------------

def test_clear_history_starts_a_new_conversation_without_deleting():
    wf, script = make(memory=MemoryConfig(min_similarity=None))
    wf.send("A", FACT)
    wf.remember("A", "pinned", "yes")
    wf.clear_history("A")
    assert wf.get_history("A") == []
    wf.send("A", "a new beginning")
    system = script.system()
    assert "pinned = yes" not in system and "Recent notes:\n- [t1]" not in system
    assert len(wf.memory_store.replay("wf", "A")) == 3          # old nodes are still stored
    assert [m.content for m in wf.get_history("A")] == ["a new beginning", "Answer 2."]


def test_agents_have_their_own_memory_and_share_one_store():
    wf, script = make(agents=("A", "B"))
    wf.send("A", "for A")
    wf.send("B", "for B")
    wf.send("A", "for A again")
    assert [m.content for m in wf.get_history("B")][0] == "for B"
    assert len(wf.get_history("A")) == 4
    assert wf.agent_states["A"].memory is not wf.agent_states["B"].memory
    assert wf.agent_states["A"].memory._get_store() is wf.agent_states["B"].memory._get_store()
    assert "for B" not in script.text(2)


def test_dump_reports_memory():
    wf, script = make()
    wf.send("A", "hi")
    info = wf.dump()["agents"]["A"]
    assert info["history_length"] == 2 and info["memory"]["turns"] == 1
    assert json.dumps(wf.dump())                                  # still JSON-serialisable


def test_the_workflow_closes_a_store_it_made_but_not_one_it_was_given():
    wf, _ = make()
    wf.send("A", "hi")
    store = wf.memory_store
    wf.close_sync()
    assert store._closed

    shared = MemoryStore()
    wf, _ = make(memory=MemoryConfig(store=shared))
    wf.send("A", "hi")
    assert wf.memory_store is shared
    wf.close_sync()
    assert not shared._closed
    shared.close()


# ---------------------------------------------------------------------------
# send_async, tools, concurrency, speed
# ---------------------------------------------------------------------------

def test_send_async_works_the_same_way():
    wf, script = make()
    reply = asyncio.run(wf.send_async("A", "hello"))
    assert reply.content == "Answer 1."
    assert [m.content for m in wf.get_history("A")] == ["hello", "Answer 1."]


def test_tool_messages_are_stored_with_the_turn():
    class ToolLLM:
        def __init__(self):
            self.calls = 0

        async def chat_async(self, messages, tools=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return ToolCallMessage(role="assistant", content="looking it up", tool_calls=[
                    ToolCallRequest(tool_call_id="t1", tool_name="lookup", arguments={"q": 1})])
            return Message(role="assistant", content="Found it. " + block(summary="used a tool"))

    class W(Workflow):
        def __init__(self):
            super().__init__("wf")
            self.agent = AgentNode(self, "A", role="r", llm=ToolLLM(), toolset=[{"fake": True}])

    wf = W()

    async def schemas():
        return []

    async def invoke(name, arguments):
        return "tool result"

    wf.agent.get_tool_schemas, wf.agent.invoke_tool = schemas, invoke
    reply = asyncio.run(wf.send_async("A", "use the tool"))
    assert reply.content == "Found it."
    stored = [m for m in wf.memory_store.get_messages("wf", "A") if m.role != "tool_request"]
    assert [(m.role, m.content, m.tool_call_id) for m in stored] == [
        ("user", "use the tool", None),
        ("tool_call", "looking it up", None),
        ("tool", "tool result", "t1"),
        ("assistant", stored[3].content, None),
    ]
    assert [m.content for m in wf.get_history("A")] == ["use the tool", "Found it."]


def test_parallel_sends_do_not_corrupt_memory():
    wf, script = make(agents=("A", "B", "C"))
    errors = []

    def run(name):
        try:
            for i in range(15):
                wf.send(name, f"{name} message {i}")
        except Exception as exc:  # pragma: no cover - fails the test below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(n,)) for n in ("A", "A", "B", "C")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(wf.get_history("A")) == 60 and len(wf.get_history("B")) == 30
    turns = [n.turn_start for n in wf.memory_store.replay("wf", "A").values()]
    assert sorted(turns) == list(range(30))           # every turn number used once


def test_building_the_context_is_fast_with_a_long_history(slowdown):
    wf, script = make(memory=MemoryConfig(min_similarity=None))
    for i in range(150):
        wf.send("A", f"message number {i} about shipping schedules")
    wf.memory_store.wait_for_embeddings(30)
    memory_ = wf.agent_states["A"].memory
    samples = []
    for i in range(30):
        start = time.perf_counter()
        memory_.prepare(f"what about schedule {i}", "base prompt")
        samples.append(time.perf_counter() - start)
    assert sorted(samples)[len(samples) // 2] < 0.05 * slowdown   # median, with search, in seconds


# ---------------------------------------------------------------------------
# The reminder at the end of the context
# ---------------------------------------------------------------------------

def test_the_reminder_is_part_of_the_call_but_never_stored_or_shown():
    from motif_ai import StateProtocolConfig
    from motif_ai.core.state_protocol import state_reminder
    reminder = state_reminder(StateProtocolConfig())
    assert "motif_recall" in reminder and "motif_state" in reminder
    wf, script = make()
    for i in range(3):
        wf.send("A", f"question {i}")
    last = script.calls[-1]
    assert last[-1].role == "user" and last[-1].content == f"question 2\n\n{reminder}"
    assert all(reminder not in (m.content or "") for m in last[1:-1])    # not in the old turns
    assert [m.content for m in wf.get_history("A")][-2:] == ["question 2", "Answer 3."]
    stored = [m.content for m in wf.memory_store.get_messages("wf", "A") if m.role == "user"]
    assert stored == ["question 0", "question 1", "question 2"]


def test_the_reminder_can_be_a_system_message_or_switched_off():
    from motif_ai import StateProtocolConfig
    wf, script = make(memory=MemoryConfig(protocol=StateProtocolConfig(reminder_as="system")))
    wf.send("A", "hello")
    last = script.calls[-1]
    assert [m.role for m in last] == ["system", "user", "system"] and last[1].content == "hello"
    wf, script = make(memory=MemoryConfig(protocol=StateProtocolConfig(reminder=None)))
    wf.send("A", "hello")
    assert script.calls[-1][-1].content == "hello"


# ---------------------------------------------------------------------------
# Pinned values are not turns: they must not push the notes of real turns out
# ---------------------------------------------------------------------------

def _pins_between_two_turns(name, config, restart=False, maintain=False):
    prompts = []

    def reply(prompt, context=None, **kw):
        prompts.append("\n".join(m.content for m in context))
        n = len(prompts)
        fields = {"topic": "talks", "summary": f"summary {n}"} if n == 1 else {"topic": "talks"}
        return f'ok <motif_state>{json.dumps(fields)}</motif_state>'

    def open_():
        wf = Workflow(name, memory=config)
        AgentNode(wf, "A", role="r", llm=CustomLLM(reply))
        return wf

    wf = open_()
    wf.send("A", "hello")
    for i in range(8):                                  # more than the hot set holds
        wf.remember("A", f"k{i}", i)
    if maintain:
        wf.run_maintenance()
    if restart:
        wf.close_sync()
        wf = open_()
    wf.send("A", "next")                                # a block without a summary
    wf.send("A", "last")
    wf.close_sync()
    return prompts


@pytest.mark.parametrize("restart,maintain", [(False, False), (False, True), (True, False), (True, True)])
def test_pinned_values_do_not_push_out_the_notes_of_turns(tmp_path, monkeypatch, restart, maintain):
    monkeypatch.setenv("MOTIF_AI_DATA_DIR", str(tmp_path))
    prompts = _pins_between_two_turns("pins", MemoryConfig(), restart, maintain)
    for prompt in prompts[1:]:                          # the turn after, and the one that inherits
        notes = prompt[prompt.index("Recent notes:"):]
        assert "summary 1" in notes and "Remembered" not in prompt
        assert all(f"k{i} = {i}" in prompt for i in range(8))


@pytest.mark.parametrize("turn_first", [False, True])
def test_a_reference_to_an_agent_includes_what_was_just_remembered_for_it(turn_first):
    prompts = []

    def reply(prompt, context=None, **kw):
        prompts.append("\n".join(m.content for m in context))
        return 'ok <motif_state>{"summary": "A looked at the budget"}</motif_state>'

    wf = Workflow("shared", memory=MemoryConfig(durable=False))
    AgentNode(wf, "A", role="r", llm=CustomLLM(reply))
    AgentNode(wf, "B", role="r", llm=CustomLLM(reply))
    if turn_first:
        wf.send("A", "look at it")
    wf.remember("A", "budget", 4000)
    wf.remember("A", "owner", "dana")
    wf.send("B", "what did A find?", refs=["A"])
    assert "budget=4000" in prompts[-1] and "owner=" in prompts[-1]
    assert ("A looked at the budget" in prompts[-1]) is turn_first
    wf.close_sync()
