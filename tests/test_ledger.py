"""The ledger: everything the user said, in the prompt, so recall does not rest on a search."""

import json
import logging

import pytest

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow


class Model:
    def __init__(self):
        self.systems = []

    def llm(self):
        def generate(prompt, context=None, **kwargs):
            self.systems.append(context[0].content)
            n = len(self.systems)
            state = {"topic": f"t{n}", "summary": f"summary {n}"}
            return f"Answer {n}. <motif_state>{json.dumps(state)}</motif_state>"
        return CustomLLM(generate)


def build(name="ledger-wf", durable=False, **config):
    model = Model()
    config.setdefault("min_similarity", None)
    config.setdefault("maintenance", MaintenanceConfig(enabled=False))

    class W(Workflow):
        def __init__(self):
            super().__init__(name, memory=MemoryConfig(durable=durable, **config))
            self.a = AgentNode(self, "A", role="r", llm=model.llm())

    return W(), model


def test_a_fact_is_in_the_prompt_even_when_nothing_is_retrieved():
    wf, model = build(retrieval_limit=0, pre_retrieval=False)
    wf.send("A", "Priya approves all purchases above 500 euros.")
    for i in range(30):
        wf.send("A", f"Give me a one-sentence tip about topic {i}.")
    wf.send("A", "Who has to sign off on big orders?")
    system = model.systems[-1]
    assert "Priya approves all purchases above 500 euros." in system
    assert "Who has to sign off on big orders?" not in system      # the current input is not in it


def test_statements_are_oldest_first_and_word_for_word():
    wf, model = build()
    for text in ("first thing", "second thing", "third thing"):
        wf.send("A", text)
    wf.send("A", "fourth")
    system = model.systems[-1]
    assert system.index("- first thing") < system.index("- second thing") < system.index("- third thing")


def test_the_ledger_can_be_switched_off():
    wf, model = build(ledger_tokens=0)
    wf.send("A", "remember the vault code 4711")
    wf.send("A", "and again")
    assert "Everything the user said" not in model.systems[-1]


def test_over_the_limit_the_newest_statements_stay_and_it_says_so_once(caplog):
    wf, model = build(ledger_tokens=100)
    with caplog.at_level(logging.WARNING, logger="motif_ai.core.agent_memory"):
        for i in range(60):
            wf.send("A", f"statement number {i} with a few extra words")
    system = model.systems[-1]
    assert "statement number 58 " in system and "statement number 0 " not in system
    assert wf.agent_states["A"].memory.ledger_complete is False
    assert sum("ledger" in r.message for r in caplog.records) == 1


def test_a_statement_over_the_cap_is_cut_in_the_ledger_and_says_so(caplog):
    wf, model = build()
    with caplog.at_level(logging.WARNING, logger="motif_ai.core.agent_memory"):
        wf.send("A", "x" * 5000)
        wf.send("A", "next")
    line = [l for l in model.systems[-1].splitlines() if l.startswith("- xxx")][0]
    assert len(line) <= 2002 and line.endswith("…")
    assert wf.agent_states["A"].memory.ledger_complete is False
    assert any("cut" in r.message for r in caplog.records)


def test_a_long_but_allowed_statement_is_whole_and_the_ledger_stays_complete():
    wf, model = build()
    wf.send("A", "y" * 1500)
    wf.send("A", "next")
    assert "y" * 1500 in model.systems[-1]
    assert wf.agent_states["A"].memory.ledger_complete is True


def test_a_new_conversation_starts_a_new_ledger():
    wf, model = build()
    wf.send("A", "old secret one")
    wf.clear_history("A")
    wf.send("A", "fresh start")
    wf.send("A", "and more")
    assert "old secret one" not in model.systems[-1]
    assert "fresh start" in model.systems[-1]


def test_after_a_restart_the_ledger_holds_what_was_said_before():
    wf, _ = build(name="ledger-resume", durable=True)
    for text in ("the vault code is 4711", "Priya approves purchases over 500"):
        wf.send("A", text)
    wf.close_sync()
    wf2, model2 = build(name="ledger-resume", durable=True)
    wf2.send("A", "what was the code?")
    system = model2.systems[-1]
    assert "the vault code is 4711" in system and "Priya approves purchases over 500" in system
    wf2.close_sync()


@pytest.mark.parametrize("agent_limit, config_limit, kept", [
    (None, 2000, False), (5000, 2000, True), (None, 5000, True), (100, 5000, False)])
def test_the_statement_limit_can_be_set_for_all_agents_or_for_one(agent_limit, config_limit, kept):
    seen = []

    def model(prompt, context=None, **kwargs):
        seen.append(context[0].content)
        return "ok"

    wf = Workflow("limit-wf", memory=MemoryConfig(
        durable=False, ledger_statement_chars=config_limit, raw_turns=0, pre_retrieval=False))
    AgentNode(wf, "A", role="r", llm=CustomLLM(model), ledger_statement_chars=agent_limit)
    wf.send("A", "x " * 1500 + "the code is QZ-1")
    wf.send("A", "next")
    assert ("QZ-1" in seen[-1].split("<motif_state>")[0]) is kept


def test_a_statement_limit_below_one_is_refused():
    with pytest.raises(ValueError):
        MemoryConfig(ledger_statement_chars=0)
    with pytest.raises(ValueError):
        AgentNode(None, "A", role="r", ledger_statement_chars=0)
