"""The SDK says what it shortened or ignored, instead of losing it quietly."""
import logging

import pytest

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow
from motif_ai.core.exceptions import WorkflowError

BLOCK = '\n<motif_state>{"summary": "s", "variables": {"k": "v"}}</motif_state>'


def build(reply="ok", **config):
    prompts = []

    def model(prompt, context=None, **kwargs):
        prompts.append(context[0].content)
        return reply

    config.setdefault("durable", False)
    config.setdefault("maintenance", MaintenanceConfig(enabled=False))
    wf = Workflow("health-wf", memory=MemoryConfig(**config))
    AgentNode(wf, "A", role="r", llm=CustomLLM(model))
    return wf, prompts


def test_a_pinned_value_cut_to_fit_is_counted_and_warned_about(caplog):
    wf, prompts = build()
    wf.remember("A", "contract", "x" * 2000)
    with caplog.at_level(logging.WARNING):
        wf.send("A", "q")
    assert wf.memory_health("A")["pinned_values_cut"] == 1
    assert "contract" in caplog.text and "pinned_value_chars" in caplog.text
    assert "x" * 2000 not in prompts[0]


def test_the_limit_of_a_pinned_value_can_be_raised():
    wf, prompts = build(pinned_value_chars=5000)
    wf.remember("A", "contract", "x" * 2000)
    wf.send("A", "q")
    assert wf.memory_health("A")["pinned_values_cut"] == 0
    assert "x" * 2000 in prompts[0]


def test_pinned_values_over_the_budget_are_reported():
    wf, _ = build(token_budget=50)
    for i in range(10):
        wf.remember("A", f"fact{i}", "a long value " * 5)
    wf.send("A", "q")
    health = wf.memory_health("A")
    assert health["pinned_over_budget"] and health["pinned_tokens"] > health["token_budget"] == 50


def test_statements_the_ledger_cut_or_dropped_are_counted():
    wf, _ = build(ledger_tokens=100, ledger_statement_chars=40)
    wf.send("A", "y" * 300)
    for i in range(30):
        wf.send("A", f"statement number {i} with some words")
    health = wf.memory_health("A")
    assert health["ledger_complete"] is False
    assert health["ledger_statements_dropped"] > 0
    wf2, _ = build(ledger_statement_chars=40)
    wf2.send("A", "y" * 300)
    wf2.send("A", "next")
    assert wf2.memory_health("A")["ledger_statements_cut"] == 1


def test_state_blocks_that_were_unusable_are_counted_with_the_reason():
    wf, _ = build(reply="fine" + BLOCK)
    wf.send("A", "q")
    health = wf.memory_health("A")
    assert (health["turns"], health["blocks_usable"], health["blocks_unusable"]) == (1, 1, 0)
    wf, _ = build(reply="no block here")
    wf.send("A", "q")
    health = wf.memory_health("A")
    assert (health["blocks_usable"], health["blocks_unusable"]) == (0, 1)
    wf, _ = build(reply='fine <motif_state>{"summary": "' + "w" * 3000 + '"}</motif_state>')
    wf.send("A", "q")
    health = wf.memory_health("A")
    assert health["blocks_unusable"] == 1 and "longer" in " ".join(health["last_problems"])


def test_all_agents_and_the_off_switch():
    wf, _ = build()
    assert set(wf.memory_health()) == {"A"}
    off = Workflow("off", memory=None)
    AgentNode(off, "A", role="r", llm=CustomLLM(lambda *a, **k: "x"))
    with pytest.raises(WorkflowError):
        off.memory_health("A")
