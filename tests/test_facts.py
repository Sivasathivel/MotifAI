"""pin_facts: figures and identifiers become pinned variables, whoever said them."""
import re

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow, pin_facts


def build():
    wf = Workflow("facts-wf", memory=MemoryConfig(
        durable=False, maintenance=MaintenanceConfig(enabled=False)))
    AgentNode(wf, "A", role="r", llm=CustomLLM(lambda *a, **k: "ok"))
    return wf


def pinned(wf):
    return {k: v["value"] for k, v in wf.get_memory_state("A")["state_variables"].items()}


def test_figures_and_identifiers_are_pinned_with_the_words_before_them():
    wf = build()
    pin_facts(wf, "A", "told", "Your walk-away reference is QZ-4417 and the quota is 3.2%.", "round 1")
    facts = pinned(wf)
    assert facts["told: QZ-4417"] == "round 1: Your walk-away reference is QZ-4417"
    assert any(key == "told: 3.2%" for key in facts)


def test_a_fact_already_pinned_is_not_pinned_again():
    wf = build()
    pin_facts(wf, "A", "said", "Tracking number: 574839", "round 1")
    pin_facts(wf, "A", "said", "Tracking number: 574839", "round 2")
    assert pinned(wf)["said: 574839"].startswith("round 1")


def test_a_name_in_brackets_says_whose_section_follows():
    wf = build()
    pin_facts(wf, "A", "told", "[Canada]\nOffer 7%\n[Mexico]\nOffer 9%", "r1")
    assert {"told about Canada: 7%", "told about Mexico: 9%"} <= set(pinned(wf))


def test_what_counts_as_a_fact_can_be_changed():
    wf = build()
    pin_facts(wf, "A", "told", "Contact Alice about the deal, ref 123", "r1",
              pattern=re.compile(r"\b[A-Z][a-z]+\b"))
    assert "told: Contact" in pinned(wf) or "told: Alice" in pinned(wf)
    assert "told: 123" not in pinned(wf)


def test_a_key_longer_than_the_limit_is_cut():
    wf = build()
    pin_facts(wf, "A", "told", "x" * 100 + "9", "r1")
    assert all(len(k) <= 64 for k in pinned(wf))
