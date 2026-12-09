"""A retrieved statement is quoted where it matched, not where it starts."""
import pytest

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow
from motif_ai.core.agent_memory import _excerpt

FILLER = "The committee reviewed the quarterly tariff schedule and noted adjustments. " * 120
LONG = FILLER[:5000] + " The vault code is QZ-7781. " + FILLER[5000:]


def test_the_window_holds_the_words_of_the_question():
    shown = _excerpt(LONG, "What is the vault code?", 160)
    assert "QZ-7781" in shown and len(shown) <= 162
    assert shown.startswith("…") and shown.endswith("…")


def test_the_window_with_most_of_the_words_wins():
    text = "vault " + "x " * 400 + "the vault code is 9 " + "y " * 400
    assert "code is 9" in _excerpt(text, "vault code", 100)


@pytest.mark.parametrize("text, query", [
    ("short statement", "anything"),
    (LONG, "zzzz qqqq"),            # nothing matches: the start, as before
    (LONG, ""),
])
def test_without_a_match_or_when_short_it_is_the_start(text, query):
    shown = _excerpt(text, query, 160)
    assert text.startswith(shown.rstrip("…")) and len(shown) <= 160


def build(**config):
    seen = []

    def model(prompt, context=None, **kwargs):
        seen.append("\n".join(m.content or "" for m in context))
        return "ok"

    wf = Workflow("excerpt-wf", memory=MemoryConfig(
        durable=False, require_vectors=False, min_similarity=None, raw_turns=1,
        maintenance=MaintenanceConfig(enabled=False), **config))
    AgentNode(wf, "A", role="r", llm=CustomLLM(model))
    return wf, seen


def ask_later(wf):
    wf.send("A", LONG)
    for i in range(4):
        wf.send("A", f"unrelated chatter number {i} about the weather")
    wf.memory_store.flush()
    wf.send("A", "What is the vault code?")


def test_a_fact_in_the_middle_of_a_long_statement_reaches_the_prompt():
    wf, seen = build()
    ask_later(wf)
    assert "QZ-7781" in seen[-1]


def test_the_quote_length_is_a_setting():
    wf, seen = build(excerpt_chars=20)
    ask_later(wf)
    assert "QZ-7781" not in seen[-1] or "the vault code is QZ-7781" not in seen[-1]
    with pytest.raises(ValueError):
        MemoryConfig(excerpt_chars=0)


def test_quoting_is_fast_even_for_a_long_question_and_a_long_statement():
    import time
    offer = ("Canada proposes a phased reduction of tariffs on dairy and lumber with a quota, "
             "subject to review of the rules of origin for automotive parts and steel. ") * 400
    start = time.perf_counter()
    for _ in range(10):
        _excerpt(offer, offer[-3000:], 160)
    assert (time.perf_counter() - start) / 10 < 0.025
