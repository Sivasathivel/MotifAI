"""retrieval_mode="lagged": the search runs beside the model call and feeds the next call."""
import threading
import time

import pytest

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow


def build(mode):
    seen = []

    def model(prompt, context=None, **kwargs):
        seen.append("\n".join(m.content or "" for m in context))
        return "ok"

    wf = Workflow("lag-wf-" + mode, memory=MemoryConfig(
        durable=False, require_vectors=False, min_similarity=None, raw_turns=1,
        retrieval_mode=mode, ledger_tokens=0, maintenance=MaintenanceConfig(enabled=False)))
    AgentNode(wf, "A", role="r", llm=CustomLLM(model))
    return wf, seen


def plant(wf):
    wf.send("A", "The vault code is QZ-7781.")
    for i in range(4):
        wf.send("A", f"unrelated chatter number {i} about the weather")
    wf.memory_store.flush()
    # Planting leaves a lagged search behind (it belongs to the last chatter turn).  With vector
    # search the nearest notes come back whatever the query, so on a machine where it finishes
    # first it would hand the code to the very next call.  Drop it: the tests below start clean.
    memory = wf.agent_states["A"].memory
    with memory._lock:
        leftover, memory._lagged = memory._lagged, None
    if leftover is not None:
        leftover.result(10)


def test_the_mode_is_validated():
    with pytest.raises(ValueError):
        MemoryConfig(retrieval_mode="later")


def test_sync_finds_it_in_the_same_call():
    wf, seen = build("sync")
    plant(wf)
    wf.send("A", "What is the vault code?")
    assert "QZ-7781" in seen[-1]


def test_lagged_does_not_wait_and_hands_the_result_to_the_next_call():
    wf, seen = build("lagged")
    plant(wf)
    wf.send("A", "What is the vault code?")
    assert "QZ-7781" not in seen[-1]           # this call did not wait for the search
    time.sleep(0.5)                             # the background search finishes
    wf.send("A", "And what did I just ask about?")
    assert "QZ-7781" in seen[-1]


def test_lagged_send_is_not_held_up_by_a_slow_search(monkeypatch):
    wf, seen = build("lagged")
    plant(wf)
    from motif_ai.core import agent_memory
    gate = threading.Event()
    real = agent_memory.AgentMemory._retrieve

    def slow(self, *a, **k):
        gate.wait(5)
        return real(self, *a, **k)

    monkeypatch.setattr(agent_memory.AgentMemory, "_retrieve", slow)
    start = time.perf_counter()
    wf.send("A", "What is the vault code?")
    assert time.perf_counter() - start < 1.0
    gate.set()


def test_nothing_breaks_when_the_search_fails(monkeypatch):
    wf, seen = build("lagged")
    plant(wf)
    from motif_ai.core import agent_memory
    monkeypatch.setattr(agent_memory.AgentMemory, "_retrieve",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    wf.send("A", "What is the vault code?")
    time.sleep(0.2)
    assert wf.send("A", "still fine?").content == "ok"
