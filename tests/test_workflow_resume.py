"""A workflow carries on after a stop or a crash (phase 6a, step 3): durable memory, resume."""

import json
import os
import signal
import subprocess
import sys
import textwrap

import pytest

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, MemoryStore, Workflow
from motif_ai.core.exceptions import MemoryStoreError


class Model:
    """Answers with a state block that names the turn, and keeps what it was shown."""

    def __init__(self):
        self.calls = []

    def llm(self):
        def generate(prompt, context=None, **kwargs):
            self.calls.append((prompt, [m.content for m in context]))
            n = len(self.calls)
            state = {"topic": f"topic {n}", "summary": f"summary of turn {n}",
                     "state": {"count": n}}
            return f"Answer {n}. <motif_state>{json.dumps(state)}</motif_state>"
        return CustomLLM(generate)


def build(name="resume-wf", model=None, **config):
    model = model or Model()
    config.setdefault("require_vectors", False)
    config.setdefault("maintenance", MaintenanceConfig(enabled=False))

    class W(Workflow):
        def __init__(self):
            super().__init__(name, memory=MemoryConfig(**config))
            self.agent = AgentNode(self, "A", role="r", llm=model.llm())
            self.other = AgentNode(self, "B", role="r", llm=model.llm())

    return W(), model


def test_a_restarted_workflow_carries_on_where_it_left_off():
    wf, _ = build()
    for i in range(4):
        wf.send("A", f"question {i}")
    conversation = wf.agent_states["A"].memory.conversation_id
    wf.close_sync()

    wf, model = build()
    wf.send("A", "question 4")
    memory = wf.agent_states["A"].memory
    assert memory.conversation_id == conversation
    assert memory.turn == 5
    assert [m.content for m in wf.get_history("A") if m.role == "user"] == [
        f"question {i}" for i in range(5)]
    prompt, context = model.calls[0]
    assert "summary of turn 4" in prompt                       # the notes came back
    raw = " ".join(context[1:])                                 # context[0] is the system message
    assert "question 2" in raw and "question 3" in raw         # the last two turns too
    assert "question 1" not in raw
    wf.close_sync()


def test_variables_and_pinned_values_come_back():
    wf, _ = build()
    wf.send("A", "hello")
    wf.remember("A", "budget", 500)
    wf.close_sync()
    wf, model = build()
    wf.send("A", "what is the budget")
    assert "budget" in model.calls[0][0] and "500" in model.calls[0][0]
    assert wf.get_memory_state("A")["state_variables"]["budget"]["value"] == 500
    wf.close_sync()


def test_each_agent_resumes_its_own_conversation():
    wf, _ = build()
    wf.send("A", "to a")
    wf.send("B", "to b")
    wf.send("B", "to b again")
    wf.close_sync()
    wf, _ = build()
    assert [m.content for m in wf.get_history("A") if m.role == "user"] == ["to a"]
    assert [m.content for m in wf.get_history("B") if m.role == "user"] == ["to b", "to b again"]
    wf.send("B", "third")
    assert wf.agent_states["B"].memory.turn == 3 and wf.agent_states["A"].memory.turn == 1
    wf.close_sync()


def test_clear_history_is_not_undone_by_a_restart():
    wf, _ = build()
    wf.send("A", "old talk")
    wf.clear_history("A")
    fresh = wf.agent_states["A"].memory.conversation_id
    wf.close_sync()
    wf, model = build()
    wf.send("A", "new talk")
    assert wf.agent_states["A"].memory.conversation_id == fresh
    assert [m.content for m in wf.get_history("A") if m.role == "user"] == ["new talk"]
    assert "old talk" not in " ".join(model.calls[0][1][1:])    # not among the turns sent
    wf.close_sync()


def test_clear_history_before_anything_else_in_a_new_process_sticks():
    wf, _ = build()
    wf.send("A", "old talk")
    wf.close_sync()
    wf, _ = build()
    wf.clear_history("A")                       # the first thing this process does
    fresh = wf.agent_states["A"].memory.conversation_id
    wf.close_sync()
    wf, _ = build()
    wf.send("A", "x")
    assert wf.agent_states["A"].memory.conversation_id == fresh
    wf.close_sync()


def test_a_workflow_with_another_name_starts_empty():
    wf, _ = build("one")
    wf.send("A", "hello")
    wf.close_sync()
    wf, _ = build("two")
    assert wf.get_history("A") == []
    wf.close_sync()


def test_the_same_name_can_be_open_twice_with_conversations_apart():
    wf, _ = build()
    wf.send("A", "hello")
    other, _ = build()                           # MEMCHG-2: a second instance of the name
    assert other.workflow_id == f"{wf.workflow_id}/1"
    assert other.get_history("A") == []          # its own conversation
    other.send("A", "hi there")
    assert [m.content for m in wf.get_history("A") if m.role == "user"] == ["hello"]
    assert other.memory_store is wf.memory_store            # one store
    wf.close_sync()
    other.send("A", "still open")                # the store stays open for the other one
    other.close_sync()
    again, _ = build()                           # free once all are closed; instance 0 again
    assert again.workflow_id == again.name
    again.close_sync()


def test_durable_false_keeps_memory_only_in_the_process(tmp_path):
    wf, _ = build(durable=False)
    wf.send("A", "hello")
    wf.close_sync()
    assert not os.path.exists(tmp_path / "motif-data")
    wf, _ = build(durable=False)
    assert wf.get_history("A") == []
    wf.close_sync()


def test_a_store_you_pass_is_not_resumed_unless_asked(tmp_path):
    db = str(tmp_path / "mine.db")
    with MemoryStore(db, require_vectors=False) as store:
        wf, _ = build(store=store)
        wf.send("A", "hello")
        wf.close_sync()
    with MemoryStore(db, require_vectors=False) as store:
        wf, _ = build(store=store)
        assert wf.get_history("A") == []
        wf.close_sync()
    with MemoryStore(db, require_vectors=False) as store:
        wf, _ = build(store=store, resume=True)
        assert [m.content for m in wf.get_history("A") if m.role == "user"] == ["hello"]
        wf.close_sync()


def test_the_memory_file_is_in_a_folder_only_the_owner_can_use(tmp_path):
    wf, _ = build()
    wf.send("A", "hello")
    folder = tmp_path / "motif-data" / "memory"
    assert folder.is_dir()
    if sys.platform != "win32":
        assert oct(folder.stat().st_mode & 0o777) == "0o700"
    assert any(p.name.startswith("resume-wf-") and p.name.endswith(".db") for p in folder.iterdir())
    wf.close_sync()


def test_a_turn_counter_survives_many_restarts():
    for i in range(5):
        wf, _ = build()
        wf.send("A", f"q{i}")
        assert wf.agent_states["A"].memory.turn == i + 1
        wf.close_sync()


# ---------------------------------------------------------------------------
# A real crash
# ---------------------------------------------------------------------------

CHILD = textwrap.dedent("""
    import json, os, signal, sys, threading
    from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, SQLiteBackend, Workflow

    count = [0]

    def generate(prompt, context=None, **kwargs):
        count[0] += 1
        n = count[0]
        state = {"topic": f"topic {n}", "summary": f"summary of turn {n}", "state": {"count": n}}
        return f"Answer {n}. <motif_state>{json.dumps(state)}</motif_state>"

    class W(Workflow):
        def __init__(self):
            super().__init__("crash-wf", memory=MemoryConfig(
                require_vectors=False, maintenance=MaintenanceConfig(enabled=False)))
            self.agent = AgentNode(self, "A", role="r", llm=CustomLLM(generate))

    wf = W()
    wf.send("A", "turn 0")                          # creates the store
    gate = threading.Event()
    SQLiteBackend.write = lambda self, nodes, messages: gate.wait()   # nothing reaches the database
    for i in range(1, 6):
        wf.send("A", f"turn {i}")
    wf.agent_states["A"].memory.wait_pending()
    print("sent", flush=True)
    os.kill(os.getpid(), signal.SIGKILL)
""")


@pytest.mark.skipif(sys.platform == "win32", reason="uses SIGKILL")
def test_a_killed_workflow_carries_on_in_a_new_process(tmp_path):
    child = subprocess.run(
        [sys.executable, "-I", "-c", CHILD], capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path),
             "MOTIF_AI_DATA_DIR": str(tmp_path / "motif-data")})
    assert child.returncode == -signal.SIGKILL, child.stderr
    assert "sent" in child.stdout

    wf, model = build("crash-wf")
    wf.send("A", "turn 6")
    memory = wf.agent_states["A"].memory
    assert memory.turn == 7
    users = [m.content for m in wf.get_history("A") if m.role == "user"]
    assert users == [f"turn {i}" for i in range(7)]            # nothing the caller saw is lost
    prompt, context = model.calls[0]
    assert "summary of turn 6" in prompt or "summary of turn 5" in prompt
    raw = " ".join(context[1:])
    assert "turn 4" in raw and "turn 5" in raw and "turn 3" not in raw
    wf.close_sync()
