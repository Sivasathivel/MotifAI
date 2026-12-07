"""A turn the process stopped in the middle of is finished, not lost or doubled (phase 6a, 3b)."""

import json
import os
import signal
import subprocess
import sys
import textwrap

import pytest

from motif_ai import (
    AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, PoisonTurnError, Workflow,
)

CHILD = textwrap.dedent("""
    import json, os, signal, sys
    from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow

    user_input, crash = sys.argv[1], sys.argv[2] == "crash"

    def generate(prompt, context=None, **kwargs):
        if crash:
            os.kill(os.getpid(), signal.SIGKILL)        # the process dies in the model call
        state = {"topic": "t", "summary": "s"}
        return "Answer. <motif_state>" + json.dumps(state) + "</motif_state>"

    class W(Workflow):
        def __init__(self):
            super().__init__("int-wf", memory=MemoryConfig(
                require_vectors=False, maintenance=MaintenanceConfig(enabled=False)))
            self.agent = AgentNode(self, "A", role="r", llm=CustomLLM(generate))

    wf = W()
    wf.send("A", user_input)
    wf.close_sync()
    print("ok", flush=True)
""")


def run_child(tmp_path, user_input, crash):
    return subprocess.run(
        [sys.executable, "-I", "-c", CHILD, user_input, "crash" if crash else "fine"],
        capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path),
             "MOTIF_AI_DATA_DIR": str(tmp_path / "motif-data")})


class Model:
    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    def llm(self):
        def generate(prompt, context=None, **kwargs):
            self.calls.append([m.content for m in context])
            if self.fail is not None and len(self.calls) == self.fail:
                raise ValueError("the model broke")
            return "Answer. <motif_state>" + json.dumps({"topic": "t", "summary": "s"}) + "</motif_state>"
        return CustomLLM(generate)


def build(model=None, **config):
    model = model or Model()
    config.setdefault("require_vectors", False)
    config.setdefault("maintenance", MaintenanceConfig(enabled=False))

    class W(Workflow):
        def __init__(self):
            super().__init__("int-wf", memory=MemoryConfig(**config))
            self.agent = AgentNode(self, "A", role="r", llm=model.llm())

    return W(), model


def users(wf):
    return [m.content for m in wf.get_history("A") if m.role == "user"]


def stored(wf, turn=None):
    wf.agent_states["A"].memory.wait_pending()
    memory = wf.agent_states["A"].memory
    records = wf.memory_store.get_messages("int-wf", "A", conversation_id=memory.conversation_id)
    return [(m.turn, m.role) for m in records if turn is None or m.turn == turn]


# ---------------------------------------------------------------------------
# A call that fails in the running process
# ---------------------------------------------------------------------------

def test_the_input_is_stored_before_the_model_is_called():
    seen = {}

    class Spy(Model):
        def llm(self):
            def generate(prompt, context=None, **kwargs):
                seen["stored"] = stored(wf, 0)
                return "Answer. <motif_state>{}</motif_state>"
            return CustomLLM(generate)

    wf, _ = build(Spy())
    wf.send("A", "hello")                      # the model checks the store while it is called
    assert seen["stored"] == [(0, "user")]
    wf.close_sync()


def test_a_failed_call_is_marked_and_does_not_show_in_the_history():
    wf, model = build(Model(fail=2))
    wf.send("A", "one")
    with pytest.raises(ValueError):
        wf.send("A", "two")
    assert users(wf) == ["one"]
    assert (1, "turn_failed") in stored(wf)
    wf.send("A", "three")
    assert users(wf) == ["one", "three"]
    assert wf.agent_states["A"].memory.turn == 3
    wf.close_sync()


def test_a_failed_turn_is_not_taken_for_an_interrupted_one_after_a_restart():
    wf, _ = build(Model(fail=2))
    wf.send("A", "one")
    with pytest.raises(ValueError):
        wf.send("A", "two")
    wf.close_sync()
    wf, model = build()
    wf.send("A", "two")                         # the same input, but the turn had failed
    assert users(wf) == ["one", "two"]
    assert wf.agent_states["A"].memory.turn == 3             # a new turn, nothing recovered
    assert [r for r in stored(wf) if r[1] == "turn_attempt"] == []
    wf.close_sync()


# ---------------------------------------------------------------------------
# A real stop in the middle of a call
# ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform == "win32", reason="uses SIGKILL")
class TestKilledInTheModelCall:
    def killed(self, tmp_path, user_input="the question"):
        assert run_child(tmp_path, "first", crash=False).returncode == 0
        child = run_child(tmp_path, user_input, crash=True)
        assert child.returncode == -signal.SIGKILL, child.stderr

    def test_the_same_input_finishes_the_turn_once(self, tmp_path):
        self.killed(tmp_path)
        wf, model = build()
        assert users(wf) == ["first"]                        # the open turn is not shown
        wf.send("A", "the question")
        assert users(wf) == ["first", "the question"]
        assert wf.agent_states["A"].memory.turn == 2         # the same turn, not a third
        roles = stored(wf, 1)
        assert roles.count((1, "user")) == 1 and (1, "turn_attempt") in roles
        assert (1, "assistant") in roles
        assert len(model.calls) == 1
        wf.close_sync()

    def test_other_input_sets_the_open_turn_aside(self, tmp_path):
        self.killed(tmp_path)
        wf, model = build()
        wf.send("A", "something else")
        assert users(wf) == ["first", "something else"]
        assert wf.agent_states["A"].memory.turn == 3
        assert (1, "turn_failed") in stored(wf)
        wf.close_sync()

    def test_the_open_turn_stays_open_until_something_is_sent(self, tmp_path):
        self.killed(tmp_path)
        for _ in range(3):                                   # restarts that send nothing
            wf, model = build()
            assert users(wf) == ["first"] and model.calls == []
            wf.close_sync()
        wf, model = build()
        wf.send("A", "the question")
        assert users(wf) == ["first", "the question"]
        wf.close_sync()

    def test_an_input_that_keeps_killing_the_process_is_given_up(self, tmp_path):
        self.killed(tmp_path)                                # attempt 1 (the original call)
        child = run_child(tmp_path, "the question", crash=True)     # attempt 2, after restart
        assert child.returncode == -signal.SIGKILL
        wf, model = build()                                  # max_attempts is 2: give up
        assert users(wf) == ["first"] and (1, "turn_failed") in stored(wf)
        with pytest.raises(PoisonTurnError):
            wf.send("A", "the question")                     # once, so a restart loop ends
        assert model.calls == []
        wf.send("A", "the question")                         # then it may be tried again
        assert users(wf) == ["first", "the question"]
        wf.close_sync()

    def test_more_attempts_when_asked(self, tmp_path):
        self.killed(tmp_path)
        assert run_child(tmp_path, "the question", crash=True).returncode == -signal.SIGKILL
        wf, model = build(max_attempts=3)
        wf.send("A", "the question")                         # the third attempt is allowed
        assert users(wf) == ["first", "the question"]
        wf.close_sync()


def test_max_attempts_must_be_positive():
    with pytest.raises(ValueError):
        MemoryConfig(max_attempts=0)
