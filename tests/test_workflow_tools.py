"""Tool calls are stored as they happen; an effect never runs twice (phase 6a, step 3c)."""

import asyncio
import os
import signal
import subprocess
import sys
import textwrap

import pytest

from motif_ai import AgentNode, MaintenanceConfig, MemoryConfig, ToolOutcomeUnknownError, Workflow

# The same code runs in the process that is killed and in the one that carries on.
COMMON = textwrap.dedent('''
    import asyncio, json, os, signal, sys
    from motif_ai import AgentNode, MaintenanceConfig, MemoryConfig, Workflow
    from motif_ai.core.llm import Message, ToolCallMessage, ToolCallRequest

    def log(kind, args):
        with open(os.environ["EFFECTS_LOG"], "a") as f:
            f.write(kind + " " + json.dumps(args, sort_keys=True) + "\\n")

    class ToolLLM:
        def __init__(self, crash_after_tools):
            self.n, self.crash = 0, crash_after_tools

        async def chat_async(self, messages, tools=None, **kwargs):
            self.n += 1
            if self.n == 1:
                return ToolCallMessage(role="assistant", content="working", tool_calls=[
                    ToolCallRequest(tool_call_id="c1", tool_name="lookup", arguments={"q": 1}),
                    ToolCallRequest(tool_call_id="c2", tool_name="transfer",
                                    arguments={"amount": 5})])
            if self.crash:
                os.kill(os.getpid(), signal.SIGKILL)     # the tools are done, the reply is not
            return Message(role="assistant",
                           content='Done. <motif_state>{"summary": "paid"}</motif_state>')

    def build(crash="", marked=True):
        class W(Workflow):
            def __init__(self):
                super().__init__("tool-wf", memory=MemoryConfig(
                    require_vectors=False, maintenance=MaintenanceConfig(enabled=False)))
                entry = {"name": "bank"}
                if marked:
                    entry["effects"] = ["transfer"]
                self.agent = AgentNode(self, "A", role="r", toolset=[entry],
                                       llm=ToolLLM(crash == "after_tools"))
        wf = W()

        async def schemas():
            return []

        async def invoke(name, arguments):
            if name == "transfer":
                log("transfer", arguments)
                if crash == "in_transfer":
                    os.kill(os.getpid(), signal.SIGKILL)  # the effect happened, the result is lost
                return "sent 5"
            log("lookup", arguments)
            return "balance 10"

        wf.agent.get_tool_schemas, wf.agent.invoke_tool = schemas, invoke
        wf.agent._tool_owner = {"lookup": "bank", "transfer": "bank"}
        return wf
''')
NS = {}
exec(COMMON, NS)


def run_child(tmp_path, crash):
    code = COMMON + f'\nwf = build({crash!r})\nasyncio.run(wf.send_async("A", "pay"))\n'
    return subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path),
             "MOTIF_AI_DATA_DIR": str(tmp_path / "motif-data"),
             "EFFECTS_LOG": str(tmp_path / "effects.log")})


@pytest.fixture
def effects(tmp_path, monkeypatch):
    monkeypatch.setenv("EFFECTS_LOG", str(tmp_path / "effects.log"))

    def read():
        path = tmp_path / "effects.log"
        return path.read_text().splitlines() if path.exists() else []
    return read


def count(lines, kind):
    return sum(1 for line in lines if line.startswith(kind + " "))


def users(wf):
    return [m.content for m in wf.get_history("A") if m.role == "user"]


# ---------------------------------------------------------------------------
# Marking tools
# ---------------------------------------------------------------------------

def test_which_tools_have_effects_is_up_to_the_toolset_entry():
    def agent(entry):
        node = AgentNode(Workflow("w", memory=None), "A", role="r", toolset=[entry])
        node._tool_owner = {"a": "srv", "b": "srv"}
        return node
    some = agent({"name": "srv", "effects": ["a"]})
    assert some.tool_has_effects("a") and not some.tool_has_effects("b")
    everything = agent({"name": "srv", "effects": "all"})
    assert everything.tool_has_effects("a") and everything.tool_has_effects("b")
    nothing = agent({"name": "srv"})
    assert not nothing.tool_has_effects("a")
    assert not nothing.tool_has_effects("unknown tool")


# ---------------------------------------------------------------------------
# Stored as they happen
# ---------------------------------------------------------------------------

def test_requests_and_results_are_stored_before_the_turn_is_over(effects):
    wf = NS["build"]()
    seen = {}
    real = wf.agent.llm.chat_async

    async def spy(messages, tools=None, **kwargs):
        if wf.agent.llm.n == 1:                       # the second call: the tools have run
            records = wf.memory_store.get_messages("tool-wf", "A")
            seen["roles"] = [m.role for m in records]
        return await real(messages, tools=tools, **kwargs)

    wf.agent.llm.chat_async = spy
    asyncio.run(wf.send_async("A", "pay"))
    assert seen["roles"] == ["user", "tool_call", "tool_request", "tool", "tool"]
    wf.close_sync()


# ---------------------------------------------------------------------------
# A real stop
# ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform == "win32", reason="uses SIGKILL")
class TestKilledDuringATurnWithTools:
    def test_a_recorded_effect_is_not_repeated_the_rest_is(self, tmp_path, effects):
        child = run_child(tmp_path, "after_tools")
        assert child.returncode == -signal.SIGKILL, child.stderr
        assert count(effects(), "transfer") == 1 and count(effects(), "lookup") == 1

        wf = NS["build"]()
        reply = asyncio.run(wf.send_async("A", "pay"))
        assert reply.content == "Done."
        assert count(effects(), "transfer") == 1          # served from the record
        assert count(effects(), "lookup") == 2            # read-only: called again
        assert users(wf) == ["pay"]
        wf.close_sync()

    def test_an_effect_with_no_result_recorded_is_not_guessed(self, tmp_path, effects):
        child = run_child(tmp_path, "in_transfer")
        assert child.returncode == -signal.SIGKILL, child.stderr
        assert count(effects(), "transfer") == 1

        wf = NS["build"]()
        with pytest.raises(ToolOutcomeUnknownError, match="transfer"):
            asyncio.run(wf.send_async("A", "pay"))
        assert count(effects(), "transfer") == 1          # not repeated on a guess
        assert users(wf) == []                            # the turn is marked failed

        wf.agent.llm.n = 0                                # the model asks for the tools afresh
        reply = asyncio.run(wf.send_async("A", "pay"))    # the caller has checked: send again
        assert reply.content == "Done."
        assert count(effects(), "transfer") == 2          # a new turn, on purpose
        wf.close_sync()

    def test_a_tool_that_is_not_marked_is_called_again(self, tmp_path, effects):
        child = run_child(tmp_path, "after_tools")
        assert child.returncode == -signal.SIGKILL
        wf = NS["build"](marked=False)
        asyncio.run(wf.send_async("A", "pay"))
        assert count(effects(), "transfer") == 2          # the caller did not say it has effects
        wf.close_sync()
