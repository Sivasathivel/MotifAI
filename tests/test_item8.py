"""A failed call leaves no question without an answer; execute() runs an agent's tools."""
import asyncio
import json

import pytest

from motif_ai import AgentNode, CustomLLM, IncompleteReplyError, Workflow
from motif_ai.core.llm import Message, ToolCallMessage, ToolCallRequest


class Failing:
    """A streaming model that gives a word and breaks, or fails at once."""
    supports_streaming = True

    def __init__(self, partial=True):
        self.partial = partial

    def chat(self, messages, **kwargs):
        raise RuntimeError("down")

    def stream_chat(self, messages, **kwargs):
        if self.partial:
            yield "half "
        raise IncompleteReplyError("cut", reason="dropped")


def history(wf):
    return [(m.role, m.content) for m in wf.get_history("A")]


@pytest.mark.parametrize("how", ["send", "send_async", "stream", "stream_async"])
def test_a_failed_call_without_memory_leaves_no_question_in_the_history(how):
    wf = Workflow("h", memory=None)
    AgentNode(wf, "A", role="r", llm=Failing())

    async def run():
        if how == "send_async":
            await wf.send_async("A", "q")
        else:
            [p async for p in wf.stream_async("A", "q")]

    with pytest.raises(Exception):
        if how == "send":
            wf.send("A", "q")
        elif how == "stream":
            list(wf.stream("A", "q"))
        else:
            asyncio.run(run())
    assert history(wf) == []


def test_the_next_call_after_a_failure_has_no_two_questions_in_a_row():
    seen = []
    wf = Workflow("h2", memory=None)
    llm = Failing(partial=False)
    AgentNode(wf, "A", role="r", llm=llm)
    with pytest.raises(RuntimeError):
        wf.send("A", "first")
    llm.chat = lambda messages, **k: (seen.append([m.role for m in messages]),
                                      Message(role="assistant", content="ok"))[1]
    wf.send("A", "second")
    assert seen == [["system", "user"]]


class ToolAsker:
    supports_streaming = False

    async def chat_async(self, messages, tools=None, **kwargs):
        if messages[-1].role == "tool":
            return Message(role="assistant", content="got " + messages[-1].content)
        return ToolCallMessage(role="assistant", content="", tool_calls=[ToolCallRequest(
            tool_call_id="c1", tool_name="lookup", arguments={})])


def test_execute_runs_the_tools_of_the_agent():
    agent = AgentNode(None, "A", role="r", llm=ToolAsker(), toolset=[{"name": "box"}])

    async def schemas():
        return []

    async def invoke(name, arguments):
        return "42"
    agent.get_tool_schemas, agent.invoke_tool = schemas, invoke
    agent._tool_owner = {"lookup": "box"}
    assert agent.execute(context="go").content == "got 42"


def test_a_stray_brace_after_the_state_json_is_tolerated():
    from motif_ai.core.state_protocol import parse_reply
    r = parse_reply('Hi.\n<motif_state>{"topic": "t", "summary": "s", "state_variables": {}}}</motif_state>')
    assert r.delta is not None and r.delta.topic == "t" and r.text.strip() == "Hi."
    assert parse_reply("Hi.<motif_state>{oops</motif_state>").delta is None
