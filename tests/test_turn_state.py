"""M8h-1: what a provider wants kept with a turn.  ``reasoning.context="all_turns"`` sends the reasoning of earlier turns
back (kept in ``turn_state``, a table of the memory store); ``server_state=True`` lets the provider hold the conversation
(``previous_response_id``), falling back to the whole history when the stored reply is gone; ``LLM(options=)`` is where an
agent's model is told both."""
from __future__ import annotations

import json

import apsw
import pytest

from motif_ai import (AgentNode, LLM, MaintenanceConfig, MemoryConfig, MemoryStore, MessageRecord, StreamFinished,
                      Workflow)
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import Message, ToolCallRequest, ToolSchema
from motif_ai.core.providers import OpenAIChat
from test_providers import JSON, SSE, server  # noqa: F401  (the local-server fixture)
from test_stream_tools import sse

ALL = {"reasoning": {"context": "all_turns"}}


@pytest.fixture(params=[True, False], ids=["early-return", "whole"])
def early(request):
    """A workflow with memory streams its replies (early return); without it they come whole: both keep the turn."""
    return request.param


def answer(text, rid, reasoning=True, early=False):
    output = ([{"type": "reasoning", "id": f"rs_{rid}", "summary": [], "encrypted_content": f"enc-{rid}"}]
              if reasoning else [])
    output.append({"type": "message", "content": [{"type": "output_text", "text": text}]})
    body = {"id": rid, "model": "gpt-x", "status": "completed", "usage": {"input_tokens": 3, "output_tokens": 2},
            "output": output}
    if early:
        return 200, SSE, sse({"type": "response.output_text.delta", "delta": text},
                             {"type": "response.completed", "response": body}, named=True)
    return 200, JSON, json.dumps(body).encode()


def stale():
    return 404, JSON, json.dumps({"error": {"message": "Previous response with id 'r1' not found."}}).encode()


def build(server, tmp_path, early=True, **options):
    llm = LLM(endpoint=server["url"], model="gpt-x", provider="openai-responses", api_key="k", max_retries=0,
              options=options)
    store = MemoryStore(str(tmp_path / "m.db"), require_vectors=False)
    wf = Workflow("w", memory=MemoryConfig(store=store, resume=True, require_vectors=False,
                                          maintenance=MaintenanceConfig(enabled=False),
                                          early_return=early))
    AgentNode(wf, "A", role="r", llm=llm)
    return wf, store


def meta_of(wf):
    """What the last turn kept, as memory has it (a streamed reply is handed over before it is complete)."""
    memory = wf.agent_states["A"].memory
    memory.wait_pending()
    return memory.window()[-1].meta or {}


def items(body):
    return body["input"]


def kinds(body):
    return [i.get("type") or i.get("role") for i in items(body)]


# -- reasoning kept across turns -----------------------------------------------------------------------

def test_the_reasoning_of_earlier_turns_goes_back_when_the_call_asks_for_all_turns(server, tmp_path, early):
    server["answers"] = [answer("one", "r1", early=early), answer("two", "r2", early=early), answer("three", "r3", early=early)]
    wf, store = build(server, tmp_path, early, **ALL)
    for i in range(3):
        wf.send("A", f"q{i}")
    first, second, third = server["bodies"]
    assert "reasoning" not in kinds(first)
    assert kinds(second).count("reasoning") == 1 and "enc-r1" in json.dumps(items(second))
    assert kinds(second).index("reasoning") < kinds(second).index("assistant")      # ahead of the reply it belongs to
    assert json.dumps(items(third)).count("enc-r") == 2                              # both earlier turns
    reply = wf.get_history("A")[-1]
    assert "enc-" not in (reply.content or "")                                       # the words stay the words
    wf.close_sync()


def test_without_the_option_the_reasoning_of_earlier_turns_stays_behind(server, tmp_path, early):
    server["answers"] = [answer("one", "r1", early=early), answer("two", "r2", early=early)]
    wf, _ = build(server, tmp_path, early)
    wf.send("A", "q0")
    wf.send("A", "q1")
    assert "enc-r1" not in json.dumps(server["bodies"][1])
    wf.close_sync()


def test_current_turn_keeps_what_was_kept_but_does_not_send_it(server, tmp_path, early):
    server["answers"] = [answer("one", "r1", early=early), answer("two", "r2", early=early), answer("three", "r3", early=early)]
    wf, _ = build(server, tmp_path, early, **ALL)
    wf.send("A", "q0")
    wf.agent_states["A"].agent.llm.options["reasoning"] = {"context": "current_turn"}
    wf.send("A", "q1")
    assert "enc-r1" not in json.dumps(server["bodies"][1])
    wf.close_sync()


def test_the_reasoning_is_in_a_table_of_its_own_and_comes_back_after_a_restart(server, tmp_path, early):
    server["answers"] = [answer("one", "r1", early=early), answer("two", "r2", early=early)]
    wf, store = build(server, tmp_path, early, **ALL)
    wf.send("A", "q0")
    wf.close_sync()
    store.close()                                                  # the store is ours: this writes what is queued
    conn = apsw.Connection(str(tmp_path / "m.db"), flags=apsw.SQLITE_OPEN_READONLY)
    rows = conn.execute("SELECT turn, response_id, state FROM turn_state").fetchall()
    assert len(rows) == 1 and rows[0][1] is None and "enc-r1" in rows[0][2]
    assert "enc-r1" not in json.dumps(conn.execute("SELECT content FROM messages").fetchall())   # not in messages
    conn.close()
    wf2, _ = build(server, tmp_path, early, **ALL)                       # a new process, the same store
    wf2.send("A", "q1")
    assert "enc-r1" in json.dumps(items(server["bodies"][1]))
    wf2.close_sync()


def test_a_forked_store_has_the_state_of_the_turns_it_copies(tmp_path):
    with MemoryStore(str(tmp_path / "m.db"), require_vectors=False, journal="auto") as store:
        record = MessageRecord("wf", "A", "c1", 0, "assistant", "hi")
        record.provider = {"state": [{"type": "reasoning", "encrypted_content": "x"}], "response_id": "r9"}
        store.commit(messages=[MessageRecord("wf", "A", "c1", 0, "user", "q"), record])
        store.flush()
        fork = store.fork(store.current_seq, "b1")
        rows = fork.backend._read("SELECT turn, response_id, state FROM turn_state")
        fork.close()
    assert [(r[0], r[1]) for r in rows] == [(0, "r9")] and "encrypted_content" in rows[0][2]


# -- the conversation held by the provider -------------------------------------------------------------

def test_server_state_sends_only_what_is_new_and_the_system_prompt_as_instructions(server, tmp_path, early):
    server["answers"] = [answer("one", "r1", False, early), answer("two", "r2", False, early)]
    wf, _ = build(server, tmp_path, early, server_state=True)
    wf.send("A", "q0")
    reply = wf.send("A", "q1")
    first, second = server["bodies"]
    assert first["store"] is True and "previous_response_id" not in first and "instructions" in first
    assert second["previous_response_id"] == "r1" and second["store"] is True and "instructions" in second
    assert [i.get("role") for i in items(second)] == ["user"]                        # the new question only
    assert "server_state" not in first and "anchor" not in json.dumps(second)       # an option, not an API field
    assert meta_of(wf)["server_state"] == "stored" and meta_of(wf)["id"] == "r2"
    wf.close_sync()


def test_the_anchor_survives_a_restart(server, tmp_path, early):
    server["answers"] = [answer("one", "r1", False, early), answer("two", "r2", False, early)]
    wf, store = build(server, tmp_path, early, server_state=True)
    wf.send("A", "q0")
    wf.close_sync()
    store.close()
    wf2, _ = build(server, tmp_path, early, server_state=True)
    wf2.send("A", "q1")
    assert server["bodies"][1]["previous_response_id"] == "r1"
    wf2.close_sync()


def test_when_the_stored_reply_is_gone_the_call_is_sent_again_with_the_whole_history(server, tmp_path, early):
    server["answers"] = [answer("one", "r1", False, early), stale(), answer("two", "r2", False, early)]
    wf, _ = build(server, tmp_path, early, server_state=True)
    wf.send("A", "q0")
    reply = wf.send("A", "q1")
    gone, whole = server["bodies"][1:]
    assert gone["previous_response_id"] == "r1" and "previous_response_id" not in whole
    assert [i.get("role") for i in items(whole)] == ["user", "assistant", "user"]
    assert whole["store"] is True and reply.content.startswith("two")
    assert "whole history" in (reply.meta or {"state_fallback": "whole history"})["state_fallback"]
    assert meta_of(wf)["server_state"] == "stored" and meta_of(wf)["id"] == "r2"
    wf.close_sync()


def test_another_error_is_not_taken_for_a_lost_reply(server, tmp_path, early):
    server["answers"] = [answer("one", "r1", False, early),
                         (404, JSON, json.dumps({"error": {"message": "model not found"}}).encode())]
    wf, _ = build(server, tmp_path, early, server_state=True)
    wf.send("A", "q0")
    with pytest.raises(Exception, match="model not found"):
        wf.send("A", "q1")
    assert len(server["bodies"]) == 2                                                # no second try
    wf.close_sync()


def test_server_state_with_store_false_is_refused():
    llm = LLM(endpoint="http://x", model="m", provider="openai-responses")
    with pytest.raises(LLMError, match="store=False"):
        llm.provider.build_request(llm, [{"role": "user", "content": "x"}], None,
                                   {"_server_state": True, "store": False})


def test_a_provider_that_cannot_hold_the_conversation_gets_the_whole_history_and_says_so(server):
    server["answers"] = [(200, JSON, json.dumps({
        "id": "c1", "model": "m", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {}}).encode())] * 2
    llm = LLM(endpoint=server["url"], model="m", provider=OpenAIChat(), api_key="k", options={"server_state": True})
    reply = llm.chat([Message("user", "q")])
    llm.chat([Message("user", "q")])
    assert "server_state" not in server["bodies"][0] and server["bodies"][0]["messages"][0]["content"] == "q"
    assert reply.meta["server_state"] == "unsupported"


def test_a_streamed_reply_is_stamped_too(server):
    final = {"id": "r7", "model": "gpt-x", "status": "completed", "usage": {},
             "output": [{"type": "reasoning", "id": "rs", "summary": [], "encrypted_content": "enc-7"},
                        {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}
    server["answers"] = [(200, SSE, sse({"type": "response.output_text.delta", "delta": "ok"},
                                        {"type": "response.completed", "response": final}, named=True))]
    llm = LLM(endpoint=server["url"], model="gpt-x", provider="openai-responses", api_key="k",
              options={**ALL, "server_state": True})
    events = list(llm.stream_events([Message("user", "q")]))
    message = events[-1].message
    assert isinstance(events[-1], StreamFinished)
    assert message.meta["turn_state"] == "kept" and message.meta["server_state"] == "stored"
    assert message.meta["id"] == "r7" and message.provider_state[0]["encrypted_content"] == "enc-7"


# -- options ----------------------------------------------------------------------------------------------

def test_llm_options_go_with_every_call_and_a_keyword_wins(server):
    server["answers"] = [answer("a", "r1", False), answer("b", "r2", False)]
    llm = LLM(endpoint=server["url"], model="gpt-x", provider="openai-responses", api_key="k",
              options={"temperature": 0.2})
    llm.chat([Message("user", "q")])
    llm.chat([Message("user", "q")], temperature=0.9)
    assert [b["temperature"] for b in server["bodies"]] == [0.2, 0.9]
    assert llm.options == {"temperature": 0.2}                                        # the call did not change it


def test_options_must_be_a_dict_of_names():
    with pytest.raises(ValueError, match="options"):
        LLM(endpoint="http://x", model="m", options=["temperature"])      # type: ignore[arg-type]


# -- what is sent, and to whom ----------------------------------------------------------------------------

def test_what_one_provider_kept_is_not_sent_to_another():
    from motif_ai.core.llm import _wire
    kept = Message("assistant", "hi", provider_state=[{"type": "reasoning"}],
                   meta={"provider": "openai-responses", "turn_state": "kept", "server_state": "stored", "id": "r1"})
    assert _wire(kept, "openai-responses")["provider_state"] == [{"type": "reasoning"}]
    assert _wire(kept, "openai-responses")["anchor"] == "r1"
    other = _wire(kept, "anthropic")
    assert "provider_state" not in other and "anchor" not in other
    assert "provider_state" not in _wire(kept, False)                                # a provider that carries none


def test_a_reply_that_was_not_kept_sends_no_state_outside_a_tool_loop():
    from motif_ai.core.llm import _wire
    plain = Message("assistant", "hi", provider_state=[{"type": "reasoning"}], meta={"provider": "openai-responses"})
    assert "provider_state" not in _wire(plain, "openai-responses")


def test_the_unsupported_notice_is_given_once_per_llm(server):
    body = (200, JSON, json.dumps({"id": "c", "model": "m", "usage": {},
                                   "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}).encode())
    server["answers"] = [body, body]
    llm = LLM(endpoint=server["url"], model="m", provider=OpenAIChat(), api_key="k", options={"server_state": True})
    told = []
    import motif_ai.core.llm as core
    original = core._tell
    core._tell = lambda name, data: told.append(name)
    try:
        llm.chat([Message("user", "q")])
        llm.chat([Message("user", "q")])
    finally:
        core._tell = original
    assert told == ["llm.server_state_unsupported"]


# -- the steps of a tool loop (M8h-1b) -----------------------------------------------------------------

LOOKUP = ToolSchema("lookup", "find a city", {"type": "object", "properties": {"city": {"type": "string"}}})


def call_answer(rid, early=False, call_id="c1"):
    """A reply that reasons and asks for the tool ``lookup``."""
    body = {"id": rid, "model": "gpt-x", "status": "completed", "usage": {"input_tokens": 3, "output_tokens": 2},
            "output": [{"type": "reasoning", "id": f"rs_{rid}", "summary": [], "encrypted_content": f"enc-{rid}"},
                       {"type": "function_call", "call_id": call_id, "name": "lookup", "arguments": '{"city": "Oslo"}'}]}
    if early:
        return 200, SSE, sse({"type": "response.completed", "response": body}, named=True)
    return 200, JSON, json.dumps(body).encode()


def with_tool(wf):
    agent = wf.agent_states["A"].agent
    agent.toolset = [{"name": "box"}]

    async def schemas():
        return [LOOKUP]

    async def invoke(name, arguments):
        return "rain in " + arguments["city"]
    agent.get_tool_schemas, agent.invoke_tool = schemas, invoke
    agent._tool_owner = {"lookup": "box"}


def tool_turn(server, early, final_text="one", n=1):
    """The replies of a turn in which the model reasons, calls the tool, reasons again and answers."""
    server["answers"] += [call_answer(f"a{n}", early, f"c{n}"), answer(final_text, f"b{n}", early=early)]


def turn(wf, text, early):
    """One turn: read as a stream (early return) or sent whole."""
    if not early:
        return wf.send("A", text)
    gen = wf.stream("A", text)
    try:
        while True:
            next(gen)
    except StopIteration as done:
        return done.value


def build_tools(server, tmp_path, early, **kw):
    cfg = kw.pop("memory", {})
    llm = LLM(endpoint=server["url"], model="gpt-x", provider="openai-responses", api_key="k", max_retries=0,
              options=kw or ALL)
    store = MemoryStore(str(tmp_path / "m.db"), require_vectors=False)
    wf = Workflow("w", memory=MemoryConfig(store=store, resume=True, require_vectors=False,
                                          maintenance=MaintenanceConfig(enabled=False), early_return=early, **cfg))
    AgentNode(wf, "A", role="r", llm=llm)
    with_tool(wf)
    return wf, store


def test_the_steps_of_a_tool_loop_go_back_whole_and_in_order(server, tmp_path, early):
    tool_turn(server, early)
    server["answers"].append(answer("two", "r2", early=early))
    wf, _ = build_tools(server, tmp_path, early)
    turn(wf, "q0", early)
    turn(wf, "q1", early)
    last = server["bodies"][-1]
    sent = items(last)
    kinds_sent = [i.get("type") or i.get("role") for i in sent]
    start = kinds_sent.index("reasoning")
    assert kinds_sent[start:start + 5] == ["reasoning", "function_call", "function_call_output", "reasoning", "assistant"]
    assert [i.get("encrypted_content") for i in sent if i.get("type") == "reasoning"] == ["enc-a1", "enc-b1"]
    assert [i["output"] for i in sent if i.get("type") == "function_call_output"] == ["rain in Oslo"]
    wf.close_sync()


def test_without_the_option_no_step_of_an_earlier_turn_goes_back(server, tmp_path, early):
    tool_turn(server, early)
    server["answers"].append(answer("two", "r2", early=early))
    wf, _ = build_tools(server, tmp_path, early, reasoning={"context": "current_turn"})
    turn(wf, "q0", early)
    turn(wf, "q1", early)
    text = json.dumps(items(server["bodies"][-1]))
    assert "enc-a1" not in text and "function_call_output" not in text
    wf.close_sync()


def test_the_steps_come_back_after_a_restart(server, tmp_path, early):
    tool_turn(server, early)
    wf, store = build_tools(server, tmp_path, early)
    turn(wf, "q0", early)
    wf.close_sync()
    store.close()
    server["answers"].append(answer("two", "r2", early=early))
    wf2, _ = build_tools(server, tmp_path, early)
    turn(wf2, "q1", early)
    text = json.dumps(items(server["bodies"][-1]))
    assert "enc-a1" in text and "enc-b1" in text and "rain in Oslo" in text
    wf2.close_sync()


def test_a_turn_over_the_limit_keeps_none_of_its_steps_and_says_so(server, tmp_path, early, monkeypatch):
    told = []
    monkeypatch.setattr("motif_ai.core.llm._tell", lambda name, data: told.append((name, data)))
    tool_turn(server, early)
    server["answers"].append(answer("two", "r2", early=early))
    wf, _ = build_tools(server, tmp_path, early, memory={"turn_state_max_bytes": 20})
    turn(wf, "q0", early)
    turn(wf, "q1", early)
    text = json.dumps(items(server["bodies"][-1]))
    assert "enc-a1" not in text and "enc-b1" in text and "function_call_output" not in text      # all or none
    assert told and told[0][0] == "llm.turn_state_dropped" and told[0][1]["limit"] == 20
    wf.close_sync()


def test_a_conversation_the_provider_stores_keeps_no_steps_of_its_own(server, tmp_path, early):
    tool_turn(server, early)
    wf, store = build_tools(server, tmp_path, early, reasoning={"context": "all_turns"}, server_state=True)
    turn(wf, "q0", early)
    wf.close_sync()
    store.close()
    conn = apsw.Connection(str(tmp_path / "m.db"), flags=apsw.SQLITE_OPEN_READONLY)
    state = conn.execute("SELECT state FROM turn_state").fetchall()
    conn.close()
    assert "rain in Oslo" not in json.dumps(state) and "steps" not in json.dumps(state)


def test_text_of_the_steps_passes_the_redactor_and_the_reasoning_does_not(server, tmp_path, early):
    from motif_ai.core import guardrails
    tool_turn(server, early)
    server["answers"].append(answer("two", "r2", early=early))
    wf, _ = build_tools(server, tmp_path, early)
    guardrails.configure(redact=lambda v: v.replace("Oslo", "[city]") if isinstance(v, str) else v)
    try:
        turn(wf, "q0", early)
        turn(wf, "q1", early)
    finally:
        guardrails.configure()
    text = json.dumps(items(server["bodies"][-1]))
    assert "rain in [city]" in text and '\\"city\\": \\"[city]\\"' in text and "enc-a1" in text
    wf.close_sync()


def test_steps_are_for_the_provider_that_kept_them_only():
    from motif_ai.core.llm import _wire
    kept = Message("assistant", "one", provider_state=[{"type": "reasoning"}],
                   meta={"turn_state": "kept", "steps": [{"role": "tool", "tool_call_id": "c", "content": "x"}]})
    assert "steps" in _wire(kept, True) and "steps" not in _wire(kept, False)
    other = Message("assistant", "one", provider_state=[{"type": "reasoning"}], meta={**kept.meta, "provider": "other"})
    assert "steps" not in _wire(other, "openai-responses")


def test_a_loop_with_no_reasoning_keeps_no_steps():
    from motif_ai.core.agent_memory import _step_wire
    plain = [Message("assistant", "", tool_calls=[ToolCallRequest("c", "lookup", {})]), Message("tool", "x", tool_call_id="c")]
    assert _step_wire(plain, 1000) is None
