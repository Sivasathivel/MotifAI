"""Gemini ``generateContent`` adapter (M7b-3, FR-PRV-01/02, T-PRV-01): address and key, request shape and
parameter routing, reply reading, thought signatures, stop reasons (unknown ones are cuts), blocks,
streaming, retry, extending the vocabulary, and structured output (native and forced-tool).  Fixtures are
'documented' until recorded (``fixtures/providers/STATUS.json``)."""
from __future__ import annotations

import json
from typing import Dict, List

import pytest
from pydantic import BaseModel

from motif_ai import AgentNode, IncompleteReplyError, Workflow
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message, ToolCallMessage, ToolSchema
from motif_ai.core.providers import get_provider
from motif_ai.core.providers.base import StructuredRequest, structured_scope
from motif_ai.core.providers.gemini import Gemini
from motif_ai.core.providers.structured import inline_refs
from test_providers import JSON, SSE, fixture, server  # noqa: F401  (the local-server fixture)


def llm_for(server, provider=None, **kw):
    return LLM(endpoint=server["url"], model=kw.pop("model", "gemini-2.5-flash"), api_key="test-key",
               provider=provider or "gemini", max_retries=kw.pop("max_retries", 1),
               retry_base_delay=0.01, **kw)


def fixture_json(name):
    return json.loads(fixture(name))


def served(body):
    return json.dumps(body).encode()


def text_of(name):
    return "".join(p["text"] for p in fixture_json(name)["candidates"][0]["content"]["parts"]
                   if "text" in p and not p.get("thought"))


TOOL = ToolSchema("lookup", "find a city", {"type": "object", "properties": {"city": {"type": "string"}}})


class Person(BaseModel):
    name: str
    age: int


class Tally(BaseModel):
    counts: Dict[str, int]


class Node(BaseModel):
    value: int
    children: List["Node"] = []


class Team(BaseModel):
    lead: Person
    members: List[Person]


# -- address and key ----------------------------------------------------------------------------------

def test_the_model_is_in_the_address_and_the_key_is_a_header_never_in_the_url(server):
    server["answers"] = [(200, JSON, fixture("gemini_text.json"))] * 2
    llm = llm_for(server)
    reply = llm.chat([Message("user", "hi")])
    llm_for(server, model="models/gemini-2.5-pro").chat([Message("user", "hi")])
    assert server["paths"] == ["/v1beta/models/gemini-2.5-flash:generateContent",
                               "/v1beta/models/gemini-2.5-pro:generateContent"]
    assert "key" not in server["paths"][0] and "test-key" not in server["paths"][0]
    p = get_provider("gemini")
    hdrs = p.headers(LLM(endpoint=server["url"], api_key="k1", model="m", provider=p,
                         headers={"x-extra": "1"}))
    assert hdrs["x-goog-api-key"] == "k1" and hdrs["x-extra"] == "1" and "Authorization" not in hdrs
    assert reply.content == text_of("gemini_text.json")
    assert reply.meta["provider"] == "gemini" and reply.meta["id"] == "resp-001"
    assert reply.meta["stop_reason"] == "STOP" and reply.meta["cached_tokens"] == 2


def test_the_stream_address_is_its_own_and_the_endpoint_may_carry_the_version(server):
    p = Gemini()
    llm = LLM(endpoint="https://generativelanguage.googleapis.com/v1beta", model="gemini-2.5-flash", provider=p)
    assert p.url(llm) == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    assert p.stream_url(llm).endswith("/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse")
    assert Gemini().url(LLM(model="gemini-2.5-flash", provider="gemini")).startswith(
        "https://generativelanguage.googleapis.com/v1beta/")
    assert Gemini(api_version="v1").url(llm).endswith("/v1/models/gemini-2.5-flash:generateContent")
    with pytest.raises(ValueError):
        Gemini(api_version="../x")


@pytest.mark.parametrize("model", [None, "", "a/b", "gemini?x=1", "gemini:generateContent", "tunedModels/x", "../x"])
def test_a_model_that_could_change_the_address_is_refused(server, model):
    with pytest.raises(LLMError, match="not a Gemini model id"):
        Gemini().url(LLM(endpoint=server["url"], model=model, provider="gemini"))


# -- request ------------------------------------------------------------------------------------------

def test_chat_sends_system_apart_merges_turns_and_names_the_roles(server):
    server["answers"] = [(200, JSON, fixture("gemini_text.json"))]
    llm_for(server).chat([Message("system", "Be brief."), Message("system", "No emoji."), Message("user", "hi"),
                          Message("assistant", "hello"), Message("user", "a"), Message("user", "b")])
    sent = server["bodies"][0]
    assert sent["systemInstruction"] == {"parts": [{"text": "Be brief.\n\nNo emoji."}]}
    assert sent["contents"] == [{"role": "user", "parts": [{"text": "hi"}]},
                                {"role": "model", "parts": [{"text": "hello"}]},
                                {"role": "user", "parts": [{"text": "a"}, {"text": "b"}]}]
    assert "generationConfig" not in sent and "stream" not in sent        # nothing is sent that was not asked


def test_generation_parameters_are_routed_into_generation_config(server):
    server["answers"] = [(200, JSON, fixture("gemini_text.json"))] * 2
    llm = llm_for(server)
    llm.chat([Message("user", "hi")], max_completion_tokens=77, stop="END", temperature=0.2, top_p=0.9,
             top_k=40, seed=7, thinkingConfig={"thinkingBudget": 0},
             safetySettings=[{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}])
    llm.chat([Message("user", "hi")], max_output_tokens=55, stop=["a", "b"],
             generationConfig={"candidateCount": 1, "temperature": 0.5}, temperature=0.9,
             cachedContent="cachedContents/x")
    first, second = server["bodies"]
    assert first["generationConfig"] == {"maxOutputTokens": 77, "stopSequences": ["END"], "temperature": 0.2,
                                         "topP": 0.9, "topK": 40, "seed": 7,
                                         "thinkingConfig": {"thinkingBudget": 0}}
    assert first["safetySettings"][0]["threshold"] == "BLOCK_NONE" and "stop" not in first
    assert second["generationConfig"] == {"maxOutputTokens": 55, "stopSequences": ["a", "b"],
                                          "candidateCount": 1, "temperature": 0.9}     # named wins
    assert second["cachedContent"] == "cachedContents/x" and "tools" not in second


def test_request_rules_are_errors_not_guesses(server):
    llm = llm_for(server)
    with pytest.raises(LLMError, match="at most 5 stop"):
        llm.chat([Message("user", "x")], stop=list("abcdef"))
    with pytest.raises(LLMError, match="generationConfig must be a dict"):
        llm.chat([Message("user", "x")], generationConfig="no")
    with pytest.raises(LLMError, match="no matching tool call"):
        llm.chat([Message("user", "x"), Message("tool", "r", tool_call_id="ghost")])


# -- tools and thought signatures -----------------------------------------------------------------------

def test_function_calls_are_read_with_their_ids_and_the_signed_parts_are_kept_as_state(server):
    server["answers"] = [(200, JSON, fixture("gemini_tools.json"))]
    asked = llm_for(server).chat([Message("user", "weather?")], tools=[TOOL])
    assert isinstance(asked, ToolCallMessage) and asked.content == "I'll look that up."
    first, second = asked.tool_calls
    assert (first.tool_call_id, first.tool_name, first.arguments) == ("motif-call-0-lookup", "lookup",
                                                                      {"city": "Oslo"})
    assert second.tool_call_id == "fc-2"                                    # the API's own id is kept
    assert server["bodies"][0]["tools"] == [{"functionDeclarations": [
        {"name": "lookup", "description": "find a city", "parametersJsonSchema": TOOL.input_schema}]}]
    assert asked.provider_state == fixture_json("gemini_tools.json")["candidates"][0]["content"]["parts"]
    reply = get_provider("gemini").parse_reply(LLM(provider="gemini", model="m"), fixture_json("gemini_tools.json"), {})
    assert reply.prompt_tokens == 40 and reply.completion_tokens == 30      # thinking is billed as output


def test_results_go_back_as_function_responses_with_the_signed_parts_unchanged(server):
    server["answers"] = [(200, JSON, fixture("gemini_tools.json")), (200, JSON, fixture("gemini_text.json"))]
    llm = llm_for(server)
    asked = llm.chat([Message("user", "weather?")], tools=[TOOL])
    llm.chat([Message("user", "weather?"),
              Message("assistant", asked.content, tool_calls=asked.tool_calls,
                      provider_state=asked.provider_state),
              Message("tool", "rain", tool_call_id=asked.tool_calls[0].tool_call_id),
              Message("tool", "wind", tool_call_id="fc-2")], tools=[TOOL])
    turns = server["bodies"][1]["contents"]
    assert [t["role"] for t in turns] == ["user", "model", "user"]
    assert turns[1]["parts"] == fixture_json("gemini_tools.json")["candidates"][0]["content"]["parts"]
    assert turns[2]["parts"] == [
        {"functionResponse": {"name": "lookup", "response": {"result": "rain"}}},          # derived id: not sent
        {"functionResponse": {"name": "lookup", "response": {"result": "wind"}, "id": "fc-2"}}]


def test_an_unsigned_call_is_rebuilt_without_the_derived_id_and_keeps_no_state(server):
    server["answers"] = [(200, JSON, fixture("gemini_tools_unsigned.json")), (200, JSON, fixture("gemini_text.json"))]
    llm = llm_for(server)
    asked = llm.chat([Message("user", "weather?")], tools=[TOOL])
    assert asked.provider_state is None
    llm.chat([Message("user", "weather?"), Message("assistant", "", tool_calls=asked.tool_calls),
              Message("tool", "rain", tool_call_id=asked.tool_calls[0].tool_call_id)], tools=[TOOL])
    turns = server["bodies"][1]["contents"]
    assert turns[1]["parts"] == [{"functionCall": {"name": "lookup", "args": {"city": "Oslo"}}}]


def test_thought_summaries_are_counted_not_mixed_into_the_text(server):
    server["answers"] = [(200, JSON, fixture("gemini_thinking.json"))]
    reply = llm_for(server).chat([Message("user", "hi")], thinkingConfig={"includeThoughts": True})
    assert reply.content == "Hello!" and reply.meta["thought_parts"] == 1
    assert reply.meta["thoughts_tokens"] == 20 and server["bodies"][0]["generationConfig"]["thinkingConfig"]


# -- stop reasons and blocks --------------------------------------------------------------------------------

def test_max_tokens_and_safety_are_incomplete_replies_with_their_reason(server):
    server["answers"] = [(200, JSON, fixture("gemini_incomplete.json")), (200, JSON, fixture("gemini_safety.json"))]
    with pytest.raises(IncompleteReplyError) as cut:
        llm_for(server).chat([Message("user", "story")])
    assert cut.value.reason == "length" and cut.value.partial == text_of("gemini_incomplete.json")
    with pytest.raises(IncompleteReplyError) as filtered:
        llm_for(server).chat([Message("user", "x")])
    assert filtered.value.reason == "content_filter"


def test_a_blocked_prompt_is_a_content_filter_cut_not_an_empty_reply(server):
    server["answers"] = [(200, JSON, fixture("gemini_blocked.json"))]
    with pytest.raises(IncompleteReplyError) as info:
        llm_for(server).chat([Message("user", "x")])
    assert info.value.reason == "content_filter"
    reply = get_provider("gemini").parse_reply(LLM(provider="gemini", model="m"), fixture_json("gemini_blocked.json"), {})
    assert reply.meta["block_reason"] == "PROHIBITED_CONTENT" and reply.text == ""


def test_an_unknown_or_missing_finish_reason_is_a_cut_under_its_own_name(server):
    server["answers"] = [(200, JSON, fixture("gemini_malformed.json"))]
    with pytest.raises(IncompleteReplyError) as info:
        llm_for(server).chat([Message("user", "x")])
    assert info.value.reason == "unknown_finish:MALFORMED_FUNCTION_CALL"
    body = fixture_json("gemini_text.json")
    del body["candidates"][0]["finishReason"]
    server["answers"] = [(200, JSON, served(body))]
    with pytest.raises(IncompleteReplyError) as none:
        llm_for(server).chat([Message("user", "x")])
    assert none.value.reason == "unknown_finish:(none)"


def test_no_candidates_and_no_block_reason_is_an_error_and_so_is_an_error_body(server):
    server["answers"] = [(200, JSON, b'{"usageMetadata": {}}'),
                         (200, JSON, b'{"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}}')]
    with pytest.raises(LLMError, match="no candidates"):
        llm_for(server).chat([Message("user", "x")])
    with pytest.raises(LLMError, match="reported an error: bad"):
        llm_for(server).chat([Message("user", "x")])


def test_the_vocabulary_can_be_extended_on_an_instance_without_touching_the_class(server):
    body = fixture_json("gemini_text.json")
    body["candidates"][0]["finishReason"] = "NEW_REASON"
    server["answers"] = [(200, JSON, served(body))]
    mine = Gemini().extend(stop_map={"NEW_REASON": "stop"}, cut_reasons=("sparkle",), retry_statuses=(409,))
    assert llm_for(server, provider=mine).chat([Message("user", "x")]).content == "Hello there!"
    assert "sparkle" in mine.cut_reasons and "length" in mine.cut_reasons and 409 in mine.retry_statuses
    assert "NEW_REASON" not in Gemini.stop_map and 409 not in Gemini.retry_statuses
    assert "unknown_finish:ANY" in mine.cut_reasons


# -- streaming ----------------------------------------------------------------------------------------

def test_stream_yields_text_deltas_counts_usage_and_uses_the_stream_address(server):
    server["answers"] = [(200, SSE, fixture("gemini_stream.sse"))]
    assert "".join(llm_for(server).stream_chat([Message("user", "hi")])) == "Hello there!"
    assert server["paths"] == ["/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"]
    assert "stream" not in server["bodies"][0]                              # the API rejects such a field


def test_a_cut_stream_an_unfinished_stream_a_block_and_an_error_event_all_raise(server):
    server["answers"] = [(200, SSE, fixture("gemini_stream_incomplete.sse")), (200, SSE, fixture("gemini_stream_cut.sse")),
                         (200, SSE, fixture("gemini_stream_blocked.sse")), (200, SSE, fixture("gemini_stream_error.sse"))]
    got: List[str] = []
    with pytest.raises(IncompleteReplyError, match="cut the reply short"):
        for chunk in llm_for(server).stream_chat([Message("user", "hi")]):
            got.append(chunk)
    assert "".join(got) == "The lighthouse stood on"
    with pytest.raises(IncompleteReplyError, match="closed before"):
        list(llm_for(server).stream_chat([Message("user", "hi")]))
    with pytest.raises(IncompleteReplyError, match="content_filter"):
        list(llm_for(server).stream_chat([Message("user", "hi")]))
    with pytest.raises(IncompleteReplyError, match="mid-stream"):
        list(llm_for(server).stream_chat([Message("user", "hi")]))


# -- the shared loop ----------------------------------------------------------------------------------

def test_408_is_retried_for_gemini_and_only_for_it(server):
    slow = (408, JSON, b'{"error": {"code": 408, "message": "timeout", "status": "DEADLINE_EXCEEDED"}}')
    server["answers"] = [slow, (200, JSON, fixture("gemini_text.json"))]
    assert llm_for(server).chat([Message("user", "hi")]).content == "Hello there!"
    assert len(server["bodies"]) == 2
    server["answers"] = [slow, (200, JSON, fixture("openai_chat_text.json"))]
    with pytest.raises(Exception, match="408"):
        llm_for(server, provider="openai").chat([Message("user", "hi")])


# -- structured output --------------------------------------------------------------------------------

def agent_for(server):
    wf = Workflow("w", memory=None)
    AgentNode(wf, "A", role="r", llm=llm_for(server))
    return wf


def reply_with(text):
    body = fixture_json("gemini_text.json")
    body["candidates"][0]["content"]["parts"] = [{"text": text}]
    return served(body)


def test_references_are_inlined_and_recursion_or_a_dangling_reference_is_not_expressible():
    sent = inline_refs(Team.model_json_schema())
    assert "$defs" not in sent and "$ref" not in json.dumps(sent)
    assert sent["properties"]["members"]["items"]["properties"]["age"]["type"] == "integer"
    assert inline_refs(Node.model_json_schema()) is None
    assert inline_refs({"type": "object", "properties": {"a": {"$ref": "https://x/y"}}}) is None
    original = Team.model_json_schema()
    inline_refs(original)
    assert "$defs" in original                                              # the caller's schema is untouched


def test_structured_output_uses_the_json_mode_and_validates_the_reply(server):
    server["answers"] = [(200, JSON, reply_with('{"lead": {"name": "Ada", "age": 36}, "members": []}'))]
    reply = agent_for(server).send("A", "who?", schema=Team)
    assert reply.parsed == Team(lead=Person(name="Ada", age=36), members=[])
    config = server["bodies"][0]["generationConfig"]
    assert config["responseMimeType"] == "application/json" and "$ref" not in json.dumps(config["responseJsonSchema"])
    assert "tools" not in server["bodies"][0] and "toolConfig" not in server["bodies"][0]


def test_a_map_schema_is_native_too(server):
    server["answers"] = [(200, JSON, reply_with('{"counts": {"a": 1}}'))]
    assert agent_for(server).send("A", "count", schema=Tally).parsed == Tally(counts={"a": 1})
    assert "responseJsonSchema" in server["bodies"][0]["generationConfig"]


def test_a_recursive_schema_falls_back_to_a_forced_tool_and_is_still_validated(server):
    body = fixture_json("gemini_tools.json")
    body["candidates"][0]["content"]["parts"] = [
        {"functionCall": {"name": "motif_structured_output", "args": {"value": 1, "children": [{"value": 2}]}}}]
    server["answers"] = [(200, JSON, served(body))]
    reply = agent_for(server).send("A", "tree", schema=Node)
    assert reply.parsed == Node(value=1, children=[Node(value=2)])
    sent = server["bodies"][0]
    assert sent["toolConfig"] == {"functionCallingConfig": {"mode": "ANY",
                                                            "allowedFunctionNames": ["motif_structured_output"]}}
    assert "responseJsonSchema" not in sent.get("generationConfig", {})
    assert sent["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["$defs"]["Node"]


def test_a_recursive_schema_with_the_calls_own_tools_is_an_error_not_a_guess(server):
    with structured_scope(StructuredRequest("Node", Node.model_json_schema())):
        with pytest.raises(LLMError, match="cannot be sent to .gemini."):
            Gemini().build_request(llm_for(server), [{"role": "user", "content": "x"}], [TOOL], {})


def test_the_memory_state_key_travels_as_json_text_and_comes_back_as_an_object(server):
    sent_schema = {}
    with structured_scope(StructuredRequest("Person", Person.model_json_schema() | {
            "properties": {"name": {"type": "string"}, "_motif_state": {"type": "object"}}}, True)):
        payload = Gemini().build_request(llm_for(server), [{"role": "user", "content": "x"}], None, {})
        sent_schema = payload["generationConfig"]["responseJsonSchema"]
        assert sent_schema["properties"]["_motif_state"]["type"] == "string"
        reply = Gemini().parse_reply(llm_for(server), fixture_json("gemini_text.json") | {"candidates": [{
            "content": {"parts": [{"text": json.dumps({"name": "A", "_motif_state": '{"k": 1}'})}]},
            "finishReason": "STOP"}]}, {})
    assert json.loads(reply.text)["_motif_state"] == {"k": 1}


def test_the_format_is_a_wire_format_with_the_documented_surface():
    p = get_provider("gemini")
    assert p.carries_state and p.retry_statuses == (408,) and p.default_max_tokens is None
    assert "gemini" in __import__("motif_ai").provider_names()
