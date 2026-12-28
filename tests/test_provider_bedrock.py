"""Amazon Bedrock Converse (M7b-5, FR-PRV-01/02, T-PRV-01): SigV4 against a published vector, credentials from the
standard places, the address, request and reply shapes, reasoning state, stop reasons, structured output, the AWS
binary event stream, and that the shared loop is unchanged for every other provider.  Fixtures are 'documented'
until recorded (``fixtures/providers/STATUS.json``)."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import List

import pytest
from pydantic import BaseModel

from eventstream_util import text_stream
from motif_ai import AgentNode, IncompleteReplyError, Workflow
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message, ToolCallMessage, ToolSchema
from motif_ai.core.providers import AwsCredentials, BedrockConverse, Provider, get_provider
from motif_ai.core.providers import aws
from motif_ai.core.providers.aws import find_region, sign_v4
from motif_ai.core.providers.awscreds import find_credentials
from motif_ai.core.providers.base import StructuredRequest, structured_scope
from motif_ai.core.providers.eventstream import EventStreamError, decode_events
from test_providers import JSON, fixture, server  # noqa: F401  (the local-server fixture)

STREAM = {"Content-Type": "application/vnd.amazon.eventstream"}
MODEL = "anthropic.claude-haiku-5-5-v1:0"
TOOL = ToolSchema("lookup", "find a city", {"type": "object", "properties": {"city": {"type": "string"}}})
FIXED = datetime(2026, 12, 27, 10, 30, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def clean_aws(monkeypatch, tmp_path):
    """No AWS setting of the machine running the tests reaches a test."""
    for name in [n for n in __import__("os").environ if n.startswith("AWS_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none-credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none-config"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")        # no test waits on a metadata service
    monkeypatch.setattr(aws, "utcnow", lambda: FIXED)


def signed(**kw):
    return BedrockConverse(region=kw.pop("region", "us-east-1"),
                           credentials=kw.pop("credentials", lambda: ("AKIDEXAMPLE", "secret-key-1")), **kw)


def llm_for(server, provider=None, **kw):
    return LLM(endpoint=server["url"], model=kw.pop("model", MODEL), provider=provider or signed(),
               max_retries=kw.pop("max_retries", 1), retry_base_delay=0.01, **kw)


def fx(name):
    return json.loads(fixture(name))


def served(body):
    return json.dumps(body).encode()


class Person(BaseModel):
    name: str
    age: int


class Node(BaseModel):
    value: int
    children: List["Node"] = []


class Wide(BaseModel):
    a: int = 0
    b: int = 0
    c: int = 0
    d: int = 0
    e: int = 0
    f: int = 0
    g: int = 0
    h: int = 0
    i: int = 0
    j: int = 0
    k: int = 0
    l: int = 0
    m: int = 0


# -- SigV4 ------------------------------------------------------------------------------------------

def test_sigv4_reproduces_the_published_get_vanilla_test_vector():
    c = AwsCredentials("AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY")
    out = sign_v4("GET", "https://example.amazonaws.com/", {}, b"", c, "us-east-1", "service",
                  datetime(2015, 8, 30, 12, 36, 0, tzinfo=timezone.utc), also_sign=())
    assert out["Authorization"] == (
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, "
        "SignedHeaders=host;x-amz-date, "
        "Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31")
    assert out["x-amz-date"] == "20150830T123600Z"


def test_sigv4_covers_the_session_token_the_content_type_the_query_and_the_body():
    c = AwsCredentials("AK", "SK", "TOKEN")
    one = sign_v4("POST", "https://h.example/a%3Ab?z=1&a=2", {"Content-Type": "application/json"}, b"{}", c,
                  "eu-west-1", "bedrock", FIXED)
    assert "SignedHeaders=content-type;host;x-amz-date;x-amz-security-token," in one["Authorization"]
    assert one["x-amz-security-token"] == "TOKEN"
    assert sign_v4("POST", "https://h.example/a%3Ab?a=2&z=1", {"Content-Type": "application/json"}, b"{}", c,
                   "eu-west-1", "bedrock", FIXED) == one                      # the query is sorted
    assert sign_v4("POST", "https://h.example/a%3Ab?z=1&a=2", {"Content-Type": "application/json"}, b"{ }", c,
                   "eu-west-1", "bedrock", FIXED)["Authorization"] != one["Authorization"]      # the body is signed
    assert sign_v4("POST", "https://h.example/a%3Ab?z=1&a=2", {"Content-Type": "application/json"}, b"{}", c,
                   "eu-west-1", "bedrock", FIXED.replace(second=1))["Authorization"] != one["Authorization"]


def test_what_is_sent_is_exactly_what_was_signed(server):
    server["answers"] = [(200, JSON, fixture("bedrock_text.json"))]
    p = signed()
    llm_for(server, p).chat([Message("user", "hi")])
    raw, got, path = server["raw"][0], server["headers"][0], server["paths"][0]
    c = AwsCredentials("AKIDEXAMPLE", "secret-key-1")
    expected = sign_v4("POST", f"{server['url']}{path}", {"Content-Type": "application/json"}, raw, c,
                       "us-east-1", "bedrock", FIXED)
    assert got["Authorization"] == expected["Authorization"] and got["x-amz-date"] == "20261227T103000Z"
    assert re.fullmatch(r"AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20261227/us-east-1/bedrock/aws4_request, "
                        r"SignedHeaders=content-type;host;x-amz-date, Signature=[0-9a-f]{64}", got["Authorization"])
    assert hashlib.sha256(raw).hexdigest() and json.loads(raw) == server["bodies"][0]


# -- address and Bedrock API key --------------------------------------------------------------------------

def test_the_model_id_is_one_encoded_path_segment_and_streaming_has_its_own_address(server):
    p = signed()
    arn = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-haiku-5-5-v1:0"
    llm = llm_for(server, p, model=arn)
    assert p.url(llm).endswith("/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Ainference-profile"
                               "%2Fus.anthropic.claude-haiku-5-5-v1%3A0/converse")
    assert p.stream_url(llm_for(server, p)).endswith(f"/model/{MODEL.replace(':', '%3A')}/converse-stream")
    server["answers"] = [(200, JSON, fixture("bedrock_text.json"))]
    llm_for(server, p).chat([Message("user", "hi")])
    assert server["paths"] == ["/model/anthropic.claude-haiku-5-5-v1%3A0/converse"]
    with pytest.raises(LLMError, match="needs model="):
        p.url(LLM(endpoint="https://x", provider=p))


def test_the_default_endpoint_comes_from_the_region_and_a_missing_region_is_an_error(monkeypatch):
    assert LLM(model="m", provider=BedrockConverse(region="eu-central-1")).endpoint == \
        "https://bedrock-runtime.eu-central-1.amazonaws.com"
    assert LLM(model="m", provider="bedrock").endpoint is None
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    assert LLM(model="m", provider="bedrock").endpoint == "https://bedrock-runtime.ap-south-1.amazonaws.com"
    monkeypatch.delenv("AWS_REGION")
    with pytest.raises(LLMError, match="needs a region"):
        get_provider("bedrock").url(LLM(model="m", provider="bedrock"))


def test_a_bedrock_api_key_is_a_bearer_token_and_nothing_is_signed(server):
    server["answers"] = [(200, JSON, fixture("bedrock_text.json"))]
    llm_for(server, BedrockConverse(), api_key="bedrock-api-key-1").chat([Message("user", "hi")])
    got = server["headers"][0]
    assert got["Authorization"] == "Bearer bedrock-api-key-1" and "x-amz-date" not in got


# -- credentials ---------------------------------------------------------------------------------------

def write(path, text):
    path.write_text(text)
    return str(path)


def test_credentials_come_from_the_environment_then_the_default_profile(monkeypatch, tmp_path):
    with pytest.raises(LLMError, match=r"no AWS credentials found; tried: .*AWS_ACCESS_KEY_ID.*profile \[default\]"):
        find_credentials()
    path = write(tmp_path / "credentials", "[default]\naws_access_key_id = FILEKEY\naws_secret_access_key = FILESECRET\n"
                 "[work]\naws_access_key_id = WORKKEY\naws_secret_access_key = WORKSECRET\naws_session_token = WORKTOKEN\n")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", path)
    assert find_credentials().access_key == "FILEKEY"
    monkeypatch.setenv("AWS_PROFILE", "work")
    assert find_credentials() == AwsCredentials("WORKKEY", "WORKSECRET", "WORKTOKEN")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ENVKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "ENVSECRET")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "ENVTOKEN")
    assert find_credentials() == AwsCredentials("ENVKEY", "ENVSECRET", "ENVTOKEN")        # env beats AWS_PROFILE
    assert find_credentials("work").access_key == "WORKKEY"                                # a named profile beats env


def test_a_half_set_environment_a_missing_profile_and_a_secretless_profile_are_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ONLYKEY")
    with pytest.raises(LLMError, match="must be set together"):
        find_credentials()
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")
    path = write(tmp_path / "credentials", "[half]\naws_access_key_id = K\n")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", path)
    with pytest.raises(LLMError, match=r"profile \[half\].*has no aws_access_key_id / aws_secret_access_key"):
        find_credentials("half")
    with pytest.raises(LLMError, match=r"profile \[nobody\].*no such profile"):
        find_credentials("nobody")
    with pytest.raises(LLMError, match="non-empty"):
        AwsCredentials("", "x")


def test_the_region_comes_from_the_argument_the_environment_or_the_profile_config(monkeypatch, tmp_path):
    assert find_region() is None and find_region("us-west-2") == "us-west-2"
    config = write(tmp_path / "config", "[default]\nregion = eu-north-1\n[profile work]\nregion = ca-central-1\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", config)
    assert find_region() == "eu-north-1" and find_region(profile="work") == "ca-central-1"
    monkeypatch.setenv("AWS_DEFAULT_REGION", "sa-east-1")
    assert find_region() == "sa-east-1"
    monkeypatch.setenv("AWS_REGION", "us-east-2")
    assert find_region() == "us-east-2" and find_region("us-west-2") == "us-west-2"


def test_a_credentials_callable_is_called_for_each_request_and_checked(server):
    calls = []

    def fresh():
        calls.append(1)
        return AwsCredentials("AK", "SK", f"T{len(calls)}")
    server["answers"] = [(200, JSON, fixture("bedrock_text.json"))] * 2
    llm = llm_for(server, signed(credentials=fresh))
    llm.chat([Message("user", "hi")])
    llm.chat([Message("user", "hi")])
    assert [h["x-amz-security-token"] for h in server["headers"]] == ["T1", "T2"]
    for bad, message in ((lambda: "x", "must return AwsCredentials"), (lambda: 5, "must return AwsCredentials")):
        with pytest.raises(LLMError, match=message):
            llm_for(server, signed(credentials=bad)).chat([Message("user", "hi")])

    def boom():
        raise RuntimeError("vault down")
    with pytest.raises(LLMError, match="credentials callable failed: RuntimeError: vault down"):
        llm_for(server, signed(credentials=boom)).chat([Message("user", "hi")])
    with pytest.raises(TypeError):
        BedrockConverse(credentials="no")


def test_secrets_never_appear_in_a_repr_or_an_error():
    c = AwsCredentials("AKEY", "TOPSECRET", "TOPTOKEN")
    assert "TOPSECRET" not in repr(c) and "TOPTOKEN" not in repr(c)
    with pytest.raises(LLMError) as info:
        find_credentials()
    assert "SECRET" not in str(info.value).replace("AWS_SECRET_ACCESS_KEY", "")


def test_an_unsigned_call_without_credentials_or_a_region_fails_before_sending(server):
    with pytest.raises(LLMError, match="no AWS credentials found"):
        llm_for(server, BedrockConverse(region="us-east-1")).chat([Message("user", "hi")])
    assert server["bodies"] == []
    with pytest.raises(LLMError, match="needs a region to sign"):
        llm_for(server, BedrockConverse(credentials=lambda: ("A", "B"))).chat([Message("user", "hi")])
    assert server["bodies"] == []


# -- request -----------------------------------------------------------------------------------------

def test_chat_sends_system_apart_merges_turns_and_names_blocks(server):
    server["answers"] = [(200, {**JSON, "x-amzn-RequestId": "req-7"}, fixture("bedrock_text.json"))]
    reply = llm_for(server).chat([Message("system", "Be brief."), Message("system", "No emoji."),
                                  Message("user", "hi"), Message("assistant", "hello"),
                                  Message("user", "a"), Message("user", "b")])
    sent = server["bodies"][0]
    assert sent["system"] == [{"text": "Be brief.\n\nNo emoji."}]
    assert sent["messages"] == [{"role": "user", "content": [{"text": "hi"}]},
                                {"role": "assistant", "content": [{"text": "hello"}]},
                                {"role": "user", "content": [{"text": "a"}, {"text": "b"}]}]
    assert "inferenceConfig" not in sent                                  # nothing is sent that was not asked
    assert reply.content == fx("bedrock_text.json")["output"]["message"]["content"][0]["text"]
    assert reply.meta["provider"] == "bedrock" and reply.meta["model"] == MODEL
    assert reply.meta["request_id"] == "req-7" and reply.meta["cache_read_tokens"] == 2
    assert reply.meta["latency_ms"] == 420 and reply.meta["stop_reason"] == "end_turn"


def test_parameters_are_routed_and_model_specific_ones_pass_through(server):
    server["answers"] = [(200, JSON, fixture("bedrock_text.json"))] * 2
    llm = llm_for(server)
    llm.chat([Message("user", "hi")], max_completion_tokens=77, stop="END", temperature=0.2, top_p=0.9,
             additionalModelRequestFields={"top_k": 200}, guardrailConfig={"guardrailIdentifier": "g", "guardrailVersion": "1"},
             serviceTier={"type": "priority"})
    llm.chat([Message("user", "hi")], max_output_tokens=55, stop=["a", "b"],
             inferenceConfig={"temperature": 0.5, "topP": 0.1}, temperature=0.9)
    first, second = server["bodies"]
    assert first["inferenceConfig"] == {"maxTokens": 77, "stopSequences": ["END"], "temperature": 0.2, "topP": 0.9}
    assert first["additionalModelRequestFields"] == {"top_k": 200} and first["serviceTier"] == {"type": "priority"}
    assert first["guardrailConfig"]["guardrailIdentifier"] == "g" and "stop" not in first
    assert second["inferenceConfig"] == {"maxTokens": 55, "stopSequences": ["a", "b"], "temperature": 0.9, "topP": 0.1}
    with pytest.raises(LLMError, match="must be dicts"):
        llm.chat([Message("user", "hi")], inferenceConfig="no")


def test_tool_calls_round_trip_as_blocks_and_a_tool_choice_is_merged(server):
    server["answers"] = [(200, JSON, fixture("bedrock_tools.json")), (200, JSON, fixture("bedrock_text.json"))]
    llm = llm_for(server)
    asked = llm.chat([Message("user", "weather?")], tools=[TOOL], toolConfig={"toolChoice": {"auto": {}}})
    assert isinstance(asked, ToolCallMessage) and asked.content == "I'll look that up."
    call = asked.tool_calls[0]
    assert (call.tool_call_id, call.tool_name, call.arguments) == ("tooluse_abc123", "lookup", {"city": "Oslo"})
    assert server["bodies"][0]["toolConfig"] == {"tools": [{"toolSpec": {
        "name": "lookup", "description": "find a city", "inputSchema": {"json": TOOL.input_schema}}}],
        "toolChoice": {"auto": {}}}
    llm.chat([Message("user", "weather?"), Message("assistant", "", tool_calls=[call]),
              Message("tool", "rain", tool_call_id="tooluse_abc123"), Message("tool", "wind", tool_call_id="tooluse_x")],
             tools=[TOOL])
    turns = server["bodies"][1]["messages"]
    assert [t["role"] for t in turns] == ["user", "assistant", "user"]
    assert turns[1]["content"] == [{"toolUse": {"toolUseId": "tooluse_abc123", "name": "lookup", "input": {"city": "Oslo"}}}]
    assert turns[2]["content"] == [{"toolResult": {"toolUseId": "tooluse_abc123", "content": [{"text": "rain"}]}},
                                   {"toolResult": {"toolUseId": "tooluse_x", "content": [{"text": "wind"}]}}]
    usage = get_provider("bedrock").parse_reply(llm, fx("bedrock_tools.json"), {})
    assert (usage.prompt_tokens, usage.completion_tokens) == (40, 18)


def test_cache_tokens_count_in_the_prompt_and_reasoning_blocks_travel_as_state(server):
    reply = get_provider("bedrock").parse_reply(llm_for(server), fx("bedrock_text.json"), {})
    assert reply.prompt_tokens == 15 and reply.completion_tokens == 3        # 13 + 2 cache reads
    server["answers"] = [(200, JSON, fixture("bedrock_reasoning_tools.json")), (200, JSON, fixture("bedrock_text.json"))]
    llm = llm_for(server)
    asked = llm.chat([Message("user", "weather?")], tools=[TOOL])
    block = fx("bedrock_reasoning_tools.json")["output"]["message"]["content"][0]
    assert asked.provider_state == [block]
    llm.chat([Message("user", "weather?"),
              Message("assistant", "", tool_calls=asked.tool_calls, provider_state=asked.provider_state),
              Message("tool", "rain", tool_call_id="tooluse_r1")], tools=[TOOL])
    assistant = server["bodies"][1]["messages"][1]["content"]
    assert assistant[0] == block and "toolUse" in assistant[1]                # the signed block first, unchanged
    plain = llm_for(server)
    server["answers"] = [(200, JSON, fixture("bedrock_reasoning.json"))]
    answered = plain.chat([Message("user", "hi")])
    assert answered.content == "Hello!" and answered.meta["reasoning_blocks"] == 2


# -- stop reasons ------------------------------------------------------------------------------------------

def test_max_tokens_and_a_guardrail_are_cuts_and_so_is_anything_unknown(server):
    server["answers"] = [(200, JSON, fixture("bedrock_incomplete.json")), (200, JSON, fixture("bedrock_guardrail.json")),
                         (200, JSON, fixture("bedrock_malformed.json"))]
    with pytest.raises(IncompleteReplyError) as cut:
        llm_for(server).chat([Message("user", "story")])
    assert cut.value.reason == "length" and cut.value.partial == "The lighthouse stood on"
    with pytest.raises(IncompleteReplyError) as blocked:
        llm_for(server).chat([Message("user", "x")])
    assert blocked.value.reason == "content_filter"
    with pytest.raises(IncompleteReplyError) as odd:
        llm_for(server).chat([Message("user", "x")])
    assert odd.value.reason == "unknown_finish:malformed_tool_use"


def test_a_reply_without_a_message_is_an_error_and_408_is_retried_only_for_bedrock(server):
    server["answers"] = [(200, JSON, b'{"message": "nope"}')]
    with pytest.raises(LLMError, match="no output message: nope"):
        llm_for(server).chat([Message("user", "x")])
    slow = (408, JSON, b'{"message": "The model timed out"}')
    server["answers"] = [slow, (200, JSON, fixture("bedrock_text.json"))]
    assert llm_for(server).chat([Message("user", "hi")]).content == "Hello there!"
    server["answers"] = [slow, (200, JSON, fixture("openai_chat_text.json"))]
    with pytest.raises(Exception, match="408"):
        llm_for(server, "openai").chat([Message("user", "hi")])


# -- structured output -------------------------------------------------------------------------------------

def agent_for(server, provider=None):
    wf = Workflow("w", memory=None)
    AgentNode(wf, "A", role="r", llm=llm_for(server, provider))
    return wf


def reply_with(text):
    body = fx("bedrock_text.json")
    body["output"]["message"]["content"] = [{"text": text}]
    return served(body)


def test_structured_output_uses_text_format_with_the_schema_as_a_string(server):
    server["answers"] = [(200, JSON, reply_with('{"name": "Ada", "age": 36}'))]
    assert agent_for(server).send("A", "who?", schema=Person).parsed == Person(name="Ada", age=36)
    sent = server["bodies"][0]["outputConfig"]["textFormat"]
    assert sent["type"] == "json_schema" and sent["structure"]["jsonSchema"]["name"] == "Person"
    schema = json.loads(sent["structure"]["jsonSchema"]["schema"])
    assert schema["additionalProperties"] is False and "toolConfig" not in server["bodies"][0]


def test_a_recursive_or_too_wide_schema_falls_back_to_a_forced_tool(server):
    body = fx("bedrock_tools.json")
    body["output"]["message"]["content"] = [{"toolUse": {"toolUseId": "t1", "name": "motif_structured_output",
                                                         "input": {"value": 1, "children": [{"value": 2}]}}}]
    server["answers"] = [(200, JSON, served(body))]
    assert agent_for(server).send("A", "tree", schema=Node).parsed == Node(value=1, children=[Node(value=2)])
    sent = server["bodies"][0]
    assert sent["toolConfig"]["toolChoice"] == {"tool": {"name": "motif_structured_output"}}
    assert "outputConfig" not in sent
    server["answers"] = [(200, JSON, served(body | {"output": {"message": {"role": "assistant", "content": [
        {"toolUse": {"toolUseId": "t", "name": "motif_structured_output", "input": {"a": 1}}}]}}}))]
    assert agent_for(server).send("A", "wide", schema=Wide).parsed.a == 1
    assert "outputConfig" not in server["bodies"][1]                          # 13 optional properties: over the limit


def test_a_schema_that_needs_the_fallback_with_the_calls_own_tools_is_an_error(server):
    with structured_scope(StructuredRequest("Node", Node.model_json_schema())):
        with pytest.raises(LLMError, match="cannot be sent to .bedrock."):
            BedrockConverse().build_request(llm_for(server), [{"role": "user", "content": "x"}], [TOOL], {})


def test_the_memory_state_key_travels_as_text_and_comes_back_as_an_object(server):
    schema = Person.model_json_schema() | {"properties": {"name": {"type": "string"}, "_motif_state": {"type": "object"}}}
    with structured_scope(StructuredRequest("Person", schema, True)):
        payload = BedrockConverse().build_request(llm_for(server), [{"role": "user", "content": "x"}], None, {})
        sent = json.loads(payload["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
        assert sent["properties"]["_motif_state"]["type"] == "string"
        body = fx("bedrock_text.json")
        body["output"]["message"]["content"] = [{"text": json.dumps({"name": "A", "_motif_state": '{"k": 1}'})}]
        reply = BedrockConverse().parse_reply(llm_for(server), body, {})
    assert json.loads(reply.text)["_motif_state"] == {"k": 1}


# -- streaming and the event stream ---------------------------------------------------------------------------

def test_the_stream_yields_text_counts_usage_and_uses_the_stream_address(server):
    server["answers"] = [(200, STREAM, fixture("bedrock_stream.bin"))]
    assert "".join(llm_for(server).stream_chat([Message("user", "hi")])) == "Hello there!"
    assert server["paths"] == ["/model/anthropic.claude-haiku-5-5-v1%3A0/converse-stream"]
    assert "Authorization" in server["headers"][0] and "stream" not in server["bodies"][0]


def test_a_cut_stream_an_exception_frame_and_a_stream_without_its_end_all_raise(server):
    server["answers"] = [(200, STREAM, fixture("bedrock_stream_incomplete.bin")),
                         (200, STREAM, fixture("bedrock_stream_exception.bin")),
                         (200, STREAM, fixture("bedrock_stream_cut.bin"))]
    got: List[str] = []
    with pytest.raises(IncompleteReplyError, match="cut the reply short"):
        for chunk in llm_for(server).stream_chat([Message("user", "hi")]):
            got.append(chunk)
    assert "".join(got) == "The lighthouse stood on"
    with pytest.raises(IncompleteReplyError, match="mid-stream: throttlingException: Too many requests"):
        list(llm_for(server).stream_chat([Message("user", "hi")]))
    with pytest.raises(IncompleteReplyError):
        list(llm_for(server).stream_chat([Message("user", "hi")]))


def test_a_corrupt_stream_is_an_error_not_a_reply(server):
    good = fixture("bedrock_stream.bin")
    flipped = bytearray(good)
    flipped[40] ^= 0xFF
    server["answers"] = [(200, STREAM, bytes(flipped)), (200, STREAM, good[:-7])]
    with pytest.raises(IncompleteReplyError, match="corrupt or was cut"):
        list(llm_for(server).stream_chat([Message("user", "hi")]))
    with pytest.raises(IncompleteReplyError, match="corrupt or was cut"):
        list(llm_for(server).stream_chat([Message("user", "hi")]))


def test_the_decoder_reads_any_chunking_and_refuses_bad_bytes():
    data = text_stream(["a", "b"])
    whole = [(h[":event-type"], json.loads(p)) for h, p in decode_events([data])]
    assert whole[0] == ("messageStart", {"role": "assistant"}) and whole[-1][0] == "metadata"
    for size in (1, 2, 5, 13, 100):
        pieces = [data[i:i + size] for i in range(0, len(data), size)]
        assert [(h[":event-type"], json.loads(p)) for h, p in decode_events(pieces)] == whole
    with pytest.raises(EventStreamError, match="prelude"):
        list(decode_events([b"\x00\x00\x00\x20\x00\x00\x00\x00\x00\x00\x00\x00"]))
    import struct
    import zlib
    for total, headers in ((0xFFFFFFF0, 0), (20, 99)):                      # valid checksum, impossible sizes
        prelude = struct.pack(">II", total, headers)
        with pytest.raises(EventStreamError, match="impossible size"):
            list(decode_events([prelude + struct.pack(">I", zlib.crc32(prelude)) + b"\x00" * 8]))
    with pytest.raises(EventStreamError, match="middle of a message"):
        list(decode_events([data[:-3]]))
    assert list(decode_events([b"", b""])) == []


def test_headers_of_every_value_type_are_read_or_skipped():
    import struct
    import zlib
    block = (b"\x01a\x00" + b"\x01b\x01" + b"\x01c\x02\x05" + b"\x01d\x03\x00\x07" + b"\x01e\x04\x00\x00\x00\x09"
             + b"\x01f\x05" + b"\x00" * 8 + b"\x01g\x06\x00\x02hi" + b"\x01h\x07\x00\x02ok" + b"\x01i\x08" + b"\x00" * 8
             + b"\x01j\x09" + b"\x00" * 16)
    total = 12 + len(block) + 2 + 4
    prelude = struct.pack(">II", total, len(block))
    body = prelude + struct.pack(">I", zlib.crc32(prelude)) + block + b"{}"
    (headers, payload), = list(decode_events([body + struct.pack(">I", zlib.crc32(body))]))
    assert headers["a"] is True and headers["b"] is False and headers["h"] == "ok" and headers["g"] == b"hi"
    assert payload == b"{}"


# -- the shared loop is unchanged for everyone else ----------------------------------------------------------------

def test_the_default_hooks_do_what_the_loop_always_did():
    class Fake:
        def iter_lines(self):
            return iter([b"a"])
    p = get_provider("openai")
    assert p.prepare(None, "u", {"a": 1}, {"h": "v"}) == ({"json": {"a": 1}}, {"h": "v"})
    assert list(p.stream_source(Fake())) == [b"a"] and p.default_endpoint() is None
    assert LLM(provider="openai").endpoint is None and LLM(provider="gemini").endpoint == \
        "https://generativelanguage.googleapis.com"
    for name in ("openai-responses", "anthropic", "azure-openai", "azure-openai-responses"):
        assert get_provider(name).default_endpoint() is None
    assert isinstance(get_provider("bedrock"), Provider) and get_provider("bedrock").carries_state
