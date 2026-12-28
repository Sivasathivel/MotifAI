"""M7b-6d-1: request id of a stream, Bedrock cache points and guardrail traces, the Azure classic form, and the
model-version rule (``LLM(model_version=)``, the served version in the run record, a note when a replay goes live
on another version)."""
from __future__ import annotations

import json
import logging

import pytest

from eventstream_util import event
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message, ToolSchema
from motif_ai.core.observability import LLMRequestEnd
from motif_ai.core.providers import AnthropicMessages, AwsCredentials, AzureOpenAIChat, AzureOpenAIResponses, BedrockConverse
from motif_ai.core.providers.bedrock import GUARDRAIL_TRACE_LIMIT
from motif_ai.core.providers.credentials import CredentialSource
from motif_ai.runtime import replay as rp
from motif_ai.runtime.provenance import ProvenanceRecorder
from test_providers import JSON, SSE, fixture, server  # noqa: F401  (the local-server fixture)

HI = [Message("user", "hi")]


class Keys(CredentialSource):
    def fetch(self):
        return AwsCredentials("AK", "SK", None), None


def bedrock(**kw):
    return BedrockConverse(region="us-east-1", source=Keys(), **kw)


# -- request id of a stream ---------------------------------------------------------------------------------------

def test_a_streamed_reply_has_the_request_id_its_provider_names(server):
    class Hook:
        ends = []

        def on_event(self, e):
            if isinstance(e, LLMRequestEnd):
                self.ends.append(e)
    hook = Hook()
    server["answers"] = [(200, {**SSE, "x-request-id": "req_openai"}, fixture("openai_chat_stream.sse"))]
    llm = LLM(endpoint=server["url"], model="m", api_key="k", observability=hook)
    assert "".join(llm.stream_chat(HI))
    assert hook.ends[0].meta["request_id"] == "req_openai"
    server["answers"] = [(200, {**SSE, "request-id": "req_anthropic"}, fixture("anthropic_stream.sse"))]
    llm = LLM(endpoint=server["url"], model="m", api_key="k", provider=AnthropicMessages(), observability=hook)
    assert "".join(llm.stream_chat(HI))
    assert hook.ends[1].meta["request_id"] == "req_anthropic"
    assert AnthropicMessages().request_id({}) is None and bedrock().request_id({"x-amzn-requestid": "r"}) == "r"


# -- Bedrock ----------------------------------------------------------------------------------------------------------

def build(provider, tools=None, system=True):
    llm = LLM(endpoint="http://x", model="m", provider=provider)
    messages = ([{"role": "system", "content": "be brief"}] if system else []) + [{"role": "user", "content": "hi"}]
    return provider.build_request(llm, messages, tools, {})


def test_cache_points_go_where_asked_and_nowhere_else():
    tool = ToolSchema("w", "d", {"type": "object", "properties": {}})
    plain = build(bedrock(), [tool])
    assert "cachePoint" not in json.dumps(plain)
    point = {"cachePoint": {"type": "default"}}
    sent = build(bedrock(cache=("system", "tools", "messages")), [tool])
    assert sent["system"][-1] == point and sent["toolConfig"]["tools"][-1] == point
    assert sent["messages"][-1]["content"][-1] == point and sent["messages"][-1]["content"][0] == {"text": "hi"}
    only = build(bedrock(cache="system"))
    assert only["system"][-1] == point and "cachePoint" not in json.dumps(only["messages"])
    assert "cachePoint" not in json.dumps(build(bedrock(cache=("system", "tools")), system=False))   # nothing there
    with pytest.raises(ValueError, match="cache= places must be among"):
        bedrock(cache=("everything",))


def test_a_guardrail_trace_is_in_the_meta_whole_or_as_a_note(server):
    trace = {"guardrail": {"inputAssessment": {"g1": {"contentPolicy": {"filters": [{"type": "HATE", "action": "BLOCKED"}]}}}}}
    body = json.loads(fixture("bedrock_text.json"))
    body["trace"] = trace
    reply = bedrock().parse_reply(LLM(endpoint="http://x", model="m"), body, {})
    assert reply.meta["guardrail"] == trace["guardrail"]
    body["trace"] = {"guardrail": {"big": "x" * (GUARDRAIL_TRACE_LIMIT + 1)}}
    note = bedrock().parse_reply(LLM(endpoint="http://x", model="m"), body, {}).meta["guardrail"]
    assert note["truncated"] is True and note["bytes"] > GUARDRAIL_TRACE_LIMIT
    body.pop("trace")
    assert "guardrail" not in bedrock().parse_reply(LLM(endpoint="http://x", model="m"), body, {}).meta


def test_a_stream_reports_its_guardrail_trace_from_the_metadata_event(server):
    body = b"".join([event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "hi"}}),
                     event("messageStop", {"stopReason": "end_turn"}),
                     event("metadata", {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
                                        "trace": {"guardrail": {"action": "NONE"}}})])
    server["answers"] = [(200, {"Content-Type": "application/vnd.amazon.eventstream",
                                "x-amzn-RequestId": "aws-req"}, body)]

    class Hook:
        ends = []

        def on_event(self, e):
            if isinstance(e, LLMRequestEnd):
                self.ends.append(e)
    hook = Hook()
    assert "".join(LLM(endpoint=server["url"], model="m", provider=bedrock(), observability=hook).stream_chat(HI)) == "hi"
    assert hook.ends[0].meta["guardrail"] == {"action": "NONE"} and hook.ends[0].meta["request_id"] == "aws-req"


# -- Azure classic form -----------------------------------------------------------------------------------------------

def test_the_classic_form_puts_the_deployment_and_version_in_the_address():
    llm = LLM(endpoint="https://res.openai.azure.com/", model="my dep", api_key="k")
    assert AzureOpenAIChat().url(llm) == "https://res.openai.azure.com/openai/v1/chat/completions"        # unchanged
    assert AzureOpenAIChat(api_version="2024-10-21").url(llm) == (
        "https://res.openai.azure.com/openai/deployments/my%20dep/chat/completions?api-version=2024-10-21")
    assert AzureOpenAIResponses(api_version="preview").url(llm) == (
        "https://res.openai.azure.com/openai/responses?api-version=preview")
    with pytest.raises(LLMError, match="pass model="):
        AzureOpenAIChat(api_version="2024-10-21").url(LLM(endpoint="https://r.openai.azure.com", api_key="k"))
    with pytest.raises(TypeError, match="api_version"):
        AzureOpenAIChat(api_version="  ")


def test_a_classic_request_is_sent_to_the_classic_address(server):
    server["answers"] = [(200, JSON, fixture("azure_chat_text.json"))]
    llm = LLM(endpoint=server["url"], model="dep", api_key="k", provider=AzureOpenAIChat(api_version="2024-10-21"))
    assert llm.chat(HI).content
    assert server["paths"] == ["/openai/deployments/dep/chat/completions?api-version=2024-10-21"]


# -- model version ----------------------------------------------------------------------------------------------------

def test_a_pinned_version_must_be_the_one_the_server_names(server):
    body = json.loads(fixture("openai_chat_text.json"))
    body["model"] = "gpt-x-2026-01-01"
    server["answers"] = [(200, JSON, json.dumps(body).encode())] * 4

    class Hook:
        ends = []

        def on_event(self, e):
            if isinstance(e, LLMRequestEnd):
                self.ends.append(e)
    hook = Hook()
    ok = LLM(endpoint=server["url"], model="gpt-x", api_key="k", model_version="gpt-x-2026-01-01", observability=hook)
    assert ok.chat(HI).content and hook.ends[0].served_model == "gpt-x-2026-01-01"
    assert LLM(endpoint=server["url"], model="gpt-x", api_key="k").chat(HI).content          # no pin: any
    with pytest.raises(LLMError, match=r"answered with model 'gpt-x-2026-01-01', but model_version='gpt-x-2025-06-01'"):
        LLM(endpoint=server["url"], model="gpt-x", api_key="k", model_version="gpt-x-2025-06-01").chat(HI)
    with pytest.raises(ValueError, match="model_version"):
        LLM(model_version=" ")


def test_a_pinned_version_is_checked_on_a_stream_too(server):
    stream = fixture("openai_chat_stream.sse").decode()
    said = json.loads(next(line[6:] for line in stream.splitlines() if line.startswith("data: {") and '"model"' in line))["model"]
    server["answers"] = [(200, SSE, stream.encode())] * 2
    assert "".join(LLM(endpoint=server["url"], model="m", api_key="k", model_version=said).stream_chat(HI))
    with pytest.raises(LLMError, match="model_version='other'"):
        list(LLM(endpoint=server["url"], model="m", api_key="k", model_version="other").stream_chat(HI))


def test_the_requests_of_a_turn_carry_the_served_version():
    op_events = (("req", 1.0, "https://api.x/v1", "gpt-x", 0),
                 ("req_end", 2.0, 0, 200, 0.5, 3, 4, "stop", False, 0.0, "gpt-x-2026-01-01"))
    (request,) = ProvenanceRecorder._requests(op_events, 0)
    assert request["served"] == "gpt-x-2026-01-01"
    old = (("req", 1.0, "https://api.x/v1", "gpt-x", 0), ("req_end", 2.0, 0, 200, 0.5, 3, 4, "stop", False, 0.0))
    assert ProvenanceRecorder._requests(old, 0)[0]["served"] == ""            # a record from before


class _Op:
    workflow, agent, service, call_id = "wf", "A", False, "c1"


def test_a_live_call_answered_by_another_version_is_noted_once(caplog):
    recorder = ProvenanceRecorder.__new__(ProvenanceRecorder)
    recorder._expected, recorder._noted, recorder.version_changes = {}, set(), []
    recorder.expect_models({("wf", "A"): "gpt-x-2025-06-01"})
    with caplog.at_level(logging.WARNING, logger="motif_ai.runtime.provenance"):
        recorder._check_version(_Op, "gpt-x-2025-06-01")                  # the same: nothing
        recorder._check_version(_Op, "")                                   # not said: nothing
        recorder._check_version(_Op, "gpt-x-2026-01-01")
        recorder._check_version(_Op, "gpt-x-2026-02-01")                  # once per agent
    assert recorder.version_changes == [{"workflow_id": "wf", "agent": "A", "recorded": "gpt-x-2025-06-01",
                                         "now": "gpt-x-2026-01-01"}]
    assert "model version changed" in caplog.text and "model_version=" in caplog.text


def test_the_recorded_versions_are_read_from_the_source_run():
    class Store:
        def iter_query(self, sql, params):
            yield {"workflow_id": "wf", "agent_id": "A",
                   "model_json": json.dumps([{"served": "v1"}, {"served": "v2"}, {"model": "x"}])}
            yield {"workflow_id": "wf", "agent_id": "B", "model_json": json.dumps([{"served": ""}])}
            yield {"workflow_id": "wf", "agent_id": "C", "model_json": None}

        def _read_text(self, *a):
            raise AssertionError

    assert rp.recorded_models(Store(), "run") == {("wf", "A"): "v2"}
