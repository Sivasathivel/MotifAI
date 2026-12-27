"""Azure OpenAI (M7b-4, FR-PRV-01, T-PRV-01): the v1 address, the two ways to authenticate, the retry hint in
milliseconds, content-filter handling, streaming, and that it is the OpenAI behaviour otherwise.  Fixtures are
'documented' until recorded (``fixtures/providers/STATUS.json``)."""
from __future__ import annotations

import json
import time

import pytest

from motif_ai import IncompleteReplyError
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message
from motif_ai.core.providers import AzureOpenAIChat, AzureOpenAIResponses, get_provider
from test_providers import JSON, SSE, fixture, server  # noqa: F401  (the local-server fixture)


def azure(server, provider="azure-openai", **kw):
    kw.setdefault("api_key", "test-key")
    return LLM(endpoint=server["url"], model="my-deployment", provider=provider,
               max_retries=kw.pop("max_retries", 1), retry_base_delay=kw.pop("retry_base_delay", 0.01), **kw)


def fx(name):
    return json.loads(fixture(name))


def chat_text():
    return fx("azure_chat_text.json")["choices"][0]["message"]["content"]


# -- address and credentials ---------------------------------------------------------------------------

def test_the_v1_address_has_no_api_version_and_the_model_is_the_deployment(server):
    server["answers"] = [(200, JSON, fixture("azure_chat_text.json")), (200, JSON, fixture("azure_responses_text.json"))]
    assert azure(server).chat([Message("user", "hi")]).content == chat_text()
    azure(server, "azure-openai-responses").chat([Message("user", "hi")])
    assert server["paths"] == ["/openai/v1/chat/completions", "/openai/v1/responses"]
    assert server["bodies"][0]["model"] == "my-deployment" and "api-version" not in server["paths"][0]


@pytest.mark.parametrize("endpoint", ["https://res.openai.azure.com", "https://res.openai.azure.com/",
                                      "https://res.openai.azure.com/openai", "https://res.openai.azure.com/openai/v1",
                                      "https://res.openai.azure.com/openai/v1/"])
def test_the_endpoint_may_be_given_as_the_docs_base_url(endpoint):
    llm = LLM(endpoint=endpoint, model="d", provider="azure-openai", api_key="k")
    assert llm.provider.url(llm) == "https://res.openai.azure.com/openai/v1/chat/completions"


def test_the_services_host_and_a_missing_endpoint():
    llm = LLM(endpoint="https://res.services.ai.azure.com/openai/v1", model="d", provider="azure-openai-responses", api_key="k")
    assert llm.provider.url(llm) == "https://res.services.ai.azure.com/openai/v1/responses"
    with pytest.raises(LLMError, match="needs the endpoint"):
        get_provider("azure-openai").url(LLM(model="d", provider="azure-openai", api_key="k"))


def test_the_key_goes_in_the_api_key_header_not_as_a_bearer_token():
    p = get_provider("azure-openai")
    hdrs = p.headers(LLM(endpoint="https://x", model="d", provider=p, api_key="k1", headers={"x-extra": "1"}))
    assert hdrs["api-key"] == "k1" and hdrs["x-extra"] == "1" and "Authorization" not in hdrs


def test_an_entra_token_provider_is_called_for_each_request_and_sent_as_bearer():
    calls = []

    def tokens():
        calls.append(1)
        return f" token-{len(calls)} "
    p = AzureOpenAIChat(token_provider=tokens)
    llm = LLM(endpoint="https://x", model="d", provider=p)
    assert p.headers(llm)["Authorization"] == "Bearer token-1" and "api-key" not in p.headers(llm)
    assert len(calls) == 2


def test_credentials_are_checked_before_anything_is_sent():
    llm = lambda p, **kw: LLM(endpoint="https://x", model="d", provider=p, **kw)          # noqa: E731
    both = AzureOpenAIChat(token_provider=lambda: "t")
    with pytest.raises(LLMError, match="not both"):
        both.headers(llm(both, api_key="k"))
    with pytest.raises(LLMError, match="needs credentials"):
        get_provider("azure-openai").headers(llm("azure-openai"))
    given = llm("azure-openai", headers={"Authorization": "Bearer mine"})
    assert get_provider("azure-openai").headers(given)["Authorization"] == "Bearer mine"
    for bad in (lambda: "", lambda: 5):
        p = AzureOpenAIChat(token_provider=bad)
        with pytest.raises(LLMError, match="returned no token"):
            p.headers(llm(p))

    def boom():
        raise RuntimeError("no network")
    p = AzureOpenAIChat(token_provider=boom)
    with pytest.raises(LLMError, match="token_provider failed: RuntimeError: no network"):
        p.headers(llm(p))
    with pytest.raises(TypeError):
        AzureOpenAIChat(token_provider="not callable")


# -- retry hint ----------------------------------------------------------------------------------------

def test_retry_after_ms_is_the_wait_and_other_providers_do_not_read_it(server):
    slow = (429, {**JSON, "retry-after-ms": "20"}, b'{"error": {"code": "429", "message": "slow down"}}')
    server["answers"] = [slow, (200, JSON, fixture("azure_chat_text.json"))]
    started = time.perf_counter()
    assert azure(server, retry_base_delay=30).chat([Message("user", "hi")]).content == chat_text()
    assert time.perf_counter() - started < 5                         # not the 30 s of the back-off
    p = get_provider("azure-openai")
    assert p.retry_after({"retry-after-ms": "1500"}) == 1.5 and p.retry_after({"Retry-After": "3"}) == 3.0
    assert p.retry_after({"retry-after-ms": "soon", "Retry-After": "2"}) == 2.0 and p.retry_after({}) is None
    assert get_provider("openai").retry_after({"retry-after-ms": "1500"}) is None


def test_the_standard_retry_after_ignores_an_http_date():
    p = get_provider("openai")
    assert p.retry_after({"Retry-After": "7"}) == 7.0 and p.retry_after({"Retry-After": "-3"}) == 0.0
    assert p.retry_after({"retry-after": "4"}) == 4.0                  # a plain dict, any case
    assert p.retry_after({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}) is None and p.retry_after(None) is None


# -- content filter ------------------------------------------------------------------------------------

def test_an_unfiltered_reply_gets_no_filter_meta_and_a_filtered_one_says_what_fired(server):
    llm = azure(server)
    plain = get_provider("azure-openai").parse_reply(llm, fx("azure_chat_text.json"), {})
    assert "content_filter" not in plain.meta and plain.meta["provider"] == "azure-openai"
    cut = get_provider("azure-openai").parse_reply(llm, fx("azure_chat_filtered.json"), {})
    assert cut.finish_reason == "content_filter"
    assert cut.meta["content_filter"]["completion"]["hate"] == {"filtered": True, "severity": "medium"}
    assert "prompt" not in cut.meta["content_filter"]
    server["answers"] = [(200, JSON, fixture("azure_chat_filtered.json"))]
    with pytest.raises(IncompleteReplyError) as info:
        llm.chat([Message("user", "x")])
    assert info.value.reason == "content_filter"


def test_a_filtered_prompt_is_an_error_naming_the_category_and_is_not_retried(server):
    server["answers"] = [(400, JSON, fixture("azure_chat_prompt_filtered.json"))]
    with pytest.raises(Exception, match=r"content management policy.*violence \(high\)") as info:
        azure(server, max_retries=3).chat([Message("user", "x")])
    assert len(server["bodies"]) == 1 and "400" in str(info.value)
    body = {"error": {"code": "content_filter", "message": "filtered"}}
    assert get_provider("azure-openai").error_detail(body) == "filtered"
    assert get_provider("azure-openai").error_detail({"error": {"code": "other"}}) is None
    assert get_provider("azure-openai").error_detail("not a dict") is None


# -- streaming -----------------------------------------------------------------------------------------

def test_the_stream_skips_the_filter_chunk_and_asks_for_usage(server):
    server["answers"] = [(200, SSE, fixture("azure_chat_stream.sse")), (200, SSE, fixture("azure_chat_stream.sse"))]
    assert "".join(azure(server).stream_chat([Message("user", "hi")])) == "Hello there!"
    assert server["bodies"][0]["stream_options"] == {"include_usage": True}
    list(azure(server, stream_usage=False).stream_chat([Message("user", "hi")]))
    assert "stream_options" not in server["bodies"][1]


# -- Responses -----------------------------------------------------------------------------------------

def test_responses_read_and_stream_like_openai(server):
    body = fx("azure_responses_text.json")
    text = "".join(c["text"] for i in body["output"] if i["type"] == "message" for c in i["content"])
    server["answers"] = [(200, JSON, fixture("azure_responses_text.json")), (200, SSE, fixture("azure_responses_stream.sse"))]
    llm = azure(server, "azure-openai-responses")
    assert llm.chat([Message("user", "hi")]).content == text
    assert server["bodies"][0]["store"] is False
    assert "".join(llm.stream_chat([Message("user", "hi")])) == text
    assert llm.provider.name == "azure-openai-responses" and llm.provider.carries_state


@pytest.mark.parametrize("kind", ["server_error", "too_many_requests", "forbidden", "user_error", "error", "response.failed"])
def test_a_failure_event_inside_a_200_stream_raises(server, kind):
    event = {"type": kind, "error": {"message": "boom"}}
    server["answers"] = [(200, SSE, ("data: " + json.dumps(event) + "\n\n").encode())]
    with pytest.raises(IncompleteReplyError, match="mid-stream"):
        list(azure(server, "azure-openai-responses").stream_chat([Message("user", "hi")]))
    assert "server_error" not in get_provider("openai-responses").error_events


def test_the_openai_requests_are_unchanged_on_azure():
    llm = lambda p: LLM(endpoint="https://x", model="d", provider=p, api_key="k")            # noqa: E731
    messages = [{"role": "user", "content": "hi"}]
    assert (get_provider("azure-openai").build_request(llm("azure-openai"), messages, None, {"max_completion_tokens": 9})
            == get_provider("openai").build_request(llm("openai"), messages, None, {"max_completion_tokens": 9}))
    assert (get_provider("azure-openai-responses").build_request(llm("azure-openai-responses"), messages, None, {"max_tokens": 9})
            == get_provider("openai-responses").build_request(llm("openai-responses"), messages, None, {"max_tokens": 9}))
    assert isinstance(get_provider("azure-openai-responses"), AzureOpenAIResponses)
