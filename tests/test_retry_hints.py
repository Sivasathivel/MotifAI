"""Retry reliability (M7b-6b, FR-PRV-01): hints from the error body (Google) and ``x-should-retry`` (Anthropic), a cap on
how long a server may make us wait, advice in the errors, and a fresh token and signature for every attempt."""
from __future__ import annotations

import json

import pytest
import requests

from motif_ai.core.llm import LLM, Message
from motif_ai.core.observability import LLMRetry
from motif_ai.core.providers import AnthropicMessages, BedrockConverse, Gemini, OpenAIChat, Provider
from motif_ai.core.providers.credentials import CredentialSource
from test_providers import JSON, fixture, server  # noqa: F401  (the local-server fixture)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr("motif_ai.core.llm.time.sleep", slept.append)
    return slept


class Events:
    def __init__(self):
        self.retries = []

    def on_event(self, event):
        if isinstance(event, LLMRetry):
            self.retries.append(event)


def limited(retry_after=None, body=None, status=429):
    headers = dict(JSON)
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return (status, headers, json.dumps(body or {"error": {"message": "slow down"}}).encode())


def llm(server, provider, events=None, **kw):
    return LLM(endpoint=server["url"], model="m", provider=provider, api_key="k", max_retries=kw.pop("max_retries", 2),
               retry_base_delay=kw.pop("retry_base_delay", 1.0), observability=events, **kw)


def test_a_header_hint_is_waited_for_and_reported_as_the_servers(server, no_sleep):
    events = Events()
    server["answers"] = [limited(retry_after=7), (200, JSON, fixture("openai_chat_text.json"))]
    assert llm(server, OpenAIChat(), events).chat([Message("user", "hi")]).content
    assert no_sleep == [7.0]
    assert (events.retries[0].hint_source, events.retries[0].hint_s, events.retries[0].delay_s) == ("header", 7.0, 7.0)


def test_without_a_hint_our_own_backoff_is_used_and_says_so(server, no_sleep):
    events = Events()
    server["answers"] = [limited(), limited(), (200, JSON, fixture("openai_chat_text.json"))]
    llm(server, OpenAIChat(), events, retry_base_delay=0.5).chat([Message("user", "hi")])
    assert no_sleep == [0.5, 1.0] and [r.hint_source for r in events.retries] == ["backoff", "backoff"]


def test_google_puts_the_wait_in_the_body(server, no_sleep):
    body = {"error": {"code": 429, "message": "quota", "details": [
        {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "RATE"},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3.5s"}]}}
    events = Events()
    server["answers"] = [limited(body=body), (200, JSON, fixture("gemini_text.json"))]
    client = LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=Gemini(), api_key="k", observability=events,
                 max_retries=1)
    assert client.chat([Message("user", "hi")]).content
    assert no_sleep == [3.5] and events.retries[0].hint_source == "body"
    bad = {"error": {"details": [{"@type": "x.RetryInfo", "retryDelay": "soon"}]}}
    server["answers"] = [limited(retry_after=2, body=bad), (200, JSON, fixture("gemini_text.json"))]
    no_sleep.clear()
    client.chat([Message("user", "hi")])
    assert no_sleep == [2.0]                                  # an unreadable body hint: the header, else backoff


def test_a_wait_over_the_cap_is_not_waited_for_and_the_error_says_what_to_do(server, no_sleep):
    server["answers"] = [limited(retry_after=86400)]
    with pytest.raises(requests.HTTPError, match=r"asked to wait 86400 s, over retry_max_delay=60 s: not waiting; raise "
                                                 r"retry_max_delay"):
        llm(server, OpenAIChat()).chat([Message("user", "hi")])
    assert no_sleep == [] and len(server["bodies"]) == 1
    server["answers"] = [limited(retry_after=90), (200, JSON, fixture("openai_chat_text.json"))]
    assert llm(server, OpenAIChat(), retry_max_delay=120).chat([Message("user", "hi")]).content and no_sleep == [90.0]
    with pytest.raises(ValueError, match="retry_max_delay"):
        LLM(retry_max_delay=-1)


def test_anthropic_x_should_retry_stops_a_500_and_lets_a_409_be_repeated(server, no_sleep):
    headers = dict(JSON)
    server["answers"] = [(500, {**headers, "x-should-retry": "false"}, b'{"error": {"message": "broken"}}')]
    with pytest.raises(requests.HTTPError, match=r"API error 500: broken \(the server said not to retry\)"):
        llm(server, AnthropicMessages()).chat([Message("user", "hi")])
    assert len(server["bodies"]) == 1
    server["answers"] = [(409, {**headers, "x-should-retry": "true"}, b'{"error": {"message": "conflict"}}'),
                         (200, JSON, fixture("anthropic_text.json"))]
    assert llm(server, AnthropicMessages()).chat([Message("user", "hi")]).content
    server["answers"] = [(500, JSON, b'{"error": {"message": "x"}}'), (200, JSON, fixture("anthropic_text.json"))]
    assert llm(server, AnthropicMessages()).chat([Message("user", "hi")]).content          # no header: as before


def test_retries_running_out_say_how_to_get_more_and_ordinary_errors_say_nothing_extra(server):
    server["answers"] = [limited(), limited()]
    with pytest.raises(requests.HTTPError, match=r"gave up after 2 attempts; raise max_retries or retry_base_delay, or put "
                                                 r"this LLM in an LLMPool"):
        llm(server, OpenAIChat(), max_retries=1).chat([Message("user", "hi")])
    server["answers"] = [(400, JSON, b'{"error": {"message": "bad request"}}')]
    with pytest.raises(requests.HTTPError) as info:
        llm(server, OpenAIChat()).chat([Message("user", "hi")])
    assert str(info.value) == "API error 400: bad request"


def test_a_wait_given_only_in_words_is_not_read_and_the_error_says_so(server, no_sleep):
    prose = {"error": {"message": "Rate limit reached. Please try again in 6m0s."}}
    server["answers"] = [limited(body=prose), (200, JSON, fixture("openai_chat_text.json"))]
    events = Events()
    llm(server, OpenAIChat(), events).chat([Message("user", "hi")])
    assert no_sleep == [1.0] and events.retries[0].hint_source == "backoff"
    server["answers"] = [limited(body=prose)] * 2
    with pytest.raises(requests.HTTPError, match="asks for a wait in words only; MotifAI does not read those"):
        llm(server, OpenAIChat(), max_retries=1).chat([Message("user", "hi")])


def test_a_provider_written_before_the_hooks_keeps_working(server, no_sleep):
    class Old(OpenAIChat):
        def retry_after(self, headers):
            return 4.0
    server["answers"] = [limited(), (200, JSON, fixture("openai_chat_text.json"))]
    llm(server, Old()).chat([Message("user", "hi")])
    assert no_sleep == [4.0]


class Rotating(CredentialSource):
    """A token that is different each time it is asked for."""
    name = "rotating"

    def __init__(self):
        super().__init__()
        self.count = 0

    def fetch(self):
        self.count += 1
        return f"token-{self.count}", None


def test_every_attempt_gets_its_own_token_and_signature(server):
    from motif_ai.core.providers import VertexGemini
    source = Rotating()
    provider = VertexGemini(project="p", location="global", source=source)
    server["answers"] = [limited(), (200, JSON, fixture("gemini_text.json"))]
    LLM(endpoint=server["url"], model="gemini-2.5-flash", provider=provider, retry_base_delay=0.0).chat([Message("user", "hi")])
    assert [h["Authorization"] for h in server["headers"]] == ["Bearer token-1", "Bearer token-2"]
    from motif_ai.core.providers.aws import AwsCredentials
    class Keys(CredentialSource):
        def fetch(self):
            return AwsCredentials("AK", "SK", None), None
    server["answers"] = [limited(), (200, JSON, fixture("bedrock_text.json"))]
    server["headers"].clear()
    LLM(endpoint=server["url"], model="m", provider=BedrockConverse(region="us-east-1", source=Keys()),
        retry_base_delay=0.0).chat([Message("user", "hi")])
    assert len(server["headers"]) == 2 and all("Credential=AK/" in h["Authorization"] for h in server["headers"])
    assert isinstance(provider, Provider)


def test_a_stream_retries_with_the_same_hints(server, no_sleep):
    from test_providers import SSE
    server["answers"] = [limited(retry_after=3), (200, SSE, fixture("openai_chat_stream.sse"))]
    assert "".join(llm(server, OpenAIChat()).stream_chat([Message("user", "hi")]))
    assert no_sleep == [3.0]
    server["answers"] = [limited(retry_after=9999)]
    with pytest.raises(requests.HTTPError, match="over retry_max_delay"):
        list(llm(server, OpenAIChat()).stream_chat([Message("user", "hi")]))
