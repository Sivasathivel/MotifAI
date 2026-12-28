"""Vertex AI (M7b-5b-2, FR-PRV-01): the Gemini format at the Vertex address with an OAuth token.  The format
itself is tested in ``test_provider_gemini``; here only what differs."""
from __future__ import annotations

import pytest

from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message
from motif_ai.core.providers import Gemini, Provider, VertexGemini, get_provider
from motif_ai.core.providers.credentials import CredentialSource
from motif_ai.core.providers.googlecreds import GoogleCredentialChain
from test_providers import JSON, SSE, fixture, server  # noqa: F401


class Token(CredentialSource):
    name = "test token"
    cache = True

    def __init__(self, value="ya29.test"):
        super().__init__()
        self.value, self.count = value, 0

    def fetch(self):
        self.count += 1
        return self.value, None


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    import os
    for name in [n for n in os.environ if n.startswith(("GOOGLE_", "GCLOUD_"))]:
        monkeypatch.delenv(name)


def vertex(server, source=None, **kw):
    provider = VertexGemini(project=kw.pop("project", "my-proj"), location=kw.pop("location", "us-central1"),
                            source=source or Token())
    return LLM(endpoint=server["url"], model=kw.pop("model", "gemini-2.5-flash"), provider=provider,
               max_retries=1, retry_base_delay=0.01, **kw)


def test_it_is_a_gemini_and_a_provider_and_is_registered():
    assert isinstance(get_provider("vertex"), Gemini) and isinstance(get_provider("vertex"), Provider)
    assert VertexGemini.name == "vertex" and get_provider("gemini").name == "gemini"


def test_the_request_goes_to_the_project_and_location_with_a_bearer_token(server):
    server["answers"] = [(200, JSON, fixture("gemini_text.json"))]
    reply = vertex(server).chat([Message("user", "hi")])
    assert reply
    assert server["paths"] == ["/v1/projects/my-proj/locations/us-central1/publishers/google/models/gemini-2.5-flash:generateContent"]
    sent = server["headers"][0]
    assert sent["Authorization"] == "Bearer ya29.test" and "x-goog-api-key" not in {k.lower() for k in sent}
    assert server["bodies"][0]["contents"][0]["parts"][0]["text"] == "hi"           # the Gemini body, unchanged


def test_streaming_uses_the_stream_address(server):
    server["answers"] = [(200, SSE, fixture("gemini_stream.sse"))]
    assert "".join(vertex(server).stream_chat([Message("user", "hi")]))
    assert server["paths"][0].endswith("/gemini-2.5-flash:streamGenerateContent?alt=sse")


def test_an_api_key_is_a_token_given_by_the_caller_and_the_chain_is_not_touched(server):
    source = Token()
    server["answers"] = [(200, JSON, fixture("gemini_text.json"))]
    vertex(server, source=source, api_key="my-own-token").chat([Message("user", "hi")])
    assert server["headers"][0]["Authorization"] == "Bearer my-own-token" and source.count == 0


def test_the_token_is_fetched_once_and_cached_across_calls(server):
    source = Token()
    server["answers"] = [(200, JSON, fixture("gemini_text.json"))] * 3
    llm = vertex(server, source=source)
    for _ in range(3):
        llm.chat([Message("user", "hi")])
    assert source.count == 1


def test_the_global_location_and_the_regional_default_hosts():
    assert VertexGemini(project="p", location="global").default_endpoint() == "https://aiplatform.googleapis.com"
    assert VertexGemini(project="p", location="europe-west4").default_endpoint() == \
        "https://europe-west4-aiplatform.googleapis.com"
    llm = LLM(model="gemini-2.5-flash", provider=VertexGemini(project="p", location="global", source=Token()))
    assert llm.provider.url(llm) == "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google/models/gemini-2.5-flash:generateContent"


def test_project_and_location_come_from_the_environment_and_are_never_guessed(monkeypatch, server):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "env-proj")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "asia-east1")
    server["answers"] = [(200, JSON, fixture("gemini_text.json"))]
    LLM(endpoint=server["url"], model="gemini-2.5-flash",
        provider=VertexGemini(source=Token())).chat([Message("user", "hi")])
    assert "/projects/env-proj/locations/asia-east1/" in server["paths"][0]
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION")
    with pytest.raises(LLMError, match="needs a location"):
        LLM(model="gemini-2.5-flash", provider=VertexGemini(project="p", source=Token()))
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT")
    llm = LLM(endpoint="http://x", model="gemini-2.5-flash", provider=VertexGemini(location="global", source=Token()))
    with pytest.raises(LLMError, match="needs a project"):
        llm.provider.url(llm)


def test_a_project_or_model_that_could_change_the_address_is_refused(server):
    llm = LLM(endpoint="http://x", model="gemini-2.5-flash",
              provider=VertexGemini(project="a/../b", location="global", source=Token()))
    with pytest.raises(LLMError, match="not a project id"):
        llm.provider.url(llm)
    with pytest.raises(LLMError, match="not a Gemini model id"):
        vertex(server, model="x/../y").provider.url(vertex(server, model="x/../y"))
    with pytest.raises(TypeError):
        VertexGemini(source="no")


def test_the_project_of_a_service_account_key_is_used_when_none_is_given(tmp_path, monkeypatch):
    import json
    path = tmp_path / "k.json"
    path.write_text(json.dumps({"type": "service_account", "project_id": "from-key", "client_email": "a@b",
                                "private_key": "x"}))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    llm = LLM(endpoint="http://x", model="gemini-2.5-flash", provider=VertexGemini(location="global"))
    assert "/projects/from-key/" in llm.provider.url(llm)
    assert isinstance(llm.provider._chain(), GoogleCredentialChain)
