"""Azure managed identity tokens (M7b-5b-3): App Service and virtual machine identities, the chain, caching and
hardening, and the token as an Azure OpenAI ``token_provider``.  Local fake services only (RG-1 for live checks)."""
from __future__ import annotations

import threading
from urllib.parse import parse_qs

import pytest

from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message
from motif_ai.core.providers import AzureOpenAIChat, azure_managed_identity, credentials
from motif_ai.core.providers.azurecreds import AppServiceSource, AzureCredentialChain, ImdsSource
from motif_ai.core.providers.credentials import SourceUnavailable
from credservice import svc  # noqa: F401  (the fake credential service)
from test_providers import JSON, fixture, server  # noqa: F401

NOW = 1_800_000_000.0
clock = [NOW]
PATH = "/metadata/identity/oauth2/token"


@pytest.fixture(autouse=True)
def clock_fixed(monkeypatch):
    monkeypatch.setattr(credentials, "now", lambda: clock[0])
    clock[0] = NOW


def reply(token="eyJ.tok", **fields):
    return (200, JSON, {"access_token": token, "expires_in": "3599", "token_type": "Bearer", **fields})


def query(call):
    return {k: v[0] for k, v in parse_qs(call["query"]).items()}


def test_app_service_identity_sends_its_header_and_the_resource(svc):
    svc.routes[("GET", "/msi/token")] = reply("eyJ.app")
    env = {"IDENTITY_ENDPOINT": svc.url + "/msi/token", "IDENTITY_HEADER": "hdr-secret"}
    source = AppServiceSource(environ=env)
    assert source.available() and source.get() == "eyJ.app" and source.get() == "eyJ.app" and len(svc.calls) == 1
    call = svc.calls[0]
    assert call["headers"]["x-identity-header"] == "hdr-secret"
    assert query(call) == {"api-version": "2019-08-01", "resource": "https://cognitiveservices.azure.com"}
    AppServiceSource(client_id="uami-1", resource="https://other.example", environ=env).get()
    assert query(svc.calls[1])["client_id"] == "uami-1" and query(svc.calls[1])["resource"] == "https://other.example"
    assert not AppServiceSource(environ={}).available()


def test_the_identity_endpoint_must_be_https_or_local(svc):
    for bad in ("http://evil.example/msi", "ftp://127.0.0.1/x", "file:///x"):
        with pytest.raises(LLMError, match="neither https nor a local address"):
            AppServiceSource(environ={"IDENTITY_ENDPOINT": bad, "IDENTITY_HEADER": "h"}).get()
    assert svc.calls == []


def test_the_vm_identity_asks_the_metadata_service_with_its_header(svc):
    svc.routes[("GET", PATH)] = reply("eyJ.vm")
    source = ImdsSource(client_id="cid", endpoint=svc.url + PATH)
    assert source.get() == "eyJ.vm"
    assert svc.calls[0]["headers"]["metadata"] == "true"
    assert query(svc.calls[0]) == {"api-version": "2018-02-01", "resource": "https://cognitiveservices.azure.com",
                                   "client_id": "cid"}


def test_the_token_is_cached_until_shortly_before_expiry_and_one_without_expiry_is_not(svc):
    svc.routes[("GET", PATH)] = [reply("t1"), reply("t2"), reply("t3", expires_in=None, expires_on=None),
                                 reply("t4", expires_in=None, expires_on=None)]
    source = ImdsSource(endpoint=svc.url + PATH)
    assert source.get() == "t1" and source.get() == "t1"
    clock[0] = NOW + 3599 - 100
    assert source.get() == "t2"
    clock[0] = NOW + 7200
    assert source.get() == "t3" and source.get() == "t4"                  # no expiry, so asked again each time
    svc.routes[("GET", PATH)] = reply("t5", expires_in=None, expires_on=str(NOW + 7200 + 3000))
    clock[0] = NOW + 7300
    assert source.get() == "t5" and source.get() == "t5"                  # an epoch expires_on is read


def test_a_missing_identity_is_unavailable_and_every_other_failure_is_an_error_without_secrets(svc):
    svc.routes[("GET", PATH)] = (400, JSON, {"error": "invalid_request", "error_description": "SECRETTEXT"})
    with pytest.raises(SourceUnavailable, match="no managed identity"):
        ImdsSource(client_id="x", endpoint=svc.url + PATH).fetch()
    with pytest.raises(SourceUnavailable, match="not reachable"):
        ImdsSource(endpoint="http://127.0.0.1:1" + PATH, timeout=0.3).fetch()
    svc.routes[("GET", PATH)] = (500, JSON, {"error": "server_error", "error_description": "SECRETTEXT"})
    with pytest.raises(LLMError, match=r"refused the request \(HTTP 500, server_error\)") as info:
        ImdsSource(endpoint=svc.url + PATH).fetch()
    assert "SECRETTEXT" not in str(info.value)
    svc.routes[("GET", PATH)] = (200, JSON, {"token_type": "Bearer"})
    with pytest.raises(LLMError, match="refused the request"):
        ImdsSource(endpoint=svc.url + PATH).fetch()
    svc.routes[("GET", PATH)] = (200, {}, b"<html>")
    with pytest.raises(LLMError, match="without JSON"):
        ImdsSource(endpoint=svc.url + PATH).fetch()
    with pytest.raises(ValueError):
        ImdsSource(resource="http://not-https")


def test_the_chain_prefers_app_service_and_says_what_it_tried_when_nothing_applies(svc, monkeypatch):
    svc.routes[("GET", "/msi")] = reply("eyJ.app")
    chain = AzureCredentialChain.default(environ={"IDENTITY_ENDPOINT": svc.url + "/msi", "IDENTITY_HEADER": "h"})
    assert chain.get() == "eyJ.app" and [type(s).__name__ for s in chain.sources] == ["AppServiceSource", "ImdsSource"]
    chain = AzureCredentialChain.default(environ={})
    chain.sources[1].endpoint, chain.sources[1].timeout = "http://127.0.0.1:1" + PATH, 0.3
    with pytest.raises(LLMError, match=r"no Azure managed identity found; tried: App Service managed identity "
                                       r"\(IDENTITY_ENDPOINT / IDENTITY_HEADER not set\); Azure instance metadata .*not reachable.*"
                                       r"\. Run on Azure"):
        chain.get()
    broken = AzureCredentialChain.default(environ={"IDENTITY_ENDPOINT": svc.url + "/none", "IDENTITY_HEADER": "h"})
    with pytest.raises(LLMError, match="App Service identity endpoint answered HTTP 404"):
        broken.get()                                                  # applies but fails: never another identity


def test_a_burst_of_callers_shares_one_token_call(svc):
    svc.delay = 0.2
    svc.routes[("GET", PATH)] = reply("shared")
    source = ImdsSource(endpoint=svc.url + PATH)
    out = []
    threads = [threading.Thread(target=lambda: out.append(source.get())) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert out == ["shared"] * 8 and len(svc.calls) == 1


def test_it_is_a_token_provider_for_azure_openai(svc, server):
    svc.routes[("GET", "/msi")] = reply("eyJ.azure")
    provider = AzureOpenAIChat(token_provider=azure_managed_identity(
        environ={"IDENTITY_ENDPOINT": svc.url + "/msi", "IDENTITY_HEADER": "h"}))
    server["answers"] = [(200, JSON, fixture("azure_chat_text.json"))] * 2
    llm = LLM(endpoint=server["url"], model="my-deployment", provider=provider)
    llm.chat([Message("user", "hi")])
    llm.chat([Message("user", "hi")])
    assert all(h["Authorization"] == "Bearer eyJ.azure" for h in server["headers"]) and len(svc.calls) == 1
