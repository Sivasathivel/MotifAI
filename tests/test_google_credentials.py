"""Google credentials for Vertex AI (M7b-5b-2): service account key (RS256 JWT), authorized user, the gcloud file,
the metadata server, the chain that orders them, and the hardening of the token calls.  Local fake services only
(live checks are RG-1 in spec §22A)."""
from __future__ import annotations

import base64
import json
import threading

import pytest

from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers import credentials
from motif_ai.core.providers.credentials import SourceUnavailable
from motif_ai.core.providers.googlecreds import (AuthorizedUserSource, FileSource, GoogleCredentialChain,
                                                 MetadataSource, ServiceAccountSource, find_access_token,
                                                 gcloud_file)
from credservice import svc  # noqa: F401  (the fake credential service)
from test_providers import JSON

NOW = 1_800_000_000.0
clock = [NOW]


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    import os
    for name in [n for n in os.environ if n.startswith(("GOOGLE_", "GCE_", "GCLOUD_", "CLOUDSDK_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path / "gcloud"))
    monkeypatch.setenv("GCE_METADATA_HOST", "127.0.0.1:1")               # nothing listens: the server is absent
    monkeypatch.setattr(credentials, "now", lambda: clock[0])
    clock[0] = NOW


def token_reply(token="ya29.tok", expires_in=3599):
    return (200, JSON, {"access_token": token, "expires_in": expires_in, "token_type": "Bearer"})


def rsa_key():
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    return key, pem


def unb64(part):
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def form(call):
    from urllib.parse import parse_qs
    return {k: v[0] for k, v in parse_qs(call["body"].decode()).items()}


def service_account(svc, pem, **extra):
    return {"type": "service_account", "client_email": "bot@proj.iam.gserviceaccount.com", "private_key": pem,
            "project_id": "proj-1", "token_uri": svc.url + "/token", **extra}


def test_a_service_account_key_signs_a_jwt_the_token_service_can_verify(svc):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    key, pem = rsa_key()
    svc.routes[("POST", "/token")] = token_reply("ya29.sa")
    source = ServiceAccountSource(service_account(svc, pem))
    assert source.get() == "ya29.sa" and source.get() == "ya29.sa" and len(svc.calls) == 1      # cached
    sent = form(svc.calls[0])
    assert sent["grant_type"] == "urn:ietf:params:oauth:grant-type:jwt-bearer"
    head, claims, signature = sent["assertion"].split(".")
    assert json.loads(unb64(head)) == {"alg": "RS256", "typ": "JWT"}
    body = json.loads(unb64(claims))
    assert body == {"iss": "bot@proj.iam.gserviceaccount.com", "scope": "https://www.googleapis.com/auth/cloud-platform",
                    "aud": svc.url + "/token", "iat": int(NOW), "exp": int(NOW) + 3600}
    key.public_key().verify(unb64(signature), f"{head}.{claims}".encode(), padding.PKCS1v15(), hashes.SHA256())
    assert source.project() == "proj-1"
    clock[0] = NOW + 3599 - 100                                           # inside the refresh margin
    svc.routes[("POST", "/token")] = token_reply("ya29.sa2")
    assert source.get() == "ya29.sa2"


def test_a_bad_service_account_key_is_refused_without_showing_it(svc):
    _, pem = rsa_key()
    with pytest.raises(LLMError, match="no client_email or private_key"):
        ServiceAccountSource({"type": "service_account"}).get()
    with pytest.raises(LLMError, match=r"private_key cannot be used") as info:
        ServiceAccountSource(service_account(svc, "-----BEGIN PRIVATE KEY-----\nSECRETBITS\n-----END PRIVATE KEY-----")).get()
    assert "SECRETBITS" not in str(info.value)
    with pytest.raises(LLMError, match="token_uri that is not https"):
        ServiceAccountSource(service_account(svc, pem, token_uri="http://evil.example/token")).get()
    svc.routes[("POST", "/token")] = (400, JSON, {"error": "invalid_grant", "error_description": "SECRETTEXT"})
    with pytest.raises(LLMError, match=r"refused the request \(HTTP 400, invalid_grant\)") as err:
        ServiceAccountSource(service_account(svc, pem)).get()
    assert "SECRETTEXT" not in str(err.value) and pem[40:60] not in str(err.value)


def test_without_the_cryptography_package_the_error_says_what_to_install(svc, monkeypatch):
    import sys
    for name in [n for n in sys.modules if n.startswith("cryptography")]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "cryptography", None)
    with pytest.raises(LLMError, match="pip install cryptography"):
        ServiceAccountSource({"client_email": "a@b", "private_key": "x", "token_uri": svc.url + "/t"}).get()


def test_an_authorized_user_file_refreshes_with_its_refresh_token(svc):
    svc.routes[("POST", "/token")] = token_reply("ya29.user")
    info = {"type": "authorized_user", "client_id": "cid", "client_secret": "csec", "refresh_token": "rtok",
            "token_uri": svc.url + "/token", "quota_project_id": "quota-proj"}
    source = AuthorizedUserSource(info)
    assert source.get() == "ya29.user" and source.project() == "quota-proj"
    assert form(svc.calls[0]) == {"client_id": "cid", "client_secret": "csec", "refresh_token": "rtok",
                                  "grant_type": "refresh_token"}
    with pytest.raises(LLMError, match="no client_secret, refresh_token"):
        AuthorizedUserSource({"client_id": "x"}).get()


def test_the_metadata_server_is_asked_with_its_header_and_absence_is_not_an_error(svc, monkeypatch):
    svc.routes[("GET", "/computeMetadata/v1/instance/service-accounts/default/token")] = token_reply("ya29.meta")
    monkeypatch.setenv("GCE_METADATA_HOST", svc.url[len("http://"):])
    assert MetadataSource().get() == "ya29.meta"
    assert svc.calls[0]["headers"]["metadata-flavor"] == "Google"
    svc.routes[("GET", "/computeMetadata/v1/instance/service-accounts/default/token")] = (404, {}, b"")
    with pytest.raises(SourceUnavailable, match="no default service account"):
        MetadataSource().fetch()
    monkeypatch.setenv("GCE_METADATA_HOST", "127.0.0.1:1")
    with pytest.raises(SourceUnavailable, match="not reachable"):
        MetadataSource(timeout=0.3).fetch()
    svc.routes[("GET", "/computeMetadata/v1/instance/service-accounts/default/token")] = (500, {}, b"boom")
    monkeypatch.setenv("GCE_METADATA_HOST", svc.url[len("http://"):])
    with pytest.raises(LLMError, match="HTTP 500"):                   # a server that answers badly is an error
        MetadataSource().fetch()


def test_the_chain_prefers_the_named_file_then_gcloud_then_the_metadata_server(svc, tmp_path, monkeypatch):
    user = {"type": "authorized_user", "client_id": "c", "client_secret": "s", "refresh_token": "r",
            "token_uri": svc.url + "/token"}
    (tmp_path / "gcloud").mkdir()
    (tmp_path / "gcloud" / "application_default_credentials.json").write_text(json.dumps(user))
    svc.routes[("POST", "/token")] = token_reply("ya29.gcloud")
    assert gcloud_file({"CLOUDSDK_CONFIG": "/x"}) == "/x/application_default_credentials.json"
    assert find_access_token() == "ya29.gcloud"
    named = tmp_path / "named.json"
    named.write_text(json.dumps({**user, "refresh_token": "named"}))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(named))
    find_access_token()
    assert form(svc.calls[-1])["refresh_token"] == "named"
    (tmp_path / "gcloud" / "application_default_credentials.json").unlink()
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS")
    with pytest.raises(LLMError, match=r"no Google credentials found; tried: GOOGLE_APPLICATION_CREDENTIALS \(not set\); "
                                       r"gcloud login file .*no such file\); Google Cloud metadata server .*gcloud auth"):
        find_access_token()


def test_a_named_file_that_is_missing_or_unusable_is_an_error_and_never_falls_through(svc, tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "none.json"))
    with pytest.raises(LLMError, match="names .*none.json, which does not exist"):
        find_access_token()
    for body, message in (("not json", "cannot read credentials"), ('{"type": "external_account"}', "not supported yet"),
                          ("[1]", "cannot read credentials"), ("{" + " " * 70000 + "}", "too large")):
        path = tmp_path / "f.json"
        path.write_text(body)
        with pytest.raises(LLMError, match=message):
            FileSource(str(path), "f").get()


def test_the_chain_knows_the_project_of_a_service_account_file(svc, tmp_path, monkeypatch):
    _, pem = rsa_key()
    path = tmp_path / "sa.json"
    path.write_text(json.dumps(service_account(svc, pem)))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    assert GoogleCredentialChain.default().project() == "proj-1"
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS")
    assert GoogleCredentialChain.default().project() is None


def test_a_burst_of_callers_shares_one_token_call(svc):
    svc.delay = 0.2
    svc.routes[("POST", "/token")] = token_reply()
    source = AuthorizedUserSource({"client_id": "c", "client_secret": "s", "refresh_token": "r",
                                   "token_uri": svc.url + "/token"})
    out = []
    threads = [threading.Thread(target=lambda: out.append(source.get())) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert out == ["ya29.tok"] * 8 and len(svc.calls) == 1
