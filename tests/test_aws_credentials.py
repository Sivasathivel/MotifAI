"""AWS credential sources (M7b-5b): environment, web identity, AssumeRole, container, EC2 metadata,
credential_process and SSO, the chain that orders them, caching, and the hardening of every credential call.
Every service is a local fake (the real ones need an AWS account: RG-1 in spec §22A)."""
from __future__ import annotations

import json
import os
import shlex
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message
from motif_ai.core.providers import AwsCredentials, BedrockConverse, aws, credentials
from motif_ai.core.providers.awscreds import (AssumeRoleSource, AwsCredentialChain, ContainerSource,
                                              EnvironmentSource, EnvironmentWebIdentity, ImdsSource,
                                              ProcessSource, ProfileSource, find_credentials)
from motif_ai.core.providers.credentials import (CredentialChain, CredentialSource, SourceUnavailable,
                                                 http_call, parse_time)
from test_providers import JSON, fixture, server  # noqa: F401  (the Converse server fixture)

NOW = 1_800_000_000.0


def stamp(seconds_from_now):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW + seconds_from_now))


@pytest.fixture(autouse=True)
def clean_aws(monkeypatch, tmp_path):
    for name in [n for n in os.environ if n.startswith("AWS_") or n in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setattr(credentials, "now", lambda: clock[0])
    clock[0] = NOW


clock = [NOW]


class Service:
    def __init__(self):
        self.routes, self.calls, self.delay = {}, [], 0.0


@pytest.fixture
def svc():
    """A fake credential service: ``routes[(METHOD, path)]`` is ``(status, headers, body)`` or a list of them."""
    state = Service()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle_any(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            path, _, query = self.path.partition("?")
            state.calls.append({"method": self.command, "path": path, "query": query, "body": body,
                                "headers": {k.lower(): v for k, v in self.headers.items()}})
            if state.delay:
                time.sleep(state.delay)
            answer = state.routes.get((self.command, path), (404, {}, b""))
            if isinstance(answer, list):
                answer = answer.pop(0) if len(answer) > 1 else answer[0]
            status, headers, payload = answer
            if isinstance(payload, (dict, list)):
                payload = json.dumps(payload).encode()
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_PUT = do_POST = handle_any

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{srv.server_port}"
    yield state
    srv.shutdown()


def creds_json(key="AKCONT", secret="SECCONT", token="TOKCONT", expires=3600, token_key="Token"):
    return {"AccessKeyId": key, "SecretAccessKey": secret, token_key: token, "Expiration": stamp(expires)}


def sts_xml(key="ASIAROLE", secret="SECROLE", token="TOKROLE", expires=3600, root="AssumeRoleResponse"):
    return (f'<{root} xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><{root[:-8]}Result><Credentials>'
            f"<AccessKeyId>{key}</AccessKeyId><SecretAccessKey>{secret}</SecretAccessKey>"
            f"<SessionToken>{token}</SessionToken><Expiration>{stamp(expires)}</Expiration>"
            f"</Credentials></{root[:-8]}Result></{root}>").encode()


def write(path, text):
    path.write_text(text)
    return str(path)


# -- time and the base classes -----------------------------------------------------------------------------

def test_times_are_read_in_every_form_the_services_use():
    assert parse_time("2014-10-24T23:00:23Z") == 1414191623.0
    assert parse_time("2014-10-24T23:00:23.123Z") == 1414191623.0
    assert parse_time("2014-10-25T01:00:23+02:00") == 1414191623.0
    assert parse_time("2014-10-24T23:00:23") == 1414191623.0 and parse_time("2014-10-24 23:00:23 UTC") == 1414191623.0
    with pytest.raises(LLMError, match="cannot read the time"):
        parse_time("yesterday")


def test_a_source_caches_until_shortly_before_expiry_and_refetches_after():
    class Counting(CredentialSource):
        cache = True

        def __init__(self):
            super().__init__()
            self.fetched = 0

        def fetch(self):
            self.fetched += 1
            return f"v{self.fetched}", clock[0] + 1000

    source = Counting()
    assert source.get() == "v1" and source.get() == "v1"
    clock[0] = NOW + 1000 - 301
    assert source.get() == "v1"
    clock[0] = NOW + 1000 - 299                         # inside the 5-minute margin
    assert source.get() == "v2" and source.get() == "v2"


def test_a_burst_of_callers_shares_one_refresh(svc):
    svc.delay = 0.2
    svc.routes[("GET", "/creds")] = (200, JSON, creds_json())
    source = ContainerSource({"AWS_CONTAINER_CREDENTIALS_FULL_URI": svc.url + "/creds"})
    results = []
    threads = [threading.Thread(target=lambda: results.append(source.get())) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(results) == 8 and len({r.access_key for r in results}) == 1
    assert len(svc.calls) == 1


def test_the_chain_takes_the_first_source_that_applies_and_a_broken_one_is_an_error():
    class Absent(CredentialSource):
        name = "absent"

        def available(self):
            return False

        def missing(self):
            return "not here"

    class Gone(CredentialSource):
        name = "gone"

        def fetch(self):
            raise SourceUnavailable("no service on this machine")

    class Broken(CredentialSource):
        name = "broken"

        def fetch(self):
            raise LLMError("the service answered HTTP 500")

    class Fine(CredentialSource):
        def fetch(self):
            return "ok", None
    assert CredentialChain([Absent(), Gone(), Fine()]).get() == "ok"
    with pytest.raises(LLMError, match=r"no widgets found; tried: absent \(not here\); gone \(no service.*\. Try X"):
        CredentialChain([Absent(), Gone()], "widgets", "Try X").get()
    with pytest.raises(LLMError, match="HTTP 500"):
        CredentialChain([Broken(), Fine()]).get()                         # never falls through to another identity


def test_a_custom_source_plugs_into_bedrock(server):
    class Vault(CredentialSource):
        name = "vault"

        def fetch(self):
            return AwsCredentials("VAULTKEY", "VAULTSECRET", "VAULTTOKEN"), None
    server["answers"] = [(200, JSON, fixture("bedrock_text.json"))]
    LLM(endpoint=server["url"], model="m", provider=BedrockConverse(region="us-east-1", source=Vault())
        ).chat([Message("user", "hi")])
    assert "Credential=VAULTKEY/" in server["headers"][0]["Authorization"]
    assert server["headers"][0]["x-amz-security-token"] == "VAULTTOKEN"
    with pytest.raises(TypeError):
        BedrockConverse(source="no")


# -- hardening of the call ------------------------------------------------------------------------------------

def test_a_credential_call_ignores_proxies_refuses_redirects_and_oversize_answers(svc, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")                # a dead proxy: must not be used
    svc.routes[("GET", "/ok")] = (200, JSON, {"a": 1})
    svc.routes[("GET", "/moved")] = (302, {"Location": svc.url + "/ok"}, b"")
    svc.routes[("GET", "/big")] = (200, JSON, b"x" * 70_000)
    assert http_call("GET", svc.url + "/ok")[0] == 200
    assert http_call("GET", svc.url + "/moved")[0] == 302 and len(svc.calls) == 2      # not followed
    with pytest.raises(LLMError, match="more than 65536 bytes"):
        http_call("GET", svc.url + "/big")
    with pytest.raises(LLMError, match="not reachable"):
        http_call("GET", "http://127.0.0.1:1/x", timeout=0.5, what="the thing")


# -- container -------------------------------------------------------------------------------------------------

def test_container_credentials_use_the_ecs_address_or_a_checked_full_uri(svc, tmp_path):
    assert ContainerSource({"AWS_CONTAINER_CREDENTIALS_RELATIVE_URI": "/v2/creds/1"}).endpoint() == \
        "http://169.254.170.2/v2/creds/1"
    for bad in ("http://evil.example/creds", "http://10.0.0.5/creds", "file:///etc/passwd", "ftp://127.0.0.1/x"):
        with pytest.raises(LLMError, match="refusing to send a token anywhere else"):
            ContainerSource({"AWS_CONTAINER_CREDENTIALS_FULL_URI": bad}).endpoint()
    for ok in ("https://creds.example/x", "http://127.0.0.1:8080/x", "http://169.254.170.23/v1/credentials",
               "http://[fd00:ec2::23]/x"):
        assert ContainerSource({"AWS_CONTAINER_CREDENTIALS_FULL_URI": ok}).endpoint() == ok
    with pytest.raises(LLMError, match="must start with"):
        ContainerSource({"AWS_CONTAINER_CREDENTIALS_RELATIVE_URI": "v2"}).endpoint()
    svc.routes[("GET", "/c")] = (200, JSON, creds_json(token="CT"))
    token_file = tmp_path / "tok"
    token_file.write_text("file-token\n")
    env = {"AWS_CONTAINER_CREDENTIALS_FULL_URI": svc.url + "/c", "AWS_CONTAINER_AUTHORIZATION_TOKEN": "env-token",
           "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE": str(token_file)}
    got = ContainerSource(env).get()
    assert got == AwsCredentials("AKCONT", "SECCONT", "CT")
    assert svc.calls[0]["headers"]["authorization"] == "file-token"           # the file wins over the variable
    del env["AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE"]
    ContainerSource(env).get()
    assert svc.calls[1]["headers"]["authorization"] == "env-token"


def test_container_credentials_are_cached_and_a_bad_answer_is_an_error_without_secrets(svc):
    svc.routes[("GET", "/c")] = [(200, JSON, creds_json(key="K1", expires=3600)), (200, JSON, creds_json(key="K2"))]
    source = ContainerSource({"AWS_CONTAINER_CREDENTIALS_FULL_URI": svc.url + "/c"})
    assert source.get().access_key == "K1" and source.get().access_key == "K1" and len(svc.calls) == 1
    clock[0] = NOW + 3600 - 100
    assert source.get().access_key == "K2"
    svc.routes[("GET", "/bad")] = (200, JSON, {"AccessKeyId": "ONLYKEY"})
    with pytest.raises(LLMError, match="answered without SecretAccessKey") as info:
        ContainerSource({"AWS_CONTAINER_CREDENTIALS_FULL_URI": svc.url + "/bad"}).get()
    assert "ONLYKEY" not in str(info.value)
    svc.routes[("GET", "/err")] = (500, JSON, {"message": "SECRETDETAIL"})
    with pytest.raises(LLMError, match="HTTP 500") as err:
        ContainerSource({"AWS_CONTAINER_CREDENTIALS_FULL_URI": svc.url + "/err"}).get()
    assert "SECRETDETAIL" not in str(err.value)


# -- EC2 metadata -------------------------------------------------------------------------------------------------

def imds(svc, monkeypatch, v1_disabled=False):
    monkeypatch.delenv("AWS_EC2_METADATA_DISABLED", raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_SERVICE_ENDPOINT", svc.url)
    if v1_disabled:
        monkeypatch.setenv("AWS_EC2_METADATA_V1_DISABLED", "true")
    return ImdsSource()


LIST = "/latest/meta-data/iam/security-credentials/"


def test_imdsv2_asks_for_a_token_then_the_role_then_the_credentials(svc, monkeypatch):
    svc.routes[("PUT", "/latest/api/token")] = (200, {}, b"tok-123")
    svc.routes[("GET", LIST)] = (200, {}, b"my-role\n")
    svc.routes[("GET", LIST + "my-role")] = (200, JSON, {**creds_json(token="IT"), "Code": "Success"})
    got = imds(svc, monkeypatch).get()
    assert got == AwsCredentials("AKCONT", "SECCONT", "IT")
    assert svc.calls[0]["headers"]["x-aws-ec2-metadata-token-ttl-seconds"] == "21600"
    assert svc.calls[1]["headers"]["x-aws-ec2-metadata-token"] == "tok-123" == svc.calls[2]["headers"]["x-aws-ec2-metadata-token"]


def test_imdsv1_is_used_only_where_v2_is_refused_and_v1_is_not_disabled(svc, monkeypatch):
    svc.routes[("PUT", "/latest/api/token")] = (405, {}, b"")
    svc.routes[("GET", LIST)] = (200, {}, b"r")
    svc.routes[("GET", LIST + "r")] = (200, JSON, creds_json())
    assert imds(svc, monkeypatch).get().access_key == "AKCONT"
    assert "x-aws-ec2-metadata-token" not in svc.calls[1]["headers"]
    with pytest.raises(SourceUnavailable, match="IMDSv1 is disabled"):
        imds(svc, monkeypatch, v1_disabled=True).get()


def test_a_missing_service_role_or_a_disabled_service_is_unavailable_not_an_error(svc, monkeypatch):
    monkeypatch.delenv("AWS_EC2_METADATA_DISABLED", raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_SERVICE_ENDPOINT", "http://127.0.0.1:1")
    with pytest.raises(SourceUnavailable, match="not reachable"):
        ImdsSource().get()
    svc.routes[("PUT", "/latest/api/token")] = (200, {}, b"t")
    svc.routes[("GET", LIST)] = (404, {}, b"")
    with pytest.raises(SourceUnavailable, match="no instance role"):
        imds(svc, monkeypatch).get()
    svc.routes[("GET", LIST)] = (200, {}, b"../../etc")
    with pytest.raises(SourceUnavailable, match="no usable role"):
        imds(svc, monkeypatch).get()
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    assert not ImdsSource().available() and "AWS_EC2_METADATA_DISABLED" in ImdsSource().missing()


# -- web identity and AssumeRole -------------------------------------------------------------------------------------

def test_web_identity_exchanges_the_token_file_with_an_unsigned_call(svc, tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text("jwt-token-1\n")
    svc.routes[("POST", "/")] = (200, {}, sts_xml(root="AssumeRoleWithWebIdentityResponse"))
    monkeypatch.setenv("AWS_ENDPOINT_URL_STS", svc.url + "/")
    env = {"AWS_ROLE_ARN": "arn:aws:iam::1:role/r", "AWS_WEB_IDENTITY_TOKEN_FILE": str(token),
           "AWS_ENDPOINT_URL_STS": svc.url + "/"}
    source = EnvironmentWebIdentity(environ=env)
    assert source.available() and source.get() == AwsCredentials("ASIAROLE", "SECROLE", "TOKROLE")
    call = svc.calls[0]
    assert "authorization" not in call["headers"]
    form = dict(p.split("=", 1) for p in call["body"].decode().split("&"))
    assert form["Action"] == "AssumeRoleWithWebIdentity" and form["WebIdentityToken"] == "jwt-token-1"
    assert form["RoleSessionName"] == "motif-ai" and form["RoleArn"].startswith("arn%3Aaws")
    token.write_text("jwt-token-2\n")                                   # a rotated token is read at the next refresh
    clock[0] = NOW + 3600 - 10
    source.get()
    assert b"jwt-token-2" in svc.calls[1]["body"]
    assert not EnvironmentWebIdentity(environ={}).available()


def test_an_sts_refusal_names_the_code_but_never_the_token(svc, tmp_path):
    token = tmp_path / "token"
    token.write_text("SUPERSECRETJWT")
    svc.routes[("POST", "/")] = (400, {}, b"<ErrorResponse><Error><Code>InvalidIdentityToken</Code>"
                                          b"<Message>token expired</Message></Error></ErrorResponse>")
    env = {"AWS_ROLE_ARN": "r", "AWS_WEB_IDENTITY_TOKEN_FILE": str(token), "AWS_ENDPOINT_URL_STS": svc.url}
    with pytest.raises(LLMError, match="HTTP 400 InvalidIdentityToken: token expired") as info:
        EnvironmentWebIdentity(environ=env).get()
    assert "SUPERSECRETJWT" not in str(info.value)
    svc.routes[("POST", "/")] = (200, {}, b"not xml at all")
    with pytest.raises(LLMError, match="not XML"):
        EnvironmentWebIdentity(environ=env).get()
    svc.routes[("POST", "/")] = (200, {}, b"<R><AccessKeyId>A</AccessKeyId></R>")
    with pytest.raises(LLMError, match="without SecretAccessKey"):
        EnvironmentWebIdentity(environ=env).get()
    with pytest.raises(LLMError, match="cannot read the web identity token file"):
        EnvironmentWebIdentity(environ={**env, "AWS_WEB_IDENTITY_TOKEN_FILE": str(tmp_path / "none")}).get()


def test_assume_role_through_a_profile_signs_the_call_and_caches_the_role(svc, tmp_path, monkeypatch):
    write(tmp_path / "credentials", "[base]\naws_access_key_id = BASEKEY\naws_secret_access_key = BASESECRET\n")
    write(tmp_path / "config", "[profile dev]\nrole_arn = arn:aws:iam::1:role/dev\nsource_profile = base\n"
                               "external_id = ext-1\nrole_session_name = mysess\nduration_seconds = 1800\n")
    monkeypatch.setenv("AWS_ENDPOINT_URL_STS", svc.url + "/")
    svc.routes[("POST", "/")] = [(200, {}, sts_xml(key="ROLE1", expires=1800)), (200, {}, sts_xml(key="ROLE2"))]
    source = AwsCredentialChain.default("dev")
    assert source.get().access_key == "ROLE1" and source.get().access_key == "ROLE1" and len(svc.calls) == 1
    call = svc.calls[0]
    assert "Credential=BASEKEY/" in call["headers"]["authorization"] and "/sts/aws4_request" in call["headers"]["authorization"]
    form = dict(p.split("=", 1) for p in call["body"].decode().split("&"))
    assert (form["Action"], form["ExternalId"], form["RoleSessionName"], form["DurationSeconds"]) == \
        ("AssumeRole", "ext-1", "mysess", "1800")
    clock[0] = NOW + 1800 - 10
    assert source.get().access_key == "ROLE2"


def test_assume_role_from_the_environment_credential_source_and_its_mistakes(svc, tmp_path, monkeypatch):
    write(tmp_path / "config", "[profile envrole]\nrole_arn = arn:r\ncredential_source = Environment\n"
                               "[profile both]\nrole_arn = arn:r\ncredential_source = Environment\nsource_profile = x\n"
                               "[profile neither]\nrole_arn = arn:r\n[profile odd]\nrole_arn = arn:r\ncredential_source = Moon\n"
                               "[profile mfa]\nrole_arn = arn:r\nsource_profile = x\nmfa_serial = arn:mfa\n"
                               "[profile a]\nrole_arn = arn:r\nsource_profile = b\n[profile b]\nrole_arn = arn:r\nsource_profile = a\n")
    monkeypatch.setenv("AWS_ENDPOINT_URL_STS", svc.url)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ENVKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "ENVSECRET")
    svc.routes[("POST", "/")] = (200, {}, sts_xml())
    assert find_credentials("envrole").access_key == "ASIAROLE"
    assert "Credential=ENVKEY/" in svc.calls[0]["headers"]["authorization"]
    for profile, message in (("both", "one of source_profile or credential_source"), ("neither", "one of source_profile"),
                             ("odd", "unknown credential_source 'Moon'"), ("mfa", "MFA"), ("a", "circular or too deep")):
        with pytest.raises(LLMError, match=message):
            find_credentials(profile)


# -- credential_process ---------------------------------------------------------------------------------------------------

def script(tmp_path, body, name="proc.py"):
    path = tmp_path / name
    path.write_text(body)
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(path))}"


def test_credential_process_prints_json_and_is_run_again_only_after_expiry(tmp_path):
    counter = tmp_path / "count"
    command = script(tmp_path, "import json, time, pathlib\nc = pathlib.Path(%r)\nn = int(c.read_text() or 0) + 1 if c.exists() else 1\n"
                               "c.write_text(str(n))\nprint(json.dumps({'Version': 1, 'AccessKeyId': 'PK%%d' %% n, 'SecretAccessKey': 's',"
                               " 'SessionToken': 't', 'Expiration': %r}))\n" % (str(counter), stamp(3600)))
    source = ProcessSource(command)
    assert source.get().access_key == "PK1" and source.get().access_key == "PK1"
    clock[0] = NOW + 3600 - 10
    assert source.get().access_key == "PK2"


def test_credential_process_without_expiry_is_long_lived_and_every_failure_is_clear(tmp_path):
    ok = script(tmp_path, "import json\nprint(json.dumps({'Version': 1, 'AccessKeyId': 'K', 'SecretAccessKey': 'S'}))\n")
    assert ProcessSource(ok).get() == AwsCredentials("K", "S", None)
    cases = {"print('not json')": "did not print JSON", "import sys; sys.exit(3)": "exited with status 3",
             "import json; print(json.dumps({'Version': 2}))": '"Version": 1', "print('x' * 70000)": "printed too much",
             "import json; print(json.dumps({'Version': 1, 'AccessKeyId': 'K'}))": "without SecretAccessKey"}
    for i, (body, message) in enumerate(cases.items()):
        with pytest.raises(LLMError, match=message):
            ProcessSource(script(tmp_path, body, f"p{i}.py")).get()
    slow = ProcessSource(script(tmp_path, "import time; time.sleep(5)"))
    slow.timeout = 0.5
    with pytest.raises(LLMError, match="did not finish"):
        slow.get()
    with pytest.raises(LLMError, match="was not found"):
        ProcessSource("/no/such/command --x").get()
    with pytest.raises(LLMError, match="not a valid command"):
        ProcessSource("echo 'unterminated").get()
    with pytest.raises(LLMError, match="is empty"):
        ProcessSource("   ").get()


def test_credential_process_never_goes_through_a_shell(tmp_path):
    marker = tmp_path / "injected"
    with pytest.raises(LLMError, match="did not print JSON"):
        ProcessSource(f"echo hi; touch {marker}").get()
    assert not marker.exists()


def test_a_profile_with_credential_process_is_used(tmp_path):
    command = script(tmp_path, "import json\nprint(json.dumps({'Version': 1, 'AccessKeyId': 'PROCKEY', 'SecretAccessKey': 'S'}))\n")
    write(tmp_path / "config", f"[default]\ncredential_process = {command}\n")
    assert find_credentials().access_key == "PROCKEY"


# -- SSO -----------------------------------------------------------------------------------------------------------------------

def sso_setup(tmp_path, svc, monkeypatch, expires_in=3600, legacy=False):
    import hashlib
    write(tmp_path / "config", ("[profile sso]\nsso_start_url = https://x/start\nsso_region = us-east-1\n" if legacy else
                                "[profile sso]\nsso_session = s1\n") +
          "sso_account_id = 123456789012\nsso_role_name = Admin\n" +
          ("" if legacy else "[sso-session s1]\nsso_region = eu-west-1\nsso_start_url = https://x/start\n"))
    key = "https://x/start" if legacy else "s1"
    cache = tmp_path / ".aws" / "sso" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / (hashlib.sha1(key.encode()).hexdigest() + ".json")).write_text(
        json.dumps({"accessToken": "sso-access-token", "expiresAt": stamp(expires_in)}))
    monkeypatch.setenv("AWS_ENDPOINT_URL_SSO", svc.url)
    svc.routes[("GET", "/federation/credentials")] = (200, JSON, {"roleCredentials": {
        "accessKeyId": "SSOKEY", "secretAccessKey": "SSOSECRET", "sessionToken": "SSOTOKEN",
        "expiration": int((NOW + 3600) * 1000)}})


@pytest.mark.parametrize("legacy", [False, True])
def test_sso_exchanges_the_cached_login_for_role_credentials(tmp_path, svc, monkeypatch, legacy):
    sso_setup(tmp_path, svc, monkeypatch, legacy=legacy)
    chain = AwsCredentialChain.default("sso")
    assert chain.get() == AwsCredentials("SSOKEY", "SSOSECRET", "SSOTOKEN") and chain.get().access_key == "SSOKEY"
    call = svc.calls[0]
    assert call["headers"]["x-amz-sso_bearer_token"] == "sso-access-token" and len(svc.calls) == 1
    assert call["query"] == "account_id=123456789012&role_name=Admin"


def test_sso_asks_for_a_new_login_when_there_is_none_it_expired_or_was_refused(tmp_path, svc, monkeypatch):
    sso_setup(tmp_path, svc, monkeypatch, expires_in=-10)
    with pytest.raises(LLMError, match="has expired; run: aws sso login --profile sso"):
        find_credentials("sso")
    sso_setup(tmp_path, svc, monkeypatch)
    svc.routes[("GET", "/federation/credentials")] = (401, JSON, {"message": "no"})
    with pytest.raises(LLMError, match="rejected the login .*aws sso login --profile sso"):
        find_credentials("sso")
    svc.routes[("GET", "/federation/credentials")] = (200, JSON, {"unexpected": 1})
    with pytest.raises(LLMError, match="without role credentials"):
        find_credentials("sso")
    for f in (tmp_path / ".aws" / "sso" / "cache").iterdir():
        f.unlink()
    with pytest.raises(LLMError, match="no usable SSO login found"):
        find_credentials("sso")
    write(tmp_path / "config", "[profile bad]\nsso_session = s\n")
    with pytest.raises(LLMError, match="needs sso_session"):
        find_credentials("bad")


# -- the standard chain -------------------------------------------------------------------------------------------------------

def test_the_default_chain_is_ordered_and_the_environment_beats_the_container(svc, monkeypatch):
    names = [s.name for s in AwsCredentialChain.default().sources]
    assert names[0] == "environment variables" and names[1].startswith("web identity") and names[-2:] == \
        ["container credentials", "EC2 instance metadata"] and names[2].startswith("profile [default]")
    svc.routes[("GET", "/c")] = (200, JSON, creds_json())
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", svc.url + "/c")
    assert find_credentials().access_key == "AKCONT" and len(svc.calls) == 1
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ENVKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "ENVSECRET")
    assert find_credentials().access_key == "ENVKEY" and len(svc.calls) == 1
    assert [s.__class__.__name__ for s in AwsCredentialChain.default("work").sources] == ["ProfileSource"]


def test_a_container_that_is_set_but_broken_is_an_error_and_not_another_identity(svc, monkeypatch):
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", "http://127.0.0.1:1/c")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "false")
    monkeypatch.setenv("AWS_EC2_METADATA_SERVICE_ENDPOINT", svc.url)
    svc.routes[("PUT", "/latest/api/token")] = (200, {}, b"t")
    svc.routes[("GET", LIST)] = (200, {}, b"r")
    svc.routes[("GET", LIST + "r")] = (200, JSON, creds_json())
    with pytest.raises(LLMError, match="container credentials service is not reachable"):
        find_credentials()
    assert svc.calls == []                                                # the instance role was not used instead


def test_nothing_anywhere_lists_every_place_that_was_tried(monkeypatch):
    with pytest.raises(LLMError) as info:
        find_credentials()
    text = str(info.value)
    for place in ("environment variables (AWS_ACCESS_KEY_ID", "web identity (environment)", "profile [default] in",
                  "container credentials", "EC2 instance metadata (disabled by AWS_EC2_METADATA_DISABLED)", "Bedrock API key"):
        assert place in text


def test_a_profile_is_re_read_when_its_file_changes(tmp_path):
    source = ProfileSource("p")
    assert not source.available() and source.missing() == "no such file"
    write(tmp_path / "credentials", "[p]\naws_access_key_id = K1\naws_secret_access_key = S1\n")
    assert source.get().access_key == "K1"
    time.sleep(0.01)
    write(tmp_path / "credentials", "[p]\naws_access_key_id = K2\naws_secret_access_key = S2\nextra = 1\n")
    assert source.get().access_key == "K2"


def test_bedrock_signs_with_credentials_that_came_from_a_container_and_fetches_them_once(svc, server, monkeypatch):
    svc.routes[("GET", "/c")] = (200, JSON, creds_json(key="CONTKEY", token="CONTTOKEN"))
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", svc.url + "/c")
    server["answers"] = [(200, JSON, fixture("bedrock_text.json"))] * 2
    llm = LLM(endpoint=server["url"], model="m", provider=BedrockConverse(region="us-east-1"))
    llm.chat([Message("user", "hi")])
    llm.chat([Message("user", "hi")])
    for sent in server["headers"]:
        assert "Credential=CONTKEY/" in sent["Authorization"] and sent["x-amz-security-token"] == "CONTTOKEN"
    assert len(svc.calls) == 1
    assert isinstance(EnvironmentSource(), CredentialSource) and issubclass(AssumeRoleSource, CredentialSource)
    assert aws.AwsCredentials is AwsCredentials
