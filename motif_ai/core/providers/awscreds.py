"""Where AWS credentials come from (M7b-5b): one :class:`CredentialSource` per place, and the chain of them.

:meth:`AwsCredentialChain.default` (the factory) builds the chain, following the AWS CLI's documented
precedence; the first source that applies is used and a source that applies but fails is an error:

1. the environment (``AWS_ACCESS_KEY_ID`` + ``AWS_SECRET_ACCESS_KEY`` [+ ``AWS_SESSION_TOKEN``]);
2. web identity from the environment (``AWS_ROLE_ARN`` + ``AWS_WEB_IDENTITY_TOKEN_FILE`` [+
   ``AWS_ROLE_SESSION_NAME``]: EKS IRSA);
3. the selected profile (``AWS_PROFILE``, else ``default``) of ``~/.aws/config`` and ``~/.aws/credentials``:
   static keys, ``role_arn`` with ``source_profile`` or ``credential_source`` (AssumeRole), ``role_arn`` with
   ``web_identity_token_file``, ``credential_process``, or IAM Identity Center (SSO, from the cached login);
4. container credentials (ECS, EKS Pod Identity: ``AWS_CONTAINER_CREDENTIALS_RELATIVE_URI`` / ``_FULL_URI``);
5. EC2 instance metadata (IMDSv2, IMDSv1 only where v2 is refused and v1 is not disabled).

With ``profile=`` given, only that profile is used.  Not supported, with a clear error: ``mfa_serial`` (it needs a
prompt) and the SSO token refresh (run ``aws sso login``).  *Not stated by the AWS pages we could read, and
confirmed by a live check (spec §22A, RG-1):* the field names of the container and metadata replies, the IMDS
paths, the STS endpoint, the SSO portal host and the SSO cache file name.  The sources are tested against local
fake services.

Hardening: every service call goes through :func:`credentials.http_call` (no proxy, no redirect, short timeout,
size cap); a container URI that is neither https nor a loopback / ECS / EKS address is refused (a variable set by
an attacker must not send tokens to a stranger); ``credential_process`` runs without a shell, with a timeout and
a size cap; secrets are never in an error.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import xml.etree.ElementTree as ET
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.parse import quote, urlencode, urlsplit

from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers import credentials as base
from motif_ai.core.providers.aws import (AwsCredentials, credentials_path, find_region, profile_settings,
                                         sign_v4, sso_session_settings)
from motif_ai.core.providers.credentials import (CredentialChain, CredentialSource, SourceUnavailable,
                                                 SourceUnreachable, http_call, json_call, parse_time)

STS_DEFAULT = "https://sts.amazonaws.com/"
IMDS_DEFAULT = "http://169.254.169.254"
ECS_HOST = "http://169.254.170.2"
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "169.254.170.2", "169.254.170.23", "fd00:ec2::23"}
_ROLE_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+=,.@_-")
MAX_DEPTH = 4
SESSION_NAME = "motif-ai"


def _env(environ: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def _flag(environ: Mapping[str, str], name: str) -> bool:
    return environ.get(name, "").strip().lower() == "true"


def _credentials(values: Mapping[str, Any], keys: Tuple[str, str, str], what: str) -> AwsCredentials:
    try:
        token = values.get(keys[2])
        return AwsCredentials(str(values[keys[0]]), str(values[keys[1]]), str(token) if token else None)
    except KeyError as exc:
        raise LLMError(f"{what} answered without {exc.args[0]}") from None


# -- the environment and the web identity ----------------------------------------------------------------

class EnvironmentSource(CredentialSource):
    name = "environment variables"

    def __init__(self, environ: Optional[Mapping[str, str]] = None) -> None:
        super().__init__()
        self.environ = _env(environ)

    def available(self) -> bool:
        return bool(self.environ.get("AWS_ACCESS_KEY_ID") or self.environ.get("AWS_SECRET_ACCESS_KEY"))

    def missing(self) -> str:
        return "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY not set"

    def fetch(self) -> Tuple[AwsCredentials, Optional[float]]:
        key, secret = self.environ.get("AWS_ACCESS_KEY_ID", ""), self.environ.get("AWS_SECRET_ACCESS_KEY", "")
        if not (key and secret):
            raise LLMError("AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must be set together "
                           "(only one of them is)")
        return AwsCredentials(key, secret, self.environ.get("AWS_SESSION_TOKEN") or None), None


def _sts_endpoint(environ: Mapping[str, str]) -> str:
    return environ.get("AWS_ENDPOINT_URL_STS") or STS_DEFAULT


def _sts_credentials(status: int, body: bytes, what: str) -> Tuple[AwsCredentials, float]:
    """The credentials of an STS reply (XML), or an ``LLMError`` that names STS's own error code."""
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        raise LLMError(f"{what} answered with something that is not XML (HTTP {status})") from None
    values = {el.tag.rsplit("}", 1)[-1]: (el.text or "").strip() for el in root.iter() if (el.text or "").strip()}
    if status != 200:
        raise LLMError(f"{what} refused: HTTP {status} {values.get('Code', '')}: {values.get('Message', '')[:200]}")
    missing = [k for k in ("AccessKeyId", "SecretAccessKey", "SessionToken", "Expiration") if k not in values]
    if missing:
        raise LLMError(f"{what} answered without {', '.join(missing)}")
    return (AwsCredentials(values["AccessKeyId"], values["SecretAccessKey"], values["SessionToken"]),
            parse_time(values["Expiration"]))


class WebIdentitySource(CredentialSource):
    """AssumeRoleWithWebIdentity: exchange the token in a file (a service account token on EKS) for credentials.
    The STS call is not signed (AWS: it needs no credentials)."""

    name = "web identity"
    cache = True

    def __init__(self, role_arn: str = "", token_file: str = "", session_name: str = "",
                 environ: Optional[Mapping[str, str]] = None) -> None:
        super().__init__()
        self.role_arn, self.token_file, self.session_name = role_arn, token_file, session_name
        self.environ = _env(environ)

    def settings(self) -> Tuple[str, str, str]:
        return self.role_arn, self.token_file, self.session_name or SESSION_NAME

    def fetch(self) -> Tuple[AwsCredentials, float]:
        role, token_file, session = self.settings()
        try:
            with open(os.path.expanduser(token_file), "rb") as handle:
                token = handle.read(20 * 1024 + 1)
        except OSError as exc:
            raise LLMError(f"cannot read the web identity token file ({type(exc).__name__})") from None
        if not token.strip() or len(token) > 20 * 1024:
            raise LLMError("the web identity token file is empty or too large")
        form = urlencode({"Action": "AssumeRoleWithWebIdentity", "Version": "2011-06-15", "RoleArn": role,
                          "RoleSessionName": session, "WebIdentityToken": token.decode("utf-8", "replace").strip()})
        status, _, answer = http_call("POST", _sts_endpoint(self.environ), data=form, timeout=10.0,
                                      headers={"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"},
                                      what="STS (AssumeRoleWithWebIdentity)")
        return _sts_credentials(status, answer, "STS (AssumeRoleWithWebIdentity)")


class EnvironmentWebIdentity(WebIdentitySource):
    """The same, configured by ``AWS_ROLE_ARN`` / ``AWS_WEB_IDENTITY_TOKEN_FILE`` / ``AWS_ROLE_SESSION_NAME``."""

    name = "web identity (environment)"

    def available(self) -> bool:
        return bool(self.environ.get("AWS_ROLE_ARN") and self.environ.get("AWS_WEB_IDENTITY_TOKEN_FILE"))

    def missing(self) -> str:
        return "AWS_ROLE_ARN / AWS_WEB_IDENTITY_TOKEN_FILE not set"

    def settings(self) -> Tuple[str, str, str]:
        return (self.environ.get("AWS_ROLE_ARN", ""), self.environ.get("AWS_WEB_IDENTITY_TOKEN_FILE", ""),
                self.environ.get("AWS_ROLE_SESSION_NAME") or SESSION_NAME)


class AssumeRoleSource(CredentialSource):
    """AssumeRole: other credentials (``source``) used to obtain those of a role.  STS wants this call signed."""

    name = "assume role"
    cache = True

    def __init__(self, role_arn: str, source: CredentialSource, session_name: str = "", external_id: str = "",
                 duration: int = 3600, environ: Optional[Mapping[str, str]] = None) -> None:
        super().__init__()
        self.role_arn, self.source = role_arn, source
        self.session_name, self.external_id, self.duration = session_name or SESSION_NAME, external_id, duration
        self.environ = _env(environ)

    def fetch(self) -> Tuple[AwsCredentials, float]:
        params = {"Action": "AssumeRole", "Version": "2011-06-15", "RoleArn": self.role_arn,
                  "RoleSessionName": self.session_name, "DurationSeconds": str(self.duration)}
        if self.external_id:
            params["ExternalId"] = self.external_id
        endpoint = _sts_endpoint(self.environ)
        region = "us-east-1" if endpoint == STS_DEFAULT else find_region(environ=self.environ) or "us-east-1"
        body = urlencode(params).encode("utf-8")
        headers = sign_v4("POST", endpoint, {"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"},
                          body, self.source.get(), region, "sts")
        status, _, answer = http_call("POST", endpoint, data=body, headers=headers, timeout=10.0,
                                      what="STS (AssumeRole)")
        return _sts_credentials(status, answer, "STS (AssumeRole)")


# -- containers and instances ---------------------------------------------------------------------------------

class ContainerSource(CredentialSource):
    """ECS task roles and EKS Pod Identity."""

    name = "container credentials"
    cache = True

    def __init__(self, environ: Optional[Mapping[str, str]] = None) -> None:
        super().__init__()
        self.environ = _env(environ)

    def available(self) -> bool:
        return bool(self.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
                    or self.environ.get("AWS_CONTAINER_CREDENTIALS_FULL_URI"))

    def missing(self) -> str:
        return "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI / _FULL_URI not set"

    def endpoint(self) -> str:
        relative = self.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
        if relative:
            if not relative.startswith("/"):
                raise LLMError("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI must start with '/'")
            return ECS_HOST + relative
        full = self.environ.get("AWS_CONTAINER_CREDENTIALS_FULL_URI", "")
        parts = urlsplit(full)
        if parts.scheme == "https" and parts.hostname:
            return full
        if parts.scheme == "http" and parts.hostname in _LOCAL_HOSTS:
            return full
        raise LLMError("AWS_CONTAINER_CREDENTIALS_FULL_URI must be https, or http to a loopback, ECS or EKS "
                       "address; refusing to send a token anywhere else")

    def fetch(self) -> Tuple[AwsCredentials, Optional[float]]:
        headers: Dict[str, str] = {}
        token_file = self.environ.get("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE")
        if token_file:
            try:
                with open(token_file, "r", encoding="utf-8") as handle:
                    headers["Authorization"] = handle.read(8 * 1024).strip()
            except OSError as exc:
                raise LLMError(f"cannot read AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE ({type(exc).__name__})") from None
        elif self.environ.get("AWS_CONTAINER_AUTHORIZATION_TOKEN"):
            headers["Authorization"] = self.environ["AWS_CONTAINER_AUTHORIZATION_TOKEN"]
        body = json_call("GET", self.endpoint(), headers=headers, timeout=5.0, what="the container credentials service")
        expires = parse_time(body["Expiration"]) if body.get("Expiration") else None
        return _credentials(body, ("AccessKeyId", "SecretAccessKey", "Token"), "the container credentials service"), expires


class ImdsSource(CredentialSource):
    """EC2 instance profile through the instance metadata service."""

    name = "EC2 instance metadata"
    cache = True

    def __init__(self, environ: Optional[Mapping[str, str]] = None) -> None:
        super().__init__()
        self.environ = _env(environ)

    def available(self) -> bool:
        return not _flag(self.environ, "AWS_EC2_METADATA_DISABLED")

    def missing(self) -> str:
        return "disabled by AWS_EC2_METADATA_DISABLED"

    def fetch(self) -> Tuple[AwsCredentials, float]:
        host = (self.environ.get("AWS_EC2_METADATA_SERVICE_ENDPOINT") or IMDS_DEFAULT).rstrip("/")
        what = "the EC2 metadata service"
        try:
            status, _, token = http_call("PUT", f"{host}/latest/api/token", timeout=1.0, what=what,
                                         headers={"X-aws-ec2-metadata-token-ttl-seconds": "21600"})
            headers: Dict[str, str] = {}
            if status == 200:
                headers["X-aws-ec2-metadata-token"] = token.decode("ascii", "replace").strip()
            elif status in (403, 404, 405):
                if _flag(self.environ, "AWS_EC2_METADATA_V1_DISABLED"):
                    raise SourceUnavailable("IMDSv2 was refused and IMDSv1 is disabled")
            else:
                raise SourceUnavailable(f"HTTP {status} from the metadata service")
            status, _, listing = http_call("GET", f"{host}/latest/meta-data/iam/security-credentials/",
                                           headers=headers, timeout=1.0, what=what)
            if status != 200:
                raise SourceUnavailable("no instance role is attached")
            role = listing.decode("utf-8", "replace").strip().splitlines()[0].strip() if listing.strip() else ""
            if not role or not set(role) <= _ROLE_NAME_CHARS:
                raise SourceUnavailable("the metadata service named no usable role")
            body = json_call("GET", f"{host}/latest/meta-data/iam/security-credentials/{quote(role)}",
                             headers=headers, timeout=1.0, what=what)
        except SourceUnreachable:
            raise SourceUnavailable("the metadata service is not reachable") from None
        if body.get("Code") not in (None, "Success"):
            raise LLMError(f"the metadata service answered {str(body.get('Code'))[:40]}")
        return (_credentials(body, ("AccessKeyId", "SecretAccessKey", "Token"), what),
                parse_time(body["Expiration"]))


# -- processes and SSO ----------------------------------------------------------------------------------------

class ProcessSource(CredentialSource):
    """``credential_process``: a command that prints credentials as JSON (``Version`` 1)."""

    name = "credential_process"
    cache = True
    timeout = 30.0
    max_output = 64 * 1024

    def __init__(self, command: str) -> None:
        super().__init__()
        self.command = command

    def fetch(self) -> Tuple[AwsCredentials, Optional[float]]:
        try:
            argv = shlex.split(self.command, posix=os.name != "nt")
        except ValueError:
            raise LLMError("credential_process is not a valid command line") from None
        if not argv:
            raise LLMError("credential_process is empty")
        try:
            done = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=self.timeout,
                                  check=False)                                   # no shell
        except FileNotFoundError:
            raise LLMError(f"credential_process: {argv[0]!r} was not found") from None
        except subprocess.TimeoutExpired:
            raise LLMError(f"credential_process did not finish in {self.timeout:g} s") from None
        except OSError as exc:
            raise LLMError(f"credential_process could not run ({type(exc).__name__})") from None
        if done.returncode != 0:
            raise LLMError(f"credential_process exited with status {done.returncode}")
        if len(done.stdout) > self.max_output:
            raise LLMError("credential_process printed too much")
        try:
            body = json.loads(done.stdout)
        except ValueError:
            raise LLMError("credential_process did not print JSON") from None
        if not isinstance(body, dict) or body.get("Version") != 1:
            raise LLMError("credential_process must print a JSON object with \"Version\": 1")
        expires = parse_time(body["Expiration"]) if body.get("Expiration") else None
        return _credentials(body, ("AccessKeyId", "SecretAccessKey", "SessionToken"), "credential_process"), expires


class SsoSource(CredentialSource):
    """IAM Identity Center: the access token that ``aws sso login`` cached, exchanged for role credentials."""

    name = "IAM Identity Center (SSO)"
    cache = True

    def __init__(self, profile: str, settings: Mapping[str, str], environ: Optional[Mapping[str, str]] = None) -> None:
        super().__init__()
        self.profile, self.environ = profile, _env(environ)
        session = settings.get("sso_session")
        merged = {**sso_session_settings(session, self.environ), **settings} if session else dict(settings)
        self.cache_key = session or merged.get("sso_start_url", "")
        self.region = merged.get("sso_region", "")
        self.account, self.role = merged.get("sso_account_id", ""), merged.get("sso_role_name", "")
        if not (self.cache_key and self.region and self.account and self.role):
            raise LLMError(f"profile [{profile}] needs sso_session (or sso_start_url), sso_region, "
                           "sso_account_id and sso_role_name")

    def _login(self) -> str:
        path = os.path.join(os.path.expanduser("~/.aws/sso/cache"),
                            hashlib.sha1(self.cache_key.encode("utf-8")).hexdigest() + ".json")
        again = f"run: aws sso login --profile {self.profile}"
        try:
            with open(path, "r", encoding="utf-8") as handle:
                cached = json.loads(handle.read(64 * 1024))
            token, expires = cached["accessToken"], parse_time(cached["expiresAt"])
        except (OSError, ValueError, KeyError, TypeError, LLMError):
            raise LLMError(f"no usable SSO login found for profile [{self.profile}]; {again}") from None
        if base.now() >= expires:
            raise LLMError(f"the SSO login of profile [{self.profile}] has expired; {again}")
        return token

    def fetch(self) -> Tuple[AwsCredentials, float]:
        host = self.environ.get("AWS_ENDPOINT_URL_SSO") or f"https://portal.sso.{self.region}.amazonaws.com"
        url = host.rstrip("/") + "/federation/credentials?" + urlencode(
            {"account_id": self.account, "role_name": self.role})
        status, _, answer = http_call("GET", url, headers={"x-amz-sso_bearer_token": self._login()}, timeout=10.0,
                                      what="the SSO portal")
        if status == 401:
            raise LLMError(f"the SSO portal rejected the login of profile [{self.profile}]; "
                           f"run: aws sso login --profile {self.profile}")
        if status != 200:
            raise LLMError(f"the SSO portal answered HTTP {status}")
        try:
            role = json.loads(answer)["roleCredentials"]
            return (AwsCredentials(role["accessKeyId"], role["secretAccessKey"], role["sessionToken"]),
                    float(role["expiration"]) / 1000.0)
        except (ValueError, KeyError, TypeError):
            raise LLMError("the SSO portal answered without role credentials") from None


# -- profiles --------------------------------------------------------------------------------------------------

_SOURCES = {"Environment": EnvironmentSource, "Ec2InstanceMetadata": ImdsSource, "EcsContainer": ContainerSource}


class ProfileSource(CredentialSource):
    """What a profile says: static keys, AssumeRole, web identity, ``credential_process`` or SSO.  The files are
    re-read when they change, and what the profile resolves to is kept (so an assumed role is cached)."""

    def __init__(self, profile: Optional[str] = None, environ: Optional[Mapping[str, str]] = None,
                 depth: int = 0) -> None:
        super().__init__()
        self.profile, self.environ, self.depth = profile, _env(environ), depth
        self._delegate: Optional[CredentialSource] = None
        self._signature: Any = None
        self._reason = ""

    @property
    def name(self) -> str:                                                           # type: ignore[override]
        return f"profile [{self._profile()}] in {credentials_path(self.environ)}"

    def _profile(self) -> str:
        return self.profile or self.environ.get("AWS_PROFILE") or "default"

    def _resolve(self) -> Optional[CredentialSource]:
        name = self._profile()
        settings, why = profile_settings(name, self.environ)
        if settings is None:
            self._reason = why
            return None
        signature = tuple(sorted(settings.items()))
        if self._delegate is not None and signature == self._signature:
            return self._delegate
        self._delegate, self._signature = self._build(name, settings), signature
        if self._delegate is None:
            self._reason = "has no aws_access_key_id / aws_secret_access_key"
        return self._delegate

    def _build(self, name: str, s: Mapping[str, str]) -> Optional[CredentialSource]:
        if s.get("role_arn"):
            if s.get("mfa_serial"):
                raise LLMError(f"profile [{name}] needs MFA (mfa_serial), which is not supported; use a role "
                               "without MFA or credential_process")
            if s.get("web_identity_token_file"):
                return WebIdentitySource(s["role_arn"], s["web_identity_token_file"], s.get("role_session_name", ""),
                                         self.environ)
            if bool(s.get("source_profile")) == bool(s.get("credential_source")):
                raise LLMError(f"profile [{name}] needs one of source_profile or credential_source (not both)")
            if self.depth >= MAX_DEPTH:
                raise LLMError(f"profile [{name}]: the source_profile chain is circular or too deep")
            if s.get("source_profile"):
                source: CredentialSource = ProfileSource(s["source_profile"], self.environ, self.depth + 1)
            elif s["credential_source"] in _SOURCES:
                source = _SOURCES[s["credential_source"]](self.environ)
            else:
                raise LLMError(f"profile [{name}]: unknown credential_source {s['credential_source']!r}")
            return AssumeRoleSource(s["role_arn"], source, s.get("role_session_name", ""), s.get("external_id", ""),
                                    int(s.get("duration_seconds") or 3600), self.environ)
        if s.get("sso_session") or s.get("sso_start_url"):
            return SsoSource(name, s, self.environ)
        if s.get("credential_process"):
            return ProcessSource(s["credential_process"])
        if s.get("aws_access_key_id") and s.get("aws_secret_access_key"):
            return StaticSource(s["aws_access_key_id"], s["aws_secret_access_key"], s.get("aws_session_token"))
        return None

    def available(self) -> bool:
        return self._resolve() is not None

    def missing(self) -> str:
        self._resolve()
        return self._reason

    def get(self) -> AwsCredentials:
        delegate = self._resolve()
        if delegate is None:
            raise LLMError(f"profile [{self._profile()}] cannot provide credentials ({self._reason})")
        return delegate.get()


class StaticSource(CredentialSource):
    name = "static keys"

    def __init__(self, access_key: str, secret_key: str, token: Optional[str] = None) -> None:
        super().__init__()
        self._value = AwsCredentials(access_key, secret_key, token or None)

    def fetch(self) -> Tuple[AwsCredentials, Optional[float]]:
        return self._value, None


class AwsCredentialChain(CredentialChain):
    """The sources above, in the order the module docstring gives."""

    HINT = ("Set the AWS_* environment variables, name a profile, pass credentials=, or use a Bedrock API key "
            "(api_key=)")

    @classmethod
    def default(cls, profile: Optional[str] = None, environ: Optional[Mapping[str, str]] = None) -> "AwsCredentialChain":
        env = _env(environ)
        if profile:
            return cls([ProfileSource(profile, env)], "AWS credentials", cls.HINT)
        return cls([EnvironmentSource(env), EnvironmentWebIdentity(environ=env), ProfileSource(None, env),
                    ContainerSource(env), ImdsSource(env)], "AWS credentials", cls.HINT)

    def get(self) -> AwsCredentials:
        return super().get()


def find_credentials(profile: Optional[str] = None, environ: Optional[Mapping[str, str]] = None) -> AwsCredentials:
    """Credentials from the standard places, resolved afresh (a provider keeps its own chain, which caches)."""
    return AwsCredentialChain.default(profile, environ).get()
