"""Where Google credentials come from (M7b-5b-2): Application Default Credentials (ADC) for Vertex AI.

:meth:`GoogleCredentialChain.default` (the factory) follows Google's documented order; the first source that
applies is used and a source that applies but fails is an error:

1. the file named by ``GOOGLE_APPLICATION_CREDENTIALS`` (a service account key or an authorized-user file);
2. the gcloud file, ``~/.config/gcloud/application_default_credentials.json``
   (``%APPDATA%\\gcloud\\...`` on Windows; ``CLOUDSDK_CONFIG`` names another gcloud directory);
3. the metadata server of Google Cloud (Compute Engine, GKE, Cloud Run: the attached service account).

What a *value* is: an OAuth access token string (scope ``cloud-platform``), cached until shortly before it
expires and shared by concurrent callers (see :class:`credentials.CredentialSource`).

* **service account key**: a signed JWT (RS256) is exchanged for a token.  RS256 is RSA, which the standard
  library does not have, so the ``cryptography`` package is imported **only here and only when such a key is
  used**; without it the error says ``pip install cryptography`` and nothing else in MotifAI needs it;
* **authorized user** (what ``gcloud auth application-default login`` writes): the refresh token is exchanged
  for a token;
* **metadata server**: ``GET .../instance/service-accounts/default/token`` with ``Metadata-Flavor: Google``;
  ``GCE_METADATA_HOST`` names another host.

Not supported, with a clear error (spec §22A): workload identity federation (``external_account``) and
impersonated-service-account files.  *Not stated by the Google pages we could read, and confirmed by a live check
(RG-1):* the field names of an authorized-user file and of a service account key beyond ``client_email`` and
``private_key``, ``GCE_METADATA_HOST``, and the metadata address used.  Tested against local fake services.

Hardening: every call goes through :func:`credentials.http_call` (no proxy, no redirect, short timeout, size
cap); a ``token_uri`` that is neither https nor loopback is refused (a key file must not send a signed
assertion to a stranger); errors carry the OAuth error code and never a token, a key or a response body.
"""
from __future__ import annotations

import base64
import json
import os
from typing import Any, Mapping, Optional, Tuple
from urllib.parse import urlencode, urlsplit

from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers import credentials as base
from motif_ai.core.providers.credentials import (CredentialChain, CredentialSource, SourceUnavailable,
                                                 SourceUnreachable, http_call)

TOKEN_URI = "https://oauth2.googleapis.com/token"
SCOPE = "https://www.googleapis.com/auth/cloud-platform"
METADATA_HOST = "169.254.169.254"
METADATA_PATH = "/computeMetadata/v1/instance/service-accounts/default/token"
HINT = ("Run `gcloud auth application-default login`, set GOOGLE_APPLICATION_CREDENTIALS to a key file, "
        "run on Google Cloud with a service account, or pass api_key= (an access token)")
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_MAX_JSON = 64 * 1024


def _env(environ: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def _b64(data: bytes) -> bytes:
    return base64.urlsafe_b64encode(data).rstrip(b"=")


def gcloud_file(environ: Mapping[str, str]) -> str:
    folder = environ.get("CLOUDSDK_CONFIG")
    if not folder:
        appdata = environ.get("APPDATA")
        folder = os.path.join(appdata, "gcloud") if appdata and os.name == "nt" else \
            os.path.join(os.path.expanduser("~"), ".config", "gcloud")
    return os.path.join(folder, "application_default_credentials.json")


def _check_token_uri(uri: str) -> str:
    parts = urlsplit(uri or "")
    if parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in _LOOPBACK):
        return uri
    raise LLMError("the credentials file names a token_uri that is not https; refusing to send credentials there")


def _token(status: int, body: bytes, what: str) -> Tuple[str, float]:
    """``(access token, expiry)`` of an OAuth token reply; the error names the OAuth code, nothing else."""
    try:
        reply = json.loads(body)
    except ValueError:
        reply = None
    if not isinstance(reply, dict):
        raise LLMError(f"{what} answered HTTP {status} without JSON")
    if status != 200 or not reply.get("access_token"):
        code = reply.get("error")
        raise LLMError(f"{what} refused the request (HTTP {status}"
                       + (f", {code}" if isinstance(code, str) and len(code) < 60 else "") + ")")
    try:
        lifetime = float(reply.get("expires_in") or 3600)
    except (TypeError, ValueError):
        lifetime = 3600.0
    return str(reply["access_token"]), base.now() + lifetime


class GoogleSource(CredentialSource):
    """Base of the Google sources: tokens are cached; ``project`` is what the source knows of the project."""

    cache = True

    def project(self) -> Optional[str]:
        return None


class ServiceAccountSource(GoogleSource):
    name = "service account key"

    def __init__(self, info: Mapping[str, Any]) -> None:
        super().__init__()
        self._info = info

    def project(self) -> Optional[str]:
        return self._info.get("project_id") or None

    def _sign(self, data: bytes) -> bytes:
        try:
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import padding
        except ImportError:
            raise LLMError("a Google service account key is signed with RSA, which needs the 'cryptography' "
                           "package: pip install cryptography (or use gcloud's login or a metadata server)"
                           ) from None
        try:
            key = serialization.load_pem_private_key(str(self._info["private_key"]).encode(), password=None)
            return key.sign(data, padding.PKCS1v15(), hashes.SHA256())
        except Exception as exc:                                  # a bad key: never show its text
            raise LLMError(f"the service account private_key cannot be used ({type(exc).__name__})") from None

    def fetch(self) -> Tuple[str, float]:
        email, pem = self._info.get("client_email"), self._info.get("private_key")
        if not (isinstance(email, str) and isinstance(pem, str) and email and pem):
            raise LLMError("the service account key has no client_email or private_key")
        uri = _check_token_uri(self._info.get("token_uri") or TOKEN_URI)
        issued = int(base.now())
        head = _b64(json.dumps({"alg": "RS256", "typ": "JWT"}, separators=(",", ":")).encode())
        claims = _b64(json.dumps({"iss": email, "scope": SCOPE, "aud": uri, "iat": issued, "exp": issued + 3600},
                                 separators=(",", ":")).encode())
        signing = head + b"." + claims
        jwt = (signing + b"." + _b64(self._sign(signing))).decode()
        form = urlencode({"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": jwt})
        status, _, body = http_call("POST", uri, data=form, what="the Google token service",
                                    headers={"Content-Type": "application/x-www-form-urlencoded"}, max_bytes=_MAX_JSON)
        return _token(status, body, "the Google token service")


class AuthorizedUserSource(GoogleSource):
    name = "authorized user"

    def __init__(self, info: Mapping[str, Any]) -> None:
        super().__init__()
        self._info = info

    def project(self) -> Optional[str]:
        return self._info.get("quota_project_id") or None

    def fetch(self) -> Tuple[str, float]:
        fields = {k: self._info.get(k) for k in ("client_id", "client_secret", "refresh_token")}
        missing = [k for k, v in fields.items() if not (isinstance(v, str) and v)]
        if missing:
            raise LLMError("the authorized-user file has no " + ", ".join(missing))
        uri = _check_token_uri(self._info.get("token_uri") or TOKEN_URI)
        form = urlencode({**fields, "grant_type": "refresh_token"})
        status, _, body = http_call("POST", uri, data=form, what="the Google token service",
                                    headers={"Content-Type": "application/x-www-form-urlencoded"}, max_bytes=_MAX_JSON)
        return _token(status, body, "the Google token service")


class MetadataSource(GoogleSource):
    name = "Google Cloud metadata server"

    def __init__(self, environ: Optional[Mapping[str, str]] = None, timeout: float = 1.0) -> None:
        super().__init__()
        self.environ, self.timeout = _env(environ), timeout

    def fetch(self) -> Tuple[str, float]:
        host = self.environ.get("GCE_METADATA_HOST") or METADATA_HOST
        try:
            status, _, body = http_call("GET", f"http://{host}{METADATA_PATH}", headers={"Metadata-Flavor": "Google"},
                                        timeout=self.timeout, max_bytes=_MAX_JSON, what="the metadata server")
        except SourceUnreachable as exc:
            raise SourceUnavailable(str(exc)) from None
        if status == 404:
            raise SourceUnavailable("the metadata server has no default service account")
        return _token(status, body, "the metadata server")


class FileSource(GoogleSource):
    """A credentials JSON file, read when a token is needed; its ``type`` picks the way to get the token."""

    def __init__(self, path: str, label: str) -> None:
        super().__init__()
        self.path, self.name = path, label
        self._delegate: Optional[GoogleSource] = None

    def available(self) -> bool:
        return os.path.isfile(self.path)

    def missing(self) -> str:
        return "no such file"

    def _load(self) -> GoogleSource:
        if self._delegate is None:
            try:
                with open(self.path, "rb") as handle:
                    raw = handle.read(_MAX_JSON + 1)
                info = json.loads(raw) if len(raw) <= _MAX_JSON else None
            except (OSError, ValueError):
                info = None
            if not isinstance(info, dict):
                raise LLMError(f"cannot read credentials from {self.path} (not a JSON object, or too large)")
            kind = info.get("type")
            if kind == "service_account":
                self._delegate = ServiceAccountSource(info)
            elif kind == "authorized_user":
                self._delegate = AuthorizedUserSource(info)
            else:
                raise LLMError(f"{self.path} is a credentials file of type {str(kind)[:40]!r}, which is not "
                               "supported yet (supported: service_account, authorized_user)")
        return self._delegate

    def project(self) -> Optional[str]:
        try:
            return self._load().project()
        except LLMError:
            return None

    def fetch(self) -> Tuple[str, float]:
        return self._load().fetch()


class GoogleCredentialChain(CredentialChain):
    """The Application Default Credentials chain; its ``get()`` is an access token."""

    @classmethod
    def default(cls, environ: Optional[Mapping[str, str]] = None) -> "GoogleCredentialChain":
        env = _env(environ)
        sources = []
        named = env.get("GOOGLE_APPLICATION_CREDENTIALS")
        if named:
            sources.append(_Named(named))
        else:
            sources.append(_Unset())
        sources.append(FileSource(gcloud_file(env), f"gcloud login file ({gcloud_file(env)})"))
        sources.append(MetadataSource(env))
        return cls(sources, what="Google credentials", hint=HINT)

    def project(self) -> Optional[str]:
        """The project the first applicable source knows (a service account key names one), else ``None``."""
        for source in self.sources:
            if source.available():
                return source.project() if isinstance(source, GoogleSource) else None
        return None


class _Unset(GoogleSource):
    name = "GOOGLE_APPLICATION_CREDENTIALS"

    def available(self) -> bool:
        return False

    def missing(self) -> str:
        return "not set"


class _Named(FileSource):
    """The file ``GOOGLE_APPLICATION_CREDENTIALS`` names: set but missing is an error, not a fall-through."""

    def __init__(self, path: str) -> None:
        super().__init__(path, "GOOGLE_APPLICATION_CREDENTIALS")

    def available(self) -> bool:
        return True

    def _load(self) -> GoogleSource:
        if not os.path.isfile(self.path):
            raise LLMError(f"GOOGLE_APPLICATION_CREDENTIALS names {self.path}, which does not exist")
        return super()._load()


def find_access_token(environ: Optional[Mapping[str, str]] = None) -> str:
    return GoogleCredentialChain.default(environ).get()
