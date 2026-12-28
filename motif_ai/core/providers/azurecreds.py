"""Azure managed identity tokens for Azure OpenAI (M7b-5b-3): ``AzureOpenAIChat(token_provider=azure_managed_identity())``.

A managed identity is the Azure identity attached to a VM, App Service, Function or container, so no key is
stored.  :func:`azure_managed_identity` returns a callable that gives an access token string (the shape
``token_provider=`` takes); the token is cached until shortly before it expires and shared by threads.  Two
places are tried, in this order, and a place that applies but fails is an error:

1. **App Service / Functions** (``IDENTITY_ENDPOINT`` and ``IDENTITY_HEADER`` set):
   ``GET {IDENTITY_ENDPOINT}?api-version=2019-08-01&resource=R[&client_id=C]`` with ``X-IDENTITY-HEADER``;
2. **Virtual machines** (the instance metadata service):
   ``GET http://169.254.169.254/metadata/identity/oauth2/token?api-version=2018-02-01&resource=R[&client_id=C]``
   with ``Metadata: true``; an unreachable service means "no managed identity here".

``client_id`` picks one user-assigned identity (none: the system-assigned one).  The resource defaults to
``https://cognitiveservices.azure.com`` (the audience Azure OpenAI documents for Microsoft Entra tokens).
*Not confirmed by a live check (RG-1):* that resource value for Azure OpenAI, and the reply fields
(``access_token``, ``expires_in`` / ``expires_on``); a reply without an expiry is not cached.  Not supported
(spec §22A): Azure Arc, service principals from ``AZURE_CLIENT_ID`` / ``AZURE_CLIENT_SECRET`` / ``AZURE_TENANT_ID``,
and Azure CLI login.

Hardening: calls go through :func:`credentials.http_call` (no proxy, no redirect, short timeout, size cap); an
``IDENTITY_ENDPOINT`` must be https or a local address (a variable set by an attacker must not receive the
identity header); errors never carry a token or a response body.
"""
from __future__ import annotations

import json
import os
from typing import Callable, Mapping, Optional, Tuple
from urllib.parse import urlencode, urlsplit

from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers import credentials as base
from motif_ai.core.providers.credentials import (CredentialChain, CredentialSource, SourceUnavailable,
                                                 SourceUnreachable, http_call)

RESOURCE = "https://cognitiveservices.azure.com"
IMDS_ENDPOINT = "http://169.254.169.254/metadata/identity/oauth2/token"
_LOCAL = {"127.0.0.1", "localhost", "::1", "169.254.169.254"}
_MAX = 64 * 1024


def _token(status: int, body: bytes, what: str) -> Tuple[str, Optional[float]]:
    """``(token, expiry or None)``; an expiry is read from ``expires_in`` (seconds), else ``expires_on`` (epoch)."""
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
    expires: Optional[float] = None
    try:
        if reply.get("expires_in") is not None:
            expires = base.now() + float(reply["expires_in"])
        elif reply.get("expires_on") is not None:
            expires = float(reply["expires_on"])
    except (TypeError, ValueError):
        expires = None                                            # unreadable: do not cache
    return str(reply["access_token"]), expires if expires is not None else base.now()


class ManagedIdentitySource(CredentialSource):
    """Base of the two sources: it builds the query and reads the reply; ``fetch`` knows the address."""

    cache = True

    def __init__(self, client_id: Optional[str] = None, resource: str = RESOURCE) -> None:
        super().__init__()
        if not (isinstance(resource, str) and resource.startswith("https://")):
            raise ValueError("resource must be an https URL such as 'https://cognitiveservices.azure.com'")
        self.client_id, self.resource = client_id, resource

    def query(self, api_version: str) -> str:
        params = {"api-version": api_version, "resource": self.resource}
        if self.client_id:
            params["client_id"] = self.client_id
        return urlencode(params)


class AppServiceSource(ManagedIdentitySource):
    name = "App Service managed identity"

    def __init__(self, client_id: Optional[str] = None, resource: str = RESOURCE,
                 environ: Optional[Mapping[str, str]] = None) -> None:
        super().__init__(client_id, resource)
        self.environ = os.environ if environ is None else environ

    def available(self) -> bool:
        return bool(self.environ.get("IDENTITY_ENDPOINT") and self.environ.get("IDENTITY_HEADER"))

    def missing(self) -> str:
        return "IDENTITY_ENDPOINT / IDENTITY_HEADER not set"

    def fetch(self) -> Tuple[str, Optional[float]]:
        endpoint = self.environ["IDENTITY_ENDPOINT"]
        parts = urlsplit(endpoint)
        if not (parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in _LOCAL)):
            raise LLMError("IDENTITY_ENDPOINT is neither https nor a local address; "
                           "refusing to send the identity header there")
        status, _, body = http_call("GET", f"{endpoint}?{self.query('2019-08-01')}", what="the App Service identity endpoint",
                                    headers={"X-IDENTITY-HEADER": self.environ["IDENTITY_HEADER"]}, max_bytes=_MAX)
        return _token(status, body, "the App Service identity endpoint")


class ImdsSource(ManagedIdentitySource):
    name = "Azure instance metadata (virtual machine identity)"

    def __init__(self, client_id: Optional[str] = None, resource: str = RESOURCE,
                 endpoint: str = IMDS_ENDPOINT, timeout: float = 2.0) -> None:
        super().__init__(client_id, resource)
        self.endpoint, self.timeout = endpoint, timeout

    def fetch(self) -> Tuple[str, Optional[float]]:
        try:
            status, _, body = http_call("GET", f"{self.endpoint}?{self.query('2018-02-01')}", headers={"Metadata": "true"},
                                        timeout=self.timeout, max_bytes=_MAX, what="the Azure metadata service")
        except SourceUnreachable as exc:
            raise SourceUnavailable(str(exc)) from None
        if status in (400, 404):
            raise SourceUnavailable("the Azure metadata service has no managed identity for this machine"
                                    + (" and client_id" if self.client_id else ""))
        return _token(status, body, "the Azure metadata service")


class AzureCredentialChain(CredentialChain):
    """App Service identity, then the virtual machine identity; ``get()`` is an access token string."""

    @classmethod
    def default(cls, client_id: Optional[str] = None, resource: str = RESOURCE,
                environ: Optional[Mapping[str, str]] = None) -> "AzureCredentialChain":
        return cls([AppServiceSource(client_id, resource, environ), ImdsSource(client_id, resource)],
                   what="Azure managed identity",
                   hint="Run on Azure with a managed identity, or pass api_key= to AzureOpenAIChat")


def azure_managed_identity(client_id: Optional[str] = None, resource: str = RESOURCE,
                           environ: Optional[Mapping[str, str]] = None) -> Callable[[], str]:
    """A ``token_provider`` for Azure OpenAI that uses the managed identity of the machine it runs on."""
    return AzureCredentialChain.default(client_id, resource, environ).get
