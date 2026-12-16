"""Connecting to AgentOS: settings from the environment and gRPC channels.

AgentOS announces itself with environment variables (see
``docs/design/agent-memory.md``).  Reading them is all the SDK does to decide
whether it is deployed in AgentOS: no import and no network call.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Optional

import grpc

from motif_ai.core.exceptions import MemoryStoreError

ENV_STATE = "MOTIF_AGENTOS_STATE_DB_BACKEND"
ENV_EMBEDDER = "MOTIF_AGENTOS_EMBEDDER_BACKEND"
ENV_API_KEY = "MOTIF_AGENTOS_API_KEY"
ENV_CA_FILE = "MOTIF_AGENTOS_CA_FILE"
ENV_ALLOW_INSECURE = "MOTIF_AGENTOS_ALLOW_INSECURE"
ENV_TIMEOUT = "MOTIF_AGENTOS_TIMEOUT"

API_KEY_HEADER = "x-api-key"
DEFAULT_TIMEOUT = 10.0
_MAX_MESSAGE_BYTES = 64 * 1024 * 1024
_TRUE = ("1", "true", "yes", "on")


def _env(name: str) -> Optional[str]:
    value = os.environ.get(name, "").strip()
    return value or None


@dataclass(frozen=True)
class AgentOSSettings:
    """Where AgentOS is and how to authenticate.  The API key is never shown in ``repr``."""

    state_url: Optional[str] = None
    embedder_url: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)
    ca_file: Optional[str] = None
    allow_insecure: bool = False
    timeout: float = DEFAULT_TIMEOUT

    @classmethod
    def from_env(cls) -> "AgentOSSettings":
        timeout = _env(ENV_TIMEOUT)
        try:
            seconds = float(timeout) if timeout else DEFAULT_TIMEOUT
        except ValueError as exc:
            raise MemoryStoreError(f"{ENV_TIMEOUT} must be a number of seconds; got {timeout!r}.") from exc
        if seconds <= 0:
            raise MemoryStoreError(f"{ENV_TIMEOUT} must be greater than zero.")
        return cls(
            state_url=_env(ENV_STATE),
            embedder_url=_env(ENV_EMBEDDER),
            api_key=_env(ENV_API_KEY),
            ca_file=_env(ENV_CA_FILE),
            allow_insecure=(_env(ENV_ALLOW_INSECURE) or "").lower() in _TRUE,
            timeout=seconds,
        )


def _split_url(url: str, variable: str):
    """Return ``(target, secure)``.

    ``grpcs://host:port`` and a bare ``host:port`` use TLS; ``grpc://host:port``
    is plaintext.
    """
    if "://" not in url:
        return url, True
    scheme, _, target = url.partition("://")
    if scheme not in ("grpc", "grpcs") or not target:
        raise MemoryStoreError(
            f"{variable} must look like grpcs://host:port (TLS) or grpc://host:port "
            f"(plaintext, development only); got {url!r}."
        )
    return target, scheme == "grpcs"


def open_channel(url: str, settings: AgentOSSettings, variable: str) -> grpc.Channel:
    """Open a channel to ``url``: TLS by default, the API key as call credentials.

    Plaintext needs ``MOTIF_AGENTOS_ALLOW_INSECURE=1`` and is refused when an API
    key is set, so the key never travels unencrypted.
    """
    target, secure = _split_url(url, variable)
    options = [
        ("grpc.enable_http_proxy", 0),
        ("grpc.max_receive_message_length", _MAX_MESSAGE_BYTES),
        ("grpc.max_send_message_length", _MAX_MESSAGE_BYTES),
    ]
    if not secure:
        if not settings.allow_insecure:
            raise MemoryStoreError(
                f"{variable} uses plaintext gRPC ({url!r}). Use grpcs:// or, for local "
                f"development only, set {ENV_ALLOW_INSECURE}=1."
            )
        if settings.api_key:
            raise MemoryStoreError(
                f"{ENV_API_KEY} is set but {variable} is plaintext; refusing to send "
                "the API key unencrypted. Use grpcs://."
            )
        return grpc.insecure_channel(target, options=options)

    root_certificates = None
    if settings.ca_file:
        try:
            with open(settings.ca_file, "rb") as handle:
                root_certificates = handle.read()
        except OSError as exc:
            raise MemoryStoreError(f"Cannot read {ENV_CA_FILE} ({settings.ca_file}): {exc}") from exc
    credentials = grpc.ssl_channel_credentials(root_certificates=root_certificates)
    if settings.api_key:
        key = settings.api_key

        def add_key(context, callback):
            callback(((API_KEY_HEADER, key),), None)

        credentials = grpc.composite_channel_credentials(
            credentials, grpc.metadata_call_credentials(add_key, name="motif-api-key")
        )
    return grpc.secure_channel(target, credentials, options=options)


def call_with_retry(make_call, retry, what: str):
    """Run ``make_call()``; on a retryable gRPC error wait and try again, as ``retry`` says.

    ``retry`` is a :class:`~motif_ai.core.memory.RetryPolicy` or ``None`` (no retries).
    A final failure is raised as :class:`MemoryStoreError`.
    """
    attempts = retry.max_attempts if retry is not None else 1
    failed = 0
    while True:
        try:
            return make_call()
        except grpc.RpcError as exc:
            failed += 1
            code = exc.code().name if hasattr(exc, "code") and exc.code() else ""
            if failed >= attempts or code not in retry.retry_on:
                suffix = f" after {failed} attempts" if failed > 1 else ""
                raise MemoryStoreError(
                    f"AgentOS {what} failed{suffix} ({describe_error(exc)})."
                ) from exc
            time.sleep(retry.delay(failed))


def describe_error(exc: grpc.RpcError) -> str:
    code = exc.code() if hasattr(exc, "code") else None
    details = exc.details() if hasattr(exc, "details") else str(exc)
    return f"{code.name if code else 'error'}: {details}"
