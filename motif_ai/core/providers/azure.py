"""Azure OpenAI, v1 route: ``LLM(provider="azure-openai")`` (Chat) and ``"azure-openai-responses"`` (M7b-4).

Azure serves the OpenAI wire formats under its own address, key header and a few extras, so these are
short subclasses of :class:`OpenAIChat` and :class:`OpenAIResponses` (all of them :class:`Provider`s);
what they say is only what differs.  From Microsoft's published reference (items marked *unverified* are
not stated by the pages we could read and are confirmed by a live check, spec §22A):

* address: ``{endpoint}/openai/v1/chat/completions`` and ``/openai/v1/responses``; no ``api-version`` (the
  v1 route does not need one).  ``endpoint`` is the resource, ``https://NAME.openai.azure.com`` (or
  ``https://NAME.services.ai.azure.com``); a trailing ``/openai`` or ``/openai/v1`` is accepted.
  ``model=`` is your **deployment name**.  For a resource that has only the classic form, give
  ``api_version=`` (``AzureOpenAIChat(api_version="2024-10-21")``): Chat then goes to
  ``{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=...`` and Responses to
  ``{endpoint}/openai/responses?api-version=...``; without it the v1 route is used, as before;
* key: the ordinary ``api_key=``, sent as the ``api-key`` header.  Microsoft Entra ID: pass
  ``token_provider=<callable returning a token string>`` (called for each request, so it can refresh; no
  Azure SDK is needed, plug in ``azure-identity`` yourself), sent as ``Authorization: Bearer``.  Both
  together, or neither (and no such header in ``LLM(headers=...)``), is an ``LLMError`` before anything
  is sent;
* **retry hint**: a 429 carries ``retry-after-ms`` (milliseconds); it is read first, then ``Retry-After``;
* **content filter**: a filtered reply has ``finish_reason: content_filter`` (a cut, like everywhere); when
  a filter fired, ``meta["content_filter"]`` holds the ``prompt`` and/or ``completion`` filter results
  (nothing is added to an unfiltered reply).  A filtered *prompt* is an HTTP 400 with code
  ``content_filter``: its error names the categories that fired (*unverified:* the shape of the inner
  error; without it the server's own message is shown) and it is not retried;
* streaming: ``stream_options.include_usage`` is sent unless ``LLM(stream_usage=False)`` (*unverified* on
  the v1 route); a first chunk with no ``choices`` (filter results) is skipped by the stream reader;
* Responses: the failure events ``server_error``, ``too_many_requests``, ``forbidden`` and ``user_error``
  are errors in the stream (the HTTP status of such a stream is 200), as are ``error`` and ``response.failed``.

Everything else (parameters, tools, structured output, reasoning items as ``provider_state``) is the OpenAI
class's behaviour, unchanged.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional
from urllib.parse import quote

from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers.base import Provider, Reply, header_value
from motif_ai.core.providers.openai_chat import OpenAIChat
from motif_ai.core.providers.openai_responses import OpenAIResponses

_SUFFIXES = ("/openai/v1", "/openai")
_FAILURE_EVENTS = ("server_error", "too_many_requests", "forbidden", "user_error")


def _fired(node: Any) -> bool:
    """``True`` when a filter result (any depth) says ``filtered: true``."""
    if isinstance(node, dict):
        return node.get("filtered") is True or any(_fired(v) for v in node.values())
    if isinstance(node, list):
        return any(_fired(v) for v in node)
    return False


def _categories(node: Any) -> List[str]:
    """The names of the categories whose result says ``filtered: true``."""
    found: List[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, dict) and value.get("filtered") is True:
                severity = value.get("severity")
                found.append(f"{key} ({severity})" if severity else key)
            else:
                found.extend(_categories(value))
    return found


class AzureAccess(Provider):
    """Address, credentials and retry hint of Azure OpenAI (combined with an OpenAI wire format)."""

    suffix = ""
    #: classic form only: ``True`` when the deployment (``llm.model``) is in the path (Chat), not the body
    deployment_in_path = False

    def __init__(self, token_provider: Optional[Callable[[], str]] = None,
                 api_version: Optional[str] = None) -> None:
        if token_provider is not None and not callable(token_provider):
            raise TypeError("token_provider must be a callable returning the access token")
        if api_version is not None and not (isinstance(api_version, str) and api_version.strip()):
            raise TypeError("api_version must be a non-empty string such as '2024-10-21'")
        self.token_provider = token_provider
        #: ``None``: the v1 route (no version).  A string: the classic form with that ``api-version``.
        self.api_version = api_version.strip() if api_version else None

    def _resource(self, llm: Any) -> str:
        """The address of the Azure resource, without ``/openai``."""
        if not llm.endpoint:
            raise LLMError("Azure OpenAI needs the endpoint of your resource, e.g. "
                           "https://NAME.openai.azure.com", model=llm.model)
        base = llm.endpoint.rstrip("/")
        for tail in _SUFFIXES:
            if base.endswith(tail):
                base = base[: -len(tail)]
                break
        return base

    def files_url(self, llm: Any, tail: str = "") -> str:
        """The Files API: ``/openai/v1/files`` on the v1 route, ``/openai/files?api-version=`` in the classic form."""
        base = self._resource(llm)
        if self.api_version is None:
            return f"{base}/openai/v1/files{tail}"
        return f"{base}/openai/files{tail}?api-version={quote(self.api_version, safe='')}"

    def url(self, llm: Any) -> str:
        base = self._resource(llm)
        if self.api_version is None:
            return f"{base}/openai/v1{self.suffix}"
        query = f"?api-version={quote(self.api_version, safe='')}"
        if not self.deployment_in_path:
            return f"{base}/openai{self.suffix}{query}"
        if not llm.model:
            raise LLMError("the classic Azure form puts the deployment in the address: pass model= (the name of "
                           "your deployment)", endpoint=llm.endpoint)
        return f"{base}/openai/deployments/{quote(llm.model, safe='')}{self.suffix}{query}"

    def headers(self, llm: Any) -> Dict[str, str]:
        hdrs: Dict[str, str] = {"Content-Type": "application/json"}
        given = {k.lower() for k in llm._extra_headers}
        if llm.api_key and self.token_provider is not None:
            raise LLMError("give an api_key or a token_provider for Azure OpenAI, not both",
                           endpoint=llm.endpoint, model=llm.model)
        if llm.api_key:
            hdrs["api-key"] = llm.api_key
        elif self.token_provider is not None:
            try:
                token = self.token_provider()
            except Exception as exc:                                         # noqa: BLE001
                raise LLMError(f"the token_provider failed: {type(exc).__name__}: {exc}",
                               endpoint=llm.endpoint, model=llm.model) from exc
            if not isinstance(token, str) or not token.strip():
                raise LLMError("the token_provider returned no token (it must return a string)",
                               endpoint=llm.endpoint, model=llm.model)
            hdrs["Authorization"] = f"Bearer {token.strip()}"
        elif not given & {"api-key", "authorization"}:
            raise LLMError("Azure OpenAI needs credentials: pass api_key=, or token_provider= for "
                           "Microsoft Entra ID", endpoint=llm.endpoint, model=llm.model)
        hdrs.update(llm._extra_headers)
        return hdrs

    def retry_after(self, headers: Mapping[str, str]) -> Optional[float]:
        raw = header_value(headers, "retry-after-ms")
        try:
            if raw is not None:
                return max(float(raw) / 1000.0, 0.0)
        except (TypeError, ValueError):
            pass
        return super().retry_after(headers)

    def error_detail(self, body: Any) -> Optional[str]:
        error = body.get("error") if isinstance(body, dict) else None
        if not isinstance(error, dict) or error.get("code") != "content_filter":
            return None
        categories = _categories((error.get("innererror") or {}).get("content_filter_result"))
        message = error.get("message") or "the prompt was filtered"
        return f"{message} (content filter: {', '.join(categories)})" if categories else message


class AzureOpenAIChat(AzureAccess, OpenAIChat):
    name = "azure-openai"
    suffix = "/chat/completions"
    deployment_in_path = True

    def build_request(self, llm: Any, messages: List[Dict[str, Any]], tools: Optional[list],
                      kwargs: Dict[str, Any], stream: bool = False) -> Dict[str, Any]:
        payload = super().build_request(llm, messages, tools, kwargs, stream)
        if stream and llm.stream_usage is not False:
            payload.setdefault("stream_options", {"include_usage": True})
        return payload

    def parse_reply(self, llm: Any, body: Dict[str, Any], headers: Mapping[str, str]) -> Reply:
        reply = super().parse_reply(llm, body, headers)
        found: Dict[str, Any] = {}
        if _fired(body.get("prompt_filter_results")):
            found["prompt"] = body["prompt_filter_results"]
        choice = (body.get("choices") or [{}])[0]
        if _fired(choice.get("content_filter_results")):
            found["completion"] = choice["content_filter_results"]
        if found:
            reply.meta["content_filter"] = found
        return reply


class AzureOpenAIResponses(AzureAccess, OpenAIResponses):
    name = "azure-openai-responses"
    suffix = "/responses"
    error_events = OpenAIResponses.error_events + _FAILURE_EVENTS
