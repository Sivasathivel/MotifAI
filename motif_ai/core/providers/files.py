"""Files APIs (M8g-1): send a file to a provider once, then refer to it by the id (or address) it gives.

    part = llm.upload("report.pdf")                       # -> a MediaPart that holds the provider's file id
    wf.send("Analyst", "Summarise it", parts=[part])
    llm.delete_file(part)

``LLM.upload`` and ``LLM.delete_file`` (and ``*_async``) call the provider's ``upload_file`` and ``delete_file``;
a wire format with no Files API raises an ``LLMError`` that says so.  This module holds what the providers share:

* :class:`FileSource`: what is sent (a path, bytes or a ``MediaPart`` with bytes), checked before anything is
  sent: size against ``MediaLimits.max_upload_bytes``, the type against the allowed list and, where the type has
  a known signature, against the first bytes; the name made safe for a header.
* :class:`StreamBody` / :class:`MultipartBody`: a body read from the file in blocks, with its length known, so a
  large upload is never held in memory (``requests`` would read a file into memory for a multipart form).
* :func:`file_call`: one request with the retry rules of a chat call (the provider's say, ``Retry-After``,
  back-off, ``retry_max_delay``), the provider's concurrency limit and its adaptive feedback.  Credentials are
  only in the request headers; no error, event or repr holds them.  An upload that is retried after the server
  may have stored it can leave an unused file at the provider (the id of the first is never seen).

The OpenAI form (``POST /files``, ``purpose``) is the mixin :class:`OpenAIFiles`, used by the Chat, Responses and
Azure providers; Anthropic and Gemini have their own in their modules.
"""
from __future__ import annotations

import hashlib
import io
import mimetypes
import os
import re
import secrets
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterator, Optional
from urllib.parse import urlsplit

import requests

from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers.media import (MediaLimits, MediaPart, _same, _check_mime, media_limits, sniff_mime)

BLOCK = 1024 * 1024
_ID = re.compile(r"\A[A-Za-z0-9_:~=+-][A-Za-z0-9._:~=+-]{0,299}\Z")   # what a provider's file id may look like
_UNSAFE_NAME = re.compile(r"[\x00-\x1f\x7f\"\\/]")


def safe_name(name: Optional[str], default: str = "file") -> str:
    """A file name that cannot break a header or a form field (no path, quote, backslash or control character)."""
    base = os.path.basename((name or "").replace("\\", "/"))
    base = _UNSAFE_NAME.sub("_", base).strip(" .")[:200]
    return base or default


def check_id(file_id: Any, provider: str) -> str:
    """A file id taken from a reply: a short token of safe characters, else an ``LLMError`` (never used in an
    address or message unchecked)."""
    if not (isinstance(file_id, str) and _ID.match(file_id) and ".." not in file_id):
        raise LLMError(f"the {provider} Files API answered without a usable file id")
    return file_id


@dataclass(frozen=True)
class FileSource:
    """What an upload sends."""

    name: str
    mime_type: str
    size: int
    path: Optional[str] = None
    data: Optional[bytes] = None

    def open(self) -> Any:
        return open(self.path, "rb") if self.path is not None else io.BytesIO(self.data or b"")

    @classmethod
    def of(cls, source: Any, mime_type: Optional[str] = None, name: Optional[str] = None,
           limits: Optional[MediaLimits] = None) -> "FileSource":
        lim = limits or media_limits()
        path: Optional[str] = None
        data: Optional[bytes] = None
        if isinstance(source, MediaPart):
            if source.data is None:
                raise LLMError("only a media part that holds bytes can be uploaded (this one is an address or "
                               "a file id already)")
            data, mime_type, name = source.data, mime_type or source.mime_type, name or source.name
        elif isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
        elif isinstance(source, (str, os.PathLike)):
            path = os.fspath(source)
            name = name or os.path.basename(path)
        else:
            raise LLMError("upload() takes a path, bytes or a MediaPart with bytes")
        label = safe_name(name)
        head = b""
        try:
            if path is not None:
                size = os.stat(path).st_size
                with open(path, "rb") as handle:
                    head = handle.read(64)
            else:
                size = len(data or b"")
                head = (data or b"")[:64]
        except OSError as exc:
            raise LLMError(f"cannot read {label}: {exc.strerror or type(exc).__name__}") from None
        if size <= 0:
            raise LLMError(f"{label} is empty")
        if size > lim.max_upload_bytes:
            raise LLMError(f"{label} is {size} bytes, over the upload limit of {lim.max_upload_bytes} "
                           "(MediaLimits.max_upload_bytes)")
        mime = mime_type or mimetypes.guess_type(label)[0]
        if not mime:
            raise LLMError(f"cannot tell the type of {label}: pass mime_type=")
        _check_mime(mime, lim)
        if lim.check_content:
            seen = sniff_mime(head)
            if seen and not _same(mime, seen):
                raise LLMError(f"{label} is stated as {mime} but its first bytes say {seen}")
        return cls(name=label, mime_type=mime, size=size, path=path, data=data)


class StreamBody:
    """A request body read in blocks, with a known length (``requests`` then sends a Content-Length, not chunks)."""

    content_type: Optional[str] = None

    def __init__(self, source: FileSource, head: bytes = b"", tail: bytes = b"") -> None:
        self.source, self._head, self._tail = source, head, tail
        self.sha256 = ""

    def __len__(self) -> int:
        return len(self._head) + self.source.size + len(self._tail)

    def __iter__(self) -> Iterator[bytes]:
        digest = hashlib.sha256()
        if self._head:
            yield self._head
        sent = 0
        with self.source.open() as handle:
            while True:
                block = handle.read(BLOCK)
                if not block:
                    break
                sent += len(block)
                if sent > self.source.size:
                    raise LLMError(f"{self.source.name} grew while it was being uploaded")
                digest.update(block)
                yield block
        if sent != self.source.size:
            raise LLMError(f"{self.source.name} changed size while it was being uploaded")
        self.sha256 = digest.hexdigest()
        if self._tail:
            yield self._tail


class MultipartBody(StreamBody):
    """``multipart/form-data`` with text fields and one file field."""

    def __init__(self, source: FileSource, file_field: str = "file", fields: Optional[Dict[str, str]] = None) -> None:
        boundary = "motif-" + secrets.token_hex(16)
        parts = []
        for key, value in (fields or {}).items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{safe_name(key)}"\r\n\r\n'
                          f"{value}\r\n")
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
                     f'filename="{source.name}"\r\nContent-Type: {source.mime_type}\r\n\r\n')
        super().__init__(source, "".join(parts).encode("utf-8"), f"\r\n--{boundary}--\r\n".encode("ascii"))
        self.content_type = f"multipart/form-data; boundary={boundary}"


def file_call(llm: Any, method: str, url: str, *, headers: Optional[Dict[str, str]] = None,
              params: Optional[Dict[str, str]] = None, json: Any = None,
              body: Optional[Callable[[], Any]] = None, auth: bool = True) -> requests.Response:
    """One Files-API request: the provider's headers (made again for each attempt; none with ``auth=False``, for
    an address the server named), the retry rules of ``LLM._send``, the provider's concurrency limit.  ``body``
    makes a fresh body for each attempt."""
    from motif_ai.core.observability import LLMRetry, _safe_emit
    from motif_ai.core.permits import provider_permit
    hooks, trace_id, span_id, _call = llm._hooks("", "")
    last: Exception = RuntimeError("No attempts made.")
    with provider_permit(llm.endpoint):
        for attempt in range(llm.max_retries + 1):
            hdrs = {k: v for k, v in (llm.provider.headers(llm) if auth else {}).items()
                    if k.lower() != "content-type"}
            hdrs.update(headers or {})
            data = body() if body is not None else None
            if data is not None and getattr(data, "content_type", None):
                hdrs["Content-Type"] = data.content_type
            try:
                resp = llm._session().request(method, url, headers=hdrs, params=params, json=json, data=data,
                                              timeout=llm.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                reason = type(exc).__name__
                last = RuntimeError(f"the Files API request to {url.split('?')[0]!r} failed ({reason}, attempt "
                                    f"{attempt + 1}/{llm.max_retries + 1})")
                if attempt < llm.max_retries:
                    delay = llm._retry_delay(attempt, None)
                    for hook in hooks:
                        _safe_emit(hook, LLMRetry(trace_id=trace_id, span_id=span_id, endpoint=url, model="files",
                                                  attempt=attempt, delay_s=delay, reason=reason))
                    time.sleep(delay)
                    continue
                raise last from exc
            llm._report(resp)
            if resp.ok:
                return resp
            detail = llm._error_detail(resp)
            delay, source, hint, advice = llm._retry_plan(attempt, resp, detail)
            if delay is None:
                raise requests.HTTPError(f"API error {resp.status_code}: {detail}{advice}", response=resp)
            last = requests.HTTPError(f"API error {resp.status_code}: {detail}", response=resp)
            for hook in hooks:
                _safe_emit(hook, LLMRetry(trace_id=trace_id, span_id=span_id, endpoint=url, model="files",
                                          attempt=attempt, status_code=resp.status_code, delay_s=delay,
                                          reason=detail[:120], hint_source=source, hint_s=hint))
            time.sleep(delay)
    raise last


@dataclass(frozen=True)
class UploadedFile:
    """What a provider answered to an upload: the id (or, for Gemini, the address) to refer to the file by."""

    file_id: Optional[str] = None
    url: Optional[str] = None
    mime_type: Optional[str] = None
    name: Optional[str] = None
    size: int = 0

    def part(self) -> MediaPart:
        if self.url:                    # an address the provider's own API gave: its scheme is taken as it is
            scheme = urlsplit(self.url).scheme.lower()
            return MediaPart.from_url(self.url, self.mime_type, name=self.name,
                                      limits=replace(media_limits(), url_schemes=(scheme,)))
        return MediaPart.from_file_id(self.file_id or "", self.mime_type, name=self.name)


class OpenAIFiles:
    """``POST {files}`` (multipart: ``file``, ``purpose``) and ``DELETE {files}/{id}``: OpenAI and Azure OpenAI."""

    #: what the file is for; ``user_data`` is the purpose for files given to a model as input
    default_purpose = "user_data"

    def files_url(self, llm: Any, tail: str = "") -> str:
        return f"{llm.endpoint}/v1/files{tail}"

    def upload_file(self, llm: Any, source: FileSource, purpose: Optional[str] = None) -> UploadedFile:
        fields = {"purpose": purpose or self.default_purpose}
        resp = file_call(llm, "POST", self.files_url(llm), body=lambda: MultipartBody(source, "file", fields))
        answer = json_object(resp)
        return UploadedFile(file_id=check_id(answer.get("id"), "OpenAI"), mime_type=source.mime_type,
                            name=source.name, size=source.size)

    def delete_file(self, llm: Any, file_id: str) -> None:
        file_call(llm, "DELETE", self.files_url(llm, "/" + check_id(file_id, "OpenAI")))


def json_object(resp: requests.Response) -> Dict[str, Any]:
    try:
        answer = resp.json()
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        raise LLMError("the Files API answered with something that is not a JSON object")
    return answer
