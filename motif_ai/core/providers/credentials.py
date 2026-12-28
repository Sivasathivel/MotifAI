"""Where credentials come from, once, for every cloud (M7b-5b).

A :class:`CredentialSource` says how to *fetch* one kind of credential (``fetch``), whether it applies at all
(``available``, cheap: no network) and why not (``missing``).  The base class does what every source shares:

* **caching**: a source with ``cache = True`` keeps what it fetched until shortly before it expires
  (``refresh_margin``, 5 minutes by default; the clouds' docs state no rule, so this is our choice), and
  concurrent callers share one refresh (a lock), so a burst of calls is one request to the credential service;
* the **chain**: :class:`CredentialChain` tries sources in order and uses the first that applies.  A source
  that applies but fails is an error, never a silent fall-through to the next one (a broken container
  endpoint must not quietly become another identity); only a source that raises :class:`SourceUnavailable`
  (for example no metadata service on a laptop) is skipped.  When nothing applies the error lists what was
  tried and never a secret;
* the **safe HTTP call** every metadata and token service is reached through (:func:`http_call`): proxies
  from the environment are ignored (these addresses are link-local), redirects are never followed, short
  timeouts, the size of the reply is capped, and errors name the service and the status, never a header or
  a body.

Write a new source (a cloud, a vault) by subclassing :class:`CredentialSource` and overriding ``fetch``.
"""
from __future__ import annotations

import calendar
import json
import re
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import requests

from motif_ai.core.exceptions import LLMError

DEFAULT_MARGIN_S = 300.0
_TIME = re.compile(r"(\d{4})-(\d\d)-(\d\d)[Tt ](\d\d):(\d\d):(\d\d)(?:\.\d+)?\s*(Z|z|UTC|[+-]\d\d:?\d\d)?\Z")


def now() -> float:
    return time.time()


def parse_time(text: str) -> float:
    """Epoch seconds of an RFC 3339 / ISO 8601 time (``2014-10-24T23:00:23Z``, with a fraction or an offset);
    no zone means UTC.  ``LLMError`` when it is none of these."""
    found = _TIME.match((text or "").strip())
    if not found:
        raise LLMError(f"cannot read the time {str(text)[:40]!r}")
    year, month, day, hour, minute, second, zone = found.groups()
    epoch = calendar.timegm((int(year), int(month), int(day), int(hour), int(minute), int(second)))
    if zone and zone[0] in "+-":
        digits = zone[1:].replace(":", "")
        epoch -= (1 if zone[0] == "+" else -1) * (int(digits[:2]) * 3600 + int(digits[2:]) * 60)
    return float(epoch)


class SourceUnavailable(Exception):
    """A source that cannot work *here* (no metadata service on this machine): the chain moves on."""


class SourceUnreachable(LLMError):
    """A credential service that did not answer (connection refused, timeout)."""


def http_call(method: str, url: str, *, headers: Optional[Mapping[str, str]] = None,
              data: Any = None, timeout: float = 5.0, max_bytes: int = 64 * 1024,
              what: str = "the credential service") -> Tuple[int, Mapping[str, str], bytes]:
    """``(status, headers, body)`` of one request to a credential service, safely (see the module docstring)."""
    session = requests.Session()
    session.trust_env = False                                     # no proxy for metadata addresses
    try:
        resp = session.request(method, url, headers=dict(headers or {}), data=data, timeout=timeout,
                               allow_redirects=False, stream=True)
    except requests.RequestException as exc:
        session.close()
        raise SourceUnreachable(f"{what} is not reachable ({type(exc).__name__})") from None
    try:
        body = resp.raw.read(max_bytes + 1, decode_content=True)
        if len(body) > max_bytes:
            raise LLMError(f"{what} sent more than {max_bytes} bytes; refusing to read it")
        return resp.status_code, resp.headers, body
    except requests.RequestException as exc:
        raise SourceUnreachable(f"{what} did not finish its answer ({type(exc).__name__})") from None
    finally:
        resp.close()
        session.close()


def json_call(method: str, url: str, *, what: str, **kwargs: Any) -> Dict[str, Any]:
    """:func:`http_call` that wants HTTP 200 and a JSON object."""
    status, _, body = http_call(method, url, what=what, **kwargs)
    if status != 200:
        raise LLMError(f"{what} answered HTTP {status}")
    try:
        value = json.loads(body)
    except ValueError:
        raise LLMError(f"{what} did not answer with JSON") from None
    if not isinstance(value, dict):
        raise LLMError(f"{what} did not answer with a JSON object")
    return value


class CredentialSource:
    """One way to get credentials.  Override ``fetch`` (and ``available``/``missing`` if it can be absent)."""

    name = "credentials"
    #: keep what ``fetch`` returned until ``refresh_margin`` before it expires (``False``: fetch each time)
    cache = False
    refresh_margin = DEFAULT_MARGIN_S

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: Any = None
        self._expires: Optional[float] = None

    def available(self) -> bool:
        return True

    def missing(self) -> str:
        return "not configured"

    def fetch(self) -> Tuple[Any, Optional[float]]:
        """``(credentials, expiry as epoch seconds or None for no expiry)``."""
        raise NotImplementedError

    def get(self) -> Any:
        if not self.cache:
            return self.fetch()[0]
        held = self._held
        if held is not None and not self._stale():
            return held
        with self._lock:
            if self._held is not None and not self._stale():          # another caller refreshed meanwhile
                return self._held
            value, expires = self.fetch()
            self._held, self._expires = value, expires
            return value

    def _stale(self) -> bool:
        return self._expires is not None and now() >= self._expires - self.refresh_margin


class CredentialChain(CredentialSource):
    """Sources in order; the first that applies wins (see the module docstring)."""

    name = "credential chain"

    def __init__(self, sources: Sequence[CredentialSource], what: str = "credentials", hint: str = "") -> None:
        super().__init__()
        self.sources: List[CredentialSource] = list(sources)
        self.what, self.hint = what, hint

    def available(self) -> bool:
        return any(s.available() for s in self.sources)

    def missing(self) -> str:
        return "; ".join(f"{s.name} ({s.missing()})" for s in self.sources)

    def get(self) -> Any:
        tried: List[str] = []
        for source in self.sources:
            if not source.available():
                tried.append(f"{source.name} ({source.missing()})")
                continue
            try:
                return source.get()
            except SourceUnavailable as exc:
                tried.append(f"{source.name} ({exc})")
        raise LLMError(f"no {self.what} found; tried: " + "; ".join(tried) + (f". {self.hint}" if self.hint else ""))
