"""AWS credentials and Signature Version 4, with the standard library only (M7b-5).

* :class:`AwsCredentials`, the profile files (:func:`profile_settings`) and the region; where credentials come
  *from* (environment, profile, roles, SSO, processes) is ``awscreds.py``.
* :func:`find_region`: ``region=``, ``AWS_REGION``, ``AWS_DEFAULT_REGION``, the ``region`` of the profile in
  ``~/.aws/config`` (or ``AWS_CONFIG_FILE``).
* :func:`sign_v4`: the signature as AWS documents it (canonical request, string to sign, derived key,
  ``Authorization`` header).  The path is encoded once more for the canonical request, as every AWS
  service except S3 requires.  *Unverified against the live service:* that rule for a model id with ``:``
  (spec §22A); the algorithm itself is covered by a published test vector.
"""
from __future__ import annotations

import configparser
import hashlib
import hmac
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, quote, urlsplit

from motif_ai.core.exceptions import LLMError

ALGORITHM = "AWS4-HMAC-SHA256"


@dataclass(frozen=True)
class AwsCredentials:
    """An access key pair (and the session token of temporary credentials).  The secrets are not in ``repr``."""

    access_key: str
    secret_key: str = field(repr=False)
    token: Optional[str] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not (isinstance(self.access_key, str) and self.access_key.strip()
                and isinstance(self.secret_key, str) and self.secret_key.strip()):
            raise LLMError("AWS credentials need a non-empty access key and secret key")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# -- files ------------------------------------------------------------------------------------------

_cache: Dict[Tuple[str, int, int], configparser.RawConfigParser] = {}
_lock = threading.Lock()


def _ini(path: str) -> Optional[configparser.RawConfigParser]:
    """The parsed INI file at ``path`` (``None`` when it does not exist), re-read only when it changes."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    key = (path, info.st_mtime_ns, info.st_size)
    with _lock:
        found = _cache.get(key)
        if found is None:
            parser = configparser.RawConfigParser(interpolation=None)
            try:
                parser.read(path, encoding="utf-8")
            except (configparser.Error, OSError, UnicodeDecodeError) as exc:
                raise LLMError(f"cannot read the AWS file {path!r}: {type(exc).__name__}") from exc
            for stale in [k for k in _cache if k[0] == path]:
                del _cache[stale]
            _cache[key] = found = parser
        return found


def _path(environ: Mapping[str, str], variable: str, default: str) -> str:
    return os.path.expanduser(environ.get(variable) or default)


def credentials_path(env: Mapping[str, str]) -> str:
    return _path(env, "AWS_SHARED_CREDENTIALS_FILE", "~/.aws/credentials")


def profile_settings(name: str, environ: Optional[Mapping[str, str]] = None) -> Tuple[Optional[Dict[str, str]], str]:
    """``(settings, why not)`` of a profile: its keys from ``~/.aws/config`` (``[profile NAME]``, ``[default]``)
    and ``~/.aws/credentials`` (``[NAME]``), the credentials file winning.  ``settings`` is ``None`` when the
    profile is in neither file; ``why not`` then says whether the files exist (for an error message)."""
    env = os.environ if environ is None else environ
    creds_file, config_file = credentials_path(env), _path(env, "AWS_CONFIG_FILE", "~/.aws/config")
    creds, config = _ini(creds_file), _ini(config_file)
    merged: Dict[str, str] = {}
    found = False
    for parser, section in ((config, name if name == "default" else f"profile {name}"), (creds, name)):
        if parser is not None and parser.has_section(section):
            merged.update(parser.items(section))
            found = True
    if found:
        return merged, ""
    return None, "no such profile" if (creds is not None or config is not None) else "no such file"


def sso_session_settings(name: str, environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """The keys of ``[sso-session NAME]`` in ``~/.aws/config`` (empty when there is none)."""
    env = os.environ if environ is None else environ
    parser = _ini(_path(env, "AWS_CONFIG_FILE", "~/.aws/config"))
    section = f"sso-session {name}"
    return dict(parser.items(section)) if parser is not None and parser.has_section(section) else {}


def find_region(explicit: Optional[str] = None, profile: Optional[str] = None,
                environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    env = os.environ if environ is None else environ
    if explicit:
        return explicit
    for variable in ("AWS_REGION", "AWS_DEFAULT_REGION"):
        if env.get(variable):
            return env[variable]
    name = profile or env.get("AWS_PROFILE") or "default"
    parser = _ini(_path(env, "AWS_CONFIG_FILE", "~/.aws/config"))
    if parser is not None:
        section = name if name == "default" else f"profile {name}"
        if parser.has_option(section, "region"):
            return parser.get(section, "region") or None
    return None


# -- Signature Version 4 -----------------------------------------------------------------------------

def _hmac(key: bytes, text: str) -> bytes:
    return hmac.new(key, text.encode("utf-8"), hashlib.sha256).digest()


def sign_v4(method: str, url: str, headers: Mapping[str, str], body: bytes, credentials: AwsCredentials,
            region: str, service: str, now: Optional[datetime] = None,
            also_sign: Sequence[str] = ("content-type",)) -> Dict[str, str]:
    """``headers`` plus ``x-amz-date`` [, ``x-amz-security-token``] and ``Authorization``, signed over
    the host, the date, the token, the ``also_sign`` headers that are present, and the body."""
    parts = urlsplit(url)
    moment = (now or utcnow()).astimezone(timezone.utc)
    stamp, date = moment.strftime("%Y%m%dT%H%M%SZ"), moment.strftime("%Y%m%d")
    signed: Dict[str, str] = {"host": parts.netloc, "x-amz-date": stamp}
    if credentials.token:
        signed["x-amz-security-token"] = credentials.token
    lowered = {k.lower(): v for k, v in headers.items()}
    for name in also_sign:
        if name.lower() in lowered:
            signed[name.lower()] = lowered[name.lower()]
    names = sorted(signed)
    canonical_headers = "".join(f"{n}:{' '.join(str(signed[n]).split())}\n" for n in names)
    query = "&".join(f"{quote(k, safe='')}={quote(v, safe='')}"
                     for k, v in sorted(parse_qsl(parts.query, keep_blank_values=True)))
    canonical = "\n".join([method.upper(), quote(parts.path or "/", safe="/"), query, canonical_headers,
                           ";".join(names), hashlib.sha256(body).hexdigest()])
    scope = f"{date}/{region}/{service}/aws4_request"
    to_sign = "\n".join([ALGORITHM, stamp, scope, hashlib.sha256(canonical.encode("utf-8")).hexdigest()])
    key = _hmac(_hmac(_hmac(_hmac(("AWS4" + credentials.secret_key).encode("utf-8"), date), region),
                      service), "aws4_request")
    signature = hmac.new(key, to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    out: Dict[str, Any] = dict(headers)
    out["x-amz-date"] = stamp
    if credentials.token:
        out["x-amz-security-token"] = credentials.token
    out["Authorization"] = (f"{ALGORITHM} Credential={credentials.access_key}/{scope}, "
                            f"SignedHeaders={';'.join(names)}, Signature={signature}")
    return out
