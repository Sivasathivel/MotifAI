"""Secret redaction for what the runtime records (FR-OBS-02, T-OBS-02).

Everything the run store keeps (prompts, tool arguments and results, service-node I/O, argv)
passes through a **redactor** first.  Redaction is best-effort and says so: it removes values it
can recognise, not every secret that could exist.

The redactor is a contract (Redaction Contract v1, ``docs/agentos/redaction-contract.md``) so
that Agent OS can replace it when it manages the application: the runtime only ever calls the two
methods of :class:`Redactor`.  The default is :class:`DefaultRedactor`.  Whatever redactor is in
use is wrapped in :class:`SafeRedactor`, which never lets an exception out and never lets an
unredacted value through when the redactor fails (failing closed).

Nothing here touches the SDK in plain mode; the module is only imported by the runtime.
"""

from __future__ import annotations

import fnmatch
import importlib
import logging
import os
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Pattern, Sequence, Tuple

try:                                    # Python 3.8+
    from typing import Protocol, runtime_checkable
except ImportError:                     # pragma: no cover
    from typing_extensions import Protocol, runtime_checkable  # type: ignore

from motif_ai.runtime.config import ConfigError

log = logging.getLogger("motif_ai.runtime.redact")

ENV_REDACTOR = "MOTIF_AGENTOS_REDACTOR"      # "package.module:factory", set by Agent OS
CONTRACT_VERSION = 1
FAILED = "[REDACTION-FAILED]"                # written instead of a value the redactor could not handle
MIN_SECRET_LENGTH = 6                        # shorter environment values are not hidden (they would
                                             # blank ordinary text, e.g. KEY=1)
SECRET_NAME_PATTERNS = ("*KEY*", "*TOKEN*", "*SECRET*", "*PASSWORD*")   # spec §13.3
HEADER_NAMES = frozenset({"authorization", "x-api-key"})                # spec §13.3
MAX_DEPTH = 64


class RedactorError(ConfigError):
    """The redactor named by Agent OS cannot be used.  Maps to exit status 2, like any bad
    configuration, so a deployment never runs with a redactor it did not ask for."""


@runtime_checkable
class Redactor(Protocol):
    """Redaction Contract v1.  Implementations must be thread-safe, must not modify their input,
    and should be idempotent (redacting redacted output changes nothing)."""

    def redact_text(self, text: str) -> str:
        """The text with secrets replaced."""

    def redact(self, value: Any) -> Any:
        """A copy of a JSON-like value (dict, list, tuple, str, ...) with secrets replaced."""


def marker(name: str) -> str:
    return f"[REDACTED:{name}]"


# Shapes of well-known credentials, on by default (switch off with builtin_patterns=False).
_BUILTIN: Tuple[Tuple[str, Pattern[str], Callable[[Any], str]], ...] = (
    ("bearer", re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
     lambda m: m.group(1) + marker("bearer")),
    ("sk-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"), lambda m: marker("sk-key")),
    ("header", re.compile(r"(?im)^([ \t]*(?:authorization|x-api-key)[ \t]*:[ \t]*)[^\r\n]+"),
     lambda m: m.group(1) + marker("header")),
)


# What a text must contain for a builtin pattern to be able to match: a cheap substring test
# in C before the regular expression.  (Lower-cased for the case-insensitive patterns.)  A
# pattern not listed here always runs.
_TRIGGERS: Dict[str, Tuple[bool, Tuple[str, ...]]] = {
    "bearer": (True, ("bearer",)),
    "sk-key": (False, ("sk-",)),
    "header": (True, ("authorization", "x-api-key")),
}
CACHE_TEXT_MAX = 200          # a text this short is remembered once redacted
CACHE_ENTRIES = 8192          # and at most this many, then the memory starts again


def secret_environment(env: Optional[Mapping[str, str]] = None,
                       min_length: int = MIN_SECRET_LENGTH) -> Dict[str, str]:
    """``{value: variable name}`` for environment variables whose names look secret."""
    env = os.environ if env is None else env
    found: Dict[str, str] = {}
    for name in sorted(env):
        value = env[name]
        if (isinstance(value, str) and len(value) >= min_length
                and any(fnmatch.fnmatchcase(name.upper(), p) for p in SECRET_NAME_PATTERNS)):
            found.setdefault(value, name)
    return found


class DefaultRedactor:
    """Hides (1) values of secret-named environment variables, as ``[REDACTED:NAME]``, (2) the
    shapes of well-known credentials (``Bearer ...``, ``sk-...``, ``Authorization:`` lines),
    (3) matches of the configured regular expressions, and (4) whole values stored under an
    ``Authorization`` or ``x-api-key`` key."""

    def __init__(self, env: Optional[Mapping[str, str]] = None, patterns: Sequence[str] = (),
                 builtin_patterns: bool = True, min_length: int = MIN_SECRET_LENGTH) -> None:
        self._values = secret_environment(env, min_length)
        ordered = sorted(self._values, key=len, reverse=True)   # a long secret before one inside it
        self._env_regex: Optional[Pattern[str]] = (
            re.compile("|".join(re.escape(v) for v in ordered)) if ordered else None)
        self._builtin = _BUILTIN if builtin_patterns else ()
        self._done: Dict[str, str] = {}      # short texts already redacted (never changes the answer)
        self._configured: List[Pattern[str]] = []
        for pattern in patterns:
            try:
                self._configured.append(re.compile(pattern))
            except re.error as exc:
                log.warning("redact_patterns: skipping bad regular expression %r: %s", pattern, exc)

    def redact_text(self, text: str) -> str:
        if not text:
            return text
        short = len(text) <= CACHE_TEXT_MAX
        if short:                       # ids, names and hosts come back turn after turn
            done = self._done.get(text)
            if done is not None:
                return done
        result = self._redact_text(text)
        if short:
            if len(self._done) >= CACHE_ENTRIES:
                self._done.clear()
            self._done[text] = result
        return result

    def _redact_text(self, text: str) -> str:
        if self._env_regex is not None:
            text = self._env_regex.sub(lambda m: marker(self._values[m.group(0)]), text)
        if self._builtin:
            low = text.lower()
            for name, regex, replace in self._builtin:
                trigger = _TRIGGERS.get(name)
                if trigger is not None:
                    haystack = low if trigger[0] else text
                    if not any(t in haystack for t in trigger[1]):
                        continue
                text = regex.sub(replace, text)
        for regex in self._configured:
            text = regex.sub(marker("pattern"), text)
        return text

    def redact(self, value: Any) -> Any:
        return self._walk(value, 0, set())

    def _walk(self, value: Any, depth: int, seen: set) -> Any:
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, (bytes, bytearray)):
            text = bytes(value).decode("utf-8", "surrogateescape")
            return self.redact_text(text).encode("utf-8", "surrogateescape")
        if not isinstance(value, (dict, list, tuple, set, frozenset)):
            return value                                  # numbers, None, objects: not text
        if depth >= MAX_DEPTH or id(value) in seen:       # too deep, or a cycle: never write it
            return FAILED
        seen = seen | {id(value)}
        if isinstance(value, dict):
            out: Dict[Any, Any] = {}
            for key, item in value.items():
                if isinstance(key, str) and key.strip().lower() in HEADER_NAMES:
                    out[key] = marker("header")
                else:
                    out[self._walk(key, depth + 1, seen) if isinstance(key, str) else key] = \
                        self._walk(item, depth + 1, seen)
            return out
        items = [self._walk(item, depth + 1, seen) for item in value]
        if isinstance(value, list):
            return items
        if isinstance(value, tuple):
            return tuple(items)
        return type(value)(items)


class SafeRedactor:
    """Wraps any redactor.  An exception, or an answer of the wrong type, becomes
    :data:`FAILED`; the original is never returned.  ``failures`` counts them."""

    def __init__(self, inner: Redactor, source: str = "builtin") -> None:
        self.inner = inner
        self.source = source
        self.failures = 0
        self._warned = False

    def _failed(self, exc: Optional[BaseException]) -> None:
        self.failures += 1
        if not self._warned:
            self._warned = True
            log.warning("redactor %s failed (%s); affected values are replaced by %s",
                        self.source, exc if exc is not None else "wrong result type", FAILED)

    def redact_text(self, text: str) -> str:
        try:
            result = self.inner.redact_text(text)
        except Exception as exc:
            self._failed(exc)
            return FAILED
        if not isinstance(result, str):
            self._failed(None)
            return FAILED
        return result

    def redact(self, value: Any) -> Any:
        try:
            return self.inner.redact(value)
        except Exception as exc:
            self._failed(exc)
            return FAILED

    def redact_argv(self, args: Sequence[str]) -> List[str]:
        """Each argument redacted; ``--flag=value`` with a secret-looking flag loses its value."""
        out = []
        for arg in args:
            flag, eq, _ = arg.partition("=")
            if eq and flag.startswith("-") and any(
                    fnmatch.fnmatchcase(flag.lstrip("-").upper(), p) for p in SECRET_NAME_PATTERNS):
                out.append(flag + eq + marker("argument"))
            else:
                out.append(self.redact_text(arg))
        return out


def _load_factory(spec: str) -> Callable[..., Any]:
    module_name, sep, attribute = spec.partition(":")
    if not sep or not module_name.strip() or not attribute.strip():
        raise RedactorError(f"{ENV_REDACTOR}: expected 'package.module:factory' (got {spec!r})")
    try:
        target: Any = importlib.import_module(module_name.strip())
        for part in attribute.strip().split("."):
            target = getattr(target, part)
    except Exception as exc:
        raise RedactorError(f"{ENV_REDACTOR}: cannot load {spec!r}: "
                            f"{type(exc).__name__}: {exc}") from None
    if not callable(target):
        raise RedactorError(f"{ENV_REDACTOR}: {spec!r} is not callable")
    return target


def build_redactor(patterns: Sequence[str] = (), env: Optional[Mapping[str, str]] = None,
                   builtin_patterns: bool = True) -> SafeRedactor:
    """The redactor for a run.  The default one, unless Agent OS names a factory in
    ``MOTIF_AGENTOS_REDACTOR``; the factory is called with the default redactor
    (``factory(default) -> Redactor``) so it can extend it or replace it.  A factory that cannot be
    loaded or does not return a redactor raises :class:`RedactorError`, never a silent fallback."""
    env = os.environ if env is None else env
    default = DefaultRedactor(env, patterns, builtin_patterns)
    spec = (env.get(ENV_REDACTOR) or "").strip()
    if not spec:
        return SafeRedactor(default, "builtin")
    factory = _load_factory(spec)
    try:
        custom = factory(default)
    except Exception as exc:
        raise RedactorError(f"{ENV_REDACTOR}: {spec!r} failed: {type(exc).__name__}: {exc}") from None
    if not (callable(getattr(custom, "redact_text", None)) and callable(getattr(custom, "redact", None))):
        raise RedactorError(f"{ENV_REDACTOR}: {spec!r} did not return a redactor "
                            "(needs redact_text(str) and redact(value))")
    return SafeRedactor(custom, f"agentos:{spec}")
