"""Application and run identity (spec section 13.1)."""

from __future__ import annotations

import os
import re
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple


@dataclass(frozen=True)
class Identity:
    application_id: str
    run_id: str
    trace_id: str = ""                  # OpenTelemetry trace of the run (32 hex)
    parent_span_id: Optional[str] = None  # from an inbound TRACEPARENT, else None


def uuid7(now_ms: Optional[int] = None) -> str:
    """A UUIDv7 (RFC 9562): 48-bit millisecond timestamp, then random bits.  Python < 3.14
    has no ``uuid.uuid7``."""
    ms = (time.time_ns() // 1_000_000) if now_ms is None else now_ms
    rand_a = secrets.randbits(12)
    rand_b = secrets.randbits(62)
    value = ((ms & ((1 << 48) - 1)) << 80) | (0x7 << 76) | (rand_a << 64) | (0b10 << 62) | rand_b
    return str(uuid.UUID(int=value))


def application_id_for(name: Optional[str], script: str, project_root: str) -> str:
    """``[tool.motif-ai] name`` if set, else the script path relative to the project root."""
    if name:
        return name
    script, project_root = os.path.abspath(script), os.path.abspath(project_root)
    try:
        inside = os.path.commonpath([script, project_root]) == project_root
    except ValueError:                                  # different drives on Windows
        inside = False
    return os.path.relpath(script, project_root).replace(os.sep, "/") if inside else script


_TRACEPARENT = re.compile(r"^[0-9a-f]{2}-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$")


def parse_traceparent(value: Optional[str]) -> Optional[Tuple[str, str]]:
    """``(trace_id, parent_span_id)`` from a W3C ``traceparent`` value, or None if absent,
    malformed, or all-zero (invalid per the W3C spec)."""
    match = _TRACEPARENT.match((value or "").strip().lower())
    if not match or set(match.group(1)) == {"0"} or set(match.group(2)) == {"0"}:
        return None
    return match.group(1), match.group(2)


def make_identity(name: Optional[str], script: str, project_root: str,
                  env: Optional[Mapping[str, str]] = None) -> Identity:
    """Local identity; ``MOTIF_AGENTOS_APPLICATION_ID`` / ``MOTIF_AGENTOS_RUN_ID`` override it
    (Identity Contract, spec section 15)."""
    env = os.environ if env is None else env
    run_id = env.get("MOTIF_AGENTOS_RUN_ID") or uuid7()
    inbound = parse_traceparent(env.get("TRACEPARENT"))           # FR-OBS-01, section 15
    # The run's trace is the inbound one if supplied, else the run id itself (a UUID is 128 bits).
    trace_id, parent = inbound if inbound else (_trace_of(run_id), None)
    return Identity(
        application_id=env.get("MOTIF_AGENTOS_APPLICATION_ID")
        or application_id_for(name, script, project_root),
        run_id=run_id, trace_id=trace_id, parent_span_id=parent)


def _trace_of(run_id: str) -> str:
    """The run id as a trace id when it is a UUID; otherwise a fresh random trace id."""
    try:
        return uuid.UUID(run_id).hex
    except ValueError:
        return secrets.token_hex(16)
