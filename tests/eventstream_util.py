"""Encode AWS event-stream messages for tests and the benchmark (the product only decodes)."""
from __future__ import annotations

import json
import struct
import zlib
from typing import Any, Dict, Iterable, Mapping


def encode_event(headers: Mapping[str, str], payload: bytes) -> bytes:
    block = b"".join(bytes([len(k.encode())]) + k.encode() + b"\x07" + struct.pack(">H", len(v.encode())) + v.encode()
                     for k, v in headers.items())
    total = 12 + len(block) + len(payload) + 4
    prelude = struct.pack(">II", total, len(block))
    body = prelude + struct.pack(">I", zlib.crc32(prelude)) + block + payload
    return body + struct.pack(">I", zlib.crc32(body))


def event(kind: str, body: Mapping[str, Any]) -> bytes:
    return encode_event({":event-type": kind, ":content-type": "application/json", ":message-type": "event"},
                        json.dumps(body).encode())


def exception(kind: str, message: str) -> bytes:
    return encode_event({":exception-type": kind, ":content-type": "application/json",
                         ":message-type": "exception"}, json.dumps({"message": message}).encode())


def text_stream(pieces: Iterable[str], stop: str = "end_turn", usage: Dict[str, int] = None) -> bytes:
    out = event("messageStart", {"role": "assistant"})
    for piece in pieces:
        out += event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": piece}})
    out += event("contentBlockStop", {"contentBlockIndex": 0}) + event("messageStop", {"stopReason": stop})
    return out + event("metadata", {"usage": usage or {"inputTokens": 5, "outputTokens": 3, "totalTokens": 8},
                                    "metrics": {"latencyMs": 40}})
