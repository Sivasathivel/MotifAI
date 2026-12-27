"""The AWS binary event stream (``application/vnd.amazon.eventstream``) that ``converse-stream`` answers with
(M7b-5).  A message is, big-endian::

    total length (4) | headers length (4) | CRC32 of those 8 bytes (4) | headers | payload | CRC32 of all before it (4)

and a header is ``name length (1) | name | value type (1) | value`` (type 7 is a string: 2-byte length and
the text).  *Not stated by the AWS pages we could read; this is the published AWS framing, confirmed by a
live check (spec §22A).*  Both checksums are verified, the sizes are bounded, and a stream that ends in the
middle of a message is an error: a corrupt or cut stream is never read as a good one.
"""
from __future__ import annotations

import struct
import zlib
from typing import Any, Dict, Iterable, Iterator, Tuple

#: the longest message accepted (AWS allows 16 MiB of payload); bigger is corruption, not data
MAX_MESSAGE = 25 * 1024 * 1024
_PRELUDE = 12
_FIXED = {0: 0, 1: 0, 2: 1, 3: 2, 4: 4, 5: 8, 8: 8, 9: 16}          # value types with no length prefix


class EventStreamError(Exception):
    """The bytes are not a valid event stream."""


def _headers(block: bytes) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    i, n = 0, len(block)
    while i < n:
        size = block[i]
        name = block[i + 1:i + 1 + size].decode("utf-8", "replace")
        i += 1 + size
        if i >= n:
            raise EventStreamError("a header has no value type")
        kind = block[i]
        i += 1
        if kind in (6, 7):
            if i + 2 > n:
                raise EventStreamError("a header value is cut short")
            length = struct.unpack(">H", block[i:i + 2])[0]
            i += 2
            raw = block[i:i + length]
            if len(raw) != length:
                raise EventStreamError("a header value is cut short")
            out[name] = raw.decode("utf-8", "replace") if kind == 7 else bytes(raw)
            i += length
        elif kind in _FIXED:
            length = _FIXED[kind]
            if i + length > n:
                raise EventStreamError("a header value is cut short")
            out[name] = (kind == 0) if kind in (0, 1) else bytes(block[i:i + length])
            i += length
        else:
            raise EventStreamError(f"unknown header value type {kind}")
    return out


def decode_events(chunks: Iterable[bytes]) -> Iterator[Tuple[Dict[str, Any], bytes]]:
    """``(headers, payload)`` of each message, however the bytes are split into chunks."""
    buffer = bytearray()
    for chunk in chunks:
        if not chunk:
            continue
        buffer += chunk
        while len(buffer) >= _PRELUDE:
            total, header_length, prelude_crc = struct.unpack(">III", buffer[:_PRELUDE])
            if zlib.crc32(bytes(buffer[:8])) != prelude_crc:
                raise EventStreamError("the checksum of a message prelude does not match")
            if total < _PRELUDE + 4 or total > MAX_MESSAGE or header_length > total - _PRELUDE - 4:
                raise EventStreamError(f"a message declares an impossible size ({total} bytes)")
            if len(buffer) < total:
                break
            message = bytes(buffer[:total])
            del buffer[:total]
            if zlib.crc32(message[:-4]) != struct.unpack(">I", message[-4:])[0]:
                raise EventStreamError("the checksum of a message does not match")
            yield _headers(message[_PRELUDE:_PRELUDE + header_length]), message[_PRELUDE + header_length:-4]
    if buffer:
        raise EventStreamError("the stream ended in the middle of a message")
