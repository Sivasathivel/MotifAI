"""Media in messages, one interface for every provider (M7b-6a, FR-PRV-01).

A message carries pictures, documents, sound and video as ``Message.parts``: a list of :class:`MediaPart`
(:class:`ImagePart`, :class:`DocumentPart`, :class:`AudioPart`, :class:`VideoPart`).  The developer writes the
same thing whatever the provider, and a model's reply carries the media it made the same way::

    Message("user", "What is in this picture?", parts=[ImagePart.from_file("cat.png")])
    DocumentPart.from_url("gs://bucket/report.pdf")             # not fetched by MotifAI: the provider reads it
    MediaPart.from_file("talk.wav")                             # the class follows the type: an AudioPart

The SDK does not choose what a provider or a model may take: it sends what it is given in the provider's wire
shape.  If the provider's format has no shape for that kind (``encode_<kind>`` is missing), or the model refuses it,
an error says so.  To teach a provider more, subclass it and add ``encode_audio`` (and so on); the checks on
what a part may be are :class:`MediaLimits`, which every call site can override.

A part holds one of ``data`` (bytes), ``url`` (an ``https://``, ``gs://`` or ``s3://`` address the provider reads;
never fetched here, so a URL cannot make this process request anything) or ``file_id`` (an id the provider gave
for an upload).  Its ``mime_type`` is checked against what the bytes look like (a ``.png`` that is a PDF is
refused).  Bytes are not copied or encoded until a request is made, and a part's ``repr`` never shows them.
"""
from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Dict, Iterable, List, Optional, Sequence, Tuple, Type
from urllib.parse import urlsplit

from motif_ai.core.exceptions import LLMError

MIB = 1024 * 1024
_SIGNATURES: Tuple[Tuple[bytes, int, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", 0, "image/png"), (b"\xff\xd8\xff", 0, "image/jpeg"), (b"GIF87a", 0, "image/gif"),
    (b"GIF89a", 0, "image/gif"), (b"%PDF-", 0, "application/pdf"), (b"fLaC", 0, "audio/flac"),
    (b"OggS", 0, "audio/ogg"), (b"ID3", 0, "audio/mpeg"), (b"\x1a\x45\xdf\xa3", 0, "video/webm"))


@dataclass(frozen=True)
class MediaLimits:
    """What a media part may be.  Pass one to a factory (``limits=``) or change the default for the process with
    :func:`set_media_limits`.  The defaults are generic, not a provider's: a provider and model state their own."""

    #: largest single part (bytes) and all parts of one request together
    max_part_bytes: int = 32 * MIB
    max_request_bytes: int = 64 * MIB
    #: most parts in one request
    max_parts: int = 64
    #: largest file sent to a Files API (``LLM.upload``): read in blocks, never held whole in memory
    max_upload_bytes: int = 512 * MIB
    #: allowed ``mime_type`` patterns (``image/*`` or an exact type); ``None`` allows any
    mime_types: Optional[Tuple[str, ...]] = ("image/*", "audio/*", "video/*", "application/pdf", "text/*",
                                             "application/msword", "application/vnd.*", "application/json",
                                             "application/rtf")
    #: allowed URL schemes
    url_schemes: Tuple[str, ...] = ("https", "gs", "s3")
    #: check that the bytes look like the stated type where the type has a known signature
    check_content: bool = True

    def allows_mime(self, mime: str) -> bool:
        if self.mime_types is None:
            return True
        return any(mime == p or (p.endswith("/*") and mime.startswith(p[:-1])) or
                   (p.endswith(".*") and mime.startswith(p[:-1])) for p in self.mime_types)


_limits = MediaLimits()


def set_media_limits(limits: MediaLimits) -> MediaLimits:
    """Change the default limits of this process; returns the previous ones."""
    global _limits
    previous, _limits = _limits, limits
    return previous


def media_limits() -> MediaLimits:
    return _limits


def sniff_mime(data: bytes) -> Optional[str]:
    """The type the first bytes say, for the types that have a signature (else ``None``)."""
    head = data[:16]
    for magic, offset, mime in _SIGNATURES:
        if head[offset:offset + len(magic)] == magic:
            return mime
    if head[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if head[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if head[4:8] == b"ftyp":
        return "video/mp4"
    if len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0:
        return "audio/mpeg"
    return None


_FAMILY = {"audio/x-wav": "audio/wav", "audio/wave": "audio/wav", "audio/mp3": "audio/mpeg",
           "image/jpg": "image/jpeg", "video/quicktime": "video/mp4", "audio/mp4": "video/mp4",
           "audio/x-m4a": "video/mp4", "video/x-m4v": "video/mp4"}


def _same(stated: str, seen: str) -> bool:
    return _FAMILY.get(stated, stated) == _FAMILY.get(seen, seen)


@dataclass(frozen=True)
class MediaPart:
    """A picture, document, sound or video of a message.  Use the subclass for its kind, or
    :meth:`from_file` / :meth:`from_bytes` here to let the type decide."""

    kind: ClassVar[str] = "media"

    mime_type: Optional[str] = None
    data: Optional[bytes] = field(default=None, repr=False)
    url: Optional[str] = None
    file_id: Optional[str] = None
    #: a file name for the provider (some need one for documents)
    name: Optional[str] = None
    #: free-form, never sent (where it came from, a caption for your own use)
    note: Optional[str] = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if sum(x is not None for x in (self.data, self.url, self.file_id)) != 1:
            raise ValueError("a media part has exactly one of data, url, file_id")
        if self.data is not None and not isinstance(self.data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes")
        if self.data is not None and not isinstance(self.data, bytes):
            object.__setattr__(self, "data", bytes(self.data))

    # -- factories ----------------------------------------------------------------------------------

    @classmethod
    def from_bytes(cls, data: bytes, mime_type: Optional[str] = None, *, name: Optional[str] = None,
                   limits: Optional[MediaLimits] = None, note: Optional[str] = None) -> "MediaPart":
        """From bytes already in memory.  ``mime_type`` is detected from the bytes when it is not given."""
        lim = limits or _limits
        data = bytes(data)
        if len(data) > lim.max_part_bytes:
            raise LLMError(f"a media part of {len(data)} bytes is over the limit of {lim.max_part_bytes} "
                           "(MediaLimits.max_part_bytes)")
        seen = sniff_mime(data)
        if mime_type is None:
            mime_type = seen
            if mime_type is None:
                raise LLMError("cannot tell the type of these bytes; pass mime_type=")
        elif lim.check_content and seen and not _same(mime_type, seen):
            raise LLMError(f"the bytes look like {seen} but the type given is {mime_type}")
        _check_mime(mime_type, lim)
        return _class_for(cls, mime_type)(mime_type=mime_type, data=data, name=name, note=note)

    @classmethod
    def from_file(cls, path: "str | os.PathLike[str]", mime_type: Optional[str] = None, *,
                  limits: Optional[MediaLimits] = None, note: Optional[str] = None) -> "MediaPart":
        """From a file.  The size is checked before the file is read."""
        lim = limits or _limits
        name = os.path.basename(os.fspath(path))
        try:
            size = os.stat(path).st_size
            if size > lim.max_part_bytes:
                raise LLMError(f"{name} is {size} bytes, over the limit of {lim.max_part_bytes} "
                               "(MediaLimits.max_part_bytes)")
            with open(path, "rb") as handle:
                data = handle.read(lim.max_part_bytes + 1)
        except OSError as exc:
            raise LLMError(f"cannot read {name}: {exc.strerror or type(exc).__name__}") from None
        guess = mime_type or mimetypes.guess_type(name)[0]
        return cls.from_bytes(data, guess, name=name, limits=lim, note=note)

    @classmethod
    def from_url(cls, url: str, mime_type: Optional[str] = None, *, name: Optional[str] = None,
                 limits: Optional[MediaLimits] = None, note: Optional[str] = None) -> "MediaPart":
        """From an address the provider reads (``https://``, ``gs://``, ``s3://``).  Never fetched here."""
        lim = limits or _limits
        scheme = urlsplit(url or "").scheme.lower()
        if scheme not in lim.url_schemes:
            raise LLMError(f"a media URL must start with one of {', '.join(s + '://' for s in lim.url_schemes)} "
                           f"(MediaLimits.url_schemes); got {scheme + '://' if scheme else 'none'}")
        mime = mime_type or mimetypes.guess_type(urlsplit(url).path)[0]
        if mime is not None:
            _check_mime(mime, lim)
        return _class_for(cls, mime)(mime_type=mime, url=url, name=name, note=note)

    @classmethod
    def from_file_id(cls, file_id: str, mime_type: Optional[str] = None, *, name: Optional[str] = None,
                     note: Optional[str] = None) -> "MediaPart":
        """From the id a provider gave for an upload (its Files API)."""
        if not (isinstance(file_id, str) and file_id):
            raise ValueError("file_id must be a non-empty string")
        return _class_for(cls, mime_type)(mime_type=mime_type, file_id=file_id, name=name, note=note)

    # -- what providers use -------------------------------------------------------------------------

    @property
    def size(self) -> int:
        return len(self.data) if self.data is not None else 0

    def b64(self) -> str:
        """The bytes in base64 (what JSON APIs take)."""
        if self.data is None:
            raise LLMError("this media part has no bytes (it is a url or a file id)")
        return base64.b64encode(self.data).decode("ascii")

    def data_url(self) -> str:
        if not self.mime_type:
            raise LLMError("this media part has no mime_type")
        return f"data:{self.mime_type};base64,{self.b64()}"

    # -- what is recorded and shown: never the bytes ---------------------------------------------------

    @property
    def sha256(self) -> Optional[str]:
        """The hash of the bytes (``None`` for a url or a file id)."""
        return hashlib.sha256(self.data).hexdigest() if self.data is not None else None

    def summary(self) -> Dict[str, Any]:
        """What events, traces and the run record show of this part: kind, type, size, hash, name, and where it
        lives (a url without its query string, which may hold a signature)."""
        out: Dict[str, Any] = {"kind": self.kind, "mime_type": self.mime_type}
        if self.data is not None:
            out.update(size=len(self.data), sha256=self.sha256)
        if self.url:
            parts = urlsplit(self.url)
            out["url"] = f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}{parts.path}"
        if self.file_id:
            out["file_id"] = self.file_id
        if self.name:
            out["name"] = self.name
        return out

    def marker(self) -> str:
        """One line that stands for this part in text (what memory keeps of it): ``[image: cat.png, 41 KB]``."""
        label = self.name or (urlsplit(self.url).path.rsplit("/", 1)[-1] if self.url else None) or self.file_id or ""
        size = ""
        if self.data is not None:
            size = f"{len(self.data) / 1024:.0f} KB" if len(self.data) >= 1024 else f"{len(self.data)} B"
        return "[" + self.kind + (": " + ", ".join(x for x in (label, size) if x) if label or size else "") + "]"

    def to_record(self) -> Dict[str, Any]:
        """The whole part as plain data (bytes stay bytes: the run record's codec writes them), for a record
        that must give the part back exactly."""
        return {"kind": self.kind, "mime_type": self.mime_type, "data": self.data, "url": self.url,
                "file_id": self.file_id, "name": self.name}

    @staticmethod
    def from_record(data: Dict[str, Any]) -> "MediaPart":
        cls = {"image": ImagePart, "document": DocumentPart, "audio": AudioPart, "video": VideoPart}.get(
            data.get("kind", ""), MediaPart)
        return cls(mime_type=data.get("mime_type"), data=data.get("data"), url=data.get("url"),
                   file_id=data.get("file_id"), name=data.get("name"))

    def with_limits_checked(self, limits: Optional[MediaLimits] = None) -> "MediaPart":
        lim = limits or _limits
        if self.size > lim.max_part_bytes:
            raise LLMError(f"a media part of {self.size} bytes is over the limit of {lim.max_part_bytes}")
        return self


class ImagePart(MediaPart):
    kind: ClassVar[str] = "image"


class DocumentPart(MediaPart):
    kind: ClassVar[str] = "document"


class AudioPart(MediaPart):
    kind: ClassVar[str] = "audio"


class VideoPart(MediaPart):
    kind: ClassVar[str] = "video"


_KINDS: Dict[str, Type[MediaPart]] = {"image": ImagePart, "audio": AudioPart, "video": VideoPart}


def _class_for(cls: Type[MediaPart], mime: Optional[str]) -> Type[MediaPart]:
    """The class the caller asked for; ``MediaPart`` itself lets the type decide (unknown: a document)."""
    if cls is not MediaPart:
        return cls
    return _KINDS.get((mime or "").split("/")[0], DocumentPart)


def _check_mime(mime: str, limits: MediaLimits) -> None:
    if not limits.allows_mime(mime):
        raise LLMError(f"the type {mime!r} is not allowed (MediaLimits.mime_types)")


def check_request_media(parts: Sequence[MediaPart], limits: Optional[MediaLimits] = None) -> None:
    """The limits that concern a whole request: the count and the total bytes."""
    lim = limits or _limits
    if len(parts) > lim.max_parts:
        raise LLMError(f"a request has {len(parts)} media parts, over the limit of {lim.max_parts} "
                       "(MediaLimits.max_parts)")
    total = sum(p.size for p in parts)
    if total > lim.max_request_bytes:
        raise LLMError(f"the media of a request is {total} bytes, over the limit of {lim.max_request_bytes} "
                       "(MediaLimits.max_request_bytes)")


def parts_of(messages: Iterable[Any]) -> List[MediaPart]:
    """The media parts of wire messages (dicts with a ``parts`` list)."""
    return [p for m in messages for p in (m.get("parts") or [])]


def decode_media(b64: str, mime_type: Optional[str], *, kind: Optional[Type[MediaPart]] = None,
                 name: Optional[str] = None, limits: Optional[MediaLimits] = None) -> MediaPart:
    """A part from base64 that a model sent (the size is checked before decoding).  ``kind`` is the class the
    reply says it is (its type may be unknown: then ``application/octet-stream``); without it the type decides."""
    lim = limits or _limits
    if len(b64) > lim.max_part_bytes * 4 // 3 + 8:
        raise LLMError("the model sent media over the limit of MediaLimits.max_part_bytes")
    try:
        data = base64.b64decode(b64, validate=True)
    except ValueError:
        raise LLMError("the model sent media that is not valid base64") from None
    return (kind or MediaPart).from_bytes(data, mime_type or sniff_mime(data) or "application/octet-stream",
                                          name=name, limits=replace(lim, mime_types=None, check_content=False))


def prepare_parts(parts: Optional[Iterable[Any]], limits: Optional[MediaLimits] = None) -> Optional[List[MediaPart]]:
    """The parts of a call, checked: a list of :class:`MediaPart` within the request limits, or ``None`` for none."""
    if not parts:
        return None
    out = list(parts)
    for part in out:
        if not isinstance(part, MediaPart):
            raise TypeError(f"parts must be MediaPart objects (ImagePart, DocumentPart, ...); got {type(part).__name__}")
    check_request_media(out, limits)
    return out


def marker_suffix(parts: Optional[Sequence[MediaPart]]) -> str:
    """The text that stands for ``parts`` after the user's words (empty for none)."""
    return "".join("\n" + p.marker() for p in parts) if parts else ""


def parts_digest(parts: Optional[Sequence[MediaPart]]) -> str:
    """A hash of what the parts hold, to tell one call's media from another's (empty for none)."""
    if not parts:
        return ""
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p.summary(), sort_keys=True, default=str).encode())
    return h.hexdigest()


def media_key_of(digest: str) -> str:
    return "\n#media:" + digest


def media_key(parts: Optional[Sequence[MediaPart]]) -> str:
    """What tells one call's media from another's in a turn's recorded input (nothing for no media)."""
    return media_key_of(parts_digest(parts)) if parts else ""


def summaries(parts: Optional[Sequence[MediaPart]]) -> Optional[List[Dict[str, Any]]]:
    return [p.summary() for p in parts] if parts else None
