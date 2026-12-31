"""Where the bytes of a run's media are kept (spec M6c-2c, Q11/Q13).

By default a run keeps its media as files named by their hash, beside its store (``runs.media_store = files``).  A
deployment that keeps them elsewhere (an object store, a managed file service such as AgentOS's) registers a
:class:`MediaStore` and names it in ``runs.media_store``.  The contract is three calls and nothing more:

* ``put(data, *, run_id, kind, mime)`` keeps the bytes and returns an opaque reference (a short string);
* ``get(ref)`` returns the bytes;
* ``delete(refs)`` removes bytes the run store no longer needs (best effort: a failure is logged, never raised).

The run record holds ``ext:<store name>:<reference>`` and the bytes' sha256.  A replay checks what ``get`` returns
against that hash, so a store that returns other bytes is refused, not trusted.  A store that fails to ``put``
costs the run that part's bytes (recorded as not stored), never the turn.
"""
from __future__ import annotations

import re
import threading
from typing import Dict, Iterable, Optional

EXT_PREFIX = "ext:"
_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")
MAX_REF = 1024


class MediaStore:
    """Base class of a place for media bytes.  Subclass it; the methods may block (they run on the recorder's
    thread, never on a turn) and must be safe to call from several threads."""

    def put(self, data: bytes, *, run_id: str, kind: str, mime: str) -> str:
        raise NotImplementedError

    def get(self, ref: str) -> bytes:
        raise NotImplementedError

    def delete(self, refs: Iterable[str]) -> None:
        """Remove these references (the run store has none that still uses them).  Best effort."""


_lock = threading.Lock()
_stores: Dict[str, MediaStore] = {}


def register_media_store(name: str, store: MediaStore, replace: bool = False) -> None:
    """Make ``store`` available as ``runs.media_store = name``.  ``files`` is the built-in default and cannot be
    replaced."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("a media store name is lowercase letters, digits, - and _, starting with a letter")
    if name == "files":
        raise ValueError("'files' is the built-in media store")
    if not isinstance(store, MediaStore):
        raise TypeError("a media store is an instance of MediaStore")
    with _lock:
        if name in _stores and not replace:
            raise ValueError(f"a media store named {name!r} is already registered (replace=True to replace it)")
        _stores[name] = store


def get_media_store(name: str) -> Optional[MediaStore]:
    with _lock:
        return _stores.get(name)


def split_ref(ref: str):
    """``(store name, opaque reference)`` of an ``ext:`` reference, else ``None``."""
    if isinstance(ref, str) and ref.startswith(EXT_PREFIX):
        name, _, rest = ref[len(EXT_PREFIX):].partition(":")
        if _NAME.fullmatch(name) and rest:
            return name, rest
    return None


def known() -> list:
    with _lock:
        return sorted(_stores)
