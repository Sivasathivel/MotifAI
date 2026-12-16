"""An append-only, checksummed journal of committed batches.

The journal is what makes a committed turn survive a crash.  ``MemoryStore.commit()`` appends one
record per batch (the nodes and messages it assigned sequence numbers to) before it returns; the
database is brought up to date from the queue afterwards, and on opening the store any batch the
database does not hold yet is written from the journal.  Only raw messages and node versions need
this: everything else (folds, relevance, embeddings) is derived and is rebuilt.

File layout: an 8-byte header (``MOTIFJ`` + version + newline), then records of
``length (4 bytes) | crc32 of the payload (4 bytes) | payload`` (little endian, JSON payload).

* A record that is cut off or fails its checksum ends the journal: it is the one a crash tore, and
  it is dropped (and the file cut back to the last good record) when the journal is read.  A record
  was never acknowledged to the caller unless it was written whole.
* One process owns a journal at a time (an exclusive lock on the file); a second one fails with a
  clear error instead of interleaving records.
* ``fsync="never"`` leaves flushing to the operating system: a record survives a crash of the
  process (a kill, an exception, an out-of-memory), but not a loss of power.  ``fsync="commit"``
  forces every record to disk before ``commit()`` returns: nothing acknowledged is lost, even on a
  loss of power, at the price of a disk flush per commit.
"""

from __future__ import annotations

import json
import os
import struct
import threading
import zlib
from typing import Any, Dict, List

from motif_ai.core.exceptions import MemoryStoreError

try:  # POSIX
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt

class MemoryInUseError(MemoryStoreError):
    """The memory file belongs to another store, in this process or another."""


FSYNC_POLICIES = ("never", "commit")
JOURNAL_VERSION = 1
_HEADER = b"MOTIFJ" + bytes([JOURNAL_VERSION]) + b"\n"
_FRAME = struct.Struct("<II")
_MAX_RECORD = 256 * 1024 * 1024


class Journal:
    """One journal file.  Thread-safe."""

    def __init__(self, path: str, fsync: str = "never") -> None:
        if fsync not in FSYNC_POLICIES:
            raise ValueError(f"fsync must be one of {FSYNC_POLICIES}; got {fsync!r}")
        self.path = path
        self.fsync = fsync
        self._lock = threading.Lock()
        self._closed = False
        try:
            self._fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise MemoryStoreError(f"Could not open memory journal {path!r}: {exc}") from exc
        try:
            self._acquire()
            if os.fstat(self._fd).st_size == 0:
                self._write_all(_HEADER)
                self._sync()
        except BaseException:
            self._release_fd()
            raise

    # ------------------------------------------------------------------
    # Ownership
    # ------------------------------------------------------------------

    def _acquire(self) -> None:
        try:
            if fcntl is not None:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:  # pragma: no cover - Windows
                os.lseek(self._fd, 0, os.SEEK_SET)
                msvcrt.locking(self._fd, msvcrt.LK_NBLCK, 1)  # pylint: disable=used-before-assignment
        except OSError as exc:
            raise MemoryInUseError(
                f"The memory journal {self.path!r} is in use by another process or store; "
                "a memory file belongs to one at a time."
            ) from exc

    def _release_fd(self) -> None:
        try:
            os.close(self._fd)
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def _write_all(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            written = os.write(self._fd, view)
            view = view[written:]

    def _sync(self) -> None:
        os.fsync(self._fd)

    def append(self, payload: Dict[str, Any]) -> int:
        """Append one record and return the journal's size.  Raises
        :class:`MemoryStoreError` if it could not be written whole (nothing is kept of it)."""
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if len(body) > _MAX_RECORD:
            raise MemoryStoreError("A memory batch is too large to journal.")
        record = _FRAME.pack(len(body), zlib.crc32(body)) + body
        with self._lock:
            if self._closed:
                raise MemoryStoreError("The memory journal is closed.")
            end = os.lseek(self._fd, 0, os.SEEK_END)
            try:
                self._write_all(record)
                if self.fsync == "commit":
                    self._sync()
            except OSError as exc:
                try:                      # do not leave half a record in front of the next one
                    os.ftruncate(self._fd, end)
                except OSError:
                    pass
                raise MemoryStoreError(f"Could not write the memory journal: {exc}") from exc
            return end + len(record)

    def sync(self) -> None:
        """Force what is written to disk."""
        with self._lock:
            if not self._closed:
                self._sync()

    def size(self) -> int:
        with self._lock:
            return os.fstat(self._fd).st_size if not self._closed else 0

    def reset(self) -> None:
        """Empty the journal.  Call only when the database holds everything in it."""
        with self._lock:
            if self._closed:
                return
            os.ftruncate(self._fd, len(_HEADER))
            self._sync()

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def read(self) -> List[Dict[str, Any]]:
        """Every whole record, oldest first.  A torn or damaged tail is dropped and the file is
        cut back to the last whole record, so appends continue from a clean end."""
        with self._lock:
            os.lseek(self._fd, 0, os.SEEK_SET)
            size = os.fstat(self._fd).st_size
            data = b""
            while len(data) < size:
                chunk = os.read(self._fd, min(1 << 20, size - len(data)))
                if not chunk:
                    break
                data += chunk
            if data[:6] != _HEADER[:6]:
                raise MemoryStoreError(f"{self.path!r} is not a memory journal.")
            if data[6] > JOURNAL_VERSION:
                raise MemoryStoreError(
                    f"{self.path!r} was written by a newer version of motif-ai "
                    f"(journal version {data[6]}).")
            records: List[Dict[str, Any]] = []
            offset = len(_HEADER)
            good = offset
            while offset + _FRAME.size <= len(data):
                length, crc = _FRAME.unpack_from(data, offset)
                start = offset + _FRAME.size
                body = data[start:start + length]
                if length > _MAX_RECORD or len(body) < length or zlib.crc32(body) != crc:
                    break
                try:
                    records.append(json.loads(body))
                except ValueError:
                    break
                offset = good = start + length
            if good < size:
                os.ftruncate(self._fd, good)
                self._sync()
            os.lseek(self._fd, 0, os.SEEK_END)
            return records

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._sync()
            except OSError:
                pass
            self._release_fd()      # closing the descriptor releases the lock
