"""Workflow instances: several ``Workflow`` objects with one name in one process (MEMCHG-2).

Each workflow object claims a *lease* on its name.  The lease carries the instance key and the
``workflow_id`` the memory is stored under: the name itself for instance 0, ``name/<instance>``
otherwise.  Workflows of one name share one :class:`~motif_ai.core.memory.MemoryStore` (one file,
one writer, as a database file allows only one) and keep their conversations apart through the
``workflow_id``.  ``reuse=False`` gives an instance a file of its own.

The store is closed when the last workflow that uses it lets go (``close()`` or garbage
collection).  Nothing here runs per turn.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any, Callable, Dict, Optional, Set, Tuple, Union

from motif_ai.core.exceptions import MemoryStoreError

log = logging.getLogger("motif_ai.workflow")

Instance = Union[int, str, None]

_BAD = re.compile(r"[\x00-\x1f\x7f/~]")


def check_instance(instance: Instance) -> Instance:
    """The instance key as given, or ``ValueError`` when it cannot name an instance.

    ``/`` separates the name from the instance in the ``workflow_id`` and ``~`` in a file name, so
    neither may be part of a key.
    """
    if instance is None:
        return None
    if isinstance(instance, bool) or not isinstance(instance, (int, str)):
        raise ValueError(f"instance must be an int or a str, not {type(instance).__name__}")
    if isinstance(instance, int):
        if instance < 0:
            raise ValueError("instance must not be negative")
        return instance
    if not instance or len(instance) > 100 or _BAD.search(instance):
        raise ValueError("instance must be 1 to 100 characters, without '/', '~' or control "
                         "characters")
    return instance


def make_workflow_id(name: str, instance: Instance) -> str:
    """``name`` for instance 0 (or none), ``name/<instance>`` otherwise."""
    if instance is None or (isinstance(instance, int) and instance == 0):
        return name
    return f"{name}/{instance}"


class _Shared:
    __slots__ = ("store", "signature", "holders")

    def __init__(self, store: Any, signature: Tuple) -> None:
        self.store, self.signature, self.holders = store, signature, set()


class Lease:
    """What one workflow object holds: its instance key, and the store it uses."""

    def __init__(self, registry: "_Registry", name: str, instance: Instance, workflow_id: str,
                 explicit: bool) -> None:
        self._registry = registry
        self.name = name
        self.instance = instance
        self.workflow_id = workflow_id
        self.explicit = explicit
        self.shared = False
        self.private: Any = None
        self.released = False
        self.tracked = True

    def release(self, closer: Callable[[Any], None]) -> None:
        """Give the key and the store back; the store is closed by ``closer`` when this was its
        last user.  Safe to call twice."""
        self._registry._release(self, closer)

    def release_from_collector(self, closer: Callable[[Any], None]) -> None:
        """As :meth:`release`, for the cleanup of a workflow that was garbage-collected.

        The collector can run this on a thread that holds the registry lock (it runs wherever an
        object is freed), and waiting for that lock there would wait for ever: then another
        thread does it.
        """
        self._registry._release(self, closer, blocking=False)


class _Registry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: Dict[str, Set[str]] = {}            # name -> workflow_ids in use
        self._stores: Dict[str, _Shared] = {}           # name -> the shared store
        self._warned: Set[str] = set()

    def claim(self, name: str, instance: Instance, track: bool = True) -> Lease:
        """Take the instance key.  Without one, the lowest free: 0 for the first workflow of the
        name, 1 for the next that is alive at the same time, and so on.

        ``track=False``: the workflow's memory is private to it (``memory=None``, or memory that
        lives in the process), so its key need not differ from others'.  Its ``workflow_id`` is
        the name unless an instance is given, and nothing is checked or kept.
        """
        instance = check_instance(instance)
        if not track:
            lease = Lease(self, name, 0 if instance is None else instance,
                          make_workflow_id(name, instance), instance is not None)
            lease.tracked = False
            return lease
        with self._lock:
            live = self._live.setdefault(name, set())
            if instance is None:
                key = 0
                while make_workflow_id(name, key) in live:
                    key += 1
                if live and name not in self._warned:
                    self._warned.add(name)
                    log.warning(
                        "A second workflow named %r is open in this process; it gets instance "
                        "%d.  The instance, and so the conversations it resumes, follow the "
                        "order the workflows are created in: pass instance=... to keep it "
                        "stable.", name, key)
                explicit = False
            else:
                key, explicit = instance, True
            wid = make_workflow_id(name, key)
            if wid in live:
                raise MemoryStoreError(
                    f"Workflow {name!r} instance {instance!r} is already in use in this "
                    "process: two workflows with one instance key would share one "
                    "conversation.  Close the other one, or give this one another instance.")
            live.add(wid)
            return Lease(self, name, key, wid, explicit)

    def store_for(self, lease: Lease, signature: Tuple, shared: bool,
                  factory: Callable[[], Any]) -> Any:
        """The store of this workflow: the one every workflow of the name shares, or (not
        ``shared``) a private one.  ``factory`` makes a store; a shared one is made once."""
        with self._lock:
            if lease.released:
                raise MemoryStoreError(f"Workflow {lease.name!r} is closed.")
            if not shared:
                lease.private = factory()
                return lease.private
            entry = self._stores.get(lease.name)
            if entry is None:
                entry = self._stores[lease.name] = _Shared(factory(), signature)
            elif entry.signature != signature:
                raise MemoryStoreError(
                    f"Workflow {lease.name!r} is already open with other memory settings; "
                    "workflows of one name share one store, so they must use the same "
                    "MemoryConfig (or reuse=False for one of its own).")
            entry.holders.add(id(lease))
            lease.shared = True
            return entry.store

    def _release(self, lease: Lease, closer: Callable[[Any], None], blocking: bool = True) -> None:
        if not self._lock.acquire(blocking=blocking):
            threading.Thread(target=self._release, args=(lease, closer),
                             name="motif-release", daemon=True).start()
            return
        to_close = None
        try:
            if lease.released:
                return
            lease.released = True
            live = self._live.get(lease.name) if lease.tracked else None
            if live is not None:
                live.discard(lease.workflow_id)
                if not live:
                    del self._live[lease.name]
                    self._warned.discard(lease.name)
            if lease.private is not None:
                to_close, lease.private = lease.private, None
            elif lease.shared:
                entry = self._stores.get(lease.name)
                if entry is not None:
                    entry.holders.discard(id(lease))
                    if not entry.holders:
                        del self._stores[lease.name]
                        to_close = entry.store
        finally:
            self._lock.release()
        if to_close is not None:
            closer(to_close)


_registry = _Registry()


def claim(name: str, instance: Instance, track: bool = True) -> Lease:
    return _registry.claim(name, instance, track)


def store_for(lease: Lease, signature: Tuple, shared: bool, factory: Callable[[], Any]) -> Any:
    return _registry.store_for(lease, signature, shared, factory)


def _reset_for_tests() -> Optional[None]:
    with _registry._lock:
        _registry._live.clear()
        _registry._stores.clear()
        _registry._warned.clear()
    return None
