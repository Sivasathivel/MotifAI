"""Decay, relevance and merging of agent memory nodes, and the daemon that does the work.

An agent keeps a few hot nodes (its newest state, ready for the next turn).  When a node leaves
the hot set it is first merged into its child, the oldest node that stays hot, so the graph stays
small and the stored text does not grow.  Only that child is rewritten, as a new version (nodes
are append-only).  Beliefs fade by turn, and a merge carries only those still above a threshold.
Nothing is deleted: the merged node is kept (marked ``merged``) and every raw message stays
stored and searchable, so what a merge drops from the notes can still be found and recalled.
Maintenance never reads or changes the raw messages and never calls a model.

The functions here are pure (they take nodes and return nodes).  :class:`MaintenanceDaemon` is
the one background thread of the process that calls
:meth:`~motif_ai.core.agent_memory.AgentMemory.maintain` for every agent of every workflow.

See ``docs/design/agent-memory.md``.
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

from motif_ai.core.memory import StateNode

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MaintenanceConfig:
    """Settings of memory maintenance.  Maintenance is on by default.

    threshold:
        A belief whose confidence has faded below this is not carried into a merge, and is no
        longer shown in the notes.
    decay:
        Per-turn factor for beliefs that have none of their own, and for the recency of a node.
        Both are counted in the agent's own turns, not in time.
    interval:
        Seconds the daemon sleeps between looks.
    min_new_turns:
        An agent is maintained once this many nodes have left its hot set (waiting to be merged).
    summary_chars:
        Only for a merge into a provisional node (whose summary is just an excerpt of the reply):
        the two summaries are joined, and when over this length the oldest text is dropped.  A
        normal merge keeps the child's summary, which the model wrote as a rolling summary.
    """

    enabled: bool = True
    threshold: float = 0.2
    decay: float = 0.9
    interval: float = 2.0
    min_new_turns: int = 1
    summary_chars: int = 1200

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0 or not 0.0 < self.decay <= 1.0:
            raise ValueError("threshold must be in [0, 1] and decay in (0, 1]")
        if self.interval <= 0 or self.min_new_turns < 1 or self.summary_chars < 1:
            raise ValueError("interval, min_new_turns and summary_chars must be positive")


# ---------------------------------------------------------------------------
# Decay and relevance
# ---------------------------------------------------------------------------

def beliefs_of(node: StateNode) -> Iterator[Tuple[str, str, str, Dict[str, Any], Optional[float]]]:
    """``(level, agent, key, entry, decay)`` for every belief of ``node``.

    ``level`` is ``"level1"`` or ``"level2"``; ``agent`` is empty for level 1.
    """
    beliefs = node.beliefs
    for key, entry in beliefs.get("level1", {}).items():
        yield "level1", "", key, entry, beliefs.get("level1_decay", {}).get(key)
    for agent, entries in beliefs.get("level2", {}).items():
        decays = beliefs.get("level2_decay", {}).get(agent, {})
        for key, entry in entries.items():
            yield "level2", agent, key, entry, decays.get(key)


def effective_confidence(
    node: StateNode, entry: Dict[str, Any], decay: Optional[float], now_turn: int,
    config: MaintenanceConfig,
) -> float:
    """A belief's confidence now: what it was when written, times its decay for each turn since."""
    age = max(0, now_turn - int(entry.get("updated_turn", node.turn_end)))
    factor = config.decay if decay is None else decay
    return float(entry.get("confidence", 1.0)) * (factor ** age)


def relevance(
    node: StateNode, now_turn: int, accessed_turn: Optional[int], config: MaintenanceConfig
) -> float:
    """How much the node still matters, from 0 to 1.

    The larger of its best surviving belief and its recency.  Recency fades by ``decay`` per
    turn since the node ended or was last retrieved, whichever is later.  Pinned values and state
    variables do not keep a node relevant: a merge carries them forward whole.
    """
    best = max(
        (effective_confidence(node, entry, decay, now_turn, config)
         for _, _, _, entry, decay in beliefs_of(node) if entry.get("value") is not None),
        default=0.0,
    )
    last = node.turn_end if accessed_turn is None else max(node.turn_end, accessed_turn)
    recency = config.decay ** max(0, now_turn - last)
    return max(best, recency)


# ---------------------------------------------------------------------------
# Merging
# ---------------------------------------------------------------------------

def merge_summaries(old: StateNode, child: StateNode, limit: int) -> str:
    """The summary of a merged node.

    The model writes each node's summary as a rolling summary (the previous one updated with what
    is new), so the child's summary already covers the older node and is kept as it is.  If the
    child is provisional (its summary is only an excerpt of the reply) or has none, the two are
    joined, oldest first, and when over ``limit`` the oldest text is dropped (cut at a word).
    """
    if child.summary and child.summary.strip() and not child.provisional:
        return child.summary.strip()
    texts = [t.strip() for t in (old.summary, child.summary) if t and t.strip()]
    joined = " ".join(texts)
    if len(joined) <= limit:
        return joined
    tail = joined[-(limit - 1):]
    cut = tail.find(" ")
    return "…" + (tail[cut + 1:] if 0 <= cut < len(tail) - 1 else tail)


def _newer(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The entry written later (by its own ``updated_seq``); ``b`` wins a tie."""
    if a is None or b is None:
        return a if b is None else b
    return a if a.get("updated_seq", 0) > b.get("updated_seq", 0) else b


#: most entries of a node's ``evidence`` (the newest are kept when nodes merge)
MAX_EVIDENCE = 40


def merge_into_child(
    old: StateNode, child: StateNode, now_turn: int, config: MaintenanceConfig
) -> StateNode:
    """The new version of ``child`` that also carries what ``old`` held.

    Kept: every state variable that still has a value (the latest write wins, by the entry's
    own ``updated_seq``, and a variable stays pinned if the latest write was pinned) and every
    belief still at or above the threshold.  The child's topic and intent win when it has
    them.  ``old`` is not changed; mark it with :func:`mark_merged`.
    """
    merged = child.copy()
    merged.parent_node_ids = list(dict.fromkeys(
        old.parent_node_ids + [p for p in child.parent_node_ids if p != old.node_id]))
    merged.turn_start = min(old.turn_start, child.turn_start)
    merged.turn_end = max(old.turn_end, child.turn_end)
    merged.topic = child.topic or old.topic
    merged.intent = child.intent or old.intent
    merged.summary = merge_summaries(old, child, config.summary_chars)
    merged.provisional = old.provisional and child.provisional
    merged.refs = [dict(r) for r in {
        (r["agent_id"], r["node_id"]): r for r in old.refs + child.refs}.values()]
    merged.evidence = [dict(e) for e in (old.evidence + child.evidence)[-MAX_EVIDENCE:]]

    merged.state_variables = {}
    for key in dict.fromkeys(list(old.state_variables) + list(child.state_variables)):
        winner = _newer(old.state_variables.get(key), child.state_variables.get(key))
        if winner is not None and winner.get("value") is not None:
            merged.state_variables[key] = dict(winner)

    merged.beliefs = {"level1": {}, "level1_decay": {}, "level2": {}, "level2_decay": {}}
    sources = {"old": old, "child": child}
    candidates: Dict[Tuple[str, str, str], List[Tuple[Dict[str, Any], Optional[float], StateNode]]] = {}
    for node in sources.values():
        for level, agent, key, entry, decay in beliefs_of(node):
            candidates.setdefault((level, agent, key), []).append((entry, decay, node))
    for (level, agent, key), versions in candidates.items():
        entry, decay, owner = versions[0]
        for other in versions[1:]:
            if _newer(entry, other[0]) is other[0]:
                entry, decay, owner = other
        if entry.get("value") is None:
            continue
        if effective_confidence(owner, entry, decay, now_turn, config) < config.threshold:
            continue
        if level == "level1":
            merged.beliefs["level1"][key] = dict(entry)
            if decay is not None:
                merged.beliefs["level1_decay"][key] = decay
        else:
            merged.beliefs["level2"].setdefault(agent, {})[key] = dict(entry)
            if decay is not None:
                merged.beliefs["level2_decay"].setdefault(agent, {})[key] = decay
    return merged


def mark_merged(old: StateNode, child_id: str) -> StateNode:
    """A copy of ``old`` marked as merged into ``child_id`` (a new version when committed)."""
    marked = old.copy()
    marked.status = "merged"
    marked.merged_into = child_id
    return marked


# ---------------------------------------------------------------------------
# The daemon
# ---------------------------------------------------------------------------

_STORE_INTERVAL = 2.0       # how long a daemon with only stores to look after sleeps (a commit wakes it)
_DRAIN_BATCHES = 8          # batches written for one store before the next store, or a yield


class MaintenanceDaemon:
    """The one background thread of the process, for every agent of every workflow.

    It does two kinds of work.  It writes the queued commits of the stores that have handed
    their writing over to it (``MemoryStore.attach_daemon``), a commit waking it at once; and it
    maintains the agents: every ``interval`` seconds it asks each registered agent to maintain
    itself if it has had enough new turns.  Each pass writes first, then maintains, then writes
    what maintenance queued.

    Agents and stores are held weakly, so the daemon never keeps a workflow alive.  The thread
    is a daemon thread and exits when nothing is registered; it starts again when something is.
    """

    _instance: Optional["MaintenanceDaemon"] = None
    _instance_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "MaintenanceDaemon":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self) -> None:
        self._memories: "weakref.WeakSet[Any]" = weakref.WeakSet()
        self._stores: "weakref.WeakSet[Any]" = weakref.WeakSet()
        # Re-entrant: the garbage collector can run a workflow's finalizer (which closes its store
        # and so unregisters it) on this thread while it holds the lock, inside a weak-set walk.
        self._guard = threading.RLock()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.passes = 0

    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._run, name="motif-maintenance", daemon=True)
            self._thread.start()
        self._wake.set()            # the thread may be sleeping for longer than the newcomer wants

    def register(self, memory: Any) -> None:
        with self._guard:
            self._memories.add(memory)
            self._ensure_thread()

    def unregister(self, memory: Any) -> None:
        with self._guard:
            self._memories.discard(memory)

    def register_store(self, store: Any) -> None:
        """Take over writing the queue of ``store``."""
        with self._guard:
            self._stores.add(store)
            self._ensure_thread()

    def unregister_store(self, store: Any) -> None:
        with self._guard:
            self._stores.discard(store)

    def wake(self) -> None:
        """Look now instead of waiting for the interval."""
        self._wake.set()

    def registered(self) -> List[Any]:
        with self._guard:
            return list(self._memories)

    def stores(self) -> List[Any]:
        with self._guard:
            return list(self._stores)

    def _write(self) -> bool:
        """Write queued commits, a few batches per store at a time, yielding in between so the
        agents' own threads run.  Returns whether anything is still queued."""
        backlog = False
        for store in self.stores():
            try:
                if store.drain(_DRAIN_BATCHES):
                    backlog = True
            except Exception:
                logger.exception("Memory write failed")
            time.sleep(0)
        return backlog

    def _run(self) -> None:
        while True:
            memories, stores = self.registered(), self.stores()
            if not memories and not stores:
                with self._guard:
                    if not self._memories and not self._stores:   # nobody registered meanwhile
                        self._thread = None
                        return
                continue
            if self._write():                  # more to write: no waiting
                continue
            interval = min((m.config.maintenance.interval for m in memories),
                           default=_STORE_INTERVAL)
            self._wake.wait(interval)
            self._wake.clear()
            self._write()
            for memory in self.registered():
                try:
                    memory.maintain_if_due()
                except Exception:
                    logger.exception("Memory maintenance failed")
                time.sleep(0)                   # let the agents' own threads run between agents
            self._write()                       # what maintenance queued
            self.passes += 1
