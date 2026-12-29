"""Graph-based agent memory: storage layer.

Agent state is an append-only DAG of :class:`StateNode` objects linked to the raw
conversation messages they were derived from.  See
``docs/design/agent-memory.md`` for the full design.

Two layers live here:

* :class:`MemoryBackend` — the persistence protocol, with
  :class:`SQLiteBackend` (SQLite + FTS5) as the default implementation.
* :class:`MemoryStore` — the front end.  It assigns sequence numbers and node
  versions on the caller's thread, then persists on a background writer thread
  so that callers never wait for a database write.

Typical usage::

    with MemoryStore("agent_state.db") as store:
        node = StateNode(workflow_id="wf", agent_id="USA", topic="tariffs")
        node.set_state("floor_rate", 0.1, pinned=True)
        store.commit(
            nodes=[node],
            messages=[MessageRecord("wf", "USA", "c1", 0, "user", "Hello")],
        )

Search combines FTS5 keyword matching with vector similarity over embedded
messages (``sqlite-vec``).  See :meth:`MemoryStore.search`.

A database file must be owned by one :class:`MemoryStore` at a time; several
workflows may share that store.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import queue
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union, Set

import apsw

from motif_ai.core.embedding import Embedder, default_embedder
from motif_ai.core.thread_count import track
from motif_ai.core.exceptions import ForkUnavailableError, MemoryStoreError
from motif_ai.core.journal import Journal

logger = logging.getLogger(__name__)

NODE_STATUSES = ("hot", "cold", "merged")

_NodeKey = Tuple[str, str]  # (workflow_id, node_id)


def _new_node_id() -> str:
    return uuid.uuid4().hex


def _empty_beliefs() -> Dict[str, Dict[str, Any]]:
    return {"level1": {}, "level1_decay": {}, "level2": {}, "level2_decay": {}}


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass
class StateNode:
    """One version of a node in an agent's state graph.

    ``version`` and ``seq`` are assigned by :meth:`MemoryStore.commit`.  Belief
    and state-variable entries carry their own ``updated_seq``, which decides
    which write is latest when nodes are merged.  Change entries through
    :meth:`set_state`, :meth:`set_belief` and :meth:`set_agent_belief` so that
    the entry is re-stamped on the next commit.
    """

    workflow_id: str
    agent_id: str
    node_id: str = field(default_factory=_new_node_id)
    parent_node_ids: List[str] = field(default_factory=list)
    conversation_id: str = ""
    turn_start: int = 0
    turn_end: int = 0
    topic: str = ""
    intent: str = ""
    summary: str = ""
    beliefs: Dict[str, Dict[str, Any]] = field(default_factory=_empty_beliefs)
    state_variables: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    refs: List[Dict[str, str]] = field(default_factory=list)
    # What the provider's own tools did in these turns (``{"kind", "status", "detail", "results", "turn"}``, and the
    # sources they found as ``{"kind": "sources", "urls": [...]}``): a trail of what the turn was based on.  A summary,
    # kept as references (never the pages); not searched, not put in the prompt.
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "hot"
    merged_into: Optional[str] = None
    created_step: int = 0
    version: int = 0
    seq: int = 0
    # True when the model gave no usable state block: the summary is then an
    # excerpt of the reply, not something the model wrote.
    provisional: bool = False

    def __post_init__(self) -> None:
        if self.status not in NODE_STATUSES:
            raise ValueError(f"status must be one of {NODE_STATUSES}; got {self.status!r}")

    def set_state(self, key: str, value: Any, pinned: Optional[bool] = None) -> None:
        """Set a state variable.  A pinned variable stays pinned unless
        ``pinned=False`` is passed explicitly."""
        if pinned is None:
            pinned = self.state_variables.get(key, {}).get("pinned", False)
        self.state_variables[key] = {"value": value, "pinned": pinned}

    def set_belief(
        self, key: str, value: Any, confidence: float = 1.0, decay: Optional[float] = None
    ) -> None:
        """Set a first-order (``level1``) belief."""
        self.beliefs["level1"][key] = {"value": value, "confidence": confidence}
        if decay is not None:
            self.beliefs["level1_decay"][key] = decay

    def set_agent_belief(
        self,
        agent_name: str,
        key: str,
        value: Any,
        confidence: float = 1.0,
        decay: Optional[float] = None,
    ) -> None:
        """Set a second-order (``level2``) belief about another agent."""
        self.beliefs["level2"].setdefault(agent_name, {})[key] = {
            "value": value,
            "confidence": confidence,
        }
        if decay is not None:
            self.beliefs["level2_decay"].setdefault(agent_name, {})[key] = decay

    def _entries(self) -> List[Dict[str, Any]]:
        """All belief and state-variable entries that carry ``updated_seq``."""
        entries = list(self.state_variables.values())
        entries.extend(self.beliefs.get("level1", {}).values())
        for agent_entries in self.beliefs.get("level2", {}).values():
            entries.extend(agent_entries.values())
        return entries

    def search_text(self) -> str:
        """State and belief keys and values as plain text, for keyword search."""

        def render(value: Any) -> str:
            return value if isinstance(value, str) else json.dumps(value)

        parts = [
            f"{key} {render(entry.get('value'))}"
            for key, entry in self.state_variables.items()
        ]
        parts += [
            f"{key} {render(entry.get('value'))}"
            for key, entry in self.beliefs.get("level1", {}).items()
        ]
        for agent_name, entries in self.beliefs.get("level2", {}).items():
            parts += [
                f"{agent_name} {key} {render(entry.get('value'))}"
                for key, entry in entries.items()
            ]
        return "\n".join(parts)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, payload: str) -> "StateNode":
        return cls(**json.loads(payload))

    def copy(self) -> "StateNode":
        return StateNode.from_json(self.to_json())


@dataclass
class MessageRecord:
    """One raw conversation message.  ``content`` is stored verbatim."""

    workflow_id: str
    agent_id: str
    conversation_id: str
    turn: int
    role: str
    content: Optional[str]
    call_id: Optional[str] = None
    tool_call_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    seq: int = 0
    # Set only on messages returned by vector search: cosine similarity to the query
    # (1.0 = identical).  Not stored, and not part of equality.
    similarity: Optional[float] = field(default=None, compare=False)
    # On an assistant message only: what the provider wants kept with this turn (``state``: opaque items, such as
    # encrypted reasoning; ``response_id``: the id of a reply the provider stored).  Written to ``turn_state``, a
    # table of its own, never to ``messages``: it is not searched, embedded or shown.
    provider: Optional[Dict[str, Any]] = field(default=None, compare=False, repr=False)


@dataclass
class SearchHit:
    """A node returned by :meth:`MemoryStore.search`.

    ``sources`` lists the channels that found it: ``"keyword"``, ``"vector"``.
    ``score`` is a rank-fusion score, useful only for ordering one result list.
    """

    node: StateNode
    score: float
    sources: Tuple[str, ...]
    similarity: Optional[float] = None  # best vector similarity of its messages, if any
    # The messages that matched, best channel first (at most 5).  A node that has absorbed
    # others through a merge covers many turns; these are the ones the search is about.
    messages: List["MessageRecord"] = field(default_factory=list)


_EMBEDDED_ROLES = ("user", "assistant")
_CONTROL_BLOCK = re.compile(
    r"<motif_(state|recall)>.*?(?:</motif_\1>|\Z)", re.DOTALL
)


def strip_control_blocks(text: str) -> str:
    """Remove ``<motif_state>`` and ``<motif_recall>`` blocks from a reply."""
    return _CONTROL_BLOCK.sub("", text).strip()


def _embeddable_text(message: MessageRecord) -> str:
    if message.role not in _EMBEDDED_ROLES or not message.content:
        return ""
    if message.role == "assistant":
        return strip_control_blocks(message.content)
    return message.content.strip()


# ---------------------------------------------------------------------------
# Backend protocol
# ---------------------------------------------------------------------------

class MemoryBackend(Protocol):
    """Persistence interface used by :class:`MemoryStore`.

    Implementations must be safe to call from several threads, and
    :meth:`write` must be atomic.
    """

    def write(self, nodes: Sequence[StateNode], messages: Sequence[MessageRecord]) -> None: ...

    def max_seq(self) -> int: ...

    def latest_versions(self) -> Dict[_NodeKey, int]: ...

    def get_node(self, workflow_id: str, node_id: str) -> Optional[StateNode]: ...

    def node_rows(
        self,
        workflow_id: str,
        agent_id: Optional[str] = None,
        up_to_seq: Optional[int] = None,
    ) -> List[StateNode]: ...

    def latest_nodes(
        self,
        workflow_id: str,
        agent_id: Optional[str] = None,
        up_to_seq: Optional[int] = None,
    ) -> List[StateNode]: ...

    def current_state(
        self, workflow_id: str, agent_id: str, up_to_seq: Optional[int] = None
    ) -> Dict[str, Any]: ...

    def node_id_for_turn(
        self, workflow_id: str, agent_id: str, conversation_id: str, turn: int
    ) -> Optional[str]: ...

    def get_messages(
        self,
        workflow_id: str,
        agent_id: str,
        conversation_id: Optional[str] = None,
        turn_start: Optional[int] = None,
        turn_end: Optional[int] = None,
    ) -> List[MessageRecord]: ...

    def search_nodes(
        self, workflow_id: str, agent_id: str, query: str, limit: int = 3
    ) -> List[StateNode]: ...

    def search_messages(
        self, workflow_id: str, agent_id: str, query: str, limit: int = 3
    ) -> List[MessageRecord]: ...

    def close(self) -> None: ...


class VectorBackend(MemoryBackend, Protocol):
    """A :class:`MemoryBackend` that can also store and search vectors.

    A backend without these methods supports keyword search only.
    """

    def enable_vectors(self, model_id: str, model_version: str, dimension: int) -> None: ...

    def unembedded_messages(self) -> List[MessageRecord]: ...

    def add_embeddings(
        self, message: MessageRecord, vectors: Sequence[Sequence[float]]
    ) -> None: ...

    def vector_search(
        self, workflow_id: str, agent_id: str, vector: Sequence[float], limit: int
    ) -> List[MessageRecord]: ...


# ---------------------------------------------------------------------------
# SQLite implementation
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    seq             INTEGER PRIMARY KEY,
    workflow_id     TEXT NOT NULL,
    agent_id        TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    turn            INTEGER NOT NULL,
    role            TEXT NOT NULL,
    content         TEXT,
    call_id         TEXT,
    tool_call_id    TEXT,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_turn
    ON messages (workflow_id, agent_id, conversation_id, turn);

-- What a provider wants kept with a turn's reply (encrypted reasoning, the id of a stored response); opaque,
-- read only when a request sends it back.  ``seq`` is that of the assistant message.
CREATE TABLE IF NOT EXISTS turn_state (
    seq             INTEGER NOT NULL,
    workflow_id     TEXT NOT NULL,
    agent_id        TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    turn            INTEGER NOT NULL,
    response_id     TEXT,
    state           TEXT,
    PRIMARY KEY (workflow_id, agent_id, conversation_id, turn)
);

CREATE TABLE IF NOT EXISTS nodes (
    seq         INTEGER PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    agent_id    TEXT NOT NULL,
    node_id     TEXT NOT NULL,
    version     INTEGER NOT NULL,
    status      TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    turn_start  INTEGER NOT NULL,
    turn_end    INTEGER NOT NULL,
    topic       TEXT NOT NULL,
    intent      TEXT NOT NULL,
    summary     TEXT NOT NULL,
    state_text  TEXT NOT NULL,
    payload     TEXT NOT NULL,
    UNIQUE (workflow_id, node_id, version)
);
CREATE INDEX IF NOT EXISTS nodes_by_turn
    ON nodes (workflow_id, agent_id, conversation_id, turn_start);
-- the newest conversation of an agent, found when it resumes
CREATE INDEX IF NOT EXISTS messages_by_agent ON messages (workflow_id, agent_id, seq);
CREATE INDEX IF NOT EXISTS nodes_by_agent ON nodes (workflow_id, agent_id, seq);

-- one row per write of a state variable or belief
CREATE TABLE IF NOT EXISTS state_entries (
    seq         INTEGER NOT NULL,
    workflow_id TEXT NOT NULL,
    agent_id    TEXT NOT NULL,
    node_id     TEXT NOT NULL,
    kind        TEXT NOT NULL,      -- 'state' | 'level1' | 'level2'
    subject     TEXT NOT NULL,      -- the other agent for 'level2', else ''
    key         TEXT NOT NULL,
    value       TEXT NOT NULL,
    confidence  REAL,
    decay       REAL,
    pinned      INTEGER NOT NULL,
    PRIMARY KEY (seq, kind, subject, key)
);
CREATE INDEX IF NOT EXISTS state_entries_by_key
    ON state_entries (workflow_id, agent_id, kind, subject, key, seq);

CREATE TABLE IF NOT EXISTS embedding_models (
    model_key     TEXT PRIMARY KEY,
    model_id      TEXT NOT NULL,
    model_version TEXT NOT NULL,
    dimension     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS message_chunks (
    chunk_id    INTEGER PRIMARY KEY,
    model_key   TEXT NOT NULL,
    message_seq INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    UNIQUE (model_key, message_seq, chunk_index)
);

CREATE TABLE IF NOT EXISTS edges (
    workflow_id  TEXT NOT NULL,
    src_agent_id TEXT NOT NULL,
    src_node_id  TEXT NOT NULL,
    dst_agent_id TEXT NOT NULL,
    dst_node_id  TEXT NOT NULL,
    kind         TEXT NOT NULL,
    PRIMARY KEY (workflow_id, src_node_id, dst_node_id, kind)
);

-- Derived, not authored: updated in place by the maintenance daemon.
CREATE TABLE IF NOT EXISTS node_relevance (
    workflow_id    TEXT NOT NULL,
    agent_id       TEXT NOT NULL,
    node_id        TEXT NOT NULL,
    relevance      REAL NOT NULL,
    accessed_turn  INTEGER,
    access_count   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (workflow_id, node_id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts
    USING fts5(content, content='messages', content_rowid='seq',
               tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS messages_after_insert AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts (rowid, content) VALUES (new.seq, new.content);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts
    USING fts5(topic, intent, summary, state_text, content='nodes', content_rowid='seq',
               tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS nodes_after_insert AFTER INSERT ON nodes BEGIN
    INSERT INTO nodes_fts (rowid, topic, intent, summary, state_text)
    VALUES (new.seq, new.topic, new.intent, new.summary, new.state_text);
END;
"""

_MESSAGE_COLUMNS = (
    "seq, workflow_id, agent_id, conversation_id, turn, role, content, "
    "call_id, tool_call_id, created_at"
)

_MAX_QUERY_TERMS = 32
_BUSY_TIMEOUT_MS = 5000
_JOURNAL_TRIM_BYTES = 1 << 20     # empty the journal when the writer is idle and it is this big

# Words too common to say anything about which memory is relevant.
_STOPWORDS = frozenset(
    "a about am an and any are as at be been but by can could did do does for from "
    "had has have he her him his how i if in is it its me my of on or our she should "
    "so that the their them then there these they this those to us was we were what "
    "when where which who why will with would you your".split()
)


def _fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query that ORs its distinct words.

    Common English words are dropped.  Each remaining word is quoted, so user
    input is never interpreted as FTS5 syntax.
    """
    words = (t.lower() for t in re.findall(r"\w+", text))
    terms = list(dict.fromkeys(t for t in words if len(t) > 1 and t not in _STOPWORDS))
    return " OR ".join(f'"{t}"' for t in terms[:_MAX_QUERY_TERMS])


def _scope(workflow_id: str, agent_id: str) -> str:
    """Partition key that keeps each agent's vectors apart."""
    return json.dumps([workflow_id, agent_id])


def _put_entry(state: Dict[str, Any], kind: str, subject: str, key: str, value: Any,
               confidence: Optional[float], decay: Optional[float], pinned: Any, seq: int) -> None:
    """Set one entry of a ``current_state`` result, unless it already holds a newer one."""
    beliefs = state["beliefs"]
    if kind == "state":
        entries, decays = state["state_variables"], None
    elif kind == "level1":
        entries, decays = beliefs["level1"], beliefs["level1_decay"]
    else:
        entries = beliefs["level2"].setdefault(subject, {})
        decays = beliefs["level2_decay"].get(subject)
    if key in entries and (entries[key].get("updated_seq") or 0) >= seq:
        return
    entry: Dict[str, Any] = {"value": value, "updated_seq": seq}
    entries.pop(key, None)                  # keys stay in the order they were last written
    if kind == "state":
        entry["pinned"] = bool(pinned)
    else:
        entry["confidence"] = confidence
        if decay is not None:
            if decays is None:
                decays = beliefs["level2_decay"].setdefault(subject, {})
            decays[key] = decay
        elif decays is not None:
            decays.pop(key, None)
    entries[key] = entry


class SQLiteBackend:
    """SQLite + FTS5 backend.

    Uses APSW, which brings its own SQLite with FTS5 and extension loading, so
    it does not depend on how Python's ``sqlite3`` module was built.

    A file database uses WAL mode with separate reader and writer connections,
    so reads do not wait for an in-progress write.  ``":memory:"`` uses one
    shared connection.
    """

    def __init__(self, db_path: str = ":memory:", synchronous: str = "NORMAL") -> None:
        self.db_path = db_path
        self._write_lock = threading.RLock()
        try:
            self._writer = self._connect(db_path)
            if db_path != ":memory:":
                self._writer.execute("PRAGMA journal_mode=WAL")
                self._writer.execute(f"PRAGMA synchronous={synchronous}")
            with self._writer:
                self._writer.execute(_SCHEMA)
            if db_path == ":memory:":
                self._reader = self._writer
                self._read_lock = self._write_lock
            else:
                self._reader = self._connect(db_path)
                self._read_lock = threading.RLock()
        except apsw.Error as exc:
            raise MemoryStoreError(
                f"Could not open memory database {db_path!r}: {exc}"
            ) from exc
        # set by enable_vectors()
        self._model_key: Optional[str] = None
        self._vector_table = ""

    @staticmethod
    def _connect(db_path: str) -> "apsw.Connection":
        connection = apsw.Connection(db_path)
        # APSW does not wait for a locked database unless told to.
        connection.set_busy_timeout(_BUSY_TIMEOUT_MS)
        return connection

    def _read(self, sql: str, params: Sequence[Any] = ()) -> List[tuple]:
        with self._read_lock:
            return self._reader.execute(sql, params).fetchall()

    def write(self, nodes: Sequence[StateNode], messages: Sequence[MessageRecord]) -> None:
        """Persist nodes and messages in a single transaction."""
        with self._write_lock, self._writer:
            self._writer.executemany(
                f"INSERT INTO messages ({_MESSAGE_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?)",
                [
                    (m.seq, m.workflow_id, m.agent_id, m.conversation_id, m.turn,
                     m.role, m.content, m.call_id, m.tool_call_id, m.created_at)
                    for m in messages
                ],
            )
            kept = [(m.seq, m.workflow_id, m.agent_id, m.conversation_id, m.turn,
                     m.provider.get("response_id"),
                     json.dumps(m.provider["state"]) if m.provider.get("state") else None)
                    for m in messages if m.provider]
            if kept:
                self._writer.executemany(
                    "INSERT OR REPLACE INTO turn_state (seq, workflow_id, agent_id, conversation_id, turn, "
                    "response_id, state) VALUES (?,?,?,?,?,?,?)", kept)
            for node in nodes:
                self._writer.execute(
                    "INSERT INTO nodes (seq, workflow_id, agent_id, node_id, version, "
                    "status, conversation_id, turn_start, turn_end, topic, intent, "
                    "summary, state_text, payload) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (node.seq, node.workflow_id, node.agent_id, node.node_id,
                     node.version, node.status, node.conversation_id,
                     node.turn_start, node.turn_end, node.topic, node.intent,
                     node.summary, node.search_text(), node.to_json()),
                )
                self._writer.executemany(
                    "INSERT INTO state_entries VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    self._new_entry_rows(node),
                )
                edges = [(node.agent_id, parent, "parent") for parent in node.parent_node_ids]
                edges += [(ref["agent_id"], ref["node_id"], "ref") for ref in node.refs]
                self._writer.executemany(
                    "INSERT OR IGNORE INTO edges VALUES (?,?,?,?,?,?)",
                    [
                        (node.workflow_id, node.agent_id, node.node_id, dst_agent, dst, kind)
                        for dst_agent, dst, kind in edges
                    ],
                )

    def resume_info(self, workflow_id: str, agent_id: str, raw_turns: int,
                    conversation_id: Optional[str] = None) -> Optional[dict]:
        """What an agent needs to carry on its newest conversation, or ``None`` if it has none.

        ``conversation_id`` names the conversation to take up instead of the newest (``None``
        if the agent has no such conversation).

        ``conversation_id``; ``next_turn``; ``live`` (the latest version of each node of that
        conversation that has not been merged, oldest first); ``exchanges`` (the last
        ``raw_turns`` turns as ``(user, assistant)`` text, with ``None`` for a missing reply).
        """
        if conversation_id is not None:
            rows = self._read(
                "SELECT conversation_id FROM (SELECT seq, conversation_id FROM messages "
                "WHERE workflow_id = ?1 AND agent_id = ?2 AND conversation_id = ?3 UNION ALL "
                "SELECT seq, conversation_id FROM nodes WHERE workflow_id = ?1 AND agent_id = ?2 "
                "AND conversation_id = ?3) LIMIT 1", (workflow_id, agent_id, conversation_id))
        else:
            rows = self._read(
                "SELECT conversation_id FROM (SELECT seq, conversation_id FROM messages "
                "WHERE workflow_id = ?1 AND agent_id = ?2 UNION ALL SELECT seq, conversation_id "
                "FROM nodes WHERE workflow_id = ?1 AND agent_id = ?2) ORDER BY seq DESC LIMIT 1",
                (workflow_id, agent_id))
        if not rows:
            return None
        conversation = rows[0][0]
        turns = self._read(
            "SELECT MAX(t) FROM (SELECT MAX(turn) AS t FROM messages WHERE workflow_id = ?1 "
            "AND agent_id = ?2 AND conversation_id = ?3 AND role != 'conversation_start' "
            "UNION ALL SELECT MAX(turn_end) FROM nodes WHERE workflow_id = ?1 "
            "AND agent_id = ?2 AND conversation_id = ?3)", (workflow_id, agent_id, conversation))
        last = turns[0][0]
        live = [StateNode.from_json(r[0]) for r in self._read(
            "SELECT payload FROM nodes n WHERE workflow_id = ?1 AND agent_id = ?2 "
            "AND conversation_id = ?3 AND status != 'merged' AND version = "
            "(SELECT MAX(version) FROM nodes m WHERE m.workflow_id = n.workflow_id "
            "AND m.node_id = n.node_id) ORDER BY turn_end, seq",
            (workflow_id, agent_id, conversation))]
        exchanges: List[Tuple[Optional[str], Optional[str]]] = []
        if raw_turns > 0 and last is not None:
            by_turn: Dict[int, List[Optional[str]]] = {}
            for turn, role, content in self._read(
                    "SELECT turn, role, content FROM messages WHERE workflow_id = ? AND "
                    "agent_id = ? AND conversation_id = ? AND turn > ? AND "
                    "role IN ('user', 'assistant') ORDER BY seq",
                    (workflow_id, agent_id, conversation, last - raw_turns)):
                by_turn.setdefault(turn, [None, None])[0 if role == "user" else 1] = content
            exchanges = [tuple(v) for _, v in sorted(by_turn.items())]  # type: ignore[misc]
            kept = {r[0]: {"response_id": r[1], "state": json.loads(r[2]) if r[2] else None}
                    for r in self._read(
                        "SELECT turn, response_id, state FROM turn_state WHERE workflow_id = ? AND "
                        "agent_id = ? AND conversation_id = ? AND turn > ?",
                        (workflow_id, agent_id, conversation, last - raw_turns))}
            exchange_states = [kept.get(t) for t, _ in sorted(by_turn.items())]
        else:
            exchange_states = []
        return {"conversation_id": conversation, "next_turn": 0 if last is None else last + 1,
                "live": live, "exchanges": exchanges, "exchange_states": exchange_states,
                "open_turn": self._open_turn(workflow_id, agent_id, conversation, last)}

    def tagged_reply(self, workflow_id: str, agent_id: str, tag: str) -> Optional[str]:
        """The stored reply of the turn that carries ``tag`` (see :mod:`motif_ai.core.context`),
        or ``None`` if there is no such turn or it has no reply yet."""
        rows = self._read(
            "SELECT conversation_id, turn FROM messages WHERE workflow_id = ? AND agent_id = ? "
            "AND role = 'episode_tag' AND content = ? ORDER BY seq DESC LIMIT 1",
            (workflow_id, agent_id, tag))
        if not rows:
            return None
        reply = self._read(
            "SELECT content FROM messages WHERE workflow_id = ? AND agent_id = ? AND "
            "conversation_id = ? AND turn = ? AND role = 'assistant' ORDER BY seq DESC LIMIT 1",
            (workflow_id, agent_id, rows[0][0], rows[0][1]))
        return reply[0][0] if reply else None

    def _open_turn(self, workflow_id: str, agent_id: str, conversation: str,
                   last: Optional[int]) -> Optional[dict]:
        """The last turn if the process stopped in the middle of it: an input that was stored
        but has no reply, no node and no failure marker.  ``attempts`` counts the first run
        and every retry."""
        if last is None:
            return None
        rows = self._read(
            "SELECT role, content FROM messages WHERE workflow_id = ? AND agent_id = ? "
            "AND conversation_id = ? AND turn = ? ORDER BY seq",
            (workflow_id, agent_id, conversation, last))
        roles = [r[0] for r in rows]
        if "user" not in roles or "assistant" in roles or "turn_failed" in roles:
            return None
        if self._read("SELECT 1 FROM nodes WHERE workflow_id = ? AND agent_id = ? "
                      "AND conversation_id = ? AND turn_start = ? LIMIT 1",
                      (workflow_id, agent_id, conversation, last)):
            return None
        user_input = next(content for role, content in rows if role == "user")
        tools = [(r[0], r[1], r[2]) for r in self._read(
            "SELECT role, content, tool_call_id FROM messages WHERE workflow_id = ? AND "
            "agent_id = ? AND conversation_id = ? AND turn = ? AND role IN ('tool_request', "
            "'tool') ORDER BY seq", (workflow_id, agent_id, conversation, last))]
        return {"turn": last, "input": user_input, "attempts": 1 + roles.count("turn_attempt"),
                "tools": tools}

    # -- forking (MEMCHG-5) -------------------------------------------------------------------
    _COPY_BATCH = 2000

    def _open_turns_as_of(self, workflow_id: str, cut: int) -> List[Tuple[str, str, int]]:
        """``(agent, conversation, turn)`` of each agent's newest turn at ``cut`` that was still
        open: an input stored with no reply, no failure marker and no node, which resuming would
        take for an interrupted turn and run again."""
        out: List[Tuple[str, str, int]] = []
        for agent_id, conversation in self._read(
                "SELECT agent_id, conversation_id FROM (SELECT seq, agent_id, conversation_id "
                "FROM messages WHERE workflow_id = ?1 AND seq <= ?2 UNION ALL SELECT seq, "
                "agent_id, conversation_id FROM nodes WHERE workflow_id = ?1 AND seq <= ?2) "
                "GROUP BY agent_id HAVING seq = MAX(seq)", (workflow_id, cut)):
            last = self._read(
                "SELECT MAX(turn) FROM messages WHERE workflow_id = ? AND agent_id = ? AND "
                "conversation_id = ? AND seq <= ? AND role != 'conversation_start'",
                (workflow_id, agent_id, conversation, cut))[0][0]
            if last is None:
                continue
            roles = [r[0] for r in self._read(
                "SELECT role FROM messages WHERE workflow_id = ? AND agent_id = ? AND "
                "conversation_id = ? AND turn = ? AND seq <= ?",
                (workflow_id, agent_id, conversation, last, cut))]
            if "user" not in roles or "assistant" in roles or "turn_failed" in roles:
                continue
            if self._read("SELECT 1 FROM nodes WHERE workflow_id = ? AND agent_id = ? AND "
                          "conversation_id = ? AND turn_start = ? AND seq <= ? LIMIT 1",
                          (workflow_id, agent_id, conversation, last, cut)):
                continue
            out.append((agent_id, conversation, last))
        return out

    def copy_as_of(self, dest: "apsw.Connection", up_to_seq: int,
                   workflow_ids: Optional[Sequence[str]] = None,
                   also_turns: Optional[Sequence[Tuple[str, str, str, int]]] = None) -> Dict[str, Any]:
        """Copy what the store held when its sequence number was ``up_to_seq`` into ``dest``, a
        connection to an empty store of the same schema (the caller owns its transaction).

        Messages, node versions, state entries and the edges of those nodes, and the vectors of
        those messages (when this store has them and ``sqlite-vec`` loads in ``dest``; if not,
        the fork embeds them again in the background).  Sequence numbers, node ids and versions
        are kept, so references stay valid.  A turn that was still open at the cut (an input
        stored, no reply) is left out.  Derived relevance is not copied: the fork's own
        maintenance computes it.  The source is read in one transaction, so the copy is one
        consistent moment, and is not written to.

        ``also_turns`` (``(workflow, agent, conversation, turn)``) adds whole turns written after
        the cut, with their sequence numbers (a replay that re-runs only some turns keeps the
        others' memory); a turn already copied is left as it is.  Their vectors are not copied
        (the fork embeds them in the background).
        """
        counts = {"messages": 0, "nodes": 0, "state_entries": 0, "edges": 0, "vectors": 0,
                  "open_turns_left_out": 0}
        with self._read_lock:
            reader = self._reader
            reader.execute("BEGIN")
            try:
                if workflow_ids is None:
                    workflow_ids = [r[0] for r in reader.execute(
                        "SELECT workflow_id FROM messages WHERE seq <= ?1 UNION "
                        "SELECT workflow_id FROM nodes WHERE seq <= ?1", (up_to_seq,))]
                for workflow_id in workflow_ids:
                    self._copy_workflow(dest, workflow_id, up_to_seq, counts)
                if self._vector_table:
                    self._copy_vectors(dest, workflow_ids, up_to_seq, counts)
                for turn in also_turns or ():
                    self._copy_turn(dest, turn, counts)
            finally:
                reader.execute("ROLLBACK")
        return counts

    def _copy_turn(self, dest, turn: Tuple[str, str, str, int], counts: Dict[str, Any]) -> None:
        """One whole turn (its messages, its nodes with their state entries and edges) into ``dest``,
        keeping what is already there."""
        workflow_id, agent_id, conversation_id, number = turn
        where = "workflow_id = ? AND agent_id = ? AND conversation_id = ? AND "
        key = [workflow_id, agent_id, conversation_id]
        for batch in self._batches(
                f"SELECT {_MESSAGE_COLUMNS} FROM messages WHERE {where}turn = ? ORDER BY seq",
                [*key, number]):
            dest.executemany(
                f"INSERT OR IGNORE INTO messages ({_MESSAGE_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?)",
                batch)
            counts["messages"] += len(batch)
        for batch in self._batches(
                f"SELECT seq, workflow_id, agent_id, conversation_id, turn, response_id, state FROM turn_state "
                f"WHERE {where}turn = ?", [*key, number]):
            dest.executemany("INSERT OR IGNORE INTO turn_state VALUES (?,?,?,?,?,?,?)", batch)
        edges = set()
        seqs = []
        for batch in self._batches(
                "SELECT seq, workflow_id, agent_id, node_id, version, status, conversation_id, "
                "turn_start, turn_end, topic, intent, summary, state_text, payload FROM nodes "
                f"WHERE {where}turn_start = ? ORDER BY seq", [*key, number]):
            dest.executemany("INSERT OR IGNORE INTO nodes (seq, workflow_id, agent_id, node_id, "
                             "version, status, conversation_id, turn_start, turn_end, topic, "
                             "intent, summary, state_text, payload) "
                             "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch)
            counts["nodes"] += len(batch)
            for row in batch:
                seqs.append(row[0])
                payload = json.loads(row[13])
                for parent in payload.get("parent_node_ids") or []:
                    edges.add((workflow_id, row[2], row[3], row[2], parent, "parent"))
                for ref in payload.get("refs") or []:
                    edges.add((workflow_id, row[2], row[3], ref["agent_id"], ref["node_id"], "ref"))
        if edges:
            dest.executemany("INSERT OR IGNORE INTO edges VALUES (?,?,?,?,?,?)", sorted(edges))
            counts["edges"] += len(edges)
        for seq in seqs:
            for batch in self._batches(
                    "SELECT * FROM state_entries WHERE workflow_id = ? AND seq = ?",
                    (workflow_id, seq)):
                dest.executemany("INSERT OR IGNORE INTO state_entries VALUES "
                                 "(?,?,?,?,?,?,?,?,?,?,?)", batch)
                counts["state_entries"] += len(batch)

    def _batches(self, sql: str, params: Sequence[Any]):
        batch: List[tuple] = []
        for row in self._reader.execute(sql, params):
            batch.append(row)
            if len(batch) >= self._COPY_BATCH:
                yield batch
                batch = []
        if batch:
            yield batch

    def _copy_workflow(self, dest, workflow_id: str, cut: int, counts: Dict[str, Any]) -> None:
        open_turns = self._open_turns_as_of(workflow_id, cut)
        counts["open_turns_left_out"] += len(open_turns)
        skip = "".join(" AND NOT (agent_id = ? AND conversation_id = ? AND turn = ?)"
                       for _ in open_turns)
        skip_params = [v for turn in open_turns for v in turn]
        for batch in self._batches(
                f"SELECT {_MESSAGE_COLUMNS} FROM messages WHERE workflow_id = ? AND seq <= ?"
                f"{skip} ORDER BY seq", [workflow_id, cut, *skip_params]):
            dest.executemany(
                f"INSERT INTO messages ({_MESSAGE_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?)", batch)
            counts["messages"] += len(batch)
        for batch in self._batches(
                "SELECT seq, workflow_id, agent_id, conversation_id, turn, response_id, state FROM turn_state "
                "WHERE workflow_id = ? AND seq <= ? ORDER BY seq", (workflow_id, cut)):
            dest.executemany("INSERT OR IGNORE INTO turn_state VALUES (?,?,?,?,?,?,?)", batch)
        edges = set()
        for batch in self._batches(
                "SELECT seq, workflow_id, agent_id, node_id, version, status, conversation_id, "
                "turn_start, turn_end, topic, intent, summary, state_text, payload FROM nodes "
                "WHERE workflow_id = ? AND seq <= ? ORDER BY seq", (workflow_id, cut)):
            dest.executemany("INSERT INTO nodes (seq, workflow_id, agent_id, node_id, version, "
                             "status, conversation_id, turn_start, turn_end, topic, intent, "
                             "summary, state_text, payload) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                             batch)
            counts["nodes"] += len(batch)
            for row in batch:           # edges are rebuilt from the nodes copied, as write() does
                payload = json.loads(row[13])
                for parent in payload.get("parent_node_ids") or []:
                    edges.add((workflow_id, row[2], row[3], row[2], parent, "parent"))
                for ref in payload.get("refs") or []:
                    edges.add((workflow_id, row[2], row[3], ref["agent_id"], ref["node_id"],
                               "ref"))
        if edges:
            dest.executemany("INSERT OR IGNORE INTO edges VALUES (?,?,?,?,?,?)", sorted(edges))
            counts["edges"] += len(edges)
        for batch in self._batches(
                "SELECT * FROM state_entries WHERE workflow_id = ? AND seq <= ? ORDER BY seq",
                (workflow_id, cut)):
            dest.executemany("INSERT INTO state_entries VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch)
            counts["state_entries"] += len(batch)

    def _copy_vectors(self, dest, workflow_ids: Sequence[str], cut: int,
                      counts: Dict[str, Any]) -> None:
        """The vectors of the copied messages for this store's embedding model.  Best effort: a
        failure leaves the fork without them (it embeds the messages again), never without data."""
        import sqlite_vec

        model = self._read("SELECT model_id, model_version, dimension FROM embedding_models "
                           "WHERE model_key = ?", (self._model_key,))
        if not model:
            return
        dest.execute("SAVEPOINT vectors")
        try:
            dest.enable_load_extension(True)
            try:
                sqlite_vec.load(dest)
            finally:
                dest.enable_load_extension(False)
            dest.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS {self._vector_table} USING vec0("
                "chunk_id integer primary key, scope text partition key, "
                f"embedding float[{int(model[0][2])}] distance_metric=cosine)")
            dest.execute("INSERT OR IGNORE INTO embedding_models VALUES (?,?,?,?)",
                         (self._model_key, *model[0]))
            for workflow_id in workflow_ids:
                for batch in self._batches(
                        "SELECT c.chunk_id, c.model_key, c.message_seq, c.chunk_index "
                        "FROM message_chunks c JOIN messages m ON m.seq = c.message_seq "
                        "WHERE c.model_key = ? AND m.workflow_id = ? AND m.seq <= ? "
                        "ORDER BY c.chunk_id", (self._model_key, workflow_id, cut)):
                    dest.executemany("INSERT INTO message_chunks VALUES (?,?,?,?)", batch)
                    ids = [r[0] for r in batch]
                    for start in range(0, len(ids), 500):
                        part = ids[start:start + 500]
                        marks = ",".join("?" * len(part))
                        vectors = self._reader.execute(
                            f"SELECT chunk_id, scope, embedding FROM {self._vector_table} "
                            f"WHERE chunk_id IN ({marks})", part).fetchall()
                        dest.executemany(f"INSERT INTO {self._vector_table} "
                                         "(chunk_id, scope, embedding) VALUES (?,?,?)", vectors)
                        counts["vectors"] += len(vectors)
            dest.execute("RELEASE vectors")
        except Exception as exc:                                  # noqa: BLE001
            dest.execute("ROLLBACK TO vectors")
            dest.execute("RELEASE vectors")
            counts["vectors"] = 0
            logger.warning("Fork: the vectors were not copied (%s: %s); the fork embeds the "
                           "messages again.", type(exc).__name__, exc)

    def set_relevance(self, rows: Sequence[tuple]) -> None:
        """Store derived relevance: ``(workflow_id, agent_id, node_id, relevance,
        accessed_turn, access_count)``.  Replaces earlier values, in one transaction."""
        with self._write_lock, self._writer:
            self._writer.executemany(
                "INSERT INTO node_relevance VALUES (?,?,?,?,?,?) "
                "ON CONFLICT (workflow_id, node_id) DO UPDATE SET "
                "relevance = excluded.relevance, accessed_turn = excluded.accessed_turn, "
                "access_count = excluded.access_count",
                list(rows))

    def get_relevance(self, workflow_id: str, agent_id: str) -> Dict[str, tuple]:
        """``node_id -> (relevance, accessed_turn, access_count)`` as last stored."""
        rows = self._read(
            "SELECT node_id, relevance, accessed_turn, access_count FROM node_relevance "
            "WHERE workflow_id = ? AND agent_id = ?", (workflow_id, agent_id))
        return {r[0]: (r[1], r[2], r[3]) for r in rows}

    @staticmethod
    def _new_entry_rows(node: StateNode) -> List[tuple]:
        """Rows for the entries written by this node version (not carried ones)."""
        beliefs = node.beliefs
        groups = [("state", "", node.state_variables, {})]
        groups.append(
            ("level1", "", beliefs.get("level1", {}), beliefs.get("level1_decay", {}))
        )
        for subject, entries in beliefs.get("level2", {}).items():
            decays = beliefs.get("level2_decay", {}).get(subject, {})
            groups.append(("level2", subject, entries, decays))
        return [
            (node.seq, node.workflow_id, node.agent_id, node.node_id, kind, subject,
             key, json.dumps(entry.get("value")), entry.get("confidence"),
             decays.get(key), int(bool(entry.get("pinned", False))))
            for kind, subject, entries, decays in groups
            for key, entry in entries.items()
            if entry.get("updated_seq") == node.seq
        ]

    def current_state(
        self, workflow_id: str, agent_id: str, up_to_seq: Optional[int] = None
    ) -> Dict[str, Any]:
        """The latest value of every state variable and belief of an agent.

        Returns ``{"state_variables": ..., "beliefs": ...}``, shaped like the
        fields of :class:`StateNode`.
        """
        sql = (
            # SQLite takes the other columns from the row that holds MAX(seq).
            "SELECT kind, subject, key, value, confidence, decay, pinned, MAX(seq) "
            "FROM state_entries WHERE workflow_id = ? AND agent_id = ?"
        )
        params: List[Any] = [workflow_id, agent_id]
        if up_to_seq is not None:
            sql += " AND seq <= ?"
            params.append(up_to_seq)
        rows = self._read(sql + " GROUP BY kind, subject, key ORDER BY MAX(seq)", params)

        state: Dict[str, Any] = {"state_variables": {}, "beliefs": _empty_beliefs()}
        for kind, subject, key, value, confidence, decay, pinned, seq in rows:
            _put_entry(state, kind, subject, key, json.loads(value), confidence, decay,
                       pinned, seq)
        return state

    def latest_nodes(
        self,
        workflow_id: str,
        agent_id: Optional[str] = None,
        up_to_seq: Optional[int] = None,
    ) -> List[StateNode]:
        """The latest version of each node, as of ``up_to_seq`` (or now)."""
        where = "workflow_id = ?"
        params: List[Any] = [workflow_id]
        if agent_id is not None:
            where += " AND agent_id = ?"
            params.append(agent_id)
        if up_to_seq is not None:
            where += " AND seq <= ?"
            params.append(up_to_seq)
        rows = self._read(
            "SELECT payload FROM nodes WHERE seq IN "
            f"(SELECT MAX(seq) FROM nodes WHERE {where} GROUP BY node_id) ORDER BY seq",
            params,
        )
        return [StateNode.from_json(r[0]) for r in rows]

    def node_id_for_turn(
        self, workflow_id: str, agent_id: str, conversation_id: str, turn: int
    ) -> Optional[str]:
        """The most recently written node that links to a conversation turn."""
        rows = self._read(
            "SELECT node_id FROM nodes WHERE workflow_id = ? AND agent_id = ? "
            "AND conversation_id = ? AND turn_start <= ? AND turn_end >= ? "
            "ORDER BY seq DESC LIMIT 1",
            (workflow_id, agent_id, conversation_id, turn, turn),
        )
        return rows[0][0] if rows else None

    def node_ids_for_turns(
        self, workflow_id: str, turns: Sequence[Tuple[str, str, int]]
    ) -> Dict[Tuple[str, str, int], Optional[str]]:
        """:meth:`node_id_for_turn` for many ``(agent, conversation, turn)`` at once: one query
        for each conversation instead of one for each turn.  Same answers."""
        wanted: Dict[Tuple[str, str], List[int]] = {}
        for agent_id, conversation_id, turn in dict.fromkeys(turns):
            wanted.setdefault((agent_id, conversation_id), []).append(turn)
        found: Dict[Tuple[str, str, int], Optional[str]] = {}
        for (agent_id, conversation_id), numbers in wanted.items():
            rows = self._read(
                "SELECT node_id, turn_start, turn_end FROM nodes WHERE workflow_id = ? "
                "AND agent_id = ? AND conversation_id = ? AND turn_start <= ? AND turn_end >= ? "
                "ORDER BY seq DESC",
                (workflow_id, agent_id, conversation_id, max(numbers), min(numbers)),
            )
            for turn in numbers:         # newest write first, as node_id_for_turn
                found[(agent_id, conversation_id, turn)] = next(
                    (r[0] for r in rows if r[1] <= turn <= r[2]), None)
        return found

    # ------------------------------------------------------------------
    # Vectors (sqlite-vec)
    # ------------------------------------------------------------------

    def enable_vectors(self, model_id: str, model_version: str, dimension: int) -> None:
        """Load ``sqlite-vec`` and open the vector table for one embedding model.

        Each ``(model_id, model_version, dimension)`` gets its own table.
        """
        import sqlite_vec

        connections = [self._writer]
        if self._reader is not self._writer:
            connections.append(self._reader)
        for connection in connections:
            connection.enable_load_extension(True)
            try:
                sqlite_vec.load(connection)
            finally:
                connection.enable_load_extension(False)

        identity = json.dumps([model_id, model_version, dimension])
        key = hashlib.sha256(identity.encode()).hexdigest()[:16]
        table = f"message_vectors_{key}"
        with self._write_lock, self._writer:
            self._writer.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING vec0("
                "chunk_id integer primary key, scope text partition key, "
                f"embedding float[{int(dimension)}] distance_metric=cosine)"
            )
            self._writer.execute(
                "INSERT OR IGNORE INTO embedding_models VALUES (?,?,?,?)",
                (key, model_id, model_version, dimension),
            )
        self._model_key, self._vector_table = key, table

    def unembedded_messages(self) -> List[MessageRecord]:
        """Messages that have no vector for the current embedding model."""
        rows = self._read(
            f"SELECT {_MESSAGE_COLUMNS} FROM messages AS m "
            "WHERE m.role IN ('user', 'assistant') AND COALESCE(m.content, '') != '' "
            "AND NOT EXISTS (SELECT 1 FROM message_chunks AS c "
            "                WHERE c.model_key = ? AND c.message_seq = m.seq) "
            "ORDER BY m.seq",
            (self._model_key,),
        )
        return [self._to_message(r) for r in rows]

    def add_embeddings(
        self, message: MessageRecord, vectors: Sequence[Sequence[float]]
    ) -> None:
        """Store one vector per chunk of a message, in a single transaction."""
        import sqlite_vec

        scope = _scope(message.workflow_id, message.agent_id)
        with self._write_lock, self._writer:
            for index, vector in enumerate(vectors):
                self._writer.execute(
                    "INSERT OR IGNORE INTO message_chunks "
                    "(model_key, message_seq, chunk_index) VALUES (?,?,?)",
                    (self._model_key, message.seq, index),
                )
                if self._writer.changes():
                    self._writer.execute(
                        f"INSERT INTO {self._vector_table} (chunk_id, scope, embedding) "
                        "VALUES (?,?,?)",
                        (self._writer.last_insert_rowid(), scope,
                         sqlite_vec.serialize_float32(list(vector))),
                    )

    def vector_search(
        self, workflow_id: str, agent_id: str, vector: Sequence[float], limit: int
    ) -> List[MessageRecord]:
        """Messages nearest to ``vector``, closest first, without duplicates."""
        import sqlite_vec

        columns = ", ".join(f"m.{c}" for c in _MESSAGE_COLUMNS.split(", "))
        rows = self._read(
            "WITH nearest AS ("
            f"  SELECT chunk_id, distance FROM {self._vector_table} "
            "  WHERE embedding MATCH ? AND k = ? AND scope = ?) "
            f"SELECT {columns}, nearest.distance FROM nearest "
            "JOIN message_chunks AS c ON c.chunk_id = nearest.chunk_id "
            "JOIN messages AS m ON m.seq = c.message_seq "
            "ORDER BY nearest.distance",
            (sqlite_vec.serialize_float32(list(vector)), limit,
             _scope(workflow_id, agent_id)),
        )
        closest: Dict[int, tuple] = {}
        for row in rows:  # nearest first: a message with several chunks keeps its best one
            closest.setdefault(row[0], row)
        messages = []
        for row in closest.values():
            message = self._to_message(row[:-1])
            message.similarity = 1.0 - row[-1]  # cosine distance -> cosine similarity
            messages.append(message)
        return messages

    def max_seq(self) -> int:
        rows = self._read(
            "SELECT MAX(COALESCE((SELECT MAX(seq) FROM nodes), 0), "
            "COALESCE((SELECT MAX(seq) FROM messages), 0))"
        )
        return rows[0][0]

    def latest_versions(self) -> Dict[_NodeKey, int]:
        rows = self._read(
            "SELECT workflow_id, node_id, MAX(version) FROM nodes "
            "GROUP BY workflow_id, node_id"
        )
        return {(wf, node_id): version for wf, node_id, version in rows}

    def get_node(self, workflow_id: str, node_id: str) -> Optional[StateNode]:
        rows = self._read(
            "SELECT payload FROM nodes WHERE workflow_id = ? AND node_id = ? "
            "ORDER BY version DESC LIMIT 1",
            (workflow_id, node_id),
        )
        return StateNode.from_json(rows[0][0]) if rows else None

    def node_rows(
        self,
        workflow_id: str,
        agent_id: Optional[str] = None,
        up_to_seq: Optional[int] = None,
    ) -> List[StateNode]:
        """Every node version, in the order it was written."""
        sql = "SELECT payload FROM nodes WHERE workflow_id = ?"
        params: List[Any] = [workflow_id]
        if agent_id is not None:
            sql += " AND agent_id = ?"
            params.append(agent_id)
        if up_to_seq is not None:
            sql += " AND seq <= ?"
            params.append(up_to_seq)
        return [StateNode.from_json(r[0]) for r in self._read(sql + " ORDER BY seq", params)]

    def get_messages(
        self,
        workflow_id: str,
        agent_id: str,
        conversation_id: Optional[str] = None,
        turn_start: Optional[int] = None,
        turn_end: Optional[int] = None,
    ) -> List[MessageRecord]:
        sql = f"SELECT {_MESSAGE_COLUMNS} FROM messages WHERE workflow_id = ? AND agent_id = ?"
        params: List[Any] = [workflow_id, agent_id]
        for clause, value in (
            ("conversation_id = ?", conversation_id),
            ("turn >= ?", turn_start),
            ("turn <= ?", turn_end),
        ):
            if value is not None:
                sql += f" AND {clause}"
                params.append(value)
        return [self._to_message(r) for r in self._read(sql + " ORDER BY seq", params)]

    def search_nodes(
        self, workflow_id: str, agent_id: str, query: str, limit: int = 3
    ) -> List[StateNode]:
        """Best keyword matches among current, unmerged nodes.

        Searches topic, intent, summary, and state and belief keys and values.
        """
        match = _fts_query(query)
        if not match:
            return []
        rows = self._read(
            "SELECT n.payload FROM nodes_fts "
            "JOIN nodes AS n ON n.seq = nodes_fts.rowid "
            "WHERE nodes_fts MATCH ? AND n.workflow_id = ? AND n.agent_id = ? "
            "AND n.status != 'merged' "
            "AND n.version = (SELECT MAX(version) FROM nodes AS v "
            "                 WHERE v.workflow_id = n.workflow_id AND v.node_id = n.node_id) "
            "ORDER BY bm25(nodes_fts), n.seq DESC LIMIT ?",
            (match, workflow_id, agent_id, limit),
        )
        return [StateNode.from_json(r[0]) for r in rows]

    def search_messages(
        self, workflow_id: str, agent_id: str, query: str, limit: int = 3
    ) -> List[MessageRecord]:
        match = _fts_query(query)
        if not match:
            return []
        columns = ", ".join(f"m.{c}" for c in _MESSAGE_COLUMNS.split(", "))
        rows = self._read(
            f"SELECT {columns} FROM messages_fts "
            "JOIN messages AS m ON m.seq = messages_fts.rowid "
            "WHERE messages_fts MATCH ? AND m.workflow_id = ? AND m.agent_id = ? "
            "ORDER BY bm25(messages_fts), m.seq DESC LIMIT ?",
            (match, workflow_id, agent_id, limit),
        )
        return [self._to_message(r) for r in rows]

    @staticmethod
    def _to_message(row: tuple) -> MessageRecord:
        return MessageRecord(**dict(zip(_MESSAGE_COLUMNS.split(", "), row)))

    def close(self) -> None:
        with self._write_lock:
            if self._reader is not self._writer:
                with self._read_lock:
                    self._reader.close()
            self._writer.close()


# ---------------------------------------------------------------------------
# Store (write-behind front end)
# ---------------------------------------------------------------------------

_STOP = object()
_BACKFILL = object()

DEFAULT_VECTOR_TIMEOUT = 0.15  # seconds


@dataclass(frozen=True)
class RetryPolicy:
    """Retries of calls to AgentOS services.  The default is no retries.

    Only calls that fail with one of ``retry_on`` (gRPC status names) are repeated.
    Reads and writes are both safe to repeat: a write is keyed by node id and version.
    The delay doubles after every failed attempt, up to ``max_delay``.  Retries apply
    only to AgentOS services; the local SQLite backend does not fail this way.
    """

    max_attempts: int = 1             # 1 = try once, never retry
    initial_delay: float = 0.1        # seconds
    max_delay: float = 2.0
    retry_on: Tuple[str, ...] = ("UNAVAILABLE", "DEADLINE_EXCEEDED")

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.initial_delay < 0 or self.max_delay < 0:
            raise ValueError("delays must not be negative")

    def delay(self, failed_attempts: int) -> float:
        """Seconds to wait after ``failed_attempts`` failures."""
        return min(self.max_delay, self.initial_delay * (2 ** (failed_attempts - 1)))
_WARNING_INTERVAL = 60.0  # seconds between repeats of the same warning
_MAX_PARALLEL_QUERIES = 4

# Process-wide vector-search settings (MEMCHG-1), set by ``configure_vector_search``.  The
# defaults are the original behaviour: each store has its own 4 slots, and a search that finds
# none free is answered from keywords only.
_vector_lock = threading.Lock()
_shared_query_slots: Optional[threading.BoundedSemaphore] = None
_shared_query_slots_size: Optional[int] = None
_wait_for_slot_default = False
_vector_timeout_floor: Optional[float] = None    # seconds; stores wait at least this long


def vector_search_settings() -> Dict[str, Any]:
    """The vector-search policy new stores get: ``slots`` is the size of the pool shared by all
    stores, or ``None`` for the original 4 slots per store; ``wait`` is whether a search queues."""
    with _vector_lock:
        return {"slots": _shared_query_slots_size, "wait": _wait_for_slot_default,
                "per_store_slots": _MAX_PARALLEL_QUERIES, "timeout_floor": _vector_timeout_floor}


def configure_vector_search(slots: Optional[int] = None, wait: bool = False,
                            timeout_floor: Optional[float] = None) -> None:
    """Set the vector-search policy for stores created after this call.

    ``slots`` is the most vector searches that run at once, *shared by every store of the
    process* (one pool of CPUs serves them all); ``None`` restores one private set of 4 slots per
    store.  ``wait`` makes a search that finds no free slot wait for one, within its
    ``vector_timeout``, instead of falling back to keywords at once.  Calling it with no
    arguments restores the original behaviour.

    ``timeout_floor`` (seconds) raises the ``vector_timeout`` of new stores to at least this: a
    search that queues for a slot spends part of its timeout waiting, so the original 0.15 s is
    too tight once searches overlap.  A store that has no timeout (``None``) or a longer one keeps
    it; ``None`` leaves every timeout as the application set it.
    """
    global _shared_query_slots, _shared_query_slots_size, _wait_for_slot_default
    global _vector_timeout_floor
    if timeout_floor is not None and (isinstance(timeout_floor, bool)
                                      or not isinstance(timeout_floor, (int, float))
                                      or timeout_floor <= 0):
        raise ValueError(f"timeout_floor must be a positive number or None, got {timeout_floor!r}")
    if slots is not None and (not isinstance(slots, int) or isinstance(slots, bool) or slots < 1):
        raise ValueError(f"slots must be a positive integer or None, got {slots!r}")
    with _vector_lock:
        _shared_query_slots = None if slots is None else threading.BoundedSemaphore(slots)
        _shared_query_slots_size = slots
        _wait_for_slot_default = bool(wait)
        _vector_timeout_floor = None if timeout_floor is None else float(timeout_floor)


class _SlotTimeout(Exception):
    """A vector search gave up waiting for a free slot."""
_QUERY_CACHE_SIZE = 128
DEFAULT_EMBEDDING_QUEUE_SIZE = 1000   # messages
_EMBED_RETRY_DELAY = 0.2               # seconds, times the number of the retry
_RRF_K = 60


def _rank_fusion(rankings: Sequence[Sequence[str]]) -> List[Tuple[str, float]]:
    """Reciprocal rank fusion: combine ranked id lists, best first."""
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (_RRF_K + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


class _VectorQuery:
    """A vector search running on its own thread, so it can be abandoned."""

    def __init__(self, work: Callable[[], List[MessageRecord]]) -> None:
        self.started = time.monotonic()
        self.done = threading.Event()
        self.result: List[MessageRecord] = []
        self.error: Optional[BaseException] = None
        threading.Thread(
            target=self._run, args=(work,), name="motif-memory-query", daemon=True
        ).start()

    def _run(self, work: Callable[[], List[MessageRecord]]) -> None:
        try:
            with track("vector_query"):
                self.result = work()
        except Exception as exc:
            self.error = exc
        finally:
            self.done.set()


def _old_macos_hint() -> str:
    """Extra advice when running on a macOS version older than vector search supports."""
    import platform

    version = platform.mac_ver()[0]
    try:
        too_old = bool(version) and int(version.split(".")[0]) < 14
    except ValueError:
        return ""
    if too_old:
        return (f" Vector search needs macOS 14 or newer (this is macOS {version}); "
                "its native libraries may not load on older versions.")
    return ""


class MemoryStore:
    """Write-behind front end over a :class:`MemoryBackend`.

    :meth:`commit` assigns sequence numbers and versions, queues the write and
    returns without touching the database.  :meth:`get_node` sees queued writes
    immediately.  :meth:`get_messages` and :meth:`replay` flush first.  The
    search methods never wait for the queue, so a node committed a moment ago
    may not be searchable yet.

    A failed background write is raised by the next :meth:`flush` or
    :meth:`close`.  Queued writes are lost if the process crashes, unless the store keeps a
    journal (``journal=True``): then every commit is appended to a journal file before it returns
    and a batch the database lacks is written from it when the store is opened again.

    Messages are embedded on a second background thread after they are written.
    Messages left without a vector (a crash, an embedding failure or a change
    of model) are embedded the next time the store is opened.

    Parameters
    ----------
    db_path:
        SQLite file, or ``":memory:"``.  Ignored when ``backend`` is given or
        AgentOS provides the state service.
    backend:
        A custom :class:`MemoryBackend`.  Defaults to the AgentOS state service
        if ``MOTIF_AGENTOS_STATE_DB_BACKEND`` is set, else :class:`SQLiteBackend`.
    embedder:
        A custom :class:`~motif_ai.core.embedding.Embedder`.  Defaults to the
        AgentOS embedder if ``MOTIF_AGENTOS_EMBEDDER_BACKEND`` is set, else the
        bundled ``bge-small-en-v1.5`` model.  An AgentOS service that is set but
        cannot be used raises :class:`MemoryStoreError` whatever
        ``require_vectors`` says; there is no silent fallback.
    require_vectors:
        What to do if vector search cannot start (no ``sqlite-vec`` or model,
        ``sqlite-vec`` cannot be loaded, or a backend without vector support).
        ``True`` raises :class:`MemoryStoreError`; ``False`` logs a warning and
        uses keyword search only.  After a successful start, a failed or slow
        vector search never raises: that search uses keywords only.
    vector_timeout:
        Seconds :meth:`search` waits for vector results; ``None`` for no limit.
    retry:
        :class:`RetryPolicy` for AgentOS services.  Default: no retries.
    journal:
        Keep a journal (``<db_path>.motif-journal``) so that a commit survives a crash: see
        :mod:`motif_ai.core.journal`.  Needs a database file and the SQLite backend: ``True``
        raises without them, ``"auto"`` keeps a journal only where one can be used.
    fsync:
        ``"never"`` (default): a commit survives a crash of the process, not a loss of power.
        ``"commit"``: a commit is on disk before :meth:`commit` returns (a disk flush each).
    embedding_queue_size:
        Most messages waiting to be embedded in the background (``None``: no limit).  A commit
        never waits for room: the rest are embedded once the queue has drained.
    embedding_retries:
        How often a message whose embedding failed is tried again; after that it is left until
        the store is reopened.  See :meth:`embedding_status`.
    vectors:
        ``False``: keyword search only, and no embedder is looked for or loaded (a store that
        has no vectors, and a fork of one).  Default ``True``.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        backend: Optional[MemoryBackend] = None,
        embedder: Optional[Embedder] = None,
        require_vectors: bool = True,
        vector_timeout: Optional[float] = DEFAULT_VECTOR_TIMEOUT,
        retry: Optional[RetryPolicy] = None,
        journal: Union[bool, str] = False,
        fsync: str = "never",
        embedding_queue_size: Optional[int] = DEFAULT_EMBEDDING_QUEUE_SIZE,
        embedding_retries: int = 2,
        vector_slots: Optional[int] = None,
        wait_for_slot: Optional[bool] = None,
        vectors: bool = True,
    ) -> None:
        if embedding_queue_size is not None and embedding_queue_size < 1:
            raise ValueError("embedding_queue_size must be at least 1, or None for no limit")
        if embedding_retries < 0:
            raise ValueError("embedding_retries must not be negative")
        self.embedding_queue_size = embedding_queue_size
        self.embedding_retries = embedding_retries
        self._embed_pending = 0
        self._embed_deferred = False
        self._embed_deferred_count = 0
        self._embed_failed: Set[int] = set()
        created_backend = backend is None
        if backend is None:
            from motif_ai.agentos import backend_from_env

            backend = backend_from_env(retry)  # None unless deployed in AgentOS
            if backend is None:
                backend = SQLiteBackend(db_path, synchronous="FULL" if (
                    journal and fsync == "commit") else "NORMAL")
        self.backend: MemoryBackend = backend
        self._journal: Optional[Journal] = None
        usable = created_backend and isinstance(backend, SQLiteBackend) and db_path != ":memory:"
        if journal == "auto" and not usable:
            journal = False             # AgentOS, a custom backend or memory: they keep their own
        if journal:
            if not usable:
                if created_backend:
                    self.backend.close()
                raise MemoryStoreError(
                    "A journal needs a database file on the SQLite backend (not ':memory:', "
                    "a custom backend or AgentOS, which keep their own state).")
            try:
                self._journal = Journal(db_path + ".motif-journal", fsync)
                self._replay_journal()
            except BaseException:
                if self._journal is not None:
                    self._journal.close()
                self.backend.close()
                raise
        with _vector_lock:
            floor = _vector_timeout_floor
        self.vector_timeout = vector_timeout if vector_timeout is None or floor is None \
            else max(vector_timeout, floor)
        self._warned: Dict[str, Tuple[float, int]] = {}
        self._owned_embedder: Any = None  # an AgentOS embedder channel this store opened
        try:
            if embedder is None and vectors:
                from motif_ai.agentos import embedder_from_env

                # An AgentOS embedder that cannot be used always raises, whatever
                # require_vectors says: AgentOS would otherwise believe it owns the vectors.
                embedder = embedder_from_env(retry)
                self._owned_embedder = embedder
            self._embedder = self._start_vectors(embedder, require_vectors) if vectors else None
        except BaseException:
            if self._journal is not None:
                self._journal.close()
            if created_backend:
                self.backend.close()
            if self._owned_embedder is not None:
                self._owned_embedder.close()
            raise
        self._seq = self.backend.max_seq()
        self._versions = self.backend.latest_versions()
        # latest version of each node that is not yet persisted
        self._pending: Dict[_NodeKey, StateNode] = {}
        self._lock = threading.Lock()
        self._written = threading.Condition(self._lock)
        self._submitted = 0
        self._completed = 0
        # Batches not yet in the database, oldest first: reads add them to what they find there.
        self._unwritten: Dict[int, Tuple[List[StateNode], List[MessageRecord]]] = {}
        self._error: Optional[BaseException] = None
        self._closed = False
        self._queue: "queue.Queue[Any]" = queue.Queue()
        # Who writes the queue: this store's own thread, until a daemon takes it over
        # (attach_daemon); then the daemon, and flush() and close() on the caller's thread.
        self._daemon: Any = None
        self._drain_lock = threading.Lock()      # one writer at a time, so batches stay in order
        self._drainer: Optional[int] = None      # the thread that holds it
        self._thread: Optional[threading.Thread] = threading.Thread(
            target=self._write_loop, name="motif-memory-writer", daemon=True
        )
        self._thread.start()

        self._query_cache: "OrderedDict[str, Sequence[float]]" = OrderedDict()
        self._query_cache_lock = threading.Lock()
        # Vectors of recent search questions, for any embedder (asking the same question again,
        # a retry or a recall pass, does not embed it again).  Not shared with stored text.
        self._search_vectors: "OrderedDict[str, Sequence[float]]" = OrderedDict()
        # Vector searches at once: this store's own ``vector_slots`` if given, else the
        # process-wide pool of ``configure_vector_search``, else 4 for this store alone.
        if vector_slots is not None:
            if not isinstance(vector_slots, int) or isinstance(vector_slots, bool) \
                    or vector_slots < 1:
                raise ValueError(f"vector_slots must be a positive integer, got {vector_slots!r}")
            self._query_slots = threading.BoundedSemaphore(vector_slots)
        else:
            with _vector_lock:
                shared = _shared_query_slots
            self._query_slots = shared or threading.BoundedSemaphore(_MAX_PARALLEL_QUERIES)
        with _vector_lock:
            self._wait_for_slot = _wait_for_slot_default if wait_for_slot is None \
                else bool(wait_for_slot)
        self._fallback_lock = threading.Lock()
        self._vector_fallbacks = 0
        self._search_state = threading.local()      # per calling thread: why the last search fell back
        # A search is waited for, stored messages are not: background embedding holds off while
        # a search question is being embedded, and takes that vector instead of making its own.
        self._searching = threading.Condition()
        self._searches = 0
        self._in_flight: Dict[str, threading.Event] = {}
        self._stopping = threading.Event()
        self._embed_queue: "queue.Queue[Any]" = queue.Queue()
        self._embed_idle = threading.Condition()
        self._embed_outstanding = 0
        self._embed_thread: Optional[threading.Thread] = None
        if self._embedder is not None:
            self._submit_embedding(_BACKFILL)
            self._embed_thread = threading.Thread(
                target=self._embed_loop, name="motif-memory-embedder", daemon=True
            )
            self._embed_thread.start()
        atexit.register(self.close)

    @property
    def is_empty(self) -> bool:
        """Whether nothing has ever been written to this store (a cheap, local check)."""
        return self._seq == 0

    @property
    def vectors_enabled(self) -> bool:
        """Whether this store uses vector search as well as keyword search."""
        return self._embedder is not None

    def _start_vectors(
        self, embedder: Optional[Embedder], require_vectors: bool
    ) -> Optional[Embedder]:
        try:
            if not hasattr(self.backend, "enable_vectors"):
                raise MemoryStoreError(
                    f"{type(self.backend).__name__} does not support vector search."
                )
            if embedder is None:
                embedder = default_embedder()
            self.backend.enable_vectors(
                embedder.model_id, embedder.model_version, embedder.dimension
            )
            # Warm up now, so the first turn does not pay for it.
            length = len(embedder.embed_query("warm up"))
            if length != embedder.dimension:
                raise MemoryStoreError(
                    f"Embedder returned {length} values; expected {embedder.dimension}."
                )
            return embedder
        except Exception as exc:
            cause = f"{type(exc).__name__}: {exc}"
            if require_vectors:
                raise MemoryStoreError(
                    f"Vector search could not start ({cause}). Check that 'sqlite-vec', "
                    "'fastembed' and 'motif-ai-model-bge-small' are installed and support "
                    "this platform, or pass require_vectors=False to use keyword "
                    "search only." + _old_macos_hint()
                ) from exc
            logger.warning(
                "Vector search is unavailable (%s). Using keyword search only.", cause
            )
            return None

    def vector_fallbacks(self) -> int:
        """How many searches were answered from keywords only because the vector search was
        busy, too slow or failed (MEMCHG-1)."""
        with self._fallback_lock:
            return self._vector_fallbacks

    def _count_fallback(self, reason: str = "unknown") -> None:
        with self._fallback_lock:
            self._vector_fallbacks += 1
        self._search_state.fallback = reason          # for the search running on this thread

    def last_search_fallback(self) -> Optional[str]:
        """Why the latest :meth:`search` made by the calling thread used keywords only
        (``"busy"``, ``"timeout"`` or ``"error"``), or ``None`` if it did not."""
        return getattr(self._search_state, "fallback", None)

    def _warn(self, kind: str, message: str) -> None:
        """Log a warning, at most once per interval for each kind."""
        now = time.monotonic()
        last, suppressed = self._warned.get(kind, (None, 0))
        if last is not None and now - last < _WARNING_INTERVAL:
            self._warned[kind] = (last, suppressed + 1)
            return
        self._warned[kind] = (now, 0)
        if suppressed:
            message += f" ({suppressed} similar warnings suppressed)"
        logger.warning(message)

    # ------------------------------------------------------------------
    # Background embedding
    # ------------------------------------------------------------------

    def _submit_embedding(self, job: Any) -> None:
        """Queue the messages of a written batch (or ``_BACKFILL``).  Never blocks: what does
        not fit is left in storage and picked up when the queue has drained."""
        if job is _BACKFILL:
            with self._embed_idle:
                self._embed_outstanding += 1
            self._embed_queue.put(_BACKFILL)
            return
        self._offer([m for m in job if _embeddable_text(m)])

    def _offer(self, messages: Sequence[MessageRecord]) -> None:
        with self._embed_idle:
            limit = self.embedding_queue_size
            room = len(messages) if limit is None else max(0, limit - self._embed_pending)
            taken = messages[:room]
            self._embed_pending += len(taken)
            self._embed_outstanding += len(taken)
            for message in taken:
                self._embed_queue.put((message, 0))
            left = len(messages) - len(taken)
            if left:
                self._embed_deferred = True
                self._embed_deferred_count += left
        if left:
            self._warn("queue", f"The embedding queue is full ({limit}); {left} message(s) will "
                                "be embedded later and cannot be found by meaning until then.")

    def _embed_loop(self) -> None:
        while True:
            job = self._embed_queue.get()
            if job is _STOP:
                return
            try:
                if self._stopping.is_set():
                    pass                        # what is left is embedded on reopening
                elif job is _BACKFILL:
                    self._offer([m for m in self.backend.unembedded_messages()
                                 if _embeddable_text(m) and m.seq not in self._embed_failed])
                else:
                    self._try_message(*job)
            except Exception as exc:
                self._warn("embed", f"Embedding messages failed: {exc}")
            finally:
                with self._embed_idle:
                    self._embed_outstanding -= 1
                    if job is not _BACKFILL:
                        self._embed_pending -= 1
                    refill = (self._embed_deferred and not self._embed_pending
                              and not self._stopping.is_set())
                    if refill:                  # counted before anyone can see "all done"
                        self._embed_deferred = False
                        self._embed_outstanding += 1
                        self._embed_queue.put(_BACKFILL)
                    self._embed_idle.notify_all()

    def _try_message(self, message: MessageRecord, attempt: int) -> None:
        try:
            self._embed_message(message)
        except Exception as exc:
            self._warn("embed", f"Embedding message {message.seq} failed: {exc}")
            if attempt >= self.embedding_retries:
                self._embed_failed.add(message.seq)     # tried again when the store is reopened
            elif not self._stopping.wait(_EMBED_RETRY_DELAY * (attempt + 1)):
                with self._embed_idle:                  # to the back of the queue
                    self._embed_pending += 1
                    self._embed_outstanding += 1
                    self._embed_queue.put((message, attempt + 1))

    def _embed_message(self, message: MessageRecord) -> None:
        text = _embeddable_text(message)
        if not text:
            return
        vectors = []
        for chunk in self._embedder.chunk(text):    # one at a time, so a search can get in between
            vectors.append(self._document_vector(chunk))
        self.backend.add_embeddings(message, vectors)

    def embedding_status(self) -> Dict[str, Optional[int]]:
        """How background embedding is doing: ``pending`` messages in the queue, its ``limit``
        (``None``: no limit), how many were ``deferred`` because it was full (they are embedded
        later), and how many ``failed`` after every retry."""
        with self._embed_idle:
            return {"pending": self._embed_pending, "limit": self.embedding_queue_size,
                    "deferred": self._embed_deferred_count, "failed": len(self._embed_failed)}

    def _document_vector(self, chunk: str) -> Sequence[float]:
        with self._searching:
            in_flight = self._in_flight.get(chunk)
        if in_flight is not None:
            in_flight.wait(30)
        with self._query_cache_lock:
            cached = self._query_cache.get(chunk)       # filled only by symmetric embedders
        if cached is not None:
            return cached
        with self._searching:
            self._searching.wait_for(lambda: not self._searches, 1.0)
        return self._embedder.embed_documents([chunk])[0]

    def wait_for_embeddings(self, timeout: Optional[float] = None) -> None:
        """Block until messages committed before this call have been embedded."""
        self.flush(timeout)
        with self._embed_idle:
            if not self._embed_idle.wait_for(lambda: self._embed_outstanding == 0, timeout):
                raise MemoryStoreError(f"Embedding did not finish within {timeout}s.")

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def commit(
        self,
        nodes: Sequence[StateNode] = (),
        messages: Sequence[MessageRecord] = (),
    ) -> None:
        """Queue nodes and messages to be written in one transaction.

        Messages are sequenced before nodes.  On return, each passed object has
        its ``seq`` set, and each node its ``version`` and entry
        ``updated_seq`` values.  Committing a node whose ``node_id`` already
        exists appends a new version; earlier versions are never modified.

        Raises :class:`~motif_ai.core.exceptions.MemoryStoreError` if the store
        is closed or a value is not JSON-serialisable; nothing is queued then.
        """
        # Validate before assigning anything, so a bad value leaves no trace.
        for node in nodes:
            try:
                node.to_json()
            except (TypeError, ValueError) as exc:
                raise MemoryStoreError(
                    f"Node {node.node_id!r} holds a value that is not JSON-serialisable: {exc}"
                ) from exc

        with self._lock:
            if self._closed:
                raise MemoryStoreError("MemoryStore is closed.")
            for message in messages:
                self._seq += 1
                message.seq = self._seq
            for node in nodes:
                self._seq += 1
                node.seq = self._seq
                key = (node.workflow_id, node.node_id)
                node.version = self._versions.get(key, 0) + 1
                self._versions[key] = node.version
                for entry in node._entries():
                    entry.setdefault("updated_seq", node.seq)
                    entry.setdefault("updated_turn", node.turn_end)  # for decay, counted in turns

            # Snapshot, so later changes by the caller do not leak into the write.
            node_copies = [node.copy() for node in nodes]
            message_copies = [MessageRecord(**asdict(m)) for m in messages]
            if self._journal is not None:
                # Before anything is queued: a commit that returns is in the journal.
                self._journal.append({
                    "nodes": [asdict(n) for n in node_copies],
                    "messages": [asdict(m) for m in message_copies],
                })
            for snapshot in node_copies:
                self._pending[(snapshot.workflow_id, snapshot.node_id)] = snapshot
            self._submitted += 1
            self._unwritten[id(node_copies)] = (node_copies, message_copies)
            self._queue.put((node_copies, message_copies))
            daemon = self._daemon
        if daemon is not None:
            daemon.wake()                    # after the put, so the daemon cannot miss it

    def _write_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            self._apply(item)

    def _apply(self, item: Any) -> None:
        """Write one queued batch.  A failure is kept for the next flush() or close()."""
        nodes, messages = item
        error: Optional[BaseException] = None
        try:
            self.backend.write(nodes, messages)
            if messages and self._embedder is not None:
                self._submit_embedding(messages)
        except Exception as exc:
            error = exc
        with self._lock:
            if error is None:
                self._unwritten.pop(id(nodes), None)
                for node in nodes:
                    key = (node.workflow_id, node.node_id)
                    if self._pending.get(key) is node:
                        del self._pending[key]
            elif self._error is None:
                # Failed nodes stay in _pending, so reads still see them.
                self._error = error
            self._completed += 1
            self._written.notify_all()
            self._trim_journal()

    def drain(self, max_batches: Optional[int] = None) -> int:
        """Write queued batches on the calling thread, oldest first; returns how many are left.

        Used by the maintenance daemon, and by :meth:`flush` and :meth:`close` once the daemon
        has taken over from the store's own writer thread.  Only one thread writes at a time.
        """
        if self._thread is not None:
            return self._queue.qsize()       # the store's own thread does this
        done = 0
        with self._drain_lock:
            self._drainer = threading.get_ident()
            try:
                while max_batches is None or done < max_batches:
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is not _STOP:
                        self._apply(item)
                    done += 1
            finally:
                self._drainer = None
        return self._queue.qsize()

    def used_by_this_thread(self) -> bool:
        """Whether the calling thread is one that works for the stores in the background, or is
        writing this one: such a thread must not wait in :meth:`close`."""
        current = threading.current_thread()
        return (self._drainer == current.ident or current.name == "motif-maintenance"
                or current is self._thread or current is self._embed_thread)

    def attach_daemon(self, daemon: Any) -> None:
        """Let the maintenance daemon write the queue, in place of this store's own thread.

        Everything already queued is written first.  The daemon is woken by every commit.
        A store whose backend keeps its own state (AgentOS) is left as it is.
        """
        if getattr(self.backend, "owns_maintenance", False):
            return
        with self._lock:
            if self._closed or self._daemon is not None:
                return
        thread = self._thread
        if thread is not None:
            self._queue.put(_STOP)
            thread.join()                    # everything queued before the stop is written
        with self._lock:
            if self._closed:
                return
            self._thread = None
            self._daemon = daemon
        daemon.register_store(self)

    def flush(self, timeout: Optional[float] = None) -> None:
        """Block until everything committed before this call has been written."""
        if self._thread is None:
            self.drain()                     # no writer thread: do the writing here
        self._wait_written(timeout)

    @property
    def durable(self) -> bool:
        """Whether a commit that has returned survives a crash of the process."""
        return self._journal is not None

    def resume_info(self, workflow_id: str, agent_id: str, raw_turns: int,
                    conversation_id: Optional[str] = None) -> Optional[dict]:
        """The newest conversation of an agent (or the one named by ``conversation_id``), as
        stored (see :meth:`SQLiteBackend.resume_info`); ``None`` if it has none or the backend
        cannot say (AgentOS keeps its own state)."""
        info = getattr(self.backend, "resume_info", None)
        if info is None:
            return None
        self.flush()
        if conversation_id is None:
            return info(workflow_id, agent_id, raw_turns)
        return info(workflow_id, agent_id, raw_turns, conversation_id)

    def drop_fork(self, branch_id: str) -> None:
        """Delete a fork of this store made by :meth:`fork` (one that is gone is not an error).
        Close the fork first.  A state service deletes its own."""
        from motif_ai.core.datadir import check_branch_id, fork_db_path

        check_branch_id(branch_id)
        if isinstance(self.backend, SQLiteBackend):
            if self.backend.db_path == ":memory:":
                return                              # a fork in memory is gone when it is closed
            base = fork_db_path(self.backend.db_path, branch_id)
            for path in (base, base + "-wal", base + "-shm", base + ".motif-journal"):
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
            return
        drop = getattr(self.backend, "drop_fork", None)
        if drop is None:
            raise ForkUnavailableError(f"{type(self.backend).__name__} has no forks to drop.")
        drop(branch_id)

    @property
    def current_seq(self) -> int:
        """The sequence number of the newest write accepted so far (what a fork cut is)."""
        return self._seq

    def fork(self, up_to_seq: int, branch_id: str,
             workflow_ids: Optional[Sequence[str]] = None,
             also_turns: Optional[Sequence[Tuple[str, str, str, int]]] = None) -> "MemoryStore":
        """A new, independent store holding what this one held when its sequence number was
        ``up_to_seq`` (MEMCHG-5).

        For a replay that runs against memory it may write to without touching this one.  This
        store is only read: nothing in it changes, and nothing the fork receives reaches it.  A
        file store forks to ``<name>~fork~<branch_id>.db`` next to it (never over an existing
        file); a store in memory forks to one in memory.  ``workflow_ids`` limits the copy
        (default: every workflow in the store).  The returned store is open, with the same
        embedder, and the caller closes it.

        What is copied is documented on :meth:`SQLiteBackend.copy_as_of`.  Backends that cannot
        do it (a state service without ``ForkConversation``) raise
        :class:`~motif_ai.core.exceptions.ForkUnavailableError`.

        ``also_turns``: whole turns written after the cut to put in the fork as well (see
        :meth:`SQLiteBackend.copy_as_of`); only the SQLite backend does that.
        """
        from motif_ai.core.datadir import check_branch_id, fork_db_path

        check_branch_id(branch_id)
        if also_turns and not isinstance(self.backend, SQLiteBackend):
            raise ForkUnavailableError(
                f"{type(self.backend).__name__} cannot put turns written after the cut into a fork.")
        if not isinstance(up_to_seq, int) or isinstance(up_to_seq, bool) or up_to_seq < 0:
            raise ValueError("up_to_seq must be an integer of 0 or more")
        remote = getattr(self.backend, "fork", None)
        if not isinstance(self.backend, SQLiteBackend) and remote is None:
            raise ForkUnavailableError(
                f"{type(self.backend).__name__} cannot fork: only the SQLite backend can, and a "
                "state service when it offers forks.")
        if self._closed:
            raise MemoryStoreError("The memory store is closed.")
        self.flush()
        if up_to_seq > self._seq:
            raise ValueError(f"up_to_seq {up_to_seq} is beyond the newest write ({self._seq})")
        kept = dict(embedder=self._embedder, vectors=self._embedder is not None,
                    require_vectors=False, vector_timeout=self.vector_timeout)
        if not isinstance(self.backend, SQLiteBackend):
            return MemoryStore(backend=remote(up_to_seq, branch_id, workflow_ids), **kept)
        source = self.backend
        extra = {"also_turns": also_turns} if also_turns else {}
        if source.db_path == ":memory:":
            fork_backend = SQLiteBackend(":memory:")
            try:
                with fork_backend._write_lock, fork_backend._writer:
                    source.copy_as_of(fork_backend._writer, up_to_seq, workflow_ids, **extra)
                return MemoryStore(backend=fork_backend, **kept)
            except BaseException:
                fork_backend.close()
                raise
        dest = fork_db_path(source.db_path, branch_id)
        if os.path.exists(dest) or os.path.exists(dest + ".motif-journal"):
            raise ForkUnavailableError(f"The fork {dest!r} already exists; use another branch id.")
        tmp = f"{dest}.{os.getpid()}.tmp"
        try:
            conn = SQLiteBackend._connect(tmp)
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                with conn:
                    conn.execute(_SCHEMA)
                with conn:
                    source.copy_as_of(conn, up_to_seq, workflow_ids, **extra)
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                conn.close()
            fd = os.open(tmp, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            os.chmod(tmp, 0o600)
            os.replace(tmp, dest)
        except BaseException:
            for leftover in (tmp, tmp + "-wal", tmp + "-shm"):
                try:
                    os.unlink(leftover)
                except OSError:
                    pass
            raise
        return MemoryStore(dest, journal="auto", **kept)

    def tagged_reply(self, workflow_id: str, agent_id: str, tag: str) -> Optional[str]:
        """The stored reply of the turn with this episode tag, if it was answered."""
        lookup = getattr(self.backend, "tagged_reply", None)
        if lookup is None:
            return None
        self.flush()
        return lookup(workflow_id, agent_id, tag)

    def _replay_journal(self) -> None:
        """Write the batches of the journal that the database does not hold, then empty it."""
        assert self._journal is not None
        applied = self.backend.max_seq()
        replayed = 0
        for record in self._journal.read():
            nodes = [StateNode(**d) for d in record.get("nodes", [])]
            messages = [MessageRecord(**d) for d in record.get("messages", [])]
            top = max([n.seq for n in nodes] + [m.seq for m in messages], default=0)
            if top <= applied:
                continue                    # the database already has this batch
            self.backend.write(nodes, messages)
            applied = top
            replayed += 1
        if replayed:
            logger.warning("Memory: wrote %d batch(es) from the journal after an unclean stop.",
                           replayed)
        self._journal.reset()

    def _trim_journal(self) -> None:
        """Empty the journal once the database holds everything in it (writer idle).
        The caller holds ``self._lock``, so no commit is half way in."""
        journal = self._journal      # called with self._lock held
        if journal is not None and self._completed == self._submitted \
                and self._error is None and journal.size() > _JOURNAL_TRIM_BYTES:
            journal.reset()

    def _wait_written(self, timeout: Optional[float]) -> None:
        with self._lock:
            target = self._submitted
            if not self._written.wait_for(lambda: self._completed >= target, timeout):
                raise MemoryStoreError(f"Memory flush timed out after {timeout}s.")
            error, self._error = self._error, None
        if error is not None:
            raise MemoryStoreError(f"Background memory write failed: {error}") from error

    def close(self) -> None:
        """Flush pending writes, stop the writer thread and close the backend."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            daemon, self._daemon = self._daemon, None
            thread = self._thread
            if thread is not None:
                self._queue.put(_STOP)
        if thread is not None:
            thread.join()
        else:
            self.drain()                     # the daemon's share, if it has not got to it
        if daemon is not None:
            daemon.unregister_store(self)
        if self._embed_thread is not None:
            # Stop after the current message; the rest is embedded on reopening.
            self._stopping.set()
            self._embed_queue.put(_STOP)
            self._embed_thread.join(timeout=10)
        atexit.unregister(self.close)
        if self._journal is not None:
            if self._error is None:
                self._journal.reset()       # the database holds everything
            self._journal.close()
        self.backend.close()
        if self._owned_embedder is not None:
            self._owned_embedder.close()
        error, self._error = self._error, None
        if error is not None:
            raise MemoryStoreError(f"Background memory write failed: {error}") from error

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def get_node(self, workflow_id: str, node_id: str) -> Optional[StateNode]:
        """Return the latest version of a node, including unwritten ones."""
        with self._lock:
            pending = self._pending.get((workflow_id, node_id))
            if pending is not None:
                return pending.copy()
        return self.backend.get_node(workflow_id, node_id)

    def get_messages(
        self,
        workflow_id: str,
        agent_id: str,
        conversation_id: Optional[str] = None,
        turn_start: Optional[int] = None,
        turn_end: Optional[int] = None,
    ) -> List[MessageRecord]:
        """Raw messages in write order, optionally limited to a turn range.  Includes what is
        committed but not yet written, without waiting for the write."""
        with self._lock:        # before reading: a batch written meanwhile is then in both
            queued = [
                MessageRecord(**asdict(m))
                for _, messages in self._unwritten.values() for m in messages
                if m.workflow_id == workflow_id and m.agent_id == agent_id
                and (conversation_id is None or m.conversation_id == conversation_id)
                and (turn_start is None or m.turn >= turn_start)
                and (turn_end is None or m.turn <= turn_end)
            ]
        found = list(self.backend.get_messages(
            workflow_id, agent_id, conversation_id, turn_start, turn_end
        ))
        written = {m.seq for m in found}
        found.extend(m for m in queued if m.seq not in written)
        return sorted(found, key=lambda m: m.seq)

    def messages_for_node(self, node: StateNode) -> List[MessageRecord]:
        """The raw messages a node links to."""
        return self.get_messages(
            node.workflow_id, node.agent_id, node.conversation_id,
            node.turn_start, node.turn_end,
        )

    def search_nodes(
        self, workflow_id: str, agent_id: str, query: str, limit: int = 3
    ) -> List[StateNode]:
        """Full-text search over node topics and summaries (does not flush)."""
        found = self.backend.search_nodes(workflow_id, agent_id, query, limit)
        with self._lock:
            # A queued newer version overrides what the database still holds.
            current = [self._pending.get((workflow_id, n.node_id), n) for n in found]
            return [n.copy() for n in current if n.status != "merged"]

    def search_messages(
        self, workflow_id: str, agent_id: str, query: str, limit: int = 3
    ) -> List[MessageRecord]:
        """Full-text search over raw message content (does not flush)."""
        return self.backend.search_messages(workflow_id, agent_id, query, limit)

    def node_history(
        self, workflow_id: str, agent_id: Optional[str] = None
    ) -> List[StateNode]:
        """Every node version in the order it was committed."""
        self.flush()
        return self.backend.node_rows(workflow_id, agent_id)

    def replay(
        self,
        workflow_id: str,
        agent_id: Optional[str] = None,
        up_to_seq: Optional[int] = None,
    ) -> Dict[str, StateNode]:
        """Rebuild the graph from stored node rows.

        Returns ``node_id -> node`` as it stood after ``up_to_seq`` (or now).
        Only the relevant version of each node is read; no parsing or
        summarisation is re-run.
        """
        self.flush()
        nodes = self.backend.latest_nodes(workflow_id, agent_id, up_to_seq)
        return {node.node_id: node for node in nodes}

    def current_state(
        self, workflow_id: str, agent_id: str, up_to_seq: Optional[int] = None
    ) -> Dict[str, Any]:
        """The latest state variables and beliefs of an agent, without loading
        its graph.  The latest write to each key wins.  Includes what is committed but not yet
        written, without waiting for the write."""
        with self._lock:
            rows = [
                row for nodes, _ in self._unwritten.values() for node in nodes
                if node.workflow_id == workflow_id and node.agent_id == agent_id
                and (up_to_seq is None or node.seq <= up_to_seq)
                for row in SQLiteBackend._new_entry_rows(node)
            ]
        state = self.backend.current_state(workflow_id, agent_id, up_to_seq)
        for seq, _, _, _, kind, subject, key, value, confidence, decay, pinned in rows:
            _put_entry(state, kind, subject, key, json.loads(value), confidence, decay,
                       pinned, seq)
        return state

    # ------------------------------------------------------------------
    # Hybrid search
    # ------------------------------------------------------------------

    def search(
        self,
        workflow_id: str,
        agent_id: str,
        query: str,
        limit: int = 3,
        min_similarity: Optional[float] = None,
        also_agents: Sequence[str] = (),
    ) -> List[SearchHit]:
        """The nodes most relevant to ``query``, from keyword and vector search.

        Keyword search covers node text and raw messages; vector search covers
        embedded messages.  A matching message counts for the node that links
        to its turn, following ``merged_into``.  The two channels are combined
        by reciprocal rank fusion.

        ``min_similarity`` drops vector matches whose cosine similarity is lower, so
        that weak matches do not fill the results (``None`` keeps every match).  The
        right value depends on the embedding model.  Keyword matches are not affected.

        ``also_agents`` searches the nodes and messages of other agents of the workflow too (a
        shared graph); each hit's ``node.agent_id`` says whose it is.  The backend is asked once
        per agent, so its protocol does not change.

        Does not flush, so very recent writes may be missing.  If vector search
        fails or exceeds ``vector_timeout``, only keyword results are used.
        """
        query = query.strip()
        if not query or limit <= 0:
            return []
        agents = [agent_id] + [a for a in dict.fromkeys(also_agents) if a != agent_id]
        candidates = max(limit * 4, 10)
        self._search_state.fallback = None
        vector_query = self._start_vector_query(workflow_id, agents, query, candidates)

        resolved: Dict[str, Optional[StateNode]] = {}

        def current_id(node_id: Optional[str]) -> Optional[str]:
            """Follow ``merged_into`` to the node that now holds the content."""
            if node_id is None:
                return None
            if node_id not in resolved:
                node, seen = self.get_node(workflow_id, node_id), set()
                while node is not None and node.status == "merged":
                    seen.add(node.node_id)
                    if node.merged_into is None or node.merged_into in seen:
                        node = None
                    else:
                        node = self.get_node(workflow_id, node.merged_into)
                resolved[node_id] = node
                if node is not None:
                    resolved[node.node_id] = node
            node = resolved[node_id]
            return None if node is None else node.node_id

        best_similarity: Dict[str, float] = {}
        matched: Dict[str, List[MessageRecord]] = {}

        turn_nodes: Dict[Tuple[str, str, int], Optional[str]] = {}
        batch = getattr(self.backend, "node_ids_for_turns", None)

        def node_for(m: MessageRecord) -> Optional[str]:
            key = (m.agent_id, m.conversation_id, m.turn)
            if key not in turn_nodes:       # asked once per turn, however many messages hit it
                turn_nodes[key] = self.backend.node_id_for_turn(workflow_id, *key)
            return turn_nodes[key]

        def ids_for_messages(messages: Sequence[MessageRecord]) -> List[str]:
            found = []
            if batch is not None:
                wanted = [(m.agent_id, m.conversation_id, m.turn) for m in messages
                          if (m.agent_id, m.conversation_id, m.turn) not in turn_nodes]
                if wanted:
                    turn_nodes.update(batch(workflow_id, wanted))
            for m in messages:
                node_id = current_id(node_for(m))
                if node_id is None:
                    continue
                found.append(node_id)
                bucket = matched.setdefault(node_id, [])
                if len(bucket) < 5 and all(m.seq != other.seq for other in bucket):
                    bucket.append(m)
                if m.similarity is not None:
                    best_similarity[node_id] = max(best_similarity.get(node_id, -1.0),
                                                   m.similarity)
            return found

        rankings: List[List[str]] = []
        for name in agents:
            node_ids = [
                current_id(n.node_id)
                for n in self.backend.search_nodes(workflow_id, name, query, candidates)
            ]
            rankings.append([i for i in node_ids if i is not None])
            rankings.append(ids_for_messages(
                self.backend.search_messages(workflow_id, name, query, candidates)))
        keyword = [node_id for node_id, _ in _rank_fusion(rankings)]
        vector_messages = self._finish_vector_query(vector_query)
        if min_similarity is not None:
            vector_messages = [
                m for m in vector_messages
                if m.similarity is None or m.similarity >= min_similarity
            ]
        vector = ids_for_messages(vector_messages)

        channels = {"keyword": set(keyword), "vector": set(vector)}
        hits = [
            SearchHit(
                node=resolved[node_id].copy(),
                score=score,
                sources=tuple(name for name, ids in channels.items() if node_id in ids),
                similarity=best_similarity.get(node_id),
                messages=list(matched.get(node_id, [])),
            )
            for node_id, score in _rank_fusion([keyword, vector])
        ]
        hits.sort(key=lambda hit: (-hit.score, -hit.node.seq))
        return hits[:limit]

    def _start_vector_query(
        self, workflow_id: str, agents: Sequence[str], query: str, limit: int
    ) -> Optional[_VectorQuery]:
        if self._embedder is None:
            return None
        waits = self._wait_for_slot
        asked = time.monotonic()
        if not waits and not self._query_slots.acquire(blocking=False):
            self._count_fallback("busy")
            self._warn("busy", "Vector search is busy; using keyword search only.")
            return None

        # A model reads only so much text.  A long input is searched by its last piece (where
        # the question usually is), which is also one of the pieces stored for the message.
        try:
            pieces = self._embedder.chunk(query)
        except Exception:
            pieces = []
        piece = pieces[-1] if pieces else query
        embedded = threading.Event()
        with self._searching:                   # here, so background work sees it at once
            self._searches += 1
            if self._embedder.symmetric:
                self._in_flight[piece] = embedded

        def unregister() -> None:
            embedded.set()
            with self._searching:
                self._searches -= 1
                if self._in_flight.get(piece) is embedded:
                    del self._in_flight[piece]
                self._searching.notify_all()

        def question_vector() -> Sequence[float]:
            try:
                with self._query_cache_lock:
                    vector = self._search_vectors.get(piece)
                    if vector is not None:
                        self._search_vectors.move_to_end(piece)
                if vector is None:
                    vector = self._embedder.embed_query(piece)
                    with self._query_cache_lock:
                        self._search_vectors[piece] = vector
                        while len(self._search_vectors) > _QUERY_CACHE_SIZE:
                            self._search_vectors.popitem(last=False)
                if self._embedder.symmetric:
                    # Reused when this text is stored as a message.
                    with self._query_cache_lock:
                        self._query_cache[piece] = vector
                        while len(self._query_cache) > _QUERY_CACHE_SIZE:
                            self._query_cache.popitem(last=False)
                return vector
            finally:
                unregister()

        def work() -> List[MessageRecord]:
            if waits:           # queue for a slot, but never past this search's own deadline
                left = None if self.vector_timeout is None \
                    else max(0.0, asked + self.vector_timeout - time.monotonic())
                if not self._query_slots.acquire(timeout=left):
                    unregister()
                    raise _SlotTimeout()
            try:
                vector = question_vector()
                found: List[MessageRecord] = []
                for name in agents:
                    found.extend(self.backend.vector_search(workflow_id, name, vector, limit))
                if len(agents) > 1:             # one ranking over every agent, nearest first
                    found.sort(key=lambda m: -(m.similarity if m.similarity is not None else 0.0))
                    found = found[:limit]
                return found
            finally:
                self._query_slots.release()

        return _VectorQuery(work)

    def _finish_vector_query(self, query: Optional[_VectorQuery]) -> List[MessageRecord]:
        if query is None:
            return []
        remaining = None
        if self.vector_timeout is not None:
            remaining = max(0.0, query.started + self.vector_timeout - time.monotonic())
        if not query.done.wait(remaining):
            self._count_fallback("timeout")
            self._warn(
                "timeout",
                f"Vector search exceeded {self.vector_timeout}s; using keyword search only.",
            )
            return []
        if isinstance(query.error, _SlotTimeout):
            self._count_fallback("busy")
            self._warn("busy", f"Vector search waited {self.vector_timeout}s for a free slot; "
                               "using keyword search only.")
            return []
        if query.error is not None:
            self._count_fallback("error")
            self._warn(
                "query",
                f"Vector search failed ({query.error}); using keyword search only.",
            )
            return []
        return query.result
