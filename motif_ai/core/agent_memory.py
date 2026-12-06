"""Agent memory in the turn: what a :class:`~motif_ai.core.workflow.Workflow` does with it.

Each :class:`~motif_ai.core.nodes.AgentNode` gets an :class:`AgentMemory`.  Before an
LLM call it builds a small context (the memory section, the last few raw turns and
the user's input) instead of replaying the whole conversation.  After the call it
reads the state block the model wrote, stores a node and the raw messages, and
returns the reply without the block.

Memory managed here is **ephemeral**: it lives in an in-memory store and exists only
while the application runs.  Keeping state beyond that is AgentOS's job (see
``motif_ai.agentos``).  Memory failures never fail a turn, except a store that cannot
start at all, which is a configuration error.

See ``docs/design/agent-memory.md``.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from motif_ai.core.llm import Message
from motif_ai.core.memory import (
    DEFAULT_VECTOR_TIMEOUT,
    MemoryStore,
    MessageRecord,
    RetryPolicy,
    StateNode,
    strip_control_blocks,
)
from motif_ai.core.state_protocol import (
    ParsedReply,
    StateProtocolConfig,
    add_state_instruction,
    node_from_reply,
    parse_reply,
    state_reminder,
)

logger = logging.getLogger(__name__)

_LINE_CHARS = 600      # one rendered node
_EXCERPT_CHARS = 160   # what the user said, shown for a retrieved node
_PINNED_CHARS = 1500   # pinned values are shown whole, up to this length


@dataclass(frozen=True)
class MemoryConfig:
    """Memory settings of a workflow.  ``Workflow(..., memory=None)`` turns memory off.

    token_budget:
        Largest memory section, in tokens (estimated as characters / 4).  Pinned
        variables are always included, even over the budget (a warning is logged).
    hot_node_cap:
        Older nodes kept in memory next to the newest one.
    raw_turns:
        Most recent user/assistant exchanges sent verbatim.
    pre_retrieval, retrieval_limit:
        Search older nodes for the user's input and add the relevant ones.
    min_similarity:
        Vector matches below this cosine similarity are not added.  The default, 0.40,
        favours recall over tokens: on the benchmark it found every relevant note, and
        most unrelated notes pass too, so up to ``retrieval_limit`` notes (about 150
        tokens) are usually added.  Raise it (0.55 drops most unrelated notes but
        missed 1 of 6 facts) to save tokens.  Tuned for the bundled model; another
        embedder, such as one from AgentOS, may need another value.  ``None`` keeps
        every match.
    protocol:
        Limits and decay defaults of the state block.
    require_vectors, vector_timeout:
        As for :class:`~motif_ai.core.memory.MemoryStore`.
    early_return:
        With a model that streams, return the reply as soon as the state block starts
        and finish reading the block in the background.  The turn's node exists at once
        (provisional) and is completed when the block has arrived; the agent's next call
        waits for that, up to ``block_wait_timeout`` seconds.  Models that do not
        stream, and calls that use tools, wait for the whole reply.
    block_wait_timeout:
        Seconds a call waits for the previous state block (also ``get_history`` and
        ``remember``); after that it carries on with the provisional node.
    retry:
        Retries of AgentOS calls.  Default: none.
    store:
        Share an existing store instead of creating one.  The workflow does not close it.
    """

    token_budget: int = 1500
    hot_node_cap: int = 3
    raw_turns: int = 2
    pre_retrieval: bool = True
    retrieval_limit: int = 3
    early_return: bool = True
    block_wait_timeout: float = 15.0
    min_similarity: Optional[float] = 0.40
    protocol: StateProtocolConfig = field(default_factory=StateProtocolConfig)
    require_vectors: bool = True
    vector_timeout: Optional[float] = DEFAULT_VECTOR_TIMEOUT
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    store: Optional[MemoryStore] = None

    def __post_init__(self) -> None:
        if self.token_budget < 0 or self.hot_node_cap < 0 or self.raw_turns < 0:
            raise ValueError("token_budget, hot_node_cap and raw_turns must not be negative")
        if self.retrieval_limit < 0:
            raise ValueError("retrieval_limit must not be negative")


DEFAULT_MEMORY = MemoryConfig()


def estimate_tokens(text: str) -> int:
    return (len(text) + 3) // 4


def _show(value: Any, limit: int = 120) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _node_line(node: StateNode, pinned_keys) -> str:
    """One line for a node: topic, summary, and the state and beliefs it holds."""
    head = f"[{node.topic}] " if node.topic else ""
    line = f"- {head}{node.summary or '(no summary)'}"
    bits = [
        f"{key}={_show(entry['value'])}"
        for key, entry in node.state_variables.items()
        if entry.get("value") is not None and key not in pinned_keys
    ]
    for key, entry in node.beliefs.get("level1", {}).items():
        if entry.get("value") is not None:
            confidence = entry.get("confidence", 1.0)
            bits.append(f"believes {key}={_show(entry['value'])}"
                        + (f" ({confidence:.1f})" if confidence < 1.0 else ""))
    for agent, entries in node.beliefs.get("level2", {}).items():
        for key, entry in entries.items():
            if entry.get("value") is not None:
                bits.append(f"{agent} believes {key}={_show(entry['value'])}")
    if bits:
        line += " | " + "; ".join(bits)
    return line if len(line) <= _LINE_CHARS else line[: _LINE_CHARS - 1] + "…"


@dataclass
class PreparedTurn:
    """Everything the workflow needs to make one LLM call."""

    turn: int
    conversation_id: str
    user_input: str
    system_prompt: str
    context: List[Message]
    shown_ids: Set[str] = field(default_factory=set)   # nodes already in the prompt
    recalls: List[str] = field(default_factory=list)   # recall queries made during this turn


@dataclass
class PendingTurn:
    """A turn that has been returned to the caller but whose state block is still arriving."""

    prepared: PreparedTurn
    node: StateNode                 # the provisional node
    parent: Optional[StateNode]
    known: Dict[str, Dict[str, Any]]
    current: bool                   # still the agent's current conversation
    call_id: Optional[str]
    started: float
    done: threading.Event = field(default_factory=threading.Event)
    usable: bool = False


class AgentMemory:
    """Memory of one agent: its newest node, its hot nodes and its recent turns."""

    def __init__(
        self,
        workflow_id: str,
        agent_id: str,
        get_store: Callable[[], MemoryStore],
        config: MemoryConfig,
    ) -> None:
        self.workflow_id = workflow_id
        self.agent_id = agent_id
        self._get_store = get_store
        self.config = config
        self._lock = threading.Lock()
        self._warned_budget = False
        self._warned_commit = False
        self._store_had_data: Optional[bool] = None
        self._pending: List[PendingTurn] = []
        self._reset()

    def _reset(self) -> None:
        self.conversation_id = uuid.uuid4().hex
        self.turn = 0
        self.nodes_created = 0
        self.messages_recorded = 0
        self.head: Optional[StateNode] = None
        self.hot: List[StateNode] = []           # oldest first, newest last
        self.variables: Dict[str, Dict[str, Any]] = {}
        self.recent: Deque[Tuple[Message, Message]] = deque(maxlen=self.config.raw_turns)

    def new_conversation(self) -> None:
        """Start over.  Stored nodes and messages stay; they are no longer hot."""
        with self._lock:
            self._reset()

    # ------------------------------------------------------------------
    # Before the call
    # ------------------------------------------------------------------

    def prepare(self, user_input: str, base_prompt: str) -> PreparedTurn:
        store = self._get_store()  # raises if the store cannot start: a configuration error
        self.wait_pending()        # the previous reply's state block, if it is still arriving
        with self._lock:
            turn = self.turn
            self.turn += 1
            conversation_id = self.conversation_id
            hot = list(self.hot)
            variables = {k: dict(v) for k, v in self.variables.items()}
            recent = list(self.recent)
            head = self.head
            first = self._store_had_data is None
            if first:
                self._store_had_data = not store.is_empty
            search_worthwhile = self._store_had_data or self.nodes_created > len(hot)
        shown = {node.node_id for node in hot}
        retrieved: List[str] = []
        if self.config.pre_retrieval and search_worthwhile and not store.is_empty:
            retrieved, found = self._retrieve(store, user_input, shown)
            shown |= found
        memory_text = self._render(hot, variables, retrieved, head)
        prompt = f"{base_prompt}\n\n{memory_text}" if memory_text and base_prompt else (
            memory_text or base_prompt)
        prompt = add_state_instruction(prompt, self.config.protocol)

        context: List[Message] = []
        for user, assistant in recent:
            context.extend((user, assistant))
        reminder = state_reminder(self.config.protocol)
        if reminder and self.config.protocol.reminder_as == "user":
            context.append(Message(role="user", content=f"{user_input}\n\n{reminder}"))
        else:
            context.append(Message(role="user", content=user_input))
            if reminder:
                context.append(Message(role="system", content=reminder))
        return PreparedTurn(turn, conversation_id, user_input, prompt, context, shown)

    def _retrieve(
        self, store: MemoryStore, query: str, exclude: Set[str]
    ) -> Tuple[List[str], Set[str]]:
        """Lines for older nodes relevant to ``query``, and their ids.  Never raises."""
        if self.config.retrieval_limit == 0:
            return [], set()
        try:
            hits = store.search(
                self.workflow_id, self.agent_id, query,
                limit=self.config.retrieval_limit + len(exclude),
                min_similarity=self.config.min_similarity)
            lines: List[str] = []
            ids: Set[str] = set()
            for hit in hits:
                node = hit.node
                if node.node_id in exclude or len(lines) >= self.config.retrieval_limit:
                    continue
                line = _node_line(node, ())
                # The user's own words are what the search matched on, and the model's
                # summary may have left a detail out.
                said = [
                    m.content for m in store.backend.get_messages(
                        self.workflow_id, self.agent_id, node.conversation_id,
                        node.turn_start, node.turn_end)
                    if m.role == "user" and m.content
                ]
                if said:
                    line += f' | the user said: "{_show(said[0], _EXCERPT_CHARS)}"'
                lines.append(line)
                ids.add(node.node_id)
            return lines, ids
        except Exception as exc:  # memory must never fail a turn
            logger.warning("Memory search failed; continuing without it (%s)", exc)
            return [], set()

    def recall_turn(self, prepared: PreparedTurn, query: str) -> PreparedTurn:
        """The call to make after the model asked for more notes (the recall failsafe).

        Searches for ``query``, adds what is new to the prompt and tells the model to
        answer now.  If nothing new is found it says so, and still asks for an answer.
        This is the one retry: the new prompt tells the model not to ask again.
        """
        query = (query or "").strip()[:200]
        lines: List[str] = []
        ids: Set[str] = set()
        if query:
            lines, ids = self._retrieve(self._get_store(), query, prepared.shown_ids)
        if lines:
            note = ("Notes you asked for (from earlier in this conversation):\n" + "\n".join(lines)
                    + "\nAnswer the user now. Do not ask for notes again.")
        else:
            note = ("No further notes were found. Answer the user now with what you have; "
                    "do not ask for notes again.")
        return replace(prepared, system_prompt=f"{prepared.system_prompt}\n\n{note}",
                       shown_ids=prepared.shown_ids | ids, recalls=prepared.recalls + [query])

    def _render(
        self,
        hot: List[StateNode],
        variables: Dict[str, Dict[str, Any]],
        retrieved: List[str],
        head: Optional[StateNode],
    ) -> str:
        """The memory section, within the token budget.

        Order of priority: pinned variables (always), the current goal, the newest
        hot nodes, then retrieved older nodes.
        """
        budget = self.config.token_budget
        pinned = {k: v for k, v in variables.items()
                  if v.get("pinned") and v.get("value") is not None}
        sections: List[str] = []
        used = 0

        if pinned:
            text = "Pinned (true until changed): " + "; ".join(
                f"{k} = {_show(v['value'], _PINNED_CHARS)}" for k, v in pinned.items())
            sections.append(text)
            used += estimate_tokens(text)
            if used > budget and not self._warned_budget:
                self._warned_budget = True
                logger.warning(
                    "Pinned variables of agent %r use about %d tokens, over the memory budget "
                    "of %d; they are kept anyway.", self.agent_id, used, budget)
        if head is not None and head.intent:
            text = f"Current goal: {_show(head.intent)}"
            if used + estimate_tokens(text) <= budget:
                sections.append(text)
                used += estimate_tokens(text)

        recent_lines: List[str] = []
        for node in reversed(hot):  # newest first
            line = _node_line(node, pinned)
            if used + estimate_tokens(line) > budget:
                break
            recent_lines.append(line)
            used += estimate_tokens(line)
        if recent_lines:
            sections.append("Recent notes:\n" + "\n".join(reversed(recent_lines)))

        kept: List[str] = []
        for line in retrieved:
            if used + estimate_tokens(line) > budget:
                break
            kept.append(line)
            used += estimate_tokens(line)
        if kept:
            sections.append("Possibly relevant earlier notes:\n" + "\n".join(kept))

        if not sections:
            return ""
        return "Memory (your notes from earlier; the user does not see them):\n" + "\n".join(sections)

    # ------------------------------------------------------------------
    # After the call
    # ------------------------------------------------------------------

    def finish(
        self,
        prepared: PreparedTurn,
        response: Message,
        call_id: Optional[str] = None,
        transcript: Optional[List[Message]] = None,
    ) -> StateNode:
        """Read the state block, store the turn and strip the block from ``response``.

        Never raises.
        """
        raw = response.content
        parsed = parse_reply(raw, self.config.protocol)
        if parsed.problems:
            logger.debug("State block of agent %r, turn %d: %s",
                         self.agent_id, prepared.turn, "; ".join(parsed.problems))
        with self._lock:
            current = prepared.conversation_id == self.conversation_id
            parent = self.head if current else None
            known = dict(self.variables) if current else {}
        node = node_from_reply(
            parsed, workflow_id=self.workflow_id, agent_id=self.agent_id,
            conversation_id=prepared.conversation_id, turn_start=prepared.turn,
            parent=parent, known_variables=known, config=self.config.protocol)

        def record(role: str, content: Optional[str], **extra: Any) -> MessageRecord:
            return MessageRecord(self.workflow_id, self.agent_id, prepared.conversation_id,
                                 prepared.turn, role, content, **extra)

        records = [record("user", prepared.user_input)]
        records.extend(record("recall", query) for query in prepared.recalls)
        for message in transcript or ():
            # The model's tool requests get their own role, so they do not show up in the
            # conversation history or get embedded.
            role = "tool_call" if message.role == "assistant" else message.role
            records.append(record(role, message.content, tool_call_id=message.tool_call_id))
        records.append(record("assistant", raw, call_id=call_id))
        self._commit([node], records)

        if isinstance(raw, str):
            response.content = parsed.text
        with self._lock:
            if current:
                self._adopt(node)
                self.recent.append((Message(role="user", content=prepared.user_input),
                                    Message(role="assistant", content=parsed.text)))
                self.messages_recorded += 2
        return node

    # ------------------------------------------------------------------
    # Early return: the reply is handed over before the state block has arrived
    # ------------------------------------------------------------------

    def begin_early(
        self, prepared: PreparedTurn, visible_text: str, call_id: Optional[str] = None
    ) -> PendingTurn:
        """Store the turn as far as it is known and make it the newest node.

        The node is provisional (an excerpt of the visible reply); :meth:`complete_early`
        replaces it with the model's own node.  Never raises.
        """
        text = visible_text.strip()
        with self._lock:
            current = prepared.conversation_id == self.conversation_id
            parent = self.head if current else None
            known = dict(self.variables) if current else {}
        node = node_from_reply(
            ParsedReply(text, None, []), workflow_id=self.workflow_id, agent_id=self.agent_id,
            conversation_id=prepared.conversation_id, turn_start=prepared.turn,
            parent=parent, known_variables=known, config=self.config.protocol)
        records = [MessageRecord(self.workflow_id, self.agent_id, prepared.conversation_id,
                                 prepared.turn, "user", prepared.user_input)]
        records.extend(
            MessageRecord(self.workflow_id, self.agent_id, prepared.conversation_id,
                          prepared.turn, "recall", query)
            for query in prepared.recalls)
        self._commit([node], records)
        pending = PendingTurn(prepared, node, parent, known, current, call_id, time.perf_counter())
        with self._lock:
            if current:
                self._adopt(node)
                self.recent.append((Message(role="user", content=prepared.user_input),
                                    Message(role="assistant", content=text)))
                self.messages_recorded += 2
            self._pending.append(pending)
        return pending

    def complete_early(
        self, pending: PendingTurn, raw: str, error: Optional[BaseException] = None
    ) -> StateNode:
        """The whole reply has arrived: store it and the model's own node.  Never raises."""
        node = pending.node
        try:
            prepared = pending.prepared
            parsed = parse_reply(raw, self.config.protocol)
            if error is not None:
                logger.warning("The reply to agent %r was cut short (%s)", self.agent_id, error)
            if parsed.problems:
                logger.debug("State block of agent %r, turn %d: %s",
                             self.agent_id, prepared.turn, "; ".join(parsed.problems))
            nodes: List[StateNode] = []
            if parsed.delta is not None:
                final = node_from_reply(
                    parsed, workflow_id=self.workflow_id, agent_id=self.agent_id,
                    conversation_id=prepared.conversation_id, turn_start=prepared.turn,
                    parent=pending.parent, known_variables=pending.known,
                    config=self.config.protocol)
                final.node_id = node.node_id  # a new version of the same node
                nodes.append(final)
                node = final
                pending.usable = True
            self._commit(nodes, [MessageRecord(
                self.workflow_id, self.agent_id, prepared.conversation_id, prepared.turn,
                "assistant", raw, call_id=pending.call_id)])
            with self._lock:
                if pending.current and prepared.conversation_id == self.conversation_id and nodes:
                    self.hot = [node if n.node_id == node.node_id else n for n in self.hot]
                    if self.head is not None and self.head.node_id == node.node_id:
                        self.head = node
                    for key, entry in node.state_variables.items():
                        if entry.get("value") is None:
                            self.variables.pop(key, None)
                        else:
                            self.variables[key] = dict(entry)
        except Exception:  # never leave a caller waiting
            logger.exception("Completing the state of agent %r failed", self.agent_id)
        finally:
            with self._lock:
                if pending in self._pending:
                    self._pending.remove(pending)
            pending.done.set()
        return node

    def wait_pending(self, timeout: Optional[float] = None) -> bool:
        """Wait for state blocks that are still arriving.  ``True`` if none is left.

        Waits at most ``block_wait_timeout`` seconds (or ``timeout``) in total; after that
        the provisional nodes stand.
        """
        with self._lock:
            waiting = list(self._pending)
        if not waiting:
            return True
        deadline = time.monotonic() + (self.config.block_wait_timeout if timeout is None else timeout)
        for pending in waiting:
            if not pending.done.wait(max(0.0, deadline - time.monotonic())):
                logger.warning("The state block of agent %r did not arrive in time; "
                               "carrying on with a provisional node.", self.agent_id)
                return False
        return True

    def _commit(self, nodes: List[StateNode], messages: List[MessageRecord]) -> None:
        try:
            self._get_store().commit(nodes=nodes, messages=messages)
        except Exception as exc:  # the reply is more valuable than its bookkeeping
            if not self._warned_commit:
                self._warned_commit = True
                logger.warning("Could not store the turn of agent %r (%s)", self.agent_id, exc)

    def _adopt(self, node: StateNode) -> None:
        """Make ``node`` the newest node.  The caller holds the lock."""
        self.head = node
        self.nodes_created += 1
        self.hot.append(node)
        del self.hot[: max(0, len(self.hot) - (self.config.hot_node_cap + 1))]
        for key, entry in node.state_variables.items():
            if entry.get("value") is None:
                self.variables.pop(key, None)
            else:
                self.variables[key] = dict(entry)

    def remember(self, key: str, value: Any, pin: bool = True) -> StateNode:
        """Record a value as a new node, pinned by default."""
        json.dumps(value)  # fail here, not on the writer thread
        self.wait_pending()
        with self._lock:
            conversation_id, turn, parent = self.conversation_id, self.turn, self.head
            self.turn += 1
        node = StateNode(
            workflow_id=self.workflow_id, agent_id=self.agent_id,
            conversation_id=conversation_id, turn_start=turn, turn_end=turn,
            parent_node_ids=[parent.node_id] if parent is not None else [],
            topic=parent.topic if parent is not None else "",
            intent=parent.intent if parent is not None else "",
            summary=f"Remembered {key}.")
        node.set_state(key, value, pinned=pin)
        self._commit([node], [])
        with self._lock:
            if conversation_id == self.conversation_id:
                self._adopt(node)
        return node

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def window(self) -> List[Message]:
        """The recent raw turns, as sent to the model."""
        with self._lock:
            return [m for pair in self.recent for m in pair]

    def history(self) -> List[Message]:
        """This conversation's user and assistant messages, from the stored record."""
        self.wait_pending()
        with self._lock:
            conversation_id = self.conversation_id
        records = self._get_store().get_messages(
            self.workflow_id, self.agent_id, conversation_id=conversation_id)
        return [
            Message(role=m.role,
                    content=strip_control_blocks(m.content) if m.role == "assistant" and m.content
                    else m.content,
                    call_id=m.call_id)
            for m in records if m.role in ("user", "assistant")
        ]

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "conversation_id": self.conversation_id,
                "turns": self.turn,
                "nodes": self.nodes_created,
                "hot_nodes": len(self.hot),
                "pinned_variables": sorted(
                    k for k, v in self.variables.items() if v.get("pinned")),
            }
