"""Agent memory in the turn: what a :class:`~motif_ai.core.workflow.Workflow` does with it.

Each :class:`~motif_ai.core.nodes.AgentNode` gets an :class:`AgentMemory`.  Before an
LLM call it builds a small context (the memory section, the last few raw turns and
the user's input) instead of replaying the whole conversation.  After the call it
reads the state block the model wrote, stores a node and the raw messages, and
returns the reply without the block.

Memory managed here is **durable** by default: a file at a place the SDK chooses (one per
workflow name), where each commit is journaled before the call returns, so a crash or a restart
loses nothing the caller was told about, and each agent carries on its newest conversation when
it first needs memory (``MemoryConfig.durable``, ``resume``).  A turn the process stopped in the
middle of is finished when the same input is sent again; see ``max_attempts``.  When AgentOS
holds the state (see ``motif_ai.agentos``) it owns durability.  Memory failures never fail a turn,
except a store that cannot start at all, which is a configuration error.

See ``docs/design/agent-memory.md``.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

from motif_ai.core import foreground
from motif_ai.core.cpu_permits import cpu_permit
from motif_ai.core.exceptions import IncompleteReplyError, MemoryStoreError
from motif_ai.core.llm import Message
from motif_ai.core.memory import (
    _STOPWORDS,
    DEFAULT_EMBEDDING_QUEUE_SIZE,
    DEFAULT_VECTOR_TIMEOUT,
    MemoryStore,
    MessageRecord,
    RetryPolicy,
    StateNode,
    strip_control_blocks,
)
from motif_ai.core.exceptions import PoisonTurnError, ToolOutcomeUnknownError, WorkflowError
from motif_ai.core.maintenance import (
    MaintenanceConfig,
    MaintenanceDaemon,
    beliefs_of,
    effective_confidence,
    mark_merged,
    merge_into_child,
    relevance,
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
_EXCERPT_COMMON = 100   # a word in the question that occurs more often in a statement is not used to place the quote
_EXCERPT_TERMS = 30    # words of the question a quote is looked for by
_RECENT_FOLDS = 16     # folded, unwritten nodes that retrieval treats as already in the notes


@dataclass(frozen=True)
class MemoryConfig:
    """Memory settings of a workflow.  ``Workflow(..., memory=None)`` turns memory off.

    token_budget:
        Largest memory section, in tokens (estimated as characters / 4).  Pinned
        variables are always included, even over the budget (a warning is logged).
    hot_node_cap:
        Hot nodes per agent, the newest included (at least 1).  Pinned values stored with
        ``remember`` do not take a place.  They are the agent's recent state,
        shown in the notes of the next call.  When a node leaves the hot set it is merged into
        the oldest hot node (see ``maintenance``).
    graph:
        ``"workflow"`` (default): the agents of a workflow share one state graph, so that state
        can be passed between them by reference.  ``"agent"``: one graph per agent.  Each agent
        has its own branch and its own hot set either way; search is always the agent's own.
    raw_turns:
        Most recent user/assistant exchanges sent verbatim.
    pre_retrieval, retrieval_limit:
        Search older nodes for the user's input and add the relevant ones.
    retrieval_mode:
        ``"sync"`` (default): the search runs before the model is called, so the notes match
        the current input; it adds about 100 ms to ``send()``.  ``"lagged"``: the search for
        this input runs in a background thread while the model works, and its result goes into
        the *next* call's notes.  ``send()`` is not slowed by it; a question about something
        old is answered from the ledger, the pinned variables, or the recall failsafe, not from
        a search of the same turn.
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
        Seconds a call waits for the previous state block (also ``get_history``); after that it
        carries on with the provisional node.  ``remember`` does not wait: its value counts at
        once, and a block that arrives later does not overwrite it.
    maintenance:
        :class:`~motif_ai.core.maintenance.MaintenanceConfig`: decay of beliefs, and merging of
        nodes that leave the hot set, run by one daemon thread for all agents.  On by default;
        never runs when AgentOS holds the state.
    embedding_queue_size, embedding_retries:
        As for :class:`~motif_ai.core.memory.MemoryStore` (not used with ``store``): the limit
        of the background embedding queue (default 1000 messages, ``None``: no limit) and the
        retries of a failed embedding.
    retry:
        Retries of AgentOS calls.  Default: none.
    store:
        Share an existing store instead of creating one.  The workflow does not close it.
    durable:
        Keep the workflow's memory in a file that survives a crash and a restart (default).  The
        SDK chooses the place (one file per workflow name; a workflow name is open in one place at
        a time), and each commit is journaled before it returns.  ``False``: memory lives in
        memory and ends with the process.  Not used when AgentOS holds the state, or with ``store``.
    fsync:
        ``"never"`` (default): a turn survives a crash of the process, not a loss of power.
        ``"commit"``: a turn is on disk before ``send()`` goes on (a disk flush each).
    resume:
        Carry on the agent's newest stored conversation when it first needs memory, as if the
        process had never stopped.  ``None`` (default): on for the durable store the SDK creates,
        off for ``store`` you pass.  ``clear_history()`` starts a new conversation that is
        resumed in its turn.
    search_scope:
        Whose notes an agent searches before a call.  ``"agent"`` (default): its own.
        ``"graph"``: also those of the other agents that share its state graph (see ``graph``);
        a note found that way is shown as ``(from <agent>)``.  The cost is one more search per
        agent in the graph.
    ledger_tokens:
        Recall must not depend on a search ranking the right note high enough, so the prompt
        also carries a ledger: everything the user said in this conversation, word for word,
        oldest first (a statement over ``ledger_statement_chars`` is cut, which is logged),
        up to this many tokens
        (default 6000, about 300 statements; ``0`` turns the ledger off).  Searching finds a
        fact only when the question resembles it to the embedding model; the ledger finds it
        whatever the wording.  When a conversation outgrows the limit the newest statements
        are kept, :attr:`AgentMemory.ledger_complete` becomes ``False`` and a warning is logged
        once: from then on recall again rests on search and the recall failsafe.
    max_attempts:
        A turn whose input was stored but whose reply never arrived because the process stopped
        is finished when the same input is sent again (without the caller doing anything else).
        After this many attempts in all, the SDK gives up on it: the turn is marked failed, and
        sending the same input again raises :class:`~motif_ai.core.exceptions.PoisonTurnError`
        once, so a crash loop under a supervisor ends.
    """

    token_budget: int = 1500
    hot_node_cap: int = 3
    graph: str = "workflow"
    raw_turns: int = 2
    pre_retrieval: bool = True
    retrieval_mode: str = "sync"         # "sync": search before the call; "lagged": see below
    retrieval_limit: int = 3
    early_return: bool = True
    # The most the tool steps of one turn may keep for reasoning.context=all_turns.  This store is the application's own
    # data: it keeps text whatever the runtime's capture mode (capture governs the run's record only); limit it here.
    turn_state_max_bytes: int = 256 * 1024
    block_wait_timeout: float = 15.0
    min_similarity: Optional[float] = 0.40
    protocol: StateProtocolConfig = field(default_factory=StateProtocolConfig)
    require_vectors: bool = True
    vector_timeout: Optional[float] = DEFAULT_VECTOR_TIMEOUT
    maintenance: MaintenanceConfig = field(default_factory=MaintenanceConfig)
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    store: Optional[MemoryStore] = None
    durable: bool = True
    fsync: str = "never"
    resume: Optional[bool] = None
    max_attempts: int = 2
    embedding_queue_size: Optional[int] = DEFAULT_EMBEDDING_QUEUE_SIZE
    embedding_retries: int = 2
    search_scope: str = "agent"
    ledger_tokens: int = 6000
    ledger_statement_chars: int = 2000   # AgentNode(ledger_statement_chars=) overrides it
    pinned_value_chars: int = 1500       # a pinned value is shown whole up to this length
    excerpt_chars: int = 160             # what the user said, quoted for a retrieved node

    @property
    def resumes(self) -> bool:
        return self.resume if self.resume is not None else (self.durable and self.store is None)

    def __post_init__(self) -> None:
        if self.fsync not in ("never", "commit"):
            raise ValueError('fsync must be "never" or "commit"')
        if self.embedding_queue_size is not None and self.embedding_queue_size < 1:
            raise ValueError("embedding_queue_size must be at least 1, or None for no limit")
        if self.embedding_retries < 0:
            raise ValueError("embedding_retries must not be negative")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.retrieval_mode not in ("sync", "lagged"):
            raise ValueError('retrieval_mode must be "sync" or "lagged"')
        if self.search_scope not in ("agent", "graph"):
            raise ValueError('search_scope must be "agent" or "graph"')
        if self.token_budget < 0 or self.raw_turns < 0:
            raise ValueError("token_budget and raw_turns must not be negative")
        if self.hot_node_cap < 1:
            raise ValueError("hot_node_cap must be at least 1")
        if self.graph not in ("workflow", "agent"):
            raise ValueError('graph must be "workflow" or "agent"')
        if self.retrieval_limit < 0:
            raise ValueError("retrieval_limit must not be negative")
        if self.ledger_tokens < 0:
            raise ValueError("ledger_tokens must not be negative")
        if self.ledger_statement_chars < 1:
            raise ValueError("ledger_statement_chars must be at least 1")
        if self.pinned_value_chars < 1:
            raise ValueError("pinned_value_chars must be at least 1")
        if self.excerpt_chars < 1:
            raise ValueError("excerpt_chars must be at least 1")


DEFAULT_MEMORY = MemoryConfig()




def estimate_tokens(text: str) -> int:
    return (len(text) + 3) // 4


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str)


def _show(value: Any, limit: int = 120) -> str:
    text = _as_text(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _excerpt(text: str, query: str, limit: int) -> str:
    """At most ``limit`` characters of ``text``: the stretch holding the most of the words of
    ``query``, so that a fact deep inside a long statement is quoted, not the start of it.  The
    start when nothing matches."""
    if len(text) <= limit:
        return text
    terms = list(dict.fromkeys(
        w for w in re.findall(r"\w+", query.lower()) if len(w) > 1 and w not in _STOPWORDS))
    low = text.lower()
    # A word that occurs hundreds of times cannot say where the answer is: look for the rarer ones.
    seen = {t: low.count(t) for t in terms}
    rare = [t for t in terms if 0 < seen[t] <= _EXCERPT_COMMON]
    terms = rare or sorted((t for t in terms if seen[t]), key=seen.get)[:3]
    if not terms:
        return _show(text, limit)
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, terms[:_EXCERPT_TERMS])) + r")\b",
                         re.IGNORECASE)
    found = [(m.start(), m.group().lower()) for m in pattern.finditer(text)]
    if not found:
        return _show(text, limit)
    # One pass: for a window starting a little before each match, how many different words of
    # the question lie inside it.  Both ends of the window only move forward.
    counts: Dict[str, int] = {}
    low = high = 0
    best_start, best_score = 0, 0
    for position, _ in found:
        start = max(0, position - limit // 4)
        while high < len(found) and found[high][0] < start + limit:
            word = found[high][1]
            counts[word] = counts.get(word, 0) + 1
            high += 1
        while low < high and found[low][0] < start:
            word = found[low][1]
            counts[word] -= 1
            if not counts[word]:
                del counts[word]
            low += 1
        if len(counts) > best_score:
            best_start, best_score = start, len(counts)
    end = min(len(text), best_start + limit - (1 if best_start else 0) - 1)
    return ("…" if best_start else "") + text[best_start:end] + ("…" if end < len(text) else "")


def _is_value_note(node: StateNode) -> bool:
    """Whether ``node`` only holds pinned values stored with ``remember``: no turn of its own.

    Such a node is not one of the hot nodes and not the head of the branch (its values are in
    every prompt anyway), so it cannot push the notes of real turns out.
    """
    return (not node.summary and not node.provisional and bool(node.state_variables)
            and all(entry.get("pinned") for entry in node.state_variables.values())
            and not any(True for _ in beliefs_of(node)))


def _node_line(node: StateNode, pinned_keys, now_turn: Optional[int] = None,
               maintenance: Optional[MaintenanceConfig] = None) -> str:
    """One line for a node: topic, summary, and the state and beliefs it holds.

    With ``now_turn`` the beliefs are shown at their decayed confidence, and those that have
    faded below the threshold are left out.
    """
    head = f"[{node.topic}] " if node.topic else ""
    line = f"- {head}{node.summary or ('remembered' if _is_value_note(node) else '(no summary)')}"
    bits = [
        f"{key}={_show(entry['value'])}"
        for key, entry in node.state_variables.items()
        if entry.get("value") is not None and key not in pinned_keys
    ]
    for level, agent, key, entry, decay in beliefs_of(node):
        if entry.get("value") is None:
            continue
        confidence = float(entry.get("confidence", 1.0))
        if now_turn is not None and maintenance is not None:
            confidence = effective_confidence(node, entry, decay, now_turn, maintenance)
            if confidence < maintenance.threshold:
                continue
        who = f"{agent} believes" if level == "level2" else "believes"
        bits.append(f"{who} {key}={_show(entry['value'])}"
                    + (f" ({confidence:.1f})" if confidence < 0.95 else ""))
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
    user_stored: bool = False   # the input is already in the store (it is stored before the call)
    tool_pool: Dict[str, List[str]] = field(default_factory=dict)   # results of an interrupted run
    tool_unknown: Dict[str, str] = field(default_factory=dict)      # asked, result never stored
    tools_journaled: bool = False   # tool messages were stored as they happened
    refs: List[Dict[str, str]] = field(default_factory=list)   # nodes this turn points to
    # Provenance (MEMCHG-3): what the prompt was built from.  Filled for every turn, read by the
    # runtime, never stored by memory.
    shown_nodes: List[Dict[str, Any]] = field(default_factory=list)   # {agent_id, node_id, version, kind}
    retrievals: List[Dict[str, Any]] = field(default_factory=list)    # one per search, see _retrieve
    # What the turn wrote (set when the reply is stored, read by the runtime, never stored): the
    # node, and what was wrong with the state block (empty when it was fine).
    written_node: Optional[StateNode] = None
    state_problems: List[str] = field(default_factory=list)
    # Where the store stood when this turn began (``MemoryStore.current_seq``): the cut a fork
    # of the memory as this turn saw it is made at.  Read by the runtime, never stored.
    store_seq: int = 0

    @property
    def vector_fallback(self) -> Optional[str]:
        """Why a search of this turn used keywords only (``busy``, ``timeout``, ``error``), the
        first time it did, or ``None``."""
        for search in self.retrievals:
            if search.get("fallback"):
                return search["fallback"]
        return None


def _step_wire(steps: Any, cap: int) -> Optional[List[Dict[str, Any]]]:
    """The steps of a turn's tool loop as they go back to the provider: the reasoning with the call it belongs to and the
    call's result, in order (an API takes a reasoning item only with the item that follows it).  Text of calls and results
    passes the application's redactor; the opaque reasoning does not.  ``None`` when no step has reasoning, or when the
    steps are more than ``cap`` bytes: a partial record would be refused, so a turn keeps all of it or none."""
    from motif_ai.core import guardrails
    from motif_ai.core.llm import _tell, _wire
    out: List[Dict[str, Any]] = []
    for message in steps or ():
        if message.role == "assistant" and not message.tool_calls:
            continue
        wired = _wire(message, True)
        wired.pop("anchor", None)
        if isinstance(wired.get("content"), str):
            wired["content"] = guardrails.redacted(wired["content"])
        for call in wired.get("tool_calls") or ():
            call["function"]["arguments"] = guardrails.redacted(call["function"]["arguments"])
        out.append(wired)
    if not any(w.get("provider_state") for w in out):
        return None
    size = len(json.dumps(out, default=str))
    if cap and size > cap:
        _tell("llm.turn_state_dropped", {"bytes": size, "limit": cap, "steps": len(out)})
        return None
    return out


def _kept(reply: Any, steps: Any = None, cap: int = 0) -> Optional[Dict[str, Any]]:
    """What the provider wants kept with a turn (see ``MessageRecord.provider``): the reply's opaque state
    when the call asked for it to be carried (``meta["turn_state"]``), with the tool steps that came before it
    (``{"final": [...], "steps": [...]}``; a conversation the provider stores itself keeps none), and the id of the reply
    when the provider stored it (``meta["server_state"]``).  ``None`` for an ordinary reply."""
    meta = getattr(reply, "meta", None) or {}
    state = getattr(reply, "provider_state", None) if meta.get("turn_state") == "kept" else None
    response_id = meta.get("id") if meta.get("server_state") == "stored" else None
    if state and steps and not response_id:
        wired = _step_wire(steps, cap)
        if wired:
            state = {"final": state, "steps": wired}
    return {"state": state, "response_id": response_id} if state or response_id else None


def _evidence(reply: Any, turn: int) -> List[Dict[str, Any]]:
    """What the provider's own tools did for this reply (``meta["hosted_calls"]``) and the sources it found
    (``meta["citations"]``, as addresses), for the node of the turn.  Empty for a reply that used none."""
    meta = getattr(reply, "meta", None) or {}
    calls = meta.get("hosted_calls")
    if not isinstance(calls, list) or not calls:
        return []
    out = [{**c, "turn": turn} for c in calls if isinstance(c, dict)]
    urls = [c["url"] for c in meta.get("citations") or () if isinstance(c, dict) and c.get("url")][:5]
    if urls:
        out.append({"kind": "sources", "urls": urls, "turn": turn})
    return out


def _assistant(text: str, kept: Optional[Dict[str, Any]]) -> Message:
    """The assistant message of a remembered exchange, with what the provider wants kept (when it does)."""
    if not kept:
        return Message(role="assistant", content=text)
    meta: Dict[str, Any] = {}
    state = kept.get("state")
    if isinstance(state, dict):                                 # the tool steps of the turn came with it
        meta["steps"] = state.get("steps") or None
        state = state.get("final")
    if state:
        meta["turn_state"] = "kept"
    if kept.get("response_id"):
        meta.update(id=kept["response_id"], server_state="stored")
    if not meta.get("steps"):
        meta.pop("steps", None)
    return Message(role="assistant", content=text, provider_state=state or None, meta=meta)


def _tool_key(name: str, arguments: Any) -> str:
    return name + "\0" + json.dumps(arguments, sort_keys=True, default=str)


class ToolJournal:
    """Stores the tool requests and results of one turn as they happen.

    The request (every call of a model message, with its arguments) is stored before any of them
    runs, and each result right after its call.  After a stop in the middle of the turn this is
    what lets the SDK know which tool calls were answered.  For a tool with effects, a request
    that comes again in the finished turn is answered from the record, once per recorded
    result; a request with no result recorded raises ``ToolOutcomeUnknownError``.
    """

    def __init__(self, memory: "AgentMemory", prepared: PreparedTurn) -> None:
        self._memory = memory
        self._prepared = prepared
        self._pool = {k: list(v) for k, v in prepared.tool_pool.items()}
        self._unknown = dict(prepared.tool_unknown)
        self._ids: Dict[str, str] = {}                  # tool_call_id -> key
        self._made: List[Tuple[str, str]] = []          # (key, result) of this run
        prepared.tools_journaled = True

    def _record(self, role: str, content: Optional[str], **extra: Any) -> MessageRecord:
        p = self._prepared
        return MessageRecord(self._memory.workflow_id, self._memory.agent_id, p.conversation_id,
                             p.turn, role, content, **extra)

    def request(self, text: Optional[str], calls: List[Tuple[str, str, Any]]) -> None:
        for call_id, name, arguments in calls:
            self._ids[call_id] = _tool_key(name, arguments)
        listed = json.dumps([{"id": i, "name": n, "arguments": a} for i, n, a in calls],
                            default=str)
        self._memory._commit([], [self._record("tool_call", text),
                                  self._record("tool_request", listed)])

    def result(self, call_id: str, content: Optional[str]) -> None:
        key = self._ids.get(call_id)
        if key is not None:
            self._made.append((key, content if isinstance(content, str) else str(content)))
        self._memory._commit([], [self._record("tool", content, tool_call_id=call_id)])

    def lookup(self, name: str, arguments: Any) -> Optional[str]:
        """The recorded result for a request that was answered before, used once; ``None`` if
        there is none (the tool is called)."""
        key = _tool_key(name, arguments)
        if self._pool.get(key):
            return self._pool[key].pop(0)
        if key in self._unknown:
            del self._unknown[key]
            raise ToolOutcomeUnknownError(
                f"Agent {self._memory.agent_id!r} asked the tool {name!r} with "
                f"{json.dumps(arguments, default=str)} before the process stopped, and no result "
                "was recorded, so it is not known whether it ran. The SDK does not repeat a tool "
                "with effects on a guess: check what happened, then send the input again.")
        return None

    def restart(self) -> None:
        """The model is asked again in the same turn (the recall retry): what this run already
        got answered is used again, not called again."""
        for key, result in self._made:
            self._pool.setdefault(key, []).append(result)
        self._made = []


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
    overridden: Set[str] = field(default_factory=set)  # keys remembered since the reply
    exchange: Optional[Tuple[Message, Message]] = None  # the pair put in ``recent`` for this turn


class WorkflowGraph:
    """The agents that share one state graph.

    With ``MemoryConfig.graph == "workflow"`` (the default) all agents of a workflow are in one
    :class:`WorkflowGraph`, so a node of one agent can be found, by id, from another (state passed
    by reference).  With ``"agent"`` each agent has a graph of its own.  Each agent keeps its own
    branch and hot set in both cases.  This holds no nodes itself: the nodes of an agent live in
    its :class:`AgentMemory`, and everything is stored in the one store.
    """

    def __init__(self, workflow_id: str, scope: str = "workflow") -> None:
        self.workflow_id = workflow_id
        self.scope = scope
        self._members: Dict[str, "AgentMemory"] = {}
        self._lock = threading.Lock()

    def join(self, memory: "AgentMemory") -> None:
        with self._lock:
            if self.scope == "agent" and self._members and memory.agent_id not in self._members:
                raise ValueError("a per-agent graph has one agent")
            self._members[memory.agent_id] = memory

    def agents(self) -> List[str]:
        with self._lock:
            return list(self._members)

    def nodes(self, agent_id: Optional[str] = None) -> List[StateNode]:
        """The live (not merged) nodes of the graph, oldest first; one agent's if named."""
        with self._lock:
            members = [self._members[agent_id]] if agent_id is not None else list(self._members.values())
        found: List[StateNode] = []
        for memory in members:
            found.extend(memory.live_nodes())
        return sorted(found, key=lambda n: (n.turn_end, n.seq))

    def get(self, node_id: str) -> Optional[StateNode]:
        """A live node of any agent in this graph, by id (``None`` if merged away or unknown)."""
        with self._lock:
            members = list(self._members.values())
        for memory in members:
            node = memory.live_node(node_id)
            if node is not None:
                return node
        return None


class AgentMemory:
    """Memory of one agent: its newest node, its hot nodes and its recent turns."""

    def __init__(
        self,
        workflow_id: str,
        agent_id: str,
        get_store: Callable[[], MemoryStore],
        config: MemoryConfig,
        graph: Optional[WorkflowGraph] = None,
    ) -> None:
        self.workflow_id = workflow_id
        self.agent_id = agent_id
        self.shared_graph = graph if graph is not None else WorkflowGraph(workflow_id, "agent")
        self.shared_graph.join(self)
        self._get_store = get_store
        self.config = config
        self._lock = threading.Lock()
        self._warned_budget = False
        self._warned_refs = False
        self._warned_commit = False
        self._store_had_data: Optional[bool] = None
        self._pending: List[PendingTurn] = []
        # Held while a node with state values is stored, so that "which value is newer" is
        # decided once, between remember() and a state block that is being completed.
        self._state_write = threading.Lock()
        self._maintain_lock = threading.Lock()   # one maintenance pass at a time
        # What was shortened or ignored: see health().
        self._health: Dict[str, Any] = {
            "turns": 0, "blocks_usable": 0, "blocks_unusable": 0, "pinned_values_cut": 0,
            "ledger_statements_cut": 0, "ledger_statements_dropped": 0, "pinned_tokens": 0}
        self._problems: Deque[str] = deque(maxlen=5)
        self._warned_pinned_cut: Set[str] = set()
        self._busy = 0                           # sends in their time-critical parts
        self._passes = 0
        self._persisted: Dict[str, Tuple[float, Optional[int], int]] = {}
        self._registered = False                 # with the maintenance daemon
        self._resume_lock = threading.Lock()
        self._resumed = not config.resumes       # the newest stored conversation has been taken up
        self._adopt_id: Optional[str] = None     # a conversation to take up instead of the newest
        self._open: Optional[Dict[str, Any]] = None      # a turn the last run stopped in
        self._gave_up: Optional[str] = None      # the input of a turn that was given up on
        self._maintenance_closed = False
        self._merging = False                    # nodes leaving the hot set are merged, not dropped
        self._marks: List[StateNode] = []        # folded nodes, as `merged`, not yet written
        self._dirty: Set[str] = set()            # live nodes that hold folded content not yet written
        self._absorbed: Dict[str, List[StateNode]] = {}   # node id -> nodes folded into it
        self._reset()

    def _reset(self) -> None:
        self.graph: Dict[str, StateNode] = {}            # live (not merged) nodes of this conversation
        self.children: Dict[str, Set[str]] = {}
        self._accessed: Dict[str, Tuple[int, int]] = {}  # node id -> (last turn retrieved, times)
        self._stored_status: Dict[str, str] = {}         # node id -> status as last written
        self._marks = []
        self._dirty = set()
        self._absorbed = {}
        self._deferred: List[StateNode] = []     # remembered while a state block was arriving
        self.conversation_id = uuid.uuid4().hex
        self.turn = 0
        self.nodes_created = 0
        self.messages_recorded = 0
        self.head: Optional[StateNode] = None
        self.hot: List[StateNode] = []           # oldest first, newest last
        self.variables: Dict[str, Dict[str, Any]] = {}
        self.recent: Deque[Tuple[Message, Message]] = deque(maxlen=self.config.raw_turns)
        self._said: Dict[int, str] = {}          # turn -> what the user said (the ledger)
        self._lagged: Optional[Future] = None    # background search of the last input
        self._lagged_pool: Optional[ThreadPoolExecutor] = None
        self.ledger_complete = True              # False once the ledger had to drop statements
        self._warned_ledger = False

    @contextmanager
    def _foreground(self):
        """Mark the time-critical part of a send, so that maintenance waits for it."""
        with self._lock:
            self._busy += 1
        foreground.enter()                       # process-wide: background writers let it finish
        try:
            yield
        finally:
            foreground.leave()
            with self._lock:
                self._busy -= 1

    def _wait_until_idle(self, limit: float = 0.25) -> None:
        """Called by maintenance before it takes a lock or writes: let a send finish first."""
        deadline = time.monotonic() + limit
        while self._busy and time.monotonic() < deadline:
            time.sleep(0.002)

    def live_nodes(self) -> List[StateNode]:
        """This conversation's nodes that have not been merged, oldest first."""
        with self._lock:
            return sorted(self.graph.values(), key=lambda n: (n.turn_end, n.seq))

    def live_node(self, node_id: str) -> Optional[StateNode]:
        with self._lock:
            return self.graph.get(node_id)

    def new_conversation(self) -> None:
        """Start over.  Stored nodes and messages stay; they are no longer hot."""
        with self._lock:
            self._reset()
            conversation_id = self.conversation_id
        if self.config.resumes:
            # So that a restart carries on this conversation, not the one before it.
            store = self._get_store()
            if store.durable:
                self._commit([], [MessageRecord(
                    self.workflow_id, self.agent_id, conversation_id, 0, "conversation_start", None)])
        self._resumed = True

    def _load_statements(self, store: MemoryStore, conversation_id: str) -> Dict[int, str]:
        """What the user said in a stored conversation, by turn.  Nothing is lost if this fails:
        the ledger is then short until the conversation grows, which is logged."""
        if self.config.ledger_tokens == 0:
            return {}
        try:
            return {m.turn: m.content for m in store.get_messages(
                self.workflow_id, self.agent_id, conversation_id)
                if m.role == "user" and m.content}
        except Exception as exc:
            self.ledger_complete = False
            logger.warning("The ledger of agent %r could not be loaded; recall rests on search "
                           "for the earlier turns (%s)", self.agent_id, exc)
            return {}

    def _ledger_lapsed(self, why: str) -> None:
        """The ledger no longer holds everything: say so (once), and keep the fact."""
        self.ledger_complete = False
        if not self._warned_ledger:
            self._warned_ledger = True
            logger.warning("Agent %r: %s", self.agent_id, why)

    def _ledger(self, turn: int) -> str:
        """Everything the user said before this turn, verbatim, oldest first, within the budget
        (newest kept when it does not fit)."""
        budget = self.config.ledger_tokens
        limit = self.config.ledger_statement_chars
        with self._lock:
            said = sorted((t, text) for t, text in self._said.items() if t < turn)
        if budget <= 0 or not said:
            return ""
        lines: List[str] = []
        used = 0
        with self._lock:
            self._health["ledger_statements_cut"] = 0
        for t, text in reversed(said):
            if len(text) > limit:
                with self._lock:
                    self._health["ledger_statements_cut"] += 1
                self._ledger_lapsed(
                    f"A statement of {len(text)} characters was cut to {limit} "
                    "(ledger_statement_chars) in the "
                    "ledger; the rest of it can only be found by search.")
            line = "- " + _show(text, limit)
            cost = estimate_tokens(line)
            if used + cost > budget:
                self._ledger_lapsed(
                    f"What the user said no longer fits the ledger of {budget} tokens "
                    "(ledger_tokens); the oldest statements are left out and recall of them "
                    "rests on search and the recall failsafe.")
                break
            lines.append(line)
            used += cost
        with self._lock:
            self._health["ledger_statements_dropped"] = len(said) - len(lines)
        if not lines:
            return ""
        return ("Everything the user said earlier in this conversation, word for word, oldest "
                "first. Your notes are made from it; use it when your notes lack a detail:\n"
                + "\n".join(reversed(lines)))

    def _take_up_open_turn(self, open_turn: Optional[Dict[str, Any]]) -> None:
        """The last run stopped in the middle of a turn.  Nothing is run now (no one is waiting
        for a reply); when the same input is sent again the turn is finished instead of added
        twice.  A turn that has used up its attempts is given up."""
        if open_turn is None:
            return
        if open_turn["attempts"] >= self.config.max_attempts:
            logger.warning("Agent %r: turn %d was interrupted %d time(s); giving up on it.",
                           self.agent_id, open_turn["turn"], open_turn["attempts"])
            self._gave_up = open_turn["input"]
            self._mark_turn(self.conversation_id, open_turn["turn"], "turn_failed",
                            f"gave up after {open_turn['attempts']} attempt(s)")
        else:
            requested: Dict[str, str] = {}
            answered: Dict[str, str] = {}
            names: Dict[str, str] = {}
            for role, content, call_id in open_turn.get("tools", []):
                if role == "tool_request":
                    try:
                        for call in json.loads(content or "[]"):
                            requested[call["id"]] = _tool_key(call["name"], call["arguments"])
                            names[call["id"]] = f"{call['name']}({json.dumps(call['arguments'])})"
                    except (ValueError, KeyError, TypeError):
                        continue
                elif call_id is not None:
                    answered[call_id] = content or ""
            pool: Dict[str, List[str]] = {}
            unknown: Dict[str, str] = {}
            for call_id, key in requested.items():
                if call_id in answered:
                    pool.setdefault(key, []).append(answered[call_id])
                else:
                    unknown[key] = names[call_id]
            self._open = dict(open_turn, pool=pool, unknown=unknown)

    def tool_journal(self, prepared: PreparedTurn) -> ToolJournal:
        """What ``AgentNode.execute_async`` needs to store the tool calls of this turn."""
        return ToolJournal(self, prepared)

    def _mark_turn(self, conversation_id: str, turn: int, role: str, content: str) -> None:
        self._commit([], [MessageRecord(
            self.workflow_id, self.agent_id, conversation_id, turn, role, content[:500])])

    def fail_turn(self, prepared: PreparedTurn, error: BaseException) -> None:
        """The call for this turn failed: say so in the record, so that the turn is not taken
        for one a stop interrupted.  What arrived of a cut-off reply is kept whole under the
        role ``assistant_partial``, which is never read back as a reply.  Never raises."""
        try:
            partial = getattr(error, "partial", "")
            if isinstance(error, IncompleteReplyError) and partial:
                self._commit([], [MessageRecord(
                    self.workflow_id, self.agent_id, prepared.conversation_id, prepared.turn,
                    "assistant_partial", partial)])
            self._mark_turn(prepared.conversation_id, prepared.turn, "turn_failed",
                            f"{type(error).__name__}: {error}")
        except Exception:
            logger.debug("Could not mark turn %d of agent %r as failed", prepared.turn,
                         self.agent_id, exc_info=True)

    def adopt_conversation(self, conversation_id: str) -> None:
        """Carry on the stored conversation ``conversation_id`` of this agent instead of its
        newest, when it first needs memory (MEMCHG-5).  Only before the agent has taken up any
        conversation; a conversation the store does not hold starts the agent empty."""
        with self._resume_lock:
            if self._resumed and (self.turn or self.recent or self.head is not None):
                raise MemoryStoreError(
                    f"Agent {self.agent_id!r} has already taken up a conversation; adopt one "
                    "before its first call.")
            self._adopt_id = conversation_id
            self._resumed = False

    def _ensure_resumed(self, store: MemoryStore) -> None:
        """Take up the newest stored conversation of this agent, once, before it first needs it.

        Runs after maintenance has been registered, so the nodes beyond the hot set are folded
        as in a running process.  The unwritten folds of a crashed run are not lost: nothing was
        deleted, and they are made again.
        """
        if self._resumed:
            return
        with self._resume_lock:
            if self._resumed:
                return
            try:
                info = store.resume_info(self.workflow_id, self.agent_id, self.config.raw_turns,
                                         self._adopt_id)
            except Exception as exc:               # a store that cannot say starts empty
                logger.warning("Memory of agent %r could not be resumed: %s", self.agent_id, exc)
                info = None
            if info is not None:
                with self._lock:
                    self._reset()
                    self.conversation_id = info["conversation_id"]
                    self.turn = info["next_turn"]
                    for node in info["live"]:
                        self._adopt(node)
                    states = info.get("exchange_states") or [None] * len(info["exchanges"])
                    for (user, assistant), kept in zip(info["exchanges"], states):
                        if user is not None and assistant is not None:
                            self.recent.append((
                                Message(role="user", content=user),
                                _assistant(strip_control_blocks(assistant), kept)))
                    self.messages_recorded = 2 * len(self.recent)
                    self._said = self._load_statements(store, info["conversation_id"])
                self._take_up_open_turn(info.get("open_turn"))
                logger.info("Resumed the conversation of agent %r at turn %d (%d notes).",
                            self.agent_id, self.turn, len(info["live"]))
            self._resumed = True

    # ------------------------------------------------------------------
    # Before the call
    # ------------------------------------------------------------------

    def prepare(self, user_input: str, base_prompt: str, tag: Optional[str] = None,
                refs: Optional[List[Dict[str, str]]] = None,
                parts: Optional[List[Any]] = None) -> PreparedTurn:
        store = self._get_store()  # raises if the store cannot start: a configuration error
        self._register_for_maintenance(store)
        self._ensure_resumed(store)
        # Before anything is stored: a reference that cannot be resolved leaves no trace.
        ref_nodes = self._resolve_refs(refs or [], store)
        self.wait_pending()        # the previous reply's state block, if it is still arriving
        with cpu_permit(), self._foreground():     # the permit only after that wait (FR-SCH-04)
            seq = store.current_seq
            prepared = self._prepare(store, user_input, base_prompt, tag, ref_nodes, parts)
            prepared.store_seq = seq
            return prepared

    def latest_ref(self) -> Optional[Dict[str, str]]:
        """A reference to this agent's newest node, or ``None`` if it has none yet.  Never waits
        for a state block that is still arriving: it points to the node as it is now."""
        store = self._get_store()
        self._register_for_maintenance(store)
        self._ensure_resumed(store)
        refs = self.newest_refs()
        return refs[0] if refs else None

    def newest_refs(self) -> List[Dict[str, str]]:
        """References to the agent's newest turn and to the values remembered since then, in
        that order.  Empty if it has no notes."""
        store = self._get_store()
        self._register_for_maintenance(store)
        self._ensure_resumed(store)
        with self._lock:
            head = self.head
            after = -1 if head is None else head.turn_end
            values = sorted((n for n in self.graph.values()
                             if _is_value_note(n) and n.turn_end > after),
                            key=lambda n: (n.turn_end, n.seq))
        nodes = ([] if head is None else [head]) + values
        return [{"agent_id": self.agent_id, "node_id": n.node_id} for n in nodes]

    def _resolve_refs(self, refs: List[Dict[str, str]], store: MemoryStore) -> List[StateNode]:
        """The nodes the references point to, as they are now (a node that was merged is
        followed to the node that holds it).  Looks in memory first and never waits for a state
        block.  Raises :class:`WorkflowError` for one that cannot be found."""
        found: Dict[str, StateNode] = {}
        for ref in refs:
            node_id = ref["node_id"]
            node = self.shared_graph.get(node_id) or store.get_node(self.workflow_id, node_id)
            seen: Set[str] = set()
            while node is not None and node.status == "merged" and node.node_id not in seen:
                seen.add(node.node_id)
                node = (self.shared_graph.get(node.merged_into) if node.merged_into else None) \
                    or (store.get_node(self.workflow_id, node.merged_into)
                        if node.merged_into else None)
            if node is None or node.status == "merged":
                raise WorkflowError(
                    f"Reference to node {node_id!r} of agent {ref.get('agent_id')!r} cannot be "
                    f"resolved in workflow {self.workflow_id!r} (references stay inside one "
                    "workflow; across workflows needs AgentOS).")
            found.setdefault(node.node_id, node)
        return list(found.values())

    def tagged_reply(self, tag: str) -> Optional[str]:
        """The reply already stored for an episode ``tag`` (the visible text), or ``None``.
        Used when an episode round is run again after a restart.  Never raises."""
        try:
            store = self._get_store()
            self._ensure_resumed(store)
            self.wait_pending()
            reply = store.tagged_reply(self.workflow_id, self.agent_id, tag)
        except Exception as exc:
            logger.debug("Episode tag lookup of agent %r failed: %s", self.agent_id, exc)
            return None
        return None if reply is None else strip_control_blocks(reply)

    def _prepare(self, store: MemoryStore, user_input: str, base_prompt: str,
                 tag: Optional[str] = None, ref_nodes: Sequence[StateNode] = (),
                 parts: Optional[List[Any]] = None) -> PreparedTurn:
        recovered = False
        resumed_open: Optional[Dict[str, Any]] = None
        abandoned: Optional[Dict[str, Any]] = None
        with self._lock:
            if self._gave_up is not None and user_input == self._gave_up:
                self._gave_up = None
                raise PoisonTurnError(
                    f"This input interrupted agent {self.agent_id!r} on every attempt "
                    f"({self.config.max_attempts}), and the SDK gave up on it. Send it again "
                    "to try once more, or set it aside.")
            self._gave_up = None
            if self._open is not None and user_input == self._open["input"]:
                turn, recovered = self._open["turn"], True     # finish it, do not add another
                resumed_open, self._open = self._open, None
            else:
                abandoned, self._open = self._open, None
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
        shown = {node.node_id for node in hot} | {node.node_id for node in ref_nodes}
        shown_nodes = [{"agent_id": n.agent_id, "node_id": n.node_id, "version": n.version,
                        "kind": "hot"} for n in hot]
        shown_nodes += [{"agent_id": n.agent_id, "node_id": n.node_id, "version": n.version,
                         "kind": "ref"} for n in ref_nodes]
        with self._lock:
            # nodes folded into a hot node but not yet written (the newest few: bounded work)
            marks = self._marks[-_RECENT_FOLDS:]
            shown |= {mark.node_id for mark in marks}
        shown_nodes += [{"agent_id": m.agent_id, "node_id": m.node_id, "version": m.version,
                         "kind": "folded"} for m in marks]
        retrieved: List[str] = []
        retrievals: List[Dict[str, Any]] = []
        lagged = self.config.retrieval_mode == "lagged"
        if lagged:
            retrieved, found, search = self._take_lagged()
            shown |= found
            if search is not None:
                retrievals.append(search)
        elif self.config.pre_retrieval and search_worthwhile and not store.is_empty:
            search = {"phase": "pre", "query": user_input}
            retrieved, found = self._retrieve(store, user_input, shown, turn, search)
            shown |= found
            retrievals.append(search)
        # Stored after the search (so that embedding it does not compete with the search) and
        # before the model is called: if the process stops during the call,
        # the turn is still there to be finished.
        if abandoned is not None:
            self._mark_turn(conversation_id, abandoned["turn"], "turn_failed",
                            "interrupted; other input was sent after the restart")
        if recovered:
            self._mark_turn(conversation_id, turn, "turn_attempt", "")
        else:
            stored = [MessageRecord(
                self.workflow_id, self.agent_id, conversation_id, turn, "user", user_input)]
            if tag is not None:
                stored.append(MessageRecord(
                    self.workflow_id, self.agent_id, conversation_id, turn, "episode_tag", tag))
            self._commit([], stored)
        if lagged and self.config.pre_retrieval and search_worthwhile and not store.is_empty:
            self._start_lagged(store, user_input, set(shown), turn)
        memory_text = self._render(hot, variables, retrieved, head, turn, ref_nodes)
        if self.config.ledger_tokens:
            with self._lock:
                self._said[turn] = user_input
        # The ledger only grows at its end, so it comes before the notes that change every turn.
        prompt = "\n\n".join(
            part for part in (base_prompt, self._ledger(turn), memory_text) if part)
        prompt = add_state_instruction(prompt, self.config.protocol)

        context: List[Message] = []
        for user, assistant in recent:
            context.extend((user, assistant))
        reminder = state_reminder(self.config.protocol)
        if reminder and self.config.protocol.reminder_as == "user":
            context.append(Message(role="user", content=f"{user_input}\n\n{reminder}", parts=parts))
        else:
            context.append(Message(role="user", content=user_input, parts=parts))
            if reminder:
                context.append(Message(role="system", content=reminder))
        return PreparedTurn(
            turn, conversation_id, user_input, prompt, context, shown, user_stored=True,
            tool_pool=resumed_open["pool"] if resumed_open else {},
            tool_unknown=resumed_open["unknown"] if resumed_open else {},
            refs=[{"agent_id": n.agent_id, "node_id": n.node_id} for n in ref_nodes],
            shown_nodes=shown_nodes, retrievals=retrievals)

    def _start_lagged(self, store: MemoryStore, query: str, exclude: Set[str], turn: int) -> None:
        """Search for ``query`` in the background; :meth:`_take_lagged` collects it next turn."""
        search: Dict[str, Any] = {"phase": "lagged", "query": query}

        def work() -> Tuple[List[str], Set[str]]:
            with cpu_permit():      # background work has no holder, so it takes its own permit
                return self._retrieve(store, query, exclude, turn, search)
        with self._lock:
            if self._lagged_pool is None:
                self._lagged_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="motif-search")
            self._lagged = self._lagged_pool.submit(work)
            self._lagged.search = search       # what the search found, for the turn that takes it

    def _take_lagged(self) -> Tuple[List[str], Set[str], Optional[Dict[str, Any]]]:
        """The finished search of the previous turn (its lines, ids and provenance record), if
        there is one; never waits."""
        with self._lock:
            future, self._lagged = self._lagged, None
        if future is None or not future.done():
            if future is not None:
                with self._lock:
                    if self._lagged is None:
                        self._lagged = future   # not finished: offer it next turn
            return [], set(), None
        try:
            lines, ids = future.result()
        except Exception:  # _retrieve never raises; this is only a guard
            return [], set(), None
        return lines, ids, getattr(future, "search", None)

    def _retrieve(
        self, store: MemoryStore, query: str, exclude: Set[str], turn: int = 0,
        record: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[str], Set[str]]:
        """Lines for older nodes relevant to ``query``, and their ids.  Never raises.

        ``record`` (a dict) is filled with the provenance of the search: ``hits`` (every node
        the search returned, with its version, similarity, channels and what became of it:
        ``used``, ``already-shown`` or ``over-limit``) and ``fallback`` (why only keywords were
        used, or ``None``).  Nothing in it is stored by memory.
        """
        if record is not None:
            record["hits"], record["fallback"] = [], None
        if self.config.retrieval_limit == 0:
            return [], set()
        try:
            others = [a for a in self.shared_graph.agents() if a != self.agent_id] \
                if self.config.search_scope == "graph" else []
            hits = store.search(
                self.workflow_id, self.agent_id, query,
                limit=self.config.retrieval_limit + min(len(exclude), self.config.hot_node_cap + 2),
                min_similarity=self.config.min_similarity, also_agents=others)
            if record is not None:
                record["fallback"] = store.last_search_fallback()
            lines: List[str] = []
            ids: Set[str] = set()
            for hit in hits:
                node = hit.node
                entry = None
                if record is not None:
                    entry = {"agent_id": node.agent_id, "node_id": node.node_id,
                             "version": node.version, "similarity": hit.similarity,
                             "channels": list(hit.sources), "outcome": "used"}
                    record["hits"].append(entry)
                if len(lines) >= self.config.retrieval_limit:
                    if entry is not None:
                        entry["outcome"] = "over-limit"
                    continue
                # A node that is already in the notes shows only its summary, which cannot hold
                # everything the user said (and a node that has absorbed others covers many turns).
                # So what the user said is quoted again, from the stored messages, unless it is in
                # the raw turns sent anyway.
                shown = node.node_id in exclude
                if shown:
                    said = [m.content for m in hit.messages if m.role == "user" and m.content
                            and m.turn < turn - self.config.raw_turns]
                    if not said:
                        if entry is not None:
                            entry["outcome"] = "already-shown"
                        continue
                    line = f"- [{node.topic}] earlier in this conversation" if node.topic \
                        else "- earlier in this conversation"
                else:
                    line = _node_line(node, (), turn, self.config.maintenance)
                    if node.agent_id != self.agent_id:
                        line = line.replace("- ", f"- (from {node.agent_id}) ", 1)
                    # The user's own words are what the search matched on, and the model's
                    # summary may have left a detail out.  A node that has absorbed others covers
                    # many turns, so quote the messages that matched, not the first of its range.
                    said = [m.content for m in hit.messages if m.role == "user" and m.content]
                    if not said and node.turn_start == node.turn_end:
                        said = [
                            m.content for m in store.backend.get_messages(
                                self.workflow_id, node.agent_id, node.conversation_id,
                                node.turn_start, node.turn_end)
                            if m.role == "user" and m.content
                        ]
                for words in said[:2]:
                    line += f' | the user said: "{_excerpt(words, query, self.config.excerpt_chars)}"'
                lines.append(line)
                ids.add(node.node_id)
            self._note_access(ids, turn)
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
        search: Dict[str, Any] = {"phase": "recall", "query": query, "hits": [], "fallback": None}
        if query:
            with cpu_permit():
                lines, ids = self._retrieve(
                    self._get_store(), query, prepared.shown_ids, prepared.turn, search)
        if lines:
            note = ("Notes you asked for (from earlier in this conversation):\n" + "\n".join(lines)
                    + "\nAnswer the user now. Do not ask for notes again.")
        else:
            note = ("No further notes were found. Answer the user now with what you have; "
                    "do not ask for notes again.")
        return replace(prepared, system_prompt=f"{prepared.system_prompt}\n\n{note}",
                       shown_ids=prepared.shown_ids | ids, recalls=prepared.recalls + [query],
                       retrievals=prepared.retrievals + [search])

    def _render(
        self,
        hot: List[StateNode],
        variables: Dict[str, Dict[str, Any]],
        retrieved: List[str],
        head: Optional[StateNode],
        now_turn: Optional[int] = None,
        refs: Sequence[StateNode] = (),
    ) -> str:
        """The memory section, within the token budget.

        Order of priority: pinned variables (always), referenced nodes (always: the caller asked
        for them), the current goal, the newest hot nodes, then retrieved older nodes.
        """
        budget = self.config.token_budget
        pinned = {k: v for k, v in variables.items()
                  if v.get("pinned") and v.get("value") is not None}
        sections: List[str] = []
        used = 0

        if pinned:
            limit = self.config.pinned_value_chars
            cut = [k for k, v in pinned.items() if len(_as_text(v["value"])) > limit]
            with self._lock:
                self._health["pinned_values_cut"] = len(cut)
            for key in cut:
                if key not in self._warned_pinned_cut:
                    self._warned_pinned_cut.add(key)
                    logger.warning(
                        "The pinned value %r of agent %r is longer than %d characters and is "
                        "shown cut; raise MemoryConfig(pinned_value_chars=...) to show it whole.",
                        key, self.agent_id, limit)
            text = "Pinned (true until changed): " + "; ".join(
                f"{k} = {_show(v['value'], limit)}" for k, v in pinned.items())
            sections.append(text)
            used += estimate_tokens(text)
            with self._lock:
                self._health["pinned_tokens"] = used
            if used > budget and not self._warned_budget:
                self._warned_budget = True
                logger.warning(
                    "Pinned variables of agent %r use about %d tokens, over the memory budget "
                    "of %d; they are kept anyway.", self.agent_id, used, budget)
        if refs:
            lines = [_node_line(node, (), now_turn, self.config.maintenance).replace(
                "- ", f"- (from {node.agent_id}) ", 1) for node in refs]
            text = "Referenced notes (you were pointed to these for this turn):\n" + "\n".join(lines)
            sections.append(text)
            used += estimate_tokens(text)
            if used > budget and not self._warned_refs:
                self._warned_refs = True
                logger.warning(
                    "The notes referenced for agent %r use about %d tokens in all, over the "
                    "memory budget of %d; they are kept anyway.", self.agent_id, used, budget)
        if head is not None and head.intent:
            text = f"Current goal: {_show(head.intent)}"
            if used + estimate_tokens(text) <= budget:
                sections.append(text)
                used += estimate_tokens(text)

        recent_lines: List[str] = []
        for node in reversed(hot):  # newest first
            line = _node_line(node, pinned, now_turn, self.config.maintenance)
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
        with cpu_permit(), self._foreground():
            return self._finish(prepared, response, call_id, transcript)

    def _finish(
        self,
        prepared: PreparedTurn,
        response: Message,
        call_id: Optional[str],
        transcript: Optional[List[Message]],
    ) -> StateNode:
        raw = response.content
        parsed = parse_reply(raw, self.config.protocol)
        if parsed.problems:
            logger.debug("State block of agent %r, turn %d: %s",
                         self.agent_id, prepared.turn, "; ".join(parsed.problems))
        self._count_block(parsed)
        with self._lock:
            current = prepared.conversation_id == self.conversation_id
            parent = self.head if current else None
            known = dict(self.variables) if current else {}
        node = node_from_reply(
            parsed, workflow_id=self.workflow_id, agent_id=self.agent_id,
            conversation_id=prepared.conversation_id, turn_start=prepared.turn,
            parent=parent, known_variables=known, config=self.config.protocol)
        node.refs = list(prepared.refs)
        node.evidence = _evidence(response, prepared.turn)

        def record(role: str, content: Optional[str], **extra: Any) -> MessageRecord:
            return MessageRecord(self.workflow_id, self.agent_id, prepared.conversation_id,
                                 prepared.turn, role, content, **extra)

        records = [] if prepared.user_stored else [record("user", prepared.user_input)]
        records.extend(record("recall", query) for query in prepared.recalls)
        for message in () if prepared.tools_journaled else (transcript or ()):
            # The model's tool requests get their own role, so they do not show up in the
            # conversation history or get embedded.  (Journaled ones were stored as they happened.)
            role = "tool_call" if message.role == "assistant" else message.role
            records.append(record(role, message.content, tool_call_id=message.tool_call_id))
        kept = _kept(response, transcript, self.config.turn_state_max_bytes)
        records.append(record("assistant", raw, call_id=call_id))
        records[-1].provider = kept
        self._commit([node], records)
        prepared.written_node, prepared.state_problems = node, list(parsed.problems)

        if isinstance(raw, str):
            response.content = parsed.text
        with self._lock:
            if current:
                self._adopt_deferred()
                self._adopt(node)
                self.recent.append((Message(role="user", content=prepared.user_input),
                                    _assistant(parsed.text, kept)))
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
        with self._foreground():
            return self._begin_early(prepared, visible_text, call_id)

    def _begin_early(
        self, prepared: PreparedTurn, visible_text: str, call_id: Optional[str]
    ) -> PendingTurn:
        text = visible_text.strip()
        with self._lock:
            current = prepared.conversation_id == self.conversation_id
            parent = self.head if current else None
            known = dict(self.variables) if current else {}
        node = node_from_reply(
            ParsedReply(text, None, []), workflow_id=self.workflow_id, agent_id=self.agent_id,
            conversation_id=prepared.conversation_id, turn_start=prepared.turn,
            parent=parent, known_variables=known, config=self.config.protocol)
        node.refs = list(prepared.refs)
        records = [] if prepared.user_stored else [MessageRecord(
            self.workflow_id, self.agent_id, prepared.conversation_id, prepared.turn, "user",
            prepared.user_input)]
        records.extend(
            MessageRecord(self.workflow_id, self.agent_id, prepared.conversation_id,
                          prepared.turn, "recall", query)
            for query in prepared.recalls)
        self._commit([node], records)
        prepared.written_node = node                     # provisional, until the block arrives
        pending = PendingTurn(prepared, node, parent, known, current, call_id, time.perf_counter())
        with self._lock:
            if current:
                self._adopt_deferred()
                self._adopt(node)
                pending.exchange = (Message(role="user", content=prepared.user_input),
                                    Message(role="assistant", content=text))
                self.recent.append(pending.exchange)
                self.messages_recorded += 2
            self._pending.append(pending)
        return pending

    def complete_early(
        self, pending: PendingTurn, raw: str, error: Optional[BaseException] = None, reply: Any = None,
        steps: Any = None
    ) -> StateNode:
        """The whole reply has arrived: store it and the model's own node.  ``reply`` is the whole reply, when
        there is one: what the provider wants kept with the turn is in it.  Never raises."""
        node = pending.node
        try:
            with cpu_permit(), self._foreground(), self._state_write:
                node = self._complete(pending, raw, error, reply, steps)
        except Exception:  # never leave a caller waiting
            logger.exception("Completing the state of agent %r failed", self.agent_id)
        finally:
            with self._lock:
                if pending in self._pending:
                    self._pending.remove(pending)
                if not self._pending:
                    self._adopt_deferred()
            pending.done.set()
        return node

    def _complete(
        self, pending: PendingTurn, raw: str, error: Optional[BaseException], reply: Any = None, steps: Any = None
    ) -> StateNode:
        node = pending.node
        prepared = pending.prepared
        parsed = parse_reply(raw, self.config.protocol)
        if error is not None:
            logger.warning("The reply to agent %r was cut short (%s)", self.agent_id, error)
        if parsed.problems:
            logger.debug("State block of agent %r, turn %d: %s",
                         self.agent_id, prepared.turn, "; ".join(parsed.problems))
        self._count_block(parsed)
        nodes: List[StateNode] = []
        if parsed.delta is not None:
            final = node_from_reply(
                parsed, workflow_id=self.workflow_id, agent_id=self.agent_id,
                conversation_id=prepared.conversation_id, turn_start=prepared.turn,
                parent=pending.parent, known_variables=pending.known,
                config=self.config.protocol)
            final.node_id = node.node_id  # a new version of the same node
            final.refs = list(prepared.refs)
            final.evidence = _evidence(reply, prepared.turn)
            with self._lock:              # keep what was folded into the provisional node
                final = self._refold(final)
                for key in pending.overridden:        # remembered since: the newer value
                    final.state_variables.pop(key, None)
                self._dirty.discard(final.node_id)    # it is written just below
            nodes.append(final)
            node = final
            pending.usable = True
        elif getattr(reply, "meta", None) and _evidence(reply, prepared.turn):
            node.evidence = _evidence(reply, prepared.turn)       # no usable block: the provisional node gets it
            nodes.append(node)
        kept = _kept(reply, steps, self.config.turn_state_max_bytes) if error is None else None
        record = MessageRecord(self.workflow_id, self.agent_id, prepared.conversation_id, prepared.turn,
                               "assistant", raw, call_id=pending.call_id)
        record.provider = kept
        self._commit(nodes, [record])
        prepared.written_node, prepared.state_problems = node, list(parsed.problems)
        with self._lock:
            if kept and pending.exchange is not None:       # the pair of ``recent`` now holds what is kept
                for i, pair in enumerate(self.recent):
                    if pair is pending.exchange:
                        self.recent[i] = (pair[0], _assistant(pair[1].content or "", kept))
                        break
            if pending.current and prepared.conversation_id == self.conversation_id and nodes:
                self.hot = [node if n.node_id == node.node_id else n for n in self.hot]
                if node.node_id in self.graph:
                    self.graph[node.node_id] = node
                if self.head is not None and self.head.node_id == node.node_id:
                    self.head = node
                for key, entry in node.state_variables.items():
                    if entry.get("value") is None:
                        self.variables.pop(key, None)
                    else:
                        self.variables[key] = dict(entry)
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
        value_note = _is_value_note(node)
        if not value_note:
            self.head = node
            self.nodes_created += 1
        self.graph[node.node_id] = node
        for parent in node.parent_node_ids:
            self.children.setdefault(parent, set()).add(node.node_id)
        self._stored_status[node.node_id] = node.status
        if not value_note:
            self.hot.append(node)
        # A node that leaves the hot set is folded into the oldest node that stays, here and now,
        # in memory only (a cheap pure function, no write), so the notes always show the hot
        # nodes and what they absorbed.  The daemon writes the result to storage later.  Without
        # maintenance (disabled, or state held by AgentOS) the oldest hot node simply leaves the
        # notes and stays stored and searchable.
        while len(self.hot) > self.config.hot_node_cap:
            if self._merging:
                self._fold_oldest()
            else:
                self.hot.pop(0)
        for key, entry in node.state_variables.items():
            if entry.get("value") is None:
                self.variables.pop(key, None)
            else:
                self.variables[key] = dict(entry)

    def _fold_oldest(self) -> None:
        """Fold the oldest hot node into the next one, in memory.  The caller holds the lock."""
        old, target = self.hot[0], self.hot[1]
        merged = merge_into_child(old, target, self.turn, self.config.maintenance)
        self._absorbed.setdefault(target.node_id, []).append(old)
        self._absorbed.pop(old.node_id, None)             # what it absorbed is inside it now
        self._marks.append(mark_merged(old, target.node_id))
        self._dirty.discard(old.node_id)
        self._dirty.add(target.node_id)
        self._apply_fold([old], merged)

    def _refold(self, node: StateNode) -> StateNode:
        """``node`` (the final version of a turn) with what was folded into its provisional one.

        The caller holds the lock.
        """
        merged = node
        for absorbed in self._absorbed.get(node.node_id, ()):
            merged = merge_into_child(absorbed, merged, self.turn, self.config.maintenance)
        return merged

    def remember(self, key: str, value: Any, pin: bool = True) -> StateNode:
        """Record a value as a new node, pinned by default."""
        json.dumps(value)  # fail here, not on the writer thread
        store = self._get_store()
        self._register_for_maintenance(store)
        self._ensure_resumed(store)
        with self._state_write:
            return self._remember(key, value, pin)

    def _remember(self, key: str, value: Any, pin: bool) -> StateNode:
        with self._lock:
            conversation_id, turn = self.conversation_id, self.turn
            parent = self._deferred[-1] if self._deferred else self.head
            self.turn += 1
        node = StateNode(
            workflow_id=self.workflow_id, agent_id=self.agent_id,
            conversation_id=conversation_id, turn_start=turn, turn_end=turn,
            parent_node_ids=[parent.node_id] if parent is not None else [],
            topic=parent.topic if parent is not None else "",
            intent=parent.intent if parent is not None else "",
            summary="" if pin else f"Remembered {key}.")
        node.set_state(key, value, pinned=pin)
        self._commit([node], [])
        with self._lock:
            if conversation_id != self.conversation_id:
                return node
            for pending in self._pending:
                pending.overridden.add(key)
            if _is_value_note(node):            # takes no place among the notes: no need to wait
                for earlier in self._deferred:
                    earlier.state_variables.pop(key, None)
                self._adopt(node)
                return node
            if not self._pending:
                self._adopt_deferred()
                self._adopt(node)
                return node
            # A state block is still arriving.  Do not wait for it: the value counts at once,
            # the block must not overwrite it, and the node joins the graph after the turn it
            # followed is complete (so that turn is not folded away while it is unfinished).
            self._deferred.append(node)
            if value is None:
                self.variables.pop(key, None)
            else:
                self.variables[key] = dict(node.state_variables[key])
        return node

    def _adopt_deferred(self) -> None:
        """Take the remembered nodes into the graph.  The caller holds the lock."""
        deferred, self._deferred = self._deferred, []
        for node in deferred:
            self._adopt(node)

    # ------------------------------------------------------------------
    # Maintenance: decay, relevance and merging, run by the daemon
    # ------------------------------------------------------------------

    def _relevance(self, node: StateNode, now_turn: int) -> float:
        accessed = self._accessed.get(node.node_id)
        return relevance(node, now_turn, accessed[0] if accessed else None, self.config.maintenance)

    def _note_access(self, ids: Set[str], turn: int) -> None:
        """Retrieving a node counts as using it, which keeps it from fading."""
        if ids:
            with self._lock:
                for node_id in ids:
                    _, count = self._accessed.get(node_id, (turn, 0))
                    self._accessed[node_id] = (turn, count + 1)

    def _register_for_maintenance(self, store: MemoryStore) -> None:
        if self._registered or self._maintenance_closed or not self.config.maintenance.enabled:
            return
        self._registered = True
        if getattr(store.backend, "owns_maintenance", False):
            return  # the state service (AgentOS) maintains its own state
        self._merging = True
        MaintenanceDaemon.instance().register(self)

    def stop_maintenance(self) -> None:
        """Take this agent off the daemon; a pass that is running finishes first."""
        self._maintenance_closed = True
        MaintenanceDaemon.instance().unregister(self)
        with self._maintain_lock:
            try:                                   # leave storage as the notes were
                self._persist_folds(self._get_store())
            except Exception as exc:
                logger.debug("Folds could not be written at close: %s", exc)

    def maintain_if_due(self) -> None:
        """Called by the daemon: run a pass if enough turns have gone by.  Never blocks a send."""
        config = self.config.maintenance
        if self._maintenance_closed or not config.enabled:
            return
        with self._lock:
            # nodes folded in memory and waiting to be written, and any left over beyond the cap
            turns = sum(1 for n in self.graph.values() if not _is_value_note(n))
            behind = len(self._marks) + max(0, turns - self.config.hot_node_cap)
            # Normally a pass waits until no send is in its critical part.  An agent that is
            # called back to back would never get one, so when far behind it goes ahead
            # (each step still lets a running send finish first).
            due = (behind >= config.min_new_turns and not self._busy) \
                or behind >= 10 * config.min_new_turns
        if due and self._maintain_lock.acquire(blocking=False):
            try:
                self._maintain(self._get_store(), config)
            finally:
                self._maintain_lock.release()

    def maintain(self) -> Dict[str, Any]:
        """Run one maintenance pass now and say what it did (``Workflow.run_maintenance``)."""
        self.wait_pending()
        store = self._get_store()
        if getattr(store.backend, "owns_maintenance", False):
            return {"skipped": "the state service maintains its own state"}
        with self._maintain_lock:
            return self._maintain(store, self.config.maintenance)

    def _maintain(self, store: MemoryStore, config: MaintenanceConfig) -> Dict[str, Any]:
        """Write the folds to storage (and fold any node that is still beyond the hot set)."""
        result: Dict[str, Any] = {"merged": 0, "hot": 0}
        try:
            self._wait_until_idle()                            # a send in its critical part goes first
            result["merged"] = self._persist_folds(store) + self._fold_departed(store, config)
            with self._lock:
                result["hot"] = len(self.hot)
            self._wait_until_idle()
            self._persist_relevance(store, self.turn)
        except Exception as exc:  # maintenance is optional; a failed pass changes nothing it did not finish
            logger.debug("Memory maintenance of agent %r stopped: %s", self.agent_id, exc)
        return result

    def persist_folds(self) -> int:
        """Write the folds that are only in memory so far; returns how many nodes were folded."""
        with self._maintain_lock:
            return self._persist_folds(self._get_store())

    def _persist_folds(self, store: MemoryStore) -> int:
        """One transaction: the folded nodes as ``merged``, and the nodes that absorbed them.

        The foreground has already folded them in memory (so the notes are right at once); this
        only makes storage agree.  A node whose state block is still arriving is left for the
        next pass.  Nodes are append-only: each is written as a new version.
        """
        with self._lock:
            if not self._marks and not self._dirty:
                return 0
            conversation_id = self.conversation_id
            pending_ids = {p.node.node_id for p in self._pending}
            marks = list(self._marks)
            dirty = [self.graph[i] for i in self._dirty if i in self.graph and i not in pending_ids]
        # Written without the lock: a slow disk must not hold up the agent.  The order of the
        # writes stays right because only one pass writes at a time (``_maintain_lock``) and
        # whatever is folded meanwhile is written by a later one.
        try:
            store.commit(nodes=marks + dirty)                  # one transaction
        except Exception as exc:
            logger.debug("A merge could not be stored: %s", exc)
            return 0
        with self._lock:
            if conversation_id == self.conversation_id:
                written = {id(n) for n in marks}
                self._marks = [n for n in self._marks if id(n) not in written]
                for node in dirty:
                    if self.graph.get(node.node_id) is node:   # not folded into again since
                        self._dirty.discard(node.node_id)
        return len(marks)

    def _fold_departed(self, store: MemoryStore, config: MaintenanceConfig) -> int:
        """One transaction: every node older than the hot set is merged into its oldest node.

        The nodes are folded oldest first, so a chain collapses into the one node that stays;
        only that node gets a new version (with what the others held), and each folded node gets
        a new version marked ``merged``.  Nothing is deleted.  The newest node and a node whose
        state block is still arriving are never rewritten.  As in :meth:`_persist_folds` the
        write is made without the lock, and memory changes only if the write succeeded.
        """
        with self._lock:
            conversation_id, now = self.conversation_id, self.turn
            ordered = sorted(self.graph.values(), key=lambda n: (n.turn_end, n.seq))
            cap = self.config.hot_node_cap
            turns = [i for i, n in enumerate(ordered) if not _is_value_note(n)]
            if len(turns) <= cap:
                return 0
            # What is older than the oldest turn that stays is folded into it, value notes too.
            first_kept = turns[-cap]
            departed, target = ordered[:first_kept], ordered[first_kept]
            if not departed:
                return 0
            pending_ids = {p.node.node_id for p in self._pending}
            if target.node_id in pending_ids or any(n.node_id in pending_ids for n in departed):
                return 0                                       # try again when the block has arrived
        merged = departed[0]                                   # each step folds into the next node
        for following in departed[1:] + [target]:
            merged = merge_into_child(merged, following, now, config)
        marked = [mark_merged(old, target.node_id) for old in departed]
        try:
            store.commit(nodes=marked + [merged])              # one transaction
        except Exception as exc:
            logger.debug("A merge could not be stored: %s", exc)
            return 0
        with self._lock:
            if conversation_id != self.conversation_id:
                return len(departed)
            if self.graph.get(target.node_id) is target:
                self._apply_fold(departed, merged)
                self._dirty.discard(merged.node_id)            # it was written with the merge
            else:
                # A send folded the target into a newer node while it was being written: what
                # was just merged into it moves on to that node, which a later pass writes.
                holders = {m.node_id: m.merged_into for m in self._marks}
                holder = target.node_id
                while holder not in self.graph or holder == target.node_id:
                    holder = holders.get(holder)
                    if holder is None:
                        return len(departed)
                moved = merge_into_child(merged, self.graph[holder], self.turn, config)
                self._apply_fold(departed + [merged], moved)
                self._dirty.add(holder)
            for old in departed:
                self._absorbed.pop(old.node_id, None)
                self._dirty.discard(old.node_id)
        return len(departed)

    def _apply_fold(self, departed: List[StateNode], merged: StateNode) -> None:
        """Bring the in-memory graph in line with a merge that has been committed."""
        child_id = merged.node_id
        gone = {n.node_id for n in departed}
        for old in departed:
            self.graph.pop(old.node_id, None)
            self.children.pop(old.node_id, None)
            self._stored_status.pop(old.node_id, None)
            if old.node_id in self._accessed:
                turn, count = self._accessed.pop(old.node_id)
                other = self._accessed.get(child_id, (turn, 0))
                self._accessed[child_id] = (max(turn, other[0]), count + other[1])
        self.graph[child_id] = merged
        for parent in merged.parent_node_ids:
            if parent in self.children:
                self.children[parent] -= gone
            if parent in self.graph:
                self.children.setdefault(parent, set()).add(child_id)
        for kids in self.children.values():
            kids -= gone
        if self.head is not None and self.head.node_id == child_id:
            self.head = merged
        self.hot = [merged if n.node_id == child_id else n for n in self.hot
                    if n.node_id not in gone]
        self._stored_status[child_id] = merged.status

    def _persist_relevance(self, store: MemoryStore, now: int) -> None:
        backend = store.backend
        self._passes += 1
        if not hasattr(backend, "set_relevance") or self._passes % 5 != 1:
            return  # derived data that nothing reads while the app runs: write it now and then
        with self._lock:
            rows, wanted = [], {}
            for node in self.graph.values():
                turn, count = self._accessed.get(node.node_id, (None, 0))
                score = round(self._relevance(node, now), 2)
                wanted[node.node_id] = (score, turn, count)
                if self._persisted.get(node.node_id) != wanted[node.node_id]:
                    rows.append((self.workflow_id, self.agent_id, node.node_id, score, turn, count))
        if rows:                                               # only what has changed
            backend.set_relevance(rows)
            self._persisted.update({r[2]: wanted[r[2]] for r in rows})

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def window(self) -> List[Message]:
        """The recent raw turns, as sent to the model."""
        with self._lock:
            return [m for pair in self.recent for m in pair]

    def history(self) -> List[Message]:
        """This conversation's user and assistant messages, from the stored record."""
        store = self._get_store()
        self._ensure_resumed(store)
        self.wait_pending()
        with self._lock:
            conversation_id = self.conversation_id
        records = store.get_messages(
            self.workflow_id, self.agent_id, conversation_id=conversation_id)
        # A turn shows once it has a reply.  An input that was stored but never answered (a call
        # that failed, or a stop in the middle of it) is kept in the store, not in the history.
        answered = {m.turn for m in records if m.role == "assistant"}
        failed = {m.turn for m in records if m.role == "turn_failed"}
        return [
            Message(role=m.role,
                    content=strip_control_blocks(m.content) if m.role == "assistant" and m.content
                    else m.content,
                    call_id=m.call_id)
            for m in records
            if m.role in ("user", "assistant") and m.turn in answered and m.turn not in failed
        ]

    def _count_block(self, parsed: Any) -> None:
        with self._lock:
            self._health["turns"] += 1
            self._health["blocks_usable" if parsed.delta is not None else "blocks_unusable"] += 1
            self._problems.extend(parsed.problems)

    def health(self) -> Dict[str, Any]:
        """What this agent's memory shortened, ignored or could not keep, since it was created.

        ``pinned_values_cut``, ``ledger_statements_cut`` and ``ledger_statements_dropped`` describe
        the latest prompt; ``blocks_unusable`` counts replies whose state block was missing or
        was ignored (``last_problems`` says why); ``embedding`` is the state of background
        embedding; ``vector_fallbacks`` counts the searches of the whole store that were answered
        from keywords only because the vector search was busy, too slow or failed.  Nothing in it is a failure of a call: each is a limit reached.
        """
        with self._lock:
            report = dict(self._health)
            report["last_problems"] = list(self._problems)
        report["token_budget"] = self.config.token_budget
        report["pinned_over_budget"] = report["pinned_tokens"] > self.config.token_budget
        report["ledger_complete"] = self.ledger_complete
        try:
            store = self._get_store()
            report["embedding"] = store.embedding_status()
            report["vector_fallbacks"] = store.vector_fallbacks()
        except Exception:
            report["embedding"] = None
            report.setdefault("vector_fallbacks", None)
        return report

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
