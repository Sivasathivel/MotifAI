"""Workflow orchestration for motif-ai.

The intended usage pattern is to **subclass** :class:`Workflow` and define
agents and services as instance attributes inside ``__init__``.  The base
class handles all state management automatically — conversation history,
profiling metrics, and epistemic beliefs are available without any extra
wiring::

    from motif_ai.core.workflow import Workflow
    from motif_ai.core.nodes import AgentNode
    from motif_ai.core.llm import CustomLLM

    class Planner(Workflow):
        def __init__(self):
            super().__init__("planner", enable_profiling=True)
            self.analyst = AgentNode(self, "Analyst", role="analyse tasks", llm=...)
            self.executor = AgentNode(self, "Executor", role="execute plans", llm=...)

        def run(self, task: str) -> str:
            plan = self.send("Analyst", task)
            # update workflow-level belief after each step
            self.beliefs.observe("last_plan", plan.content, confidence=0.95)
            result = self.send("Executor", plan.content)
            return result.content

Each :class:`~motif_ai.core.nodes.AgentNode` created with ``self`` as the
first argument registers automatically.  The workflow exposes:

* ``self.beliefs`` — a :class:`~motif_ai.core.belief.BeliefState` shared
  across the entire workflow (environment / world observations).
* Per-agent belief states accessible via :meth:`get_agent_belief` — each
  agent independently tracks what it believes about the world and other agents.
* Conversation history via :meth:`get_history`.
* Profiling metrics via :meth:`get_profile`.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
import os
import queue
import collections
import threading
import time
import tracemalloc
import weakref
from dataclasses import replace
from typing import Any, AsyncIterator, Dict, Generator, List, Optional, Sequence, Tuple

from motif_ai.core.agent_fifo import (AgentFifo, acquire_turn, acquire_turn_async, agent_turn,
                                      agent_turn_async, mark_inside)
from motif_ai.core.executor import offload, offload_model
from motif_ai.core import memory as memory_module
from motif_ai.core import guardrails as _guardrails
from motif_ai.core import pauses as _pauses
from motif_ai.core import policy as _policy
from motif_ai import events as _events
from motif_ai.core import tool_runtime
from motif_ai.core.exceptions import IncompleteReplyError
from motif_ai.core.agent_memory import (
    DEFAULT_MEMORY,
    AgentMemory,
    MemoryConfig,
    PreparedTurn,
    WorkflowGraph,
)
from motif_ai.core.context import next_episode_tag
from motif_ai.core import instances as _instances
from motif_ai.core.providers import structured as _structured
from motif_ai.core.providers.base import MediaDelta, current_structured, structured_scope as _structured_scope
from motif_ai.core.providers.media import marker_suffix, prepare_parts, summaries
from motif_ai.core.exceptions import StructuredOutputError as _StructuredOutputError
from motif_ai.core.replay_hook import Live, current_replayer
from motif_ai.core.datadir import workflow_db_path
from motif_ai.core.journal import MemoryInUseError
from motif_ai.core.maintenance import MaintenanceDaemon
from motif_ai.core.state_protocol import parse_recall_request, strip_control_blocks
from motif_ai.core.streaming import STATE_OPEN, STEP_BREAK, FinalReply, StreamedReply
from motif_ai.core.memory import MemoryStore, StateNode
from motif_ai.core.belief import BeliefState
from motif_ai.core.nodes import BaseNode, AgentNode, ServiceNode
from motif_ai.core.llm import Message
from motif_ai.core.exceptions import (
    AgentNotFoundError,
    AgentRegistrationError,
    MemoryStoreError,
    WorkflowError,
)
from motif_ai.core.provenance_sink import (
    CpuAccount, cpu_timed, current_sink, mark_returned, op_begin, op_end, op_input, op_media, op_prepared,
    op_state_stored, store_opened, workflow_label)
from motif_ai.core.observability import (
    bind_call,
    call_context,
    ObservabilityHook,
    AgentCallStart,
    AgentCallEnd,
    AgentCallError,
    AgentStateStored,
    component_trace_id,
    new_span_id,
    _safe_emit,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

class AgentState:
    """Runtime state for a single agent managed by a :class:`Workflow`.

    Holds the full conversation history, per-call profiling metrics, and an
    independent :class:`~motif_ai.core.belief.BeliefState` for this agent.
    Users never instantiate this directly — the workflow creates and owns it.

    Attributes
    ----------
    agent:
        The :class:`~motif_ai.core.nodes.AgentNode` this state belongs to.
    history:
        Ordered list of :class:`~motif_ai.core.llm.Message` objects for this
        agent.  With memory off it is the full conversation.  With memory on
        (the default) it holds only the recent turns sent to the model; the
        full record is in the memory store (see :meth:`Workflow.get_history`).
    memory:
        The agent's :class:`~motif_ai.core.agent_memory.AgentMemory`, or
        ``None`` when the workflow runs with ``memory=None``.
    call_count:
        Number of times this agent has been invoked.
    total_latency:
        Cumulative wall-clock inference time in seconds.
    total_memory:
        Cumulative memory delta across all calls in bytes.  It is measured with
        ``tracemalloc`` and so covers the whole process: while other calls run at the same
        time it includes their allocations too (see ``memory_scope`` in
        :meth:`Workflow.get_profile`).
    belief:
        The agent's private :class:`~motif_ai.core.belief.BeliefState` —
        what this agent believes about the world and other agents.
    """

    def __init__(self, agent: AgentNode) -> None:
        self.agent = agent
        self.memory: Optional[AgentMemory] = None
        self.history: List[Message] = []
        self.call_count: int = 0
        self.total_latency: float = 0.0
        self.total_memory: float = 0.0
        self.belief: BeliefState = BeliefState()
        self._counters_lock = threading.Lock()      # BUG-3: calls of one agent may overlap
        self.fifo = AgentFifo(agent.name)           # turns of this agent, in issue order (runtime)

    def record_response(self, response: Message, latency: float, memory: float) -> None:
        with self._counters_lock:
            # Media goes with the turn it was sent in (and the reply to it): history keeps the words.
            self.history[:] = [replace(m, parts=None) if m.parts else m for m in self.history]
            self.history.append(replace(response, parts=None) if response.parts else response)
            self.call_count += 1
            self.total_latency += latency
            self.total_memory += memory

    def counters(self) -> Tuple[int, float, float]:
        """``(call_count, total_latency, total_memory)`` read together, so they agree."""
        with self._counters_lock:
            return self.call_count, self.total_latency, self.total_memory

    def clear_history(self) -> None:
        self.history.clear()


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------

def _streams(state: "AgentState") -> bool:
    """Whether an agent's reply is read as it is written (its model can stream and the agent is
    not ``buffered``); otherwise a stream is one send whose whole reply is yielded at once."""
    return state.agent.streams_replies and state.agent.response_mode != "buffered"


def _step_kw(agent: Any) -> Dict[str, Any]:
    """``stream_execute`` tells the steps of a tool loop apart with ``STEP_BREAK`` when asked."""
    return {"steps": True} if (agent.toolset or agent.hosted_tools) else {}


def _with(media: Optional[List[Any]]) -> Dict[str, Any]:
    """The keyword a replayer is given when a call has media (a replayer written before media is not)."""
    return {"parts": media} if media else {}


def _unanswer(state: "AgentState", user_input: str) -> None:
    """A call without memory failed: take its question out of the history, so that the next
    call does not see two questions in a row."""
    last = state.history[-1] if state.history else None
    if last is not None and last.role == "user" and last.content == user_input:
        state.history.pop()


def _usage(call) -> Dict[str, int]:
    """What the model requests and tool calls of ``call`` have used so far."""
    if call is None:
        return {}
    return {"prompt_tokens": call.prompt_tokens, "completion_tokens": call.completion_tokens,
            "llm_calls": call.llm_calls, "tool_calls": call.tool_calls}


def _whole_reply(error: IncompleteReplyError) -> Message:
    """A cut reply of an agent with memory: if the limit fell inside the state block, what the
    user sees is complete.  Otherwise raise, with the visible text only."""
    if STATE_OPEN in error.partial:
        return Message(role="assistant", content=error.partial)
    error.partial = strip_control_blocks(error.partial)
    raise error


def _execute(agent: AgentNode, **kwargs: Any) -> Message:
    try:
        if getattr(agent, "toolset", None):     # the same tool loop as send_async
            return tool_runtime.run_sync(agent.execute_async(**kwargs))
        for unused in ("transcript", "tool_journal"):
            kwargs.pop(unused, None)
        return agent.execute(**kwargs)
    except IncompleteReplyError as exc:
        return _whole_reply(exc)


async def _execute_async(agent: AgentNode, **kwargs: Any) -> Message:
    try:
        return await agent.execute_async(**kwargs)
    except IncompleteReplyError as exc:
        return _whole_reply(exc)


def _made(reply: Any) -> Optional[List[Any]]:
    """The media a finished reply holds (``None`` for none, or no reply yet)."""
    parts = getattr(reply, "parts", None)
    return list(parts) if parts else None


def _media_pieces(message: Any):
    """A reply's media as stream events, one whole ``MediaDelta`` per part that has bytes (an address has none)."""
    for index, part in enumerate(getattr(message, "parts", None) or ()):
        if part.data is not None:
            yield MediaDelta(index, part.kind, part.mime_type or "", part.data)


def _signal(reader: Any, whole: bool):
    """What tells ``_stream`` that nothing more is coming: the visible reply is complete, or with ``whole`` (a
    reader of everything: ``stream_events``) the reader has finished."""
    return reader.when_finished if whole else reader.visible.add_done_callback


def _tapped(workflow, agent_name: str, pieces):
    """``pieces`` (a stream's generator), with each piece also reported as a ``token`` event when
    someone subscribed to them; the generator itself when no one did."""
    if not _events.wants_tokens():
        return pieces
    return _tee(workflow, agent_name, pieces)


def _tee(workflow, agent_name: str, pieces):
    try:
        while True:
            try:
                piece = next(pieces)
            except StopIteration as done:
                return done.value
            if isinstance(piece, str):                      # media and tool events are not tokens
                _events.token(workflow, agent_name, piece)
            yield piece
    finally:
        pieces.close()


def _run_in(context, iterator):
    """Iterate ``iterator`` inside ``context``, without binding anything in the caller's own."""
    while True:
        try:
            piece = context.run(next, iterator)
        except StopIteration:
            return
        yield piece


async def _off_loop(function, *args):
    """Run memory work (storage writes, a search) in a thread, so that a slow disk does not
    freeze the event loop.  It runs to the end even if the caller is cancelled meanwhile."""
    return await asyncio.shield(offload(function, *args))


def _load_embedder() -> None:
    try:
        memory_module.default_embedder()
    except Exception:       # reported by the memory store, where memory is first needed
        pass


class Workflow:
    """Base class for all motif-ai agentic workflows.

    Subclass this to define your workflow.  Every
    :class:`~motif_ai.core.nodes.AgentNode` constructed with ``self`` as
    its first argument registers automatically — no manual bookkeeping needed.

    Parameters
    ----------
    name:
        Human-readable identifier for the workflow.
    enable_profiling:
        When ``True``, wall-clock latency and memory delta are recorded for
        every agent call and exposed via :meth:`get_profile`.
    observability:
        Optional hook that receives call events.
    memory:
        A :class:`~motif_ai.core.agent_memory.MemoryConfig`.  On by default.
        Each agent then sends the model a small context (its memory notes, the
        last few turns and your input) instead of the whole conversation, and
        every reply ends with a state block that the workflow reads and removes.
        Pass ``memory=None`` to turn this off: the full history is sent, nothing
        is added to the prompt and nothing is parsed.  Memory kept by the SDK is
        durable: it survives a crash or a restart, and the agents carry on where they were
        (``MemoryConfig(durable=False)`` keeps it in the process only).

    Built-in state (available to all subclasses)
    --------------------------------------------
    ``self.beliefs`` : :class:`~motif_ai.core.belief.BeliefState`
        Workflow-level shared beliefs — observations about the environment
        that span all agents (e.g. current negotiation terms, round number).
    ``self.state`` : dict
        General-purpose key/value store for workflow-level variables.
    ``self.agent_states`` : dict
        Maps agent name → :class:`AgentState`.  Each entry carries its own
        :class:`~motif_ai.core.belief.BeliefState` in addition to history
        and profiling counters.

    Example
    -------
    ::

        class NegotiatorWorkflow(Workflow):
            def __init__(self, llm):
                super().__init__("negotiator")
                self.strategist = AgentNode(self, "Strategist",
                                            role="trade negotiation strategist",
                                            llm=llm)
                self.analyst = AgentNode(self, "Analyst",
                                         role="economic data analyst",
                                         llm=llm)

            def negotiate(self, proposal: str) -> str:
                analysis = self.send("Analyst", proposal)
                self.beliefs.observe("last_proposal", proposal, confidence=1.0)
                response = self.send("Strategist", analysis.content)
                return response.content
    """

    _late_media_warned = False       # the first late-media warning of this workflow has been logged

    def __init__(
        self,
        name: str,
        enable_profiling: bool = False,
        observability: Optional[ObservabilityHook] = None,
        memory: Optional[MemoryConfig] = DEFAULT_MEMORY,
        instance: Any = None,
        reuse: bool = True,
        guardrails: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.name = name
        #: Guardrails of every agent of this workflow (see ``motif_ai.core.guardrails``).
        self._guardrails = _guardrails.Declared(guardrails, "workflow") if guardrails else None
        # MEMCHG-2: workflows of one name may coexist.  They share the store of the name and keep
        # their conversations apart under ``workflow_id``; ``reuse=False`` gives this one a file
        # of its own.
        self._lease = _instances.claim(
            name, instance, track=memory is not None and (memory.durable or memory.store is not None))
        self.instance = self._lease.instance
        self.workflow_id: str = self._lease.workflow_id
        self._reuse = bool(reuse)
        weakref.finalize(self, self._lease.release_from_collector, _close_abandoned)
        self.memory_config: Optional[MemoryConfig] = memory
        self._shared_graph = WorkflowGraph(name, "workflow")
        self._agent_graphs: Dict[str, WorkflowGraph] = {}
        self._memory_store: Optional[MemoryStore] = None
        self._owns_memory_store = False
        self._memory_store_lock = threading.Lock()
        self.nodes: Dict[str, BaseNode] = {}
        self.root: Optional[BaseNode] = None
        self.state: Dict[str, Any] = {}
        self.profile_data: Dict[str, Dict[str, Any]] = {}
        self._profile_lock = threading.Lock()       # BUG-3: guards profile_data and _profiled
        self._profiled: set = set()                 # calls being profiled right now
        self.agent_states: Dict[str, AgentState] = {}

        # workflow-level shared belief state (environment / world observations)
        self.beliefs: BeliefState = BeliefState()

        self.enable_profiling = enable_profiling
        self._tracing = _TracingHold() if enable_profiling else None

        # Observability — stable trace ID for this workflow instance's lifetime
        self._observability: Optional[ObservabilityHook] = observability
        self.trace_id: str = component_trace_id()

        # Load the embedding model now, in the background, not in the first send().
        if memory is not None and memory.store is None \
                and not os.getenv("MOTIF_AGENTOS_EMBEDDER_BACKEND"):
            threading.Thread(target=_load_embedder, name="motif-load-embedder").start()

    # ------------------------------------------------------------------
    # Node registration
    # ------------------------------------------------------------------

    def add_node(self, node: BaseNode, parent_name: Optional[str] = None) -> None:
        """Register a generic node in the workflow graph.

        Nodes created with ``workflow=self`` register automatically; call this
        method only for subclasses or dynamic construction.

        Parameters
        ----------
        node:
            The node to register.
        parent_name:
            If given, the node is appended as a child of the named parent.
            When omitted, the node becomes the root if none exists yet.
        """
        if node.name in self.nodes:
            raise ValueError(f"Node '{node.name}' is already registered in workflow '{self.name}'.")
        self.nodes[node.name] = node
        node.workflow = self
        if parent_name:
            parent = self.nodes.get(parent_name)
            if parent is None:
                raise ValueError(f"Parent node '{parent_name}' not found in workflow '{self.name}'.")
            parent.add_child(node)
        elif self.root is None:
            self.root = node

    # ------------------------------------------------------------------
    # Agent registration
    # ------------------------------------------------------------------

    def add_agent(self, agent: AgentNode) -> None:
        """Register an :class:`~motif_ai.core.nodes.AgentNode`.

        Called automatically when an ``AgentNode`` is constructed with this
        workflow.  Each agent receives its own :class:`AgentState` (including
        an independent :class:`~motif_ai.core.belief.BeliefState`).

        Raises
        ------
        AgentRegistrationError
            If an agent with the same name is already registered.
        """
        if agent.name in self.agent_states:
            raise AgentRegistrationError(agent.name, self.name)
        state = AgentState(agent)
        if self.memory_config is not None:
            scope = getattr(agent, "graph", None) or self.memory_config.graph
            if scope == "workflow":
                graph = self._shared_graph
            else:
                graph = self._agent_graphs[agent.name] = WorkflowGraph(self.name, "agent")
            config = self.memory_config
            if agent.ledger_statement_chars is not None:
                config = replace(config, ledger_statement_chars=agent.ledger_statement_chars)
            state.memory = AgentMemory(self.workflow_id, agent.name, self._get_memory_store,
                                       config, graph)
        self.agent_states[agent.name] = state

    # ------------------------------------------------------------------
    # Memory store
    # ------------------------------------------------------------------

    def _get_memory_store(self) -> MemoryStore:
        """The workflow's store, created on first use.

        Created late so that building a workflow stays fast and a store that cannot
        start (for example a missing embedding model) is reported where memory is first
        needed.  Shared by all agents of the workflow, and by the other workflows of the same
        name (MEMCHG-2) unless this one was made with ``reuse=False``.
        """
        with self._memory_store_lock:
            if self._memory_store is None:
                config = self.memory_config
                replayer = current_replayer()
                if config.store is not None:
                    # A replay writes to a copy of the memory it was given, never to it.
                    store = config.store if replayer is None \
                        else replayer.fork_store(self, config.store, close_source=False)
                    store_opened(self, store)
                    self._memory_store = store
                    store.attach_daemon(MaintenanceDaemon.instance())
                else:
                    store = self._open_store(config)
                    store_opened(self, store)
                    self._memory_store = store
                    self._owns_memory_store = True
                    store.attach_daemon(MaintenanceDaemon.instance())
            return self._memory_store

    def _open_store(self, config: MemoryConfig) -> MemoryStore:
        shared = config.durable and self._reuse
        signature = (config.durable, config.require_vectors, config.vector_timeout, config.retry,
                     config.fsync, config.embedding_queue_size, config.embedding_retries)

        def make() -> MemoryStore:
            try:
                if config.durable:
                    path = workflow_db_path(self.name, None if self._reuse else self.instance)
                else:
                    path = ":memory:"
                source = MemoryStore(
                    path,
                    require_vectors=config.require_vectors,
                    vector_timeout=config.vector_timeout,
                    retry=config.retry,
                    journal="auto" if config.durable else False,
                    fsync=config.fsync,
                    embedding_queue_size=config.embedding_queue_size,
                    embedding_retries=config.embedding_retries,
                )
                replayer = current_replayer()
                if replayer is None:
                    return source
                if not config.durable:
                    replayer.check_ephemeral(self)     # memory that lives in memory is its own
                    return source
                return replayer.fork_store(self, source, close_source=True)
            except MemoryInUseError as exc:
                raise MemoryStoreError(
                    f"The memory of workflow {self.name!r} is already open (in another "
                    "process).  Close that workflow first, give this one another name, or use "
                    "MemoryConfig(durable=False) for memory that ends with the process.") from exc

        return _instances.store_for(self._lease, signature, shared, make)

    @property
    def memory_store(self) -> MemoryStore:
        """The :class:`~motif_ai.core.memory.MemoryStore` behind this workflow's memory
        (created now if it does not exist yet).  Raises if memory is off."""
        if self.memory_config is None:
            raise WorkflowError(f"Workflow '{self.name}' was created with memory=None.")
        return self._get_memory_store()

    def remember(self, agent_name: str, key: str, value: Any, pin: bool = True) -> StateNode:
        """Store a value in an agent's memory, pinned by default so it never fades.

        The value is added as a new node (nodes are append-only) and is shown to the
        agent in every following turn while pinned.
        """
        state = self._get_agent_state(agent_name)
        if state.memory is None:
            raise WorkflowError(
                f"Workflow '{self.name}' was created with memory=None; nothing to remember into.")
        return state.memory.remember(key, value, pin)

    def memory_health(self, agent_name: Optional[str] = None) -> Dict[str, Any]:
        """What the memory of an agent (or of every agent) shortened, ignored or could not keep:
        pinned values cut to fit, user statements the ledger cut or dropped, replies whose state
        block was unusable, and the embedding queue.  See ``AgentMemory.health``."""
        names = [agent_name] if agent_name else list(self.agent_states)
        report: Dict[str, Any] = {}
        for name in names:
            state = self._get_agent_state(name)
            if state.memory is None:
                raise WorkflowError(f"Workflow '{self.name}' was created with memory=None.")
            report[name] = state.memory.health()
        return report[agent_name] if agent_name else report

    def memory_graph(self, agent_name: Optional[str] = None) -> WorkflowGraph:
        """The state graph an agent is in (``MemoryConfig.graph``).

        With ``graph="workflow"`` (the default) this is the one graph all agents share, whatever
        the name; with ``"agent"`` each agent has its own, and a name is required.  An
        ``AgentNode(..., graph=...)`` overrides this for that agent: naming it gives its own
        graph.
        """
        if self.memory_config is None:
            raise WorkflowError(f"Workflow '{self.name}' was created with memory=None.")
        state = self.agent_states.get(agent_name) if agent_name is not None else None
        if state is not None and state.memory is not None:
            return state.memory.shared_graph        # the graph this agent is actually in
        if self.memory_config.graph == "workflow":
            return self._shared_graph
        raise WorkflowError("Name an agent: this workflow keeps one state graph per agent.")

    def run_maintenance(self, agent_name: Optional[str] = None) -> Dict[str, Any]:
        """Run memory maintenance now, for one agent or all, and return what each pass did.

        Maintenance (decay of beliefs, merging nodes that left the hot set) normally runs on its own,
        on one background thread for all agents of all workflows.  This runs it on the calling
        thread, for example before a snapshot or in a test.  It does nothing for agents whose
        state is held by AgentOS.
        """
        names = [agent_name] if agent_name else list(self.agent_states)
        report: Dict[str, Any] = {}
        for name in names:
            state = self._get_agent_state(name)
            if state.memory is not None:
                report[name] = state.memory.maintain()
        if self._memory_store is not None:
            self._memory_store.flush()
        return report

    def latest_node(self, agent_name: str) -> Optional[Dict[str, str]]:
        """A reference to an agent's newest node, to pass in ``send(..., refs=[...])`` to another
        agent; ``None`` if it has none yet.  It points to the node as it is now (a state block
        that is still arriving is not waited for)."""
        state = self._get_agent_state(agent_name)
        if state.memory is None:
            raise WorkflowError(f"Workflow '{self.name}' was created with memory=None.")
        return state.memory.latest_ref()

    def _expand_refs(self, refs: Optional[Sequence[Any]]) -> List[Dict[str, str]]:
        """References as ``{"agent_id", "node_id"}``: an agent's name means its newest node, a
        node stands for itself."""
        expanded: List[Dict[str, str]] = []
        for ref in refs or ():
            if isinstance(ref, str):
                state = self._get_agent_state(ref)
                if state.memory is None:
                    raise WorkflowError(f"Workflow '{self.name}' was created with memory=None.")
                newest = state.memory.newest_refs()
                if not newest:
                    raise WorkflowError(f"Agent {ref!r} has no notes yet to refer to.")
                expanded.extend(newest)
                continue
            elif isinstance(ref, StateNode):
                ref = {"agent_id": ref.agent_id, "node_id": ref.node_id}
            elif not (isinstance(ref, dict) and "node_id" in ref):
                raise WorkflowError(
                    "A reference is an agent name, a node, or {'agent_id': ..., 'node_id': ...}.")
            expanded.append(ref)
        return expanded

    def get_memory_state(self, agent_name: str) -> Dict[str, Any]:
        """The latest state variables and beliefs of an agent, from the memory store."""
        state = self._get_agent_state(agent_name)
        if state.memory is None:
            raise WorkflowError(f"Workflow '{self.name}' was created with memory=None.")
        return self._get_memory_store().current_state(self.workflow_id, agent_name)

    # ------------------------------------------------------------------
    # Messaging
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Guardrails (motif_ai.core.guardrails): one attribute read when none are declared
    # ------------------------------------------------------------------

    def _guard_list(self, state: "AgentState", phase: str):
        agent_declared = getattr(state.agent, "_guardrails", None)
        if (agent_declared is None and self._guardrails is None and not _guardrails.active()
                and not _pauses.active()):
            return ()
        return _guardrails.chain(phase, self._guardrails, agent_declared,
                                 _pauses.for_agent(self.name, state.agent.name))

    def _streams(self, state: "AgentState") -> bool:
        """:func:`_streams`, and the agent has no output guardrail (a reply is released only after
        it passed, FR-GRD-03)."""
        return _streams(state) and not self._guard_list(state, "output")

    def _early(self, state: "AgentState") -> bool:
        return state.agent.can_stream and not self._guard_list(state, "output")

    def _guard_failed(self, op, call, agent_name, span_id, parent_span_id, start, exc) -> None:
        """A guardrail ended a call before the model was asked: close its op and span."""
        op_end(op, self, None, None, call, exc)
        if self._observability:
            _safe_emit(self._observability, AgentCallError(
                trace_id=self.trace_id, span_id=span_id, parent_span_id=parent_span_id,
                workflow_name=self.name, agent_name=agent_name, latency_s=time.time() - start,
                error_type=type(exc).__name__, error_message=str(exc)))

    @staticmethod
    def _guarded_reply(response: Message, new_visible: str) -> Message:
        if new_visible != _guardrails.visible(response.content):
            response.content = _guardrails.with_visible(response.content or "", new_visible)
        return response

    def send(
        self,
        agent_name: str,
        user_input: str,
        _parent_span_id: str = "",
        *,
        refs: Optional[Sequence[Any]] = None,
        schema: Any = None,
        parts: Optional[Sequence[Any]] = None,
    ) -> Message:
        """Send a message to a named agent and return the reply.

        Conversation history is maintained automatically.

        Parameters
        ----------
        agent_name:
            Name of a registered :class:`~motif_ai.core.nodes.AgentNode`.
        user_input:
            The user-turn text to send.
        refs:
            Notes of other agents of this workflow to put in front of this agent for this turn:
            an agent's name (its newest note), a node from :meth:`latest_node`, or a
            ``StateNode``.  They are shown in their own section, always, and count against the
            memory budget.  Only within one workflow.
        parts:
            Pictures, documents, sound or video that go with this message
            (:class:`~motif_ai.core.providers.media.MediaPart`, e.g. ``ImagePart.from_file("a.png")``),
            the same for every provider.  They go to the model with this turn only; the agent's memory
            and history keep your words and a one-line marker (``[image: a.png, 41 KB]``).  Media the
            model makes is in ``reply.parts``.  See ``motif_ai.core.providers.media``.
        schema:
            A Pydantic model class or a JSON Schema dict: the reply is then an object of it,
            validated and returned as ``Message.parsed`` (``content`` holds the JSON text).  One
            repair attempt on a bad reply, then :class:`~motif_ai.core.exceptions.StructuredOutputError`.
            The repair is a second turn of the conversation.  See
            ``motif_ai.core.providers.structured``.
        """
        parts = prepare_parts(parts)
        if schema is not None:
            return self._send_structured(agent_name, user_input, _parent_span_id, refs, schema, parts)
        # In a context of its own: what is bound for this call (see observability.bind_call)
        # does not leak into the caller's.
        response = contextvars.copy_context().run(
            self._send_in_turn, agent_name, user_input, _parent_span_id, refs, parts)
        mark_returned(getattr(response, "call_id", None))     # in the caller's context
        return response

    def _send_in_turn(self, agent_name: str, user_input: str, _parent_span_id: str,
                      refs: Optional[Sequence[Any]], media: Optional[List[Any]] = None) -> Message:
        """:meth:`_send` in this agent's turn (a no-op unless the runtime orders turns)."""
        with agent_turn(self._get_agent_state(agent_name).fifo):
            replayer = current_replayer()
            if replayer is not None:             # a replay: answered from the record, or live
                answer = replayer.answer(self, "send", agent_name, user_input, **_with(media))
                if not isinstance(answer, Live):
                    return answer
                user_input = answer.user_input
            return self._send(agent_name, user_input, _parent_span_id, refs, media)

    def _send(self, agent_name: str, user_input: str, _parent_span_id: str,
              refs: Optional[Sequence[Any]], media: Optional[List[Any]] = None) -> Message:
        state = self._get_agent_state(agent_name)
        refs = self._expand_refs(refs) if refs else None
        tag = next_episode_tag() if state.memory is not None else None
        if tag is not None:
            # Inside an episode round that is being run again after a restart: this call was
            # answered before, so the stored reply is the answer (the model is not called twice).
            stored = state.memory.tagged_reply(tag)
            if stored is not None:
                return Message(role="assistant", content=stored)
        if _policy.active():                  # a policy limit on turns (once per turn)
            _policy.gate_turn(self, agent_name)
        span_id = new_span_id()
        call = bind_call(self._observability, self.trace_id, span_id)
        op = op_begin(self, "send", agent_name, span_id, _parent_span_id)
        op_media(op, media)

        if self._observability:
            _safe_emit(self._observability, AgentCallStart(
                trace_id=self.trace_id,
                span_id=span_id,
                parent_span_id=_parent_span_id,
                workflow_name=self.name,
                agent_name=agent_name,
                prompt_preview=user_input[:200],
                media=summaries(media),
            ))

        in_guards = self._guard_list(state, "input")
        if in_guards:                              # before memory sees the input
            try:
                user_input = _guardrails.run_sync(in_guards, self, agent_name, "input", user_input)
            except BaseException as exc:
                self._guard_failed(op, call, agent_name, span_id, _parent_span_id, time.time(), exc)
                raise
        out_guards = self._guard_list(state, "output")
        user_input += marker_suffix(media)         # what is remembered of the media: a line of text

        prepared = None
        if state.memory is not None:
            prepared = state.memory.prepare(user_input, state.agent.system_prompt, tag, refs, media)
            op_prepared(op, prepared)
            context = prepared.context
        else:
            state.history.append(Message(role="user", content=user_input, parts=media))
            op_input(op, user_input)
            context = state.history.copy()

        snap_before = tracemalloc.take_snapshot() if self.enable_profiling else None
        probe = self._profile_begin() if self.enable_profiling else None
        start = time.time()
        early = False
        transcript: List[Message] = []
        tool_journal = None
        try:
            if prepared is not None and state.memory.config.early_return and state.agent.can_stream \
                    and current_structured() is None \
                    and not out_guards:
                response = self._stream_turn(state, agent_name, prepared, span_id, _parent_span_id, start,
                                             call)
                early = True
            elif prepared is not None:
                tool_journal = state.memory.tool_journal(prepared) if state.agent.toolset else None
                response = _execute(
                    state.agent, context=context, system_prompt=prepared.system_prompt,
                    transcript=transcript, tool_journal=tool_journal)
                response, prepared = self._recall_sync(
                    state, prepared, response, transcript, tool_journal)
            else:
                response = _execute(state.agent, context=context)
            if out_guards and not early:           # before the reply is stored as the agent's answer
                response = self._guarded_reply(response, _guardrails.run_sync(
                    out_guards, self, agent_name, "output", _guardrails.visible(response.content)))
        except Exception as exc:
            if prepared is not None:
                state.memory.fail_turn(prepared, exc)
            else:
                _unanswer(state, user_input)
            latency = time.time() - start
            op_end(op, self, None, prepared, call, exc)
            if self._observability:
                _safe_emit(self._observability, AgentCallError(
                    trace_id=self.trace_id,
                    span_id=span_id,
                    parent_span_id=_parent_span_id,
                    workflow_name=self.name,
                    agent_name=agent_name,
                    latency_s=latency,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                ))
            raise
        finally:
            self._profile_end(probe)

        latency = time.time() - start

        memory_used = 0.0
        if snap_before is not None:
            snap_after = tracemalloc.take_snapshot()
            memory_used = sum(s.size_diff for s in snap_after.compare_to(snap_before, "lineno"))

        if prepared is not None and not early:
            # Reads the state block, stores the turn, and strips the block from the reply.
            state.memory.finish(prepared, response, span_id, transcript)
        self._record(agent_name, state, response, latency, memory_used, probe)
        if prepared is not None:
            state.history[:] = state.memory.window()

        # Attach call_id so callers can correlate the response to its span.
        response.call_id = span_id
        op_end(op, self, response, prepared, call)

        if self._observability:
            _safe_emit(self._observability, AgentCallEnd(
                trace_id=self.trace_id,
                span_id=span_id,
                parent_span_id=_parent_span_id,
                workflow_name=self.name,
                agent_name=agent_name,
                latency_s=latency,
                memory_bytes=memory_used,
                response_preview=(response.content or "")[:200],
                **_usage(call),
            ))

        return response

    def _service(self, name: str) -> ServiceNode:
        node = self.nodes.get(name)
        if node is None or not isinstance(node, ServiceNode):
            services = [n for n, node in self.nodes.items() if isinstance(node, ServiceNode)]
            what = "is not a service" if node is not None else "is not registered"
            raise WorkflowError(
                f"{name!r} {what} in workflow {self.name!r}. Services: {services}. "
                "Create the ServiceNode in __init__ before calling it.")
        return node

    def call(self, service_name: str, *args: Any, **kwargs: Any) -> Any:
        """Call a :class:`~motif_ai.core.nodes.ServiceNode` by name and return its result.

        Under the runtime the call is recorded as an op with its inputs, output or error
        (FR-APP-05).  A service written as a coroutine function needs :meth:`call_async`.
        """
        node = self._service(service_name)
        if inspect.iscoroutinefunction(node.service_fn):
            raise WorkflowError(
                f"Service {service_name!r} is a coroutine function; use "
                "'await workflow.call_async(...)'.")
        return node.execute(self, *args, **kwargs)

    async def call_async(self, service_name: str, *args: Any, **kwargs: Any) -> Any:
        """Async variant of :meth:`call`.  A coroutine function is awaited; any other callable
        runs in a worker thread, so the event loop is not blocked."""
        return await self._service(service_name).execute_async(self, *args, **kwargs)

    # -- structured output (FR-PRV-02) ----------------------------------------------------------

    _REPAIR = ("Your last reply was not accepted: {problem}.  Reply again with only a JSON object "
               "that matches the schema.")

    def _structured_plan(self, agent_name: str, schema: Any):
        compiled = _structured.compile_schema(schema)
        with_state = self._get_agent_state(agent_name).memory is not None
        return compiled, compiled.request(with_state)

    def _structured_result(self, compiled, reply: Message, tries: int) -> Optional[Message]:
        value, problem = _structured.parse_reply(compiled, reply.content or "")
        if not problem:
            reply.parsed = value
            return reply
        if tries:
            raise _StructuredOutputError(
                f"the reply is not an object of the schema after one repair attempt: {problem}",
                reply=reply.content or "", errors=problem)
        return None

    def _send_structured(self, agent_name: str, user_input: str, parent: str, refs: Any,
                         schema: Any, parts: Any = None) -> Message:
        compiled, request = self._structured_plan(agent_name, schema)
        text, tries = user_input, 0
        while True:
            with _structured_scope(request):
                reply = self.send(agent_name, text, parent, refs=refs, parts=parts)
            done = self._structured_result(compiled, reply, tries)
            if done is not None:
                return done
            problem = _structured.parse_reply(compiled, reply.content or "")[1]
            text, tries, refs, parts = self._REPAIR.format(problem=problem), tries + 1, None, None

    async def _send_structured_async(self, agent_name: str, user_input: str, parent: str, refs: Any,
                                     schema: Any, parts: Any = None) -> Message:
        compiled, request = self._structured_plan(agent_name, schema)
        text, tries = user_input, 0
        while True:
            with _structured_scope(request):
                reply = await self.send_async(agent_name, text, parent, refs=refs, parts=parts)
            done = self._structured_result(compiled, reply, tries)
            if done is not None:
                return done
            problem = _structured.parse_reply(compiled, reply.content or "")[1]
            text, tries, refs, parts = self._REPAIR.format(problem=problem), tries + 1, None, None

    async def send_async(
        self,
        agent_name: str,
        user_input: str,
        _parent_span_id: str = "",
        *,
        refs: Optional[Sequence[Any]] = None,
        schema: Any = None,
        parts: Optional[Sequence[Any]] = None,
    ) -> Message:
        """Async variant of :meth:`send` with full tool-use loop support.

        Identical to :meth:`send` except that
        :meth:`~motif_ai.core.nodes.AgentNode.execute_async` is called,
        which resolves tool calls when the agent has a ``toolset`` configured.  ``refs``, ``schema`` and
        ``parts`` as for :meth:`send`.
        """
        parts = prepare_parts(parts)
        if schema is not None:
            return await self._send_structured_async(agent_name, user_input, _parent_span_id, refs, schema, parts)
        # A task copies the context: what is bound for this call does not leak into the caller's.
        turn = self._send_async_in_turn(agent_name, user_input, _parent_span_id, refs, parts)
        if current_sink() is not None:      # the runtime counts the CPU time of the op (TD-1)
            turn = cpu_timed(turn, CpuAccount())
        response = await asyncio.create_task(turn)
        mark_returned(getattr(response, "call_id", None))     # in the caller's context
        return response

    async def _send_async_in_turn(self, agent_name: str, user_input: str, _parent_span_id: str,
                                  refs: Optional[Sequence[Any]], media: Optional[List[Any]] = None) -> Message:
        async with agent_turn_async(self._get_agent_state(agent_name).fifo):
            replayer = current_replayer()
            if replayer is not None:             # a replay: answered from the record, or live
                answer = replayer.answer(self, "send_async", agent_name, user_input, **_with(media))
                if not isinstance(answer, Live):
                    return answer
                user_input = answer.user_input
            return await self._send_async(agent_name, user_input, _parent_span_id, refs, media)

    async def _send_async(self, agent_name: str, user_input: str, _parent_span_id: str,
                          refs: Optional[Sequence[Any]], media: Optional[List[Any]] = None) -> Message:
        state = self._get_agent_state(agent_name)
        refs = (await offload(self._expand_refs, refs)) if refs else None
        tag = next_episode_tag() if state.memory is not None else None
        if tag is not None:
            stored = await offload(state.memory.tagged_reply, tag)
            if stored is not None:
                return Message(role="assistant", content=stored)
        if _policy.active():                  # a policy limit on turns (once per turn)
            await offload(_policy.gate_turn, self, agent_name)
        span_id = new_span_id()
        call = bind_call(self._observability, self.trace_id, span_id)
        op = op_begin(self, "send_async", agent_name, span_id, _parent_span_id)
        op_media(op, media)

        if self._observability:
            _safe_emit(self._observability, AgentCallStart(
                trace_id=self.trace_id,
                span_id=span_id,
                parent_span_id=_parent_span_id,
                workflow_name=self.name,
                agent_name=agent_name,
                prompt_preview=user_input[:200],
                media=summaries(media),
            ))

        in_guards = self._guard_list(state, "input")
        if in_guards:
            try:
                user_input = await _guardrails.run_async(
                    in_guards, self, agent_name, "input", user_input)
            except BaseException as exc:
                self._guard_failed(op, call, agent_name, span_id, _parent_span_id, time.time(), exc)
                raise
        out_guards = self._guard_list(state, "output")
        user_input += marker_suffix(media)         # what is remembered of the media: a line of text

        prepared = None
        transcript: List[Message] = []
        if state.memory is not None:
            # Off the event loop: the search and the embedding must not stall other agents.
            prepared = await offload(
                state.memory.prepare, user_input, state.agent.system_prompt, tag, refs, media)
            op_prepared(op, prepared)
            context = prepared.context
        else:
            state.history.append(Message(role="user", content=user_input, parts=media))
            op_input(op, user_input)
            context = state.history.copy()

        snap_before = tracemalloc.take_snapshot() if self.enable_profiling else None
        probe = self._profile_begin() if self.enable_profiling else None
        start = time.time()
        early = False
        try:
            if prepared is not None and state.memory.config.early_return and state.agent.can_stream \
                    and current_structured() is None \
                    and not out_guards:
                response = await self._stream_turn_async(
                    state, agent_name, prepared, span_id, _parent_span_id, start, call)
                early = True
            elif prepared is not None:
                tool_journal = state.memory.tool_journal(prepared) if state.agent.toolset else None
                response = await _execute_async(
                    state.agent, context=context, system_prompt=prepared.system_prompt,
                    transcript=transcript, tool_journal=tool_journal)
                response, prepared = await self._recall_async(
                    state, prepared, response, transcript, tool_journal)
            else:
                response = await state.agent.execute_async(context=context)
            if out_guards and not early:
                response = self._guarded_reply(response, await _guardrails.run_async(
                    out_guards, self, agent_name, "output", _guardrails.visible(response.content)))
        except Exception as exc:
            if prepared is not None:
                await _off_loop(state.memory.fail_turn, prepared, exc)
            else:
                _unanswer(state, user_input)
            latency = time.time() - start
            op_end(op, self, None, prepared, call, exc)
            if self._observability:
                _safe_emit(self._observability, AgentCallError(
                    trace_id=self.trace_id,
                    span_id=span_id,
                    parent_span_id=_parent_span_id,
                    workflow_name=self.name,
                    agent_name=agent_name,
                    latency_s=latency,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                ))
            raise
        finally:
            self._profile_end(probe)

        latency = time.time() - start

        memory_used = 0.0
        if snap_before is not None:
            snap_after = tracemalloc.take_snapshot()
            memory_used = sum(s.size_diff for s in snap_after.compare_to(snap_before, "lineno"))

        if prepared is not None and not early:
            await _off_loop(state.memory.finish, prepared, response, span_id, transcript)
        self._record(agent_name, state, response, latency, memory_used, probe)
        if prepared is not None:
            state.history[:] = state.memory.window()

        response.call_id = span_id
        op_end(op, self, response, prepared, call)

        if self._observability:
            _safe_emit(self._observability, AgentCallEnd(
                trace_id=self.trace_id,
                span_id=span_id,
                parent_span_id=_parent_span_id,
                workflow_name=self.name,
                agent_name=agent_name,
                latency_s=latency,
                memory_bytes=memory_used,
                response_preview=(response.content or "")[:200],
                **_usage(call),
            ))

        return response

    # ------------------------------------------------------------------
    # Streaming, early return and the recall failsafe
    # ------------------------------------------------------------------

    def _open_reader(self, state: AgentState, prepared: PreparedTurn, detect_recall: bool,
                     on_text=None, events: bool = False, previews: bool = False) -> StreamedReply:
        agent = state.agent
        extra: Dict[str, Any] = {"final": True}          # the whole reply too: memory keeps what the provider asks to
        if events:
            extra.update(events=True, previews=previews)
        if agent.toolset or agent.hosted_tools:        # the tool loop: what it did is stored as in a send
            extra.update(steps=True, tool_journal=state.memory.tool_journal(prepared) if agent.toolset else None)
        return StreamedReply(
            agent.stream_execute(prepared.context, system_prompt=prepared.system_prompt, **extra),
            detect_recall=detect_recall, on_text=on_text, forward_events=events)

    def _hand_over(self, state, agent_name, prepared, visible_text, reader, span_id,
                   parent_span_id, start, call=None) -> Message:
        """The visible reply is complete: store what is known, let the reader finish the
        state block in the background, and return the reply."""
        pending = state.memory.begin_early(prepared, visible_text, span_id)
        guard = threading.Lock()
        returned: List[Optional[int]] = [None]       # how many media parts the returned reply holds, once it is built

        def block_arrived(finished: StreamedReply) -> None:
            with guard:
                held = returned[0]
            if held is not None:                     # the reply is out: media that came after it is not in it
                late = _made(finished.reply) or []
                if len(late) > held:
                    self._late_media(agent_name, span_id, late[held:])
            state.memory.complete_early(pending, finished.raw, finished.error, finished.reply, finished.steps)
            op_state_stored(span_id, pending.usable, bool(prepared.recalls),
                            call.prompt_tokens if call else 0,
                            call.completion_tokens if call else 0, prepared)
            if self._observability:
                _safe_emit(self._observability, AgentStateStored(
                    trace_id=self.trace_id, span_id=span_id, parent_span_id=parent_span_id,
                    workflow_name=self.name, agent_name=agent_name,
                    latency_s=time.time() - start, usable=pending.usable,
                    recalled=bool(prepared.recalls),
                    prompt_tokens=call.prompt_tokens if call else 0,
                    completion_tokens=call.completion_tokens if call else 0))

        reader.when_finished(block_arrived)
        if not state.memory.config.early_return:
            pending.done.wait()
        if reader.saw_media:                  # a reply with media is returned whole: the media is read to its end
            reader.finished.wait()
        with guard:                                  # built and counted together, so a late part is told exactly once
            made = _made(reader.reply)
            returned[0] = len(made or ())
        return Message(role="assistant", content=visible_text.strip(), parts=made)

    def _late_media(self, agent_name: str, span_id: str, parts: List[Any]) -> None:
        """``stream()`` returned before the model sent this media (early return, memory on): the reply it gave
        does not hold it, nor does the run record.  Said where a developer will see it, and as an event."""
        kinds = sorted({str(getattr(part, "kind", "media")) for part in parts})
        _events.publish("custom", op_id=span_id, workflow_id=workflow_label(self), agent_id=agent_name,
                        data={"name": "stream.late_media", "count": len(parts), "kinds": kinds})
        if not self._late_media_warned:
            self._late_media_warned = True
            logger.warning(
                "agent %r made %d media part(s) (%s) after Workflow.stream() had returned its reply, so the "
                "returned message and the run record do not hold them. Read such a turn with "
                "Workflow.stream_events() (it reads to the end), or set MemoryConfig(early_return=False). "
                "Further turns are reported as 'stream.late_media' events only.",
                agent_name, len(parts), ", ".join(kinds))

    def _stream_turn(self, state, agent_name, prepared, span_id, parent_span_id, start,
                     call=None) -> Message:
        """One turn, read as a stream: return when the state block starts."""
        reader = self._open_reader(state, prepared, state.memory.config.protocol.recall)
        visible = reader.visible.result()
        if visible.recall_query is not None:  # the failsafe: look it up and ask once more
            prepared = state.memory.recall_turn(prepared, visible.recall_query)
            reader = self._open_reader(state, prepared, False)
            visible = reader.visible.result()
        return self._hand_over(state, agent_name, prepared, visible.text, reader, span_id,
                               parent_span_id, start, call)

    async def _stream_turn_async(self, state, agent_name, prepared, span_id, parent_span_id,
                                 start, call=None) -> Message:
        reader = self._open_reader(state, prepared, state.memory.config.protocol.recall)
        visible = await asyncio.wrap_future(reader.visible)
        if visible.recall_query is not None:
            prepared = await _off_loop(state.memory.recall_turn, prepared, visible.recall_query)
            reader = self._open_reader(state, prepared, False)
            visible = await asyncio.wrap_future(reader.visible)
        return await _off_loop(self._hand_over, state, agent_name, prepared, visible.text, reader,
                               span_id, parent_span_id, start, call)

    def _recall_sync(self, state, prepared, response, transcript, tool_journal=None):
        """If a complete reply is a request for notes, look them up and ask once more."""
        if state.memory is None or parse_recall_request(
                response.content, state.memory.config.protocol) is None:
            return response, prepared
        query = parse_recall_request(response.content, state.memory.config.protocol)
        prepared = state.memory.recall_turn(prepared, query)
        transcript.clear()
        if tool_journal is not None:
            tool_journal.restart()
        return _execute(
            state.agent, context=prepared.context, system_prompt=prepared.system_prompt,
            transcript=transcript, tool_journal=tool_journal), prepared

    async def _recall_async(self, state, prepared, response, transcript, tool_journal=None):
        query = parse_recall_request(response.content, state.memory.config.protocol)
        if query is None:
            return response, prepared
        prepared = await _off_loop(state.memory.recall_turn, prepared, query)
        transcript.clear()
        if tool_journal is not None:
            tool_journal.restart()
        return await _execute_async(
            state.agent, context=prepared.context, system_prompt=prepared.system_prompt,
            transcript=transcript, tool_journal=tool_journal), prepared

    def stream(
        self,
        agent_name: str,
        user_input: str,
        _parent_span_id: str = "",
        *,
        refs: Optional[Sequence[Any]] = None,
        parts: Optional[Sequence[Any]] = None,
    ) -> Generator[str, None, Message]:
        """Like :meth:`send`, but yields the reply as it is written (text only: :meth:`stream_events` also yields
        the media and the tool events).  ``parts`` as for :meth:`send`.  With memory on and ``early_return``, the
        reply is returned when its visible text is complete: media the model makes after that is not in the
        returned message or the run record.  It is told (the log warns once per workflow; every turn emits a
        ``stream.late_media`` event).  Use :meth:`stream_events`, or ``MemoryConfig(early_return=False)``, for
        a model that makes media.

        The state block is never shown.  The generator's return value (``StopIteration.value``,
        or the result of ``yield from``) is the reply :class:`~motif_ai.core.llm.Message`.
        A model that cannot stream yields the whole reply as one piece.  With memory on, the
        state block is read after the visible reply is complete; see ``early_return``.
        """
        return (yield from self._streaming(agent_name, user_input, _parent_span_id, refs, parts, False, False))

    def stream_events(
        self,
        agent_name: str,
        user_input: str,
        _parent_span_id: str = "",
        *,
        refs: Optional[Sequence[Any]] = None,
        parts: Optional[Sequence[Any]] = None,
        previews: bool = False,
    ) -> Generator[Any, None, Message]:
        """Like :meth:`stream`, but yields everything the turn makes, in order: text pieces (``str``, as ``stream``
        yields them), the media the model makes (:class:`~motif_ai.core.providers.base.MediaDelta`: the chunks of
        one part, which share an ``index``, join in order into its bytes) and, for an agent with tools, a
        ``ToolCallStart`` before the tools of a step run and a ``ToolCallEnd`` after
        (:mod:`motif_ai.core.observability`: the tool's name and outcome; they pair by ``span_id``).
        ``previews=True`` adds the first 200 characters of arguments and results to them: off by default, because a
        stream often goes on to a browser, and what a tool was given or found is not for every reader.  The return
        value is the reply, with ``parts`` holding the whole media.  With memory on the stream is read to its end
        (not up to the visible reply), so that the media and the reply recorded are whole.  A replayed turn gives
        its recorded text, then each recorded media part as one ``MediaDelta``."""
        return (yield from self._streaming(agent_name, user_input, _parent_span_id, refs, parts, True, previews))

    def _streaming(self, agent_name: str, user_input: str, _parent_span_id: str, refs: Optional[Sequence[Any]],
                   parts: Optional[Sequence[Any]], events: bool, previews: bool) -> Generator[Any, None, Message]:
        media = prepare_parts(parts)
        state = self._get_agent_state(agent_name)
        replayer = current_replayer()
        if replayer is not None:                     # a replay: answered from the record, or live
            # an agent that cannot stream (or is buffered) answers a stream with a send
            kind = "stream" if self._streams(state) else "send"
            answer = replayer.answer(self, kind, agent_name, user_input, **_with(media))
            if not isinstance(answer, Live):
                if answer.content:
                    yield answer.content
                if events:
                    yield from _media_pieces(answer)
                return answer
            user_input = answer.user_input
        if not self._streams(state):
            return (yield from _tapped(self, agent_name, self._stream(
                agent_name, user_input, _parent_span_id, refs, media, events=events, previews=previews)))
        # With the runtime, the agent's turn is held while the caller reads, and given back when
        # the stream ends, is closed, fails, or is dropped.
        turn = acquire_turn(state.fifo)
        try:
            return (yield from _tapped(self, agent_name, self._stream(
                agent_name, user_input, _parent_span_id, refs, media, _held=turn is not None,
                events=events, previews=previews)))
        finally:
            if turn is not None:
                turn.release()

    def _stream(
        self,
        agent_name: str,
        user_input: str,
        _parent_span_id: str,
        refs: Optional[Sequence[Any]],
        media: Optional[List[Any]] = None,
        _held: bool = False,
        events: bool = False,
        previews: bool = False,
    ) -> Generator[Any, None, Message]:
        state = self._get_agent_state(agent_name)
        if not self._streams(state):
            message = self.send(agent_name, user_input, _parent_span_id, refs=refs, parts=media)
            if message.content:
                yield message.content
            if events:
                yield from _media_pieces(message)
            return message

        refs = self._expand_refs(refs) if refs else None
        tag = next_episode_tag() if state.memory is not None else None
        if _policy.active():                  # a policy limit on turns (once per turn)
            _policy.gate_turn(self, agent_name)
        span_id = new_span_id()
        self._emit_start(agent_name, span_id, _parent_span_id, user_input, media)
        start = time.time()
        context, call = call_context(self._observability, self.trace_id, span_id)
        op = op_begin(self, "stream", agent_name, span_id, _parent_span_id)
        op_media(op, media)
        if _held:
            context.run(mark_inside)        # calls made by this turn are nested in it
        done = object()
        reader = prepared = None
        try:
            in_guards = self._guard_list(state, "input")
            if in_guards:
                user_input = _guardrails.run_sync(in_guards, self, agent_name, "input", user_input)
            user_input += marker_suffix(media)
            if state.memory is None:
                state.history.append(Message(role="user", content=user_input, parts=media))
                op_input(op, user_input)
                parts: List[str] = []
                whole: Any = None
                try:
                    for piece in _run_in(context, state.agent.stream_execute(
                            state.history.copy(), final=True, events=events, previews=previews, **_step_kw(state.agent))):
                        if isinstance(piece, FinalReply):
                            whole = piece.message
                            continue
                        if piece is STEP_BREAK:           # what was said while the tools ran is not the reply
                            parts.clear()
                            piece = "\n\n"
                        elif isinstance(piece, str):
                            parts.append(piece)
                        elif not events:                  # media and tool events are for ``stream_events``
                            continue
                        yield piece
                except IncompleteReplyError as exc:
                    exc.partial = "".join(parts)
                    raise
                response = Message(role="assistant", content="".join(parts), parts=_made(whole))
            else:
                prepared = state.memory.prepare(user_input, state.agent.system_prompt, tag, refs, media)
                op_prepared(op, prepared)
                pieces: "queue.Queue[Any]" = queue.Queue()
                reader = context.run(
                    self._open_reader, state, prepared, state.memory.config.protocol.recall,
                    on_text=pieces.put, events=events, previews=previews)
                _signal(reader, events)(lambda _f: pieces.put(done))
                while (piece := pieces.get()) is not done:
                    yield piece
                visible = reader.visible.result()
                if visible.recall_query is not None:
                    prepared = state.memory.recall_turn(prepared, visible.recall_query)
                    pieces = queue.Queue()
                    reader = context.run(
                        self._open_reader, state, prepared, False, on_text=pieces.put,
                        events=events, previews=previews)
                    _signal(reader, events)(lambda _f: pieces.put(done))
                    while (piece := pieces.get()) is not done:
                        yield piece
                    visible = reader.visible.result()
                response = self._hand_over(state, agent_name, prepared, visible.text, reader,
                                           span_id, _parent_span_id, start, call)
        except GeneratorExit:
            # The caller stopped reading.  The turn is still stored, once the reply is in.
            if state.memory is None:
                _unanswer(state, user_input)     # with no memory the reply is lost
            self._finish_in_background(state, agent_name, prepared, reader, span_id,
                                       _parent_span_id, start, call, op)
            raise
        except Exception as exc:
            if prepared is not None:
                state.memory.fail_turn(prepared, exc)
            else:
                _unanswer(state, user_input)
            self._emit_error(agent_name, span_id, _parent_span_id, start, exc, op, prepared)
            raise
        return self._end_stream(state, agent_name, response, span_id, _parent_span_id, start, call,
                                op, prepared)

    async def stream_async(
        self,
        agent_name: str,
        user_input: str,
        _parent_span_id: str = "",
        *,
        refs: Optional[Sequence[Any]] = None,
        parts: Optional[Sequence[Any]] = None,
    ) -> AsyncIterator[str]:
        """Async variant of :meth:`stream` (an async generator, so it yields text only)."""
        inner = self._streaming_async(agent_name, user_input, _parent_span_id, refs, parts, False, False)
        try:
            async for piece in inner:
                yield piece
        finally:
            await inner.aclose()                # closing this closes the turn too, not at some later collection

    async def stream_events_async(
        self,
        agent_name: str,
        user_input: str,
        _parent_span_id: str = "",
        *,
        refs: Optional[Sequence[Any]] = None,
        parts: Optional[Sequence[Any]] = None,
        previews: bool = False,
    ) -> AsyncIterator[Any]:
        """Async variant of :meth:`stream_events`: text, media (``MediaDelta``) and tool events in order.  An async
        generator cannot return the reply: read it from the memory or the run record, or use :meth:`stream_events`."""
        inner = self._streaming_async(agent_name, user_input, _parent_span_id, refs, parts, True, previews)
        try:
            async for piece in inner:
                yield piece
        finally:
            await inner.aclose()                # closing this closes the turn too, not at some later collection

    async def _streaming_async(self, agent_name: str, user_input: str, _parent_span_id: str,
                               refs: Optional[Sequence[Any]], parts: Optional[Sequence[Any]], events: bool,
                               previews: bool) -> AsyncIterator[Any]:
        media = prepare_parts(parts)
        state = self._get_agent_state(agent_name)
        replayer = current_replayer()
        if replayer is not None:                     # a replay: answered from the record, or live
            kind = "stream_async" if self._streams(state) else "send_async"
            answer = replayer.answer(self, kind, agent_name, user_input, **_with(media))
            if not isinstance(answer, Live):
                if answer.content:
                    yield answer.content
                if events:
                    for piece in _media_pieces(answer):
                        yield piece
                return
            user_input = answer.user_input
        if not self._streams(state):
            async for piece in self._stream_async(agent_name, user_input, _parent_span_id, refs, media,
                                                  events=events, previews=previews):
                if isinstance(piece, str):
                    _events.token(self, agent_name, piece)
                yield piece
            return
        turn = await acquire_turn_async(state.fifo)
        try:
            async for piece in self._stream_async(
                    agent_name, user_input, _parent_span_id, refs, media, _held=turn is not None,
                    events=events, previews=previews):
                if isinstance(piece, str):
                    _events.token(self, agent_name, piece)
                yield piece
        finally:
            if turn is not None:
                turn.release()

    async def _stream_async(
        self,
        agent_name: str,
        user_input: str,
        _parent_span_id: str,
        refs: Optional[Sequence[Any]],
        media: Optional[List[Any]] = None,
        _held: bool = False,
        events: bool = False,
        previews: bool = False,
    ) -> AsyncIterator[Any]:
        state = self._get_agent_state(agent_name)
        if not self._streams(state):
            message = await self.send_async(agent_name, user_input, _parent_span_id, refs=refs, parts=media)
            if message.content:
                yield message.content
            if events:
                for piece in _media_pieces(message):
                    yield piece
            return

        refs = (await offload(self._expand_refs, refs)) if refs else None
        tag = next_episode_tag() if state.memory is not None else None
        if _policy.active():                  # a policy limit on turns (once per turn)
            await offload(_policy.gate_turn, self, agent_name)
        span_id = new_span_id()
        self._emit_start(agent_name, span_id, _parent_span_id, user_input, media)
        start = time.time()
        context, call = call_context(self._observability, self.trace_id, span_id)
        op = op_begin(self, "stream_async", agent_name, span_id, _parent_span_id)
        op_media(op, media)
        if _held:
            context.run(mark_inside)        # calls made by this turn are nested in it
        loop = asyncio.get_running_loop()
        done = object()
        reader = prepared = None

        def open_reader(prepared, detect_recall):
            pieces: "asyncio.Queue[Any]" = asyncio.Queue()
            reader = context.run(
                self._open_reader, state, prepared, detect_recall,
                on_text=lambda text: loop.call_soon_threadsafe(pieces.put_nowait, text),
                events=events, previews=previews)
            _signal(reader, events)(lambda _f: loop.call_soon_threadsafe(pieces.put_nowait, done))
            return reader, pieces

        try:
            in_guards = self._guard_list(state, "input")
            if in_guards:
                user_input = await _guardrails.run_async(
                    in_guards, self, agent_name, "input", user_input)
            user_input += marker_suffix(media)
            if state.memory is None:
                state.history.append(Message(role="user", content=user_input, parts=media))
                op_input(op, user_input)
                parts: List[str] = []
                whole: Any = None
                stream = state.agent.stream_execute(
                    state.history.copy(), final=True, events=events, previews=previews, **_step_kw(state.agent))
                try:
                    while True:
                        piece = await offload_model(context.run, next, stream, done)
                        if piece is done:
                            break
                        if isinstance(piece, FinalReply):
                            whole = piece.message
                            continue
                        if piece is STEP_BREAK:           # what was said while the tools ran is not the reply
                            parts.clear()
                            piece = "\n\n"
                        elif isinstance(piece, str):
                            parts.append(piece)
                        elif not events:                  # media and tool events are for ``stream_events_async``
                            continue
                        yield piece
                except IncompleteReplyError as exc:
                    exc.partial = "".join(parts)
                    raise
                response = Message(role="assistant", content="".join(parts), parts=_made(whole))
            else:
                prepared = await offload(
                    state.memory.prepare, user_input, state.agent.system_prompt, tag, refs, media)
                op_prepared(op, prepared)
                reader, pieces = open_reader(prepared, state.memory.config.protocol.recall)
                while (piece := await pieces.get()) is not done:
                    yield piece
                visible = reader.visible.result()
                if visible.recall_query is not None:
                    prepared = await _off_loop(state.memory.recall_turn, prepared, visible.recall_query)
                    reader, pieces = open_reader(prepared, False)
                    while (piece := await pieces.get()) is not done:
                        yield piece
                    visible = reader.visible.result()
                finished, reader = reader, None     # stored below even if cancelled here
                response = await _off_loop(
                    self._hand_over, state, agent_name, prepared, visible.text, finished,
                    span_id, _parent_span_id, start, call)
        except (GeneratorExit, asyncio.CancelledError):
            if state.memory is None:
                _unanswer(state, user_input)
            self._finish_in_background(state, agent_name, prepared, reader, span_id,
                                       _parent_span_id, start, call, op)
            raise
        except Exception as exc:
            if prepared is not None:
                await _off_loop(state.memory.fail_turn, prepared, exc)
            else:
                _unanswer(state, user_input)
            self._emit_error(agent_name, span_id, _parent_span_id, start, exc, op, prepared)
            raise
        self._end_stream(state, agent_name, response, span_id, _parent_span_id, start, call,
                         op, prepared)

    def _finish_in_background(self, state, agent_name, prepared, reader, span_id,
                              parent_span_id, start, call=None, op=None) -> None:
        """A stream was abandoned: store the turn anyway when its reply has been read, and end
        its span."""
        if reader is None or prepared is None:
            self._emit_error(agent_name, span_id, parent_span_id, start,
                             RuntimeError("The caller stopped reading before the reply began"),
                             op, prepared)
            return

        def store(visible_future) -> None:
            try:
                visible = visible_future.result()
            except Exception as exc:
                state.memory.fail_turn(prepared, exc)
                self._emit_error(agent_name, span_id, parent_span_id, start, exc, op, prepared)
                return  # the call itself failed: nothing to store
            response = self._hand_over(state, agent_name, prepared, visible.text, reader, span_id,
                                       parent_span_id, start, call)
            self._emit_end(agent_name, span_id, parent_span_id, start, response, call, op, prepared)

        reader.visible.add_done_callback(store)

    def _emit_start(self, agent_name, span_id, parent_span_id, user_input, media=None) -> None:
        if self._observability:
            _safe_emit(self._observability, AgentCallStart(
                trace_id=self.trace_id, span_id=span_id, parent_span_id=parent_span_id,
                workflow_name=self.name, agent_name=agent_name, prompt_preview=user_input[:200],
                media=summaries(media)))

    def _emit_error(self, agent_name, span_id, parent_span_id, start, exc, op=None,
                    prepared=None) -> None:
        op_end(op, self, None, prepared, None, exc)
        if self._observability:
            _safe_emit(self._observability, AgentCallError(
                trace_id=self.trace_id, span_id=span_id, parent_span_id=parent_span_id,
                workflow_name=self.name, agent_name=agent_name, latency_s=time.time() - start,
                error_type=type(exc).__name__, error_message=str(exc)))

    def _emit_end(self, agent_name, span_id, parent_span_id, start, response, call, op=None,
                  prepared=None) -> None:
        op_end(op, self, response, prepared, call)
        if self._observability:
            _safe_emit(self._observability, AgentCallEnd(
                trace_id=self.trace_id, span_id=span_id, parent_span_id=parent_span_id,
                workflow_name=self.name, agent_name=agent_name, latency_s=time.time() - start,
                memory_bytes=0.0, response_preview=(response.content or "")[:200],
                **_usage(call)))

    def _end_stream(self, state, agent_name, response, span_id, parent_span_id, start,
                    call=None, op=None, prepared=None) -> Message:
        latency = time.time() - start
        self._record(agent_name, state, response, latency, 0.0)
        if state.memory is not None:
            state.history[:] = state.memory.window()
        response.call_id = span_id
        self._emit_end(agent_name, span_id, parent_span_id, start, response, call, op, prepared)
        return response

    # ------------------------------------------------------------------
    # Epistemic belief helpers
    # ------------------------------------------------------------------

    def get_agent_belief(self, agent_name: str) -> BeliefState:
        """Return the private :class:`~motif_ai.core.belief.BeliefState`
        for the named agent.

        Use this to read or update what a specific agent believes — distinct
        from ``self.beliefs`` which holds workflow-wide shared beliefs.
        """
        return self._get_agent_state(agent_name).belief

    def update_agent_belief(
        self,
        agent_name: str,
        key: str,
        value: Any,
        confidence: float = 1.0,
        source: str = "observation",
        step: int = 0,
    ) -> None:
        """Convenience wrapper: update a world-belief for a named agent."""
        self._get_agent_state(agent_name).belief.observe(
            key, value, confidence=confidence, source=source, step=step
        )

    def decay_all_beliefs(self, factor: float = 0.95) -> None:
        """Decay confidence in all beliefs — both workflow-level and per-agent.

        Call this at the end of each episode step to model the passage of time
        and force re-observation of stale information.
        """
        self.beliefs.decay(factor)
        for state in self.agent_states.values():
            state.belief.decay(factor)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Close all tool-client connections held by registered agents, and the
        memory store if this workflow created it."""
        for agent_state in self.agent_states.values():
            await agent_state.agent.close()
            if agent_state.memory is not None:
                await offload(agent_state.memory.stop_maintenance)
                await offload(agent_state.memory.wait_pending)
        self._lease.release(_close_quietly)     # closes the store when this was its last user
        if self._tracing is not None:
            self._tracing.release()         # stops tracing only if this was the last user

    def close_sync(self) -> None:
        """Synchronous convenience wrapper around :meth:`close`.

        Use this when running a purely synchronous workflow that has no
        surrounding event loop::

            wf = MyWorkflow(llm=llm)
            wf.run("task")
            wf.close_sync()
        """
        asyncio.run(self.close())

    # ------------------------------------------------------------------
    # History & profiling
    # ------------------------------------------------------------------

    def get_history(self, agent_name: str) -> List[Message]:
        """Return the conversation history of the named agent.

        With memory on, this is the stored record of the current conversation
        (user and assistant messages, without state blocks), not just the turns
        sent to the model.  After a failed call nothing is recorded for that turn.
        """
        state = self._get_agent_state(agent_name)
        if state.memory is not None:
            return state.memory.history()
        return list(state.history)

    def clear_history(self, agent_name: str) -> None:
        """Start the named agent's conversation over.

        With memory on this begins a new conversation: the agent's notes, pinned
        values and recent turns are dropped from its context.  Nothing is deleted
        from the store (nodes are append-only), and older nodes can still be found
        by search.
        """
        state = self._get_agent_state(agent_name)
        state.clear_history()
        if state.memory is not None:
            state.memory.new_conversation()

    def dump(self) -> Dict[str, Any]:
        """Return a complete state snapshot for debugging, logging, or checkpointing.

        The returned dict is JSON-serialisable (all values are plain Python
        primitives) and captures everything needed to understand the current
        state of a running or completed workflow::

            import json
            print(json.dumps(wf.dump(), indent=2))

        Returns
        -------
        dict with keys:

        * ``workflow_name`` — workflow identifier.
        * ``trace_id`` — observability trace ID for this instance.
        * ``state`` — current ``wf.state`` key/value store.
        * ``beliefs`` — workflow-level belief snapshot (confidence-weighted).
        * ``agents`` — per-agent call counts, latency, history length, beliefs.
        * ``profiling`` — per-agent profiling counters, or ``None`` when
          ``enable_profiling=False``.
        """
        agents_snapshot: Dict[str, Any] = {}
        for name, s in self.agent_states.items():
            calls, latency, memory = s.counters()
            agents_snapshot[name] = {
                "call_count": calls,
                "total_latency_s": round(latency, 6),
                "total_memory_bytes": memory,
                "history_length": (
                    s.memory.messages_recorded if s.memory is not None else len(s.history)),
                "beliefs": s.belief.snapshot(),
            }
            if s.memory is not None:
                agents_snapshot[name]["memory"] = s.memory.summary()
        return {
            "workflow_name": self.name,
            "trace_id": self.trace_id,
            "state": dict(self.state),
            "beliefs": self.beliefs.snapshot(),
            "agents": agents_snapshot,
            "profiling": self._profile_copy() if self.enable_profiling else None,
        }

    def get_profile(self, agent_name: Optional[str] = None) -> Dict[str, Dict[str, float]]:
        """Return profiling data collected since ``enable_profiling=True``.

        Parameters
        ----------
        agent_name:
            When provided, returns data for that agent only.  Otherwise
            returns the full ``profile_data`` dict for all agents.

        Each entry holds ``calls``, ``total_latency``, ``total_memory`` and ``memory_scope``.
        Memory is measured with ``tracemalloc``, which covers the whole process:
        ``memory_scope`` is ``"call"`` while no other call overlapped any of the agent's calls,
        and ``"process"`` once one did, meaning ``total_memory`` includes other calls'
        allocations.
        """
        if agent_name:
            data = self._profile_copy().get(agent_name)
            if data is None:
                # Profiling may be disabled or the agent hasn't been called yet.
                return {agent_name: {"calls": 0, "total_latency": 0.0, "total_memory": 0.0,
                                     "memory_scope": "call"}}
            return {agent_name: data}
        return self._profile_copy()

    def _profile_copy(self) -> Dict[str, Dict[str, Any]]:
        """A consistent copy of ``profile_data`` (the counters keep changing under load)."""
        with self._profile_lock:
            return {name: dict(entry) for name, entry in self.profile_data.items()}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_agent_state(self, agent_name: str) -> AgentState:
        state = self.agent_states.get(agent_name)
        if state is None:
            raise AgentNotFoundError(
                agent_name=agent_name,
                workflow_name=self.name,
                registered_agents=list(self.agent_states),
            )
        return state

    def _record(
        self,
        agent_name: str,
        state: AgentState,
        response: Message,
        latency: float,
        memory_used: float,
        probe: Optional["_Probe"] = None,
    ) -> None:
        state.record_response(response, latency, memory_used)
        if self.enable_profiling:
            with self._profile_lock:
                agg = self.profile_data.setdefault(
                    agent_name, {"calls": 0, "total_latency": 0.0, "total_memory": 0.0,
                                 "memory_scope": "call"}
                )
                agg["calls"] += 1
                agg["total_latency"] += latency
                agg["total_memory"] += memory_used
                if probe is not None and probe.overlapped:
                    agg["memory_scope"] = "process"

    def _profile_begin(self) -> "_Probe":
        """Register a call being profiled.  A call that runs while another one does is marked
        on both sides: its ``tracemalloc`` delta then includes the other's allocations."""
        probe = _Probe()
        with self._profile_lock:
            if self._profiled:
                probe.overlapped = True
                for other in self._profiled:
                    other.overlapped = True
            self._profiled.add(probe)
        return probe

    def _profile_end(self, probe: Optional["_Probe"]) -> None:
        if probe is not None:
            with self._profile_lock:
                self._profiled.discard(probe)


_tracing_lock = threading.Lock()
_tracing_users = 0                  # profiling workflows that hold tracemalloc open
_tracing_started_here = False       # whether the SDK (not the application) started it
_tracing_deferred: "collections.deque" = collections.deque()   # releases that met a held lock


class _TracingHold:
    """One profiling workflow's hold on ``tracemalloc``.

    Tracing is shared by the whole process, so it is counted: it starts with the first hold
    (unless the application already started it) and stops with the last release, and only if the
    SDK started it.  ``release`` is safe to call twice, and runs by itself if the workflow is
    garbage-collected without being closed.
    """

    def __init__(self) -> None:
        global _tracing_users, _tracing_started_here
        self._state = [True]        # [still held]; shared with the finalizer, not through self
        with _tracing_lock:
            _tracing_users += 1
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                _tracing_started_here = True
            _drain_deferred()
        _settle_deferred()
        weakref.finalize(self, _release_tracing, self._state)

    def release(self) -> None:
        with _tracing_lock:                 # an explicit close can wait; only a finalizer must not
            _release_one(self._state)
            _drain_deferred()
        _settle_deferred()


def _release_one(state: list) -> None:
    """Give back one hold; the caller has ``_tracing_lock``."""
    global _tracing_users, _tracing_started_here
    if not state[0]:
        return
    state[0] = False
    _tracing_users -= 1
    if _tracing_users == 0 and _tracing_started_here:
        _tracing_started_here = False
        if tracemalloc.is_tracing():
            tracemalloc.stop()


def _drain_deferred() -> None:
    while True:
        try:
            state = _tracing_deferred.popleft()
        except IndexError:
            return
        _release_one(state)


def _settle_deferred() -> None:
    """Run releases that arrived while the lock was held (by whoever held it)."""
    while _tracing_deferred and _tracing_lock.acquire(blocking=False):
        try:
            _drain_deferred()
        finally:
            _tracing_lock.release()


def _release_tracing(state: list) -> None:
    """Release a hold.  This also runs as a garbage-collection finalizer, which can fire on a
    thread that already holds ``_tracing_lock`` (an allocation inside the lock can start a
    collection); waiting for the lock there would deadlock, so a release that finds it taken
    is queued, and the holder (or the next caller) carries it out."""
    if _tracing_lock.acquire(blocking=False):
        try:
            _release_one(state)
            _drain_deferred()
        finally:
            _tracing_lock.release()
        _settle_deferred()
    else:
        _tracing_deferred.append(state)


class _Probe:
    """One call being profiled; ``overlapped`` is set when another call ran at the same time."""
    __slots__ = ("overlapped",)

    def __init__(self) -> None:
        self.overlapped = False


def _close_abandoned(store: MemoryStore) -> None:
    """Close the store of a workflow that was garbage-collected.

    The collector runs this on whichever thread triggered it.  That can be a thread which is
    writing for this very store, and closing it there would wait for that same thread for ever,
    stopping all background work of the process: then another thread closes it.
    """
    if store.used_by_this_thread():
        threading.Thread(target=_close_quietly, args=(store,), name="motif-close").start()
    else:
        _close_quietly(store)


def _close_quietly(store: MemoryStore) -> None:
    """Close a store; a failure is logged, not raised (this runs from cleanup code)."""
    try:
        store.close()
    except Exception as exc:
        logger.warning("Closing the memory store failed: %s", exc)
