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
import logging
import os
import queue
import threading
import time
import tracemalloc
import weakref
from dataclasses import replace
from typing import Any, AsyncIterator, Dict, Generator, List, Optional, Sequence

from motif_ai.core import memory as memory_module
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
from motif_ai.core.datadir import workflow_db_path
from motif_ai.core.journal import MemoryInUseError
from motif_ai.core.maintenance import MaintenanceDaemon
from motif_ai.core.state_protocol import parse_recall_request, strip_control_blocks
from motif_ai.core.streaming import STATE_OPEN, StreamedReply
from motif_ai.core.memory import MemoryStore, StateNode
from motif_ai.core.belief import Belief, BeliefState
from motif_ai.core.nodes import BaseNode, AgentNode, ServiceNode
from motif_ai.core.llm import Message
from motif_ai.core.exceptions import (
    AgentNotFoundError,
    AgentRegistrationError,
    MemoryStoreError,
    WorkflowError,
)
from motif_ai.core.observability import (
    bind_call,
    call_context,
    ObservabilityHook,
    AgentCallStart,
    AgentCallEnd,
    AgentCallError,
    AgentStateStored,
    new_trace_id,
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
        Cumulative memory delta across all calls in bytes.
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

    def record_response(self, response: Message, latency: float, memory: float) -> None:
        self.history.append(response)
        self.call_count += 1
        self.total_latency += latency
        self.total_memory += memory

    def clear_history(self) -> None:
        self.history.clear()


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------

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
    return await asyncio.shield(asyncio.to_thread(function, *args))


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

    def __init__(
        self,
        name: str,
        enable_profiling: bool = False,
        observability: Optional[ObservabilityHook] = None,
        memory: Optional[MemoryConfig] = DEFAULT_MEMORY,
    ) -> None:
        self.name = name
        self.memory_config: Optional[MemoryConfig] = memory
        self._shared_graph = WorkflowGraph(name, "workflow")
        self._agent_graphs: Dict[str, WorkflowGraph] = {}
        self._memory_store: Optional[MemoryStore] = None
        self._owns_memory_store = False
        self._memory_store_lock = threading.Lock()
        self.nodes: Dict[str, BaseNode] = {}
        self.root: Optional[BaseNode] = None
        self.state: Dict[str, Any] = {}
        self.profile_data: Dict[str, Dict[str, float]] = {}
        self.agent_states: Dict[str, AgentState] = {}

        # workflow-level shared belief state (environment / world observations)
        self.beliefs: BeliefState = BeliefState()

        self.enable_profiling = enable_profiling
        if self.enable_profiling and not tracemalloc.is_tracing():
            tracemalloc.start()

        # Observability — stable trace ID for this workflow instance's lifetime
        self._observability: Optional[ObservabilityHook] = observability
        self.trace_id: str = new_trace_id()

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
            state.memory = AgentMemory(self.name, agent.name, self._get_memory_store,
                                       config, graph)
        self.agent_states[agent.name] = state

    # ------------------------------------------------------------------
    # Memory store
    # ------------------------------------------------------------------

    def _get_memory_store(self) -> MemoryStore:
        """The workflow's store, created on first use.

        Created late so that building a workflow stays fast and a store that cannot
        start (for example a missing embedding model) is reported where memory is first
        needed.  Shared by all agents of the workflow.
        """
        with self._memory_store_lock:
            if self._memory_store is None:
                config = self.memory_config
                if config.store is not None:
                    self._memory_store = config.store
                    config.store.attach_daemon(MaintenanceDaemon.instance())
                else:
                    try:
                        store = MemoryStore(
                            workflow_db_path(self.name) if config.durable else ":memory:",
                            require_vectors=config.require_vectors,
                            vector_timeout=config.vector_timeout,
                            retry=config.retry,
                            journal="auto" if config.durable else False,
                            fsync=config.fsync,
                            embedding_queue_size=config.embedding_queue_size,
                            embedding_retries=config.embedding_retries,
                        )
                    except MemoryInUseError as exc:
                        raise MemoryStoreError(
                            f"The memory of workflow {self.name!r} is already open (in this "
                            "process or another). Close that workflow first, give this one "
                            "another name, or use MemoryConfig(durable=False) for memory that "
                            "ends with the process.") from exc
                    self._memory_store = store
                    self._owns_memory_store = True
                    store.attach_daemon(MaintenanceDaemon.instance())
                    # Released when the workflow is garbage-collected; the store also
                    # registers itself to be flushed at exit.
                    weakref.finalize(self, _close_abandoned, store)
            return self._memory_store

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
        return self._get_memory_store().current_state(self.name, agent_name)

    # ------------------------------------------------------------------
    # Messaging
    # ------------------------------------------------------------------

    def send(
        self,
        agent_name: str,
        user_input: str,
        _parent_span_id: str = "",
        *,
        refs: Optional[Sequence[Any]] = None,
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
        """
        # In a context of its own: what is bound for this call (see observability.bind_call)
        # does not leak into the caller's.
        return contextvars.copy_context().run(
            self._send, agent_name, user_input, _parent_span_id, refs)

    def _send(self, agent_name: str, user_input: str, _parent_span_id: str,
              refs: Optional[Sequence[Any]]) -> Message:
        state = self._get_agent_state(agent_name)
        refs = self._expand_refs(refs) if refs else None
        tag = next_episode_tag() if state.memory is not None else None
        if tag is not None:
            # Inside an episode round that is being run again after a restart: this call was
            # answered before, so the stored reply is the answer (the model is not called twice).
            stored = state.memory.tagged_reply(tag)
            if stored is not None:
                return Message(role="assistant", content=stored)
        span_id = new_span_id()
        call = bind_call(self._observability, self.trace_id, span_id)

        if self._observability:
            _safe_emit(self._observability, AgentCallStart(
                trace_id=self.trace_id,
                span_id=span_id,
                parent_span_id=_parent_span_id,
                workflow_name=self.name,
                agent_name=agent_name,
                prompt_preview=user_input[:200],
            ))

        prepared = None
        if state.memory is not None:
            prepared = state.memory.prepare(user_input, state.agent.system_prompt, tag, refs)
            context = prepared.context
        else:
            state.history.append(Message(role="user", content=user_input))
            context = state.history.copy()

        snap_before = tracemalloc.take_snapshot() if self.enable_profiling else None
        start = time.time()
        early = False
        transcript: List[Message] = []
        tool_journal = None
        try:
            if prepared is not None and state.memory.config.early_return and state.agent.can_stream:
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
        except Exception as exc:
            if prepared is not None:
                state.memory.fail_turn(prepared, exc)
            else:
                _unanswer(state, user_input)
            latency = time.time() - start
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

        latency = time.time() - start

        memory_used = 0.0
        if snap_before is not None:
            snap_after = tracemalloc.take_snapshot()
            memory_used = sum(s.size_diff for s in snap_after.compare_to(snap_before, "lineno"))

        if prepared is not None and not early:
            # Reads the state block, stores the turn, and strips the block from the reply.
            state.memory.finish(prepared, response, span_id, transcript)
        self._record(agent_name, state, response, latency, memory_used)
        if prepared is not None:
            state.history[:] = state.memory.window()

        # Attach call_id so callers can correlate the response to its span.
        response.call_id = span_id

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

    async def send_async(
        self,
        agent_name: str,
        user_input: str,
        _parent_span_id: str = "",
        *,
        refs: Optional[Sequence[Any]] = None,
    ) -> Message:
        """Async variant of :meth:`send` with full tool-use loop support.

        Identical to :meth:`send` except that
        :meth:`~motif_ai.core.nodes.AgentNode.execute_async` is called,
        which resolves tool calls when the agent has a ``toolset`` configured.  ``refs`` as for
        :meth:`send`.
        """
        # A task copies the context: what is bound for this call does not leak into the caller's.
        return await asyncio.create_task(
            self._send_async(agent_name, user_input, _parent_span_id, refs))

    async def _send_async(self, agent_name: str, user_input: str, _parent_span_id: str,
                          refs: Optional[Sequence[Any]]) -> Message:
        state = self._get_agent_state(agent_name)
        refs = (await asyncio.to_thread(self._expand_refs, refs)) if refs else None
        tag = next_episode_tag() if state.memory is not None else None
        if tag is not None:
            stored = await asyncio.to_thread(state.memory.tagged_reply, tag)
            if stored is not None:
                return Message(role="assistant", content=stored)
        span_id = new_span_id()
        call = bind_call(self._observability, self.trace_id, span_id)

        if self._observability:
            _safe_emit(self._observability, AgentCallStart(
                trace_id=self.trace_id,
                span_id=span_id,
                parent_span_id=_parent_span_id,
                workflow_name=self.name,
                agent_name=agent_name,
                prompt_preview=user_input[:200],
            ))

        prepared = None
        transcript: List[Message] = []
        if state.memory is not None:
            # Off the event loop: the search and the embedding must not stall other agents.
            prepared = await asyncio.to_thread(
                state.memory.prepare, user_input, state.agent.system_prompt, tag, refs)
            context = prepared.context
        else:
            state.history.append(Message(role="user", content=user_input))
            context = state.history.copy()

        snap_before = tracemalloc.take_snapshot() if self.enable_profiling else None
        start = time.time()
        early = False
        try:
            if prepared is not None and state.memory.config.early_return and state.agent.can_stream:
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
        except Exception as exc:
            if prepared is not None:
                await _off_loop(state.memory.fail_turn, prepared, exc)
            else:
                _unanswer(state, user_input)
            latency = time.time() - start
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

        latency = time.time() - start

        memory_used = 0.0
        if snap_before is not None:
            snap_after = tracemalloc.take_snapshot()
            memory_used = sum(s.size_diff for s in snap_after.compare_to(snap_before, "lineno"))

        if prepared is not None and not early:
            await _off_loop(state.memory.finish, prepared, response, span_id, transcript)
        self._record(agent_name, state, response, latency, memory_used)
        if prepared is not None:
            state.history[:] = state.memory.window()

        response.call_id = span_id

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
                     on_text=None) -> StreamedReply:
        return StreamedReply(
            state.agent.stream_execute(prepared.context, system_prompt=prepared.system_prompt),
            detect_recall=detect_recall, on_text=on_text)

    def _hand_over(self, state, agent_name, prepared, visible_text, reader, span_id,
                   parent_span_id, start, call=None) -> Message:
        """The visible reply is complete: store what is known, let the reader finish the
        state block in the background, and return the reply."""
        pending = state.memory.begin_early(prepared, visible_text, span_id)

        def block_arrived(finished: StreamedReply) -> None:
            state.memory.complete_early(pending, finished.raw, finished.error)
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
        return Message(role="assistant", content=visible_text.strip())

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
    ) -> Generator[str, None, Message]:
        """Like :meth:`send`, but yields the reply as it is written.

        The state block is never shown.  The generator's return value (``StopIteration.value``,
        or the result of ``yield from``) is the reply :class:`~motif_ai.core.llm.Message`.
        A model that cannot stream yields the whole reply as one piece.  With memory on, the
        state block is read after the visible reply is complete; see ``early_return``.
        """
        state = self._get_agent_state(agent_name)
        if not state.agent.can_stream or state.agent.response_mode == "buffered":
            message = self.send(agent_name, user_input, _parent_span_id, refs=refs)
            if message.content:
                yield message.content
            return message

        refs = self._expand_refs(refs) if refs else None
        tag = next_episode_tag() if state.memory is not None else None
        span_id = new_span_id()
        self._emit_start(agent_name, span_id, _parent_span_id, user_input)
        start = time.time()
        context, call = call_context(self._observability, self.trace_id, span_id)
        done = object()
        reader = prepared = None
        try:
            if state.memory is None:
                state.history.append(Message(role="user", content=user_input))
                parts: List[str] = []
                try:
                    for piece in _run_in(context, state.agent.stream_execute(state.history.copy())):
                        parts.append(piece)
                        yield piece
                except IncompleteReplyError as exc:
                    exc.partial = "".join(parts)
                    raise
                response = Message(role="assistant", content="".join(parts))
            else:
                prepared = state.memory.prepare(user_input, state.agent.system_prompt, tag, refs)
                pieces: "queue.Queue[Any]" = queue.Queue()
                reader = context.run(
                    self._open_reader, state, prepared, state.memory.config.protocol.recall,
                    on_text=pieces.put)
                reader.visible.add_done_callback(lambda _f: pieces.put(done))
                while (piece := pieces.get()) is not done:
                    yield piece
                visible = reader.visible.result()
                if visible.recall_query is not None:
                    prepared = state.memory.recall_turn(prepared, visible.recall_query)
                    pieces = queue.Queue()
                    reader = context.run(
                        self._open_reader, state, prepared, False, on_text=pieces.put)
                    reader.visible.add_done_callback(lambda _f: pieces.put(done))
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
                                       _parent_span_id, start, call)
            raise
        except Exception as exc:
            if prepared is not None:
                state.memory.fail_turn(prepared, exc)
            else:
                _unanswer(state, user_input)
            self._emit_error(agent_name, span_id, _parent_span_id, start, exc)
            raise
        return self._end_stream(state, agent_name, response, span_id, _parent_span_id, start, call)

    async def stream_async(
        self,
        agent_name: str,
        user_input: str,
        _parent_span_id: str = "",
        *,
        refs: Optional[Sequence[Any]] = None,
    ) -> AsyncIterator[str]:
        """Async variant of :meth:`stream` (an async generator, so it yields text only)."""
        state = self._get_agent_state(agent_name)
        if not state.agent.can_stream or state.agent.response_mode == "buffered":
            message = await self.send_async(agent_name, user_input, _parent_span_id, refs=refs)
            if message.content:
                yield message.content
            return

        refs = (await asyncio.to_thread(self._expand_refs, refs)) if refs else None
        tag = next_episode_tag() if state.memory is not None else None
        span_id = new_span_id()
        self._emit_start(agent_name, span_id, _parent_span_id, user_input)
        start = time.time()
        context, call = call_context(self._observability, self.trace_id, span_id)
        loop = asyncio.get_running_loop()
        done = object()
        reader = prepared = None

        def open_reader(prepared, detect_recall):
            pieces: "asyncio.Queue[Any]" = asyncio.Queue()
            reader = context.run(
                self._open_reader, state, prepared, detect_recall,
                on_text=lambda text: loop.call_soon_threadsafe(pieces.put_nowait, text))
            reader.visible.add_done_callback(
                lambda _f: loop.call_soon_threadsafe(pieces.put_nowait, done))
            return reader, pieces

        try:
            if state.memory is None:
                state.history.append(Message(role="user", content=user_input))
                parts: List[str] = []
                stream = state.agent.stream_execute(state.history.copy())
                try:
                    while True:
                        piece = await asyncio.to_thread(context.run, next, stream, done)
                        if piece is done:
                            break
                        parts.append(piece)
                        yield piece
                except IncompleteReplyError as exc:
                    exc.partial = "".join(parts)
                    raise
                response = Message(role="assistant", content="".join(parts))
            else:
                prepared = await asyncio.to_thread(
                    state.memory.prepare, user_input, state.agent.system_prompt, tag, refs)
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
                                       _parent_span_id, start, call)
            raise
        except Exception as exc:
            if prepared is not None:
                await _off_loop(state.memory.fail_turn, prepared, exc)
            else:
                _unanswer(state, user_input)
            self._emit_error(agent_name, span_id, _parent_span_id, start, exc)
            raise
        self._end_stream(state, agent_name, response, span_id, _parent_span_id, start, call)

    def _finish_in_background(self, state, agent_name, prepared, reader, span_id,
                              parent_span_id, start, call=None) -> None:
        """A stream was abandoned: store the turn anyway when its reply has been read, and end
        its span."""
        if reader is None or prepared is None:
            self._emit_error(agent_name, span_id, parent_span_id, start,
                             RuntimeError("The caller stopped reading before the reply began"))
            return

        def store(visible_future) -> None:
            try:
                visible = visible_future.result()
            except Exception as exc:
                state.memory.fail_turn(prepared, exc)
                self._emit_error(agent_name, span_id, parent_span_id, start, exc)
                return  # the call itself failed: nothing to store
            response = self._hand_over(state, agent_name, prepared, visible.text, reader, span_id,
                                       parent_span_id, start, call)
            self._emit_end(agent_name, span_id, parent_span_id, start, response, call)

        reader.visible.add_done_callback(store)

    def _emit_start(self, agent_name, span_id, parent_span_id, user_input) -> None:
        if self._observability:
            _safe_emit(self._observability, AgentCallStart(
                trace_id=self.trace_id, span_id=span_id, parent_span_id=parent_span_id,
                workflow_name=self.name, agent_name=agent_name, prompt_preview=user_input[:200]))

    def _emit_error(self, agent_name, span_id, parent_span_id, start, exc) -> None:
        if self._observability:
            _safe_emit(self._observability, AgentCallError(
                trace_id=self.trace_id, span_id=span_id, parent_span_id=parent_span_id,
                workflow_name=self.name, agent_name=agent_name, latency_s=time.time() - start,
                error_type=type(exc).__name__, error_message=str(exc)))

    def _emit_end(self, agent_name, span_id, parent_span_id, start, response, call) -> None:
        if self._observability:
            _safe_emit(self._observability, AgentCallEnd(
                trace_id=self.trace_id, span_id=span_id, parent_span_id=parent_span_id,
                workflow_name=self.name, agent_name=agent_name, latency_s=time.time() - start,
                memory_bytes=0.0, response_preview=(response.content or "")[:200],
                **_usage(call)))

    def _end_stream(self, state, agent_name, response, span_id, parent_span_id, start,
                    call=None) -> Message:
        latency = time.time() - start
        self._record(agent_name, state, response, latency, 0.0)
        if state.memory is not None:
            state.history[:] = state.memory.window()
        response.call_id = span_id
        self._emit_end(agent_name, span_id, parent_span_id, start, response, call)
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
                await asyncio.to_thread(agent_state.memory.stop_maintenance)
                await asyncio.to_thread(agent_state.memory.wait_pending)
        if self._owns_memory_store and self._memory_store is not None:
            _close_quietly(self._memory_store)
        if self.enable_profiling and tracemalloc.is_tracing():
            tracemalloc.stop()

    def close_sync(self) -> None:
        """Synchronous convenience wrapper around :meth:`close`.

        Use this when running a purely synchronous workflow that has no
        surrounding event loop::

            wf = MyWorkflow(llm=llm)
            wf.run("task")
            wf.close_sync()
        """
        import asyncio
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
            agents_snapshot[name] = {
                "call_count": s.call_count,
                "total_latency_s": round(s.total_latency, 6),
                "total_memory_bytes": s.total_memory,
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
            "profiling": dict(self.profile_data) if self.enable_profiling else None,
        }

    def get_profile(self, agent_name: Optional[str] = None) -> Dict[str, Dict[str, float]]:
        """Return profiling data collected since ``enable_profiling=True``.

        Parameters
        ----------
        agent_name:
            When provided, returns data for that agent only.  Otherwise
            returns the full ``profile_data`` dict for all agents.
        """
        if agent_name:
            data = self.profile_data.get(agent_name)
            if data is None:
                # Profiling may be disabled or the agent hasn't been called yet.
                return {agent_name: {"calls": 0, "total_latency": 0.0, "total_memory": 0.0}}
            return {agent_name: data}
        return dict(self.profile_data)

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
    ) -> None:
        state.record_response(response, latency, memory_used)
        if self.enable_profiling:
            agg = self.profile_data.setdefault(
                agent_name, {"calls": 0, "total_latency": 0.0, "total_memory": 0.0}
            )
            agg["calls"] += 1
            agg["total_latency"] += latency
            agg["total_memory"] += memory_used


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
