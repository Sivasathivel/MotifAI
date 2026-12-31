"""Node types for motif-ai workflows.

Nodes are the building blocks of a :class:`~motif_ai.core.workflow.Workflow`.
Each node registers itself with the workflow on construction and can be
addressed by name at runtime.

Three concrete node types are provided:

* :class:`BaseNode` — generic graph node (parent of all others)
* :class:`AgentNode` — LLM-backed conversational agent with optional tool use
* :class:`ServiceNode` — wraps an arbitrary Python callable for data work
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import inspect
import json
import logging
import queue
import threading
import time
from dataclasses import replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Union

from motif_ai.core.executor import offload
from motif_ai.core import guardrails as _guardrails
from motif_ai.core import isolation as _isolation
from motif_ai.core import pauses as _pauses
from motif_ai.core import policy as _policy
from motif_ai.core import tool_runtime
from motif_ai.core.replay_hook import LIVE, current_replayer
from motif_ai.core.exceptions import (
    GuardBlockedError, HumanRejectedError, IncompleteReplyError, InterruptRequired,
    PolicyViolationError, IsolationUnavailableError, ToolOutcomeUnknownError)
from motif_ai.core.llm import LLM, Message, StreamFinished, ToolCallMessage, ToolSchema
from motif_ai.core.providers import mcp as _mcp
from motif_ai.core.providers.base import MediaDelta, TextDelta, check_meta
from motif_ai.core.streaming import STEP_BREAK, FinalReply
from motif_ai.core.providers.media import MediaPart, parts_digest
from motif_ai.core.provenance_sink import (
    CpuAccount, cpu_timed, current_sink, op_add_cpu, op_begin, op_end, op_service_inputs, service_scope,
    mark_returned, tool_io)
from motif_ai.core.observability import (
    ToolCallEnd, ToolCallStart, _safe_emit, current_call, new_span_id)
from motif_ai.core.tool_clients import BaseToolClient, create_tool_client, is_connection_lost

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base node
# ---------------------------------------------------------------------------

def _check_approval(entry: Dict[str, Any]) -> None:
    """Refuse a bad ``approval`` in a toolset entry: ``"all"`` or a list of tool names."""
    approval = entry.get("approval")
    if approval is None or approval == "all":
        return
    if not (isinstance(approval, (list, tuple)) and all(isinstance(t, str) for t in approval)):
        raise ValueError(f"toolset entry {entry.get('name')!r}: approval must be \"all\" or a "
                         "list of tool names")


def _model_payload(step: int, messages: List[Message], tools: Any) -> Dict[str, Any]:
    """What identifies a model call of a turn when a resume looks for its recorded answer: its
    place in the turn and the part of the conversation that belongs to the turn (from the last
    user message on)."""
    last = max((i for i, m in enumerate(messages) if m.role == "user"), default=0)
    local = [[m.role, m.content, m.tool_call_id,
              [(c.tool_call_id, c.tool_name, c.arguments) for c in (m.tool_calls or [])]]
             + ([parts_digest(m.parts)] if m.parts else [])       # other media, another turn
             for m in messages[last:]]
    names = sorted(getattr(t, "name", str(t)) for t in (tools or []))
    text = json.dumps([local, names], default=str, sort_keys=True)
    return {"step": step, "turn": hashlib.sha256(text.encode()).hexdigest()}


def _encode_reply(reply: Any) -> Dict[str, Any]:
    meta = check_meta(getattr(reply, "meta", None))      # which model answered (a backend may add its own)
    if isinstance(reply, ToolCallMessage):
        out = {"kind": "tools", "role": reply.role, "content": reply.content,
               "calls": [[c.tool_call_id, c.tool_name, c.arguments] for c in reply.tool_calls]}
        if getattr(reply, "provider_state", None):
            out["provider_state"] = reply.provider_state
    else:
        out = {"kind": "message", "role": reply.role, "content": reply.content,
               "tool_call_id": getattr(reply, "tool_call_id", None)}
        if getattr(reply, "provider_state", None):          # a paused turn goes back as it came
            out["provider_state"] = reply.provider_state
    if meta:
        out["meta"] = meta
    if getattr(reply, "parts", None):                  # media the model made
        out["parts"] = [p.to_record() for p in reply.parts]
    return out


def _decode_parts(data: Dict[str, Any]) -> Optional[List[Any]]:
    return [MediaPart.from_record(p) for p in data["parts"]] if data.get("parts") else None


def _decode_reply(data: Dict[str, Any]) -> Any:
    if data.get("kind") == "tools":
        from motif_ai.core.llm import ToolCallRequest
        return ToolCallMessage(role=data["role"], content=data["content"], tool_calls=[
            ToolCallRequest(i, n, a) for i, n, a in data["calls"]], meta=data.get("meta"),
            provider_state=data.get("provider_state"), parts=_decode_parts(data))
    return Message(role=data["role"], content=data["content"], tool_call_id=data.get("tool_call_id"),
                   meta=data.get("meta"), parts=_decode_parts(data),
                   provider_state=data.get("provider_state"))


#: pause_turn continuations of one turn (the provider asked us to send the turn back so that it can go on)
MAX_PAUSES = 3
_DONE = object()


def _hosted_list(items: Any, llm: Any, agent: str) -> List[ToolSchema]:
    """``hosted_tools=`` as ``ToolSchema``s: ``ToolSchema.hosted(...)``, a kind name, or ``{"kind": ..., **options}``
    (the form a configuration file can hold).  A kind the model's provider does not have is refused now."""
    out: List[ToolSchema] = []
    for item in items or ():
        if isinstance(item, ToolSchema) and item.hosted_kind:
            tool = item
        elif isinstance(item, str) and item.strip():
            tool = ToolSchema.hosted(item)
        elif isinstance(item, dict) and isinstance(item.get("kind"), str):
            options = {k: v for k, v in item.items() if k != "kind"}
            tool = ToolSchema.hosted(item["kind"], **options)
        else:
            raise ValueError(f"agent {agent!r}: a hosted tool is ToolSchema.hosted(kind), a kind name or "
                             f"{{'kind': ..., **options}}, not {item!r}")
        out.append(tool)
    provider = getattr(llm, "provider", None)
    if out and provider is not None and hasattr(provider, "encode_hosted"):
        for tool in out:
            provider.encode_hosted(tool)              # raises LLMError naming the kinds the provider has
    return out


class BaseNode:
    """Generic node in a workflow graph."""

    def __init__(
        self,
        name: str,
        node_type: str,
        properties: Optional[Dict[str, Any]] = None,
        workflow: Optional["Workflow"] = None,
    ) -> None:
        self.name = name
        self.node_type = node_type
        self.properties = properties or {}
        self.children: List[BaseNode] = []
        self.workflow: Optional["Workflow"] = workflow

        # auto-register with the workflow when provided
        if workflow is not None:
            workflow.nodes[self.name] = self
            if workflow.root is None:
                workflow.root = self

    def add_child(self, child_node: BaseNode) -> None:
        self.children.append(child_node)

    def __repr__(self) -> str:
        return (
            f"BaseNode(name={self.name!r}, type={self.node_type!r}, "
            f"properties={self.properties!r})"
        )


# ---------------------------------------------------------------------------
# Agent node
# ---------------------------------------------------------------------------

class AgentNode(BaseNode):
    """LLM-backed conversational agent.

    Parameters
    ----------
    workflow:
        The owning :class:`~motif_ai.core.workflow.Workflow`; the agent
        registers itself on construction.  Pass ``None`` for standalone use.
    name:
        Unique identifier within the workflow.
    role:
        Short role description used to auto-generate a system prompt when
        ``system_prompt`` is not provided explicitly.
    tasks:
        Optional list of task descriptions included in the system prompt.
    goals:
        Optional list of goal statements (stored for reference; not yet
        injected into the system prompt automatically).
    backstory:
        Optional background narrative included in the system prompt.
    system_prompt:
        Explicit system prompt; overrides auto-generation from role/tasks/backstory.
    properties:
        Arbitrary key/value metadata forwarded to the graph layer.
    llm:
        :class:`~motif_ai.core.llm.LLM` (or :class:`~motif_ai.core.llm.CustomLLM`)
        instance used to generate responses.
    toolset:
        List of tool-server config dicts.  Each dict is passed to
        :func:`~motif_ai.core.tool_clients.create_tool_client`; see that
        function for the expected schema.
    hosted_tools:
        Tools the model's provider runs (web search and the like): ``ToolSchema.hosted("web_search")``, a kind
        name, or ``{"kind": "web_search", "max_uses": 3}``.  A kind the provider does not have is refused when
        the agent is built.  The reply's sources are in ``meta["citations"]``.
    """

    def __init__(
        self,
        workflow: Optional["Workflow"],
        name: str,
        role: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        goals: Optional[List[str]] = None,
        backstory: Optional[str] = None,
        system_prompt: Optional[str] = None,
        properties: Optional[Dict[str, Any]] = None,
        llm: Optional[LLM] = None,
        toolset: Optional[List[Dict[str, Any]]] = None,
        graph: Optional[str] = None,
        response_mode: str = "stream",
        ledger_statement_chars: Optional[int] = None,
        guardrails: Optional[Dict[str, Any]] = None,
        hosted_tools: Optional[List[Any]] = None,
    ) -> None:
        if ledger_statement_chars is not None and ledger_statement_chars < 1:
            raise ValueError("ledger_statement_chars must be at least 1")
        if response_mode not in ("stream", "buffered"):
            raise ValueError('response_mode must be "stream" or "buffered"')
        super().__init__(name, "agent", properties, workflow=workflow)
        if graph not in (None, "workflow", "agent"):
            raise ValueError('graph must be "workflow", "agent" or None')
        #: ``"workflow"``: in the state graph the workflow's agents share; ``"agent"``: in one of
        #: its own; ``None`` (default): as ``MemoryConfig.graph`` says.
        self.graph: Optional[str] = graph
        #: What ``Workflow.stream()`` delivers.  ``"stream"``: the text as it is written, which can
        #: end in ``IncompleteReplyError`` after part of it was shown.  ``"buffered"``: the whole
        #: reply in one piece, only once it is complete.
        self.response_mode: str = response_mode
        #: The longest user statement this agent keeps whole in every prompt; ``None``: as
        #: ``MemoryConfig.ledger_statement_chars`` says.
        self.ledger_statement_chars: Optional[int] = ledger_statement_chars
        self.role: Optional[str] = role
        self.tasks: List[str] = tasks or []
        self.goals: List[str] = goals or []
        self.backstory: Optional[str] = backstory
        self.system_prompt: Optional[str] = system_prompt
        self.llm: Optional[LLM] = llm
        #: What this agent declared as guardrails (``None``: nothing; see ``core.guardrails``).
        self._guardrails: Optional[_guardrails.Declared] = (
            _guardrails.Declared(guardrails, f"agent:{name}") if guardrails else None)

        #: Tools the model's provider runs itself (``ToolSchema.hosted("web_search")``): sent with every request of
        #: the agent; nothing comes back for the SDK to call.  ``toolset`` stays the tools this process runs.
        self.hosted_tools: List[ToolSchema] = _hosted_list(hosted_tools, llm, name)

        # toolset: list of server-config dicts
        self.toolset: List[Dict[str, Any]] = toolset or []
        for entry in self.toolset:
            tool_runtime.check_max_concurrency(entry)
            _check_approval(entry)
        self._approval_count: Dict[str, int] = {}     # approvals asked so far, per tool
        self._approval_lock = threading.Lock()
        # lazily populated on first use: server name -> client
        self._tool_clients: Dict[str, BaseToolClient] = {}
        # maps tool name -> owning server name
        self._tool_owner: Dict[str, str] = {}
        # maps the name a tool is offered under -> the name its server knows
        self._tool_original: Dict[str, str] = {}
        self._connecting: Optional[asyncio.Lock] = None      # used on the tool loop only

        if workflow is not None:
            workflow.add_agent(self)

        if not self.system_prompt:
            self.system_prompt = self._build_system_prompt()
        self._add_guardrail_prompts()

    # ------------------------------------------------------------------
    # System prompt
    # ------------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        """Construct a system prompt from role/backstory/tasks/goals."""
        parts = []
        if self.role:
            parts.append(f"Role: {self.role}")
        if self.backstory:
            parts.append(f"Backstory: {self.backstory}")
        if self.tasks:
            parts.append(f"Tasks: {', '.join(self.tasks)}")
        if self.goals:
            parts.append(f"Goals: {', '.join(self.goals)}")
        prompt = "\n".join(parts)
        if not prompt:
            raise ValueError(
                f"Agent '{self.name}' has no system_prompt and not enough "
                "information (role/backstory/tasks/goals) to generate one."
            )
        return prompt

    # keep old name as an alias for backwards compatibility
    def get_system_prompt(self) -> str:
        return self.system_prompt or self._build_system_prompt()

    def set_system_prompt(self, prompt: str) -> None:
        if prompt:
            self.system_prompt = prompt
            self._add_guardrail_prompts()

    def _add_guardrail_prompts(self) -> None:
        """The guardrails that are sentences (application-wide, the workflow's, the agent's) go
        into the system prompt, once.  Nothing changes for an agent with none."""
        sentences = list(_guardrails.global_prompts())
        declared = getattr(self.workflow, "_guardrails", None)
        if declared is not None:
            sentences += declared.prompts
        if self._guardrails is not None:
            sentences += self._guardrails.prompts
        if sentences:
            self.system_prompt = _guardrails.with_prompts(self.system_prompt, sentences)

    def __repr__(self) -> str:
        return (
            f"AgentNode(name={self.name!r}, role={self.role!r}, "
            f"tasks={self.tasks!r}, backstory={self.backstory!r})"
        )

    # ------------------------------------------------------------------
    # Tool-client helpers (async)
    # ------------------------------------------------------------------

    async def _ensure_connected(self, config: Dict[str, Any]) -> BaseToolClient:
        """Lazily create and cache the client for a single toolset entry."""
        client_name = config["name"]
        if self._connecting is None:
            self._connecting = asyncio.Lock()
        async with self._connecting:             # two turns at once open one connection
            if client_name not in self._tool_clients:
                client = create_tool_client(config)
                tool_runtime.register(client)       # closed at exit even if the caller gives up
                await client.connect()
                self._tool_clients[client_name] = client
        return self._tool_clients[client_name]

    async def _ensure_connected_on_loop(self, config: Dict[str, Any]) -> BaseToolClient:
        return await tool_runtime.on_tool_loop(self._ensure_connected(config))

    async def _drop_client(self, client_name: str) -> None:
        client = self._tool_clients.pop(client_name, None)
        if client is not None:
            try:
                await client.close()
            except Exception:
                logger.debug("Could not close the connection %r", client_name, exc_info=True)

    async def get_tool_schemas(self) -> List[ToolSchema]:
        """Connect all toolset entries and return the aggregated tool schemas.

        A tool is offered under :func:`~motif_ai.core.tool_runtime.safe_tool_name` of its name.
        Two tools that end up with the same name raise ``ValueError``.
        """
        return await tool_runtime.on_tool_loop(self._get_tool_schemas())

    async def _get_tool_schemas(self) -> List[ToolSchema]:
        schemas: List[ToolSchema] = []
        owners: Dict[str, str] = {}
        originals: Dict[str, str] = {}
        for config in self.toolset:
            client = await self._ensure_connected(config)
            try:
                tools = await client.list_tools()
            except Exception as exc:
                if not (config.get("type") == "mcp" and is_connection_lost(exc)):
                    raise
                await self._drop_client(config["name"])      # the server was restarted
                tools = await (await self._ensure_connected(config)).list_tools()
            for tool in tools:
                name = tool_runtime.safe_tool_name(tool.name)
                if name in owners:
                    raise ValueError(
                        f"Agent {self.name!r} has two tools called {name!r}: {originals[name]!r} "
                        f"of {owners[name]!r} and {tool.name!r} of {config['name']!r}")
                owners[name], originals[name] = config["name"], tool.name
                schemas.append(replace(tool, name=name))
        self._tool_owner, self._tool_original = owners, originals
        return schemas

    async def invoke_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Call a specific tool by name, routing to the correct client.

        If the connection to an MCP server is lost during the call, a tool without effects is
        called once more on a new connection; a tool with effects raises
        ``ToolOutcomeUnknownError``, since it may have run.
        """
        replayer = current_replayer()
        if replayer is not None:                # a replay: from the record, as asked, or refused
            answer = replayer.tool(self, tool_name, arguments)
            if answer is not LIVE:
                return answer
        return await tool_runtime.on_tool_loop(self._invoke_tool(tool_name, arguments))

    async def _invoke_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        client_name = self._tool_owner.get(tool_name)
        if client_name is None:
            raise KeyError(
                f"Tool '{tool_name}' not found in any connected toolset client "
                f"for agent '{self.name}'"
            )
        config = next(c for c in self.toolset if c.get("name") == client_name)
        original = self._tool_original.get(tool_name, tool_name)
        client = await self._ensure_connected(config)
        try:
            async with tool_runtime.tool_call(config):
                return await client.call_tool(original, arguments)
        except Exception as exc:
            if not (config.get("type") == "mcp" and is_connection_lost(exc)):
                raise
            await self._drop_client(client_name)
            if self.tool_has_effects(tool_name):
                raise ToolOutcomeUnknownError(
                    f"The connection to {client_name!r} was lost while agent {self.name!r} called "
                    f"{original!r}, so it is not known whether it ran. The SDK does not repeat a "
                    "tool with effects on a guess: check what happened, then send the input again."
                ) from exc
            async with tool_runtime.tool_call(config):
                return await (await self._ensure_connected(config)).call_tool(original, arguments)

    async def _observed_tool_call(self, tool_name: str, arguments: Dict[str, Any], run: Any = None) -> str:
        """:meth:`invoke_tool` (or ``run()``), reported to the hook of the agent call it belongs to."""
        call = current_call()
        if run is None:
            def run():
                return self._call_tool(tool_name, arguments)
        if call is None:
            return await run()
        span_id = new_span_id()
        original = self._tool_original.get(tool_name, tool_name)
        call.tool_calls += 1
        _safe_emit(call.hook, ToolCallStart(
            trace_id=call.trace_id, span_id=span_id, parent_span_id=call.span_id,
            tool_name=original, arguments_preview=json.dumps(arguments, default=str)[:200]))
        started = time.time()
        failed, shown, raised = True, "", True
        try:
            result = await run()
            failed, shown, raised = result.startswith("Tool error:"), result, False
            return result
        except Exception as exc:
            shown = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            tool_io(call.span_id, span_id, arguments, shown, raised)
            _safe_emit(call.hook, ToolCallEnd(
                trace_id=call.trace_id, span_id=span_id, parent_span_id=call.span_id,
                tool_name=original, latency_s=time.time() - started, is_error=failed,
                result_preview=shown[:200]))

    # ------------------------------------------------------------------
    # A turn that can be suspended (an approval, a guardrail that may escalate) records its model
    # and tool calls as ops of the run, so that a resume answers the finished ones from the run
    # journal and nothing is asked or run twice (FR-HITL-04).  Any other agent is untouched.
    # ------------------------------------------------------------------

    def _durable(self) -> bool:
        if self.workflow is None or (current_sink() is None and current_replayer() is None):
            return False
        return bool(self._guardrails or getattr(self.workflow, "_guardrails", None)
                    or _guardrails.active() or self._has_approval()
                    or (_pauses.active() and _pauses.agent_durable(
                        self.workflow.name, self.name, bool(self.toolset))))

    def _has_approval(self) -> bool:
        return (any(entry.get("approval") for entry in self.toolset)
                or any(t.hosted_kind == "mcp" and _mcp.asks_approval(t.options) for t in self.hosted_tools))

    # -- --pause-on error: a failed model or tool call is put to a person --------------------------

    def _ask_error(self, what: str, exc: BaseException, effects: bool) -> str:
        """``retry``, ``continue`` or ``abort`` (an interrupt; runs off the event loop)."""
        from motif_ai.core import interrupts
        wf = getattr(self.workflow, "workflow_id", "")
        n = _pauses.take(f"error:{wf}:{self.name}:{what}")
        answer = interrupts.interrupt(
            {"agent": self.name, "call": what, "error": type(exc).__name__, "message": str(exc),
             "effects": effects},
            key=f"error:{wf}:{self.name}:{what}:{n}", workflow=self.workflow)
        return _pauses.error_answer(answer)

    def _error_outcome(self, action: str, what: str, exc: Exception, effects: bool,
                       is_tool: bool) -> Optional[str]:
        """What a person's answer means: ``None`` to retry, the text the model is told (a tool
        that is carried on past), or the error raised again."""
        if action == "retry":
            if effects:
                raise HumanRejectedError(
                    f"{what} has effects and may have run: it is not retried here (use "
                    "'motif-ai resume --retry-effects' once you know what happened)") from exc
            return None
        if action == "continue" and is_tool:
            return f"Tool error: {type(exc).__name__}: {exc}"
        raise exc

    async def _guarded(self, what: str, run, *, effects: bool = False, is_tool: bool = False):
        """``await run()``; with ``--pause-on error`` a failure is put to a person."""
        if not _pauses.on_error():
            return await run()
        while True:
            try:
                return await run()
            except (PolicyViolationError, HumanRejectedError, GuardBlockedError,
                    InterruptRequired):
                raise
            except Exception as exc:                     # RunSuspended and cancellation pass
                action = await offload(self._ask_error, what, exc, effects)
                text = self._error_outcome(action, what, exc, effects, is_tool)
                if text is not None:
                    return text

    def _guarded_sync(self, what: str, run):
        if not _pauses.on_error():
            return run()
        while True:
            try:
                return run()
            except (PolicyViolationError, HumanRejectedError, GuardBlockedError,
                    InterruptRequired):
                raise
            except Exception as exc:
                action = self._ask_error(what, exc, False)
                if self._error_outcome(action, what, exc, False, False) is None:
                    continue

    def _chat_recorded(self, messages: List[Message], kwargs: Dict[str, Any]) -> Any:
        node = ServiceNode(None, f"model:{self.name}",
                           lambda payload: _encode_reply(self.llm.chat(messages, **kwargs)))
        return _decode_reply(self._guarded_sync("model", lambda: node.execute(
            self.workflow, _model_payload(0, messages, None))))

    async def _chat_step(self, messages: List[Message], tools: Any, kwargs: Dict[str, Any]) -> Any:
        """One model call of the tool loop.  A reply the provider paused (``pause_turn``) is a message with
        ``meta["paused"]`` and the state to send back, so that the loop can go on; any other cut raises."""
        try:
            if tools is not None:
                return await self.llm.chat_async(messages, tools=tools, **kwargs)
            return await self.llm.chat_async(messages, **kwargs)
        except IncompleteReplyError as exc:
            if exc.reason != "pause_turn" or not exc.state:
                raise
            return Message(role="assistant", content=exc.partial, provider_state=exc.state,
                           meta={"paused": True})

    async def _chat_recorded_async(self, messages: List[Message], tools: Any,
                                   kwargs: Dict[str, Any], step: int) -> Any:
        async def ask(payload):
            return _encode_reply(await self._chat_step(messages, tools, kwargs))
        node = ServiceNode(None, f"model:{self.name}", ask)
        return _decode_reply(await self._guarded("model", lambda: node.execute_async(
            self.workflow, _model_payload(step, messages, tools))))

    async def _call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """:meth:`invoke_tool`; for a turn that can be suspended, an op of the run."""
        if not self._durable():
            return await self.invoke_tool(tool_name, arguments)

        async def run(args):
            return await self.invoke_tool(tool_name, args)
        effects = self.tool_has_effects(tool_name)
        node = ServiceNode(None, f"tool:{self.name}:{tool_name}", run, effects=effects)
        return await self._guarded(
            tool_name, lambda: node.execute_async(self.workflow, arguments),
            effects=effects, is_tool=True)

    def _needs_approval(self, tool_name: str) -> bool:
        if _mcp.is_approval(tool_name):                  # a provider's request to approve a hosted MCP tool
            return not _mcp.auto_approved(tool_name) or self._declared_point(tool_name) is not None
        owner = self._tool_owner.get(tool_name)
        original = self._tool_original.get(tool_name, tool_name)
        for config in self.toolset:
            if config.get("name") == owner:
                marked = config.get("approval", ())
                if marked == "all" or tool_name in marked or original in marked:
                    return True
        return self._declared_point(tool_name) is not None

    def _declared_point(self, tool_name: str):
        """The ``--approve`` point (launch-declared) that asks before this tool, if any."""
        if not _pauses.active() or self.workflow is None:
            return None
        return _pauses.approving(self.workflow.name, self.name, tool_name,
                                 self._tool_original.get(tool_name, tool_name),
                                 self.tool_has_effects(tool_name))

    def _tool_guards(self) -> List[Any]:
        return _guardrails.chain("tool", getattr(self.workflow, "_guardrails", None),
                                 self._guardrails)

    def _gated(self, tool_name: str) -> bool:
        return self._needs_approval(tool_name) or bool(self._tool_guards())

    async def _gate_tool(self, tool_name: str, arguments: Dict[str, Any], ask: Optional[bool] = None):
        """Approval, then the tool guardrails, before a tool runs.  Returns ``(arguments, None)``
        to go on (the arguments may have been edited) or ``(arguments, text)`` when the tool is
        not to run: the text is what the model is told.  ``ask`` says whether a person is asked
        (``None``: when the tool needs approval)."""
        from motif_ai.core import interrupts
        original = self._tool_original.get(tool_name, tool_name)
        try:
            if self._needs_approval(tool_name) if ask is None else ask:
                point = self._declared_point(tool_name)
                if point is not None:
                    _pauses.hit(point)
                with self._approval_lock:
                    n = self._approval_count[tool_name] = self._approval_count.get(tool_name, 0) + 1
                wf = getattr(self.workflow, "workflow_id", "")
                answer = await offload(
                    interrupts.interrupt,
                    {"agent": self.name, "tool": original, "arguments": arguments,
                     "approval": True},
                    key=f"approve:{wf}:{self.name}:{original}:{n}", workflow=self.workflow)
                action, value, reason = interrupts.verdict(answer)
                if action == "reject":
                    return arguments, f"Tool call rejected: {reason or 'not approved'}"
                if action == "edit":
                    if not isinstance(value, dict):
                        raise HumanRejectedError("an edit of tool arguments must be an object")
                    arguments = value
            guards = self._tool_guards()
            if guards:
                _guardrails_value = await _guardrails.run_async(
                    guards, self.workflow, self.name, "tool", arguments, tool=original,
                    arguments=arguments)
                if isinstance(_guardrails_value, dict):
                    arguments = _guardrails_value
        except GuardBlockedError as exc:
            return arguments, f"Tool call blocked by a guardrail: {exc.reason}"
        except HumanRejectedError as exc:
            return arguments, f"Tool call rejected: {exc.reason}"
        return arguments, None

    def tool_has_effects(self, tool_name: str) -> bool:
        """Whether a tool is marked as having effects (a payment, an email, a write).

        Mark them in the toolset entry: ``{"name": "bank", ..., "effects": ["transfer"]}`` for
        some tools of a server, or ``"effects": "all"``.  When an interrupted turn is finished
        after a restart, a tool with effects is never called again for a request that was
        already answered: the recorded result is used.  A tool that is not marked is taken to
        be read-only and is simply called again.
        """
        owner = self._tool_owner.get(tool_name)
        for config in self.toolset:
            if config.get("name") == owner:
                marked = config.get("effects", ())
                original = self._tool_original.get(tool_name, tool_name)
                return marked == "all" or tool_name in marked or original in marked
        return False

    def has_effects(self) -> bool:
        """Whether any tool of this agent is marked as having effects (see
        :meth:`tool_has_effects`).  The runtime completes a call to such an agent before the
        next statement runs (FR-INF-04).  Judged from the toolset entries, so it does not need
        the tool servers to be connected."""
        return any(bool(config.get("effects")) for config in self.toolset)

    async def close(self) -> None:
        """Close all cached tool-client connections."""
        if self._tool_clients:
            await tool_runtime.on_tool_loop(self._close_clients())

    async def _close_clients(self) -> None:
        for client_name in list(self._tool_clients):
            await self._drop_client(client_name)
        self._tool_owner.clear()
        self._tool_original.clear()

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(
        self,
        context: Optional[Union[str, List[Message]]] = None,
        *,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> Message:
        """Run the agent synchronously and return the assistant reply.

        ``system_prompt`` replaces :attr:`system_prompt` for this call only; the
        agent's own prompt is never changed.

        Conversation history is normally managed by the owning
        :class:`~motif_ai.core.workflow.Workflow`; ``context`` is filled
        automatically when called via :meth:`~motif_ai.core.workflow.Workflow.send`.
        Pass ``context`` manually only when invoking the agent standalone.

        Parameters
        ----------
        context:
            Either a plain string (appended as a user message) or a list of
            :class:`~motif_ai.core.llm.Message` objects representing the
            full conversation history so far.
        **kwargs:
            Forwarded to the underlying LLM (e.g. ``temperature``, ``max_tokens``).
        """
        if self.toolset or self.hosted_tools:
            # Tools are called on the SDK's tool loop, as in execute_async.
            return tool_runtime.run_sync(self.execute_async(
                context, system_prompt=system_prompt, **kwargs))
        if self.llm is None:
            raise ValueError(
                f"Agent '{self.name}' has no LLM configured. "
                "Pass llm=... when constructing AgentNode."
            )
        messages: List[Message] = []
        prompt = self.system_prompt if system_prompt is None else system_prompt
        if prompt:
            messages.append(Message(role="system", content=prompt))
        if isinstance(context, str):
            messages.append(Message(role="user", content=context))
        elif context:
            messages.extend(context)
        if _policy.active():
            _policy.gate_model(self.workflow, self.name)
        if self._durable():
            return self._chat_recorded(messages, kwargs)
        return self.llm.chat(messages, **kwargs)

    @property
    def can_stream(self) -> bool:
        """Whether a reply can be read as it is written: the model streams and no tools
        are configured (tool-use calls wait for the whole reply)."""
        return (self.llm is not None and bool(getattr(self.llm, "supports_streaming", False))
                and not self.toolset)

    @property
    def streams_replies(self) -> bool:
        """Whether ``Workflow.stream`` reads this agent's reply as it is written: the model streams.  An agent
        with tools streams too: the text of each step as it is written, the tools run between the steps."""
        return self.llm is not None and bool(getattr(self.llm, "supports_streaming", False))

    def stream_execute(
        self,
        context: Optional[Union[str, List[Message]]] = None,
        *,
        system_prompt: Optional[str] = None,
        tool_journal: Any = None,
        steps: bool = False,
        final: bool = False,
        events: bool = False,
        previews: bool = False,
        **kwargs: Any,
    ) -> Iterator[Any]:
        """Like :meth:`execute`, but yields the reply as it is written.  With ``final=True`` the last item is a
        :class:`~motif_ai.core.streaming.FinalReply` with the whole reply (what memory keeps of a turn is in it).
        A ``final`` stream also holds the media the model makes (:class:`~motif_ai.core.providers.base.MediaDelta`, as
        ``LLM.stream_events`` yields them); the reader of it decides what to do with those.  With ``events=True``
        an agent with tools also yields a ``ToolCallStart`` before the tools of a step run and a ``ToolCallEnd``
        after (names and outcome; ``previews=True`` adds the first 200 characters of arguments and results).
        Without them the stream is text only, as it always was.

        A model without streaming yields the whole reply as one chunk.  An agent with tools (``toolset`` or
        ``hosted_tools``) runs its tool loop: the text of every model call is yielded as it is written, the
        tools run (approval, guardrails, journal and durable recording as in :meth:`execute_async`) between the
        calls, and the pieces of the calls are told apart by ``"\n\n"``, or with ``steps=True`` by
        ``STEP_BREAK``, after which what was yielded earlier is not the reply.  ``tool_journal`` is the one
        :meth:`~motif_ai.core.workflow.Workflow` gives when memory is on.
        """
        if self.llm is None:
            raise ValueError(
                f"Agent '{self.name}' has no LLM configured. "
                "Pass llm=... when constructing AgentNode."
            )
        messages: List[Message] = []
        prompt = self.system_prompt if system_prompt is None else system_prompt
        if prompt:
            messages.append(Message(role="system", content=prompt))
        if isinstance(context, str):
            messages.append(Message(role="user", content=context))
        elif context:
            messages.extend(context)
        if self.toolset or self.hosted_tools:
            return (yield from self._stream_tool_loop(messages, kwargs, tool_journal, steps, final, events, previews))
        if _policy.active():
            _policy.gate_model(self.workflow, self.name)
        read = getattr(self.llm, "stream_events", None) if final else None
        if read is not None:
            for event in read(messages, **kwargs):
                if isinstance(event, TextDelta):
                    yield event.text
                elif isinstance(event, MediaDelta):
                    yield event                                  # whoever reads a ``final`` stream decides what to do with it
                elif isinstance(event, StreamFinished):
                    yield FinalReply(event.message)
            return
        stream_chat = getattr(self.llm, "stream_chat", None)
        if stream_chat is None:
            yield self.llm.chat(messages, **kwargs).content or ""
            return
        yield from stream_chat(messages, **kwargs)

    # -- streaming with tools ------------------------------------------------------------------

    def _stream_tool_loop(self, messages: List[Message], kwargs: Dict[str, Any], tool_journal: Any,
                          steps: bool, final: bool = False, events: bool = False,
                          previews: bool = False) -> Iterator[Any]:
        """The tool loop of :meth:`execute_async`, with each model call read as a stream."""
        durable = self._durable()
        tools = tool_runtime.run_sync(self._tool_list())
        paused = 0
        first = len(messages)                              # what the loop adds is the steps of the turn
        for step in range(10):
            if _policy.active():
                _policy.gate_model(self.workflow, self.name)
            spoke = [False]
            response = yield from self._stream_step(messages, tools, kwargs, step, durable, spoke, events or final)
            if (getattr(response, "meta", None) or {}).get("paused"):
                paused += 1
                if paused > MAX_PAUSES:
                    raise IncompleteReplyError(
                        f"The provider paused the turn {paused} times; agent {self.name!r} stops continuing it",
                        partial=response.content or "", reason="pause_turn")
                messages.append(Message(role="assistant", content=response.content,
                                        provider_state=response.provider_state, meta={"paused": True}))
                continue
            if not isinstance(response, ToolCallMessage):
                if final:
                    yield FinalReply(response, steps=[m for m in messages[first:] if m.tool_calls or m.role == "tool"])
                return
            if spoke[0]:                                   # what was said before the tools ran is not the reply
                yield STEP_BREAK if steps else "\n\n"
            marks = self._tool_marks(response, previews) if events else None
            if marks:
                yield from (start for start, _ in marks)
            tool_runtime.run_sync(self._tool_round(response, messages, None, tool_journal, durable))
            if marks:
                yield from self._tool_ends(response, messages, marks, previews)
        yield "[Tool-use loop budget exhausted]"

    def _tool_marks(self, response: ToolCallMessage, previews: bool) -> List[Any]:
        """``(ToolCallStart, span id)`` for each call a reply asks for, made before the tools run."""
        call = current_call()
        trace, parent = (call.trace_id, call.span_id) if call is not None else ("", "")
        marks = []
        for req in response.tool_calls:
            span = new_span_id()
            shown = json.dumps(req.arguments, default=str)[:200] if previews else ""
            marks.append((ToolCallStart(trace_id=trace, span_id=span, parent_span_id=parent,
                                        tool_name=self._tool_original.get(req.tool_name, req.tool_name),
                                        arguments_preview=shown), span))
        return marks

    def _tool_ends(self, response: ToolCallMessage, messages: List[Message], marks: List[Any],
                   previews: bool) -> Iterator[Any]:
        """The ``ToolCallEnd`` of each call of a round, from what was told to the model."""
        told = {m.tool_call_id: m.content for m in messages[-len(response.tool_calls):] if m.role == "tool"}
        for req, (start, span) in zip(response.tool_calls, marks):
            result = told.get(req.tool_call_id) or ""
            yield ToolCallEnd(trace_id=start.trace_id, span_id=span, parent_span_id=start.parent_span_id,
                              tool_name=start.tool_name, is_error=result.startswith("Tool error:"),
                              result_preview=result[:200] if previews else "")

    def _stream_step(self, messages: List[Message], tools: Any, kwargs: Dict[str, Any], step: int,
                     durable: bool, spoke: List[bool], events: bool = False) -> Iterator[Any]:
        """One model call read as a stream; yields its text and returns the reply whole (a paused turn is a
        message with ``meta["paused"]``)."""
        if not durable:
            return (yield from self._model_events(messages, tools, kwargs, None, spoke, events))
        # a turn that can suspend records the call as an op of the run (a resume answers it from the record,
        # whole), so the call runs on its own thread and its pieces come back through a queue
        pieces: "queue.Queue[Any]" = queue.Queue()
        box: Dict[str, Any] = {}

        def work() -> None:
            def ask(payload):
                gen = self._model_events(messages, tools, kwargs, pieces.put, spoke, events)
                try:
                    while True:
                        next(gen)
                except StopIteration as stop:
                    return _encode_reply(stop.value)
            node = ServiceNode(None, f"model:{self.name}", ask)
            try:
                box["reply"] = _decode_reply(self._guarded_sync("model", lambda: node.execute(
                    self.workflow, _model_payload(step, messages, tools))))
            except BaseException as exc:                   # noqa: BLE001 - raised again in the caller
                box["error"] = exc
            finally:
                pieces.put(_DONE)

        thread = threading.Thread(target=contextvars.copy_context().run, args=(work,),
                                  name="motif-model-step", daemon=True)
        thread.start()
        said = False
        while (piece := pieces.get()) is not _DONE:
            said = True
            yield piece
        thread.join()
        if "error" in box:
            raise box["error"]
        reply = box["reply"]
        if not said and reply.content:                     # answered from the record: one piece
            spoke[0] = True
            yield reply.content
        if not said and events:                            # and its media, whole
            for index, part in enumerate(getattr(reply, "parts", None) or ()):
                if part.data is not None:
                    yield MediaDelta(index, part.kind, part.mime_type or "", part.data)
        return reply

    def _model_events(self, messages: List[Message], tools: Any, kwargs: Dict[str, Any], sink: Any,
                      spoke: List[bool], media: bool = False) -> Iterator[Any]:
        """Read ``stream_events`` of one call: text goes to ``sink`` (or is yielded when there is none), and so does
        media when ``media`` asks for it; returns the reply whole."""
        events = getattr(self.llm, "stream_events", None)
        final: Any = None
        try:
            if events is None:
                final = self.llm.chat(messages, tools=tools, **kwargs) if tools else self.llm.chat(messages, **kwargs)
                if final.content:
                    spoke[0] = True
                    if sink is None:
                        yield final.content
                    else:
                        sink(final.content)
                if media:                                  # a model that does not stream: its media, whole
                    for index, part in enumerate(getattr(final, "parts", None) or ()):
                        if part.data is not None:
                            delta = MediaDelta(index, part.kind, part.mime_type or "", part.data)
                            if sink is None:
                                yield delta
                            else:
                                sink(delta)
                return final
            for event in events(messages, tools=tools or None, **kwargs):
                if isinstance(event, TextDelta):
                    spoke[0] = True
                    if sink is None:
                        yield event.text
                    else:
                        sink(event.text)
                elif isinstance(event, MediaDelta):
                    if media:
                        if sink is None:
                            yield event
                        else:
                            sink(event)
                elif isinstance(event, StreamFinished):
                    final = event.message
        except IncompleteReplyError as exc:
            if exc.reason != "pause_turn" or not exc.state:
                raise
            return Message(role="assistant", content="", provider_state=exc.state, meta={"paused": True})
        return final

    async def _tool_list(self) -> List[ToolSchema]:
        """The tools offered to the model: those of the toolset (connected now) and the provider-run ones."""
        own = await self.get_tool_schemas() if self.toolset else []
        return own + list(self.hosted_tools)

    async def _answer_approval(self, req: Any, durable: bool) -> str:
        """A provider's request to approve a tool of a hosted MCP server: ``APPROVED`` only when a rule
        (``llm.mcp_auto_approve``) or a person says so and no guardrail changes the call; any other text refuses
        it.  Nothing is run, and a request nobody can decide is refused."""
        name = req.tool_name
        if _mcp.approval_label(name) not in {t.options.get("server_label") for t in self.hosted_tools
                                             if t.hosted_kind == "mcp"}:
            return "rejected: not an MCP server of this agent"
        tool = name[4:].partition(".")[2]
        verdict = _mcp.approver_says(_mcp.approval_label(name), tool, req.arguments, self.name)
        if verdict is False:                              # an approver's refusal is final
            return "rejected: refused by the approver"
        decided = verdict is True or _mcp.auto_approved(name)     # a rule or an approver: nobody is asked
        if not durable:
            return _mcp.APPROVED if decided else "rejected: nobody can be asked to approve it in this run"
        arguments, result = await self._gate_tool(
            name, req.arguments, ask=(not decided) or self._declared_point(name) is not None)
        if result is not None:
            return result
        if arguments != req.arguments:                   # an edit (or a guardrail's change) cannot reach the server
            return "rejected: the arguments of an approval cannot be changed"
        return _mcp.APPROVED

    async def _tool_round(self, response: ToolCallMessage, messages: List[Message],
                          transcript: Optional[List[Message]], tool_journal: Any, durable: bool) -> None:
        """Run the tools a reply asked for and add the request and the results to ``messages``."""
        requested = Message(role="assistant", content=response.content, tool_calls=response.tool_calls,
                            provider_state=response.provider_state, meta=response.meta)
        messages.append(requested)
        if transcript is not None:
            transcript.append(requested)
        if tool_journal is not None:        # before any call runs: what is about to be asked
            # Stored off the event loop, and awaited: it is on record before a tool runs.
            await asyncio.shield(offload(tool_journal.request, response.content, [
                (r.tool_call_id, r.tool_name, r.arguments) for r in response.tool_calls]))
        for req in response.tool_calls:
            result, arguments = None, req.arguments
            if _policy.active():                      # the policy comes before any approval
                _policy.check_tool(self.name, req.tool_name,
                                   self._tool_original.get(req.tool_name, req.tool_name),
                                   self.tool_has_effects(req.tool_name))
            if _mcp.is_approval(req.tool_name):          # answered, never run: the provider runs the tool
                result = await self._observed_tool_call(
                    req.tool_name, req.arguments, run=lambda req=req: self._answer_approval(req, durable))
            elif durable and self._gated(req.tool_name):   # approval, tool guardrails (FR-HITL-02)
                arguments, result = await self._gate_tool(req.tool_name, req.arguments)
            if result is None and tool_journal is not None and not durable \
                    and self.tool_has_effects(req.tool_name):
                result = tool_journal.lookup(req.tool_name, req.arguments)
            if result is None:
                result = await self._observed_tool_call(req.tool_name, arguments)
            if tool_journal is not None:
                await asyncio.shield(offload(
                    tool_journal.result, req.tool_call_id, result))
            answered = Message(role="tool", content=result, tool_call_id=req.tool_call_id)
            messages.append(answered)
            if transcript is not None:
                transcript.append(answered)

    async def execute_async(
        self,
        context: Optional[Union[str, List[Message]]] = None,
        *,
        system_prompt: Optional[str] = None,
        transcript: Optional[List[Message]] = None,
        tool_journal: Any = None,
        **kwargs: Any,
    ) -> Message:
        """Run the agent asynchronously with a full tool-use loop.

        ``system_prompt`` replaces :attr:`system_prompt` for this call only.  When
        ``transcript`` is a list, the messages exchanged during the tool-use loop
        (assistant tool requests and tool results) are appended to it.  ``tool_journal`` (given
        by the workflow when memory is on) stores each request and result as it happens, and
        answers a repeated request for a tool with effects from the record.

        When no toolset is configured the behaviour is identical to
        :meth:`execute` but runs inside the event loop.  When a toolset is
        present, tool schemas are fetched, passed to the LLM via
        :meth:`~motif_ai.core.llm.LLM.chat_async`, and each
        :class:`~motif_ai.core.llm.ToolCallMessage` is resolved by invoking
        the matching tool client.  The loop runs until the LLM returns a plain
        :class:`~motif_ai.core.llm.Message` or the iteration budget (10) is
        exceeded.
        """
        if self.llm is None:
            raise ValueError(
                f"Agent '{self.name}' has no LLM configured. "
                "Pass llm=... when constructing AgentNode."
            )
        messages: List[Message] = []
        prompt = self.system_prompt if system_prompt is None else system_prompt
        if prompt:
            messages.append(Message(role="system", content=prompt))
        if isinstance(context, str):
            messages.append(Message(role="user", content=context))
        elif context:
            messages.extend(context)

        durable = self._durable()
        if not self.toolset and not self.hosted_tools:
            if _policy.active():
                await offload(_policy.gate_model, self.workflow, self.name)
            if durable:
                return await self._chat_recorded_async(messages, None, kwargs, 0)
            return await self.llm.chat_async(messages, **kwargs)

        tools = await self._tool_list()
        paused = 0

        for step in range(10):
            if _policy.active():
                await offload(_policy.gate_model, self.workflow, self.name)
            if durable:
                response = await self._chat_recorded_async(messages, tools, kwargs, step)
            else:
                response = await self._chat_step(messages, tools, kwargs)
            if (getattr(response, "meta", None) or {}).get("paused"):    # pause_turn: send the turn back
                paused += 1
                if paused > MAX_PAUSES:
                    raise IncompleteReplyError(
                        f"The provider paused the turn {paused} times; agent {self.name!r} stops continuing it",
                        partial=response.content or "", reason="pause_turn")
                messages.append(Message(role="assistant", content=response.content,
                                        provider_state=response.provider_state, meta={"paused": True}))
                continue
            if not isinstance(response, ToolCallMessage):
                return response
            await self._tool_round(response, messages, transcript, tool_journal, durable)

        return Message(role="assistant", content="[Tool-use loop budget exhausted]")


# ---------------------------------------------------------------------------
# Service node
# ---------------------------------------------------------------------------

class ServiceNode(BaseNode):
    """Wraps an arbitrary Python callable for data work.

    Services are intended for pre/post-processing steps such as loading data,
    parsing inputs, or formatting outputs.  They register with the workflow on
    construction and expose a simple :meth:`execute` interface.

    Parameters
    ----------
    workflow:
        The owning :class:`~motif_ai.core.workflow.Workflow`.
    name:
        Unique identifier within the workflow.
    service_fn:
        Any callable ``(*args, **kwargs) -> Any``.
    properties:
        Arbitrary key/value metadata forwarded to the graph layer.
    effects:
        ``True`` if the callable changes something outside its return value (writes a file,
        sends a message) or calls agents of the workflow.  The runtime then completes the call
        before the next statement of the application runs (FR-INF-04); without it the call may
        overlap the statements that follow it.  Has no effect outside the runtime.
    cpu_bound:
        ``True`` if the callable is CPU-bound Python.  The runtime then runs it on a worker
        process, so it neither holds the GIL against the other turns nor limits them to one core;
        the op is recorded as for any service.  The callable must be importable by name (a
        function of a module, not a lambda, a nested function or one defined in the entry script)
        and its arguments and result picklable; if not, it runs on a thread, with a warning.
        Not allowed together with ``effects`` (a worker cannot call the agents of the workflow)
        or with a coroutine function.  Has no effect outside the runtime.
    isolation:
        ``"process"`` is ``cpu_bound=True`` that fails (``IsolationUnavailableError``) instead of
        falling back to a thread.
    """

    def __init__(
        self,
        workflow: Optional["Workflow"],
        name: str,
        service_fn: Callable[..., Any],
        properties: Optional[Dict[str, Any]] = None,
        effects: bool = False,
        cpu_bound: bool = False,
        isolation: Optional[str] = None,
    ) -> None:
        super().__init__(name, "service", properties, workflow=workflow)
        if isolation not in (None, "process"):
            raise ValueError(f"isolation must be None or 'process', got {isolation!r}")
        self.service_fn = service_fn
        self.effects = bool(effects)
        self.isolation = isolation
        self.cpu_bound = bool(cpu_bound) or isolation == "process"
        self._warned_thread = False
        self._thread_only = False             # the callable itself cannot go to a worker
        if self.cpu_bound:
            if self.effects:
                raise ValueError(f"service {name!r}: cpu_bound with effects=True is not allowed: "
                                 "a worker process cannot call the agents of the workflow")
            if inspect.iscoroutinefunction(service_fn):
                raise ValueError(f"service {name!r}: a coroutine function cannot be cpu_bound")
            self._check_isolation()

    def _check_isolation(self) -> None:
        """At build time: say now if the callable cannot go to a worker (when a runner is set)."""
        runner = _isolation.runner()
        reason = runner.check(self.service_fn) if runner is not None else None
        if reason is not None:
            self._not_isolated(reason)
            self._thread_only = True

    def _not_isolated(self, reason: str) -> None:
        text = f"service {self.name!r} cannot run on a worker process: {reason}"
        if self.isolation == "process":
            raise IsolationUnavailableError(text)
        if not self._warned_thread:
            self._warned_thread = True
            logger.warning("%s; it runs on a thread", text)

    def _invoke(self, args: tuple, kwargs: dict, op: Any = None) -> Any:
        """The call itself: on a worker process for a ``cpu_bound`` node under the runtime.  The
        CPU time of the worker is added to the op's own."""
        if self.cpu_bound and not self._thread_only:
            runner = _isolation.runner()
            if runner is not None:
                token = _isolation.charge_to(lambda seconds: op_add_cpu(op, seconds))
                try:
                    return runner.run(self.name, self.service_fn, args, kwargs)
                except IsolationUnavailableError as exc:
                    if self.isolation == "process":
                        raise
                    self._not_isolated(str(exc))
                finally:
                    _isolation.reset_charge(token)
        return self.service_fn(*args, **kwargs)

    def execute(self, workflow: "Workflow", *args: Any, **kwargs: Any) -> Any:
        """Invoke the wrapped callable.

        ``workflow`` is accepted as the first positional argument so that the
        service can inspect workflow state or route results if needed, but it
        is not forwarded to ``service_fn`` — pass it explicitly inside your
        function if required.

        Under the runtime the call is an op of the run: its inputs, output or error and CPU
        time are recorded (FR-APP-05).  Otherwise this is just the call.
        """
        if _pauses.active() and self.workflow is not None:
            return self._paused(workflow, args, kwargs)
        return self._call(workflow, args, kwargs)

    def _call(self, workflow: "Workflow", args: tuple, kwargs: dict) -> Any:
        replayer = current_replayer()
        if replayer is not None:                # a replay: answered from the record, or live
            answer = replayer.service(workflow, "service", self, args, kwargs)
            if answer is not LIVE:
                return answer
        return self._execute(workflow, args, kwargs, None)

    def _execute(self, workflow: "Workflow", args: tuple, kwargs: dict, box: Optional[list]) -> Any:
        """:meth:`execute`.  ``box`` receives the op id when the caller marks the return itself
        (an async caller does, in its own context)."""
        op = self._begin("service", workflow, args, kwargs)
        if op is None:
            return self._invoke(args, kwargs)
        if box is not None:
            box.append(op.call_id)
        try:
            with service_scope(op):
                result = self._invoke(args, kwargs, op)
        except BaseException as exc:
            op_end(op, workflow, None, None, None, exc)
            if box is None:
                mark_returned(op.call_id)
            raise
        op_end(op, workflow, result)
        if box is None:
            mark_returned(op.call_id)
        return result

    async def execute_async(self, workflow: "Workflow", *args: Any, **kwargs: Any) -> Any:
        """Async variant of :meth:`execute`: a coroutine function is awaited on the event loop,
        any other callable runs in the SDK's worker pool so that it does not block the loop."""
        if _pauses.active() and self.workflow is not None:
            return await self._paused_async(workflow, args, kwargs)
        return await self._call_async(workflow, args, kwargs)

    async def _call_async(self, workflow: "Workflow", args: tuple, kwargs: dict) -> Any:
        replayer = current_replayer()
        if replayer is not None:                # a replay: answered from the record, or live
            # recorded as an async call only when the function is a coroutine function
            kind = "service_async" if inspect.iscoroutinefunction(self.service_fn) else "service"
            answer = replayer.service(workflow, kind, self, args, kwargs)
            if answer is not LIVE:
                return answer
        if current_sink() is None:
            if inspect.iscoroutinefunction(self.service_fn):
                return await self.service_fn(*args, **kwargs)
            return await offload(self._invoke, args, kwargs)
        box: list = []
        try:
            if not inspect.iscoroutinefunction(self.service_fn):
                return await offload(self._execute, workflow, args, kwargs, box)
            # a task copies the context, so the CPU account bound for the op stays out of the caller's
            return await asyncio.create_task(
                cpu_timed(self._recorded_coroutine(workflow, args, kwargs, box), CpuAccount()))
        finally:
            mark_returned(box[0] if box else None)         # in the caller's own context

    async def _recorded_coroutine(self, workflow: "Workflow", args: tuple, kwargs: dict,
                                  box: list) -> Any:
        op = self._begin("service_async", workflow, args, kwargs)
        if op is not None:
            box.append(op.call_id)
        try:
            with service_scope(op):
                result = await self.service_fn(*args, **kwargs)
        except BaseException as exc:
            op_end(op, workflow, None, None, None, exc)
            raise
        op_end(op, workflow, result)
        return result

    # -- launch-declared pauses (--pause-before / --pause-after on a service node) ------------------

    def _pause_ask(self, when: str, workflow: "Workflow", point, body: Dict[str, Any]):
        from motif_ai.core import interrupts
        _pauses.hit(point)
        wf = getattr(self.workflow, "workflow_id", "")
        n = _pauses.take(f"{when}:{wf}:{self.name}")
        return interrupts.verdict(interrupts.interrupt(
            {"pause": when, "selector": point.text, "node": self.name, **body},
            key=f"pause:{when}:{wf}:{self.name}:{n}", workflow=workflow))

    def _pause_before(self, workflow: "Workflow", args: tuple, kwargs: dict) -> tuple:
        for point in _pauses.service_points(self.workflow.name, self.name, _pauses.BEFORE):
            action, value, reason = self._pause_ask(
                "before", workflow, point, {"arguments": {"args": list(args), "kwargs": kwargs}})
            if action == "reject":
                raise HumanRejectedError(reason or f"{self.name} was not allowed to run")
            if action == "edit":
                if not (isinstance(value, dict) and isinstance(value.get("args", []), list)
                        and isinstance(value.get("kwargs", {}), dict)):
                    raise HumanRejectedError("an edit of a service call needs "
                                             '{"args": [...], "kwargs": {...}}')
                args, kwargs = tuple(value.get("args", [])), dict(value.get("kwargs", {}))
        return args, kwargs

    def _pause_after(self, workflow: "Workflow", result: Any) -> Any:
        for point in _pauses.service_points(self.workflow.name, self.name, _pauses.AFTER):
            action, value, reason = self._pause_ask("after", workflow, point, {"result": result})
            if action == "reject":
                raise HumanRejectedError(reason or f"the result of {self.name} was rejected")
            if action == "edit":
                result = value
        return result

    def _paused(self, workflow: "Workflow", args: tuple, kwargs: dict) -> Any:
        args, kwargs = self._pause_before(workflow, args, kwargs)
        return self._pause_after(workflow, self._call(workflow, args, kwargs))

    async def _paused_async(self, workflow: "Workflow", args: tuple, kwargs: dict) -> Any:
        # an interrupt waits on a person: off the event loop, like the tool approval
        if _pauses.service_points(self.workflow.name, self.name, _pauses.BEFORE):
            args, kwargs = await offload(self._pause_before, workflow, args, kwargs)
        result = await self._call_async(workflow, args, kwargs)
        if _pauses.service_points(self.workflow.name, self.name, _pauses.AFTER):
            result = await offload(self._pause_after, workflow, result)
        return result

    def _begin(self, kind: str, workflow: "Workflow", args: tuple, kwargs: dict):
        """Report the start of a call to the recorder: its token, or ``None`` when nothing is
        recorded (plain mode)."""
        if current_sink() is None:
            return None
        call = current_call()                   # inside an agent turn or its tool: the parent op
        op = op_begin(workflow, kind, self.name, new_span_id(), call.span_id if call else "")
        op_service_inputs(op, args, kwargs)
        return op
