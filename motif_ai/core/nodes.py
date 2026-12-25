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
import inspect
import json
import logging
import time
from dataclasses import replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Union

from motif_ai.core.executor import offload
from motif_ai.core import guardrails as _guardrails
from motif_ai.core import tool_runtime
from motif_ai.core.replay_hook import LIVE, current_replayer
from motif_ai.core.exceptions import ToolOutcomeUnknownError
from motif_ai.core.llm import LLM, Message, ToolCallMessage, ToolSchema
from motif_ai.core.provenance_sink import (
    CpuAccount, cpu_timed, current_sink, op_begin, op_end, op_service_inputs, service_scope,
    mark_returned, tool_io)
from motif_ai.core.observability import (
    ToolCallEnd, ToolCallStart, _safe_emit, current_call, new_span_id)
from motif_ai.core.tool_clients import BaseToolClient, create_tool_client, is_connection_lost

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base node
# ---------------------------------------------------------------------------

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

        # toolset: list of server-config dicts
        self.toolset: List[Dict[str, Any]] = toolset or []
        for entry in self.toolset:
            tool_runtime.check_max_concurrency(entry)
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

    async def _observed_tool_call(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """:meth:`invoke_tool`, reported to the hook of the agent call it belongs to."""
        call = current_call()
        if call is None:
            return await self.invoke_tool(tool_name, arguments)
        span_id = new_span_id()
        original = self._tool_original.get(tool_name, tool_name)
        call.tool_calls += 1
        _safe_emit(call.hook, ToolCallStart(
            trace_id=call.trace_id, span_id=span_id, parent_span_id=call.span_id,
            tool_name=original, arguments_preview=json.dumps(arguments, default=str)[:200]))
        started = time.time()
        failed, shown, raised = True, "", True
        try:
            result = await self.invoke_tool(tool_name, arguments)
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
        if self.toolset:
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
        return self.llm.chat(messages, **kwargs)

    @property
    def can_stream(self) -> bool:
        """Whether a reply can be read as it is written: the model streams and no tools
        are configured (tool-use calls wait for the whole reply)."""
        return (self.llm is not None and bool(getattr(self.llm, "supports_streaming", False))
                and not self.toolset)

    def stream_execute(
        self,
        context: Optional[Union[str, List[Message]]] = None,
        *,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Like :meth:`execute`, but yields the reply as it is written.

        A model without streaming yields the whole reply as one chunk.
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
        stream_chat = getattr(self.llm, "stream_chat", None)
        if stream_chat is None:
            yield self.llm.chat(messages, **kwargs).content or ""
            return
        yield from stream_chat(messages, **kwargs)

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

        if not self.toolset:
            return await self.llm.chat_async(messages, **kwargs)

        tools = await self.get_tool_schemas()

        for _ in range(10):
            response = await self.llm.chat_async(messages, tools=tools, **kwargs)
            if not isinstance(response, ToolCallMessage):
                return response

            requested = Message(role="assistant", content=response.content,
                                tool_calls=response.tool_calls)
            messages.append(requested)
            if transcript is not None:
                transcript.append(requested)
            if tool_journal is not None:        # before any call runs: what is about to be asked
                # Stored off the event loop, and awaited: it is on record before a tool runs.
                await asyncio.shield(offload(tool_journal.request, response.content, [
                    (r.tool_call_id, r.tool_name, r.arguments) for r in response.tool_calls]))
            for req in response.tool_calls:
                result = None
                if tool_journal is not None and self.tool_has_effects(req.tool_name):
                    result = tool_journal.lookup(req.tool_name, req.arguments)
                if result is None:
                    result = await self._observed_tool_call(req.tool_name, req.arguments)
                if tool_journal is not None:
                    await asyncio.shield(offload(
                        tool_journal.result, req.tool_call_id, result))
                answered = Message(role="tool", content=result, tool_call_id=req.tool_call_id)
                messages.append(answered)
                if transcript is not None:
                    transcript.append(answered)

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
    """

    def __init__(
        self,
        workflow: Optional["Workflow"],
        name: str,
        service_fn: Callable[..., Any],
        properties: Optional[Dict[str, Any]] = None,
        effects: bool = False,
    ) -> None:
        super().__init__(name, "service", properties, workflow=workflow)
        self.service_fn = service_fn
        self.effects = bool(effects)

    def execute(self, workflow: "Workflow", *args: Any, **kwargs: Any) -> Any:
        """Invoke the wrapped callable.

        ``workflow`` is accepted as the first positional argument so that the
        service can inspect workflow state or route results if needed, but it
        is not forwarded to ``service_fn`` — pass it explicitly inside your
        function if required.

        Under the runtime the call is an op of the run: its inputs, output or error and CPU
        time are recorded (FR-APP-05).  Otherwise this is just the call.
        """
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
            return self.service_fn(*args, **kwargs)
        if box is not None:
            box.append(op.call_id)
        try:
            with service_scope(op):
                result = self.service_fn(*args, **kwargs)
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
            return await offload(self.service_fn, *args, **kwargs)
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

    def _begin(self, kind: str, workflow: "Workflow", args: tuple, kwargs: dict):
        """Report the start of a call to the recorder: its token, or ``None`` when nothing is
        recorded (plain mode)."""
        if current_sink() is None:
            return None
        call = current_call()                   # inside an agent turn or its tool: the parent op
        op = op_begin(workflow, kind, self.name, new_span_id(), call.span_id if call else "")
        op_service_inputs(op, args, kwargs)
        return op
