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
from typing import Any, Callable, Dict, Iterator, List, Optional, Union

from motif_ai.core.llm import LLM, Message, ToolCallMessage, ToolSchema
from motif_ai.core.tool_clients import BaseToolClient, create_tool_client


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
    ) -> None:
        super().__init__(name, "agent", properties, workflow=workflow)
        if graph not in (None, "workflow", "agent"):
            raise ValueError('graph must be "workflow", "agent" or None')
        #: ``"workflow"``: in the state graph the workflow's agents share; ``"agent"``: in one of
        #: its own; ``None`` (default): as ``MemoryConfig.graph`` says.
        self.graph: Optional[str] = graph
        self.role: Optional[str] = role
        self.tasks: List[str] = tasks or []
        self.goals: List[str] = goals or []
        self.backstory: Optional[str] = backstory
        self.system_prompt: Optional[str] = system_prompt
        self.llm: Optional[LLM] = llm

        # toolset: list of server-config dicts
        self.toolset: List[Dict[str, Any]] = toolset or []
        # lazily populated on first use: server name -> client
        self._tool_clients: Dict[str, BaseToolClient] = {}
        # maps tool name -> owning server name
        self._tool_owner: Dict[str, str] = {}

        if workflow is not None:
            workflow.add_agent(self)

        if not self.system_prompt:
            self.system_prompt = self._build_system_prompt()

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
        if client_name not in self._tool_clients:
            client = create_tool_client(config)
            await client.connect()
            self._tool_clients[client_name] = client
        return self._tool_clients[client_name]

    async def get_tool_schemas(self) -> List[ToolSchema]:
        """Connect all toolset entries and return the aggregated tool schemas."""
        schemas: List[ToolSchema] = []
        for config in self.toolset:
            client = await self._ensure_connected(config)
            tools = await client.list_tools()
            for tool in tools:
                self._tool_owner[tool.name] = config["name"]
            schemas.extend(tools)
        return schemas

    async def invoke_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Call a specific tool by name, routing to the correct client."""
        client_name = self._tool_owner.get(tool_name)
        if client_name is None:
            raise KeyError(
                f"Tool '{tool_name}' not found in any connected toolset client "
                f"for agent '{self.name}'"
            )
        return await self._tool_clients[client_name].call_tool(tool_name, arguments)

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
                return marked == "all" or tool_name in marked
        return False

    async def close(self) -> None:
        """Close all cached tool-client connections."""
        for client in self._tool_clients.values():
            await client.close()
        self._tool_clients.clear()
        self._tool_owner.clear()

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

            requested = Message(role="assistant", content=response.content)
            messages.append(requested)
            if transcript is not None:
                transcript.append(requested)
            if tool_journal is not None:        # before any call runs: what is about to be asked
                # Stored off the event loop, and awaited: it is on record before a tool runs.
                await asyncio.shield(asyncio.to_thread(tool_journal.request, response.content, [
                    (r.tool_call_id, r.tool_name, r.arguments) for r in response.tool_calls]))
            for req in response.tool_calls:
                result = None
                if tool_journal is not None and self.tool_has_effects(req.tool_name):
                    result = tool_journal.lookup(req.tool_name, req.arguments)
                if result is None:
                    result = await self.invoke_tool(req.tool_name, req.arguments)
                if tool_journal is not None:
                    await asyncio.shield(asyncio.to_thread(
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
    """

    def __init__(
        self,
        workflow: Optional["Workflow"],
        name: str,
        service_fn: Callable[..., Any],
        properties: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(name, "service", properties, workflow=workflow)
        self.service_fn = service_fn

    def execute(self, workflow: "Workflow", *args: Any, **kwargs: Any) -> Any:
        """Invoke the wrapped callable.

        ``workflow`` is accepted as the first positional argument so that the
        service can inspect workflow state or route results if needed, but it
        is not forwarded to ``service_fn`` — pass it explicitly inside your
        function if required.
        """
        return self.service_fn(*args, **kwargs)
