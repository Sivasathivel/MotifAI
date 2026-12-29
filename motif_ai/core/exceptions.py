"""Structured exception hierarchy for motif-ai.

All framework exceptions inherit from :class:`MotifError` so callers can
catch them with a single ``except MotifError`` clause while still being
able to distinguish specific failure modes when needed::

    from motif_ai.core.exceptions import AgentNotFoundError, MotifError

    try:
        wf.send("Typo", "hello")
    except AgentNotFoundError as exc:
        print(f"No agent named {exc.agent_name!r}. Did you mean one of {exc.registered_agents}?")
    except MotifError as exc:
        print(f"Framework error: {exc}")

Hierarchy
---------
MotifError
├── WorkflowError
│   ├── AgentNotFoundError
│   ├── AgentQueueTimeoutError
│   ├── AgentRegistrationError
│   ├── GuardBlockedError
│   ├── HumanRejectedError
│   └── InterruptRequired
├── EpisodeError
├── LLMError
│   └── IncompleteReplyError
└── MemoryStoreError
"""

from __future__ import annotations

from typing import Any, List, Optional


class MotifError(Exception):
    """Base class for all motif-ai framework exceptions.

    Formerly ``ChoreoError`` (before the choreo-mini → motif-ai rename in v0.3.0).
    """


# ---------------------------------------------------------------------------
# Workflow exceptions
# ---------------------------------------------------------------------------

class WorkflowError(MotifError):
    """Raised for invalid workflow construction or state operations."""


class AgentQueueTimeoutError(WorkflowError):
    """Raised when a call waited too long for its turn on an agent (``motif-ai run`` only).

    Calls to one agent are served first come, first served; this is raised only when the runtime
    is set to raise (``runtime.agent_fifo_on_timeout = "raise"``) instead of warning.

    Attributes
    ----------
    agent_name:
        The agent whose queue was waited on.
    waited_s:
        How long the call waited, in seconds.
    """

    def __init__(self, agent_name: str, waited_s: float) -> None:
        self.agent_name = agent_name
        self.waited_s = waited_s
        super().__init__(
            f"A call to agent {agent_name!r} waited {waited_s:.0f}s for its turn; an earlier "
            "call to the same agent is still running.")


class AgentNotFoundError(WorkflowError):
    """Raised when ``wf.send()`` targets an unregistered agent.

    Attributes
    ----------
    agent_name:
        The name that was not found.
    workflow_name:
        The workflow that was searched.
    registered_agents:
        All agent names currently registered in the workflow.
    """

    def __init__(
        self,
        agent_name: str,
        workflow_name: str,
        registered_agents: List[str],
    ) -> None:
        self.agent_name = agent_name
        self.workflow_name = workflow_name
        self.registered_agents = list(registered_agents)
        super().__init__(
            f"Agent {agent_name!r} is not registered in workflow {workflow_name!r}. "
            f"Registered agents: {self.registered_agents}. "
            f"Check for typos or ensure the AgentNode is created in __init__ before calling send()."
        )


class AgentRegistrationError(WorkflowError):
    """Raised when attempting to register an agent that is already registered.

    Attributes
    ----------
    agent_name:
        The duplicate name.
    workflow_name:
        The workflow that rejected the registration.
    """

    def __init__(self, agent_name: str, workflow_name: str) -> None:
        self.agent_name = agent_name
        self.workflow_name = workflow_name
        super().__init__(
            f"Agent {agent_name!r} is already registered in workflow {workflow_name!r}. "
            f"Each agent must have a unique name within a workflow."
        )


# ---------------------------------------------------------------------------
# Episode exceptions
# ---------------------------------------------------------------------------

class GuardBlockedError(WorkflowError):
    """A guardrail stopped a call (``input``, ``output`` or ``tool`` phase).

    Attributes: ``reason``, ``phase``, ``guard`` (which entry), ``agent``, ``tool``.  A blocked
    output is never stored as the agent's answer.
    """

    def __init__(self, reason: str, *, phase: str = "", guard: str = "", agent: str = "",
                 tool: Optional[str] = None) -> None:
        super().__init__(f"{phase} guardrail {guard} blocked {agent or 'the call'}: {reason}")
        self.reason, self.phase, self.guard, self.agent, self.tool = reason, phase, guard, agent, tool


class HumanRejectedError(WorkflowError):
    """A person rejected what was put to them (an interrupt, a pause, an escalation)."""

    def __init__(self, reason: str = "rejected by a person", key: Optional[str] = None) -> None:
        super().__init__(reason)
        self.reason, self.key = reason, key


class PolicyViolationError(WorkflowError):
    """A policy (Agent OS's, or ``[policy]``) does not allow the call: a denied tool, a tool with
    effects that is not allowed, or a limit on turns or tokens reached.  Fails the op; if the
    application does not handle it the run ends ``failed`` with exit status 6.

    Attributes: ``rule`` (``deny_tools``, ``allow_effect_tools``, ``max_turns``, ``max_tokens``
    or ``budget_pause``), ``agent``, ``tool``.
    """

    def __init__(self, message: str, *, rule: str = "", agent: str = "",
                 tool: Optional[str] = None) -> None:
        super().__init__(message)
        self.rule, self.agent, self.tool = rule, agent, tool


class InterruptRequired(WorkflowError):
    """``interrupt()`` was called and nothing can answer it (no handler, no terminal).

    Attributes: ``key`` and ``payload``.
    """

    def __init__(self, key: str, payload: Any = None) -> None:
        super().__init__(f"interrupt {key!r} needs an answer: install one with "
                         "motif_ai.set_interrupt_handler(), or run under 'motif-ai run'")
        self.key, self.payload = key, payload


class EpisodeError(MotifError):
    """Raised for invalid episode state transitions.

    Attributes
    ----------
    episode_id:
        The ID of the episode that raised the error (when available).
    """

    def __init__(self, message: str, episode_id: Optional[str] = None) -> None:
        self.episode_id = episode_id
        super().__init__(message)


# ---------------------------------------------------------------------------
# LLM exceptions
# ---------------------------------------------------------------------------

class LLMError(MotifError):
    """Raised when an LLM call fails after exhausting all retries.

    Wraps the original exception as ``__cause__`` so the full traceback is
    preserved.  Callers can inspect :attr:`status_code` to distinguish rate
    limits (429) from server errors (5xx) from connection failures (0).

    Attributes
    ----------
    endpoint:
        The URL that was called.
    model:
        The model identifier used in the request.
    status_code:
        HTTP status code of the last failed response, or 0 for
        connection / timeout errors.
    attempts:
        Number of attempts made before giving up.
    """

    def __init__(
        self,
        message: str,
        endpoint: str = "",
        model: str = "",
        status_code: int = 0,
        attempts: int = 1,
    ) -> None:
        self.endpoint = endpoint
        self.model = model
        self.status_code = status_code
        self.attempts = attempts
        super().__init__(message)


class IncompleteReplyError(LLMError):
    """A reply ended before the model finished it.

    Attributes
    ----------
    partial:
        The visible text received before the reply was cut.  It is not an answer.
    reason:
        ``"dropped"`` (the stream broke), ``"length"`` (the token limit was reached) or
        ``"content_filter"``.
    state:
        The ``provider_state`` of the cut reply, when the provider gives one that a caller can send back
        to carry on (Anthropic's ``pause_turn``); otherwise ``None``.
    """

    def __init__(self, message: str, partial: str = "", reason: str = "dropped",
                 state: Any = None, **details: Any) -> None:
        self.partial = partial
        self.reason = reason
        self.state = state
        super().__init__(message, **details)


# ---------------------------------------------------------------------------
# Memory exceptions
# ---------------------------------------------------------------------------

class PoisonTurnError(WorkflowError):
    """An input interrupted the process on every attempt, and the SDK gave up on it.

    Raised once, by the ``send()`` that carries the same input again, so that a supervisor that
    restarts the process and an application that sends the input again do not repeat the
    crash for ever.  Catch it to set the input aside; sending it once more is then allowed.
    """


class StructuredOutputError(LLMError):
    """``send(..., schema=...)``: the reply was not an object of the schema, also after the one
    repair attempt.  ``reply`` is the last reply and ``errors`` what was wrong with it."""

    def __init__(self, message: str, reply: str = "", errors: str = "") -> None:
        super().__init__(message)
        self.reply = reply
        self.errors = errors


class WorkerCrashedError(WorkflowError):
    """The worker process running a ``cpu_bound`` service call died before it answered.

    Only that call fails: the other calls, running on other workers, are not affected, and the
    worker is replaced.  The call may or may not have done its work (a service with effects is not
    allowed on a worker, so a repeat is safe unless the callable itself writes somewhere).
    """


class WorkerTimeoutError(WorkerCrashedError):
    """A ``cpu_bound`` service call ran longer than ``runtime.process_task_timeout_s``: its worker process was
    killed and replaced.  Only that call fails.  (A ``WorkerCrashedError``, so code that handles a dead worker
    handles this too; a callable that wrote somewhere before the kill may have done part of its work.)"""


class IsolationUnavailableError(WorkflowError):
    """A service node declared ``isolation="process"`` and its call cannot run on a worker
    process: the callable cannot be imported by name, or its arguments or result cannot be
    pickled.  (A node that only says ``cpu_bound=True`` runs on a thread instead, with a warning.)
    """


class ToolOutcomeUnknownError(WorkflowError):
    """A tool that has effects may or may not have run before the process stopped.

    Raised when an interrupted turn is finished and its model asks for the same tool with the same
    arguments again: the SDK has no result recorded for it, so it cannot tell whether the effect
    (a payment, an email) already happened, and it will not guess.  Check, then send again.
    """


class MemoryStoreError(MotifError):
    """Raised when agent memory cannot be opened, written or read."""


class ForkUnavailableError(MemoryStoreError):
    """The memory store cannot be forked: its backend does not support it (a state service
    that offers no ``ForkConversation``), or the fork cannot be made as asked."""
