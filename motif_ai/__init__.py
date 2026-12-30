"""MotifAI (formerly choreo-mini) — Python-native LLM agent workflow orchestration."""

from motif_ai.core.belief import Belief, BeliefState
from motif_ai.core.workflow import Workflow, AgentState
from motif_ai.core.nodes import AgentNode, ServiceNode
from motif_ai.core.llm import (LLM, CustomLLM, Message, StreamFinished, ToolSchema, ToolCallRequest,
                               ToolCallMessage)
from motif_ai.core.providers.base import MediaDelta, TextDelta, ToolCallArgs, ToolCallStart
from motif_ai.core.episode import Episode, EpisodeStep, nash_convergence_detector, max_rounds_terminator
from motif_ai.core.pool import LLMCandidate, LLMPool
from motif_ai.core.mcp_server import WorkflowMCPServer
from motif_ai.core.facts import pin_facts
from motif_ai.core.markers import reduction
from motif_ai import events
from motif_ai.events import annotate, emit, feedback
from motif_ai.core.replay_hook import version_gate
from motif_ai.core.guardrails import Allow, Block, Escalate, GuardContext, Modify
from motif_ai.core.interrupts import interrupt, set_interrupt_handler
from motif_ai.core.exceptions import GuardBlockedError, HumanRejectedError, InterruptRequired
from motif_ai.core.embedding import Embedder, FastEmbedEmbedder
from motif_ai.core.memory import (
    MemoryBackend,
    MemoryStore,
    MessageRecord,
    RetryPolicy,
    SearchHit,
    SQLiteBackend,
    StateNode,
    VectorBackend,
    strip_control_blocks,
)
from motif_ai.core.agent_memory import MemoryConfig, WorkflowGraph
from motif_ai.core.maintenance import MaintenanceConfig
from motif_ai.core.state_protocol import (
    StateProtocolConfig,
    add_state_instruction,
    node_from_reply,
    parse_reply,
    state_instruction,
)
from motif_ai.core.providers import (
    LLMBackend,
    Provider,
    Reply,
    WireFormat,
    get_provider,
    provider_names,
    register_provider,
)
from motif_ai.core.providers.mcp import register_mcp_auth, set_mcp_approver
from motif_ai.core.providers.openai_chat import audio_output
from motif_ai.core.providers.media import (
    AudioPart,
    DocumentPart,
    ImagePart,
    MediaLimits,
    MediaPart,
    VideoPart,
    set_media_limits,
)
from motif_ai.core.exceptions import (
    MotifError,
    PoisonTurnError,
    ToolOutcomeUnknownError,
    WorkerCrashedError,
    WorkerTimeoutError,
    StructuredOutputError,
    IsolationUnavailableError,
    WorkflowError,
    AgentNotFoundError,
    AgentQueueTimeoutError,
    AgentRegistrationError,
    EpisodeError,
    LLMError,
    IncompleteReplyError,
    MemoryStoreError,
    ForkUnavailableError,
)
from motif_ai.core.observability import (
    ObservabilityHook,
    ObservabilityEvent,
    AgentCallStart,
    AgentCallEnd,
    AgentCallError,
    AgentStateStored,
    LLMRequestStart,
    LLMRequestEnd,
    LLMRetry,
    EpisodeStepStart,
    EpisodeStepEnd,
    LLMPoolRoute,
    LLMPoolFallback,
    StdoutHook,
    JsonFileHook,
    OTLPHook,
    CompositeHook,
)

__version__ = "0.3.1"
__author__ = "Sivasathivel Kandasamy"

__all__ = [
    "reduction",
    # Workflow
    "Workflow",
    "AgentState",
    # Nodes
    "AgentNode",
    "ServiceNode",
    # LLM
    "LLM",
    "CustomLLM",
    "Message",
    "ToolSchema",
    "ToolCallRequest",
    "StreamFinished",
    "TextDelta",
    "MediaDelta",
    "audio_output",
    "ToolCallArgs",
    "ToolCallStart",
    "ToolCallMessage",
    # Belief
    "Belief",
    "BeliefState",
    # Agent memory
    "Embedder",
    "FastEmbedEmbedder",
    "MemoryBackend",
    "VectorBackend",
    "SearchHit",
    "strip_control_blocks",
    "MemoryConfig",
    "WorkflowGraph",
    "MaintenanceConfig",
    "RetryPolicy",
    "StateProtocolConfig",
    "add_state_instruction",
    "node_from_reply",
    "parse_reply",
    "state_instruction",
    "MemoryStore",
    "MessageRecord",
    "SQLiteBackend",
    "StateNode",
    # Episode / MARL
    "Episode",
    "EpisodeStep",
    "nash_convergence_detector",
    "max_rounds_terminator",
    # LLM pool
    "LLMCandidate",
    "LLMPool",
    # MCP server
    "WorkflowMCPServer",
    "pin_facts",
    "version_gate",
    "events",
    "emit",
    "annotate",
    "feedback",
    # Guardrails and human-in-the-loop
    "Allow",
    "Block",
    "Modify",
    "Escalate",
    "GuardContext",
    "GuardBlockedError",
    "interrupt",
    "set_interrupt_handler",
    "HumanRejectedError",
    "InterruptRequired",
    # Exceptions
    "MotifError",
    "WorkflowError",
    "PoisonTurnError",
    "ToolOutcomeUnknownError",
    "WorkerCrashedError",
    "WorkerTimeoutError",
    "StructuredOutputError",
    # Model providers (bring your own: see motif_ai.core.providers)
    "LLMBackend",
    "Provider",
    "Reply",
    "WireFormat",
    "get_provider",
    "provider_names",
    "register_provider",
    "register_mcp_auth",
    "set_mcp_approver",
    # Media in messages (images, documents, sound, video; in and out)
    "MediaPart",
    "ImagePart",
    "DocumentPart",
    "AudioPart",
    "VideoPart",
    "MediaLimits",
    "set_media_limits",
    "IsolationUnavailableError",
    "AgentNotFoundError",
    "AgentQueueTimeoutError",
    "AgentRegistrationError",
    "EpisodeError",
    "LLMError",
    "IncompleteReplyError",
    "MemoryStoreError",
    "ForkUnavailableError",
    # Observability
    "ObservabilityHook",
    "ObservabilityEvent",
    "AgentCallStart",
    "AgentCallEnd",
    "AgentCallError",
    "AgentStateStored",
    "LLMRequestStart",
    "LLMRequestEnd",
    "LLMRetry",
    "EpisodeStepStart",
    "EpisodeStepEnd",
    "LLMPoolRoute",
    "LLMPoolFallback",
    "StdoutHook",
    "JsonFileHook",
    "OTLPHook",
    "CompositeHook",
]
