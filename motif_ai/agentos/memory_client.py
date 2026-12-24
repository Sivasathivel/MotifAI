"""A :class:`~motif_ai.core.memory.MemoryBackend` that talks to AgentOS over gRPC.

The service is defined in ``v1/memory.proto``.  Nothing here knows where AgentOS
keeps the data.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from motif_ai.agentos.connection import (
    ENV_STATE,
    AgentOSSettings,
    call_with_retry,
    open_channel,
)
from motif_ai.agentos.v1 import memory_pb2 as pb
from motif_ai.agentos.v1 import memory_pb2_grpc
from motif_ai.core.exceptions import ForkUnavailableError, MemoryStoreError
from motif_ai.core.memory import MessageRecord, RetryPolicy, StateNode, _NodeKey

API_VERSION = "v1"


def node_to_proto(node: StateNode) -> pb.Node:
    return pb.Node(
        workflow_id=node.workflow_id,
        agent_id=node.agent_id,
        node_id=node.node_id,
        version=node.version,
        seq=node.seq,
        status=node.status,
        conversation_id=node.conversation_id,
        turn_start=node.turn_start,
        turn_end=node.turn_end,
        topic=node.topic,
        intent=node.intent,
        summary=node.summary,
        state_text=node.search_text(),
        payload_json=node.to_json(),
    )


def node_from_proto(message: pb.Node) -> StateNode:
    return StateNode.from_json(message.payload_json)


def message_to_proto(record: MessageRecord) -> pb.Message:
    message = pb.Message(
        workflow_id=record.workflow_id,
        agent_id=record.agent_id,
        conversation_id=record.conversation_id,
        turn=record.turn,
        role=record.role,
        created_at=record.created_at,
        seq=record.seq,
    )
    if record.content is not None:
        message.content = record.content
    if record.call_id is not None:
        message.call_id = record.call_id
    if record.tool_call_id is not None:
        message.tool_call_id = record.tool_call_id
    if record.similarity is not None:
        message.similarity = record.similarity
    return message


def message_from_proto(message: pb.Message) -> MessageRecord:
    def optional(name: str) -> Any:
        return getattr(message, name) if message.HasField(name) else None

    return MessageRecord(
        workflow_id=message.workflow_id,
        agent_id=message.agent_id,
        conversation_id=message.conversation_id,
        turn=message.turn,
        role=message.role,
        content=optional("content"),
        call_id=optional("call_id"),
        tool_call_id=optional("tool_call_id"),
        created_at=message.created_at,
        seq=message.seq,
        similarity=optional("similarity"),
    )


class GrpcMemoryBackend:
    """Memory backend served by AgentOS.

    Connects when created, and raises :class:`MemoryStoreError` if AgentOS cannot
    be reached within the timeout or speaks another API version.  Thread-safe.
    """

    # AgentOS holds the state, so it also decays and merges it: the SDK's maintenance
    # daemon leaves agents that use this backend alone.
    owns_maintenance = True

    def __init__(
        self,
        url: str,
        settings: Optional[AgentOSSettings] = None,
        retry: Optional[RetryPolicy] = None,
    ) -> None:
        self._url = url
        self._settings = settings if settings is not None else AgentOSSettings.from_env()
        self._timeout = self._settings.timeout
        self._retry = retry
        self._channel = open_channel(url, self._settings, ENV_STATE)
        self._stub = memory_pb2_grpc.MemoryServiceStub(self._channel)
        try:
            capabilities = self._call(
                "Describe", pb.DescribeRequest(), wait_for_ready=True
            )
            if not capabilities.api_version.startswith(API_VERSION):
                raise MemoryStoreError(
                    f"AgentOS state service speaks API {capabilities.api_version!r}; "
                    f"this SDK needs {API_VERSION!r}."
                )
        except BaseException:
            self._channel.close()
            raise
        self.supports_vectors = bool(capabilities.vectors)
        self.supports_forks = bool(capabilities.forks)

    def _call(self, method: str, request: Any, wait_for_ready: bool = False) -> Any:
        return call_with_retry(
            lambda: getattr(self._stub, method)(
                request, timeout=self._timeout, wait_for_ready=wait_for_ready
            ),
            self._retry,
            f"state service call {method}",
        )

    # -- MemoryBackend -----------------------------------------------------

    def write(self, nodes: Sequence[StateNode], messages: Sequence[MessageRecord]) -> None:
        self._call("Write", pb.WriteRequest(
            nodes=[node_to_proto(n) for n in nodes],
            messages=[message_to_proto(m) for m in messages],
        ))

    def max_seq(self) -> int:
        return self._call("MaxSeq", pb.MaxSeqRequest()).seq

    def latest_versions(self) -> Dict[_NodeKey, int]:
        response = self._call("LatestVersions", pb.LatestVersionsRequest())
        return {(v.workflow_id, v.node_id): v.version for v in response.versions}

    def get_node(self, workflow_id: str, node_id: str) -> Optional[StateNode]:
        response = self._call(
            "GetNode", pb.GetNodeRequest(workflow_id=workflow_id, node_id=node_id)
        )
        return node_from_proto(response.node) if response.HasField("node") else None

    def _nodes_request(self, workflow_id, agent_id, up_to_seq) -> pb.NodesRequest:
        request = pb.NodesRequest(workflow_id=workflow_id)
        if agent_id is not None:
            request.agent_id = agent_id
        if up_to_seq is not None:
            request.up_to_seq = up_to_seq
        return request

    def node_rows(
        self, workflow_id: str, agent_id: Optional[str] = None, up_to_seq: Optional[int] = None
    ) -> List[StateNode]:
        response = self._call("NodeRows", self._nodes_request(workflow_id, agent_id, up_to_seq))
        return [node_from_proto(n) for n in response.nodes]

    def latest_nodes(
        self, workflow_id: str, agent_id: Optional[str] = None, up_to_seq: Optional[int] = None
    ) -> List[StateNode]:
        response = self._call("LatestNodes", self._nodes_request(workflow_id, agent_id, up_to_seq))
        return [node_from_proto(n) for n in response.nodes]

    def current_state(
        self, workflow_id: str, agent_id: str, up_to_seq: Optional[int] = None
    ) -> Dict[str, Any]:
        import json

        request = pb.CurrentStateRequest(workflow_id=workflow_id, agent_id=agent_id)
        if up_to_seq is not None:
            request.up_to_seq = up_to_seq
        return json.loads(self._call("CurrentState", request).state_json or "{}")

    def node_id_for_turn(
        self, workflow_id: str, agent_id: str, conversation_id: str, turn: int
    ) -> Optional[str]:
        response = self._call("NodeIdForTurn", pb.NodeIdForTurnRequest(
            workflow_id=workflow_id, agent_id=agent_id,
            conversation_id=conversation_id, turn=turn,
        ))
        return response.node_id if response.HasField("node_id") else None

    def get_messages(
        self,
        workflow_id: str,
        agent_id: str,
        conversation_id: Optional[str] = None,
        turn_start: Optional[int] = None,
        turn_end: Optional[int] = None,
    ) -> List[MessageRecord]:
        request = pb.GetMessagesRequest(workflow_id=workflow_id, agent_id=agent_id)
        if conversation_id is not None:
            request.conversation_id = conversation_id
        if turn_start is not None:
            request.turn_start = turn_start
        if turn_end is not None:
            request.turn_end = turn_end
        return [message_from_proto(m) for m in self._call("GetMessages", request).messages]

    def search_nodes(
        self, workflow_id: str, agent_id: str, query: str, limit: int = 3
    ) -> List[StateNode]:
        response = self._call("SearchNodes", pb.SearchRequest(
            workflow_id=workflow_id, agent_id=agent_id, query=query, limit=limit))
        return [node_from_proto(n) for n in response.nodes]

    def search_messages(
        self, workflow_id: str, agent_id: str, query: str, limit: int = 3
    ) -> List[MessageRecord]:
        response = self._call("SearchMessages", pb.SearchRequest(
            workflow_id=workflow_id, agent_id=agent_id, query=query, limit=limit))
        return [message_from_proto(m) for m in response.messages]

    def close(self) -> None:
        self._channel.close()

    # -- VectorBackend -----------------------------------------------------

    # -- forks (MEMCHG-5; optional, see Capabilities.forks) ------------------------------------
    def fork(self, up_to_seq: int, branch_id: str,
             workflow_ids: Optional[Sequence[str]] = None) -> "GrpcMemoryBackend":
        """Ask the state service for a fork as of ``up_to_seq`` and connect to it.  The source
        is not changed.  Raises :class:`ForkUnavailableError` if the service offers no forks or
        refuses this one (an existing branch id, a cut it does not hold)."""
        if not self.supports_forks:
            raise ForkUnavailableError(
                "The AgentOS state service does not offer forks (Capabilities.forks is false), "
                "so a replay cannot write to a copy of this memory.")
        try:
            reply = self._call("Fork", pb.ForkRequest(
                up_to_seq=int(up_to_seq), branch_id=branch_id,
                workflow_ids=list(workflow_ids or [])))
        except MemoryStoreError as exc:
            raise ForkUnavailableError(f"AgentOS could not fork the state: {exc}") from exc
        if not reply.url:
            raise ForkUnavailableError("AgentOS answered Fork without the url of the fork.")
        return GrpcMemoryBackend(reply.url, self._settings, self._retry)

    def drop_fork(self, branch_id: str) -> None:
        """Delete a fork made by :meth:`fork` (a fork that is gone is not an error)."""
        if not self.supports_forks:
            raise ForkUnavailableError("The AgentOS state service does not offer forks.")
        self._call("DropFork", pb.DropForkRequest(branch_id=branch_id))

    def enable_vectors(self, model_id: str, model_version: str, dimension: int) -> None:
        if not self.supports_vectors:
            raise MemoryStoreError("The AgentOS state service does not support vector search.")
        self._call("EnableVectors", pb.EnableVectorsRequest(
            model_id=model_id, model_version=model_version, dimension=dimension))

    def unembedded_messages(self) -> List[MessageRecord]:
        response = self._call("UnembeddedMessages", pb.UnembeddedMessagesRequest())
        return [message_from_proto(m) for m in response.messages]

    def add_embeddings(
        self, message: MessageRecord, vectors: Sequence[Sequence[float]]
    ) -> None:
        self._call("AddEmbeddings", pb.AddEmbeddingsRequest(
            message=message_to_proto(message),
            vectors=[pb.Vector(values=[float(x) for x in v]) for v in vectors],
        ))

    def vector_search(
        self, workflow_id: str, agent_id: str, vector: Sequence[float], limit: int
    ) -> List[MessageRecord]:
        response = self._call("VectorSearch", pb.VectorSearchRequest(
            workflow_id=workflow_id, agent_id=agent_id,
            vector=pb.Vector(values=[float(x) for x in vector]), limit=limit))
        return [message_from_proto(m) for m in response.messages]
