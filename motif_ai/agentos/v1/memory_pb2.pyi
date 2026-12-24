from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Node(_message.Message):
    __slots__ = ("workflow_id", "agent_id", "node_id", "version", "seq", "status", "conversation_id", "turn_start", "turn_end", "topic", "intent", "summary", "state_text", "payload_json")
    WORKFLOW_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    NODE_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    SEQ_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    TURN_START_FIELD_NUMBER: _ClassVar[int]
    TURN_END_FIELD_NUMBER: _ClassVar[int]
    TOPIC_FIELD_NUMBER: _ClassVar[int]
    INTENT_FIELD_NUMBER: _ClassVar[int]
    SUMMARY_FIELD_NUMBER: _ClassVar[int]
    STATE_TEXT_FIELD_NUMBER: _ClassVar[int]
    PAYLOAD_JSON_FIELD_NUMBER: _ClassVar[int]
    workflow_id: str
    agent_id: str
    node_id: str
    version: int
    seq: int
    status: str
    conversation_id: str
    turn_start: int
    turn_end: int
    topic: str
    intent: str
    summary: str
    state_text: str
    payload_json: str
    def __init__(self, workflow_id: _Optional[str] = ..., agent_id: _Optional[str] = ..., node_id: _Optional[str] = ..., version: _Optional[int] = ..., seq: _Optional[int] = ..., status: _Optional[str] = ..., conversation_id: _Optional[str] = ..., turn_start: _Optional[int] = ..., turn_end: _Optional[int] = ..., topic: _Optional[str] = ..., intent: _Optional[str] = ..., summary: _Optional[str] = ..., state_text: _Optional[str] = ..., payload_json: _Optional[str] = ...) -> None: ...

class Message(_message.Message):
    __slots__ = ("workflow_id", "agent_id", "conversation_id", "turn", "role", "content", "call_id", "tool_call_id", "created_at", "seq", "similarity")
    WORKFLOW_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    TURN_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    CONTENT_FIELD_NUMBER: _ClassVar[int]
    CALL_ID_FIELD_NUMBER: _ClassVar[int]
    TOOL_CALL_ID_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    SEQ_FIELD_NUMBER: _ClassVar[int]
    SIMILARITY_FIELD_NUMBER: _ClassVar[int]
    workflow_id: str
    agent_id: str
    conversation_id: str
    turn: int
    role: str
    content: str
    call_id: str
    tool_call_id: str
    created_at: float
    seq: int
    similarity: float
    def __init__(self, workflow_id: _Optional[str] = ..., agent_id: _Optional[str] = ..., conversation_id: _Optional[str] = ..., turn: _Optional[int] = ..., role: _Optional[str] = ..., content: _Optional[str] = ..., call_id: _Optional[str] = ..., tool_call_id: _Optional[str] = ..., created_at: _Optional[float] = ..., seq: _Optional[int] = ..., similarity: _Optional[float] = ...) -> None: ...

class Vector(_message.Message):
    __slots__ = ("values",)
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.RepeatedScalarFieldContainer[float]
    def __init__(self, values: _Optional[_Iterable[float]] = ...) -> None: ...

class Capabilities(_message.Message):
    __slots__ = ("api_version", "vectors", "forks")
    API_VERSION_FIELD_NUMBER: _ClassVar[int]
    VECTORS_FIELD_NUMBER: _ClassVar[int]
    FORKS_FIELD_NUMBER: _ClassVar[int]
    api_version: str
    vectors: bool
    forks: bool
    def __init__(self, api_version: _Optional[str] = ..., vectors: bool = ..., forks: bool = ...) -> None: ...

class DescribeRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class WriteRequest(_message.Message):
    __slots__ = ("nodes", "messages")
    NODES_FIELD_NUMBER: _ClassVar[int]
    MESSAGES_FIELD_NUMBER: _ClassVar[int]
    nodes: _containers.RepeatedCompositeFieldContainer[Node]
    messages: _containers.RepeatedCompositeFieldContainer[Message]
    def __init__(self, nodes: _Optional[_Iterable[_Union[Node, _Mapping]]] = ..., messages: _Optional[_Iterable[_Union[Message, _Mapping]]] = ...) -> None: ...

class WriteResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class MaxSeqRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class MaxSeqResponse(_message.Message):
    __slots__ = ("seq",)
    SEQ_FIELD_NUMBER: _ClassVar[int]
    seq: int
    def __init__(self, seq: _Optional[int] = ...) -> None: ...

class LatestVersionsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class NodeVersion(_message.Message):
    __slots__ = ("workflow_id", "node_id", "version")
    WORKFLOW_ID_FIELD_NUMBER: _ClassVar[int]
    NODE_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    workflow_id: str
    node_id: str
    version: int
    def __init__(self, workflow_id: _Optional[str] = ..., node_id: _Optional[str] = ..., version: _Optional[int] = ...) -> None: ...

class LatestVersionsResponse(_message.Message):
    __slots__ = ("versions",)
    VERSIONS_FIELD_NUMBER: _ClassVar[int]
    versions: _containers.RepeatedCompositeFieldContainer[NodeVersion]
    def __init__(self, versions: _Optional[_Iterable[_Union[NodeVersion, _Mapping]]] = ...) -> None: ...

class GetNodeRequest(_message.Message):
    __slots__ = ("workflow_id", "node_id")
    WORKFLOW_ID_FIELD_NUMBER: _ClassVar[int]
    NODE_ID_FIELD_NUMBER: _ClassVar[int]
    workflow_id: str
    node_id: str
    def __init__(self, workflow_id: _Optional[str] = ..., node_id: _Optional[str] = ...) -> None: ...

class GetNodeResponse(_message.Message):
    __slots__ = ("node",)
    NODE_FIELD_NUMBER: _ClassVar[int]
    node: Node
    def __init__(self, node: _Optional[_Union[Node, _Mapping]] = ...) -> None: ...

class NodesRequest(_message.Message):
    __slots__ = ("workflow_id", "agent_id", "up_to_seq")
    WORKFLOW_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    UP_TO_SEQ_FIELD_NUMBER: _ClassVar[int]
    workflow_id: str
    agent_id: str
    up_to_seq: int
    def __init__(self, workflow_id: _Optional[str] = ..., agent_id: _Optional[str] = ..., up_to_seq: _Optional[int] = ...) -> None: ...

class NodesResponse(_message.Message):
    __slots__ = ("nodes",)
    NODES_FIELD_NUMBER: _ClassVar[int]
    nodes: _containers.RepeatedCompositeFieldContainer[Node]
    def __init__(self, nodes: _Optional[_Iterable[_Union[Node, _Mapping]]] = ...) -> None: ...

class CurrentStateRequest(_message.Message):
    __slots__ = ("workflow_id", "agent_id", "up_to_seq")
    WORKFLOW_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    UP_TO_SEQ_FIELD_NUMBER: _ClassVar[int]
    workflow_id: str
    agent_id: str
    up_to_seq: int
    def __init__(self, workflow_id: _Optional[str] = ..., agent_id: _Optional[str] = ..., up_to_seq: _Optional[int] = ...) -> None: ...

class CurrentStateResponse(_message.Message):
    __slots__ = ("state_json",)
    STATE_JSON_FIELD_NUMBER: _ClassVar[int]
    state_json: str
    def __init__(self, state_json: _Optional[str] = ...) -> None: ...

class NodeIdForTurnRequest(_message.Message):
    __slots__ = ("workflow_id", "agent_id", "conversation_id", "turn")
    WORKFLOW_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    TURN_FIELD_NUMBER: _ClassVar[int]
    workflow_id: str
    agent_id: str
    conversation_id: str
    turn: int
    def __init__(self, workflow_id: _Optional[str] = ..., agent_id: _Optional[str] = ..., conversation_id: _Optional[str] = ..., turn: _Optional[int] = ...) -> None: ...

class NodeIdForTurnResponse(_message.Message):
    __slots__ = ("node_id",)
    NODE_ID_FIELD_NUMBER: _ClassVar[int]
    node_id: str
    def __init__(self, node_id: _Optional[str] = ...) -> None: ...

class GetMessagesRequest(_message.Message):
    __slots__ = ("workflow_id", "agent_id", "conversation_id", "turn_start", "turn_end")
    WORKFLOW_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    TURN_START_FIELD_NUMBER: _ClassVar[int]
    TURN_END_FIELD_NUMBER: _ClassVar[int]
    workflow_id: str
    agent_id: str
    conversation_id: str
    turn_start: int
    turn_end: int
    def __init__(self, workflow_id: _Optional[str] = ..., agent_id: _Optional[str] = ..., conversation_id: _Optional[str] = ..., turn_start: _Optional[int] = ..., turn_end: _Optional[int] = ...) -> None: ...

class MessagesResponse(_message.Message):
    __slots__ = ("messages",)
    MESSAGES_FIELD_NUMBER: _ClassVar[int]
    messages: _containers.RepeatedCompositeFieldContainer[Message]
    def __init__(self, messages: _Optional[_Iterable[_Union[Message, _Mapping]]] = ...) -> None: ...

class SearchRequest(_message.Message):
    __slots__ = ("workflow_id", "agent_id", "query", "limit")
    WORKFLOW_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    QUERY_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    workflow_id: str
    agent_id: str
    query: str
    limit: int
    def __init__(self, workflow_id: _Optional[str] = ..., agent_id: _Optional[str] = ..., query: _Optional[str] = ..., limit: _Optional[int] = ...) -> None: ...

class EnableVectorsRequest(_message.Message):
    __slots__ = ("model_id", "model_version", "dimension")
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    DIMENSION_FIELD_NUMBER: _ClassVar[int]
    model_id: str
    model_version: str
    dimension: int
    def __init__(self, model_id: _Optional[str] = ..., model_version: _Optional[str] = ..., dimension: _Optional[int] = ...) -> None: ...

class EnableVectorsResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class UnembeddedMessagesRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class AddEmbeddingsRequest(_message.Message):
    __slots__ = ("message", "vectors")
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    VECTORS_FIELD_NUMBER: _ClassVar[int]
    message: Message
    vectors: _containers.RepeatedCompositeFieldContainer[Vector]
    def __init__(self, message: _Optional[_Union[Message, _Mapping]] = ..., vectors: _Optional[_Iterable[_Union[Vector, _Mapping]]] = ...) -> None: ...

class AddEmbeddingsResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class VectorSearchRequest(_message.Message):
    __slots__ = ("workflow_id", "agent_id", "vector", "limit")
    WORKFLOW_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    VECTOR_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    workflow_id: str
    agent_id: str
    vector: Vector
    limit: int
    def __init__(self, workflow_id: _Optional[str] = ..., agent_id: _Optional[str] = ..., vector: _Optional[_Union[Vector, _Mapping]] = ..., limit: _Optional[int] = ...) -> None: ...

class ForkRequest(_message.Message):
    __slots__ = ("up_to_seq", "branch_id", "workflow_ids")
    UP_TO_SEQ_FIELD_NUMBER: _ClassVar[int]
    BRANCH_ID_FIELD_NUMBER: _ClassVar[int]
    WORKFLOW_IDS_FIELD_NUMBER: _ClassVar[int]
    up_to_seq: int
    branch_id: str
    workflow_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, up_to_seq: _Optional[int] = ..., branch_id: _Optional[str] = ..., workflow_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class ForkResponse(_message.Message):
    __slots__ = ("url",)
    URL_FIELD_NUMBER: _ClassVar[int]
    url: str
    def __init__(self, url: _Optional[str] = ...) -> None: ...

class DropForkRequest(_message.Message):
    __slots__ = ("branch_id",)
    BRANCH_ID_FIELD_NUMBER: _ClassVar[int]
    branch_id: str
    def __init__(self, branch_id: _Optional[str] = ...) -> None: ...

class DropForkResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...
