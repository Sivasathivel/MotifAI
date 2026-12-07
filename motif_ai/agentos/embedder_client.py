"""An :class:`~motif_ai.core.embedding.Embedder` that talks to AgentOS over gRPC.

The service is defined in ``v1/embedder.proto``.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from motif_ai.agentos.connection import (
    ENV_EMBEDDER,
    AgentOSSettings,
    call_with_retry,
    open_channel,
)
from motif_ai.agentos.v1 import embedder_pb2 as pb
from motif_ai.agentos.v1 import embedder_pb2_grpc
from motif_ai.core.exceptions import MemoryStoreError
from motif_ai.core.memory import RetryPolicy


class GrpcEmbedder:
    """Embedding model managed by AgentOS.

    Connects when created and reads the model's identity, so vectors from
    different models are never mixed.  Thread-safe.  Each call has a deadline
    (``MOTIF_AGENTOS_TIMEOUT``); a slow call raises, and the memory store drops
    vector results for that turn.
    """

    def __init__(
        self,
        url: str,
        settings: Optional[AgentOSSettings] = None,
        retry: Optional[RetryPolicy] = None,
    ) -> None:
        self._settings = settings if settings is not None else AgentOSSettings.from_env()
        self._timeout = self._settings.timeout
        self._retry = retry
        self._channel = open_channel(url, self._settings, ENV_EMBEDDER)
        self._stub = embedder_pb2_grpc.EmbedderServiceStub(self._channel)
        try:
            info = self._call("Describe", pb.EmbedderDescribeRequest(), wait_for_ready=True)
        except BaseException:
            self._channel.close()
            raise
        if info.dimension <= 0 or info.max_tokens <= 0 or not info.model_id:
            self._channel.close()
            raise MemoryStoreError("The AgentOS embedder returned an incomplete description.")
        self.model_id = info.model_id
        self.model_version = info.model_version
        self.dimension = int(info.dimension)
        self.max_tokens = int(info.max_tokens)
        self.symmetric = bool(info.symmetric)

    def _call(self, method: str, request, wait_for_ready: bool = False):
        return call_with_retry(
            lambda: getattr(self._stub, method)(
                request, timeout=self._timeout, wait_for_ready=wait_for_ready
            ),
            self._retry,
            f"embedder call {method}",
        )

    def chunk(self, text: str) -> List[str]:
        return list(self._call("Chunk", pb.ChunkRequest(text=text)).chunks)

    def embed_documents(self, texts: Sequence[str]) -> List[Sequence[float]]:
        response = self._call("EmbedDocuments", pb.EmbedDocumentsRequest(texts=list(texts)))
        return [list(v.values) for v in response.vectors]

    def embed_query(self, text: str) -> Sequence[float]:
        return list(self._call("EmbedQuery", pb.EmbedQueryRequest(text=text)).vector.values)

    def close(self) -> None:
        self._channel.close()
