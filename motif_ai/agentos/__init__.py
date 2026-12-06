"""Optional integration with AgentOS.

The SDK works on its own.  When AgentOS deploys an agent it sets
``MOTIF_AGENTOS_STATE_DB_BACKEND`` and/or ``MOTIF_AGENTOS_EMBEDDER_BACKEND`` to
gRPC URLs; the memory store then uses those services instead of the local SQLite
database and the bundled embedding model.  See ``docs/design/agent-memory.md``.
"""

from __future__ import annotations

from typing import Optional

from motif_ai.agentos.connection import (
    API_KEY_HEADER,
    ENV_ALLOW_INSECURE,
    ENV_API_KEY,
    ENV_CA_FILE,
    ENV_EMBEDDER,
    ENV_STATE,
    ENV_TIMEOUT,
    AgentOSSettings,
)
from motif_ai.agentos.embedder_client import GrpcEmbedder
from motif_ai.agentos.memory_client import GrpcMemoryBackend
from motif_ai.core.memory import RetryPolicy


def backend_from_env(retry: Optional[RetryPolicy] = None) -> Optional[GrpcMemoryBackend]:
    """The AgentOS state backend, or ``None`` when not deployed in AgentOS.

    Raises :class:`~motif_ai.core.exceptions.MemoryStoreError` if the variable is
    set but the service cannot be used.  ``retry``: default is no retries.
    """
    settings = AgentOSSettings.from_env()
    return GrpcMemoryBackend(settings.state_url, settings, retry) if settings.state_url else None


def embedder_from_env(retry: Optional[RetryPolicy] = None) -> Optional[GrpcEmbedder]:
    """The AgentOS embedder, or ``None`` when not deployed in AgentOS."""
    settings = AgentOSSettings.from_env()
    return GrpcEmbedder(settings.embedder_url, settings, retry) if settings.embedder_url else None


__all__ = [
    "API_KEY_HEADER", "ENV_ALLOW_INSECURE", "ENV_API_KEY", "ENV_CA_FILE", "ENV_EMBEDDER",
    "ENV_STATE", "ENV_TIMEOUT", "AgentOSSettings", "GrpcEmbedder", "GrpcMemoryBackend",
    "backend_from_env", "embedder_from_env",
]
