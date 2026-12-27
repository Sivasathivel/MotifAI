"""Model providers (FR-PRV-01) and the contracts for bringing your own (see ``base``)."""
from motif_ai.core.providers.base import (LLMBackend, Provider, Reply, StreamEnd, StructuredRequest,
                                          check_meta, current_structured, get_provider,
                                          provider_names, register_provider, structured_scope)
from motif_ai.core.providers.anthropic import AnthropicMessages
from motif_ai.core.providers.azure import AzureOpenAIChat, AzureOpenAIResponses
from motif_ai.core.providers.gemini import Gemini
from motif_ai.core.providers.openai_chat import OpenAIChat
from motif_ai.core.providers.openai_responses import OpenAIResponses
from motif_ai.core.providers.wireformat import StreamState, WireFormat

register_provider("openai", OpenAIChat)
register_provider("openai-responses", OpenAIResponses)
register_provider("anthropic", AnthropicMessages)
register_provider("gemini", Gemini)
register_provider("azure-openai", AzureOpenAIChat)
register_provider("azure-openai-responses", AzureOpenAIResponses)

__all__ = ["LLMBackend", "Provider", "Reply", "StreamEnd", "StructuredRequest", "check_meta",
           "current_structured", "get_provider", "provider_names", "register_provider",
           "structured_scope", "OpenAIChat", "OpenAIResponses", "AnthropicMessages", "Gemini", "AzureOpenAIChat", "AzureOpenAIResponses", "WireFormat",
           "StreamState"]
