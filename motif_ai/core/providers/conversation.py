"""The neutral conversation model that wire formats are built from (FR-PRV-01, M7b-2b).

Every HTTP model API describes the same things: a system prompt, ordered turns of a user and an
assistant, and in a turn text, tool calls and tool results.  What differs is the *spelling*.  This module
holds the part that is the same, once, so a format only writes its spelling:

* ``TextPart`` / ``ToolUsePart`` / ``ToolResultPart`` / ``MediaPart`` (``media.py``: pictures, documents, sound,
  video): what a turn can hold.  Tool
  arguments are an object here (a format that wants a JSON string dumps it).
* ``Turn.state``: what a provider handed back with an assistant reply and wants sent back unchanged
  (Anthropic's signed ``thinking`` blocks, OpenAI's encrypted reasoning items, Gemini's thought
  signatures).  It is opaque: the SDK carries it, never reads it.
* ``Conversation`` and :func:`conversation_from_wire`: the system prompt joined, consecutive turns of one
  role merged, the conversation checked to start with a user turn.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers.media import MediaPart


@dataclass
class TextPart:
    text: str


@dataclass
class ToolUsePart:
    id: str
    name: str
    input: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResultPart:
    id: str
    content: str


Part = Union[TextPart, ToolUsePart, ToolResultPart, MediaPart]


@dataclass
class Turn:
    role: str                                    # "user" or "assistant"
    parts: List[Part] = field(default_factory=list)
    state: List[Any] = field(default_factory=list)


@dataclass
class Conversation:
    system: str
    turns: List[Turn]


def _text(content: Any) -> str:
    return content if isinstance(content, str) else json.dumps(content)


def conversation_from_wire(messages: List[Dict[str, Any]], *, start_with_user: bool = True) -> Conversation:
    """The conversation of the SDK's wire messages (``role``/``content``/``tool_calls``/``tool_call_id``,
    plus ``provider_state`` on an assistant message).  Raises ``LLMError`` for a conversation no format
    can send: none with a user turn, or one that starts with the assistant."""
    system: List[str] = []
    turns: List[Turn] = []

    def add(role: str, parts: List[Part], state: Optional[List[Any]] = None) -> None:
        if not parts and not state:
            return
        if turns and turns[-1].role == role:
            turns[-1].parts.extend(parts)
            turns[-1].state.extend(state or [])
        else:
            turns.append(Turn(role, list(parts), list(state or [])))

    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role == "system":
            if content:
                system.append(_text(content))
        elif role == "tool":
            add("user", [ToolResultPart(m.get("tool_call_id", ""), _text(content))])
        elif role == "assistant":
            parts: List[Part] = [TextPart(_text(content))] if content else []
            parts.extend(m.get("parts") or [])
            for call in m.get("tool_calls") or []:
                parts.append(ToolUsePart(call["id"], call["function"]["name"],
                                         json.loads(call["function"]["arguments"] or "{}")))
            add("assistant", parts, m.get("provider_state") or [])
        elif content or m.get("parts"):
            add("user", ([TextPart(_text(content))] if content else []) + list(m.get("parts") or []))
    if not turns:
        raise LLMError("the conversation has no user message; a model API needs at least one")
    if start_with_user and turns[0].role != "user":
        raise LLMError("a conversation must begin with a user message; it begins with "
                       f"{turns[0].role!r}")
    return Conversation("\n\n".join(system), turns)
