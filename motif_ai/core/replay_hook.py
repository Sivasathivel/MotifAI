"""Where a recorded replay answers an op from the run record instead of running it.

Nothing is installed unless ``motif-ai replay`` installs a replayer (:func:`configure_replayer`);
plain mode and ``motif-ai run`` keep ``None``, and each entry point pays one read of it.

The replayer contract (``motif_ai.runtime.replay.Replayer`` implements it):

``answer(workflow, kind, agent_name, user_input) -> Message | Live``
    A call to an agent (``send``, ``send_async``, ``stream`` or ``stream_async``) was made;
    return the recorded reply, raise the recorded error, or return :class:`Live` when this and
    the calls after it run for real (a live replay; ``Live.user_input`` is the text to send).
``service(workflow, kind, node, args, kwargs) -> Any | LIVE``
    A call to a service node; return the recorded result, raise the recorded error, or return
    :data:`LIVE` to call the function.
``tool(agent, tool_name, arguments) -> str | LIVE``
    A tool call made by a live turn: the recorded result, :data:`LIVE` to call the tool, or a
    stop when the tool is not allowed.

Anything the record cannot answer raises ``ReplayStop`` (a ``BaseException``, so application code
that catches ``Exception`` does not turn it into something else).
"""

from __future__ import annotations

from typing import Any, Optional

_replayer: Any = None


class Live:
    """The answer of a replayer that lets a call run for real."""

    __slots__ = ("user_input",)

    def __init__(self, user_input: str) -> None:
        self.user_input = user_input


LIVE = object()           # for a service or tool call: nothing recorded answers it, run it


def configure_replayer(replayer: Any) -> None:
    """Install a replayer (``None`` removes it)."""
    global _replayer
    _replayer = replayer


def current_replayer() -> Optional[Any]:
    return _replayer
