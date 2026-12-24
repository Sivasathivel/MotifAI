"""Where a recorded replay answers an op from the run record instead of running it.

Nothing is installed unless ``motif-ai replay`` installs a replayer (:func:`configure_replayer`);
plain mode and ``motif-ai run`` keep ``None``, and each entry point pays one read of it.

The replayer contract (``motif_ai.runtime.replay.Replayer`` implements it):

``send(workflow, kind, agent_name, user_input) -> Message``
    A call to an agent (``send`` or ``send_async``) was made; return the recorded reply or raise.
``stream(workflow, agent_name, user_input) -> Generator[str, None, Message]``
    The same for ``stream`` / ``stream_async``: yields the recorded reply, returns the Message.
``service(workflow, kind, node, args, kwargs) -> Any``
    A call to a service node (``service`` or ``service_async``); return the recorded result or
    raise the recorded error.

Anything the record cannot answer raises ``ReplayStop`` (a ``BaseException``, so application code
that catches ``Exception`` does not turn it into something else).
"""

from __future__ import annotations

from typing import Any, Optional

_replayer: Any = None


def configure_replayer(replayer: Any) -> None:
    """Install a replayer (``None`` removes it)."""
    global _replayer
    _replayer = replayer


def current_replayer() -> Optional[Any]:
    return _replayer
