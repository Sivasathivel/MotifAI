"""Where a recorded replay answers an op from the run record instead of running it.

Nothing is installed unless ``motif-ai replay`` installs a replayer (:func:`configure_replayer`);
plain mode and ``motif-ai run`` keep ``None``, and each entry point pays one read of it.

The replayer contract (``motif_ai.runtime.replay.Replayer`` implements it):

``answer(workflow, kind, agent_name, user_input[, parts=...]) -> Message | Live``
    A call to an agent (``send``, ``send_async``, ``stream`` or ``stream_async``) was made;
    return the recorded reply, raise the recorded error, or return :class:`Live` when this and
    the calls after it run for real (a live replay; ``Live.user_input`` is the text to send).
    ``parts`` (media parts) is passed only when the call has media; a replayer must match the
    media as well as the words, and give back the media of a recorded reply (``Message.parts``).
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

import contextvars
from typing import Any, Optional, Tuple

_replayer: Any = None
_gates: Any = None                        # runtime.nondet: answers version_gate; None outside a run
_superseding: "contextvars.ContextVar[Optional[Tuple[str, str, str]]]" = contextvars.ContextVar(
    "motif_superseding", default=None)


def supersede(old_op: str, workflow: str, node: str) -> None:
    """A resume runs for real an op the run died in: the next op issued here for that workflow
    and node replaces ``old_op`` in the run journal."""
    _superseding.set((old_op, workflow, node))


def take_superseded(workflow: str, node: str) -> Optional[str]:
    """The op the op being issued replaces, if it is the one a resume meant (once)."""
    mark = _superseding.get()
    if mark is None:
        return None
    _superseding.set(None)
    return mark[0] if (mark[1], mark[2]) == (workflow, node) else None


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


def configure_gates(provider: Any) -> None:
    """Install what answers :func:`version_gate` (a callable ``name -> bool``; ``None`` removes it)."""
    global _gates
    _gates = provider


def version_gate(name: str) -> bool:
    """``True`` in a new run, which records that the run took the new code path; in a run that is
    resumed or replayed, the value that run recorded (``False`` for a name it never saw), so that
    code can change without diverging the runs that already exist.  ``True`` outside
    ``motif-ai run``/``resume``/``replay``, where nothing is recorded."""
    if not isinstance(name, str) or not name:
        raise ValueError("version_gate needs a non-empty name")
    provider = _gates
    return True if provider is None else bool(provider(name))


def current_replayer() -> Optional[Any]:
    return _replayer
