"""Interrupt points declared at launch (FR-HITL-06): ``--approve``, ``--pause-before``,
``--pause-after``, ``--pause-on`` and the ``[hitl]`` configuration.

They behave exactly like the ones written in code.  A pause before or after an agent turn is a
guard of the input or output phase that escalates (so it is a recorded op, answered with
approve/edit/reject, resumable); a pause around a service node is an ``interrupt``; an approval is
the tool approval of :mod:`motif_ai.core.nodes`.  Selectors are matched per agent, node and tool
and cached, so an agent no selector names pays nothing and is not made durable.

Selectors (workflow names, not instances):

* ``--pause-before`` / ``--pause-after``: ``*``, ``WF``, ``WF:AGENT`` or ``WF:NODE`` (a service node).
* ``--approve``: ``all``, ``effects`` (tools marked as having effects), ``TOOL`` or
  ``WF:AGENT:TOOL``; ``*`` stands for any name in a part.
* ``--pause-on``: ``escalation`` (a guardrail block is shown to a person, who can let it through),
  ``error`` (a failed model or tool call of any agent is put to a person: retry, continue or abort)
  and ``budget`` (the policy's ``pause_at`` of ``max_turns``/``max_tokens`` is reached; see
  :mod:`motif_ai.core.policy`).

A point that never fired by the end of a completed run is an error (``unmatched``): a pause that
silently does not happen is not acceptable.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from motif_ai.core import guardrails
from motif_ai.core.guardrails import Escalate

BEFORE, AFTER, APPROVE = "before", "after", "approve"
ON_KINDS = ("escalation", "error", "budget")
INTERNAL = ("guard:", "interrupt:", "model:", "tool:")      # ops of the runtime itself


class Point:
    """One declared interrupt point."""

    def __init__(self, kind: str, text: str, parts: Tuple[str, ...]) -> None:
        self.kind, self.text, self.parts = kind, text, parts
        self.fired = 0

    def __repr__(self) -> str:
        return f"--{'approve' if self.kind == APPROVE else 'pause-' + self.kind} {self.text}"


def parse(kind: str, text: str) -> Point:
    """The point a selector declares; ``ValueError`` (naming it) when it is not one."""
    parts = tuple(text.split(":"))
    flag = "--approve" if kind == APPROVE else f"--pause-{kind}"
    if not text or any(not p.strip() for p in parts) or text != text.strip():
        raise ValueError(f"{flag} {text!r}: empty selector or empty part")
    if kind == APPROVE:
        if len(parts) not in (1, 3):
            raise ValueError(f"{flag} {text!r}: expected all, effects, TOOL or WF:AGENT:TOOL")
    elif len(parts) > 2:
        raise ValueError(f"{flag} {text!r}: expected *, WF, WF:AGENT or WF:NODE")
    return Point(kind, text, parts)


def parse_on(values: Sequence[str]) -> Tuple[str, ...]:
    out = []
    for value in values:
        if value not in ON_KINDS:
            raise ValueError(f"--pause-on {value!r}: expected {', '.join(ON_KINDS)}")
        out.append(value)
    return tuple(out)


_lock = threading.Lock()
_points: List[Point] = []
_on: Tuple[str, ...] = ()
_cache: Dict[Tuple[Any, ...], Any] = {}
_counts: Dict[str, int] = {}


def configure(approve: Sequence[str] = (), before: Sequence[str] = (), after: Sequence[str] = (),
              on: Sequence[str] = ()) -> None:
    """Install the points of a run; with no arguments, remove them.  Raises ``ValueError``."""
    global _points, _on
    points = ([parse(APPROVE, t) for t in approve] + [parse(BEFORE, t) for t in before]
              + [parse(AFTER, t) for t in after])
    parsed_on = parse_on(on)
    with _lock:
        _points, _on = points, parsed_on
        _cache.clear()
        _counts.clear()


def active() -> bool:
    """Whether any point is declared (one read, for the fast path)."""
    return bool(_points) or "error" in _on


def on_error() -> bool:
    """``--pause-on error``: a failed model or tool call is put to a person."""
    return "error" in _on


def on_budget() -> bool:
    return "budget" in _on


def error_answer(answer: Any) -> str:
    """``retry``, ``continue`` or ``abort`` from an answer to an error pause (``true`` continues,
    ``false`` aborts); ``HumanRejectedError`` for anything else."""
    from motif_ai.core.exceptions import HumanRejectedError
    if isinstance(answer, dict):
        answer = answer.get("action")
    if answer is True:
        return "continue"
    if answer is False:
        return "abort"
    if answer in ("retry", "continue", "abort"):
        return answer
    raise HumanRejectedError(f"not an answer to an error pause: {answer!r} "
                             "(expected retry, continue or abort)")


def review_blocks() -> bool:
    """``--pause-on escalation``: a guardrail block is shown to a person."""
    return "escalation" in _on


def take(base: str) -> int:
    """The next number of an interrupt key (per run)."""
    with _lock:
        n = _counts[base] = _counts.get(base, 0) + 1
        return n


def hit(point: Point) -> None:
    with _lock:
        point.fired += 1


def unmatched() -> List[Point]:
    """The declared points that never fired."""
    return [p for p in _points if p.fired == 0]


def _part(sel: str, name: str) -> bool:
    return sel == "*" or sel == name


def _located(point: Point, wf: str, name: str) -> bool:
    parts = point.parts
    if parts == ("*",):
        return True
    if len(parts) == 1:
        return parts[0] == wf
    return _part(parts[0], wf) and _part(parts[1], name)


class _Set:
    def __init__(self, guards: List[Any]) -> None:
        self.guards = guards


def _guard(point: Point, index: int):
    when = point.kind
    phase = "input" if when == BEFORE else "output"

    def check(ctx):
        return Escalate({"pause": when, "selector": point.text},
                        key=f"pause:{when}:{ctx.workflow}:{ctx.agent}:" + "{n}")
    guard = guardrails._Guard(phase, "pause", index, check, "pause", mandatory=True)
    guard.point = point
    return guard


def for_agent(wf: Optional[str], agent: str) -> Optional[_Set]:
    """The guards that make the turns of an agent pause (``None``: none do)."""
    if not _points or wf is None:
        return None
    key = ("agent", wf, agent)
    found = _cache.get(key, 0)
    if found == 0:
        guards = [_guard(p, i) for i, p in enumerate(_points)
                  if p.kind != APPROVE and _located(p, wf, agent)]
        found = _cache[key] = _Set(guards) if guards else None
    return found


def agent_durable(wf: Optional[str], agent: str, has_toolset: bool) -> bool:
    """Whether a declared point can suspend a turn of this agent."""
    if wf is None or not (_points or "error" in _on):
        return False
    if "error" in _on or for_agent(wf, agent) is not None:
        return True
    if not has_toolset:
        return False
    return any(p.kind == APPROVE and (len(p.parts) == 1 or (
        _part(p.parts[0], wf) and _part(p.parts[1], agent))) for p in _points)


def approving(wf: Optional[str], agent: str, tool: str, original: str,
              effects: bool) -> Optional[Point]:
    """The ``--approve`` point that asks before this tool runs, if any."""
    if not _points or wf is None:
        return None
    for point in _points:
        if point.kind != APPROVE:
            continue
        parts = point.parts
        if len(parts) == 1:
            sel = parts[0]
            if sel == "all" or (sel == "effects" and effects) or sel in (tool, original):
                return point
        elif (_part(parts[0], wf) and _part(parts[1], agent)
              and (parts[2] == "*" or parts[2] in (tool, original))):
            return point
    return None


def service_points(wf: Optional[str], node: str, when: str) -> List[Point]:
    """The points that pause a service node before or after a call."""
    if not _points or wf is None or node.startswith(INTERNAL):
        return []
    key = ("service", wf, node, when)
    found = _cache.get(key)
    if found is None:
        found = _cache[key] = [p for p in _points if p.kind == when and _located(p, wf, node)]
    return found
