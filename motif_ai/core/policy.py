"""Policy (§15, FR-AOS): what Agent OS, or ``[policy]`` in the configuration, does not allow.

Keys (all optional):

* ``deny_tools``: tools that may never run (matched by the name offered to the model or the name
  the tool server knows).
* ``allow_effect_tools``: when present, a tool marked as having effects must be in this list.
* ``max_turns``: agent turns per run; ``max_tokens``: prompt plus completion tokens per run.
* ``pause_at``: a fraction (0 < x < 1, default 0.8) of a limit at which ``--pause-on budget`` asks.

Two sources are merged, the stricter value winning (Agent OS's can never be loosened by the
configuration).  Enforced at op boundaries for every agent of the run, only under the runtime:
a turn is counted when it starts, tokens are counted as the model's answers arrive (so one call can
overshoot a token limit; the next call is refused), and a tool is checked before approval.  A
violation raises ``PolicyViolationError``.  One module-level read when no policy is set.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

from motif_ai.core.exceptions import PolicyViolationError

KEYS = ("deny_tools", "allow_effect_tools", "max_turns", "max_tokens", "pause_at")
DEFAULT_PAUSE_AT = 0.8


@dataclass(frozen=True)
class Policy:
    deny_tools: FrozenSet[str] = frozenset()
    allow_effect_tools: Optional[FrozenSet[str]] = None
    max_turns: Optional[int] = None
    max_tokens: Optional[int] = None
    pause_at: Optional[float] = None

    def limited(self) -> bool:
        return self.max_turns is not None or self.max_tokens is not None

    def to_dict(self) -> Dict[str, Any]:
        return {"deny_tools": sorted(self.deny_tools),
                "allow_effect_tools": None if self.allow_effect_tools is None
                else sorted(self.allow_effect_tools),
                "max_turns": self.max_turns, "max_tokens": self.max_tokens,
                "pause_at": self.pause_at}


def _names(origin: str, key: str, value: Any) -> FrozenSet[str]:
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{origin}: {key} must be a list of tool names")
    return frozenset(value)


def _count(origin: str, key: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{origin}: {key} must be an integer >= 1")
    return value


def parse(spec: Any, origin: str) -> Policy:
    """A policy from a JSON object; ``ValueError`` (naming ``origin``) for anything else."""
    if not isinstance(spec, Mapping):
        raise ValueError(f"{origin}: expected a JSON object")
    unknown = sorted(set(spec) - set(KEYS))
    if unknown:
        raise ValueError(f"{origin}: unknown policy key(s): {', '.join(unknown)}; "
                         f"known: {', '.join(KEYS)}")
    pause_at = spec.get("pause_at")
    if pause_at is not None and (isinstance(pause_at, bool) or not isinstance(pause_at, (int, float))
                                 or not 0 < pause_at < 1):
        raise ValueError(f"{origin}: pause_at must be a number between 0 and 1 (exclusive)")
    return Policy(
        deny_tools=_names(origin, "deny_tools", spec["deny_tools"]) if "deny_tools" in spec else frozenset(),
        allow_effect_tools=(_names(origin, "allow_effect_tools", spec["allow_effect_tools"])
                            if "allow_effect_tools" in spec else None),
        max_turns=_count(origin, "max_turns", spec["max_turns"]) if "max_turns" in spec else None,
        max_tokens=_count(origin, "max_tokens", spec["max_tokens"]) if "max_tokens" in spec else None,
        pause_at=float(pause_at) if pause_at is not None else None)


def _low(a: Optional[int], b: Optional[int]) -> Optional[int]:
    return b if a is None else a if b is None else min(a, b)


def merge(first: Optional[Policy], second: Optional[Policy]) -> Optional[Policy]:
    """The stricter of two policies: smaller limits, both deny lists, the intersection of the
    allow lists, the earlier pause."""
    if first is None or second is None:
        return first or second
    if first.allow_effect_tools is None:
        allow = second.allow_effect_tools
    elif second.allow_effect_tools is None:
        allow = first.allow_effect_tools
    else:
        allow = first.allow_effect_tools & second.allow_effect_tools
    return Policy(deny_tools=first.deny_tools | second.deny_tools, allow_effect_tools=allow,
                  max_turns=_low(first.max_turns, second.max_turns),
                  max_tokens=_low(first.max_tokens, second.max_tokens),
                  pause_at=_low(first.pause_at, second.pause_at))      # type: ignore[arg-type]


# -- the state of the run ------------------------------------------------------------------------
_lock = threading.Lock()
_policy: Optional[Policy] = None
_turns = 0
_tokens = 0
_paused: set = set()                      # budget kinds already asked about
_ask_budget = False                       # --pause-on budget


def configure(policy: Optional[Policy] = None, turns: int = 0, tokens: int = 0,
              pause_on_budget: bool = False) -> None:
    """Install the policy for a run, starting from what an earlier part of the run used; with no
    arguments, remove it."""
    global _policy, _turns, _tokens, _ask_budget
    with _lock:
        _policy, _turns, _tokens, _ask_budget = policy, turns, tokens, pause_on_budget and policy is not None
        _paused.clear()


def active() -> bool:
    return _policy is not None


def usage() -> Tuple[int, int]:
    return _turns, _tokens


def charge(tokens: int) -> None:
    """Count tokens a model answer used (called as the answers arrive)."""
    global _tokens
    if _policy is not None and tokens:
        with _lock:
            _tokens += tokens


def _over(kind: str, used: int, limit: int, agent: str) -> PolicyViolationError:
    return PolicyViolationError(
        f"policy: {kind} limit {limit} reached ({used} used); agent {agent!r} may not go on",
        rule=kind, agent=agent)


def check_tool(agent: str, tool: str, original: str, effects: bool) -> None:
    """Raise ``PolicyViolationError`` when the policy does not allow this tool to run."""
    policy = _policy
    if policy is None:
        return
    if tool in policy.deny_tools or original in policy.deny_tools:
        raise PolicyViolationError(f"policy: tool {original!r} is denied (agent {agent!r})",
                                   rule="deny_tools", agent=agent, tool=original)
    allowed = policy.allow_effect_tools
    if (effects and allowed is not None and tool not in allowed and original not in allowed):
        raise PolicyViolationError(
            f"policy: tool {original!r} has effects and is not in allow_effect_tools "
            f"(agent {agent!r})", rule="allow_effect_tools", agent=agent, tool=original)


def _crossed() -> Optional[Tuple[str, int, int]]:
    """The first budget kind whose pause point was reached and not yet asked about."""
    policy = _policy
    if policy is None or not _ask_budget:
        return None
    fraction = policy.pause_at or DEFAULT_PAUSE_AT
    for kind, used, limit in (("turns", _turns, policy.max_turns),
                              ("tokens", _tokens, policy.max_tokens)):
        if limit is not None and kind not in _paused and used >= fraction * limit:
            _paused.add(kind)
            return kind, used, limit
    return None


def _budget_pause(workflow: Any, agent: str, crossed: Tuple[str, int, int]) -> None:
    from motif_ai.core import interrupts
    kind, used, limit = crossed
    policy = _policy
    answer = interrupts.interrupt(
        {"budget": kind, "used": used, "limit": limit,
         "pause_at": (policy.pause_at if policy else None) or DEFAULT_PAUSE_AT, "agent": agent},
        key=f"budget:{kind}:1", workflow=workflow)
    action = interrupts.verdict(answer)[0]
    if action == "reject":
        raise PolicyViolationError(
            f"policy: stopped at the budget pause ({kind}: {used} of {limit})",
            rule="budget_pause", agent=agent)


def gate_turn(workflow: Any, agent: str) -> None:
    """At the start of an agent turn: refuse it when ``max_turns`` is reached, count it, and ask
    at the budget pause point."""
    global _turns
    policy = _policy
    if policy is None:
        return
    with _lock:
        if policy.max_turns is not None and _turns >= policy.max_turns:
            raise _over("max_turns", _turns, policy.max_turns, agent)
        _turns += 1
        crossed = _crossed()
    if crossed is not None:
        _budget_pause(workflow, agent, crossed)


def gate_model(workflow: Any, agent: str) -> None:
    """Before a model call: refuse it when ``max_tokens`` is used up; ask at the budget point."""
    policy = _policy
    if policy is None:
        return
    with _lock:
        if policy.max_tokens is not None and _tokens >= policy.max_tokens:
            raise _over("max_tokens", _tokens, policy.max_tokens, agent)
        crossed = _crossed()
    if crossed is not None:
        _budget_pause(workflow, agent, crossed)
