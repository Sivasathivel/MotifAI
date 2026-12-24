"""Ordering Contract v1 (spec 9.3, Tier S2): which call of a loop iteration may be made now.

When the iterations of a loop run at the same time, the calls to one agent must still be made in
the order of the iterations, or the agent's history would differ from a sequential run.  Every
managed call of an iteration therefore asks a *rule* before it takes its place in the agent's
queue.  The rule sees a read-only :class:`Gate` and answers ``True`` (go) or ``False`` (wait; it is
asked again whenever any iteration moves on).

The default rule (:class:`DefaultRule`) is the conservative one: a call of iteration *j* to
agent *A* waits until no earlier iteration can still call *A*, where "can still" means that
iteration has not finished and has not passed every site of its body that may call *A*.  A site
whose target is not known beforehand (``dynamic``, or a service reached through ``execute``)
counts as any target of its kind.  A call that reads other agents' notes (``refs=``, graph search)
also waits for earlier iterations' sites that may call those agents, and the reverse.

Agent OS may supply its own rule, in the way of the Redaction Contract::

    MOTIF_AGENTOS_ORDERING=package.module:factory      # factory(default_rule) -> rule

A rule is any object with ``may_issue(gate) -> bool``.  A factory that cannot be loaded, raises,
or returns something that is not a rule is a :class:`~motif_ai.runtime.config.ConfigError` (no
silent fallback).  The engine keeps two guarantees whatever the rule says: the lowest unfinished
iteration is never held back by a rule (a rule can slow a run, not deadlock it), and effectful
calls, calls that cannot be classified and calls that read through graph search are ordered by
the engine itself (they wait for every earlier iteration to finish).  A rule that raises fails the
iteration with :class:`OrderingRuleError`.
"""

from __future__ import annotations

import importlib
import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

from motif_ai.runtime.config import ConfigError

ENV_ORDERING = "MOTIF_AGENTOS_ORDERING"        # "package.module:factory", set by Agent OS
ANY = "*"                                       # a site whose target is not known beforehand


class OrderingError(ConfigError):
    """The ordering factory named in ``MOTIF_AGENTOS_ORDERING`` is unusable."""


class OrderingRuleError(RuntimeError):
    """The ordering rule raised while a call of a loop iteration asked it."""


@dataclass(frozen=True)
class SiteInfo:
    """A managed call in the body of the loop."""
    position: int
    kind: str                  # "agent" or "service"
    target: str                # the name, or ``ANY``
    repeats: bool              # inside an inner loop of the body
    reads: bool                # may read other agents' notes (refs=, or graph search)
    limit: float               # an iteration whose position is >= limit can no longer make this call


@dataclass(frozen=True)
class Earlier:
    """An earlier iteration."""
    iteration: int
    position: int              # the last site it has started (0: none yet)
    finished: bool


@dataclass(frozen=True)
class Gate:
    """The call that asks to be made."""
    iteration: int
    position: int
    kind: str                  # "agent" or "service"
    target: str                # the agent or service name
    reads: frozenset           # names of the agents whose notes it may read; ``ANY`` for all
    sites: Tuple[SiteInfo, ...]
    earlier: Tuple[Earlier, ...]


def site_limits(sites: Sequence[Tuple[int, str, str, bool, bool]]) -> Tuple[SiteInfo, ...]:
    """``SiteInfo`` for ``(position, kind, target, repeats, reads)``.  A site that does not
    repeat is passed once an iteration has started that site or a later one; a site inside an
    inner loop only once an iteration has started a later site that is outside every inner loop."""
    ordered = sorted(sites)
    out = []
    for position, kind, target, repeats, reads in ordered:
        if repeats:
            later = [p for p, _, _, r, _ in ordered if p > position and not r]
            limit = float(min(later)) if later else math.inf
        else:
            limit = float(position)
        out.append(SiteInfo(position, kind, target, repeats, reads, limit))
    return tuple(out)


class DefaultRule:
    """Wait while an earlier iteration may still make a call that must come first."""

    def may_issue(self, gate: Gate) -> bool:
        for earlier in gate.earlier:
            if earlier.finished:
                continue
            for site in gate.sites:
                if earlier.position >= site.limit:
                    continue                       # that iteration is past this site
                if self._conflicts(site, gate):
                    return False
        return True

    @staticmethod
    def _conflicts(site: SiteInfo, gate: Gate) -> bool:
        if site.kind == gate.kind and (site.target == ANY or gate.target == ANY
                                       or site.target == gate.target):
            return True                            # the same agent or service: keep the order
        if gate.kind == "agent" and site.kind == "agent":
            if site.reads:
                return True                        # that call may read this agent's notes
            if gate.reads and (ANY in gate.reads or site.target == ANY or site.target in gate.reads):
                return True                        # this call reads that agent's notes
        return False


def _load_factory(spec: str) -> Callable[..., Any]:
    module_name, sep, attribute = spec.partition(":")
    if not sep or not module_name.strip() or not attribute.strip():
        raise OrderingError(f"{ENV_ORDERING}: expected 'package.module:factory' (got {spec!r})")
    try:
        target: Any = importlib.import_module(module_name.strip())
        for part in attribute.strip().split("."):
            target = getattr(target, part)
    except Exception as exc:                       # noqa: BLE001
        raise OrderingError(f"{ENV_ORDERING}: cannot load {spec!r}: "
                            f"{type(exc).__name__}: {exc}") from None
    if not callable(target):
        raise OrderingError(f"{ENV_ORDERING}: {spec!r} is not callable")
    return target


def build_rule(env: Optional[Mapping[str, str]] = None) -> Any:
    """The rule for a run: the default one, unless Agent OS names a factory in
    ``MOTIF_AGENTOS_ORDERING``.  The factory is called with the default rule
    (``factory(default) -> rule``) so it can wrap it or replace it."""
    env = os.environ if env is None else env
    default = DefaultRule()
    spec = (env.get(ENV_ORDERING) or "").strip()
    if not spec:
        return default
    factory = _load_factory(spec)
    try:
        rule = factory(default)
    except Exception as exc:                       # noqa: BLE001
        raise OrderingError(f"{ENV_ORDERING}: {spec!r} failed: "
                            f"{type(exc).__name__}: {exc}") from None
    if not callable(getattr(rule, "may_issue", None)):
        raise OrderingError(f"{ENV_ORDERING}: {spec!r} did not return a rule "
                            "(needs may_issue(gate) -> bool)")
    return rule
