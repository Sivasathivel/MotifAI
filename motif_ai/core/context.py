"""The episode round a ``send()`` is made in, so that a repeated call is answered once.

``Episode.step()`` runs each agent's callable inside :func:`episode_turn_scope`.  A ``send()`` in
there takes a tag (episode, round, agent, call number); the turn stores it, and when the same tag
comes again (the callable is run again after a restart that stopped between the agent's reply and
the episode's record of it) the stored reply is returned without calling the model.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional


class EpisodeTurnContext:
    def __init__(self, episode_id: str, round_number: int, agent: str) -> None:
        self.episode_id, self.round, self.agent = episode_id, round_number, agent
        self._calls = 0

    def next_tag(self) -> str:
        """The tag of the next ``send()`` of this callable in this round."""
        tag = json.dumps([self.episode_id, self.round, self.agent, self._calls])
        self._calls += 1
        return tag


_current: ContextVar[Optional[EpisodeTurnContext]] = ContextVar("motif_episode_turn", default=None)


@contextmanager
def episode_turn_scope(episode_id: str, round_number: int, agent: str) -> Iterator[None]:
    token = _current.set(EpisodeTurnContext(episode_id, round_number, agent))
    try:
        yield
    finally:
        _current.reset(token)


def next_episode_tag() -> Optional[str]:
    """The tag for a ``send()`` made now, or ``None`` outside an episode round."""
    context = _current.get()
    return context.next_tag() if context is not None else None
