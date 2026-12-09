"""Pinning facts from text: a helper, not something the SDK does on its own.

What counts as a fact is the application's decision.  :func:`pin_facts` takes the figures and
identifiers (anything with a digit in it) out of a text the agent was told or said itself, and
pins each one with the few words before it, so it is in every following prompt however long the
conversation gets.  Call it with the input before ``send()`` and with the reply after::

    pin_facts(wf, "Analyst", "told", user_input, "round 3")
    reply = wf.send("Analyst", user_input)
    pin_facts(wf, "Analyst", "said", reply.content, "round 3")

Facts written only in words are not caught: pass a ``pattern`` of your own, or pin them yourself
with :meth:`~motif_ai.core.workflow.Workflow.remember`.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Pattern

#: A figure or an identifier: a word with a digit in it, with a currency sign or a percent sign.
DEFAULT_FACT: Pattern[str] = re.compile(r"[$€]?\b[\w-]*\d(?:[\w.,-]*\w)?%?")

_MAX_KEY = 64
_HEADER = re.compile(r"\[(\w+)\]")


def pin_facts(
    workflow: Any,
    agent: str,
    source: str,
    text: str,
    label: str = "",
    pattern: Optional[Pattern[str]] = None,
    context_chars: int = 50,
) -> int:
    """Pin the facts in ``text`` for ``agent``; return how many were new.

    ``source`` says where they came from ("told": the agent was told, "said": it said it).  A
    line holding only ``[Name]`` says whose section follows.  ``label`` (a round, a turn) is
    recorded with each fact: the first time it appeared; a repeat does not overwrite it.  Each pin
    is ``"<source>[ about <name>]: <fact>"`` (cut to 64 characters) with the words before the
    fact as its value.
    """
    pattern = pattern or DEFAULT_FACT
    known = set(workflow.get_memory_state(agent)["state_variables"])
    section = ""
    added = 0
    for line in text.splitlines():
        header = _HEADER.fullmatch(line.strip())
        if header:
            section = f" about {header.group(1)}"
            continue
        for found in pattern.finditer(line):
            words = line[max(0, found.start() - context_chars):found.end()].strip()
            key = f"{source}{section}: {found.group(0)}"[:_MAX_KEY]
            if key not in known:
                known.add(key)
                workflow.remember(agent, key, f"{label}: {words}" if label else words)
                added += 1
    return added
