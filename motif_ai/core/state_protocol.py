"""The state protocol: how an agent reports its own state with each reply.

The model ends every reply with a block::

    <motif_state>{"topic": "...", "intent": "...", "summary": "...",
      "beliefs": {"level1": {...}, "level2": {...}},
      "state_variables": {"k": {"value": "...", "pinned": true}}}</motif_state>

This module builds the instruction that asks for it, parses and strips the
block from a reply, and turns what it found into a :class:`StateNode`.  It never
raises on a model's output: a missing or broken block gives a *provisional* node
whose summary is an excerpt of the reply.  Wiring into ``Workflow`` is a later
phase.  See ``docs/design/agent-memory.md``.

Rules
-----
* Only changes are reported.  Omitted fields mean "unchanged".
* A ``null`` value removes the entry **in this node only**: nodes are append-only
  and earlier nodes still hold it.  A pinned variable is removed only when the
  block also says ``"pinned": false``; a plain ``null`` is ignored and the value
  stays.
* Belief decay is set by the SDK (:class:`StateProtocolConfig`), never by the model.
* Every size limit is a field of :class:`StateProtocolConfig`.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from motif_ai.core.memory import StateNode, strip_control_blocks

OPEN_TAG = "<motif_state>"
CLOSE_TAG = "</motif_state>"

_INSTRUCTION = f"""\
End every reply with one state block: {OPEN_TAG}{{"topic": "", "summary": "", "state_variables": {{"key": {{"value": "", "pinned": false}}}}}}{CLOSE_TAG}
JSON only, no code fence, never mentioned to the user. Use the fewest tokens: topic 2-4 words; summary only if this turn added a fact, one terse line with just the new facts (else ""); omit every empty or unchanged part; "pinned": true only for what the user asks you to remember; a null value removes an entry."""
# Measured with gpt-4.1-mini (CUSMA-style recall run): the earlier, longer instruction (rolling
# summary, intent, beliefs) cost 104 output tokens a call; this one 63, with the same recall.
# The parser still accepts intent and beliefs, so a custom ``instruction`` may ask for them.
# The recall failsafe: a model that notices its notes lack something it needs asks for it,
# instead of telling the user it does not know.
_RECALL = ("If you need something from earlier that your notes do not contain, begin your reply with "
           "<motif_recall>a short search query</motif_recall> and write nothing else; you will then be "
           "given the notes. Do not do this when you can already answer.")

# A model forgets a formatting rule that sits in the system prompt, far from where it
# finishes writing; measured with four OpenAI models, a short reminder at the very end of
# the context raised the share of usable blocks from 2-8 of 11 turns to 9-11 of 11.  As the
# last system message or as a note on the user's input it works about equally; the input is
# the default because every chat server accepts it and the last message stays a user message.
_REMINDER = ("Reminder: finish your reply with the <motif_state>{...}</motif_state> block "
             "described above (even for a short reply).")


# Measured with OpenAI models (the facts only in storage, six questions each):
#  * with the recall paragraph only in the system prompt, gpt-4.1-mini never asked for notes
#    (0 requests) and told the user it lacked information; the request has to be in the reminder;
#  * how it is worded matters, and differs by model: a loose wording made gpt-4o-mini ask in
#    about 1 ordinary turn in 4, a strict one stopped gpt-4.1-mini from asking at all;
#  * this wording asked in 0 to 3% of ordinary turns on both and found the fact in 5 or 6 of 6
#    questions that mention earlier statements.
_RECALL_REMINDER = (" If you cannot answer because your notes lack something the user told you earlier "
                    "in this conversation, do not say you don't know: reply with only "
                    "<motif_recall>a short search query</motif_recall>. If you can answer, or the "
                    "question is new, just answer.")


@dataclass(frozen=True)
class StateProtocolConfig:
    """Limits and defaults of the state protocol.  Anything over a limit is cut or
    ignored and noted in :attr:`ParsedReply.problems`; it never raises."""

    max_block_chars: int = 2400       # a longer block is not parsed
    max_topic_chars: int = 150
    max_intent_chars: int = 150
    max_summary_chars: int = 600
    max_key_chars: int = 64
    max_value_chars: int = 240        # JSON length of one value
    max_changes: int = 15             # entries (variables and beliefs) per turn
    excerpt_chars: int = 240          # summary of a provisional node
    default_decay: float = 0.9        # per turn, for beliefs the model reports
    decay_by_key: Mapping[str, float] = field(default_factory=dict)
    instruction: Optional[str] = None  # replaces the built-in instruction text
    recall: bool = True                # the recall failsafe: let the model ask for notes it lacks
    reminder: Optional[str] = _REMINDER  # sent after the user's input; None turns it off
    reminder_as: str = "user"          # "user": added to the user's input; "system": a final system message

    def __post_init__(self) -> None:
        if self.reminder_as not in ("system", "user"):
            raise ValueError('reminder_as must be "system" or "user"')

    def decay_for(self, key: str) -> float:
        return self.decay_by_key.get(key, self.default_decay)


_DEFAULT = StateProtocolConfig()


def state_reminder(config: Optional[StateProtocolConfig] = None) -> Optional[str]:
    """The short reminder sent after the user's input, or ``None`` if it is switched off.

    The default reminder also carries the recall request when the failsafe is on; a custom
    ``reminder`` is used as given.
    """
    config = config or _DEFAULT
    if config.reminder is None:
        return None
    if config.recall and config.reminder == _REMINDER:
        return _REMINDER + _RECALL_REMINDER
    return config.reminder


def state_instruction(config: Optional[StateProtocolConfig] = None) -> str:
    """The text that asks the model for a state block."""
    config = config or _DEFAULT
    if config.instruction is not None:
        return config.instruction  # a custom text replaces the recall paragraph too
    return _INSTRUCTION + ("\n" + _RECALL if config.recall else "")


def add_state_instruction(system_prompt: str, config: Optional[StateProtocolConfig] = None) -> str:
    """A system prompt with the instruction appended.  The input is not changed."""
    instruction = state_instruction(config)
    return f"{system_prompt}\n\n{instruction}" if system_prompt else instruction


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

# What the model reported, already checked and cut to size.  A value of ``None`` means
# "remove".  Variables carry ``pinned`` as True, False, or None for "not stated".
Entry = Tuple[Any, float]


@dataclass
class StateDelta:
    topic: Optional[str] = None
    intent: Optional[str] = None
    summary: Optional[str] = None
    level1: Dict[str, Entry] = field(default_factory=dict)
    level2: Dict[str, Dict[str, Entry]] = field(default_factory=dict)
    state_variables: Dict[str, Tuple[Any, Optional[bool]]] = field(default_factory=dict)


@dataclass
class ParsedReply:
    """``text`` is what the user (or the next agent) gets: the reply without any
    state block.  ``delta`` is ``None`` when there was no usable block."""

    text: str
    delta: Optional[StateDelta]
    problems: List[str] = field(default_factory=list)


def _first_object(body: str) -> Any:
    """The JSON object at the start of ``body`` when stray text (often an extra brace) follows
    it; ``None`` when there is no such object.  Models copy the template's braces loosely."""
    try:
        value, _ = json.JSONDecoder().raw_decode(body.lstrip())
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


_RECALL_AT_START = re.compile(r"\A\s*<motif_recall>(.*?)</motif_recall>", re.DOTALL)
_EMPTY_FENCE = re.compile(r"\n?```[A-Za-z]*\s*```\s*\Z")
_FENCE_OPEN = re.compile(r"\A\s*```[A-Za-z]*\s*")
_FENCE_CLOSE = re.compile(r"\s*```\s*\Z")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _text(value: Any, limit: int, name: str, problems: List[str]) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        problems.append(f"{name} is not text; ignored")
        return None
    value = value.strip()
    if len(value) > limit:
        problems.append(f"{name} cut to {limit} characters")
        value = value[:limit].rstrip()
    return value


def _value(value: Any, config: StateProtocolConfig, name: str, problems: List[str]) -> Tuple[bool, Any]:
    """(ok, value) with the value kept only if its JSON form fits the limit."""
    try:
        size = len(json.dumps(value))
    except (TypeError, ValueError):
        problems.append(f"{name} is not JSON; ignored")
        return False, None
    if size > config.max_value_chars:
        problems.append(f"{name} is longer than {config.max_value_chars} characters; ignored")
        return False, None
    return True, value


def _key_ok(key: Any, config: StateProtocolConfig, problems: List[str]) -> bool:
    if not isinstance(key, str) or not key.strip():
        problems.append("an entry without a name was ignored")
        return False
    if len(key) > config.max_key_chars:
        problems.append(f"key {key[:20]!r}... is longer than {config.max_key_chars}; ignored")
        return False
    return True


def _belief_entry(raw: Any, config, name, problems) -> Optional[Entry]:
    confidence = 1.0
    if isinstance(raw, dict) and "value" in raw:
        if "confidence" in raw:
            if _is_number(raw["confidence"]):
                confidence = min(1.0, max(0.0, float(raw["confidence"])))
            else:
                problems.append(f"confidence of {name} is not a number; 1.0 used")
        raw = raw["value"]
    ok, value = _value(raw, config, name, problems)
    return (value, confidence) if ok else None


def _parse_delta(data: Any, config: StateProtocolConfig, problems: List[str]) -> Optional[StateDelta]:
    if not isinstance(data, dict):
        problems.append("the state block is not a JSON object")
        return None
    delta = StateDelta(
        topic=_text(data.get("topic"), config.max_topic_chars, "topic", problems),
        intent=_text(data.get("intent"), config.max_intent_chars, "intent", problems),
        summary=_text(data.get("summary"), config.max_summary_chars, "summary", problems),
    )
    budget = config.max_changes

    def take() -> bool:
        nonlocal budget
        if budget <= 0:
            return False
        budget -= 1
        return True

    skipped = 0
    variables = data.get("state_variables")
    if variables is not None and not isinstance(variables, dict):
        problems.append("state_variables is not an object; ignored")
        variables = None
    for key, raw in (variables or {}).items():
        if not _key_ok(key, config, problems):
            continue
        if not take():
            skipped += 1
            continue
        pinned = None
        if isinstance(raw, dict) and "value" in raw:
            if isinstance(raw.get("pinned"), bool):
                pinned = raw["pinned"]
            elif "pinned" in raw:
                problems.append(f"pinned of {key} is not true or false; ignored")
            raw = raw["value"]
        ok, value = _value(raw, config, f"state variable {key}", problems)
        if ok:
            delta.state_variables[key] = (value, pinned)

    beliefs = data.get("beliefs")
    if beliefs is not None and not isinstance(beliefs, dict):
        problems.append("beliefs is not an object; ignored")
        beliefs = None
    beliefs = beliefs or {}
    level1 = beliefs.get("level1") if isinstance(beliefs.get("level1"), dict) else {}
    level2 = beliefs.get("level2") if isinstance(beliefs.get("level2"), dict) else {}
    for key, raw in level1.items():
        if not _key_ok(key, config, problems):
            continue
        if not take():
            skipped += 1
            continue
        entry = _belief_entry(raw, config, f"belief {key}", problems)
        if entry is not None:
            delta.level1[key] = entry
    for agent, entries in level2.items():
        if not _key_ok(agent, config, problems) or not isinstance(entries, dict):
            continue
        for key, raw in entries.items():
            if not _key_ok(key, config, problems):
                continue
            if not take():
                skipped += 1
                continue
            entry = _belief_entry(raw, config, f"belief {agent}.{key}", problems)
            if entry is not None:
                delta.level2.setdefault(agent, {})[key] = entry
    if skipped:
        problems.append(f"{skipped} entries over the limit of {config.max_changes} per turn ignored")
    return delta


def parse_recall_request(
    reply: Optional[str], config: Optional[StateProtocolConfig] = None
) -> Optional[str]:
    """The query if ``reply`` starts with ``<motif_recall>query</motif_recall>`` (the model
    asking for notes it lacks), else ``None``.  Always ``None`` if the failsafe is off."""
    config = config or _DEFAULT
    if not reply or not config.recall:
        return None
    match = _RECALL_AT_START.match(reply)
    return match.group(1).strip()[:200] if match else None


def parse_reply(reply: Optional[str], config: Optional[StateProtocolConfig] = None) -> ParsedReply:
    """Split a reply into the text for the user and the state the model reported.

    Never raises.  Every ``<motif_state>`` block is removed from the text, also
    one that is cut off.  The last complete block is the one that is read.
    """
    config = config or _DEFAULT
    problems: List[str] = []
    if not reply:
        return ParsedReply("", None, problems)
    if OPEN_TAG not in reply and "<motif_recall>" not in reply:
        return ParsedReply(reply, None, problems)  # the usual case: nothing to do

    start = reply.rfind(OPEN_TAG)
    delta = None
    if start == -1:
        problems.append("no state block")
    else:
        end = reply.find(CLOSE_TAG, start)
        if end == -1:
            problems.append("the state block was not closed (reply cut off?)")
        else:
            body = reply[start + len(OPEN_TAG):end]
            if len(body) > config.max_block_chars:
                problems.append(f"the state block is longer than {config.max_block_chars} characters")
            else:
                body = _FENCE_CLOSE.sub("", _FENCE_OPEN.sub("", body, count=1), count=1)
                try:
                    data = json.loads(body)
                except ValueError:
                    data = _first_object(body)
                    if data is None:
                        problems.append("the state block is not valid JSON")
                    else:
                        problems.append("ignored text after the state block's JSON")
                        delta = _parse_delta(data, config, problems)
                else:
                    delta = _parse_delta(data, config, problems)
    text = _EMPTY_FENCE.sub("", strip_control_blocks(reply)).strip()
    return ParsedReply(text, delta, problems)


# ---------------------------------------------------------------------------
# Building the node
# ---------------------------------------------------------------------------

def node_from_reply(
    parsed: ParsedReply,
    *,
    workflow_id: str,
    agent_id: str,
    conversation_id: str,
    turn_start: int,
    turn_end: Optional[int] = None,
    parent: Optional[StateNode] = None,
    known_variables: Optional[Mapping[str, Mapping[str, Any]]] = None,
    config: Optional[StateProtocolConfig] = None,
) -> StateNode:
    """The new node for one turn.

    ``parent`` is the agent's previous node: it becomes the parent edge, and an
    omitted topic or intent is inherited from it.  ``known_variables`` are the
    agent's current state variables (``store.current_state(...)["state_variables"]``),
    used to keep a variable pinned when the model updates it without saying so.
    Without a usable block the node is provisional: its summary is an excerpt of
    the reply, and it carries no state changes.
    """
    config = config or _DEFAULT
    known = known_variables or {}
    node = StateNode(
        workflow_id=workflow_id,
        agent_id=agent_id,
        conversation_id=conversation_id,
        turn_start=turn_start,
        turn_end=turn_start if turn_end is None else turn_end,
        parent_node_ids=[parent.node_id] if parent is not None else [],
        topic=parent.topic if parent is not None else "",
        intent=parent.intent if parent is not None else "",
    )
    delta = parsed.delta
    if delta is None:
        node.provisional = True
        node.summary = parsed.text[: config.excerpt_chars].strip()
        return node

    if delta.topic is not None:
        node.topic = delta.topic
    if delta.intent is not None:
        node.intent = delta.intent
    # The summary is a rolling one: if the model left it out, the previous one still stands.
    node.summary = delta.summary or (parent.summary if parent is not None and parent.summary else
                                     parsed.text[: config.excerpt_chars].strip())

    for key, (value, pinned) in delta.state_variables.items():
        was_pinned = bool(known.get(key, {}).get("pinned", False))
        if value is None and was_pinned and pinned is not False:
            continue  # a pinned value is removed only on purpose
        if pinned is None:
            pinned = was_pinned
        node.state_variables[key] = {"value": value, "pinned": bool(pinned)}
    for key, (value, confidence) in delta.level1.items():
        node.set_belief(key, value, confidence, decay=config.decay_for(key))
    for agent, entries in delta.level2.items():
        for key, (value, confidence) in entries.items():
            node.set_agent_belief(agent, key, value, confidence, decay=config.decay_for(key))
    return node
