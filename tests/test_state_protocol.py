"""Tests for motif_ai.core.state_protocol (phase 2)."""

import json
import random
import string
import time

import pytest

from motif_ai import MemoryStore, StateNode
from motif_ai.core import memory
from motif_ai.core.state_protocol import (
    CLOSE_TAG,
    OPEN_TAG,
    StateProtocolConfig,
    add_state_instruction,
    node_from_reply,
    parse_reply,
    state_instruction,
)
from test_memory import FakeEmbedder


@pytest.fixture(autouse=True)
def fake_default_embedder(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


def block(**fields):
    return f"{OPEN_TAG}{json.dumps(fields)}{CLOSE_TAG}"


def node(parsed, **kwargs):
    arguments = dict(workflow_id="wf", agent_id="a", conversation_id="c", turn_start=0)
    arguments.update(kwargs)
    return node_from_reply(parsed, **arguments)


# ---------------------------------------------------------------------------
# Instruction
# ---------------------------------------------------------------------------

def test_instruction_is_added_without_changing_the_prompt():
    prompt = "You are the US negotiator."
    combined = add_state_instruction(prompt)
    assert combined.startswith(prompt) and state_instruction() in combined
    assert prompt == "You are the US negotiator."
    assert add_state_instruction("") == state_instruction()


def test_instruction_can_be_replaced_and_stays_small():
    assert state_instruction(StateProtocolConfig(instruction="custom")) == "custom"
    assert len(state_instruction()) / 4 < 260  # tokens, roughly: paid on every call
    assert "motif_recall" in state_instruction()
    assert "motif_recall" not in state_instruction(StateProtocolConfig(recall=False))
    assert StateProtocolConfig().reminder_as == "user"
    with pytest.raises(ValueError):
        StateProtocolConfig(reminder_as="assistant")


# ---------------------------------------------------------------------------
# Parsing: the normal case
# ---------------------------------------------------------------------------

def test_reply_without_a_block_is_returned_unchanged():
    reply = "Just an answer.\n\n  with spacing  "
    parsed = parse_reply(reply)
    assert parsed.text == reply and parsed.delta is None and parsed.problems == []


def test_empty_and_none_replies():
    for reply in ("", None):
        parsed = parse_reply(reply)
        assert parsed.text == "" and parsed.delta is None


def test_block_is_read_and_removed_from_the_text():
    reply = "Ten percent.\n" + block(
        topic="tariffs", intent="get a deal", summary="Steel at 10%.",
        state_variables={"rate": {"value": 0.1, "pinned": True}},
        beliefs={"level1": {"canada_firm": {"value": True, "confidence": 0.7}},
                 "level2": {"Canada": {"wants_dairy": {"value": "protected"}}}})
    parsed = parse_reply(reply)
    assert parsed.text == "Ten percent." and parsed.problems == []
    delta = parsed.delta
    assert (delta.topic, delta.intent, delta.summary) == ("tariffs", "get a deal", "Steel at 10%.")
    assert delta.state_variables == {"rate": (0.1, True)}
    assert delta.level1 == {"canada_firm": (True, 0.7)}
    assert delta.level2 == {"Canada": {"wants_dairy": ("protected", 1.0)}}


def test_requested_json_stays_valid_after_stripping():
    wanted = {"offer": 10, "items": ["steel", "dairy"]}
    parsed = parse_reply(json.dumps(wanted, indent=2) + "\n" + block(topic="offer"))
    assert json.loads(parsed.text) == wanted


def test_shorthand_values_are_accepted():
    parsed = parse_reply("x" + block(state_variables={"k": "v"}, beliefs={"level1": {"b": 5}}))
    assert parsed.delta.state_variables == {"k": ("v", None)}
    assert parsed.delta.level1 == {"b": (5, 1.0)}


def test_block_wrapped_in_a_code_fence_is_read():
    body = json.dumps({"topic": "t"})
    parsed = parse_reply(f"Answer\n{OPEN_TAG}\n```json\n{body}\n```\n{CLOSE_TAG}")
    assert parsed.delta.topic == "t" and parsed.text == "Answer"


def test_a_fence_around_the_whole_block_leaves_no_empty_fence():
    parsed = parse_reply("Answer\n```\n" + block(topic="t") + "\n```")
    assert parsed.text == "Answer" and parsed.delta.topic == "t"


def test_last_block_is_read_and_all_are_removed():
    reply = block(topic="first") + "middle" + block(topic="second")
    parsed = parse_reply(reply)
    assert parsed.delta.topic == "second"
    assert OPEN_TAG not in parsed.text and "middle" in parsed.text


def test_recall_tag_never_reaches_the_user():
    parsed = parse_reply("<motif_recall>old fact</motif_recall>Sure." + block(topic="t"))
    assert parsed.text == "Sure." and parsed.delta.topic == "t"


# ---------------------------------------------------------------------------
# Parsing: broken blocks never raise
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reply, problem", [
    ("Answer " + OPEN_TAG + '{"topic": "cut off', "not closed"),
    ("Answer " + OPEN_TAG + "not json" + CLOSE_TAG, "not valid JSON"),
    ("Answer " + OPEN_TAG + "[1, 2]" + CLOSE_TAG, "not a JSON object"),
    ("Answer " + OPEN_TAG + "" + CLOSE_TAG, "not valid JSON"),
    ("Answer " + CLOSE_TAG, None),
])
def test_broken_blocks_give_no_delta_and_clean_text(reply, problem):
    parsed = parse_reply(reply)
    assert parsed.delta is None
    assert OPEN_TAG not in parsed.text and "cut off" not in parsed.text
    assert parsed.text.startswith("Answer")
    if problem:
        assert any(problem in p for p in parsed.problems)


def test_oversized_block_is_not_parsed_but_still_removed():
    huge = block(summary="x" * 5000)
    parsed = parse_reply("Answer" + huge)
    assert parsed.delta is None and parsed.text == "Answer"
    assert any("longer than" in p for p in parsed.problems)
    assert parse_reply("Answer" + huge, StateProtocolConfig(max_block_chars=10000)).delta is not None


def test_wrong_types_are_ignored_not_fatal():
    reply = "A" + block(topic=5, intent=["x"], summary=None, state_variables=[1],
                        beliefs={"level1": "oops", "level2": {"Canada": 3}})
    parsed = parse_reply(reply)
    delta = parsed.delta
    assert (delta.topic, delta.intent, delta.summary) == (None, None, None)
    assert delta.state_variables == {} and delta.level1 == {} and delta.level2 == {}
    assert parsed.problems


def test_bad_confidence_and_pinned_are_handled():
    reply = "A" + block(
        beliefs={"level1": {"low": {"value": 1, "confidence": -4}, "high": {"value": 1, "confidence": 9},
                            "bad": {"value": 1, "confidence": "sure"}}},
        state_variables={"k": {"value": 1, "pinned": "yes"}})
    delta = parse_reply(reply).delta
    assert delta.level1 == {"low": (1, 0.0), "high": (1, 1.0), "bad": (1, 1.0)}
    assert delta.state_variables == {"k": (1, None)}


# ---------------------------------------------------------------------------
# Size limits, and changing them
# ---------------------------------------------------------------------------

def test_text_fields_are_cut_to_their_limits():
    config = StateProtocolConfig(max_topic_chars=5, max_intent_chars=6, max_summary_chars=7)
    parsed = parse_reply("A" + block(topic="abcdefgh", intent="abcdefghi", summary="abcdefghij"), config)
    delta = parsed.delta
    assert (delta.topic, delta.intent, delta.summary) == ("abcde", "abcdef", "abcdefg")
    assert len(parsed.problems) == 3


def test_limits_are_changeable():
    long_value = "v" * 300
    reply = "A" + block(state_variables={"k": {"value": long_value}})
    assert parse_reply(reply).delta.state_variables == {}
    bigger = StateProtocolConfig(max_value_chars=400)
    assert parse_reply(reply, bigger).delta.state_variables == {"k": (long_value, None)}


def test_only_the_first_changes_over_the_limit_are_kept():
    limit = StateProtocolConfig().max_changes
    variables = {f"k{i}": i for i in range(limit + 5)}
    parsed = parse_reply("A" + block(state_variables=variables))
    assert list(parsed.delta.state_variables) == [f"k{i}" for i in range(limit)]
    assert any("over the limit" in p for p in parsed.problems)
    wide = StateProtocolConfig(max_changes=limit + 10)
    assert len(parse_reply("A" + block(state_variables=variables), wide).delta.state_variables) == limit + 5


def test_long_and_blank_keys_are_ignored():
    parsed = parse_reply("A" + block(state_variables={"k" * 100: 1, " ": 2, "ok": 3}))
    assert parsed.delta.state_variables == {"ok": (3, None)}


# ---------------------------------------------------------------------------
# Building the node
# ---------------------------------------------------------------------------

def test_node_from_a_full_block():
    parsed = parse_reply("A" + block(
        topic="tariffs", intent="deal", summary="Steel at 10%.",
        state_variables={"rate": {"value": 0.1, "pinned": True}},
        beliefs={"level1": {"firm": {"value": True, "confidence": 0.6}},
                 "level2": {"Canada": {"dairy": {"value": "protected"}}}}))
    result = node(parsed, turn_start=3, turn_end=4)
    assert (result.topic, result.intent, result.summary) == ("tariffs", "deal", "Steel at 10%.")
    assert (result.turn_start, result.turn_end, result.provisional) == (3, 4, False)
    assert result.state_variables == {"rate": {"value": 0.1, "pinned": True}}
    assert result.beliefs["level1"] == {"firm": {"value": True, "confidence": 0.6}}
    assert result.beliefs["level2"]["Canada"]["dairy"] == {"value": "protected", "confidence": 1.0}


def test_decay_comes_from_the_sdk_not_the_model():
    reply = "A" + block(beliefs={"level1": {"a": {"value": 1}, "b": {"value": 2}}},
                        state_variables={"decay": 0.1})
    config = StateProtocolConfig(default_decay=0.8, decay_by_key={"b": 0.5})
    result = node(parse_reply(reply, config), config=config)
    assert result.beliefs["level1_decay"] == {"a": 0.8, "b": 0.5}
    assert node(parse_reply(reply)).beliefs["level1_decay"] == {"a": 0.9, "b": 0.9}


def test_omitted_topic_and_intent_come_from_the_parent():
    parent = StateNode("wf", "a", topic="tariffs", intent="deal")
    result = node(parse_reply("A" + block(summary="s")), parent=parent)
    assert (result.topic, result.intent) == ("tariffs", "deal")
    assert result.parent_node_ids == [parent.node_id]
    changed = node(parse_reply("A" + block(topic="dairy")), parent=parent)
    assert (changed.topic, changed.intent) == ("dairy", "deal")


def test_missing_summary_falls_back_to_an_excerpt_but_is_not_provisional():
    result = node(parse_reply("The answer is long. " * 30 + block(topic="t")))
    assert result.summary.startswith("The answer is long.")
    assert len(result.summary) <= StateProtocolConfig().excerpt_chars
    assert not result.provisional


@pytest.mark.parametrize("reply", [
    "Plain answer with no block.",
    "Answer" + OPEN_TAG + '{"topic": "cut',
    "Answer" + OPEN_TAG + "garbage" + CLOSE_TAG,
])
def test_no_usable_block_gives_a_provisional_node(reply):
    parent = StateNode("wf", "a", topic="tariffs", intent="deal")
    result = node(parse_reply(reply), parent=parent)
    assert result.provisional and result.summary.startswith(("Plain answer", "Answer"))
    assert result.state_variables == {} and result.beliefs["level1"] == {}
    assert (result.topic, result.intent) == ("tariffs", "deal")  # carried, nothing invented
    assert len(result.summary) <= StateProtocolConfig().excerpt_chars


def test_provisional_excerpt_length_is_changeable():
    config = StateProtocolConfig(excerpt_chars=10)
    assert len(node(parse_reply("x" * 100), config=config).summary) == 10


def test_pinned_stays_pinned_when_updated_without_saying_so():
    known = {"rate": {"value": 0.1, "pinned": True}, "other": {"value": 1, "pinned": False}}
    parsed = parse_reply("A" + block(state_variables={"rate": 0.2, "other": 2, "new": 3}))
    result = node(parsed, known_variables=known)
    assert result.state_variables == {
        "rate": {"value": 0.2, "pinned": True},
        "other": {"value": 2, "pinned": False},
        "new": {"value": 3, "pinned": False},
    }


def test_null_removes_in_this_node_only():
    parsed = parse_reply("A" + block(state_variables={"temp": None},
                                      beliefs={"level1": {"old": None}}))
    result = node(parsed, known_variables={"temp": {"value": 1, "pinned": False}})
    assert result.state_variables == {"temp": {"value": None, "pinned": False}}
    assert result.beliefs["level1"]["old"]["value"] is None


def test_a_pinned_variable_needs_an_explicit_unpin_to_be_removed():
    known = {"rate": {"value": 0.1, "pinned": True}}
    careless = node(parse_reply("A" + block(state_variables={"rate": None})), known_variables=known)
    assert "rate" not in careless.state_variables  # kept: nothing written
    deliberate = node(
        parse_reply("A" + block(state_variables={"rate": {"value": None, "pinned": False}})),
        known_variables=known)
    assert deliberate.state_variables == {"rate": {"value": None, "pinned": False}}


# ---------------------------------------------------------------------------
# Storage round trip, robustness, speed
# ---------------------------------------------------------------------------

def test_nodes_go_through_the_store_and_replay_with_their_flags():
    first = node(parse_reply("A" + block(topic="t", summary="s",
                                         state_variables={"k": {"value": 1, "pinned": True}})))
    second = node(parse_reply("no block here"), turn_start=1, parent=first)
    with MemoryStore() as store:
        store.commit(nodes=[first, second])
        graph = store.replay("wf", "a")
        state = store.current_state("wf", "a")["state_variables"]
    assert graph[first.node_id].provisional is False
    assert graph[second.node_id].provisional is True
    assert graph[second.node_id].parent_node_ids == [first.node_id]
    assert state["k"]["value"] == 1 and state["k"]["pinned"] is True


def test_parse_never_raises_and_never_leaks_a_tag():
    rng = random.Random(7)
    pieces = [OPEN_TAG, CLOSE_TAG, "<motif_recall>", "</motif_recall>", "```", "```json",
              "{", "}", '"', ",", ":", "null", "[", "]", "\n", "text", '"topic"', "1e999",
              '{"state_variables": {"a": {"value": [1,2,3], "pinned": true}}}', "\u0000", "é"]
    for _ in range(3000):
        reply = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 25)))
        parsed = parse_reply(reply)
        assert OPEN_TAG not in parsed.text
        node(parsed)  # building a node from anything parsed must not raise either


def test_parse_never_raises_on_random_json_shapes():
    rng = random.Random(11)

    def value(depth=0):
        kinds = [None, True, False, 0, -1.5, "s", "x" * 500, float("1e308"), [], {}]
        if depth < 3:
            kinds += [[value(depth + 1) for _ in range(rng.randint(0, 3))],
                      {rng.choice(["topic", "intent", "summary", "beliefs", "level1", "level2",
                                   "state_variables", "value", "pinned", "confidence",
                                   "".join(rng.choices(string.ascii_letters, k=3))]):
                       value(depth + 1) for _ in range(rng.randint(0, 4))}]
        return rng.choice(kinds)

    for _ in range(3000):
        parsed = parse_reply("A" + OPEN_TAG + json.dumps(value()) + CLOSE_TAG)
        node(parsed)


def test_a_large_reply_parses_quickly(slowdown):
    reply = ("word " * 40000) + block(topic="t", summary="s")
    start = time.perf_counter()
    for _ in range(20):
        parse_reply(reply)
    assert (time.perf_counter() - start) / 20 < 0.05 * slowdown

    plain = "word " * 40000
    start = time.perf_counter()
    for _ in range(200):
        parse_reply(plain)
    assert (time.perf_counter() - start) / 200 < 0.001 * slowdown  # the common case does no work
