"""Tests for motif_ai.core.streaming: the splitter and the background reader."""

import json
import random
import threading
import time

import pytest

from motif_ai.core.state_protocol import parse_reply
from motif_ai.core.streaming import RECALL_CLOSE, RECALL_OPEN, STATE_OPEN, StreamedReply, StreamSplitter

STATE_CLOSE = "</motif_state>"


def split(reply, sizes, detect_recall=True):
    """Run a reply through the splitter in chunks of the given sizes (cycled)."""
    splitter, out, i, k = StreamSplitter(detect_recall), [], 0, 0
    while i < len(reply):
        size = sizes[k % len(sizes)]
        out.append(splitter.feed(reply[i:i + size]))
        i, k = i + size, k + 1
    out.append(splitter.finish())
    return splitter, "".join(out)


def block(**fields):
    return f"{STATE_OPEN}{json.dumps(fields)}{STATE_CLOSE}"


# ---------------------------------------------------------------------------
# The splitter agrees with parse_reply, however the reply is chunked
# ---------------------------------------------------------------------------

WORDS = ["The", "tariff", "is", "10%", "now.", "Next,", "we", "discuss", "dairy", "quotas", "and", "wages."]
# Unbalanced code fences in an answer are left out: whether a fence around the state block
# is a wrapper is decided before its closing fence arrives, by whether the fences so far balance.
TRICKY = ["<", "<m", "<mot", "<motif", "<motif_", "<motif_sta", "`", "</", "</motif",
          "<motif_state", "x < y", "a > b", "\n\n", "  ", "<b>bold</b>", "`inline`"]


def random_reply(rng):
    parts = []
    for _ in range(rng.randint(0, 14)):
        parts.append(rng.choice(TRICKY) if rng.random() < 0.25 else rng.choice(WORDS))
        parts.append(rng.choice([" ", " ", "\n"]))
    text = "".join(parts)
    if rng.random() < 0.15:  # a real code block in the answer
        text += "\n```python\nx = 1\n```\n"
    if rng.random() < 0.1:
        text += RECALL_OPEN + "something" + RECALL_CLOSE + " more"
    reply = text
    if rng.random() < 0.8:
        wrapper = rng.choice(["", "", "```\n", "```json\n", "\n```\n"])
        end = rng.choice(["", "", "\n```", "  \n"]) if wrapper else rng.choice(["", "\n", "  "])
        if wrapper and not end.strip().startswith("```"):
            end = "\n```"
        reply += wrapper + block(topic="t", summary=rng.choice(["s", "x" * 30])) + (end if wrapper else end)
    if rng.random() < 0.08:
        reply += STATE_OPEN + '{"topic": "cut off'   # an unterminated block
    return reply


def test_splitter_matches_parse_reply_for_any_chunking():
    rng = random.Random(2024)
    for _ in range(4000):
        reply = random_reply(rng)
        sizes = [rng.randint(1, 12) for _ in range(rng.randint(1, 4))]
        _, streamed = split(reply, sizes, detect_recall=False)
        assert streamed.strip() == parse_reply(reply).text.strip(), (reply, sizes)


def test_chunking_never_changes_the_result():
    rng = random.Random(5)
    for _ in range(500):
        reply = random_reply(rng)
        whole = split(reply, [len(reply) or 1], detect_recall=False)[1]
        for sizes in ([1], [2], [3, 1], [7]):
            assert split(reply, sizes, detect_recall=False)[1] == whole


def test_splitter_never_shows_a_tag():
    rng = random.Random(9)
    for _ in range(2000):
        reply = random_reply(rng)
        _, streamed = split(reply, [rng.randint(1, 5)])
        assert STATE_OPEN not in streamed and RECALL_OPEN not in streamed


def test_text_comes_out_while_the_reply_is_still_arriving():
    splitter = StreamSplitter()
    assert splitter.feed("Hello ") == "Hello "
    assert splitter.feed("world. ") == "world. "
    assert not splitter.visible_complete
    assert splitter.feed("<motif_st") == ""          # might be a tag
    assert splitter.feed('ate>{"topic": "t"}') == ""
    assert splitter.visible_complete and splitter.state_started
    assert splitter.state_text == '{"topic": "t"}'


def test_a_false_alarm_is_released():
    splitter = StreamSplitter()
    assert splitter.feed("a <mot") == "a "
    assert splitter.feed("orcycle> is fast") == "<motorcycle> is fast"


def test_text_after_the_block_is_not_shown():
    # Different from parse_reply, by design: the reply is handed over when the block starts.
    reply = "Answer." + block(topic="t") + " And one more thing."
    _, streamed = split(reply, [4])
    assert streamed.strip() == "Answer."
    assert parse_reply(reply).text == "Answer. And one more thing."


def test_a_real_code_block_before_the_state_block_is_kept():
    reply = "Run:\n```sh\nls\n```\n" + block(topic="t")
    assert split(reply, [1])[1].strip() == "Run:\n```sh\nls\n```"


def test_a_fence_wrapped_around_the_block_is_dropped():
    reply = "Answer\n```json\n" + block(topic="t") + "\n```"
    assert split(reply, [1])[1].strip() == "Answer"


# ---------------------------------------------------------------------------
# Recall requests
# ---------------------------------------------------------------------------

def test_recall_request_at_the_start():
    for sizes in ([1], [3], [200]):
        splitter, visible = split(f"{RECALL_OPEN}steel duty rate{RECALL_CLOSE}", sizes)
        assert splitter.recall_query == "steel duty rate" and visible.strip() == ""
        assert splitter.visible_complete


def test_leading_whitespace_before_a_recall_request_is_fine():
    splitter, visible = split(f"\n  {RECALL_OPEN}q{RECALL_CLOSE}", [1])
    assert splitter.recall_query == "q" and visible.strip() == ""


def test_recall_is_not_a_request_when_it_is_off_or_not_at_the_start():
    splitter, visible = split(f"{RECALL_OPEN}q{RECALL_CLOSE}Answer.", [2], detect_recall=False)
    assert splitter.recall_query is None and visible == "Answer."
    splitter, visible = split(f"Answer {RECALL_OPEN}q{RECALL_CLOSE}more", [2])
    assert splitter.recall_query is None and visible == "Answer more"


def test_only_a_few_characters_are_held_to_find_out_about_a_recall_request():
    splitter = StreamSplitter()
    assert splitter.feed("Plain answer") == "Plain answer"


def test_an_overlong_recall_tag_does_not_grow_without_limit():
    splitter = StreamSplitter()
    splitter.feed(RECALL_OPEN)
    for _ in range(100):
        splitter.feed("x" * 1000)
    assert len(splitter._recall_buffer) <= 2100
    splitter.feed(RECALL_CLOSE)
    assert len(splitter.recall_query) <= 2000


# ---------------------------------------------------------------------------
# StreamedReply: the background reader
# ---------------------------------------------------------------------------

def gated(chunks, gate=None, after=0, closed=None):
    """A chunk source that waits for ``gate`` before yielding chunk number ``after``."""
    try:
        for i, chunk in enumerate(chunks):
            if gate is not None and i == after:
                assert gate.wait(5)
            yield chunk
    finally:
        if closed is not None:
            closed.set()


def test_the_visible_reply_is_ready_before_the_block_has_arrived():
    gate, done = threading.Event(), []
    chunks = ["Hello ", "there.", "<motif_state>", '{"topic": ', '"t"}', "</motif_state>"]
    reply = StreamedReply(gated(chunks, gate, after=3), on_complete=lambda r: done.append(r.raw))
    visible = reply.visible.result(timeout=5)
    assert visible.text == "Hello there." and visible.recall_query is None
    assert not reply.finished.is_set() and done == []        # the block is still on its way
    gate.set()
    assert reply.wait(5)
    assert done == ["".join(chunks)]
    assert reply.state_text == '{"topic": "t"}</motif_state>'
    assert reply.visible_at < reply.finished_at or reply.visible_at <= reply.finished_at


def test_a_reply_without_a_block_resolves_at_the_end():
    reply = StreamedReply(iter(["Just ", "text."]))
    assert reply.visible.result(timeout=5).text == "Just text."
    assert reply.wait(5) and reply.error is None


def test_text_is_passed_on_as_it_is_released():
    seen = []
    reply = StreamedReply(iter(["One ", "two ", "<motif_state>{}</motif_state>"]), on_text=seen.append)
    reply.wait(5)
    assert "".join(seen) == "One two "


def test_a_recall_request_stops_the_reading():
    closed = threading.Event()
    chunks = [f"{RECALL_OPEN}old ", f"fact{RECALL_CLOSE}", "this would be the answer"]
    reply = StreamedReply(gated(chunks, closed=closed))
    visible = reply.visible.result(timeout=5)
    assert visible.recall_query == "old fact" and visible.text == ""
    assert reply.wait(5) and closed.is_set()
    assert "answer" not in reply.raw


def test_a_recall_request_is_ignored_when_detection_is_off():
    reply = StreamedReply(iter([f"{RECALL_OPEN}q{RECALL_CLOSE}Answer."]), detect_recall=False)
    visible = reply.visible.result(timeout=5)
    assert visible.recall_query is None and visible.text == "Answer."


def test_an_error_before_any_text_is_raised_to_the_caller():
    def failing():
        raise ConnectionError("down")
        yield "x"  # pragma: no cover
    reply = StreamedReply(failing())
    with pytest.raises(ConnectionError):
        reply.visible.result(timeout=5)
    assert reply.wait(5) and isinstance(reply.error, ConnectionError)


def test_an_error_after_the_text_does_not_lose_the_text():
    def failing():
        yield "Some answer. "
        yield "<motif_state>{"
        raise ConnectionError("dropped")
    completed = []
    reply = StreamedReply(failing(), on_complete=completed.append)
    assert reply.visible.result(timeout=5).text == "Some answer. "
    assert reply.wait(5)
    assert isinstance(reply.error, ConnectionError) and completed == [reply]
    assert reply.raw == "Some answer. <motif_state>{"


def test_stop_ends_the_reading():
    gate = threading.Event()

    def slow():
        yield "A"
        gate.wait(5)
        yield "B"
        yield "C"
    reply = StreamedReply(slow())
    time.sleep(0.05)
    reply.stop.set()
    gate.set()
    assert reply.wait(5)
    assert "C" not in reply.raw


def test_a_failing_callback_does_not_stop_the_reading():
    def boom(text):
        raise RuntimeError("consumer bug")
    reply = StreamedReply(iter(["a", "b", "<motif_state>{}</motif_state>"]), on_text=boom)
    assert reply.wait(5) and reply.error is None
    assert reply.visible.result().text == "ab"
