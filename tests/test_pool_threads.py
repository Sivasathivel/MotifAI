"""BUG-2: LLMPool counters and the round-robin cursor are exact under concurrent calls."""
from __future__ import annotations

import sys
import threading
import time
from collections import Counter

import pytest

from motif_ai.core.llm import CustomLLM, Message
from motif_ai.core.pool import LLMCandidate, LLMPool, _CandidateStats

THREADS = 64
CALLS = 25


@pytest.fixture(autouse=True)
def _switch_often():
    """Make the interpreter switch threads every microsecond, so that an unguarded
    read-modify-write is lost within a few thousand calls instead of almost never."""
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(before)


def _run_threads(target, count=THREADS):
    barrier = threading.Barrier(count)
    errors = []

    def body():
        barrier.wait()
        try:
            target()
        except Exception as exc:                        # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=body) for _ in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors, errors


def _ok(reply):
    return CustomLLM(lambda p, context=None, **kw: reply)


def _bad(p, context=None, **kw):
    raise RuntimeError("down")


MESSAGES = [Message(role="user", content="hi")]


def test_counts_are_exact_under_64_threads():
    pool = LLMPool([LLMCandidate(llm=_ok("a"), name="a")])
    _run_threads(lambda: [pool.chat(MESSAGES) for _ in range(CALLS)])
    only = pool.stats[0]
    assert only["calls"] == only["successes"] == THREADS * CALLS and only["failures"] == 0


def test_fallback_counts_are_exact_under_64_threads():
    pool = LLMPool([LLMCandidate(llm=CustomLLM(_bad), name="bad", priority=0),
                    LLMCandidate(llm=_ok("b"), name="good", priority=1)], policy="priority")
    _run_threads(lambda: [pool.chat(MESSAGES) for _ in range(CALLS)])
    bad, good = pool.stats
    total = THREADS * CALLS
    assert (bad["calls"], bad["failures"], bad["successes"]) == (total, total, 0)
    assert (good["calls"], good["successes"], good["failures"]) == (total, total, 0)


def test_round_robin_spreads_calls_evenly_under_64_threads():
    names = ["a", "b", "c", "d"]
    pool = LLMPool([LLMCandidate(llm=_ok(n), name=n) for n in names], policy="round_robin")
    picked = Counter()
    guard = threading.Lock()

    def work():
        for _ in range(CALLS):
            first = pool._ordered_candidates()[0].name
            with guard:
                picked[first] += 1
    _run_threads(work)
    assert set(picked.values()) == {THREADS * CALLS // len(names)}


def test_stats_snapshot_and_reset_are_safe_while_calls_run():
    pool = LLMPool([LLMCandidate(llm=_ok("a"), name="a")])
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            row = pool.stats[0]
            assert row["successes"] <= row["calls"]
            pool.reset_stats()

    side = threading.Thread(target=reader)
    side.start()
    try:
        _run_threads(lambda: [pool.chat(MESSAGES) for _ in range(CALLS)], count=16)
    finally:
        stop.set()
        side.join(10)
    pool.reset_stats()
    assert pool.stats[0]["calls"] == 0


# The tests above rely on the interpreter switching threads at the wrong moment.  These two open
# a window on purpose (a pause between the read and the write), so an unguarded update is lost
# every time: they fail without the lock.

class _SlowStats(_CandidateStats):
    def start(self):
        seen = self.calls
        time.sleep(0.0005)
        self.calls = seen + 1

    def succeed(self, latency_s):
        seen = self.successes
        time.sleep(0.0005)
        self.successes = seen + 1


def test_counter_updates_are_not_lost_when_threads_interleave():
    pool = LLMPool([LLMCandidate(llm=_ok("a"), name="a")])
    pool._stats["a"] = _SlowStats(name="a")
    _run_threads(lambda: [pool.chat(MESSAGES) for _ in range(3)], count=16)
    row = pool.stats[0]
    assert row["calls"] == row["successes"] == 16 * 3


def test_round_robin_cursor_is_not_shared_when_threads_interleave():
    class Pool(LLMPool):
        _cursor = 0

        @property
        def _rr_index(self):
            seen = self._cursor
            time.sleep(0.0005)
            return seen

        @_rr_index.setter
        def _rr_index(self, value):
            self._cursor = value

    pool = Pool([LLMCandidate(llm=_ok(n), name=n) for n in "abcd"], policy="round_robin")
    firsts = []
    guard = threading.Lock()

    def work():
        name = pool._ordered_candidates()[0].name
        with guard:
            firsts.append(name)
    _run_threads(work, count=16)
    assert Counter(firsts) == Counter({n: 4 for n in "abcd"})
