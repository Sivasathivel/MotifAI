"""FR-RES-03 / FR-SCH-09: per-provider concurrency limits (core/permits.py)."""
from __future__ import annotations

import threading
import time

import pytest

from motif_ai.core import permits
from motif_ai.core.llm import LLM, CustomLLM, Message
from motif_ai.core.permits import configure_provider_limits, provider_limits, provider_permit
from motif_ai.core.pool import LLMCandidate, LLMPool

A, B = "http://provider-a.test", "http://provider-b.test"
MESSAGES = [Message(role="user", content="hi")]


@pytest.fixture(autouse=True)
def _reset():
    configure_provider_limits(None)
    yield
    configure_provider_limits(None)


class Probe:
    """Counts how many calls are inside a section at once."""
    def __init__(self, hold=0.05):
        self.hold, self.now, self.peak, self.lock = hold, 0, 0, threading.Lock()

    def __call__(self, *a, **kw):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)
        time.sleep(self.hold)
        with self.lock:
            self.now -= 1
        return "ok"


def _llm(endpoint, probe):
    llm = LLM(endpoint=endpoint, model="m")
    llm._send = probe                       # the request itself, under the permit
    return llm


def _threads(fn, count):
    ts = [threading.Thread(target=fn) for _ in range(count)]
    [t.start() for t in ts]
    [t.join(20) for t in ts]


def test_no_limit_means_no_waiting():
    probe = Probe()
    llm = _llm(A, probe)
    _threads(lambda: llm._post([]), 12)
    assert probe.peak == 12


def test_a_limit_caps_concurrent_requests_to_one_endpoint():
    configure_provider_limits({A: 3})
    probe = Probe()
    llm = _llm(A, probe)
    _threads(lambda: llm._post([]), 12)
    assert probe.peak == 3


def test_limits_are_per_endpoint_and_trailing_slash_is_ignored():
    configure_provider_limits({A + "/": 2})
    pa, pb = Probe(), Probe()
    a, b = _llm(A, pa), _llm(B, pb)
    _threads(lambda: a._post([]), 8)
    _threads(lambda: b._post([]), 8)
    assert pa.peak == 2 and pb.peak == 8


def test_a_failing_request_releases_its_permit():
    configure_provider_limits({A: 1})
    llm = LLM(endpoint=A, model="m")

    def boom(*a, **kw):
        raise RuntimeError("down")
    llm._send = boom
    for _ in range(5):                      # would hang on the second call if a permit leaked
        with pytest.raises(RuntimeError):
            llm._post([])
    llm._send = lambda *a, **kw: "ok"
    assert llm._post([]) == "ok"


def test_a_stream_holds_its_permit_until_closed():
    configure_provider_limits({A: 1})
    llm = LLM(endpoint=A, model="m")
    llm._stream_send = lambda messages, **kw: iter(["a", "b", "c"])
    first = llm._stream_messages([])
    assert next(first) == "a"
    got = []
    other = threading.Thread(target=lambda: got.extend(llm._stream_messages([])))
    other.start()
    time.sleep(0.2)
    assert other.is_alive()                 # waiting: the first stream still holds the permit
    first.close()
    other.join(5)
    assert got == ["a", "b", "c"]


def test_a_fallback_switches_permits_with_the_provider():
    """The failing candidate's permit is released and the next provider's is taken (T-SCH-09)."""
    configure_provider_limits({A: 1, B: 1})
    bad, good = LLM(endpoint=A, model="m"), LLM(endpoint=B, model="m")

    def fail(*a, **kw):
        raise RuntimeError("down")
    bad._send = fail
    good._send = lambda *a, **kw: "from-b"
    pool = LLMPool([LLMCandidate(llm=bad, name="a", priority=0),
                    LLMCandidate(llm=good, name="b", priority=1)], policy="priority")
    results = []

    def call():
        results.append(pool.chat(MESSAGES))
    _threads(call, 16)
    assert len(results) == 16 and all(r.content == "from-b" for r in results)
    # nothing is left held: a limit of 1 can still be taken on both endpoints
    for endpoint in (A, B):
        with provider_permit(endpoint):
            pass
    assert [row["failures"] for row in pool.stats] == [16, 0]


def test_a_model_without_an_endpoint_is_never_limited():
    configure_provider_limits({A: 1})
    probe = Probe()
    llm = CustomLLM(lambda p, context=None, **kw: probe())
    _threads(lambda: llm.chat(MESSAGES), 8)
    assert probe.peak == 8


def test_bad_limits_are_refused_and_none_clears():
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            configure_provider_limits({A: bad})
    configure_provider_limits({A: 2})
    assert provider_limits() == {A: 2}
    configure_provider_limits(None)
    assert provider_limits() == {}
