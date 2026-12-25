"""Adaptive per-provider limits (M7-5b, FR-RES-03 P1): a 429 cuts the limit, Retry-After holds new
permits, successes give them back, and nothing changes for an endpoint that is not adaptive."""
from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from motif_ai.core import permits
from motif_ai.core.llm import LLM, Message
from motif_ai.core.permits import (configure_provider_limits, provider_feedback, provider_permit,
                                   provider_state)
from motif_ai.runtime.config import ConfigError, load_config

EP = "http://adaptive.test"
MESSAGES = [Message(role="user", content="hi")]


@pytest.fixture(autouse=True)
def _reset():
    configure_provider_limits(None)
    yield
    configure_provider_limits(None)


def use(ceiling=8, adaptive=True):
    configure_provider_limits({EP: ceiling}, [EP] if adaptive else None)
    with provider_permit(EP):                    # makes the gate
        pass


def limit():
    return provider_state()[EP]["limit"]


def test_a_429_halves_the_limit_down_to_one_but_not_below(monkeypatch):
    use(8)
    monkeypatch.setattr(permits, "COOLDOWN_S", 0.0)
    seen = []
    for _ in range(5):
        provider_feedback(EP, 429)
        seen.append(limit())
    assert seen == [4, 2, 1, 1, 1]


def test_a_burst_of_429s_cuts_once():
    use(8)
    for _ in range(6):
        provider_feedback(EP, 429)
    assert limit() == 4


def test_successes_give_permits_back_one_at_a_time_up_to_the_ceiling(monkeypatch):
    use(4)
    provider_feedback(EP, 429)
    assert limit() == 2
    for _ in range(permits.RECOVER_AFTER - 1):
        provider_feedback(EP, 200)
    assert limit() == 2
    provider_feedback(EP, 200)
    assert limit() == 3
    for _ in range(permits.RECOVER_AFTER * 3):
        provider_feedback(EP, 200)
    assert limit() == 4                          # never above the ceiling


def test_a_429_resets_the_run_of_successes(monkeypatch):
    use(4)
    monkeypatch.setattr(permits, "COOLDOWN_S", 0.0)
    provider_feedback(EP, 429)
    for _ in range(permits.RECOVER_AFTER - 1):
        provider_feedback(EP, 200)
    provider_feedback(EP, 429)
    provider_feedback(EP, 200)
    assert limit() == 1


def test_retry_after_holds_new_permits_but_not_the_ones_held():
    use(4)
    inside = provider_permit(EP)
    inside.__enter__()
    provider_feedback(EP, 429, "0.4")
    started = time.monotonic()
    with provider_permit(EP):
        waited = time.monotonic() - started
    inside.__exit__(None, None, None)
    assert 0.3 <= waited < 3


def test_the_limit_is_enforced_after_a_cut():
    use(4)
    provider_feedback(EP, 429)                   # 4 -> 2
    now = peak = 0
    lock = threading.Lock()

    def work():
        nonlocal now, peak
        with provider_permit(EP):
            with lock:
                now += 1
                peak = max(peak, now)
            time.sleep(0.05)
            with lock:
                now -= 1
    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert peak == 2


def test_a_waiting_call_is_woken_when_the_limit_returns():
    use(2)
    provider_feedback(EP, 429)                   # limit 1
    a = provider_permit(EP)
    a.__enter__()
    got = []
    t = threading.Thread(target=lambda: (provider_permit(EP).__enter__(), got.append(1)))
    t.start()
    time.sleep(0.1)
    assert not got
    a.__exit__(None, None, None)
    t.join(2)
    assert got == [1]


def test_a_fixed_endpoint_ignores_feedback_and_keeps_its_semaphore():
    use(3, adaptive=False)
    for _ in range(5):
        provider_feedback(EP, 429, "5")
    assert provider_state() == {}
    assert permits.provider_limits() == {EP: 3}
    started = time.monotonic()
    with provider_permit(EP):
        pass
    assert time.monotonic() - started < 0.5      # no hold


def test_an_http_date_retry_after_still_cuts_without_a_hold():
    use(4)
    provider_feedback(EP, 429, "Wed, 21 Oct 2026 07:28:00 GMT")
    assert limit() == 2


def test_changes_are_logged(caplog):
    use(4)
    with caplog.at_level(logging.WARNING, logger="motif_ai.core.permits"):
        provider_feedback(EP, 429, "2")
    assert any("4 -> 2" in r.getMessage() and "Retry-After 2s" in r.getMessage()
               for r in caplog.records)


def test_adaptive_needs_a_ceiling():
    with pytest.raises(ValueError, match="ceiling"):
        configure_provider_limits({}, [EP])


# -- the real HTTP path ------------------------------------------------------------------------

@pytest.fixture
def server():
    state = {"answers": [], "now": 0, "peak": 0, "lock": threading.Lock()}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            with state["lock"]:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
                answer = state["answers"].pop(0) if state["answers"] else 200
            time.sleep(0.05)
            body = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                               "usage": {}}).encode() if answer == 200 else b'{"error": {"message": "slow down"}}'
            self.send_response(answer)
            if answer == 429:
                self.send_header("Retry-After", "0")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            with state["lock"]:
                state["now"] -= 1

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{srv.server_port}"
    yield state
    srv.shutdown()


def test_a_real_429_cuts_the_limit_and_the_request_still_succeeds_on_retry(server):
    url = server["url"]
    configure_provider_limits({url: 4}, [url])
    server["answers"] = [429]
    llm = LLM(endpoint=url, model="m", max_retries=2, retry_base_delay=0.01)
    assert llm.chat(MESSAGES).content == "ok"
    assert provider_state()[url] == {"limit": 2, "ceiling": 4}


def test_concurrent_calls_stay_under_the_cut_limit(server):
    url = server["url"]
    configure_provider_limits({url: 6}, [url])
    server["answers"] = [429]
    llm = LLM(endpoint=url, model="m", max_retries=3, retry_base_delay=0.01)
    threads = [threading.Thread(target=lambda: llm.chat(MESSAGES)) for _ in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert provider_state()[url]["limit"] < 6      # cut to 3, then at most 1 given back per 10 successes
    assert server["peak"] <= 6


# -- configuration -----------------------------------------------------------------------------

def _cfg(tmp_path, text):
    (tmp_path / "motif-ai.toml").write_text(text)
    return load_config(str(tmp_path), env={})[0]


def test_config_names_adaptive_endpoints_and_requires_a_ceiling(tmp_path):
    cfg = _cfg(tmp_path, '[runtime]\nadaptive_providers = ["http://m:1"]\n'
                         '[runtime.providers."http://m:1"]\nmax_concurrency = 5\n')
    assert cfg.adaptive_providers == ("http://m:1",)
    assert cfg.to_dict()["runtime"]["adaptive_providers"] == ["http://m:1"]
    with pytest.raises(ConfigError, match="ceiling"):
        _cfg(tmp_path, '[runtime]\nadaptive_providers = ["http://m:1"]\n')
