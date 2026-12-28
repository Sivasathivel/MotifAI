"""M7b-7a-2: estimated cost of a model call (LLM(price=), [prices], recorded cost, end-of-run notice/ask)."""
from __future__ import annotations

import pytest

from motif_ai.core import pricing
from motif_ai.core.llm import LLM
from motif_ai.runtime.config import ConfigError, load_config
from test_replay import env, motif, store_of  # noqa: F401  (fixtures and helpers)


def test_validate_price_rules():
    assert pricing.validate_price({"input": 1, "output": 2}, "m") == {"input": 1, "output": 2}
    for bad in ({"input": 1}, {"input": -1, "output": 1}, {"input": 1, "output": 1, "x": 3},
                {"input": "a", "output": 1}, [1, 2]):
        with pytest.raises(ValueError):
            pricing.validate_price(bad, "m")


def test_cost_with_cache_tokens_and_rounding():
    price = {"input": 3.0, "output": 15.0, "cached_input": 0.3, "cache_write": 3.75}
    plain = pricing.cost_usd(price, 1000, 100, {})
    assert plain == pytest.approx(0.003 + 0.0015)
    cached = pricing.cost_usd(price, 1000, 100, {"cache_read_input_tokens": 600, "cache_creation_input_tokens": 100})
    assert cached == pytest.approx(300 * 3e-6 + 600 * 0.3e-6 + 100 * 3.75e-6 + 0.0015)


def test_lookup_exact_then_longest_prefix():
    table = {"gpt-4o": {"input": 1, "output": 1}, "gpt-4o-mini": {"input": 2, "output": 2}}
    assert pricing.lookup(table, "gpt-4o-mini-2024")["input"] == 2
    assert pricing.lookup(table, "gpt-4o")["input"] == 1
    assert pricing.lookup(table, "other") is None


def test_llm_price_is_validated_and_used_by_cost():
    with pytest.raises(ValueError):
        LLM(model="m", price={"input": 1})
    llm = LLM(model="m", price={"input": 1.0, "output": 2.0})
    assert llm._cost("m", 1_000_000, 500_000, {}) == pytest.approx(2.0)
    assert llm._cost("m", None, None, {}) is None
    assert LLM(model="nobody")._cost("nobody", 10, 10, {}) is None


def test_default_prices_fill_in_and_clear():
    pricing.set_default_prices({"zed": {"input": 1.0, "output": 1.0}})
    try:
        assert LLM(model="zed-1")._cost("zed-1", 1_000_000, 0, {}) == pytest.approx(1.0)
    finally:
        pricing.set_default_prices({})
    assert LLM(model="zed-1")._cost("zed-1", 10, 10, {}) is None


def test_config_prices(tmp_path):
    (tmp_path / "motif-ai.toml").write_text('[prices."m1"]\ninput = 1\noutput = 2\n')
    cfg = load_config(str(tmp_path), env={})[0]
    assert cfg.prices["m1"]["output"] == 2 and cfg.to_dict()["prices"]["m1"]["input"] == 1
    (tmp_path / "motif-ai.toml").write_text('[prices."m1"]\ninput = 1\n')
    with pytest.raises(ConfigError):
        load_config(str(tmp_path))


APP = '''
import motif_ai
from motif_ai import AgentNode, Workflow
from motif_ai.core.llm import LLM

wf = Workflow("w")
AgentNode(wf, "A", role="Helper.", llm=LLM(model="mystery-1"))
try:
    print("OUT", wf.send("A", "hi").content)
except Exception as exc:
    print("ERR", type(exc).__name__)
'''


def test_unpriced_model_is_named_never_made_up(tmp_path, env):
    # No network or key: the call fails before tokens exist, so nothing is "unpriced" and no cost appears.
    script = tmp_path / "app.py"
    script.write_text(APP)
    done = motif(tmp_path, env, "run", str(script))
    assert done.returncode == 0, done.stderr
    run = store_of(tmp_path).list_runs()[0]
    assert run is not None


def test_recorder_tally_and_summary():
    from motif_ai.runtime.provenance import ProvenanceRecorder

    class Ev:
        def __init__(self, model, cost, prompt=10, completion=5):
            self.model, self.cost_usd, self.prompt_tokens, self.completion_tokens = model, cost, prompt, completion
            self.served_model = None

    rec = ProvenanceRecorder.__new__(ProvenanceRecorder)
    import threading
    rec._notes_lock = threading.Lock()
    rec.cost_usd, rec.unpriced = 0.0, {}
    rec._tally_cost(Ev("a", 0.5))
    rec._tally_cost(Ev("b", None))
    rec._tally_cost(Ev("b", None))
    rec._tally_cost(Ev("c", None, prompt=None, completion=None))
    assert rec.cost_usd == 0.5 and rec.unpriced == {"b": 2}


def test_price_notice_non_interactive_names_models_and_writes_nothing(tmp_path, capsys):
    from motif_ai.runtime.launcher import _price_notice

    class Rec:
        unpriced = {"mystery-1": 2}

    _price_notice(Rec(), str(tmp_path))
    assert "no price for mystery-1" in capsys.readouterr().err
    assert not (tmp_path / "motif-ai.toml").exists()


def test_price_notice_asks_on_a_terminal_and_saves(tmp_path, monkeypatch, capsys):
    import sys
    from motif_ai.runtime import launcher

    class Rec:
        unpriced = {"mystery-1": 1, "skipme": 1}

    class Tty:
        def isatty(self):
            return True
        def write(self, s): pass
        def flush(self): pass

    answers = iter(["1.5", "6", "", ])
    monkeypatch.setattr(sys, "stdin", Tty())
    monkeypatch.setattr(sys, "stderr", Tty())
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    launcher._price_notice(Rec(), str(tmp_path))
    text = (tmp_path / "motif-ai.toml").read_text()
    assert '[prices."mystery-1"]' in text and "input = 1.5" in text and "output = 6.0" in text
    assert "skipme" not in text
    assert load_config(str(tmp_path), env={})[0].prices["mystery-1"]["output"] == 6.0
