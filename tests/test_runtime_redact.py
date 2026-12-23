"""Redaction (FR-OBS-02, T-OBS-02) and the Redaction Contract v1 (Agent OS override)."""
from __future__ import annotations

import json
import sys
import threading

import pytest

from motif_ai.runtime.config import ConfigError
from motif_ai.runtime.redact import (
    ENV_REDACTOR, FAILED, DefaultRedactor, Redactor, RedactorError, SafeRedactor,
    build_redactor, secret_environment,
)

CANARY = "canary-7f3a9c1e5b2d"
ENV = {"OPENAI_API_KEY": CANARY, "DB_PASSWORD": "hunter2hunter2", "MY_SECRET": "s3cr3t-value",
       "GITHUB_TOKEN": "ghp_abcdefghijkl", "PATH": "/usr/bin", "SHORT_KEY": "1", "EMPTY_TOKEN": ""}


def test_secret_named_variables_only_and_not_short_values():
    found = secret_environment(ENV)
    assert set(found.values()) == {"OPENAI_API_KEY", "DB_PASSWORD", "MY_SECRET", "GITHUB_TOKEN"}
    assert "1" not in found and "" not in found and "/usr/bin" not in found


def test_names_are_matched_case_insensitively_anywhere_in_the_name():
    found = secret_environment({"my_api_key_2": "abcdefgh", "Passwordless": "abcdefgh2",
                                "monkey": "abcdefgh3", "HOME": "/home/user1"})
    assert set(found.values()) == {"my_api_key_2", "Passwordless", "monkey"}


def test_a_value_is_replaced_by_its_variable_name():
    r = DefaultRedactor(ENV)
    assert r.redact_text(f"key={CANARY}!") == "key=[REDACTED:OPENAI_API_KEY]!"
    assert r.redact_text(f"{CANARY} {CANARY}") == "[REDACTED:OPENAI_API_KEY] [REDACTED:OPENAI_API_KEY]"
    assert r.redact_text("nothing here") == "nothing here" and r.redact_text("") == ""


def test_a_longer_secret_is_not_cut_by_a_shorter_one_inside_it():
    r = DefaultRedactor({"A_KEY": "abcdef", "B_KEY": "abcdefghij"})
    assert r.redact_text("abcdefghij") == "[REDACTED:B_KEY]"
    assert r.redact_text("abcdef") == "[REDACTED:A_KEY]"


def test_regex_metacharacters_in_a_secret_are_literal():
    r = DefaultRedactor({"X_TOKEN": "a.b*c+(d)[e]"})
    assert r.redact_text("is a.b*c+(d)[e] ok") == "is [REDACTED:X_TOKEN] ok"
    assert r.redact_text("is aXbbbc+(d)[e] ok") == "is aXbbbc+(d)[e] ok"


def test_well_known_shapes_are_hidden_by_default_and_can_be_switched_off():
    text = "Authorization: Bearer abcdefgh12345\nuse sk-abcdefghijklmnopqrstuv now\nx-api-key: zzz"
    out = DefaultRedactor({}).redact_text(text)
    assert "abcdefgh12345" not in out and "sk-abcdefghijklmnopqrstuv" not in out and "zzz" not in out
    assert "Authorization:" in out and "now" in out                        # the surroundings survive
    assert DefaultRedactor({}, builtin_patterns=False).redact_text(text) == text


def test_configured_patterns_apply_and_a_bad_one_is_skipped_not_fatal():
    r = DefaultRedactor({}, patterns=[r"acct-\d{4}", "("])
    assert r.redact_text("pay acct-1234 now") == "pay [REDACTED:pattern] now"


def test_structured_values_are_copied_and_redacted_everywhere():
    r = DefaultRedactor(ENV)
    original = {"a": [CANARY, ("x", {"k": f"v {CANARY}"})], "n": 3, "none": None,
                f"{CANARY}": "key too", "b": b"raw " + CANARY.encode()}
    before = json.dumps(original, default=repr)
    out = r.redact(original)
    assert CANARY not in json.dumps(out, default=repr)
    assert out["a"][1][0] == "x" and isinstance(out["a"][1], tuple) and out["n"] == 3
    assert json.dumps(original, default=repr) == before            # input untouched
    assert out is not original


def test_header_keys_are_masked_whole_whatever_they_hold():
    out = DefaultRedactor({}).redact({"headers": {"Authorization": "Basic dXNlcjpwdw==",
                                                  "X-API-Key": {"nested": 1}, "Accept": "json"}})
    assert out["headers"]["Authorization"] == "[REDACTED:header]"
    assert out["headers"]["X-API-Key"] == "[REDACTED:header]"
    assert out["headers"]["Accept"] == "json"


def test_a_cycle_and_extreme_depth_are_not_written_and_do_not_crash():
    r = DefaultRedactor(ENV)
    loop = {"a": CANARY}
    loop["self"] = loop
    out = r.redact(loop)
    assert out["a"] == "[REDACTED:OPENAI_API_KEY]" and out["self"] == FAILED
    deep: list = []
    node = deep
    for _ in range(200):
        node.append([])
        node = node[0]
    node.append(CANARY)
    assert CANARY not in json.dumps(r.redact(deep))


def test_idempotent():
    r = DefaultRedactor(ENV, patterns=["acct-\\d+"])
    once = r.redact_text(f"{CANARY} acct-99 Bearer abcdefgh12345")
    assert r.redact_text(once) == once


def test_concurrent_use():
    r = DefaultRedactor(ENV)
    bad = []

    def work():
        for _ in range(300):
            if CANARY in r.redact_text(f"x {CANARY} y") or r.redact({"k": [CANARY]})["k"][0] == CANARY:
                bad.append(1)
    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not bad


def test_safe_wrapper_fails_closed_and_counts():
    class Boom:
        def redact_text(self, text):
            raise RuntimeError("x")

        def redact(self, value):
            raise RuntimeError("y")

    class WrongType:
        def redact_text(self, text):
            return None

        def redact(self, value):
            return value

    safe = SafeRedactor(Boom(), "t")
    assert safe.redact_text(CANARY) == FAILED and safe.redact({"a": CANARY}) == FAILED
    assert safe.failures == 2
    assert SafeRedactor(WrongType()).redact_text("x") == FAILED


def test_argv_hides_secret_flag_values_and_secret_arguments():
    safe = build_redactor(env=ENV)
    out = safe.redact_argv(["app.py", "--api-key=abc", "--token", CANARY, "--name=bob", "--password=p"])
    assert out == ["app.py", "--api-key=[REDACTED:argument]", "--token",
                   "[REDACTED:OPENAI_API_KEY]", "--name=bob", "--password=[REDACTED:argument]"]


def test_default_matches_the_contract_protocol():
    assert isinstance(DefaultRedactor({}), Redactor) and isinstance(build_redactor(env={}), Redactor)


# -- Redaction Contract v1: Agent OS replaces the redactor ----------------------------------------
@pytest.fixture
def plugin(tmp_path, monkeypatch):
    (tmp_path / "aos_redact.py").write_text(
        "class Extend:\n"
        "    def __init__(self, default): self.default = default\n"
        "    def redact_text(self, t): return self.default.redact_text(t).replace('tenant-42', '[TENANT]')\n"
        "    def redact(self, v): return self.default.redact(v)\n"
        "def extend(default): return Extend(default)\n"
        "class Replace:\n"
        "    def redact_text(self, t): return 'X' * len(t)\n"
        "    def redact(self, v): return 'X'\n"
        "def replace(default): return Replace()\n"
        "def broken_factory(default): raise ValueError('no policy')\n"
        "def not_a_redactor(default): return object()\n"
        "not_callable = 5\n"
        "class Namespace:\n"
        "    @staticmethod\n"
        "    def make(default): return Replace()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("aos_redact", None)
    yield
    sys.modules.pop("aos_redact", None)


def test_agent_os_factory_can_extend_the_default(plugin):
    safe = build_redactor(env={**ENV, ENV_REDACTOR: "aos_redact:extend"})
    assert safe.source == "agentos:aos_redact:extend"
    assert safe.redact_text(f"{CANARY} tenant-42") == "[REDACTED:OPENAI_API_KEY] [TENANT]"


def test_agent_os_factory_can_replace_it_and_a_dotted_attribute_works(plugin):
    assert build_redactor(env={ENV_REDACTOR: "aos_redact:replace"}).redact_text("abc") == "XXX"
    assert build_redactor(env={ENV_REDACTOR: "aos_redact:Namespace.make"}).redact("v") == "X"


@pytest.mark.parametrize("spec", ["nonsense", ":x", "aos_redact:", "no_such_module_xyz:f",
                                  "aos_redact:missing", "aos_redact:not_callable",
                                  "aos_redact:broken_factory", "aos_redact:not_a_redactor"])
def test_a_bad_agent_os_redactor_is_an_error_naming_the_variable_never_a_fallback(plugin, spec):
    with pytest.raises(RedactorError) as exc:
        build_redactor(env={ENV_REDACTOR: spec})
    assert ENV_REDACTOR in str(exc.value) and isinstance(exc.value, ConfigError)


def test_an_empty_selector_means_the_default():
    assert build_redactor(env={ENV_REDACTOR: "  "}).source == "builtin"


def test_canary_never_survives_any_path():
    """T-OBS-02 in miniature: a canary in env-derived, header, bearer and nested forms."""
    safe = build_redactor(patterns=["acct-\\d+"], env=ENV)
    record = {"prompt": f"use {CANARY}", "tool": {"args": {"headers": {"Authorization": f"Bearer {CANARY}"}}},
              "log": [f"Authorization: {CANARY}", b"x" + CANARY.encode()], "n": 1}
    assert CANARY not in json.dumps(safe.redact(record), default=lambda b: b.decode())


# -- the pre-screen and the short-text memory change speed, never the answer (BM-06) ------------
def _reference(redactor, text):
    """The redaction as it was before the pre-screen and the memory: every pattern, every time."""
    if not text:
        return text
    if redactor._env_regex is not None:
        text = redactor._env_regex.sub(lambda m: marker_of(redactor._values[m.group(0)]), text)
    for _, regex, replace in redactor._builtin:
        text = regex.sub(replace, text)
    for regex in redactor._configured:
        text = regex.sub("[REDACTED:pattern]", text)
    return text


def marker_of(name):
    return f"[REDACTED:{name}]"


SAMPLES = [
    "", "plain words", "node 3f2a9c1d8b7e4a65 version 12", "api.openai.com", "gpt-4.1-mini",
    "Bearer abcdefgh12345678", "bearer abcdefgh12345678", "BEARER  abcdefgh12345678xyz",
    "token sk-abcdefghijklmnopqrstuvwxyz0123 end", "SK-abcdefghijklmnopqrstuvwxyz0123",
    "Authorization: Basic dXNlcjpwYXNz", "  authorization :secret\nnext line",
    "X-API-KEY: 12345\nother: fine", "x-api-key:abc", "my key is canary-5d2e8a7c91b4 ok",
    "canary-5d2e8a7c91b4", "sk-short", "bearer", "authorization", "Not a header: authorization",
    "line one\nAuthorization: a\nline three\nBearer abcdefgh12345678",
    "text " * 100 + "sk-abcdefghijklmnopqrstuvwxyz0123", "pattern-ZZ-77 and more",
]


@pytest.mark.parametrize("builtin", [True, False])
def test_screened_redaction_gives_the_reference_answer(builtin):
    redactor = DefaultRedactor(env={"OPENAI_API_KEY": "canary-5d2e8a7c91b4"},
                               patterns=[r"pattern-[A-Z]{2}-\d+"], builtin_patterns=builtin)
    for text in SAMPLES * 2:                            # twice: the second answer may be remembered
        assert redactor.redact_text(text) == _reference(redactor, text), text


def test_a_short_text_is_remembered_and_a_long_one_is_not_and_the_memory_is_bounded(monkeypatch):
    from motif_ai.runtime import redact as module
    redactor = DefaultRedactor(env={})
    redactor.redact_text("short text")
    redactor.redact_text("long " * 100)
    assert "short text" in redactor._done and len(redactor._done) == 1
    monkeypatch.setattr(module, "CACHE_ENTRIES", 5)
    for i in range(20):
        redactor.redact_text(f"id {i}")
    assert len(redactor._done) <= 5


def test_the_memory_is_safe_across_threads():
    import threading
    redactor = DefaultRedactor(env={"OPENAI_API_KEY": "canary-5d2e8a7c91b4"})
    failures = []

    def work():
        for i in range(2000):
            text = f"id {i % 50} canary-5d2e8a7c91b4"
            if "canary" in redactor.redact_text(text):
                failures.append(text)
    threads = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not failures
