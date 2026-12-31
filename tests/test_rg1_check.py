"""The release-gate helper (scripts/rg1_check.py): what it says, that it never shows a key, and its exit codes."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys


SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "rg1_check.py")
SECRET = "sk-test-SECRET-VALUE-0123456789"


def run(*args, **env):
    clean = {k: v for k, v in os.environ.items() if not k.endswith(("_API_KEY", "_CREDENTIALS")) and k != "AWS_BEARER_TOKEN_BEDROCK"}
    return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True, env={**clean, **env},
                          stdin=subprocess.DEVNULL)


def test_without_keys_the_gate_is_open_and_names_what_is_missing():
    done = run()
    assert done.returncode == 1
    for needle in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "AZURE_OPENAI_API_KEY",
                   "AWS_BEARER_TOKEN_BEDROCK", "gate open", "record anthropic", "RG-1"):
        assert needle in done.stdout, needle


def test_a_key_is_seen_as_set_and_its_value_is_never_printed():
    done = run("--provider", "openai", OPENAI_API_KEY=SECRET)
    assert SECRET not in done.stdout and SECRET not in done.stderr
    assert "READY" in done.stdout and "MISSING" not in done.stdout
    data = json.loads(run("--provider", "openai", "--json", OPENAI_API_KEY=SECRET).stdout)
    assert SECRET not in json.dumps(data) and data["providers"][0]["ready"] is True


def test_an_empty_key_is_not_a_key():
    assert "MISSING OPENAI_API_KEY" in run("--provider", "openai", OPENAI_API_KEY="").stdout


def test_a_provider_with_documented_fixtures_keeps_the_gate_open_even_with_a_key():
    data = json.loads(run("--provider", "anthropic", "--json", ANTHROPIC_API_KEY=SECRET).stdout)
    row = data["providers"][0]
    assert row["ready"] and row["fixtures"]["documented"] > 0 and row["gate_closed"] and data["open"]
    assert run("--provider", "anthropic", ANTHROPIC_API_KEY=SECRET).returncode == 1


def test_a_bad_provider_is_a_usage_error():
    assert run("--provider", "nope").returncode == 2


def test_the_gate_closes_when_everything_is_ready_and_recorded(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("rg1_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    status = tmp_path / "STATUS.json"
    status.write_text(json.dumps({"openai_text.json": "recorded", "openai_stream.sse": {"status": "recorded"}}))
    monkeypatch.setattr(mod, "STATUS", str(status))
    closed = mod.report(["openai"], {"OPENAI_API_KEY": SECRET})
    assert closed["open"] is False and closed["providers"][0]["fixtures"] == {"documented": 0, "recorded": 2}
    status.write_text("not json")
    assert mod.fixtures() == {}                                                       # an unreadable file is not a crash


def test_the_runbook_names_every_provider_the_script_knows():
    text = open(os.path.join(os.path.dirname(SCRIPT), "..", "docs", "release-gate.md"), encoding="utf-8").read()
    spec = importlib.util.spec_from_file_location("rg1_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for spec_ in mod.PROVIDERS.values():
        for variable in spec_["needs"]:
            if variable != "GOOGLE_APPLICATION_CREDENTIALS":
                assert variable in text, variable
    assert "$1" in text and "never" in text.lower()
