"""Record real provider replies as contract fixtures (T-PRV-01).

    OPENAI_API_KEY=... python -m motif_ai.core.providers.record openai-responses [--model M] [--out DIR]

Sends a few fixed, tiny requests (a short reply, a tool call, a reply cut at 16 tokens, a stream, a
cut stream) and writes the raw reply bodies to ``tests/fixtures/providers/`` and marks them
``recorded`` in ``STATUS.json``.  The key is read from the environment only; it is never written
anywhere, and neither are request or response headers.  A run costs a few hundred tokens.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import requests

_ENV = {"openai": "OPENAI_API_KEY", "openai-responses": "OPENAI_API_KEY"}
_TOOL = {"name": "lookup", "description": "Look up a city.",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}


def _cases(provider: str, model: str) -> List[Dict[str, Any]]:
    """``{"file", "path", "body", "stream"}`` for each fixture of ``provider``."""
    if provider == "openai-responses":
        def body(prompt: str, **extra: Any) -> Dict[str, Any]:
            return {"model": model, "input": [{"role": "user", "content": prompt}], "store": False, **extra}
        tool = {"type": "function", **_TOOL}
        return [
            {"file": "openai_responses_text.json", "path": "/v1/responses", "body": body("Say hello in two words.")},
            {"file": "openai_responses_tools.json", "path": "/v1/responses",
             "body": body("What is the weather in Oslo? Use the tool.", tools=[tool],
                          tool_choice="required")},
            {"file": "openai_responses_incomplete.json", "path": "/v1/responses",
             "body": body("Write a long story about a lighthouse.", max_output_tokens=16)},
            {"file": "openai_responses_stream.sse", "path": "/v1/responses", "stream": True,
             "body": body("Say hello in two words.", stream=True)},
            {"file": "openai_responses_stream_incomplete.sse", "path": "/v1/responses", "stream": True,
             "body": body("Write a long story about a lighthouse.", stream=True, max_output_tokens=16)},
        ]
    if provider == "openai":
        def chat(prompt: str, **extra: Any) -> Dict[str, Any]:
            return {"model": model, "messages": [{"role": "user", "content": prompt}], **extra}
        tool = {"type": "function", "function": _TOOL}
        return [
            {"file": "openai_chat_text.json", "path": "/v1/chat/completions", "body": chat("Say hello in two words.")},
            {"file": "openai_chat_tools.json", "path": "/v1/chat/completions",
             "body": chat("What is the weather in Oslo? Use the tool.", tools=[tool], tool_choice="required")},
            {"file": "openai_chat_incomplete.json", "path": "/v1/chat/completions",
             "body": chat("Write a long story about a lighthouse.", max_completion_tokens=16)},
            {"file": "openai_chat_stream.sse", "path": "/v1/chat/completions", "stream": True,
             "body": chat("Say hello in two words.", stream=True, stream_options={"include_usage": True})},
        ]
    raise SystemExit(f"no recording is defined for provider {provider!r}; known: {', '.join(_ENV)}")


def record(provider: str, model: str, out: str, endpoint: str = "https://api.openai.com") -> List[str]:
    key = os.getenv(_ENV.get(provider, ""))
    if not key:
        raise SystemExit(f"set {_ENV.get(provider, 'the provider key')} in the environment")
    status_path = os.path.join(out, "STATUS.json")
    status = json.load(open(status_path)) if os.path.exists(status_path) else {}
    written: List[str] = []
    for case in _cases(provider, model):
        resp = requests.post(endpoint.rstrip("/") + case["path"], json=case["body"], stream=bool(case.get("stream")),
                             headers={"Authorization": f"Bearer {key}"}, timeout=60)
        raw = resp.content
        if not resp.ok:
            raise SystemExit(f"{case['file']}: HTTP {resp.status_code}: {raw[:300]!r}")
        with open(os.path.join(out, case["file"]), "wb") as handle:
            handle.write(raw)
        status[case["file"]] = "recorded"
        written.append(case["file"])
    with open(status_path, "w") as handle:
        json.dump(status, handle, indent=1, sort_keys=True)
        handle.write("\n")
    return written


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("provider")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--endpoint", default="https://api.openai.com")
    parser.add_argument("--out", default=os.path.join("tests", "fixtures", "providers"))
    args = parser.parse_args(argv)
    for name in record(args.provider, args.model, args.out, args.endpoint):
        print("recorded", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
