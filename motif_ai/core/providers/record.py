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

_ENV = {"openai": "OPENAI_API_KEY", "openai-responses": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY",
        "azure-openai": "AZURE_OPENAI_API_KEY", "azure-openai-responses": "AZURE_OPENAI_API_KEY",
        "bedrock": "AWS_BEARER_TOKEN_BEDROCK"}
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
    if provider == "anthropic":
        def msg(prompt: str, **extra: Any) -> Dict[str, Any]:
            return {"model": model, "max_tokens": 64, "messages": [{"role": "user", "content": prompt}], **extra}
        tool = {"name": _TOOL["name"], "description": _TOOL["description"], "input_schema": _TOOL["parameters"]}
        return [
            {"file": "anthropic_text.json", "path": "/v1/messages", "body": msg("Say hello in two words.")},
            {"file": "anthropic_tools.json", "path": "/v1/messages",
             "body": msg("What is the weather in Oslo? Use the tool.", tools=[tool], tool_choice={"type": "any"})},
            {"file": "anthropic_incomplete.json", "path": "/v1/messages",
             "body": msg("Write a long story about a lighthouse.", max_tokens=16)},
            {"file": "anthropic_stream.sse", "path": "/v1/messages", "stream": True,
             "body": msg("Say hello in two words.", stream=True)},
            {"file": "anthropic_stream_incomplete.sse", "path": "/v1/messages", "stream": True,
             "body": msg("Write a long story about a lighthouse.", stream=True, max_tokens=16)},
        ]
    if provider == "bedrock":                                # a Bedrock API key (bearer); the model is the id
        from urllib.parse import quote
        once = f"/model/{quote(model, safe='')}/converse"
        many = f"/model/{quote(model, safe='')}/converse-stream"

        def conv(prompt: str, **extra: Any) -> Dict[str, Any]:
            return {"messages": [{"role": "user", "content": [{"text": prompt}]}], **extra}
        spec = {"toolSpec": {"name": _TOOL["name"], "description": _TOOL["description"],
                             "inputSchema": {"json": _TOOL["parameters"]}}}
        short = {"inferenceConfig": {"maxTokens": 16}}
        return [
            {"file": "bedrock_text.json", "path": once, "body": conv("Say hello in two words.")},
            {"file": "bedrock_tools.json", "path": once,
             "body": conv("What is the weather in Oslo? Use the tool.",
                          toolConfig={"tools": [spec], "toolChoice": {"any": {}}})},
            {"file": "bedrock_incomplete.json", "path": once, "body": conv("Write a long story about a lighthouse.", **short)},
            {"file": "bedrock_stream.bin", "path": many, "stream": True, "body": conv("Say hello in two words.")},
            {"file": "bedrock_stream_incomplete.bin", "path": many, "stream": True,
             "body": conv("Write a long story about a lighthouse.", **short)},
        ]
    if provider.startswith("azure-openai"):                  # the OpenAI cases, on Azure's address
        inner = "openai-responses" if provider.endswith("responses") else "openai"
        return [{**c, "file": c["file"].replace("openai_chat", "azure_chat").replace("openai_responses", "azure_responses"),
                 "path": "/openai/v1" + c["path"][len("/v1"):]} for c in _cases(inner, model)]
    if provider == "gemini":
        def gen(prompt: str, **extra: Any) -> Dict[str, Any]:
            return {"contents": [{"role": "user", "parts": [{"text": prompt}]}], **extra}
        once = f"/v1beta/models/{model}:generateContent"
        many = f"/v1beta/models/{model}:streamGenerateContent?alt=sse"
        decl = {"name": _TOOL["name"], "description": _TOOL["description"], "parametersJsonSchema": _TOOL["parameters"]}
        return [
            {"file": "gemini_text.json", "path": once, "body": gen("Say hello in two words.")},
            {"file": "gemini_tools.json", "path": once,
             "body": gen("What is the weather in Oslo? Use the tool.", tools=[{"functionDeclarations": [decl]}],
                         toolConfig={"functionCallingConfig": {"mode": "ANY"}})},
            {"file": "gemini_incomplete.json", "path": once,
             "body": gen("Write a long story about a lighthouse.", generationConfig={"maxOutputTokens": 16})},
            {"file": "gemini_stream.sse", "path": many, "stream": True, "body": gen("Say hello in two words.")},
            {"file": "gemini_stream_incomplete.sse", "path": many, "stream": True,
             "body": gen("Write a long story about a lighthouse.", generationConfig={"maxOutputTokens": 16})},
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


def _auth(provider: str, key: str) -> Dict[str, str]:
    if provider == "anthropic":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    if provider == "gemini":
        return {"x-goog-api-key": key}
    if provider.startswith("azure-openai"):
        return {"api-key": key}
    if provider == "bedrock":
        return {"Authorization": f"Bearer {key}"}
    return {"Authorization": f"Bearer {key}"}


def record(provider: str, model: str, out: str, endpoint: str = "https://api.openai.com") -> List[str]:
    key = os.getenv(_ENV.get(provider, ""))
    if not key:
        raise SystemExit(f"set {_ENV.get(provider, 'the provider key')} in the environment")
    status_path = os.path.join(out, "STATUS.json")
    status = json.load(open(status_path)) if os.path.exists(status_path) else {}
    written: List[str] = []
    for case in _cases(provider, model):
        resp = requests.post(endpoint.rstrip("/") + case["path"], json=case["body"], stream=bool(case.get("stream")),
                             headers=_auth(provider, key), timeout=60)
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
    parser.add_argument("--model", default=None, help="default: gpt-4.1-mini, claude-haiku-5-5 (anthropic), gemini-2.5-flash (gemini)")
    parser.add_argument("--endpoint", default=None, help="default: the provider's own API")
    parser.add_argument("--region", default=None, help="bedrock: the AWS region (or set AWS_REGION)")
    parser.add_argument("--out", default=os.path.join("tests", "fixtures", "providers"))
    args = parser.parse_args(argv)
    defaults = {"anthropic": ("claude-haiku-5-5", "https://api.anthropic.com"),
                "gemini": ("gemini-2.5-flash", "https://generativelanguage.googleapis.com")}
    model, endpoint = defaults.get(args.provider, ("gpt-4.1-mini", "https://api.openai.com"))
    model, endpoint = args.model or model, args.endpoint or endpoint
    if args.provider == "bedrock" and not args.endpoint:
        region = args.region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
        if not region or not args.model:
            raise SystemExit("bedrock: give --region (or set AWS_REGION) and --model (a model or inference profile id)")
        endpoint = f"https://bedrock-runtime.{region}.amazonaws.com"
    if args.provider.startswith("azure-openai") and not args.endpoint:
        raise SystemExit("azure: give --endpoint (https://NAME.openai.azure.com) and --model (the deployment name)")
    for name in record(args.provider, model, args.out, endpoint):
        print("recorded", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
