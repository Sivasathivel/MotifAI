#!/usr/bin/env python3
"""RG-1 release gate: what is ready to be checked live, and the commands to run (docs/release-gate.md).

    python3 scripts/rg1_check.py [--json] [--provider NAME ...]

It makes no network call and runs nothing.  It looks only at WHETHER the environment variables a check needs are
set (never at their values, which it does not print, log or keep), counts the fixtures of
``tests/fixtures/providers/STATUS.json`` that are still ``documented``, and prints what to run for each check.
Exit code 0 when every selected provider has what it needs and no fixture it covers is still ``documented``;
1 otherwise (the gate is open); 2 for a bad argument.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATUS = os.path.join(ROOT, "tests", "fixtures", "providers", "STATUS.json")
CAP = "$1"

#: provider -> (variables that must be set, optional variables, the recorder command or None, fixture prefixes)
PROVIDERS: Dict[str, Dict[str, Any]] = {
    "openai": {
        "needs": ["OPENAI_API_KEY"], "optional": [],
        "record": ["python3 -m motif_ai.core.providers.record openai",
                   "python3 -m motif_ai.core.providers.record openai-responses"],
        "prefixes": ["openai_"],
        "checks": ["reasoning items round trip; reasoning.context across turns; previous_response_id",
                   "hosted tools and mcp (mcp_approval_request answered through the tool gate)",
                   "streaming tool calls; structured output; audio and image output"]},
    "anthropic": {
        "needs": ["ANTHROPIC_API_KEY"], "optional": [],
        "record": ["python3 -m motif_ai.core.providers.record anthropic"],
        "prefixes": ["anthropic_"],
        "checks": ["anthropic-version value; adaptive thinking request shape; prompt cache control",
                   "server tools (web_search, web_fetch, code_execution) and pause_turn",
                   "mcp_servers + mcp_toolset (beta header mcp-client-2025-11-20); x-should-retry"]},
    "gemini": {
        "needs": ["GEMINI_API_KEY"], "optional": [],
        "record": ["python3 -m motif_ai.core.providers.record gemini"],
        "prefixes": ["gemini_"],
        "checks": ["functionResponse role; x-goog-api-key; parametersJsonSchema keywords",
                   "error body shape and RetryInfo; mid-stream error delivery"]},
    "azure": {
        "needs": ["AZURE_OPENAI_API_KEY"], "optional": [],
        "record": ["python3 -m motif_ai.core.providers.record azure-openai --endpoint https://NAME.openai.azure.com --model DEPLOYMENT",
                   "python3 -m motif_ai.core.providers.record azure-openai-responses --endpoint https://NAME.openai.azure.com --model DEPLOYMENT"],
        "prefixes": ["azure_"],
        "checks": ["include_usage on the v1 route; the filtered-prompt error shape; filter results on Responses",
                   "useful response headers; the classic api_version= form"]},
    "bedrock": {
        "needs": ["AWS_BEARER_TOKEN_BEDROCK"], "optional": ["AWS_REGION", "AWS_DEFAULT_REGION"],
        "record": ["python3 -m motif_ai.core.providers.record bedrock --region REGION --model MODEL_OR_PROFILE_ID"],
        "prefixes": ["bedrock_"],
        "checks": ["SigV4 service name and the doubly-encoded path for ':' in a model id (needs AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY, or a profile, as well)",
                   "event-stream framing and exceptions in a stream; error body and x-amzn-requestid",
                   "toolChoice and outputConfig.textFormat per model; Nova citationsContent deltas"]},
    "vertex": {
        "needs": ["GOOGLE_APPLICATION_CREDENTIALS"], "optional": ["GOOGLE_CLOUD_PROJECT"],
        "record": [],                                    # there is no recorder for it yet (ledger M7b-5b-2)
        "prefixes": ["vertex_"],
        "checks": ["Application Default Credentials; the generateContent shape on the Vertex address",
                   "no `record vertex` yet: run the checks by hand and record the findings"]},
}

#: checks that are not a provider call; each line says who can do it and what to see
OTHER = [
    ("ui", "Open `motif-ai ui` in a real browser: layout, live events, answering an interrupt (--allow-answers)."),
    ("deploy-build", "`motif-ai deploy build` for real (no --dry-run): image builds, starts, answers; then push to a test registry."),
    ("deploy-targets", "Real docker compose up, kubectl apply and helm install on a scratch cluster; Cloud Run / Container Apps / Knative if available."),
    ("deploy-signing", "cosign sign and verify of an image (`deploy.sign_command`, `deploy.verify_command`); SBOM present."),
    ("lock-files", "pdm and pipenv exporters (`pdm export`, `pipenv requirements --hash`) against real projects."),
    ("windows", "Process pool on a Windows host (spawn, signals, kill), if one is available."),
    ("credentials", "AWS (container, IMDS, web identity, AssumeRole, SSO, credential_process), Google ADC, Azure managed identity on real accounts."),
]


def fixtures() -> Dict[str, Dict[str, int]]:
    """``{prefix: {"documented": n, "recorded": n}}`` from STATUS.json (empty when it cannot be read)."""
    try:
        with open(STATUS, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    out: Dict[str, Dict[str, int]] = {}
    for name, value in (data.items() if isinstance(data, dict) else []):
        status = value if isinstance(value, str) else (value or {}).get("status", "documented")
        for prefix in {p for spec in PROVIDERS.values() for p in spec["prefixes"]}:
            if name.startswith(prefix):
                row = out.setdefault(prefix, {"documented": 0, "recorded": 0})
                row["recorded" if status == "recorded" else "documented"] += 1
    return out


def report(selected: Optional[List[str]] = None, env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    env = os.environ if env is None else env
    names = selected or list(PROVIDERS)
    seen = fixtures()
    rows = []
    for name in names:
        spec = PROVIDERS[name]
        missing = [v for v in spec["needs"] if not env.get(v)]
        counts = {"documented": 0, "recorded": 0}
        for prefix in spec["prefixes"]:
            for key, value in seen.get(prefix, {}).items():
                counts[key] += value
        rows.append({"provider": name, "ready": not missing, "missing": missing,
                     "optional_set": [v for v in spec["optional"] if env.get(v)],
                     "optional_unset": [v for v in spec["optional"] if not env.get(v)],
                     "fixtures": counts, "commands": spec["record"], "checks": spec["checks"],
                     "gate_closed": bool(missing) or counts["documented"] > 0})
    return {"cap_per_provider": CAP, "providers": rows, "other": [{"name": n, "check": t} for n, t in OTHER],
            "open": any(r["gate_closed"] for r in rows)}


def render(data: Dict[str, Any]) -> List[str]:
    lines = [f"RG-1 release gate  (cap {data['cap_per_provider']} per provider; keys only in the environment)", ""]
    for r in data["providers"]:
        state = "READY" if r["ready"] else "MISSING " + ", ".join(r["missing"])
        f = r["fixtures"]
        lines.append(f"{r['provider']:10} {state}   fixtures: {f['recorded']} recorded, {f['documented']} documented"
                     + ("   <- gate open" if r["gate_closed"] else ""))
        if r["optional_unset"]:
            lines.append(f"           optional, not set: {', '.join(r['optional_unset'])}")
        for cmd in r["commands"]:
            lines.append(f"           run: {cmd}")
        for check in r["checks"]:
            lines.append(f"           check: {check}")
    lines += ["", "Other checks (not a provider call):"]
    lines += [f"  {o['name']:15} {o['check']}" for o in data["other"]]
    lines += ["", "The gate is " + ("OPEN" if data["open"] else "closed for the selected providers")
              + ". See docs/release-gate.md for the rest of each check."]
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--provider", action="append", choices=sorted(PROVIDERS), metavar="NAME",
                        help="only this provider (repeatable): " + ", ".join(sorted(PROVIDERS)))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    data = report(args.provider)
    if args.json:
        json.dump(data, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print("\n".join(render(data)))
    return 1 if data["open"] else 0


if __name__ == "__main__":
    sys.exit(main())
