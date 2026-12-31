# RG-1: the release gate

Before the pull request `dev` -> `main` that publishes the runtime, every provider and deployment path below is
run once for real. Until then the recorded fixtures of `tests/fixtures/providers/STATUS.json` stay `documented`
(written from the providers' documentation, not seen on the wire), and the gate is open.

`python3 scripts/rg1_check.py` says what is ready and prints the commands. It makes no call and never shows a
value of an environment variable.

## Rules

- **Keys only in the environment** (`export NAME=...` in the shell that runs the command). Never in chat, in a
  file, in a note, in a commit, in a shell history you keep, or on a command line. The recorder reads the key from
  the environment and writes neither it nor any request or response header.
- **A cap of $1 per provider.** The recorder sends a few tiny requests (a few hundred tokens). Set the cap in the
  provider's own console as well, and use a key made for this check, that you delete afterwards.
- **Rotate** any key that was ever pasted anywhere it should not have been.
- A check that cannot be made (no account, no host) is written in the ledger (spec §22A) with its reason; it is
  not skipped silently.

## Provider checks

For each: set the key, run the recorder, then confirm the listed items with the commands under "By hand".
A fixture the recorder writes is marked `recorded` in `STATUS.json`; review the diff of
`tests/fixtures/providers/` before you commit it (the files are raw reply bodies: look for anything you would
not publish) and run the test suite, which replays them.

| Provider | Key | Recorder | Confirm |
|---|---|---|---|
| OpenAI (Chat, Responses) | `OPENAI_API_KEY` | `python3 -m motif_ai.core.providers.record openai` and `openai-responses` | reasoning items round trip; `reasoning.context="all_turns"` and `previous_response_id`; hosted tools and `mcp` (an `mcp_approval_request` answered through the tool gate); streaming tool calls; structured output; audio and image output |
| Anthropic | `ANTHROPIC_API_KEY` | `... record anthropic` | the `anthropic-version` value (the docs show a newer one than the `2023-06-01` sent); adaptive thinking request shape; prompt cache control; server tools and `pause_turn`; `mcp_servers` + `mcp_toolset` with the beta header `mcp-client-2025-11-20`; `x-should-retry` |
| Gemini | `GEMINI_API_KEY` | `... record gemini` | the `functionResponse` role; `x-goog-api-key`; `parametersJsonSchema` keywords; the error body and `RetryInfo`; an error in the middle of a stream |
| Azure OpenAI | `AZURE_OPENAI_API_KEY` | `... record azure-openai --endpoint https://NAME.openai.azure.com --model DEPLOYMENT` and `azure-openai-responses` | `include_usage` on the v1 route; the filtered-prompt error; filter results on Responses; response headers; the classic `api_version=` form |
| AWS Bedrock | `AWS_BEARER_TOKEN_BEDROCK` (the checks of SigV4 also need standard AWS credentials) | `... record bedrock --region REGION --model MODEL_OR_PROFILE_ID` | the SigV4 service name and the doubly-encoded path for `:` in a model id; event-stream framing; exceptions inside a stream; the error body and `x-amzn-requestid`; `toolChoice` and `outputConfig.textFormat` per model; Nova `citationsContent` deltas |
| Google Vertex AI | Application Default Credentials | none yet (ledger M7b-5b-2) | the `generateContent` shape on the Vertex address; ADC, workload identity |

### By hand (every provider)

Run a tiny script with `LLM(provider=..., model=...)` for: `chat`, `stream`, a tool call and its result, a
structured-output call, and a refusal or cut reply; look at the `meta`, token counts and the cost the run
records (`motif-ai stats`). Then run it as an agent under the runtime (`motif-ai run`) and replay it
(`motif-ai replay RUN`): the replay must make no call.

## Other checks

| Check | How |
|---|---|
| The UI in a real browser | `motif-ai ui` (add `--allow-answers` to test answering); open the printed address once: layout, live events, an interrupt answered from the page |
| A real image | `motif-ai deploy build` without `--dry-run`: the image builds, starts and answers; push to a test registry |
| Targets | `docker compose up`, `kubectl apply`, `helm install` on a scratch cluster; Cloud Run, Container Apps or Knative if you have one |
| Signing | `cosign` sign and verify (`deploy.sign_command`, `deploy.verify_command`); the SBOM is in the image |
| Lock files | `pdm export` and `pipenv requirements --hash` on real projects (`deploy` reads their output) |
| Cloud credentials | AWS (container, IMDS, web identity, AssumeRole, SSO, `credential_process`), Google ADC, Azure managed identity, on real accounts |
| Windows | the process pool (spawn, signals, kill) on a Windows host, if one is available |

## When it is done

1. Every `documented` fixture is `recorded`, or its row in the ledger says why not.
2. The findings are in the spec: each "unverified" sentence of the as-built text is confirmed, or corrected with
   the code.
3. `python3 -P -m pytest -q`, the differential suite and the examples pass again with the new fixtures.
4. The keys used are deleted at their providers.
5. Only then the pull request to `main`.
