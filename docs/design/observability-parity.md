# Observability parity with LangSmith, and beyond: gap analysis (runtime, December 2026)

Status: analysis and proposal, nothing built yet. Written for the owner, before M7b-7 and M7c.
LangSmith facts are from its public documentation as known when this was written; they were not rechecked
against the live site today. MotifAI facts are from the `dev` branch and the runtime spec.

## 1. What MotifAI records today

Every run under `motif-ai run` is stored in the run store (SQLite plus blob files, secrets redacted):

* **Nested traces.** One trace per run; workflow invocation, agent turn, service call, model request, tool call
  as nested ops with causal edges (`graph`, `trace`), also as OpenTelemetry spans (OTLP gRPC/HTTP).
* **Per turn (`inspect`).** The input, the system prompt, the notes shown to the model, retrieval scores,
  every model request (attempt, reason, status, latency, time to first token, tokens, finish reason, and since
  M7b-6d-1 the model version the server named), tool calls with arguments and results, the belief/state block
  that was written, the reply (and media), the memory snapshot per op, guardrail decisions, interrupts.
* **Events.** A typed live and recorded stream (`events`, `subscribe`, `emit`).
* **Beyond tracing.** Replay and resume that match inputs, live replay from any op with `--set` overrides
  (LangSmith's playground, but on the real application), diff of two runs, export bundles, `ps`/`stop`.

## 2. LangSmith feature by feature

| LangSmith capability | MotifAI today | Gap | Proposal |
|---|---|---|---|
| Trace tree with inputs and outputs | Have | none | |
| Token usage | Have (per request and turn) | none | |
| Latency, time to first token, errors, retries | Have | none | |
| **Cost per call and per run** | Missing (the pool has one flat `cost_per_1k_tokens`) | cost not recorded | developer price table, section 3 Q2 |
| **Tags and metadata on runs and spans** | Missing | cannot filter or group runs | section 3 Q3 |
| **Threads / sessions** | Partial: `conversation_id` is recorded per turn, `serve` has sessions | no command, no filter | section 3 Q4 |
| **User feedback and annotations** | Missing | no scores on a turn | section 3 Q5 |
| **Prompt versioning** (Prompt Hub) | Partial: the system prompt is stored per turn | no hash, no history, no per-prompt statistics | section 3 Q6 |
| **Monitoring dashboards** (latency, tokens, cost, error rate over time) | Missing | no aggregates | `motif-ai stats` now, dashboards with the UI (M7c), section 3 Q7 |
| Online evaluators, datasets, experiments, comparison | Planned (M7c: `eval`, capture from runs, `diff`) | not built | M7c |
| Annotation queues | Not planned yet | | UI (M7c), after feedback exists |
| Alerts and automations | Partial: event stream and policy budgets | no rules, no delivery | an alert is a subscriber on the event stream; delivery (webhook, e-mail) deferred until asked |
| OTLP ingest into their platform | Have the export; previews of prompt and reply are always on | no switch for content, no cost/tags/session attributes | section 3 Q8 |
| Sampling and retention | Have `runs.keep`, `capture` modes | no per-run sampling | not needed yet |
| **The objective of the user's prompt** (owner's addition) | Missing | not recorded | section 3 Q1 |
| Hosted cloud service | Not a goal (everything is local, owner's own store) | | none |

What LangSmith does not have and MotifAI does: exact replay and resume, live replay from an op with changed
input or prompt or model, the agent's belief state per turn, retrieval scores, guardrail and approval decisions,
and the model version served per call.

## 3. Proposed build, as decisions for the owner (each with a recommendation)

**Q1. Objective of the user prompt.** Recorded per turn without the developer naming it. Recommendation: for each
turn, `phases.objective = {"text": <the user's prompt, first 200 characters, redacted>, "belief": <the topic and
summary of the state block the agent wrote, if any>, "source": "prompt"}`. An optional hook, `[observability]
objective = "module:function"` (or `AgentNode`-level later), receives the prompt and belief and returns a string; it is
opt-in and the SDK never pays for a model call to extract an objective. Recorded text goes through redaction.

**Q2. Cost.** Recommendation: `LLM(price={"input": 2.50, "output": 10.00, "cached_input": 1.25})` in USD per
million tokens (also settable under `[prices."model-name"]` in the configuration, so a price can be given without
changing code). Each model request records `cost_usd`; turn, run and `stats` sum it. If a model in use has no price:
on an interactive terminal `motif-ai run` asks once per model (and offers to save the answer to the configuration);
if nothing is given, or the run is not interactive, cost is left out and shown as `n/a`, never as 0. Reused pool
price fields stay as they are. Core change: `LLM(price=)` and `LLMRequestEnd.cost_usd`, both additive.

**Q3. Tags and metadata.** Recommendation, with no change to `send` or other SDK signatures: run level through
`motif-ai run --tag key=value` (repeatable), the configuration and `MOTIF_AI_TAGS`; op level through one function,
`motif_ai.annotate(**values)`, which attaches key/values to the op the code is running in (an agent turn or a
service call) and is a no-op outside the runtime. `runs` and `trace` filter with `--tag`. Values are JSON, redacted,
size-capped.

**Q4. Sessions.** Recommendation: a session is the `conversation_id` already recorded; `serve` sets it from its
session id and `annotate(session="...")` sets it from code. New: `motif-ai runs --session ID`, `trace --session ID`
and `motif-ai sessions` (one line per session: turns, runs, first and last time, cost).

**Q5. Feedback.** Recommendation: `motif_ai.feedback(key, score=None, comment="", op=None)` (the current op by
default) and `motif-ai feedback RUN OP --key correct --score 1 --comment "..."`; a `feedback` table (run store
schema 5 to 6, with the migration pattern already used), a `feedback` event kind, shown in `inspect`, usable as an
`eval capture` filter (turns scored low become eval cases) in M7c. Feedback is stored after the run too, so a person
can score a finished run.

**Q6. Prompt versioning.** Recommendation: record a `prompt_hash` (sha256 of the system prompt after
substitutions) and a short label (first 8 hex digits) per turn, and add `motif-ai prompts [--agent A]`: every
distinct prompt per agent with first and last run, turns, average latency, tokens, cost and feedback score. That
gives LangSmith's "which prompt version did better" without a hub, because prompts live in code under version
control; named, stored prompt versions can come later if asked.

**Q7. Monitoring.** Recommendation: `motif-ai stats [--by agent|model|prompt|day] [--since DURATION] [--json|--csv]`
over the run store: requests, retries, error rate, latency p50/p95/p99, tokens, cost, guard blocks, feedback
average. Alerts: documented recipe on the event stream, no delivery code now. The UI (M7c) draws the same numbers.

**Q8. OTLP export.** Recommendation: add `[observability] otlp_content = off | preview | full` (default `preview`,
today's behaviour unchanged; this closes gap 7 of `docs/observability-comparison.md`), and attributes for cost,
tags, session id (`gen_ai.conversation.id`) and the served model version. Not tested against LangSmith or Langfuse
until RG-1 (no account).

**Q9. Order and commits.** Recommendation: **M7b-7a** record side (Q1 objective, Q2 cost, Q3 tags and `annotate`,
Q6 prompt hash; one schema bump), **M7b-7b** feedback and sessions (Q4, Q5), **M7b-7c** `stats`, `prompts`,
OTLP attributes (Q6 command, Q7, Q8); then M7c (eval and UI) draws on all of it. Core edits stay minimal: `LLM(price=)`
and one event field in the SDK; everything else is in the runtime package.

## 4. Not planned

A hosted service, annotation queues (until the UI exists), a prompt playground (live replay with `--set` is the
equivalent and runs the real application), alert delivery, per-run sampling.
