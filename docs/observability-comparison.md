# Observability: motif-ai compared with Langfuse and LangSmith

Checked in December 2026. Vendor facts come from their official pages and may have changed;
"not stated" means the pages read did not say. motif-ai facts come from its `dev` branch.

## They are different kinds of thing

motif-ai's observability is an **instrumentation layer** inside the SDK: it emits typed events to
hooks. Langfuse and LangSmith are **platforms**: they store traces and add a UI, evaluation and
alerting. motif-ai does not replace them. The useful question is how well it feeds them.

## Feature comparison

| | motif-ai (`dev`) | Langfuse | LangSmith |
|---|---|---|---|
| What it is | Event hooks in the SDK | Tracing and evaluation platform | Tracing and evaluation platform |
| Trace storage and UI | None (stdout, NDJSON file, OTLP export) | Tree, timeline and graph views; sessions | Threads and runs views |
| Token usage | Not captured | Tracked, with cost | Tracked from `gen_ai.usage.*`; cost not stated |
| Evaluations and datasets | None (`Episode` records rewards) | Datasets, experiments, LLM-as-judge, annotation queues | Online and offline evals, datasets, annotation queue |
| Prompt management | None | Versioning, labels, playground | Prompt Hub and playground |
| Dashboards and alerts | None | Both | Both |
| OTLP ingest | Exports over gRPC only | HTTP only; **gRPC not supported** | HTTP exporter documented |
| Hosting | Runs in your process | Cloud, or free self-hosting (some add-ons need a key) | Cloud; self-hosting on Enterprise only |
| Entry price | Part of the SDK | Free: 50k units/month, 30 days. Core: $29/month | Free: 1 seat, 5k traces/month. Plus: $39/seat/month |

## What motif-ai records that is specific to it

These are typed events for things the SDK itself does. A platform shows them only if they are
exported to it, and today most are not exported by `OTLPHook`:

* `EpisodeStepStart` / `EpisodeStepEnd` - rounds with per-agent rewards
* `LLMPoolRoute` / `LLMPoolFallback` - which backend was chosen, and why it changed
* `AgentStateStored` - whether the memory state block was usable, and whether a recall happened

## Gaps found in `OTLPHook` and the event model, and their status

Observed by exporting one episode of two agents to an in-memory exporter, and by reading the code.
Fixed means checked with tests against an in-memory span exporter; **not yet checked against
Langfuse or LangSmith themselves**.

| # | Gap | Status |
|---|-----|--------|
| 1 | Spans were not linked: each agent call and episode step was a separate OpenTelemetry trace, `trace_id` was only an attribute | Fixed: all spans of a workflow share its trace ID, and the span ID of an agent call is the `call_id` of the reply and of the stored messages |
| 2 | No LLM spans, model names or token counts | Fixed: a child span per model request, with model, token counts, finish reason, time to first token |
| 3 | Streaming calls emitted no LLM events | Fixed |
| 4 | The hook was not passed to models (`LLM(..., observability=hook)` was also needed) | Fixed: LLM requests and tool calls report to the hook of the workflow call they belong to |
| 5 | No `gen_ai.*` attributes | Fixed for model, operation, token usage and finish reasons; prompt and completion content is not exported |
| 6 | gRPC only | Fixed: `OTLPHook(protocol="http")`, or any span exporter |
| 7 | Prompt and response previews (first 200 characters) are exported with no switch to turn them off | **Open** |

New in the same change: tool calls (`ToolCallStart` / `ToolCallEnd`, a child span each), and a
stream the caller abandons now ends its span.

## Using motif-ai with them

Point `OTLPHook(protocol="http", endpoint=...)` at the platform's OTLP/HTTP endpoint with its
authentication headers, or run an OpenTelemetry Collector in between. Langfuse accepts OTLP/HTTP at
`/api/public/otel` and LangSmith at `https://api.smith.langchain.com/otel`. This has not been tried
against either service. Cost is not computed: the spans carry token counts and the model name.

Building a trace UI or evaluation product inside the SDK is not recommended: both platforms
already do that well.

## Sources

* <https://langfuse.com/integrations/native/opentelemetry>
* <https://langfuse.com/docs>
* <https://langfuse.com/pricing>
* <https://langfuse.com/self-hosting>
* <https://docs.langchain.com/langsmith/observability>
* <https://docs.langchain.com/langsmith/trace-with-opentelemetry>
* <https://docs.langchain.com/langsmith/platform-setup>
* <https://www.langchain.com/pricing>
