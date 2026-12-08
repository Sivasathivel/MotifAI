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

## Gaps found in `OTLPHook` and the event model

Observed by exporting one episode of two agents to an in-memory exporter, and by reading the code:

1. **Spans are not linked.** Each agent call and each episode step became a separate
   OpenTelemetry trace with no parent. motif-ai's `trace_id` is only a span attribute, so a
   backend does not group the calls of a workflow, although the `OTLPHook` docstring says it does.
2. **No LLM spans, model names or token counts.** Only retries are exported from the LLM layer.
3. **Streaming calls emit no LLM events.** With memory on (the default), an `LLM` with an
   endpoint is streamed, and `LLMRequestStart` / `LLMRequestEnd` / `LLMRetry` are only emitted
   on the non-streaming path.
4. **The hook is not passed to models.** LLM events need `LLM(..., observability=hook)` as well
   as the workflow's hook.
5. **No `gen_ai.*` attributes**, the names both platforms map to model, prompt and usage fields.
6. **gRPC only**, so sending to either platform needs an OpenTelemetry Collector in between.
7. **Prompt and response previews** (first 200 characters) are exported with no switch to turn
   them off.

## Using motif-ai with them today

Run an OpenTelemetry Collector that receives gRPC from `OTLPHook` and forwards with the
`otlphttp` exporter to Langfuse (`/api/public/otel`) or LangSmith
(`https://api.smith.langchain.com/otel`) with their authentication headers. Expect flat,
separate agent spans without tokens or cost. This path has not been tested against either service.

## Suggested order of work

1. Parent agent spans under episode steps, and group a workflow's calls in one trace.
2. Emit LLM events on the streaming path, and capture token usage.
3. Export LLM spans with `gen_ai.*` attributes.
4. Add an OTLP/HTTP option, and a switch for previews.

After these, "bring your own backend" is a fair claim. Building a trace UI or evaluation product
inside the SDK is not recommended: both platforms already do that well.

## Sources

* <https://langfuse.com/integrations/native/opentelemetry>
* <https://langfuse.com/docs>
* <https://langfuse.com/pricing>
* <https://langfuse.com/self-hosting>
* <https://docs.langchain.com/langsmith/observability>
* <https://docs.langchain.com/langsmith/trace-with-opentelemetry>
* <https://docs.langchain.com/langsmith/platform-setup>
* <https://www.langchain.com/pricing>
