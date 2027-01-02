# Changelog

All notable changes to MotifAI are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [0.4.0] — unreleased

The runtime release: a recorded, replayable, observable execution layer and a
`motif-ai` CLI around the existing SDK. The SDK's public API is unchanged — a
plain `python app.py` behaves as before; the runtime is opt-in through
`motif-ai run` and the library's new surfaces.

### Runtime and CLI

#### Added
- Runtime CLI `motif-ai`: `run`, `explain`, `runs`, `inspect`, `trace`, `replay`, `resume`, `eval`, `ui`, `serve`, `deploy`, `train`, `profile`, `stats`, `prompts`, `versions`, `events`, `answer`, `resources`, `validate`, `bench`, `ps`, `stop`
- Deterministic replay and resume: run journal, nondeterminism recording, and divergence / version gating — a recorded replay makes zero live model calls
- Automatic parallelism: independent agent calls and eligible `for` loops overlap under `motif-ai run` with results identical to plain Python; `explain` reports what was parallelised and why
- Provider adapters: OpenAI (chat + Responses), Anthropic, Gemini, Vertex AI, Bedrock and Azure OpenAI (chat + Responses), with structured output, provider-hosted tools, hosted MCP, and cloud credential providers
- Multimodal inputs and outputs, streamed media, and Files API uploads
- Human-in-the-loop: `interrupt()`, tool approval, guardrails, `--hitl` modes, an answer mailbox, and `motif-ai answer`
- Observability: per-turn provenance, cost per call, sessions / tags / prompt versions, OTLP export, and a local read-only developer UI
- Evaluation: `eval` (recorded and live), `eval diff`, and trajectory / output / memory / budget checks
- Deploy: `motif-ai deploy` — an image and the files to run it, plus compose / Kubernetes / Helm / serverless-container descriptors, a CycloneDX SBOM, image signing and `deploy verify`, with service sizing from a tested run
- Performance: a process pool for CPU-bound service nodes, adaptive per-provider concurrency limits, and `motif-ai profile`
- Training / inference integration seam: `TrainingBackend`, `InferenceBinding`, versioned `ModelHandle`s, redacted training-data export (SFT/RL), and `motif-ai train` (contracts, not the training platform itself)
- CI: a `pip-audit` dependency-vulnerability gate that blocks merges and the PyPI publish

#### Changed
- Supported platforms narrowed to Linux and macOS (vector search needs glibc Linux or macOS; no musl wheels; Windows is not a supported target yet)
- PyPI publish now triggers on a version tag (`v*`) with a tag/version consistency check, not on every push to `main`
- CI actions moved to the Node 24 runtime (`actions/checkout@v5`, `actions/setup-python@v6`)

#### Fixed
- The customer-ops URL example uses the SDK provider instead of a hand-rolled HTTP client (correct OpenAI Responses parsing; `<motif_state>` blocks stripped from customer-facing replies)
- A fresh install keeps vector search working: `tokenizers` is pinned `<1.0` (1.0 removed `Tokenizer.no_truncation()`, which the embedder uses, so a new install resolved an incompatible `fastembed` / `tokenizers` pair and vector search could not start)
- Deploy SBOMs and the `org.opencontainers.image.created` label no longer drop the commit timestamp on Python 3.10: git writes UTC commit times with a trailing `Z`, which `datetime.fromisoformat` rejected before 3.11
- Tests are deterministic across CI runners: the container-engine and early-return-latency checks no longer depend on whether a host happens to have `docker` on `PATH`, or on shared-runner scheduling jitter (correctness assertions unchanged)

### Agent memory and packaging

#### Added
- `MemoryConfig(retrieval_mode="lagged")`: the pre-retrieval search runs in a background thread and its result feeds the next call; default `"sync"` unchanged
- One `requests.Session` per LLM: connections are reused (about 36 ms saved per call against the real API)
- `pin_facts` helper (`motif_ai.core.facts`), used by the CUSMA example and benchmark
- The state-block parser accepts a stray closing brace or other text after the JSON (seen with gpt-4o-mini)
- `JsonFileHook` and `OTLPHook` preview switches for message and tool content
- Compact state-block instruction is the default: about 40% fewer output tokens per call (104 to 63) and ~0.4 s faster on gpt-4.1-mini with unchanged recall. The model reports topic, a terse summary of new facts only, and variables; intent and beliefs are still parsed. Override with `StateProtocolConfig(instruction=...)`
- Agent memory storage layer (`motif_ai.core.memory`): `StateNode` graph with an `intent` field, raw messages, append-only versions, background writes, replay and `current_state()`
- Hybrid search: FTS5 (porter stemming) plus `sqlite-vec` over embedded messages, with `require_vectors` and a time limit on vector search
- `Embedder` interface (`motif_ai.core.embedding`) and the default `bge-small-en-v1.5` embedder
- Companion package `motif-ai-model-bge-small` (`packages/`), required by `motif-ai`
- `mcp` limited to `<2` (2.x is not yet supported)
- `apsw` as the SQLite library, so memory does not depend on how Python's `sqlite3` was built
- Durable agent memory and resume (phase 6a; on by default): a workflow's memory is a journaled file at an SDK-chosen place (one per workflow name; `MOTIF_AI_DATA_DIR` moves it), each commit is journaled before it returns (`MemoryStore(journal=True, fsync="never"|"commit")`), and the maintenance daemon now writes the queued commits (`MemoryStore.attach_daemon`, `drain`). Each agent carries on its newest conversation on first use (`MemoryConfig(durable, fsync, resume)`); `clear_history()` survives a restart. The input is stored before the model call; a turn the process stopped in is finished when the same input is sent again (`max_attempts`), `PoisonTurnError` ends a crash loop; tool requests and results are stored as they happen, tools with effects are marked in the toolset entry (`effects`) and are not repeated (`ToolOutcomeUnknownError` when the outcome is unknown). `MemoryConfig(durable=False)` keeps the old in-process memory. Fixes a deadlock when the garbage collector closed a store while the daemon walked its registry. Measured: +0.03 ms per `send()`, +0.36 ms with fsync on every turn
- References between agents, per-agent graph and search across a shared graph (phase 6c): `send(..., refs=[agent or node id])` (and `send_async`, `stream`, `stream_async`) puts the referenced notes in their own section of the context, counted against the token budget and stored on the node (`StateNode.refs`) so they survive a restart; `Workflow.latest_node(agent)`; `AgentNode(graph="agent"|"workflow")` overrides `MemoryConfig.graph`; `MemoryConfig(search_scope="graph")` and `MemoryStore.search(also_agents=...)` search the notes of every agent sharing the graph (SQLite store only; the AgentOS definition is unchanged). Measured: spreading facts over 3 agents, a whole-graph search finds 83% at rank 1 and 92% in the top 3 (own notes alone: 25%); the context stays at about 500 tokens while a full history grows to 5400 at 400 turns; graph search or a ref adds a few ms per `send()` with a dummy model. `benchmarks/context_cost.py`, cross-agent section in `benchmarks/retrieval_eval.py`
- Recall no longer rests on a search (`MemoryConfig(ledger_tokens=6000)`, on by default; `0` turns it off): every prompt carries everything the user said in the conversation, word for word, oldest first, up to the token limit, from the stored messages (also after a restart). With a real model (gpt-4.1-mini, 24 facts among 120 turns) search alone answered 20/24 twice; with the ledger 24/24 twice, at about 1,300 more prompt tokens and no change in call time beyond noise. When the statements outgrow the limit, or one is over 2000 characters, the newest are kept, `AgentMemory.ledger_complete` is `False` and one warning is logged; recall of the rest rests on search and the recall failsafe. `benchmarks/recall_eval.py`
- Faster retrieval, same results: matched turns are mapped to their nodes in one query per conversation instead of one per message (a 700-turn `send()` 16.2 to 11.3 ms); `send_async` runs memory preparation off the event loop; search questions are embedded once (`benchmarks/prompt_order.py`, `benchmarks/state_block_cost.py`; `state_protocol_compliance.py` repaired for streaming and durable memory). Measured and left unchanged: prompt order for provider caching, tighter state-block limits. Two of 24 reworded questions are not found by `bge-small` at any depth; the ledger covers them
- Episodes survive a crash or restart (phase 6b; on by default): `Episode` is journaled as it is played and carries on at the round it stopped in, asking only the agents that have not acted in it (`name`, `version`, `durable`, `env_codec`; `Episode.replay(name)`, `Episode.close()`); a `send()` made in a round is answered from its stored reply when the round is run again, so the model is not called twice. A finished episode is not resumed. Needs a JSON-serializable env (or a codec) and `str` actions; `durable=False` keeps the old behaviour. The example scripts keep their data in a folder they throw away
- Agent memory in `Workflow` (on by default; `Workflow(..., memory=None)` turns it off): each agent sends the model a small context (memory notes within a token budget, the last turns, the input) instead of the full history; the state block is read and removed from replies; turns are stored with their raw messages; relevant older notes are retrieved before the call. `MemoryConfig`, `Workflow.remember()`, `Workflow.get_memory_state()`, `Workflow.memory_store`; `get_history()` now reads the stored record; `clear_history()` starts a new conversation. Memory managed by the SDK is ephemeral
- Memory maintenance (phase 5, revised in 5b; on by default): beliefs decay per turn of the agent. Each agent keeps `hot_node_cap` (3, the newest included) hot nodes; a node that leaves the hot set is merged into the oldest hot node, which is the only node rewritten (as a new version, folded in memory at once by the foreground and written to storage by the daemon; nothing is deleted: merged nodes and every raw message stay stored and the raw messages are never touched). The model writes a rolling summary, so a merge keeps the child's summary and no model is called by maintenance. The agents of a workflow share one state graph by default (`MemoryConfig(graph="agent")` for one per agent; `Workflow.memory_graph()`, `WorkflowGraph`). One daemon thread for all agents of all workflows (`MaintenanceDaemon`), yielding to sends, never used when AgentOS holds the state; `Workflow.run_maintenance()`, `MaintenanceConfig`; search hits carry the messages that matched (`SearchHit.messages`) and retrieved notes quote them; beliefs and variables carry `updated_turn`. Measured in phase 5 (before 5b) with real models: no fact lost; 5b measured locally with a dummy model (`benchmarks/maintenance_latency.py`): +0.12 ms per `send()` back to back, no change with a pause
- Streaming and early return (phase 4): `LLM.stream_chat`, `LLMPool.stream_chat` (no restart after text has been sent), `AgentNode.stream_execute`, `Workflow.stream()` / `stream_async()`; with a streaming model `send()` returns when the state block starts and the block is stored when it has arrived (`MemoryConfig.early_return`, `block_wait_timeout`); `AgentStateStored` event; the recall failsafe (`StateProtocolConfig.recall`): a model that lacks notes asks with `<motif_recall>`, the SDK searches and repeats the call once. Measured with real models: `send()` returns about 17% faster than full history with a pause between turns; see the design document for the limits
- State-block reminder: a short note after the user's input, part of the call only (`StateProtocolConfig.reminder`, `reminder_as`); measured with OpenAI models it raised usable blocks from 2-8 of 11 turns to 9-11 of 11. `benchmarks/state_protocol_compliance.py` measures compliance and recall with a real model
- `RetryPolicy` for AgentOS calls (default: no retries); `MemoryStore.search(min_similarity=...)` and `SearchHit.similarity`; `MessageRecord.similarity` on vector results (also in the AgentOS service definition); `AgentNode.execute(system_prompt=...)` for a per-call prompt
- State protocol (`motif_ai.core.state_protocol`): the instruction that asks a model to end each reply with a `<motif_state>` block, `parse_reply()` (strips the block, never raises), `node_from_reply()` (provisional node when the block is missing or broken) and `StateProtocolConfig` for the size limits and belief decay defaults; `StateNode.provisional`. Not yet used by `Workflow`
- AgentOS integration (`motif_ai.agentos`): when `MOTIF_AGENTOS_STATE_DB_BACKEND` / `MOTIF_AGENTOS_EMBEDDER_BACKEND` are set, memory uses AgentOS gRPC services (`GrpcMemoryBackend`, `GrpcEmbedder`) instead of local SQLite and the bundled model. TLS by default, API key call credentials, service definitions in `motif_ai/agentos/v1/*.proto`, `scripts/generate_agentos_proto.sh`. New dependencies: `grpcio>=1.74`, `protobuf>=6.31.1`
- `MemoryStoreError`; design spec in `docs/design/agent-memory.md`; `benchmarks/retrieval_eval.py`

#### Fixed
- `Workflow.remember()` no longer waits for the previous reply's state block (up to `block_wait_timeout`); a block that arrives later does not overwrite the remembered value
- `Workflow.get_memory_state()`, `get_history()` and `MemoryStore.current_state()` / `get_messages()` no longer write the queued commits on the caller's thread; they add what is not yet written to what is stored
- Pinned values stored with `remember()` no longer take a place among the recent notes, so many of them cannot push out the model's summary of the conversation
- An input is embedded once, for both the search and storage (it was done twice at the same time, which made long inputs run into the vector timeout); background embedding holds off while a search question is embedded; a long input is searched by its last piece instead of its first
- The embedding model starts loading in the background when a `Workflow` is built, not in the first `send()`
- The background embedding queue is bounded (`MemoryConfig(embedding_queue_size=1000)`, `None` for no limit; also on `MemoryStore`) without ever blocking a commit: what does not fit is embedded once the queue has drained. A failed embedding is retried (`embedding_retries=2`) and no longer takes the rest of its batch with it; `MemoryStore.embedding_status()` reports pending, limit, deferred and failed
- A slow disk no longer freezes the event loop in `send_async` / `stream_async` (storage writes, the recall search and tool records run in a thread), and maintenance no longer holds an agent's lock while it writes
- A deadlock that stopped all background writes and maintenance of the process: a garbage-collected workflow could be closed on the thread that was writing its memory
- A cut-off streamed reply was returned and stored as a complete one. It now raises `IncompleteReplyError` (with the partial text) and is stored as `assistant_partial`; `AgentNode(response_mode="buffered")` makes `stream()` deliver only complete replies
- A reply stopped by the token limit or a content filter (`finish_reason`) now raises
  `IncompleteReplyError` too (`reason` says which); `LLMPool` does not ask another model for it
- The longest statement the ledger keeps whole (2000 characters) is now adjustable:
  `MemoryConfig(ledger_statement_chars=...)`, or `AgentNode(ledger_statement_chars=...)` for one agent
- Tool calling against OpenAI-compatible APIs: the model's tool request and each result's ID were not sent back, so the second call of a tool turn was rejected
- `send()` and `stream()` run an agent's tools, as `send_async()` does (before, they offered none)
- Tool connections work from any event loop (they run on one SDK thread), are closed at exit, and an MCP server that was restarted is reconnected; a connection lost while a tool with effects runs raises `ToolOutcomeUnknownError`
- Observability: LLM requests and tool calls are linked to the agent call that made them (they carried empty trace and span IDs); `LLMRequestEnd` reports token counts, finish reason and, streamed, time to first token; streamed requests are reported too; `ToolCallStart` / `ToolCallEnd` events; `AgentCallEnd` and `AgentStateStored` carry the token totals (`LLM(stream_usage=...)`: token counts of a stream are asked for on api.openai.com by default). `OTLPHook` now puts all spans of a workflow in one trace (before, each call was a trace of its own: the workflow's trace ID was only an attribute), uses the call's span ID as the span ID (the `call_id` of the reply and of the stored messages), adds child spans for model requests (OpenTelemetry GenAI attributes) and tool calls, exports over HTTP (`protocol="http"`) or to any span exporter (`exporter=`), has `flush()` / `shutdown()`, and no longer sets the global tracer provider. A stream the caller abandons now ends its span
- `Workflow.memory_health()`: what memory shortened, ignored or could not keep (pinned values cut to fit, ledger statements cut or dropped, replies whose state block was unusable and why, pinned values over the budget, embedding queue). A pinned value over 1500 characters was cut without a word; the limit is now `MemoryConfig(pinned_value_chars=1500)` and a warning names the value
- A fact deep inside a long statement was lost: search found the statement, but only its first 160 characters were quoted. The quote is now the stretch holding the most words of the question (`MemoryConfig(excerpt_chars=160)`). Measured: a fact in the middle or at the end of a 9,000 and a 104,000 character input is found when the question shares words with it, with the prompt about 4,000 characters and `send()` in milliseconds
- A failed MCP tool call reaches the model and the record as `Tool error: ...`
- Tool and agent names are offered with only letters, digits, `_` and `-` (at most 64); names that become equal raise `ValueError`

#### Changed (breaking)
- `ChoreoError` renamed to `MotifError`; `CHOREO_*` environment variables renamed to `MOTIF_*`
- OpenTelemetry, `sqlite-vec` and `fastembed` are installed by default; the `otel` and `tools` extras are gone

#### Removed (breaking)
- LangGraph, CrewAI and AutoGen conversion (the SDK no longer converts to other runtimes; the feature is moving to its own repository): the `motif_ai` CLI, `motif_ai.core.ast_parser`, templates, `ConversionError`, `examples/foo2.py`, the conversion tests, the `jinja2` dependency and the framework extras

### Earlier unreleased entries (written before the removal above)

### Added
- `CustomerOpsWorkflow` example: four-way routing, risk-lead escalation, QA review, and MCP-ready remote LLM support (`examples/customer_ops_url.py`)
- Conversion guide section in README explaining subclass vs flat pattern with side-by-side code examples
- `primary_method_arg` pre-population in all three generated backends — the first method argument is resolved from `state["input"]` automatically

### Changed
- `examples/customer_ops_url.py` rewritten as a `Workflow` subclass — now a valid CLI conversion target in addition to a runnable script
- `requirements.txt` replaced with setup instructions pointing to `pyproject.toml` extras

### Removed
- `examples/foo.py` (flat pattern / direct-run only — contradicted the documented subclass pattern)

---

## [0.3.0] — 2026-05-21

### Added
- **Subclass pattern as the primary conversion target**: `class X(Workflow)` is now the canonical way to define workflows that can be compiled to LangGraph, CrewAI, or AutoGen
- `TicketTriageWorkflow` example (`examples/foo2.py`): branching, for-loop, four-agent dispatch with test coverage across all three backends
- AST parser redesign: two-pass transitive subclass detection, node extraction from `__init__`, execution logic from method bodies
- `_bare_node_name()` in all templates — strips `self.` prefix before node lookup, enabling `self.node_name.execute(...)` syntax
- `"self": wf` in `_build_eval_env()` across all templates — enables `self.state[...]` and `self.send(...)` expressions in generated code
- Conversion guide section in README

### Fixed
- 16 pre-release bugs across `llm.py`, `workflow.py`, `episode.py`, `nodes.py`, `tool_clients.py`, and the CrewAI template
- `CustomLLM.chat()` now forwards system messages (`role in ("system", "user")`) to the generate lambda
- `Episode.reset()` now correctly restores initial environment state
- `tracemalloc` guard prevents double-start errors when profiling is enabled
- `get_profile()` returns zero-filled dict instead of raising `KeyError` on unseen agents
- Module-level `crew = _build_crew([])` removed from CrewAI template (triggered CrewAI init on every import)
- `assert` statements replaced with `RuntimeError` in A2A and HTTP tool clients

### Changed
- `parse_workflow_code()` now prefers the subclass path; falls back to `WorkflowVisitor` for legacy flat-pattern files
- All three Jinja2 templates updated with `_bare_node_name()` helper and `self` in eval env

---

## [0.2.0] — 2026-03-24

### Added
- MARL episode loop (`Episode`, `EpisodeStep`) with reward functions, env update hooks, and trajectory recording
- Nash convergence detector and max-rounds terminator
- Epistemic belief state (`BeliefState`, `Belief`) — confidence-weighted observation maps per agent and per workflow
- `WorkflowMCPServer` — expose any `Workflow` as an MCP server (SSE or stdio) with zero configuration
- MCP tool client and A2A client (`tool_clients.py`)
- `AgentNode` toolset support — agents can call external MCP tools mid-conversation
- `LLM` class: endpoint normalisation, configurable timeout, full error body on failure, optional auth header
- `CustomLLM` for test stubs and local/rule-based models
- MARL HUF experiment (`examples/marl_huf_experiment.py`): three country-agents negotiate five trade parameters toward Nash equilibrium
- CI pipeline: GitHub Actions matrix across Python 3.10–3.13
- PyPI publication at `v0.2.0`

### Fixed
- LLM HTTP layer: real SSE streaming, `ValueError` when endpoint is `None`
- Subprocess tool client merges with `os.environ` instead of replacing it

---

## [0.1.0] — 2026-03-10

### Added
- Initial `Workflow`, `AgentNode`, `ServiceNode` primitives
- LangGraph, CrewAI, and AutoGen Jinja2 templates
- CLI (`motif_ai -f FILE -b BACKEND -o OUTPUT`)
- AST parser (`parse_workflow_code`) — flat/functional pattern
- Basic tool use loop in `AgentNode`
- Ethical-use policy files (`PROHIBITED_USES.md`, `EXCLUDED_ENTITIES.md`)
