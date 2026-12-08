# Agent memory: graph-based agent state

Status: approved. Phases 1, 1b, 2, 3, 4 and 5 and the AgentOS backend selection are implemented.
`Workflow` uses memory by default (`memory=None` turns it off), returns replies early, can
stream them, and keeps its memory tidy with one background daemon. Cross-agent references are
not built. Each later phase needs a check-in before it starts. Language scope: English.

## Problem

`AgentState.history` is a flat list that is replayed to the LLM on every call. Context grows
with conversation length, and information in the middle of a long context gets lost.

## Goal

Treat agent state as a mind map that holds only what the next turn needs: the smallest context
that still contains the information required for a correct reply. Latency is minimised
everywhere. The model should never have to tell the user it lacks information it was given earlier.

## Core model

- **Per-agent graph.** Each agent has its own append-only DAG of nodes. `parent` edges carry
  lineage. `ref` edges are read-only references to another agent's node.
- **Raw conversations** are kept in SQLite. Nodes link to them by `conversation_id` and a turn range.
- **Hot nodes** are held in memory (up to 3, plus the newest). All others are cold, in SQLite.
- **Pluggable backend.** Storage sits behind a `MemoryBackend` protocol (SQLite by default), so
  that a future AgentOS can take over state management.
- **Opt-out.** `memory=None` leaves state management to the user: full-history behaviour, no
  injected instructions, no parsing.

## Node schema

```
node_id, parent_node_ids, version, seq, status (hot|cold|merged), merged_into, created_step
metadata: {agent_id, workflow_id, conversation_id, turn_start, turn_end}
topic, intent, summary
beliefs: {level1: {key: {value, confidence, updated_seq}},
          level1_decay: {key: factor},
          level2: {agent: {key: {value, confidence, updated_seq}}},
          level2_decay: {agent: {key: factor}}}
state_variables: {key: {value, pinned, updated_seq}}
refs: [{agent_id, node_id}]
relevance            # derived, not authored
```

`level1` is first-order belief (about the world). `level2` is second-order belief (about what
other agents believe).

**Intent, belief, response.** A belief records why the LLM produced a response. `intent` records why
the LLM holds that belief state: what the user is trying to achieve, as the LLM sees it. When another
agent sends the message, that agent is the user. On merge, the surviving node keeps the latest
intent; earlier ones remain in older node versions.

## Persistence and replay

- The `nodes` table is append-only, keyed by `(node_id, version)`. Each row is a full copy of the
  node with a global sequence number. Status changes and merge results are new versions.
- Replay reads node rows in sequence order. It does not re-parse or re-summarise, so an LLM
  summariser does not affect replay.
- Raw messages are stored with state blocks intact, to rebuild or verify the graph.
- Tables: `messages` (+ FTS5 on content); `nodes` (+ FTS5 on topic, intent, summary, and state and
  belief keys and values); `edges`; `state_entries`; `embedding_models`; `message_chunks`; one
  `sqlite-vec` table per embedding model. FTS5 uses porter stemming.
- `state_entries` has one row per write of a state variable or belief, so `current_state()` restores
  the latest values without loading the graph. The node copy remains the record for the graph.
- `replay()` reads only the relevant version of each node.
- Writes go through a background writer thread. A crash can lose queued turns; `close()` flushes.
- One `MemoryStore` owns a database file at a time. Workflows can share that store.
- Default is `:memory:`; pass `db_path` to persist. File databases use WAL.

## Retrieval

- **Embedded:** user and assistant messages, with `<motif_state>` and `<motif_recall>` blocks removed
  (the stored message keeps them). Long messages are split into chunks. A second background thread
  does this; messages without a vector are embedded when the store is next opened.
- **Search:** two channels. Keyword is FTS5 over node text and raw messages (common English words
  are ignored). Vector is nearest chunks. A matching message counts for the node linked to its turn,
  following `merged_into`. The channels are combined by reciprocal rank fusion.
- **Latency:** the user input is embedded before the LLM call; when the embedder is symmetric the
  vector is reused when the message is stored. Vector results later than `vector_timeout`
  (0.15 s) are dropped for that search. At most 4 vector queries run at once.
- **`require_vectors`** (default `True`): if vector search cannot start (missing package or model,
  `sqlite-vec` that cannot be loaded, backend without vector support), raise with the cause and
  remedy. `False` logs one warning and uses keywords only. After startup, a failed or slow vector
  search never raises under either setting; repeated warnings are rate limited.
- **Models:** vectors are stored per `(model_id, version, dimension)` and never mixed.

### Embedder and backend contract (for AgentOS)

A host can supply either; otherwise the defaults are used.

- `Embedder`: `model_id`, `model_version`, `dimension`, `max_tokens`, `symmetric`, `chunk()`,
  `embed_documents()`, `embed_query()`. Must be thread-safe. `chunk()` belongs to the embedder
  because only it knows its tokenizer.
- `MemoryBackend`, plus the `VectorBackend` methods for vector search.

## Backend selection (implemented)

The SDK works on its own. AgentOS is optional and never required. When a `MemoryStore` is
created, the state backend and the embedder are each chosen once, at startup. AgentOS signals
its presence with two environment variables, set for the agents it deploys:

| Variable | Holds |
|---|---|
| `MOTIF_AGENTOS_STATE_DB_BACKEND` | gRPC URL of the AgentOS state service. One endpoint: AgentOS decides internally where data goes (raw conversations to relational tables, the node graph to its own stores, vectors to its own index). The SDK does not know or care. |
| `MOTIF_AGENTOS_EMBEDDER_BACKEND` | gRPC URL of the AgentOS-managed embedder |

Order, for each of the two:

1. **Explicit:** a `backend=` or `embedder=` argument always wins.
2. **AgentOS:** the variable is set, so the SDK uses the AgentOS service at that URL.
3. **Default:** `SQLiteBackend` on `db_path` (`:memory:` if none), and the bundled embedder.

The two are independent: either can be set without the other. Being deployed in AgentOS means
at least one is set.

Rules:

- Detection is an environment lookup. No import or network call to decide, and none added to a turn.
- A variable that is set but whose service cannot be reached or started raises `MemoryStoreError`
  with the cause. No silent fallback to SQLite or the bundled model: AgentOS would believe it owns
  state or vectors it does not have. Unset the variable or pass the argument to run standalone.
- `require_vectors` applies to the chosen backend and embedder. After startup, a slow or failed
  remote embedding or search never raises: it is dropped for that turn, as now (`vector_timeout`).
- A remote embedder adds a network round trip before the LLM call, on the critical path. It must
  meet the `Embedder` contract, report its `model_id`, `model_version` and `dimension` (vectors
  from different models are never mixed), and stay inside `vector_timeout`.

What the SDK does with a turn: it builds the same records either way (nodes and raw messages, with
the node structure carrying what AgentOS needs). With AgentOS present, `commit()` sends them to the
AgentOS service, and reads and searches go there too. Without it, the same calls go to the local
`SQLiteBackend`, which holds the code that inserts, updates and searches. The `MemoryBackend`
protocol is the single seam.

The SDK side is two small gRPC clients behind the existing protocols: one implementing
`MemoryBackend` (and `VectorBackend` where AgentOS offers vectors) and one implementing `Embedder`.
The service definitions (`.proto` files) mirror those protocols and live in this repository, so
AgentOS implements the server side. `grpcio` is already installed through the OpenTelemetry
exporter; it would become an explicit dependency. Tests use in-process fake servers.

Remote operations: when AgentOS is present, it serves every `MemoryBackend` operation: writes,
reads, search and (where offered) vectors. Whether writes are streamed or batched is an
implementation detail; the local write-behind queue is kept either way.

### Security of the gRPC channels

- **Channel credentials:** TLS. `grpcs://host:port` (or a bare `host:port`) uses TLS and verifies the
  server certificate against the system trust store, or the file in `MOTIF_AGENTOS_CA_FILE`.
  `grpc://host:port` is plaintext and is refused unless `MOTIF_AGENTOS_ALLOW_INSECURE=1`; meant for
  local development only.
- **Call credentials:** an API key from `MOTIF_AGENTOS_API_KEY`, sent with every call in the
  `x-api-key` metadata header. Never hardcoded, logged or shown in `repr`. It is refused, with an
  error, on a plaintext channel, so it never travels unencrypted. The state and embedder clients
  share it.
- **Later:** OAuth 2.0 call credentials. The credential is added in one place
  (`motif_ai/agentos/connection.py`), so a token source can replace the API key without changing
  the clients. Not part of the first version.

### Implementation notes

- Code: `motif_ai/agentos/` (`connection.py`, `memory_client.py`, `embedder_client.py`); service
  definitions `motif_ai/agentos/v1/memory.proto` and `embedder.proto`, with generated code
  committed. Regenerate with `scripts/generate_agentos_proto.sh`, which pins the generator so the
  generated code runs on `protobuf>=6.31.1` and `grpcio>=1.74` (tested at those minimums).
- A node travels as typed header fields for indexing plus `payload_json`, the complete
  `StateNode`, so the node schema can grow without changing the service.
- Both clients connect when created (`Describe`) and check the API version (`v1`) and, for the
  embedder, the model identity. Every call has a deadline (`MOTIF_AGENTOS_TIMEOUT`).
- Tests (`tests/test_agentos.py`) run the whole `MemoryStore` against an in-process fake AgentOS
  (real gRPC servers over plaintext and TLS, API key checks).
- Not done: retries. A failed call raises `MemoryStoreError`; a failed background write is
  reported by the next `flush()` or `close()`, as before. Keyword search errors from the state
  service are raised to the caller (only vector search is dropped quietly).

Retries: optional, **off by default** (a failed call raises). The workflow owns agent state, so the
retry policy belongs in the workflow configuration and is passed down to the memory store and the
AgentOS clients when `Workflow` gets its memory settings (phase 3). Writes are designed to be safe
to repeat, keyed by node id and version. Not yet implemented.

## Packaging

- The SQLite library is APSW, not the built-in `sqlite3`: it brings its own SQLite with FTS5 and
  extension loading. Schema and design are unchanged.

- `pip install motif-ai` installs everything, including memory and OpenTelemetry. The only extra
  is `dev`.
- The model ships as `motif-ai-model-bge-small`: `BAAI/bge-small-en-v1.5`, quantized ONNX, 384
  dimensions, 512 tokens, MIT licensed (not ELv2). No download at runtime. The binary is not in
  git; `fetch_model.py` fetches a pinned revision and checks SHA-256 before a build.
- A separate enterprise package is not planned; AgentOS connects through the contract above.
- LangGraph, CrewAI and AutoGen converters move to a separate repository.

## State protocol

The agent authors its own node; there is no extra summarisation call. An instruction is added
to the prompt at call time (`agent.system_prompt` is never mutated). Every reply **ends** with a
compact, size-capped block containing only changes:

```
<motif_state>{"topic": "...", "intent": "...", "summary": "...",
  "beliefs": {"level1": {...}, "level2": {...}},
  "state_variables": {"k": {"value": "...", "pinned": true}}}</motif_state>
```

- The block is separate from whatever output the user requested (including JSON). It is parsed
  and stripped before the reply reaches the user or another agent.
- A missing or malformed block produces a provisional node (excerpt, no LLM). The turn never fails.
  The node has `provisional = true`; its summary is the first 200 characters of the reply. Topic and
  intent are carried from the parent, nothing is invented, and no state changes are recorded. The
  raw messages are stored whole, so nothing is lost; maintenance (phase 5) may replace it.
- When the user asks to remember a value, the agent records it with `pinned: true`.
  `workflow.remember(agent, key, value, pin=True)` does the same explicitly (phase 3).
- Belief entries carry a `confidence` (0 to 1, clamped) set by the model. **Decay is never set by
  the model:** the SDK applies a default (0.9) or a per-key value from `StateProtocolConfig`.
- `null` removes an entry in the current node only; nodes are append-only, earlier nodes keep it,
  and a `null` is stored as a value of `null` (renderers treat it as removed). A pinned variable is
  removed only if the block also says `"pinned": false`; a plain `null` is ignored.
- A variable updated without stating `pinned` keeps its pin (the caller passes the known variables).
- Omitted topic or intent are inherited from the parent node.
- **Limits** are all in `StateProtocolConfig` and can be changed: block 2400 characters (a longer
  block is not parsed), topic and intent 150, summary 600, key 64, one value 240 (JSON length),
  15 changed entries per turn, excerpt 240. Over a limit, text is cut and entries are ignored; the
  reason is listed in `ParsedReply.problems`. Nothing raises.
- The instruction is about 165 tokens, added to every call; `StateProtocolConfig.instruction`
  replaces it.
- **Reminder.** A model forgets a format rule that sits in the system prompt, so a short reminder
  is added after the user's input (`reminder`, `reminder_as`: `"user"` appends it to the input,
  the default; `"system"` adds a final system message; `reminder=None` turns it off). It is part
  of the call only: it is never stored, shown in history or kept in the recent turns. See
  "Measured in phase 3".
- Code: `motif_ai/core/state_protocol.py` (`state_instruction`, `add_state_instruction`,
  `parse_reply`, `node_from_reply`). Not yet called by `Workflow`.
- Compliance with real models is measured in "Measured in phase 3" below.
- If enforced JSON mode (`response_format`) is added later, state goes in a reserved
  `_motif_state` key that is stripped. `send()` cannot request that mode today.

## Turn lifecycle

1. Render hot nodes and refs from memory (no SQL). Hybrid search on the user input
   pre-retrieves relevant cold nodes into the same token budget; skipped if there are none.
   (Phase 3: refs come in phase 6.)
2. Add the state-block instruction.
3. Call the LLM with: system prompt, memory section, last 2 raw turns, user input.
4. **Early return:** read the response as a stream. When `<motif_state>` appears, the caller gets
   the finished reply and a background reader collects the rest. A node with a provisional excerpt
   exists immediately. The next call to the same agent waits only if its block is still arriving.
   Streaming holds back only text that could be the start of a tag. Non-streaming endpoints, and
   initially tool-use calls, wait for the full reply.
5. Persist in the background.

## Not losing information

1. Pinned values and state variables never decay.
2. Merges carry above-threshold beliefs forward into the child.
3. Pre-retrieval adds relevant cold nodes before the call (the main mechanism).
4. **Recall failsafe** (on by default, can be disabled): a model lacking information must
   **start** its reply with `<motif_recall>query</motif_recall>`. At most one retry. If retrieval
   finds nothing new, that one retry instructs the model to answer with what it has. The tag never
   reaches the user. Streaming inspects only the opening characters.

This depends on the model recognising what is missing; the recall test measures how well it works.

## Decay and merge

> The merge trigger, merge target, summary merge and graph scope below are superseded by
> "Revised design (phase 5b, implemented)". Merging happens when a node leaves the hot set.

- Beliefs decay per turn by their own factor. Retrieval or reference boosts a node.
- Relevance (best surviving belief confidence, recency, access) is computed lazily at read time
  and persisted by the worker.
- A node below the threshold **with at least one child** merges into its strongest hot child,
  writing a new child version and marking the old node `merged`. A leaf never decays.
- Merged content: above-threshold beliefs and state variables. For the same key, the **latest
  write wins, by the entry's own `updated_seq`**, not by which node is the child. A pinned
  variable stays pinned when its value changes. The rest remains in the archived node and raw table.
- Default summary merge is deterministic and length-capped; an LLM summariser can be injected.
- Hot nodes beyond the cap are evicted to cold.
- A daemon thread does this. Each merge is one transaction; merged parents resolve through
  `merged_into`. `run_maintenance()` runs it synchronously.

### As implemented (phase 5)

Code: `motif_ai/core/maintenance.py` (pure functions and `MaintenanceDaemon`), `AgentMemory`
(`maintain`, `maintain_if_due`), `Workflow.run_maintenance()`, `MaintenanceConfig`. On by default.

- **One daemon for the process.** A single daemon thread (`motif-maintenance`) looks after every
  agent of every workflow. Agents register when they first use memory; the daemon holds them
  weakly, wakes every `interval` seconds (2 by default), and asks each agent to maintain itself if
  it has had `min_new_turns` (3) new turns. It ends its thread when nobody is registered and starts
  again when someone is. A failing agent does not stop it. `Workflow.run_maintenance()` runs a pass
  now, on the calling thread. `Workflow.close()` takes the workflow's agents off the daemon.
- **Never with AgentOS.** If the state is held by AgentOS (a backend with `owns_maintenance`, as
  `GrpcMemoryBackend` has), the SDK does not maintain it: AgentOS owns the state and decays and
  merges it. `run_maintenance()` then reports "skipped".
- **Decay is counted in the agent's own turns, never in time.** A belief's effective confidence is
  `confidence x decay^(turns since it was written)`. Each belief and variable carries an
  `updated_turn` (stamped when committed). Pinned values and state variables do not decay.
- **Relevance** of a node is the larger of its best surviving belief and its recency
  (`0.9^(turns since it ended or was last retrieved)`). Retrieving a node counts as using it.
  Pinned values do not keep a node relevant: a merge carries them whole. The values are also
  written to a small table (`node_relevance`) updated in place, now and then and only where changed,
  because it is derived data and nothing reads it while the app runs.
- **Hot nodes** are the newest node plus the `hot_node_cap` most relevant; the rest are marked
  `cold` in storage (a new node version). Beliefs that have faded below the threshold are no longer
  shown in the notes.
- **Merge.** A node below the threshold (0.2) that has a child, and is not the newest node or a node
  whose state block is still arriving, is merged into its strongest child: the oldest first, so a
  chain folds into one rolling "archive" node just behind the recent ones. In one transaction the
  child gets a new version holding what the old node held, and the old node gets a new version
  marked `merged` with `merged_into` set. Carried: every state variable that still has a value (the
  latest write wins, by the entry's own `updated_seq`; it stays pinned if the latest write was
  pinned; a removal consumes the value it removed) and every belief still at or above the threshold,
  with its own decay and write turn. The child's topic and intent win; the summaries are joined and,
  over `summary_chars` (600), the oldest text is dropped (or a `summarizer` you supply is used, on
  the daemon thread). Parents are spliced, turn ranges extended. A leaf never merges. Nothing is
  deleted: the merged node and every raw message stay stored.
- **Search after a merge.** A node that has absorbed others covers many turns, so a search hit now
  carries the messages that matched (`SearchHit.messages`), and a retrieved note quotes those, not
  the first message of the node's range.
- **Replay** is unchanged: `replay(up_to_seq=n)` gives exactly the graph as it was at `n`; later
  merges are new versions. `replay()` lists merged nodes too (status `merged`).
- **Latency comes second only to facts.** Maintenance never runs inside a send. The time-critical
  parts of a send mark themselves busy; the daemon does not start a pass while one is busy and,
  inside a pass, waits for a busy send before each merge or write (up to 0.25 s), unless the agent
  is far behind (10 x `min_new_turns`), when it goes on so that an agent called back to back is
  still maintained. A merge holds the agent's lock for a moment (compute, queue the write, update the
  graph), so a send never sees a half-applied merge.
- **What it does not do.** It does not reduce what is sent per call (already bounded by the budget
  and hot cap). It maintains only the current conversation of each agent; older conversations stay
  as stored. The graph of live nodes ends up about the age horizon long (about 15 turns at the
  default decay and threshold) plus the archive.

### Revised design (phase 5b, implemented)

This revision **supersedes** the hot set, the merge trigger, the merge target, the summary merge and
the graph scope described above (the bullets "Relevance", "Hot nodes", "Merge" and the summary part
of "Search after a merge" no longer apply; relevance is still computed and stored, and no longer
decides anything). Everything else in "As implemented (phase 5)" stays (one process-wide
daemon, decay counted in agent turns, never maintaining AgentOS-held state, latency yielding,
nothing deleted, raw messages untouched).

**Principles**

- Nodes are append-only. Maintenance never changes, merges or deletes the raw conversation (the
  source of truth in SQLite/APSW); it only works on the agent state graph.
- Maintenance is compaction in the background, off the send path. It never calls an LLM.
- The aim of the hot set is to have the agent's recent state ready for the next turn.

**Hot set.** Each agent keeps `hot_node_cap` (default 3) hot nodes, the newest included. The cap
may be lower. Everything older is cold.

**Merge rule.** A node is merged only when it leaves the hot set, not when its relevance falls
below a threshold:

1. A new node arrives and pushes the oldest node of the agent's branch out of the hot set.
2. Before it goes cold, that node is merged into its child, which is the oldest of the remaining
   hot nodes. That child is the only node rewritten, and always gets a new version (append-only):
   the old node is stored again as `merged` with `merged_into`; the child is stored again with what
   the old node held.
3. The newest node, and any node whose state block is still arriving, is never touched.
4. Per-turn work is therefore constant (one merge per departing node), with no batch scans.

Relevance and decay still decide what is carried (beliefs below the threshold are not carried into a
merge; pinned values and state variables always are, with the latest write winning) and which
nodes retrieval ranks first. They no longer decide when a merge happens.

**Summaries, without a separate summariser.** The model already receives the current node, whose
summary covers the conversation up to that turn, and returns the next node. The state instruction
asks it for a rolling summary: the previous summary updated with what is new. A merge therefore
keeps the child's summary and does not concatenate or truncate. Where the child is provisional (its
summary is only an excerpt of the reply), the merge falls back to joining the two summaries.
`MaintenanceConfig.summarizer` is no longer needed. The summary length is limited by
`StateProtocolConfig.max_summary_chars` for the model's reply, not by the merge. Nothing here
calls an LLM beyond the turn that is being made anyway.

**Skip an unchanged state (deferred).** A later optimisation: if the state a model returns does
not differ from the agent's current node, no node is appended. It is not part of this phase. Every
turn appends a node. The open point to settle then: how a skipped turn's messages stay linked to a
node (extend the head node's `turn_end`, or keep a turn-to-node pointer).

**Graph scope.** The default is **one graph per workflow**, shared by all its agents, because state
that has to be passed by reference between agents lives in one graph. A workflow can be configured
to keep **one graph per agent**. In both cases each node carries its agent, and each agent has its
own hot set (`hot_node_cap` per agent) and its own branch, so the merge rule is applied per agent.
Cross-agent references (below) point to nodes of the shared graph.

**Faded beliefs.** A belief left out of the notes is not deleted: the pre-merge node version
(`merged`) and the raw messages remain stored, and search and the recall failsafe find the raw text.
Open question: whether retrieving that text should also restore the belief.

**As built**

- `hot_node_cap` (default 3, at least 1) counts the newest node. **The foreground folds, the
  daemon writes.** When a new node pushes the oldest hot node out, the foreground folds it into the
  next one **in memory only** (a pure function of two small nodes, no storage access), so the notes
  always show exactly the hot nodes and what they absorbed, whether or not the daemon has run. The
  folded node is queued as a `merged` version and the node that absorbed it as a new version.
- The daemon writes the queue in one transaction per pass: each folded node as a new version marked
  `merged` (`merged_into` set), and each node that absorbed others as a new version. Storage lags the
  notes by at most a pass; nodes are append-only, replay at any earlier point is unchanged, and a
  workflow's `close()` writes what is left. `current_state` and search read nodes that are all
  already stored, so they are right in the meantime; a search that hits a folded node that is not yet
  written treats it as already in the notes.
- The newest node and a node whose state block is still arriving are never rewritten in storage. If
  a node that absorbed others is then replaced by its final version (early return), the final version
  is folded again with what it had absorbed, so nothing is lost.
- Maintenance never reads or changes the raw messages and never calls a model. Without maintenance
  (disabled, or state held by AgentOS) the oldest hot node simply leaves the notes and stays stored
  and searchable. A node that is beyond the hot set in storage for any other reason (a manual
  `run_maintenance()` with maintenance disabled) is folded by the daemon pass in one batch, with the
  same result (tested).
- A pass is due once `min_new_turns` (now: folded nodes waiting to be written, default 1) are
  waiting. `summarizer` and `max_merges_per_pass` are gone; `summary_chars` (1200) is used only when
  the child is provisional.
- Retrieval keeps working over folded nodes: a node that is already in the notes shows only its
  summary, so what the user said that matched is quoted again from the stored messages, unless it is
  in the raw turns sent anyway.
- The state instruction asks for a rolling summary; if the model leaves the summary out, the
  previous one is kept.
- The graph scope is `MemoryConfig.graph` (`"workflow"` default, or `"agent"`); `Workflow.memory_graph()`
  returns a `WorkflowGraph` (nodes of its agents, lookup by id). Each agent keeps its own branch and
  hot set. Search is the agent's own by default; `search_scope="graph"` and `AgentNode(graph=...)` came in
  phase 6c.
- The daemon is woken when an agent registers, so a short `interval` is honoured at once (a long one
  had kept a thread asleep).

**Measured (phase 5b, local, dummy model; `benchmarks/maintenance_latency.py`).** `send()` median,
maintenance off against on, 3 interleaved runs each: back to back +0.12 ms (8.22 against 8.34 ms),
with a 30 ms pause -0.31 ms (noise). Live nodes at the end: 151 off, 3 on. Two costs found on the
way and removed: a backlog of folded nodes made the retrieval search wider (now bounded by the hot
cap), and a sleeping daemon ignored a new agent's shorter interval. The fact-loss gate with a
real model was not re-run for 5b: a 3B and a 4B local model (MLX, 4-bit) were tried on an 8 GB
machine; the 3B one echoed the reminder instead of answering, and the 4B one answered but stalled
under memory pressure. The randomised tests (16 conversations, folding as they go and in a batch)
stand in for it until a hosted model or a larger machine is used.

**Open points**

1. Retrieving a faded belief's message does not restore the belief (decided).
2. A per-agent override of the graph setting, and search across the agents of a shared graph:
   done in phase 6c (SQLite store only).
3. Skipping an unchanged state (deferred).

## Cross-agent references

Created explicitly (`send(..., refs=[...])`, plus a helper for an agent's latest node). A ref is
a pointer resolved from memory and never waits for an in-flight block. Referenced nodes are
rendered in their own section, count as pinned, and follow `merged_into`. Their cost is prompt
tokens, counted against the budget.

## Defaults (configurable)

| Setting | Default |
|---|---|
| Memory-section token budget | 1500 (chars / 4) |
| Hot node cap | 3 (+ newest) |
| Raw turns in context | 2 |
| Decay factor per turn | 0.9 |
| Merge threshold | 0.2 |
| Recall retry | on, max 1 |

`get_history()` is a view over the raw messages table.

## Memory in the workflow (phase 3, implemented)

Code: `motif_ai/core/agent_memory.py` (`MemoryConfig`, `AgentMemory`) and `Workflow`.

- **On by default.** `Workflow(name, memory=MemoryConfig(...))`; `memory=None` is the opt-out and
  keeps the old behaviour exactly: full history, nothing added to the prompt, nothing parsed.
  Memory applies only to agents (`AgentNode`); other nodes make no LLM calls and have none.
- **Durable (phase 6a; was ephemeral before).** Memory managed by the SDK is a journaled file at a
  place the SDK chooses, and agents resume (see "Phase 6 design"); `MemoryConfig(durable=False)`
  gives the old in-memory behaviour. `MemoryConfig` has no file path. When AgentOS holds the state
  (picked from the environment) it owns durability. A store can still be shared with
  `MemoryConfig(store=...)`; the workflow does not close a store it was given, and does not resume
  from it unless `resume=True`. Lifecycle of the workflow itself belongs to AgentOS and is out of
  scope here.
- **Created on first use**, so building a workflow stays fast and a store that cannot start (for
  example a missing model) is reported at the first send. The default embedder is loaded once per
  process and shared. A store the workflow made is closed by `close()`, or when the workflow is
  garbage-collected.
- **Per agent:** a conversation id, a turn counter, the newest node, hot nodes (at most
  `hot_node_cap`, the newest included; see "Revised design (phase 5b)"), the current variables, and the
  last `raw_turns` exchanges. All agents of a workflow share one store.
- **The call** receives: the agent's prompt, the memory section, the state instruction (passed for
  this call only; `agent.system_prompt` is never changed), then the recent turns and the new input.
- **Memory section**, within `token_budget` (characters / 4), in priority order: pinned variables
  (always, shown whole; a warning is logged once if they exceed the budget), the current goal
  (intent), the newest hot nodes, then retrieved older nodes. A hot node shows its topic, summary,
  its variables and its beliefs.
- **Retrieval** runs before the call, only if the store has data, and never fails the turn. It adds
  nodes whose vector similarity is at least `min_similarity` (default 0.40, tuned for the bundled
  model and chosen to favour recall: losing a fact is worse than a few extra tokens; keyword
  matches are not filtered). Each retrieved node also shows the user's own words
  from its turn, since the model's summary may have left a detail out.
- **After the reply:** the state block is read and removed from `response.content`; the node and the
  raw messages (user, tool requests and results, and the reply **with** its block) are committed in
  the background. A problem storing the turn is logged once and never fails the turn.
  If the model call itself fails, nothing is recorded for that turn.
- **Messages:** the model's tool requests are stored under the role `tool_call`, so they are not
  part of the conversation history or embedded.
- **History:** `Workflow.get_history()` returns the current conversation's user and assistant
  messages from the store, without state blocks. `AgentState.history` holds only the recent turns.
  `clear_history()` starts a new conversation: the agent's notes, pinned values and recent turns
  leave its context, nothing is deleted, and older nodes can still be found by search.
- **`remember(agent, key, value, pin=True)`** adds a node holding the value, pinned by default.
  `get_memory_state(agent)` returns the latest variables and beliefs.
- **Retries** of AgentOS calls are set in `MemoryConfig.retry` (`RetryPolicy`); the default is no
  retries. Only the listed gRPC status codes are retried, with doubling delays.
- **Concurrency:** calls to different agents run in parallel. Concurrent calls to the same agent get
  their own turn numbers, but each reads the newest node as it stood when it started, so they can
  fork the graph. Ordering calls to one agent is the caller's (or AgentOS's) business.

## Tests

Recall (plant a fact, run 30+ turns, ask for it); tokens per turn against the full-history
baseline; latency benchmarks; replay equality; concurrency; malformed blocks; existing suite.

## Phases

1. **Storage** (done): `MemoryBackend`, SQLite store, node versions, background writer, replay.

   **1b. Retrieval and packaging** (done): `state_entries`, FTS5 coverage and stemming, embedder,
   `sqlite-vec`, hybrid search, model package, removal of framework converters.
2. **State protocol** (done): prompt instruction, parsing and stripping, fallback.
3. **Integration** (done): context builder in `send()` / `send_async()`, pre-retrieval, `get_history()`.
4. **Streaming** (done): `Workflow.stream()`, `LLMPool` support, early return, recall failsafe.
5. **Maintenance** (done): decay, merge, daemon thread.
6. **Durability, resume, refs and evaluation** (implemented; see "Phase 6 design"):
   6a durable store, journal, daemon as the writer, automatic resume of agents; 6b episode resume
   and replay; 6c cross-agent refs (within a workflow), per-agent `graph`, search across a shared
   graph, recall, token and latency benchmarks.

## Phase 6 design (6a, 6b and 6c implemented)

**Aim.** Make the runtime safe to deploy: a crash or restart must not lose a fact the caller was
told about, must not need the conversation to be run again, and must not slow `send()`. Only the
source of truth has to survive a crash: raw messages, node versions, tool calls and results, and
the episode journal. Folds, relevance and embeddings are derived and are rebuilt.

### 6a. Durable store, journal, daemon, resume of agents (implemented)

As built, and where it differs from the first design:

- **Order of work.** (1) `motif_ai/core/journal.py` and `MemoryStore(journal=True, fsync=...)`;
  (2) the daemon writes the queue (`MemoryStore.attach_daemon`, `drain`); (3a) the default
  location (`datadir.py`; `MOTIF_AI_DATA_DIR` moves it, for containers and tests), durable by
  default, resume; (3b) interrupted turns; (3c) tool journaling.
- **Journal.** Records are `length | crc32 | JSON`; a torn or damaged tail is dropped; replay writes
  only batches whose highest sequence number the database does not have; it is emptied when the
  writer is idle and bigger than 1 MiB, and on a clean close.
- **Resume** reads, on first use, the agent's newest conversation (by sequence number over
  messages and nodes): live nodes (latest version, not merged), turn counter, last `raw_turns`
  exchanges. Unwritten folds of a crashed run are made again. `clear_history()` stores a
  `conversation_start` message so that a restart does not bring the old conversation back.
- **Interrupted turns.** The input is stored in `prepare()`, before the model call. Records used:
  `turn_failed` (a failed or given-up turn), `turn_attempt` (a retry), `tool_request` (calls and
  arguments, before any runs), with the existing `tool_call` and `tool` stored live. A turn is open
  if it has an input and no reply, no node and no `turn_failed`. `get_history()` shows a turn only
  once it has a reply (so an input that was never answered is kept in the store, not shown; this
  differs from the first design, which kept abandoned turns in the history).
- **Poison input.** After `max_attempts` the turn is marked failed; the same input sent again raises
  `PoisonTurnError` once.
- **Tools.** `effects` on a toolset entry; `ToolOutcomeUnknownError` when a request of a tool with
  effects has no stored result. A recall retry inside a turn reuses what the turn already got
  answered.
- **Measured** (`benchmarks/maintenance_latency.py durability`, median of 9, dummy model): durable
  +0.03 ms per `send()` (noise level), fsync on every turn +0.36 ms; `commit()` alone 0.038 ms
  without a journal, 0.071 ms with, 0.218 ms with fsync. The daemon as writer: no change against the
  writer thread.
- **Tests.** Real `SIGKILL`s: during `commit()` with the daemon far behind, in the middle of a model
  call, in the middle of a tool call (effect done, result lost) and after the tools (reply lost).

The first design follows.

- **Durable by default for the SDK-managed store**, in a file at a default location chosen by the
  SDK (the user cannot set it; AgentOS decides it for enterprise deployments). It is keyed by the
  workflow name, so renaming a workflow starts a new history. The in-memory store remains for tests
  and `memory=None` behaviour is unchanged. One process per file (a file lock; a second process
  fails with a clear error).
- **Journal first.** `commit()` appends a checksummed record to an append-only journal before the
  turn is acknowledged. The fsync policy is a setting: off by default (a crash can lose the last
  interval), `every_turn` (nothing acknowledged is lost). A torn last record is dropped on replay,
  never half applied.
- **The daemon is the writer.** The per-store writer thread goes away. The maintenance daemon folds
  the journal into SQLite in batches, then does merge work in the same pass; `commit()` wakes it at
  once, it yields to sends, and `flush()` (also used by `get_messages`, `replay`, `close`) drains
  on the calling thread. A store with no workflow (a standalone `MemoryStore`) keeps its own writer
  thread as a fallback. The embedding thread stays separate (slow, model-bound). `close()`,
  `atexit` and `SIGTERM` flush and write a final snapshot. A failed write is raised by the next
  `flush()` or `close()`, as now.
- **Resume, transparent to the caller.** On first use an agent adopts its latest conversation from
  the store: conversation id, turn counter, head node, hot set, variables, last turns. Nothing is
  called by the user. `clear_history()` still starts a new conversation.
- **Interrupted turns.** The input is journaled before the model call; the raw reply is journaled
  before it is parsed. On resume an unfinished turn is open. Nothing runs at startup, because
  nobody is waiting for the result. When the next `send()` carries the same input, the SDK finishes
  the open turn (re-parsing a journaled reply with no model call, otherwise calling the model)
  instead of adding a duplicate. A different input closes the open turn as abandoned, kept in
  history and marked. Attempts are counted in the journal; after N (default 2) a turn is marked
  `failed`, so one input that crashes the process cannot loop forever under a supervisor.
- **Tool calls are journaled** (phase 6, not later): the call, its arguments and its result, in
  the turn that made it. Whether a recovered or replayed turn serves the recorded result or makes
  the request again depends on the tool's kind (see "Decisions").
- **No slowdown.** The gate is `benchmarks/maintenance_latency.py` extended with a durability mode:
  no regression of the `send()` median beyond noise, with the journal on.
- **Crash test.** A harness that kills the process (`SIGKILL`) in the middle of a conversation and
  restarts it. It checks that everything acknowledged is present, that the conversation continues
  at the right turn, that an unfinished turn is finished once, and that folds are rebuilt.

### 6b. Episode resume and replay (implemented)

As built, and where it differs from the first design:

- **Journal.** One file per episode name (`episodes/` under the data directory), the same checksummed
  journal as the stores. Records: `begin` (id, version, env, max rounds), `round` (round, env before
  it), `action` (agent, text, written as soon as it returns), `commit` (rewards, next env), `end`.
  A round left open (no `commit`) is carried on: its env and the actions already taken are used and
  only the other agents are asked. A `round` record replaces an open round that an error left behind.
  A stop between the last `commit` and `end` is detected on resume (the termination rule is run on
  the trajectory) and the episode ends.
- **Exactly once for `send()` agents.** The first design tagged turns in the agent journal and read
  actions from there. As built, the episode journal is the record of actions, and the window between
  an agent's reply being stored and its action being recorded is closed by a tag: `Episode.step()` runs
  each callable inside `episode_turn_scope`, a `send()` in there takes `[episode, round, agent, call
  number]`, the turn stores it (`episode_tag` message), and a repeated tag is answered from the stored
  reply without calling the model (`Workflow.send` / `send_async`; `stream` stores the tag, does not
  answer from it). Needs the callable to make the same sends in the same order when run again.
- **Name.** `name=` or a default made of the agents' names and, for bound methods of a workflow, the
  workflow's name. A finished episode is not resumed. A name is open once (lock on the journal).
- **Env and actions.** JSON-serializable env or `env_codec=(to_json, from_json)`; actions must be `str`;
  otherwise `EpisodeError`. `durable=False` keeps nothing and checks nothing.
- **Version.** `version=` is recorded; another version refuses to carry on.
- **Replay.** `Episode.replay(name)` reads the last recorded episode without running anything. It is
  not a re-execution: model replies come from the record. A journal over 8 MiB is emptied when a new
  episode begins (older, finished episodes are dropped).
- **Tests.** Real `SIGKILL`s in the middle of a round, after an agent's reply was stored but before
  the episode recorded it, and between rounds; the resumed result equals an uninterrupted run.

The first design follows.

- The unit of recovery is the round. Without it, a crash in the middle of a round leaves some
  agents one turn ahead of the episode, and repeating the round makes them act twice.
- The agent journal is the truth for actions: each turn is tagged `(episode_id, round)`, so an
  action already taken is read from the agent's stored reply and never produced again. The episode
  journal records the boundaries: `round_start` (with the env snapshot) and `round_commit` (rewards,
  next env). On resume the episode restores `round`, `env` and `trajectory`, runs only the agents
  with no recorded action in an open round, and goes on.
- **Needs from the application:** a `name` for the episode (it names the journal; a stable default is
  used if absent, see "Decisions"), a JSON-serializable `env` (a codec hook for others; never
  pickle, because loading it can run code), and a `version` string; a resume with another version
  is refused. `reward_fn`, `env_update_fn`, `termination_fn` and the agent callables are supplied
  again on restart, must be functions of their inputs (no hidden state), and an agent that does not
  go through `Workflow.send` is run again on resume, so it must be idempotent.
- A finished episode (`done`) is not resumed; `run()` again starts a new one.
- **Replay** is not resume. Resume continues a run after a crash. Replay reproduces a recorded
  run. They share the journal. Replay equality needs every reply, every env snapshot and the result of
  every tool with effects recorded.

### 6c. Refs, graph override, search, evaluation (implemented)

- Cross-agent refs only within one workflow (across workflows needs AgentOS): `send(..., refs=[...])`
  (also `send_async`, `stream`, `stream_async`; keyword only) takes agent names or node ids;
  `Workflow.latest_node(agent)` gives an agent's newest node. A ref is resolved from memory, never
  waits for an in-flight block, follows `merged_into`, is rendered in its own "Referenced notes"
  section (labelled `(from <agent>)`), and is always included and counted against the token budget.
  The ref is stored on the node (`StateNode.refs`, an edge of kind `ref`), so it survives a restart.
- `AgentNode(..., graph="agent"|"workflow")` overrides `MemoryConfig.graph` for one agent;
  `Workflow.memory_graph()` returns the graph the agent really uses.
- `MemoryConfig(search_scope="graph")` makes an agent's retrieval search the notes of every agent
  that shares its graph (`MemoryStore.search(..., also_agents=[...])`; results are fused by
  reciprocal rank, retrieved notes are labelled with their agent). Default `"agent"`. Done for the
  SQLite store only; the AgentOS gRPC definition is left as it is (decided).
- Benchmarks: `benchmarks/retrieval_eval.py` (cross-agent recall and search cost),
  `benchmarks/context_cost.py` (tokens per turn against full history, latency with refs and graph
  search; dummy model, because real models add API stalls that hide the framework's own cost).

**Measured (phase 6c, Apple M1, local).**

Recall, 24 reworded questions, the facts spread over 3 agents with filler (`retrieval_eval.py`):

| asker searches | recall@1 | recall@3 |
|---|---|---|
| its own notes (a third of the facts) | 25% | 25% |
| the whole graph, an agent that heard nothing | 83% | 92% |
| the whole graph, an agent with a third | 83% | 92% |

The same questions against one agent holding everything: 79% and 92%. Spreading the facts over
agents costs nothing in recall once the graph is searched. A search over 1, 2, 3 and 4 agents took a
median 3.8, 5.1, 5.5 and 6.1 ms (about 0.8 ms per extra agent, one search each, then fused).

Tokens the model is shown per turn, B answering questions about what A noted (`context_cost.py`,
characters / 4, last 10 turns):

| turns | whole history | B alone | `search_scope="graph"` | `refs=["A"]` |
|---|---|---|---|---|
| 100 | 1553 | 500 | 546 | 531 |
| 400 | 5378 | 502 | 549 | 533 |

The context stays flat as the conversation grows; the history grows linearly. Graph search adds
about 47 tokens and a ref about 31 on this data. `send()` median, dummy model: at 100 turns 7.7 ms
alone, 9.7 ms with graph search, 8.8 ms with a ref; at 400 turns 12.7, 19.3 and 16.7 ms. So the
extra cost is a few milliseconds and it grows with the size of the shared graph, which a real model
call (hundreds of milliseconds and up) hides. The history sizes are a model of a plain chat loop
(fixed prompt plus every earlier turn in full), not a measured run of one.

### Decisions

1. **Tool calls on recovery and replay (decided).** The user marks which tools have effects (a
   payment, an email). A marked tool is never called again: recovery and replay use its journaled
   result, so no effect runs twice and replay equality holds. An unmarked tool is read-only and is
   called again. An unmarked tool that does have effects is the user's mistake; the documentation
   says so. (Confirmed by the user after review: no "safe" default for tools of unknown kind.)
2. **Default episode name (decided).** The default is derived from the workflow and agent names, so
   it is stable across restarts; a finished episode is not resumed, so a rerun starts a new one.
   Two different episodes with the same agents need explicit names.
3. **Encryption at rest** is on the roadmap, not in phase 6. The journal format will carry a
   version and a key-source hook so it can be added without a format break.

## Roadmap (not scheduled)

- **Encryption at rest.** Durable memory encrypted so a stolen file (backup, disk image, copy)
  cannot be read, and one workflow's file cannot be opened by another.
  Outline: the whole store is encrypted, not only the text, because the full-text index and the
  vector embeddings leak content. Decrypt into memory at startup (search keeps working on the
  in-memory copy); on disk keep only an encrypted append-only journal and an encrypted snapshot
  (AES-256-GCM); per-workflow keys derived from a master key (HKDF with the workflow name). The
  master key comes from a pluggable source: the OS keychain (optional `keyring`), an environment
  variable, and later AgentOS or a KMS releasing it only to the running agent. Never fall back to
  plaintext silently.
  Limits to document: the whole store must fit in memory and startup grows with its size; while
  the key is readable by the user's own account, encryption protects the file, not a compromised
  account or process. Only an external key holder (AgentOS, KMS) closes that gap.
  Depends on the durable store with journal and resume (phase 6 work).

## Measured in phase 1b

Apple M1, file database, `benchmarks/retrieval_eval.py`. 24 hand-written questions, worded
differently from their facts, with no node topics or summaries (worst case). A smoke test, not a
general quality measure.

| 24 reworded questions, 120 turns | recall@1 | recall@3 |
|---|---|---|
| Keyword only | 0% | 0% |
| Vector only | 88% | 92% |
| Combined | 79% | 92% |

- On 60 look-alike records asked for by reference code, all three scored 100% at rank 1.
- Combined ranks the right node first less often than vector alone on reworded questions. The
  fusion weighting is not tuned; revisit with a larger question set.
- The quantized and full-precision models gave the same scores.
- Embedding a question: about 3 ms median. Search: about 5 ms (120 turns), 8 ms (about 2,000
  turns), and 15 ms median / 22 ms p95 while messages were being indexed.

## Streaming, early return and the recall failsafe (phase 4, implemented)

Code: `motif_ai/core/streaming.py` (`StreamSplitter`, `StreamedReply`), `AgentMemory` (`begin_early`,
`complete_early`, `recall_turn`), `Workflow` (`send`, `send_async`, `stream`, `stream_async`),
`LLM.stream_chat`, `LLMPool.stream_chat`, `AgentNode.stream_execute`.

- **Streaming API.** `stream_chat(messages)` streams a full message list (the older `stream(prompt,
  context)` is unchanged). `supports_streaming` says whether it really streams: an `LLM` with an
  endpoint does; `CustomLLM` and stubs do not and keep the whole-reply path. `LLMPool` falls back to
  the next candidate only if one fails **before** it has produced any text; after that the error is
  raised, because a second model would repeat or contradict what was already sent. (The old
  `stream()` restarted the reply on the next candidate; it follows the same rule now.)
- **Splitter.** Reads the stream chunk by chunk and releases the text the user should see, holding
  back only what could still become a `<motif_state>` or `<motif_recall>` tag (and a code fence
  right before the block). For any reply and any chunking it gives the same visible text as
  `parse_reply` (tested on thousands of random replies). Text after the state block is not shown.
  A fence opened just to wrap the block is dropped if the fences so far balance; an answer with an
  unbalanced fence can be misjudged.
- **Early return.** With a model that streams, `send()` returns as soon as the state block starts.
  A reader thread collects the rest. The turn's node exists at once as a provisional node (an
  excerpt of the reply) and the user's message is stored; when the block has arrived the node gets a
  second version with the model's own content and the assistant message is stored. The agent's next
  call (and `get_history`, `close`) waits for a block that is still arriving, up to
  `block_wait_timeout` (15 s); after that the provisional node stands. `remember` and
  `get_memory_state` do not wait: a remembered value counts at once, joins the graph when the turn
  is complete, and is not overwritten by the block; `get_memory_state` shows what is known so far.
  Reads add the commits not yet written to what is stored, instead of writing them first.
  Background embedding has a bounded queue (`embedding_queue_size`); a commit never waits for
  room, and what does not fit is read back from storage when the queue has drained.
  `embedding_status()` reports it.
  The async calls do storage and search work in a thread, and maintenance writes without holding
  the agent's lock. `send()` and `remember()` still wait for the journal: that is what makes a
  turn survive a crash.
  A pinned value stored with `remember` is not a turn: its node takes no place among the hot nodes
  and is not the branch head, and it is folded into a later turn's node by maintenance. A reference
  to an agent covers its newest turn and the values remembered since. If the block
  never comes (a dropped connection, no block), the node stays provisional and the raw reply
  received is stored. Reader threads are not daemon threads, so at exit Python waits for them and
  the block is stored before the memory store closes.
  `MemoryConfig.early_return=False` turns it off (the whole reply is awaited).
  Not used: for models that do not stream, and for agents with tools (they wait for the whole reply).
- **`Workflow.stream()` / `stream_async()`** yield the visible reply as it is written, never the
  state block. The sync generator returns the final `Message` (`StopIteration.value`); the async
  generator yields text only. A model that cannot stream yields the whole reply once. If the
  caller stops reading early the turn is still stored when the reply has been read.
- **Observability.** `AgentCallEnd` is emitted when the reply is returned; the new
  `AgentStateStored` event when the state block has been stored (`latency_s`, `usable`, `recalled`).
- **Recall failsafe** (`StateProtocolConfig.recall`, on by default). A model that finds its notes
  lack something the user told it earlier starts its reply with
  `<motif_recall>query</motif_recall>`. Only the opening of a reply is inspected, so a normal reply
  is held back by at most a few characters. The SDK stops reading, searches memory for the query
  (same similarity floor), and repeats the call once with the new notes added; if the search finds
  nothing new the repeat says "no further notes were found, answer with what you have". A request
  in the repeat is ignored (at most one retry). The user never sees the tag; the query is stored as
  a `recall` message. It works with streaming and without, with `send` and `send_async`.
  **The request has to be in the end-of-context reminder.** The instruction in the system prompt
  alone was ignored (see "Measured in phase 4"). The wording matters and differs by model.

## Measured in phase 3

`benchmarks/state_protocol_compliance.py`, OpenAI models, synthetic conversations, one run each.
Small samples (11 turns for compliance, 6 facts for recall): they show direction, not precision.

**Format compliance** (usable state blocks, out of 11 turns):

| Model | Instruction only | With the reminder |
|---|---|---|
| gpt-4.1-mini | 2 to 3 | 11 (final build), 10 to 11 |
| gpt-4o-mini | 4 | 11 (final build), 8 to 11 |
| gpt-5.4-mini | 8 | 10 to 11 |
| gpt-4.1 | 7 | 9 to 11 |

Models skipped the block mostly on short, conversational replies, including the "please remember"
turn, so values were not pinned. A stronger wording of the instruction alone did not help (0 of 11).
With the reminder, every "remember" request was pinned and requested JSON stayed valid, and no tag
reached the user. A missed block still gives a provisional node.

**Recall** (6 facts, 20 filler turns, differently worded questions; gpt-4.1-mini and gpt-4o-mini):
memory on 5 of 6 on both; full history 6 of 6 and 5 of 6. No model said it lacked information. The
memory-on miss on both was the same fact ("Who has to sign off on big orders?", answer: Priya), whose
question has only 0.43 similarity to the fact and was below the 0.55 floor, so it was not retrieved.
Context sent per call: about 2.0 to 2.4 thousand characters with memory on, against 2.9 to 5.7
thousand with full history (and growing; the last call 2.5 against 5.5 and 9.9 thousand).

**Latency.** Per call, memory on was slower in this test (median 1.5 s against 0.7 s for
gpt-4.1-mini; 1.4 s against 0.9 s for gpt-4o-mini), although the input was smaller: the model now
writes the state block after its answer, and output tokens dominate the time. This is the cost that
the early return of phase 4 is meant to hide, by handing the reply to the caller as soon as the block
starts.

**Matched comparison** (memory on against full history). gpt-4.1-mini, 3 conversation pairs of 40
turns, the same user turns in both modes, run side by side at the same time, an even mix of short
(about 32 tokens), medium (about 95) and long (about 385) replies, six facts early and six recall
questions at the end. Streamed, so the end of the visible reply (where the state block starts) was
timed as well as the end of the whole reply. Token counts are exact (`o200k_base`) for message text.
One model, one network, small samples: an estimate, not a guarantee. The script was a one-off and
is not in the repository.

| Turns | Input tokens, memory on | Input tokens, full history | Saved |
|---|---|---|---|
| 1-10 | 701 | 1,000 | 30% |
| 11-20 | 936 | 2,561 | 63% |
| 21-30 | 1,043 | 4,340 | 76% |
| 31-40 | 1,030 | 5,923 | 83% |

Per 40-turn conversation: input 37,101 tokens against 138,242 (saved 101,141, 73%); output 8,645
against 6,011 (the state blocks add 2,633, about 66 per turn). Net saving 68% if input and output
tokens cost the same, 56% if output costs four times as much. The memory-on input levels off at about
1,000 tokens per call while full history keeps growing, so the saving grows with length (not measured
beyond 40 turns). Break-even is about turn 15 when replies are short (see the earlier 60-turn run:
the instruction and reminder cost about 200 tokens per call).

Latency per call, difference in means against full history:

| Turns | Memory on, whole reply | Memory on, reply ends where the block starts |
|---|---|---|
| 1-10 | +0.38 s (+18%) | -0.39 s (-18%) |
| 11-20 | +0.87 s (+53%) | -0.07 s (-4%) |
| 21-30 | +0.52 s (+25%) | -0.32 s (-15%) |
| 31-40 | +0.76 s (+38%) | -0.23 s (-11%) |

Today (whole reply) memory on is about 0.6 s slower per call, about 33%, because the model also
writes the block. With the early return of phase 4 it would be about 0.25 s faster, about 12%,
because the input is smaller. The second column is modelled from the stream, not built, and the
smaller differences are within the noise. By reply length (whole reply against full history; reply
ends where the block starts): short 1.73 s against 0.86 s (0.78 s); medium 2.31 s against 1.43 s
(1.43 s); long 4.49 s against 4.22 s (3.53 s). The block is a fixed cost, so it hurts short replies
most and the early-return gain is largest for long ones.

Quality: recall 18 of 18 with memory on, 15 of 18 with full history (it lost facts in the long
context); 129 of 138 state blocks usable (93%), the rest became provisional nodes.

**Similarity floor** on the six benchmark facts against 20 filler turns:

| Floor | Facts found | Filler turns above the floor |
|---|---|---|
| 0.55 | 5 of 6 | 12% |
| 0.50 | 5 of 6 | 35% |
| 0.45 | 5 of 6 | 63% |
| 0.40 (default) | 6 of 6 | 88% |

With the default floor of 0.40, rerun on both models: 6 of 6 facts answered correctly, none said it
lacked information, and the context stayed at about 2.1 to 2.5 thousand characters per call.

At most `retrieval_limit` (3) notes are added whatever the floor, so a low floor costs up to about
150 tokens per turn. The default is 0.40 because losing a fact is worse than spending those tokens.
The recall failsafe of phase 4 remains the second line for what the floor still misses.

## Measured in phase 4

OpenAI models, synthetic conversations, one run each; small samples, so direction rather than
precision. Scripts were one-offs and are not in the repository.

**Early return, real (not modelled).** gpt-4.1-mini, 3 matched pairs of 40 turns, an even mix of
short, medium and long replies, `Workflow.send()` with memory on against memory off (full history),
run side by side. Time until `send()` returns, with a 3-second pause between turns (a person
reading and typing):

| Turns | Memory on | Full history | Difference | Input tokens on / full / saved |
|---|---|---|---|---|
| 1-10 | 2.29 s | 2.36 s | -3% | 827 / 968 / 15% |
| 11-20 | 1.68 s | 2.35 s | -29% | 1,001 / 2,558 / 61% |
| 21-30 | 1.94 s | 2.25 s | -14% | 1,133 / 4,373 / 74% |
| 31-40 | 2.16 s | 2.78 s | -22% | 1,137 / 5,953 / 81% |

Over the whole run: 2.02 s against 2.44 s per call (-17%), medians 1.36 s against 1.54 s. By reply
length: short -7%, medium -13%, long -21%. The state block arrived on average 0.72 s after `send()`
returned, hidden by the pause. Recall: 17 of 18 with memory, 12 of 18 with full history.
127 of 138 blocks were usable; 11 nodes of 138 stayed provisional. No recall requests were made in
ordinary use (0 of 138 turns).

**Back to back, without a pause, the early return gains nothing for the same agent.** The next call
first waits for the previous block (by design, so that it sees the finished node): memory on was
then 27% slower per call than full history (2.61 s against 2.05 s; short replies +88%, long +4%).
The block takes about 0.7 s to arrive after the reply, so any pause longer than that hides it.
Calls to different agents in turn do not wait for each other. A workflow that calls one agent in a
tight loop pays the cost of the state block.

**Recall failsafe**, with the facts only in storage (pinned values and old notes cleared from the
agent's working memory, pre-retrieval off), six facts, six questions, either plain or mentioning
that the user said it earlier. gpt-4.1-mini, correct answers:

| | Plain question | "Earlier I told you..." |
|---|---|---|
| Failsafe off | 1 of 6 (told the user it lacked information 5 of 6 times) | 0 of 6 (6 of 6 said it lacked information) |
| Failsafe on, the instruction in the system prompt only | 0 requests made | 0 requests made |
| Failsafe on, request in the reminder (final wording) | 2 of 6 | 5 of 6 |

- The request must be in the end-of-context reminder; in the system prompt alone neither model
  asked once. This is the same finding as for the state block.
- The wording matters, and differs by model. A loose wording made gpt-4o-mini ask in 8 of 36
  ordinary turns, a strict one stopped gpt-4.1-mini from asking at all. The final wording (ask only
  for something the user told you earlier, otherwise just answer) asked in 0 of 36 ordinary turns on
  gpt-4.1-mini and 1 of 36 on gpt-4o-mini, and on gpt-4o-mini found the fact in 5 of 6 plain and 6 of
  6 "earlier" questions. Each false alarm costs one extra model call.
- A model that does not know it was told something cannot ask for it, so plain questions depend on
  pre-retrieval (floor 0.40); the failsafe mainly catches questions that point back.
- The reminder is now longer (the state block and recall sentences), adding to the fixed cost of
  about 200 tokens per call that appears from the first turn.

## Measured in phase 5

OpenAI models, synthetic conversations; small samples (direction, not precision). The scripts were
one-offs and are not in the repository.

**No fact is lost.** The gate: six facts told in the first six turns, then 40 filler turns (enough
for the nodes holding the facts to be folded into the archive), then six plain questions and six
"earlier I told you..." questions, with maintenance off and on, two trials each, on gpt-4.1-mini
and gpt-4o-mini. Run twice (the second time after the latency changes). Correct answers out of 48 per
model (maintenance off, on): first run gpt-4.1-mini 22, 24 and gpt-4o-mini 22, 24; second run
gpt-4.1-mini 24, 24 and gpt-4o-mini 21, 23. With maintenance on the score was never lower than
with it off. At the end 12 to 17 of 46 nodes had been merged away. The likely reason it is
sometimes better: 46 near-identical filler nodes crowd the search results and push a fact's node
out of the few retrieved; after merging there are fewer look-alikes. Randomised tests (12
conversations of 20 to 50 turns, with random pinned, unpinned and removed variables and beliefs)
check after every pass that the state is unchanged, no turn is orphaned, the in-memory graph
equals storage, there is no cycle, every merged node leads to a live node, and every user message
is still found by search.

**Latency.** The SDK's own cost per `send()` with an instant model and the real embedder, 400 turns:
median 8.9 ms with maintenance off and 9.1 ms with the daemon waking every 10 ms (a pass on nearly
every turn); p95 and p99 the same. A first version, before maintenance learned to yield to sends,
doubled it (17.4 ms median) because the daemon's writes contended with the foreground search on the
single in-memory connection. In a non-stop burst that forces passes (far behind) the cost is about
+1 ms median, +1 to +3 ms at the 95th percentile. With a real model, 3 matched pairs of 46 turns and
a 1 s pause: `send()` mean 1.94 s off, 1.98 s on; median 1.36 s off, 1.32 s on. The tail differs
between runs (API stalls), so the real-model comparison shows no change rather than a precise number.

## Prompt order and the provider's prompt cache (measured, gpt-4.1-mini)

The system prompt is the role, then the memory (changes every turn), then the state instruction.
Only the role is the same from turn to turn. `benchmarks/prompt_order.py` compared this with the
instruction placed before the memory (about 250 tokens more of stable prefix), with a role prompt
long enough to cache (about 2,050 prompt tokens per call): cached share 6% against 6%, `send()`
median 1.95 s against 1.93 s, usable state blocks 17/18 against 16/18. No gain, so the order is
unchanged. Direct calls showed the provider does cache: an identical 2,100-token prompt was 90%
cached from the second call, and a 2,400-token role prompt with a short changing tail was 90%
cached. But a shared prefix of about 1,450 tokens followed by 100 or more changing tokens was not
cached at all (0 of 4 calls), and the SDK's own long-role run showed none either. So caching
depends on how long the shared prefix is compared with the part that changes, and the memory text
changes every turn. A benefit is only likely with role prompts of 2,000 tokens or more, and then it
comes from the role prompt alone, with no reordering. Not tested: other providers, other models,
and `cache_control` markers for Anthropic models, which this SDK does not set.

## Latency and accuracy review (after phase 6; measured)

**Where a `send()` goes (dummy model, 700 turns, Apple M1).** About 16 ms, of which retrieval was
about 97%: one SQL query per matched message to find its node (about 64 a search, 10 ms), about 160
node reads (3.6 ms), the query embedding (5 ms, ONNX) and the vector and keyword searches (2 to 3
ms). Fixed: matched turns are now looked up in one query per conversation
(`SQLiteBackend.node_ids_for_turns`, same answers, checked against the one-at-a-time lookup on
random data), and `send_async` runs `prepare()` off the event loop. A 700-turn `send()` went from
16.2 to 11.3 ms. What remains is the embedding and SQLite, which are already native code.

**Rust or C.** The profile does not support it: no Python loop is left that dominates. The time is
in ONNX (C++) and SQLite (C) calls, and in round trips, which batching removed. A native rewrite
of the remaining Python glue would save well under a millisecond a turn against a model call of
hundreds of milliseconds, and would add a build step for every platform. Revisit only if a profile
at a much larger graph shows a Python loop at the top.

**State block (gpt-4.1-mini, `benchmarks/state_block_cost.py`, 2 runs of 33 calls).** The block is
about 72% of each reply by characters and the reply is about 99 output tokens. Tightening the
limits (summary 250, 6 changes, shorter values) changed nothing (100 tokens, 1.73 s against 1.82 s,
usable blocks 62/64 against 63/66, facts recalled 9/12 against 10/12): the model's blocks are
already inside the limits, so limits only cut overshoots. Shortening the block means a terser
instruction, which risks the summary that holds the facts; not done. With streaming and early
return the block is written after `send()` has returned, so most of its time is hidden.

**Recall (`benchmarks/state_protocol_compliance.py`, one run, 6 facts).** Memory on: 5/6; memory
off (full history): 6/6. The miss was "Who has to sign off on big orders?" against "Priya approves
all purchases above 500 euros." (the model answered that it did not know instead of asking for a
search). The same pair is one of two misses (22/24 at rank 3) in the offline set of 24 questions,
and a deeper cut does not find them: recall stays at 22/24 from 3 to 12 notes. The reworded question and the
fact share almost no words and `bge-small` places them at cosine 0.43, below unrelated filler
(about 0.52). So raising `retrieval_limit` would cost tokens for nothing. Search stays what it is; recall is
guaranteed by the ledger (next section). A larger embedding model would still improve what
search finds beyond the ledger's limit; it could not be downloaded in the environment this review
ran in, so it is not measured.
Per call the memory-on run took 1.52 s against 0.79 s for full history: with only 26 short turns the
history is small and the state block costs about 100 output tokens a turn. The memory pays off as the
conversation grows (about 500 tokens a turn against a history that grows without bound, phase 6c).

**Not done, on purpose.** Parallel agents in `Episode` (depends on how agents are deployed), starting
the model call before retrieval finishes (changes the prompt, so it can change the answer),
reordering the prompt for the provider cache (no gain, above), and tuning the recall wording on six
questions (the wording is model-specific, see phase 4).

## Recall guarantee: the ledger (measured)

**Requirement.** An agent that says it does not know something the user told it earlier is not
useful, so recall must not depend on a search ranking the right note high enough. A similarity
search cannot promise that: with the bundled `bge-small`, a reworded question and its fact can sit
below unrelated filler (cosine 0.43 against 0.52), and a deeper cut does not help (22/24 at 3 to 12
notes).

**Design.** Every prompt carries a ledger: everything the user said in the conversation, word for
word, oldest first (`MemoryConfig(ledger_tokens=6000)`, about 300 statements; `0` turns it off). It
is built from the stored messages of the agent's current conversation (loaded again on resume), so
it does not depend on the model's summaries, the embedder or the search. The current input is not
in it. It grows only at its end, so it sits before the notes that change each turn (which also
keeps the prefix of the prompt stable). Retrieval, notes and the recall failsafe stay as they are;
the ledger is the floor under them.

**Where the guarantee stops.** The ledger is complete while the user's statements fit
`ledger_tokens` and each is at most 2000 characters. Past that the newest statements are kept,
`AgentMemory.ledger_complete` becomes `False` and one warning is logged; recall of what was left
out rests on search and the failsafe again. Raise `ledger_tokens` for long conversations (a model
with a 128k window can take 20,000). It covers what *this agent's user* said; facts that only
another agent knows come through refs or `search_scope="graph"`, which are searches. A fact the
user gave that the agent later contradicts is a question of the model's reading, not of storage.

**Measured (gpt-4.1-mini, `benchmarks/recall_eval.py`, 24 facts among 120 turns, notes with no
facts in them, the production similarity cut, 2 runs each).**

| | right | said it lacks the information | asked for notes | context | call |
|---|---|---|---|---|---|
| search only (`ledger_tokens=0`) | 20/24, 20/24 | 1, 2 | 4, 4 | 2.9k chars | 2.39 s, 1.83 s |
| ledger (default) | 24/24, 24/24 | 0, 0 | 0, 0 | 7.8k chars | 2.03 s, 1.74 s |

Search alone missed the same four questions both times (SQL version, who signs off orders, where
slides cannot be shown, why the copies failed); two of them ended in an empty reply after the model
asked for notes. The ledger found all of them. The call time is within the noise between runs; the
price is about 5,000 more characters (1,300 tokens) at 120 turns, growing by about 15 tokens per
turn until the limit. A 400-turn `send()` with a dummy model stayed at about 10 ms.

## Known limits

- Search does not wait for pending writes or embeddings.
- Measured with the real model (Apple M1, fake LLM): the first send takes about 1.4 s because the
  store and model are created then; later turns add about 20 ms median (48 ms p95) while messages are
  being indexed, of which the search before the call is about 15 ms. This sits on the critical path
  of every turn.
- A fixed similarity floor cannot separate everything. On the 24-question set, 0.55 kept 92% of
  relevant notes and let through 14% of unrelated filler turns; 0.6 kept 83% and let through 2%. A
  vague, generic question ("Tell me about the weather") sits close to other generic requests and
  can retrieve unrelated notes (at most `retrieval_limit`, each costing about 40 tokens).
- Tool-use calls wait for the whole reply; the state block is only read from the final reply.
- Early return needs a model that streams (`LLM` with an endpoint, or an `LLMPool` with one);
  `CustomLLM` and stubs wait for the whole reply. Text after the state block is not shown, and
  the handling of a code fence around the block assumes the fences in the answer are balanced.
- Whether a model asks for notes, and how often it asks needlessly, depends on the model and the
  wording of the reminder; `StateProtocolConfig.reminder` can be changed, and `recall=False` turns
  the failsafe off.
- Calls to the same agent with no pause between them wait for the previous state block (see
  "Measured in phase 4")
- Maintenance covers the current conversation of each agent in the running process. It does not
  look at older conversations, and it does nothing for state held by AgentOS. A merge keeps the
  child's rolling summary, so a fact is in the notes only if the model kept it in its summary or in
  a belief or variable; a merge also leaves faded beliefs out. The raw messages stay stored and
  searchable, and a retrieved note quotes the messages that matched.
- Merging never deletes anything, so the store (in memory) keeps growing with the conversation; the
  live graph, and what is sent, do not.
- A value set only in a state block or through the API is found by keyword, not by vector.
- One `MemoryStore` per database file (enforced by a lock on the journal). With the default
  `fsync="never"` a crash of the process loses nothing a caller was told about, but a loss of power
  can lose the last turns not yet flushed by the operating system; `fsync="commit"` closes that gap
  at about 0.4 ms per `send()` (on macOS `fsync` does not flush the drive's own cache, `F_FULLFSYNC` would, as with SQLite's default; not used). The journal and the database are not encrypted (roadmap).
- Tool results are stored twice at most: once as the tool message, and arguments in a small
  request record. A tool that has effects and no recorded result is never repeated on a guess.
- Linux support is not complete: `sqlite-vec` and `onnxruntime` publish no musl (Alpine) packages
  on PyPI, so installation is expected to fail there. How to cover Alpine is undecided.
- macOS: verified natively (no Docker) on Apple Silicon, python.org 3.12 and Homebrew 3.13, with
  the network blocked. The `sqlite-vec` library files need macOS 14 (Apple Silicon) or 15 (Intel)
  although their package tags claim 11; `onnxruntime` needs 13.4. On older systems install may
  succeed and vector search fail to start (an error with `require_vectors=True`). Intel and older
  macOS are being tested by `.github/workflows/macos-compat-spike.yml`; hosted runners older than
  macOS 14 no longer exist, so macOS 13 stays untested. Python 3.10 or newer is required.
- Database files created by phase 1 have the old schema; recreate them (no migration).

