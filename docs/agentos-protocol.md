# AgentOS protocol, v1 (experimental)

motif-ai can keep its state and compute embeddings through an external service instead of its local SQLite file and bundled
model. Any server that implements the two gRPC services below can be used, and the SDK works without one.

**Stability.** `v1` is experimental. Field numbers and RPC names that exist will not be changed or reused within `v1`; new
optional fields and RPCs may be added. A breaking change is published as `v2`, served next to `v1`.

| File | Service | Purpose |
|---|---|---|
| `motif_ai/agentos/v1/memory.proto` | `MemoryService` | conversations, state nodes, keyword and vector search |
| `motif_ai/agentos/v1/embedder.proto` | `EmbedderService` | chunking and embedding |

## Selecting a service

| Variable | Meaning |
|---|---|
| `MOTIF_AGENTOS_STATE_DB_BACKEND` | URL of a `MemoryService` |
| `MOTIF_AGENTOS_EMBEDDER_BACKEND` | URL of an `EmbedderService` |
| `MOTIF_AGENTOS_API_KEY` | sent with every call as the `x-api-key` header; refused on a plaintext channel |
| `MOTIF_AGENTOS_CA_FILE` | CA certificate for verifying the server |
| `MOTIF_AGENTOS_ALLOW_INSECURE` | `1` allows plaintext `grpc://`, for local development only |
| `MOTIF_AGENTOS_TIMEOUT` | seconds per call, default 10 |

`grpcs://host:port` or `host:port` uses TLS. An explicit argument in code wins over the variable. A variable that is set but
unreachable raises `MemoryStoreError`: there is no silent fallback to local storage.

## What a server must do

- **`Describe`** at start-up returns `api_version = "v1"` and whether vectors are supported.
- **`Write`** stores the nodes and the turn's messages atomically. The SDK assigns `seq` and `version`; repeating a write of
  the same `(workflow_id, node_id, version)` must be harmless.
- **Messages** are stored verbatim with their `role` (`user`, `assistant`, `assistant_partial`, `tool_request`, `tool_call`,
  `tool`, `recall`, `episode_tag`, and the markers `conversation_start`, `turn_attempt`, `turn_failed`).
- **Search** is keyword search, best first; vector search is optional and must never mix vectors of different
  `(model_id, model_version, dimension)`.
- **Embedder:** `Describe` reports the model identity and dimension; `EmbedQuery` can sit on the path of a call, so it must
  answer well inside the SDK's `vector_timeout` (150 ms by default). Servers must be thread-safe.
- **Deadlines and retries:** every call has a deadline; the SDK does not retry. A failed background write is reported by the
  next `flush()` or `close()`.

## Observability and MCP

Traces are exported as OpenTelemetry over OTLP (`OTLPHook`), with GenAI attributes; prompt and reply text only when
`previews=True`. A workflow can be served as an MCP server (`WorkflowMCPServer`, stdio or SSE). Both follow open standards.

See `docs/design/agent-memory.md` for how the SDK uses these services.
