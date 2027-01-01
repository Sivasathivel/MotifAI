# MotifAI

[![CI](https://github.com/Sivasathivel/MotifAI/actions/workflows/ci.yml/badge.svg)](https://github.com/Sivasathivel/MotifAI/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/motif-ai)](https://pypi.org/project/motif-ai/)
[![Python versions](https://img.shields.io/pypi/pyversions/motif-ai)](https://pypi.org/project/motif-ai/)
[![License](https://img.shields.io/badge/license-ELv2-blue)](LICENSE)

**Python SDK for multi-agent LLM workflows** — MARL episode loop, cost-aware LLM pool routing, OTEL observability, and graph-based agent memory.

> **Formerly `choreo-mini`.** Renamed to MotifAI in v0.3.0 — install with `pip install motif-ai` and `import motif_ai`.

---

## What MotifAI does

- **Agent memory:** a state graph, a ledger of what the user said, pinned facts, and search over older turns, so an agent keeps facts without resending the whole history
- **Epistemic belief state** per agent, with decay over time
- **MARL episode loop** with custom termination
- **Cost-aware LLM pool** with fallback
- **Observability:** OpenTelemetry traces (OTLP over gRPC or HTTP), token counts, and replay-ready logs
- **MCP:** serve a workflow as an MCP server, and call MCP tools from agents
- **Any OpenAI-compatible endpoint**
- **Runtime & CLI:** run, inspect, replay, evaluate, serve and deploy your workflows with the `motif-ai` command — every model call, tool call and state change recorded

---

## Headline demo — CUSMA / USMCA multi-party negotiation

Three AI agents — USA, Canada, Mexico — negotiate a trade agreement in real time. Each country runs its own `Workflow`, calls a real LLM, and signals when it has achieved its goals. The episode ends asymmetrically: **USA stops when it has secured the lion's share; Canada and Mexico stop when core interests are protected OR trade diversification makes further concessions irrelevant.**

```bash
pip install motif-ai openai
export OPENAI_API_KEY=sk-...
python examples/cusma_negotiation.py
```

Without a key the demo runs on scripted replies. Each negotiator keeps its own memory (no manual history trimming, red lines pinned), and with `MOTIF_AI_DATA_DIR=./state` a stopped negotiation carries on at the round it stopped in. These features are on the `dev` branch and not yet on PyPI, so [install from source](#quick-start-from-source) to use them.

Abridged terminal output (3 rounds):

```
╔══════════════════════════════════════════════════════════════════════╗
║           CUSMA / USMCA  —  Multi-Agent Trade Negotiation            ║
║    Powered by motif-ai  ·  Multi-Agent Reinforcement Learning     ║
╚══════════════════════════════════════════════════════════════════════╝

── Round 1 of 8 ──────────────────────────────────────────────────────

🇺🇸  USA
  Automotive tariffs: Demand immediate zero tariffs. ...
  READY_TO_STOP: NO
  STOP_REASON: We have not yet secured dairy access or energy pricing.

🇨🇦  Canada
  Supply management is constitutionally protected and politically untouchable...
  READY_TO_STOP: NO

🇲🇽  Mexico
  A flat $16/hr floor is economically incoherent in Mexico. GAGI-adjusted
  productivity benchmarks by sector are the only fair metric...
  READY_TO_STOP: NO

── Round 3 of 8 ──────────────────────────────────────────────────────

🇺🇸  USA   ✓ DONE  "The United States has secured the lion's share —
                    dairy access, zero tariffs, wage floors, and digital
                    openness — America First has delivered."

🇨🇦  Canada ✓ DONE  "Core interests protected, trade diversification makes
                     further CUSMA concessions unnecessary."

🇲🇽  Mexico ✓ DONE  "Agricultural sovereignty protected, CATL battery
                     ruling secured. CUSMA is now one of three major trade
                     corridors rather than a dependency."

◈ All parties satisfied — negotiation concluded after round 3
```

Each party stops for a **different reason**. No Nash equilibrium required.

---

## Benchmarks: `main` (0.3.0) against `dev`

Three negotiators, each turn carrying the other two parties' offers. Three facts are planted in round 1 and asked for after the last round. Measured on an Apple M1 in December 2026.

```bash
python3 benchmarks/cusma_compare.py                              # scripted model, no key
OPENAI_API_KEY=... python3 benchmarks/cusma_compare.py --live    # real model
```

**Scripted model**, so only the framework is measured. Tokens are estimated as characters / 4. A fact counts as available when it is in what the model was sent.

| | `main`, full history | `dev`, memory | `dev`, memory + pinned facts |
|---|---|---|---|
| **8 rounds:** input tokens per call, last round | 20,178 | 8,555 | 14,237 |
| Total input tokens | 243,916 | 142,578 | 238,798 |
| **24 rounds:** input tokens per call, last round | 65,956 | 11,103 | 17,004 |
| Total input tokens | 2,378,506 | 657,203 | 1,031,740 |
| SDK time per `send()` (median, 8 / 24 rounds) | under 0.1 ms | 17 / 17 ms | 34 / 18 ms |
| Fact from the agent's own input (8 / 24 rounds) | 3 / 3 of 3 | 3 / 3 of 3 | 3 / 3 of 3 |
| Fact at the end of another party's offer | 3 of 3 | **0 of 3** | 3 of 3 |
| Fact the agent said itself | 3 of 3 | **0 of 3** | 3 of 3 |

* **Memory alone loses facts here.** The ledger keeps the first 2,000 characters of each input, and the agent's own replies survive only as far as its notes record them.
* **Pinning facts keeps them.** The demo's `pin_facts` calls `wf.remember()` for every figure and identifier the agent is told or says. It is application code: facts written only in words are not caught.
* Pinned values are in every prompt, so they cost tokens: with them, total input falls by 2% over 8 rounds and 57% over 24 (42% and 72% without). The scripted replies repeat, so a real conversation, with more distinct figures, would pin more.
* Most of the time per `send()` is the search made before the model call. `MemoryConfig(pre_retrieval=False)` brings it to about 1 ms, but memory alone then loses the fact from the agent's own input over 24 rounds.
* When the process is killed in round 2 of 3 and run again, `dev` makes the 9 model calls needed; `main` makes 14.

**Real model (`gpt-4.1-mini`)**, same settings, one run of each:

| | `main`, full history | `dev`, memory | `dev`, memory + pinned facts |
|---|---|---|---|
| Total input tokens, 8 / 16 rounds | 89,634 / 408,202 | 78,252 / 250,018 | 80,406 / 274,177 |
| Total output tokens, 8 / 16 rounds | 8,696 / 18,971 | 11,920 / 21,792 | 12,354 / 24,392 |
| Median time per `send()`, 8 / 16 rounds | 3.3 / 3.7 s | 3.1 / 3.0 s | 2.9 / 3.0 s |
| Fact from the agent's own input, 8 / 16 rounds | 3 / 3 of 3 | 3 / 3 of 3 | 3 / 3 of 3 |
| Fact at the end of another party's offer | 3 / 3 of 3 | **2 / 0** of 3 | 3 / 3 of 3 |
| Fact the agent said itself | 3 / 3 of 3 | **0 / 0** of 3 | 3 / 3 of 3 |

Output is higher with memory because the model writes a state block with every reply. Times vary between runs by as much as the differences shown. In an earlier run with pins, one of nine facts at 16 rounds was in the prompt but answered wrongly, so these figures are not a guarantee.

---

## Installation

```bash
pip install motif-ai
```

Requires Python 3.10 or newer (on macOS, Apple's built-in Python 3.9 is too old; use python.org or Homebrew).
Runs natively on Linux and macOS without Docker; Windows is not a supported target yet. Verified on Linux
(glibc — not musl/Alpine) in CI and on macOS (Apple Silicon and Intel, macOS 14 or newer). Vector search
relies on `sqlite-vec` and `onnxruntime`, which publish no musl wheels, so it needs glibc Linux or macOS;
see the compatibility notes in `docs/design/agent-memory.md`.

Everything is installed by default, including OpenTelemetry export and the embedding model used by agent memory. There are no optional extras apart from `dev`.

### The `motif-ai` runtime and CLI

Installing the package also installs the **`motif-ai`** command — the runtime that runs, records and replays your workflows:

```bash
motif-ai run app.py                     # run an application under the runtime
motif-ai runs list                      # recent runs
motif-ai inspect RUN --op ID            # what a run recorded of one op or turn
motif-ai trace RUN                      # timeline of a run
motif-ai eval suite.py                  # check what an application does
motif-ai serve app.py --workflow wf     # serve a workflow as an MCP service
motif-ai deploy plan app.py --ref HEAD  # package a finished run for deployment
```

Every model call, tool call and state change is recorded, so a run can be inspected, replayed deterministically, evaluated and deployed. Run `motif-ai --help` for the full command set.

**Framework conversion** (LangGraph, CrewAI, AutoGen) has been **removed from this SDK** and will live in a separate repository; motif-ai runs your workflows itself. Version 0.3.0 on PyPI still bundled the old converters.

---

## Core concepts

### Workflow subclass

Define agents as instance attributes. No manual state wiring:

```python
from motif_ai import Workflow, AgentNode, LLM

class TradingAdvisor(Workflow):
    def __init__(self, llm):
        super().__init__("trading-advisor")
        self.analyst = AgentNode(self, "Analyst", role="Trade data analyst", llm=llm)
        self.advisor = AgentNode(self, "Advisor", role="Senior policy advisor", llm=llm)

    def advise(self, question: str) -> str:
        analysis = self.send("Analyst", question).content
        return self.send("Advisor", analysis).content
```

### Any OpenAI-compatible endpoint

```python
from motif_ai import LLM, CustomLLM

# OpenAI
llm = LLM(api_key="sk-...", endpoint="https://api.openai.com", model="gpt-4o")

# Anthropic (via OpenAI-compat headers)
llm = LLM(
    endpoint="https://api.anthropic.com",
    model="claude-opus-4-5",
    headers={"x-api-key": "sk-ant-...", "anthropic-version": "2023-06-01"},
)

# Local Ollama
llm = LLM(endpoint="http://localhost:11434", model="llama3.2")

# Groq, Together, vLLM, LM Studio, ...
llm = LLM(api_key="...", endpoint="https://api.groq.com/openai", model="llama-3.3-70b-versatile")

# Any callable — great for tests or rule-based stubs
llm = CustomLLM(lambda prompt, context=None, **kw: f"echo: {prompt}")
```

### Epistemic belief state

Every workflow and agent carries a confidence-weighted belief map:

```python
# record what the workflow has observed
wf.beliefs.observe("canada_dairy_stance", "defensive", confidence=0.9, step=round_)

# per-agent theory-of-mind beliefs
wf.get_agent_belief("Analyst").observe_agent("Advisor", "risk_tolerance", "low", confidence=0.7)

# decay beliefs over time (model information aging)
wf.decay_all_beliefs(factor=0.95)

# snapshot for logging or LLM context injection
print(wf.beliefs.snapshot())
```

### MARL episode loop

Run multi-party experiments where agents observe each other's actions, receive rewards, and update their proposals each round:

```python
from motif_ai import Episode, max_rounds_terminator

def huf_reward(agent_id, action, env, step, trajectory):
    """Your Human Utility Function — score each party's outcome."""
    ...

ep = Episode(
    agents={
        "USA":    usa_wf.propose,
        "Canada": canada_wf.propose,
        "Mexico": mexico_wf.propose,
    },
    reward_fn=huf_reward,
    termination_fn=_all_parties_satisfied,   # custom — each stops for its own reason
    max_rounds=8,
)

trajectory = ep.run()
```

The episode records every round's env snapshot, agent actions, and rewards — ready for policy-update steps or downstream analysis.

**An episode survives a crash or a restart.** It is journaled as it is played (one file per episode name, in a folder the SDK chooses): run the same code again and an unfinished episode carries on at the round it stopped in, and an agent that already acted in that round is not asked again. An agent that goes through `Workflow.send` is answered from its stored reply even when the stop came after the reply was stored but before the episode recorded it, so its model is not called twice for one round. The result is the same as an uninterrupted run. A finished episode is not resumed (running again starts a new one); `ep.reset()` also starts a new one. To make this work:

- The environment must be JSON-serializable (or pass `env_codec=(to_json, from_json)` for a dataclass or other type), and agents must return `str`. Otherwise `EpisodeError` says what to do, or pass `durable=False`.
- The episode's name is the agents' names with their workflows' names (`episode-Canada@canada_workflow+...`); give `name="..."` when two different episodes use the same agents. A name is open in one place at a time.
- Pass `version="..."` and change it when your reward, update or termination rules change: an episode recorded by another version refuses to carry on instead of mixing two sets of rules.
- `reward_fn`, `env_update_fn` and `termination_fn` are supplied again on restart and must depend only on their arguments. An agent that does not use `Workflow.send` is simply run again for an open round, so it must be safe to repeat.
- `Episode.replay("name")` returns the recorded rounds of the last episode (env, actions, rewards) without calling any agent or model.

### LLM pool — cost-aware routing with fallback

`LLMPool` is a drop-in replacement for `llm=` on any `AgentNode`. It routes across multiple backends according to a policy and falls back transparently on failure:

```python
from motif_ai import LLMPool, LLMCandidate

pool = LLMPool(
    candidates=[
        LLMCandidate(llm=local_llm,  name="local-llama",  cost_per_1k_tokens=0.0),
        LLMCandidate(llm=gpt4o_mini, name="gpt-4o-mini",  cost_per_1k_tokens=0.15),
        LLMCandidate(llm=gpt4o,      name="gpt-4o",       cost_per_1k_tokens=2.50),
    ],
    policy="cost_first",   # cost_first | priority | round_robin | reliability
    fallback=True,
)

self.analyst = AgentNode(self, "Analyst", role="...", llm=pool)
```

Four routing policies:

| Policy | Behaviour |
|--------|-----------|
| `cost_first` | Cheapest first; escalate on failure |
| `priority` | Explicit preference order independent of cost |
| `round_robin` | Spread load evenly across equivalent models |
| `reliability` | Adapts at runtime — candidates that fail more are deprioritised |

```python
# inspect routing decisions after a run
for s in pool.stats:
    print(f"{s['name']}  calls={s['calls']}  success_rate={s['success_rate']:.0%}")
```

---

## Observability and tracing

The SDK emits typed events at workflow, episode, pool and LLM boundaries. Pass a hook to any workflow, episode, pool or `LLM` (model requests, streamed or not, and tool calls are reported with token counts). It is instrumentation, not a tracing platform: see [how it compares with Langfuse and LangSmith](docs/observability-comparison.md).

```python
from motif_ai import StdoutHook, JsonFileHook, CompositeHook, OTLPHook

hook = CompositeHook(
    StdoutHook(color=True),                      # coloured terminal output
    JsonFileHook("output/trace.ndjson"),          # NDJSON for offline analysis
    OTLPHook(endpoint="http://localhost:4317"),   # OpenTelemetry Collector
)

wf = MyWorkflow(observability=hook)
ep = Episode(..., observability=hook)
pool = LLMPool(..., observability=hook)
```

Built-in events (all carry `trace_id` / `span_id` in OTEL-compatible hex format):

| Event | When |
|-------|------|
| `AgentCallStart` / `AgentCallEnd` | Agent receives / returns a message |
| `LLMRequestStart` / `LLMRequestEnd` | HTTP call to the LLM endpoint |
| `LLMRetry` | Automatic retry after a transient failure |
| `EpisodeStepStart` / `EpisodeStepEnd` | Each MARL round (with per-agent rewards) |
| `LLMPoolRoute` | Which candidate was selected and why |
| `LLMPoolFallback` | Primary failed; which candidate is next |

Write your own hook in one method:

```python
class MetricsHook:
    def on_event(self, event):
        if isinstance(event, AgentCallEnd):
            metrics.histogram("agent.latency", event.latency_s, tags={"agent": event.agent_name})
```

### Full workflow state snapshot

```python
import json
print(json.dumps(wf.dump(), indent=2))
# {
#   "name": "usa_workflow",
#   "trace_id": "ba2d02fb2955...",
#   "agents": {
#     "USANegotiator": {"calls": 3, "latency_s": 1.42, "history_len": 6}
#   },
#   "beliefs": { ... },
#   "profiling": { ... }
# }
```

---

## Structured exceptions

MotifAI raises typed exceptions so you can handle failures precisely:

```python
from motif_ai import (
    AgentNotFoundError,   # wf.send() called with an unregistered agent name
    AgentRegistrationError,  # duplicate agent added to a workflow
    EpisodeError,         # episode misuse (step after done, etc.)
    LLMError,             # HTTP / API failure with status code and attempt count
    MemoryStoreError,     # agent memory could not be opened or written
)
```

---

## Agent memory

An append-only graph of state nodes linked to raw messages, stored in SQLite, with combined FTS5 keyword search and `sqlite-vec` vector search over a bundled English embedding model. Design and phases: [docs/design/agent-memory.md](docs/design/agent-memory.md).

```python
from motif_ai import MemoryStore, MessageRecord, StateNode

with MemoryStore("agent_state.db") as store:
    node = StateNode("wf", "USA", conversation_id="c1", intent="protect steel producers")
    node.set_state("tariff_floor", 0.1, pinned=True)
    store.commit(nodes=[node],
                 messages=[MessageRecord("wf", "USA", "c1", 0, "user", "The steel duty is 10%.")])
    store.wait_for_embeddings()
    for hit in store.search("wf", "USA", "What tariff applies to metals?"):
        print(hit.node.node_id, hit.sources)
    print(store.current_state("wf", "USA"))
```

The database layer uses [APSW](https://pypi.org/project/apsw/), which brings its own SQLite with FTS5 and extension loading, so it does not depend on how your Python was built. If vector search cannot start, the store raises an error by default; pass `require_vectors=False` to use keyword search only.

### Memory in a workflow

Workflows use this memory by default. Instead of replaying the whole conversation, each agent sends the model a small context: its notes (within a token budget), the last two turns and your input. The model ends each reply with a state block, which the workflow reads and removes before returning the reply. Older notes that match your input are added when relevant, and pinned values are always included.

```python
wf = MyWorkflow()                        # memory is on
wf.send("Analyst", "Our cloud budget cannot exceed 4,000 dollars.")
wf.remember("Analyst", "budget", 4000)   # pinned: shown in every later turn
wf.get_history("Analyst")                # the stored conversation, without state blocks

MyWorkflow(memory=MemoryConfig(token_budget=800, raw_turns=4))   # tune it
MyWorkflow(memory=None)                                          # off: full history, as before
```

Replies come back as soon as the model has finished writing them; the state block that follows is stored a moment later. To show text as it is written, use `wf.stream("Analyst", "...")` (or `async for ... in wf.stream_async(...)`), which yields the reply without the state block. If the model finds its notes lack something you told it earlier, it asks the SDK to look it up and the call is repeated once; you never see this. Streaming needs a model that streams (an `LLM` with an endpoint).

Memory tidies itself, like context compaction but in the background and without calling a model. Each agent keeps `hot_node_cap` hot nodes (3 by default, the newest included); when a node leaves the hot set it is merged into the oldest hot node, by a single background thread shared by all agents of all workflows. Nothing is deleted - the raw messages are never touched and every merged node stays stored - and it never runs inside a `send()`. The agents of a workflow share one state graph by default (`MemoryConfig(graph="agent")` gives each its own). Tune it with `MemoryConfig(maintenance=MaintenanceConfig(...))`, or call `wf.run_maintenance()`. It is not used when AgentOS holds the state.

**Memory survives crashes and restarts.** By default the SDK keeps a workflow's memory in a file of its own (one per workflow name, in a folder only you can use; the SDK chooses the place), and every turn is journaled before `send()` goes on. After a crash, a `kill` or a restart, each agent carries on its newest conversation on first use: same turn count, notes, variables and recent turns, with nothing you were told about lost. Nothing for you to call. If the process stopped in the middle of a model call, that turn is finished when you send the same input again (once, not twice); other input sets it aside; an input that keeps stopping the process is given up after `max_attempts` (2) and raises `PoisonTurnError` once, so a restart loop ends. `clear_history()` is not undone by a restart. A workflow name can be open in one place at a time (a second raises a clear error). `MemoryConfig(durable=False)` keeps memory in the process only; `MemoryConfig(fsync="commit")` also forces each turn to disk, which survives a loss of power on Linux and Windows (default: a crash of the process; on macOS the system call does not flush the drive's own cache, as with SQLite's default). This does not apply when AgentOS holds the state.

**Recall does not depend on a search.** Besides its notes, every prompt carries a ledger: everything the user said in the conversation, word for word, oldest first (`MemoryConfig(ledger_tokens=6000)`, about 300 statements; it survives a restart). An agent therefore answers from what it was told whatever the wording of the question. With gpt-4.1-mini, 24 facts among 120 turns and notes holding no facts, search alone answered 20 of 24 and the ledger 24 of 24, for about 1,300 more prompt tokens. When a conversation outgrows the limit the newest statements are kept, `memory.ledger_complete` turns `False` and a warning is logged once; raise `ledger_tokens` for long conversations or set it to `0` to rely on search alone. A single statement is kept whole up to 2000 characters (`MemoryConfig(ledger_statement_chars=2000)`, or per agent with `AgentNode(ledger_statement_chars=...)`); the total still has to fit `ledger_tokens`. The ledger holds what this agent's user said, not what other agents know (refs and `search_scope="graph"` are searches).

**Long statements.** The ledger keeps the first 2000 characters of a statement. The rest is found by search, which quotes the stretch of the statement that holds the words of the question (`excerpt_chars=160`). So a fact deep in a long input is found when the question shares words with it. A question that shares none ("remind me what I told you") sees only the first 2000 characters, unless the model asks for notes (the recall failsafe) or you raise `ledger_statement_chars`.

**Latency: `retrieval_mode`.** By default the search for older notes runs before the model call (`"sync"`, about 100 ms per `send()`), so the notes match the current input. `MemoryConfig(retrieval_mode="lagged")` runs it in a background thread while the model works and uses the result in the next call: `send()` is not slowed by it, but a question about something old is answered from the ledger, pinned variables or the recall failsafe, not from a search of the same turn. Embedding of stored messages already runs in the background either way, so checkpoints can be searched by description.

**Pinning facts.** `pin_facts(wf, agent, {...})` (see `examples/cusma_negotiation.py`) pins facts from an agent's own input so they survive any number of rounds; in the CUSMA benchmark it raised own-fact recall from 1/3 (8 rounds) and 0/3 (16 rounds) to 3/3.

**State block size.** The instruction asks the model for the fewest tokens (topic, a terse line of new facts, variables), about 40% fewer output tokens than the earlier format on gpt-4.1-mini and about 75% fewer on gpt-4o-mini, with the same recall. Replace it with `StateProtocolConfig(instruction=...)`.

**What the memory shortened or ignored.** `wf.memory_health()` (or `wf.memory_health("Agent")`) reports, per agent: pinned values cut to fit (`MemoryConfig(pinned_value_chars=1500)`), pinned values over `token_budget`, user statements the ledger cut or dropped, replies whose state block was missing or ignored (`last_problems` says why), and the embedding queue. Check it in tests and log it in production: each entry is a limit that was reached, not a failed call.

**Agents can pass notes to each other.** `wf.send("B", "what did A find?", refs=["A"])` puts A's newest note in front of B in its own section (a node id works too; `wf.latest_node("A")` gives one). The agents of a workflow share one state graph by default, so refs work without any setup; they do not cross workflows (that needs AgentOS). `MemoryConfig(search_scope="graph")` also lets an agent's search find the notes of every agent sharing its graph, and `AgentNode(..., graph="agent")` gives one agent a graph of its own. In a local test with the facts spread over 3 agents, searching the whole graph found 92% of them in the top 3, against 25% from an agent's own notes; the model was shown about 500 tokens a turn where a full history reached 5,400 at 400 turns. Searching other agents' notes works with the local SQLite store only.

If an agent uses tools, mark those that have effects in the toolset entry (`{"name": "bank", ..., "effects": ["transfer"]}`, or `"effects": "all"`). Requests and results are stored as they happen. When an interrupted turn is finished, a marked tool is never called again for a request that was answered (its stored result is used), and one that may have run but has no result stored raises `ToolOutcomeUnknownError` instead of being repeated on a guess. Tools that are not marked are taken to be read-only and are simply called again.

Memory never makes a turn fail, except a store that cannot start at all (for example, a missing embedding model), which is reported on the first send.

### Running in AgentOS

On its own, the SDK keeps memory in local SQLite and embeds with the bundled model. When AgentOS deploys an agent, it sets these environment variables and the SDK uses AgentOS services instead (over gRPC; no code changes):

| Variable | Meaning |
|---|---|
| `MOTIF_AGENTOS_STATE_DB_BACKEND` | `grpcs://host:port` of the state service (`grpc://` is plaintext, development only) |
| `MOTIF_AGENTOS_EMBEDDER_BACKEND` | `grpcs://host:port` of the embedder service |
| `MOTIF_AGENTOS_API_KEY` | API key, sent with every call (TLS only) |
| `MOTIF_AGENTOS_CA_FILE` | CA certificate file, if not in the system trust store |
| `MOTIF_AGENTOS_ALLOW_INSECURE` | `1` to allow plaintext `grpc://` (never with an API key) |
| `MOTIF_AGENTOS_TIMEOUT` | seconds per call (default 10) |

An explicit `backend=` or `embedder=` always wins. A variable that is set but unusable raises `MemoryStoreError`; there is no silent fallback to SQLite. The service definitions are in [`motif_ai/agentos/v1/`](motif_ai/agentos/v1/).

---

## Detecting cut-off replies: the `CustomLLM` limit

A reply that is cut off (broken stream, token limit, content filter) raises
`IncompleteReplyError`. This relies on the server saying how the reply ended. A `CustomLLM`, or
a server that sends no `finish_reason` on a non-streaming call, gives nothing to check: **its
replies are taken as complete**. A callable wrapped in `CustomLLM` should raise
`IncompleteReplyError` itself when its backend reports a cut reply.

---

## System prompts and replay: best practice

motif-ai stores the conversation (inputs, replies, tool calls and results), **not the system
prompt**. A prompt written in code, or built by `AgentNode` from `role`, `backstory`, `tasks` and
`goals`, is already versioned by git. To debug or replay a conversation later:

- Keep prompt text and templates in the repository, and note the commit of each deployment.
- If prompts come from a database or a prompt service (or are changed with `set_system_prompt()`),
  version them there, never edit a version in place, and log the version in use.
- Put changing values (dates, user data) in the input rather than the system prompt. Inputs are
  stored; substituted prompts are not.
- Model and model settings are chosen in your code; record them with the deployment too.

---

## MCP server — expose your workflow to any MCP client

```python
from motif_ai import WorkflowMCPServer

server = WorkflowMCPServer(my_workflow)
server.serve_sse()    # HTTP SSE for network clients
server.serve_stdio()  # stdio for Claude Desktop
```

What gets registered automatically:

| MCP concept | What it is |
|-------------|-----------|
| **Tool** per `AgentNode` | Send a message to that agent and get its reply |
| **Resource** `workflow://{name}/beliefs` | Live belief-state snapshot |
| **Resource** `workflow://{name}/agents/{agent}/history` | Full conversation history |

An agent is served under its name with anything but letters, digits, `_` and `-` replaced by `_`
("Trade Analyst" becomes `Trade_Analyst`).

**Limits:** the server has no authentication and keeps one conversation per agent, which all
clients share and can read. Keep it on `127.0.0.1`, or put it behind your own access control.

---

## Quick-start from source

```bash
git clone https://github.com/Sivasathivel/MotifAI
cd MotifAI
python3 -m venv .venv && source .venv/bin/activate
python packages/motif-ai-model-bge-small/fetch_model.py   # download the embedding model
pip install ./packages/motif-ai-model-bge-small
pip install -e ".[dev]"
pytest

# Run the CUSMA negotiation demo (demo mode — no API key needed)
python examples/cusma_negotiation.py

# Run the LLM pool scheduling demo
python examples/llm_pool_scheduling.py
```

---

## Examples

| File | What it shows |
|------|--------------|
| `examples/cusma_negotiation.py` | Three-party trade negotiation with asymmetric termination and live terminal output |
| `examples/llm_pool_scheduling.py` | Four routing policies — cost_first, priority, round_robin, reliability — with live fallback |
| `examples/customer_ops_observability.py` | `CompositeHook` with custom `EventCounterHook` and NDJSON logging |
| `examples/multi_agent_debate.py` | Proponent vs. Opponent in an `Episode` loop with `wf.dump()` snapshot |
| `examples/customer_ops_url.py` | Four-agent customer-ops triage workflow |

---

## Status

- **Core runtime** (`Workflow`, `AgentNode`, `LLM`, `BeliefState`, `Episode`) — stable
- **LLMPool** — production-ready, 4 routing policies, stats, observability events
- **Observability / OTEL** — hook system, NDJSON, composite fan-out, basic OTLP export ([known gaps](docs/observability-comparison.md))
- **MCP client + server** — consume external MCP servers and expose workflows as MCP servers
- **Agent memory** — on `dev`: wired into `Workflow`, durable and resumable; not yet released

---

## Roadmap

- **Developer documentation** — full API reference, tutorials, architecture guide
- **Policy update hooks** — plug gradient or tabular RL updates into the `Episode` trajectory
- **A2A (agent-to-agent)** — explicit handoffs, delegation, structured cross-agent messaging
- **Async-native episode** — `async def step()` for concurrent agent calls per round

---

## Author

**Sivasathivel Kandasamy** — [LinkedIn](https://www.linkedin.com/in/sivasathivelkandasamy/)

---

## License

motif-ai is released under the [Elastic License 2.0](LICENSE) with an Additional Use Grant: you may use it in production, including as part of a hosted or managed service, while your organisation's total annual gross revenue stays at or below USD 1,000,000; above that, a commercial licence is needed (contact details are in LICENSE). The grant never allows offering motif-ai itself as a competing hosted or managed multi-agent orchestration service, whatever the revenue. The Elastic License 2.0 also forbids offering the software to third parties as a managed service that exposes a substantial part of its functionality, removing or circumventing license-key functionality, and removing licensing notices. Read [LICENSE](LICENSE) for the exact terms; this paragraph is a summary, not the license.

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution terms.
