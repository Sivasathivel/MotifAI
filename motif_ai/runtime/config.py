"""Configuration (FR-CFG-01, spec section 18).

Sources, lowest to highest precedence: defaults, ``[tool.motif-ai]`` in ``pyproject.toml``,
``motif-ai.toml`` (project root; keys at top level), ``MOTIF_AI_*`` environment variables, CLI
flags.  Every value is validated; an invalid value or an unknown key raises ``ConfigError``
before the application starts (exit status 2).
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from motif_ai.core.pricing import validate_price

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on 3.10 only
    import tomli as tomllib

SCHEMA = 1
ROOT_MARKERS = ("motif-ai.toml", "pyproject.toml")
_SECTIONS = {"runtime", "observability", "runs", "hitl", "replay", "guardrails", "policy", "llm", "deploy"}


_HOOK = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*")
_TAG_KEY = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
MAX_TAGS, MAX_TAG_VALUE = 20, 200


def parse_tags(items: Any) -> Dict[str, str]:
    """``["team=search", "env=test"]`` as ``{"team": "search", "env": "test"}``; a later one of the same key wins.
    Raises ``ValueError`` saying what is wrong (a key is 1-64 of letters, digits and ``_ . : -``; a value at most
    200 characters; at most 20 tags)."""
    out: Dict[str, str] = {}
    for item in items:
        key, sep, value = str(item).partition("=")
        if not sep or not _TAG_KEY.fullmatch(key):
            raise ValueError(f'a tag is key=value with a key of letters, digits and _ . : - (got {item!r})')
        if len(value) > MAX_TAG_VALUE:
            raise ValueError(f"the value of tag {key!r} is over {MAX_TAG_VALUE} characters")
        out[key] = value
    if len(out) > MAX_TAGS:
        raise ValueError(f"at most {MAX_TAGS} tags (got {len(out)})")
    return out


class ConfigError(Exception):
    """Invalid configuration; the CLI maps it to exit status 2."""


# key -> (kind, allowed values / lower bound, environment variable)
_KEYS: Dict[str, Tuple[str, Any, Optional[str]]] = {
    "schema": ("schema", None, None),
    "name": ("str", None, "MOTIF_AI_NAME"),
    "runtime.parallelism": ("enum", ("on", "off"), "MOTIF_AI_PARALLELISM"),
    "runtime.window": ("int", 1, "MOTIF_AI_WINDOW"),
    "runtime.loops": ("enum", ("on", "off"), "MOTIF_AI_LOOPS"),
    "runtime.include": ("strs", None, None),
    "runtime.exclude": ("strs", None, None),
    "runtime.max_inflight": ("int", 1, "MOTIF_AI_MAX_INFLIGHT"),
    "runtime.cpu_reserve": ("cpu_reserve", 0, "MOTIF_AI_CPU_RESERVE"),
    "runtime.shutdown_grace_s": ("num", 0, "MOTIF_AI_SHUTDOWN_GRACE_S"),
    "runtime.vector_slots": ("auto_int", 1, "MOTIF_AI_VECTOR_SLOTS"),
    "runtime.vector_wait": ("enum", ("on", "off"), "MOTIF_AI_VECTOR_WAIT"),
    "runtime.vector_timeout_s": ("num", 0, "MOTIF_AI_VECTOR_TIMEOUT_S"),
    "runtime.cpu_permits": ("auto_int_off", 1, "MOTIF_AI_CPU_PERMITS"),
    "runtime.process_workers": ("auto_int", 1, "MOTIF_AI_PROCESS_WORKERS"),
    "runtime.max_tasks_per_child": ("int", 1, "MOTIF_AI_MAX_TASKS_PER_CHILD"),
    "runtime.process_task_timeout_s": ("num", 0, "MOTIF_AI_PROCESS_TASK_TIMEOUT_S"),
    "runtime.tool_loop_lag_warn_s": ("num", 0, "MOTIF_AI_TOOL_LOOP_LAG_WARN_S"),
    "runtime.embedder_threads": ("auto_int", 1, "MOTIF_AI_EMBEDDER_THREADS"),
    "runtime.agent_fifo": ("enum", ("on", "off"), "MOTIF_AI_AGENT_FIFO"),
    "runtime.agent_fifo_timeout_s": ("num", 0, "MOTIF_AI_AGENT_FIFO_TIMEOUT_S"),
    "runtime.agent_fifo_on_timeout": ("enum", ("warn", "raise"), "MOTIF_AI_AGENT_FIFO_ON_TIMEOUT"),
    "runtime.code_snapshot": ("enum", ("off", "diff"), "MOTIF_AI_CODE_SNAPSHOT"),
    "runtime.code_ignore": ("strs", None, None),
    "runtime.episode_concurrency": ("enum", ("on", "off"), "MOTIF_AI_EPISODE_CONCURRENCY"),
    "runtime.providers": ("providers", None, None),
    "runtime.adaptive_providers": ("strs", None, None),
    "observability.capture": ("enum", ("full", "refs"), "MOTIF_AI_CAPTURE"),
    "observability.redact_patterns": ("regexes", None, None),
    "prices": ("prices", None, None),
    "llm.mcp_allowed_hosts": ("strs", None, "MOTIF_AI_MCP_HOSTS"),
    "llm.mcp_auto_approve": ("strs", None, "MOTIF_AI_MCP_APPROVE"),
    "llm.mcp_allowed_connectors": ("strs", None, "MOTIF_AI_MCP_CONNECTORS"),
    "deploy.base_image": ("str", None, "MOTIF_AI_DEPLOY_BASE_IMAGE"),
    "deploy.registry": ("str", None, "MOTIF_AI_DEPLOY_REGISTRY"),
    "deploy.allow_files": ("strs", None, None),
    "deploy.template": ("str", None, "MOTIF_AI_DEPLOY_TEMPLATE"),
    "deploy.sign_command": ("strs", None, None),
    "deploy.sign_env": ("strs", None, None),
    "deploy.verify_command": ("strs", None, None),
    "deploy.require_signature": ("enum", ("on", "off"), "MOTIF_AI_DEPLOY_REQUIRE_SIGNATURE"),
    "deploy.azure_location": ("str", None, "MOTIF_AI_DEPLOY_AZURE_LOCATION"),
    "deploy.azure_environment_id": ("str", None, "MOTIF_AI_DEPLOY_AZURE_ENVIRONMENT_ID"),
    "deploy.azure_key_vault": ("str", None, "MOTIF_AI_DEPLOY_AZURE_KEY_VAULT"),
    "deploy.services": ("services", None, None),
    "observability.events": ("enum", ("on", "off"), "MOTIF_AI_EVENTS"),
    "observability.otlp_content": ("enum", ("off", "preview", "full"), "MOTIF_AI_OTLP_CONTENT"),
    "observability.objective": ("hook", None, "MOTIF_AI_OBJECTIVE"),
    "observability.tags": ("tags", None, "MOTIF_AI_TAGS"),
    "runs.keep": ("int", 1, "MOTIF_AI_RUNS_KEEP"),
    "runs.journal": ("enum", ("on", "off"), "MOTIF_AI_RUNS_JOURNAL"),
    "runs.media": ("enum", ("store", "drop"), "MOTIF_AI_RUNS_MEDIA"),
    "runs.media_cap_mb": ("int", 0, "MOTIF_AI_RUNS_MEDIA_CAP_MB"),
    "runs.media_store": ("str", None, "MOTIF_AI_RUNS_MEDIA_STORE"),
    "runs.fsync": ("enum", ("never", "op"), "MOTIF_AI_RUNS_FSYNC"),
    "runs.nondeterminism_cap": ("int", 1, "MOTIF_AI_RUNS_NONDETERMINISM_CAP"),
    "guardrails.prompt": ("guards", "prompt", None),
    "guardrails.input_guardrails": ("guards", "list", None),
    "guardrails.output_guardrails": ("guards", "list", None),
    "guardrails.tool_guardrails": ("guards", "list", None),
    "hitl.mode": ("enum", ("auto", "interactive", "suspend", "ui"), None),
    "hitl.approve": ("strs", None, None),
    "hitl.ui_timeout_s": ("int", 0, "MOTIF_AI_HITL_UI_TIMEOUT_S"),
    "hitl.pause_before": ("strs", None, None),
    "hitl.pause_after": ("strs", None, None),
    "hitl.pause_on": ("strs", None, None),
    "replay.live_effects": ("enum", ("deny", "allow"), None),
    "policy.deny_tools": ("strs", None, None),
    "policy.allow_effect_tools": ("strs", None, None),
    "policy.max_turns": ("int", 1, None),
    "policy.max_tokens": ("int", 1, None),
    "policy.pause_at": ("num", 0, None),
    "training.backend": ("str", None, "MOTIF_AI_TRAINING_BACKEND"),
}


@dataclass(frozen=True)
class Config:
    name: Optional[str] = None
    parallelism: str = "on"
    window: int = 8
    loops: str = "on"                      # on: iterations of eligible loops overlap (spec 9.3, S2)
    include: Tuple[str, ...] = ()          # globs: also transform these files (spec 9.2, FR-INF-01)
    exclude: Tuple[str, ...] = ()          # globs: never transform these files
    max_inflight: int = 64                 # model calls (and memory jobs) in flight per process; more wait in waves.
                                           # Raise it for many concurrent sessions: ~75 KB per thread (BM-20)
    cpu_reserve: Any = "auto"              # "auto" or an int
    shutdown_grace_s: float = 15.0
    vector_slots: Any = "auto"             # "auto" or an int: vector searches at once (MEMCHG-1)
    vector_wait: str = "on"                # on: a search waits for a slot (within vector_timeout); off: skips to keywords
    vector_timeout_s: float = 0.5          # raise vector_timeout to at least this (searches queue); 0 = leave as set
    cpu_permits: Any = "off"               # "off", "auto" or an int: turns doing CPU work at once
    process_workers: Any = "auto"          # "auto" or an int: worker processes for cpu_bound services
    max_tasks_per_child: int = 500         # a worker is replaced after this many calls
    process_task_timeout_s: float = 0.0    # a worker call running longer is killed, WorkerTimeoutError (0: no limit)
    tool_loop_lag_warn_s: float = 0.5      # warn when the tool event loop runs this late; 0 = off
    embedder_threads: Any = "auto"         # "auto" or an int: ONNX threads (MEMCHG-4)
    agent_fifo: str = "on"                 # on: calls to one agent run in issue order (FR-SCH-02)
    agent_fifo_timeout_s: float = 60.0     # a call waiting this long for its turn is reported; 0 = never
    code_ignore: Tuple[str, ...] = ()      # git globs (from the repository root) left out of the code reference's change hash
    code_snapshot: str = "off"             # diff: keep the (redacted) uncommitted diff of a dirty git tree with the run
    agent_fifo_on_timeout: str = "warn"    # warn: log it and keep waiting; raise: AgentQueueTimeoutError
    episode_concurrency: str = "on"        # on: the agents of an episode round run together (FR-EPI-01)
    providers: Mapping[str, int] = field(default_factory=dict)   # endpoint -> max_concurrency
    adaptive_providers: Tuple[str, ...] = ()   # endpoints whose limit follows 429/Retry-After (ceiling: max_concurrency)
    capture: str = "full"
    events: str = "on"                   # keep the event stream of a run in the store
    otlp_content: str = "preview"        # text in `trace --format otlp`: off, preview (200 characters), full
    prices: Mapping[str, Mapping[str, float]] = field(default_factory=dict)   # [prices."model"]: USD per 1M tokens
    mcp_allowed_hosts: Tuple[str, ...] = ()   # hosts a provider-run `mcp` tool may reach (https); empty: any (see providers/mcp.py)
    mcp_allowed_connectors: Tuple[str, ...] = ()   # connector ids a provider-run `mcp` tool may name; empty: any
    mcp_auto_approve: Tuple[str, ...] = ()    # `label.tool` patterns of provider-run `mcp` tools approved without asking; empty: none
    deploy_base_image: Optional[str] = None   # NAME@sha256:DIGEST of `motif-ai deploy` (no default: the operator chooses)
    deploy_registry: Optional[str] = None     # registry prefix `deploy build --push` pushes to
    deploy_azure_location: Optional[str] = None       # Container Apps: where the apps are made
    deploy_azure_environment_id: Optional[str] = None  # Container Apps: the managed environment's id
    deploy_azure_key_vault: Optional[str] = None      # Container Apps: the Key Vault holding the secrets
    deploy_sign_command: Tuple[str, ...] = ()        # your signer as one argument list ({image}, {sbom}); empty: cosign
    deploy_sign_env: Tuple[str, ...] = ()            # variables passed to the signer by name
    deploy_verify_command: Tuple[str, ...] = ()      # your verifier as one argument list ({image})
    deploy_require_signature: str = "off"            # on: a push without a successful signature is refused
    deploy_template: Optional[str] = None     # folder of the repository holding the user's deploy templates
    deploy_services: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)   # [deploy.services.NAME]: see deploy-spec §9
    deploy_allow_files: Tuple[str, ...] = ()  # file names/globs the deploy tool may ship although they look secret
    objective: Optional[str] = None      # "module:function": names a turn's objective (opt-in; see provenance)
    tags: Tuple[str, ...] = ()           # "key=value" labels of the run (``runs list --tag``)
    redact_patterns: Tuple[str, ...] = ()
    runs_keep: int = 100
    journal: str = "on"                    # on: keep what resuming a run needs (FR-RSM-02)
    media: str = "store"                   # store: keep the bytes of media (exact replay); drop: kind, size and hash only
    media_store: str = "files"             # where media bytes live: files (beside the store) or a registered MediaStore
    media_cap_mb: int = 256                # media bytes one run may keep; beyond it media is recorded as dropped
    journal_fsync: str = "never"           # never: survives the process; op: survives the machine
    nondeterminism_cap: int = 15000        # recorded clock/random/uuid calls per run (FR-RSM-04)
    gr_prompt: Tuple[str, ...] = ()        # guardrails declared for the whole application
    gr_input: Tuple[Any, ...] = ()
    gr_output: Tuple[Any, ...] = ()
    gr_tool: Tuple[Any, ...] = ()
    hitl_mode: str = "auto"
    hitl_approve: Tuple[str, ...] = ()
    hitl_pause_before: Tuple[str, ...] = ()
    hitl_pause_after: Tuple[str, ...] = ()
    hitl_pause_on: Tuple[str, ...] = ()
    hitl_ui_timeout_s: int = 3600        # --hitl ui: wait this long for an answer, then suspend (0: no limit)
    live_effects: str = "deny"
    policy_deny_tools: Tuple[str, ...] = ()        # [policy]: see core.policy
    policy_allow_effect_tools: Optional[Tuple[str, ...]] = None
    policy_max_turns: Optional[int] = None
    policy_max_tokens: Optional[int] = None
    policy_pause_at: Optional[float] = None
    retention_source: str = "config"       # "config" or "agentos" (Run Retention Contract)
    training_backend: str = "none"         # none: no trainer; else a registered TrainingBackend (runtime.training)
    sources: Tuple[str, ...] = ()          # files that contributed

    def guardrails_spec(self) -> Dict[str, Any]:
        """The guardrails declared in the configuration, as ``core.guardrails`` takes them."""
        spec: Dict[str, Any] = {}
        for key, value in (("prompt", self.gr_prompt), ("input_guardrails", self.gr_input),
                           ("output_guardrails", self.gr_output),
                           ("tool_guardrails", self.gr_tool)):
            if value:
                spec[key] = list(value)
        return spec

    def policy_spec(self) -> Dict[str, Any]:
        """The policy declared in the configuration, as ``core.policy.parse`` takes it."""
        spec: Dict[str, Any] = {}
        if self.policy_deny_tools:
            spec["deny_tools"] = list(self.policy_deny_tools)
        if self.policy_allow_effect_tools is not None:
            spec["allow_effect_tools"] = list(self.policy_allow_effect_tools)
        for key, value in (("max_turns", self.policy_max_turns),
                           ("max_tokens", self.policy_max_tokens),
                           ("pause_at", self.policy_pause_at)):
            if value is not None:
                spec[key] = value
        return spec

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            "name": self.name,
            "runtime": {
                "parallelism": self.parallelism, "window": self.window, "loops": self.loops,
                "include": list(self.include), "exclude": list(self.exclude),
                "max_inflight": self.max_inflight, "cpu_reserve": self.cpu_reserve,
                "shutdown_grace_s": self.shutdown_grace_s,
                "vector_slots": self.vector_slots, "vector_wait": self.vector_wait, "vector_timeout_s": self.vector_timeout_s,
                "cpu_permits": self.cpu_permits,
                "process_workers": self.process_workers, "max_tasks_per_child": self.max_tasks_per_child,
                "process_task_timeout_s": self.process_task_timeout_s,
                "tool_loop_lag_warn_s": self.tool_loop_lag_warn_s,
                "embedder_threads": self.embedder_threads,
                "agent_fifo": self.agent_fifo, "agent_fifo_timeout_s": self.agent_fifo_timeout_s,
                "agent_fifo_on_timeout": self.agent_fifo_on_timeout,
                "code_snapshot": self.code_snapshot, "code_ignore": list(self.code_ignore),
                "episode_concurrency": self.episode_concurrency,
                "providers": {k: {"max_concurrency": v} for k, v in self.providers.items()},
                "adaptive_providers": list(self.adaptive_providers),
            },
            "prices": {k: dict(v) for k, v in self.prices.items()},
            "llm": {"mcp_allowed_hosts": list(self.mcp_allowed_hosts), "mcp_auto_approve": list(self.mcp_auto_approve),
                    "mcp_allowed_connectors": list(self.mcp_allowed_connectors)},
            "deploy": {"base_image": self.deploy_base_image, "registry": self.deploy_registry,
                       "allow_files": list(self.deploy_allow_files), "template": self.deploy_template, "sign_command": list(self.deploy_sign_command),
                       "sign_env": list(self.deploy_sign_env), "verify_command": list(self.deploy_verify_command),
                       "require_signature": self.deploy_require_signature, "azure_location": self.deploy_azure_location,
                       "azure_environment_id": self.deploy_azure_environment_id, "azure_key_vault": self.deploy_azure_key_vault,
                       "services": {k: dict(v) for k, v in self.deploy_services.items()}},
            "observability": {"capture": self.capture, "events": self.events,
                              "otlp_content": self.otlp_content,
                              "redact_patterns": list(self.redact_patterns),
                              "objective": self.objective, "tags": list(self.tags)},
            "runs": {"keep": self.runs_keep, "keep_source": self.retention_source,
                     "journal": self.journal, "fsync": self.journal_fsync,
                     "media": self.media, "media_cap_mb": self.media_cap_mb,
                     "media_store": self.media_store,
                     "nondeterminism_cap": self.nondeterminism_cap},
            "guardrails": self.guardrails_spec(),
            "hitl": {"mode": self.hitl_mode, "approve": list(self.hitl_approve),
                     "pause_before": list(self.hitl_pause_before),
                     "pause_after": list(self.hitl_pause_after),
                     "pause_on": list(self.hitl_pause_on), "ui_timeout_s": self.hitl_ui_timeout_s},
            "replay": {"live_effects": self.live_effects},
            "policy": self.policy_spec(),
            "training": {"backend": self.training_backend},
            "sources": list(self.sources),
        }


_FIELD_OF_KEY = {
    "name": "name", "runtime.parallelism": "parallelism", "runtime.window": "window", "runtime.loops": "loops",
    "runtime.include": "include", "runtime.exclude": "exclude",
    "runtime.max_inflight": "max_inflight", "runtime.cpu_reserve": "cpu_reserve",
    "runtime.shutdown_grace_s": "shutdown_grace_s", "runtime.providers": "providers",
    "runtime.adaptive_providers": "adaptive_providers",
    "runtime.vector_slots": "vector_slots", "runtime.vector_wait": "vector_wait", "runtime.vector_timeout_s": "vector_timeout_s", "runtime.cpu_permits": "cpu_permits",
    "runtime.process_workers": "process_workers", "runtime.max_tasks_per_child": "max_tasks_per_child",
    "runtime.process_task_timeout_s": "process_task_timeout_s",
    "runtime.tool_loop_lag_warn_s": "tool_loop_lag_warn_s",
    "runtime.embedder_threads": "embedder_threads", "runtime.agent_fifo": "agent_fifo",
    "runtime.agent_fifo_timeout_s": "agent_fifo_timeout_s",
    "runtime.agent_fifo_on_timeout": "agent_fifo_on_timeout",
    "runtime.code_snapshot": "code_snapshot", "runtime.code_ignore": "code_ignore",
    "runtime.episode_concurrency": "episode_concurrency",
    "observability.capture": "capture", "observability.redact_patterns": "redact_patterns",
    "prices": "prices", "llm.mcp_allowed_hosts": "mcp_allowed_hosts", "llm.mcp_auto_approve": "mcp_auto_approve", "llm.mcp_allowed_connectors": "mcp_allowed_connectors", "deploy.base_image": "deploy_base_image", "deploy.registry": "deploy_registry", "deploy.allow_files": "deploy_allow_files", "deploy.template": "deploy_template", "deploy.sign_command": "deploy_sign_command", "deploy.sign_env": "deploy_sign_env", "deploy.verify_command": "deploy_verify_command", "deploy.require_signature": "deploy_require_signature", "deploy.azure_location": "deploy_azure_location", "deploy.azure_environment_id": "deploy_azure_environment_id", "deploy.azure_key_vault": "deploy_azure_key_vault", "deploy.services": "deploy_services", "observability.events": "events", "observability.otlp_content": "otlp_content", "observability.objective": "objective",
    "observability.tags": "tags",
    "runs.keep": "runs_keep", "runs.journal": "journal", "runs.fsync": "journal_fsync",
    "runs.media": "media", "runs.media_cap_mb": "media_cap_mb", "runs.media_store": "media_store",
    "runs.nondeterminism_cap": "nondeterminism_cap",
    "guardrails.prompt": "gr_prompt", "guardrails.input_guardrails": "gr_input",
    "guardrails.output_guardrails": "gr_output", "guardrails.tool_guardrails": "gr_tool",
    "hitl.mode": "hitl_mode", "hitl.approve": "hitl_approve",
    "hitl.pause_before": "hitl_pause_before", "hitl.pause_after": "hitl_pause_after",
    "hitl.pause_on": "hitl_pause_on", "hitl.ui_timeout_s": "hitl_ui_timeout_s", "replay.live_effects": "live_effects",
    "policy.deny_tools": "policy_deny_tools", "policy.allow_effect_tools": "policy_allow_effect_tools",
    "policy.max_turns": "policy_max_turns", "policy.max_tokens": "policy_max_tokens",
    "policy.pause_at": "policy_pause_at",
    "training.backend": "training_backend",
}


AGENTOS_RUNS_KEEP_ENV = "MOTIF_AGENTOS_RUNS_KEEP"


def agentos_runs_keep(env: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """Run Retention Contract v1 (docs/agentos/run-retention-contract.md): the number of
    finished runs to keep per application, or None when Agent OS sets none.  An invalid value
    raises ``ConfigError`` rather than being ignored, so retention is never silently lost."""
    env = os.environ if env is None else env
    raw = env.get(AGENTOS_RUNS_KEEP_ENV)
    if raw is None or raw.strip() == "":
        return None
    if not re.fullmatch(r"[0-9]+", raw.strip()) or int(raw) < 1:
        raise ConfigError(f"{AGENTOS_RUNS_KEEP_ENV}: expected an integer >= 1 (got {raw!r})")
    return int(raw)


def _flatten(tree: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict) and path in _SECTIONS:
            out.update(_flatten(value, path + "."))
        else:
            out[path] = value
    return out


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _coerce(key: str, value: Any, origin: str, from_text: bool) -> Any:
    kind, bound, _ = _KEYS[key]

    def bad(why: str) -> ConfigError:
        return ConfigError(f"{origin}: invalid value for {key!r}: {why} (got {value!r})")

    if kind == "schema":
        if value != SCHEMA or not _is_int(value):
            raise bad(f"only schema {SCHEMA} is supported")
        return value
    if kind == "str":
        if not isinstance(value, str) or not value.strip():
            raise bad("expected a non-empty string")
        return value
    if kind == "enum":
        if value not in bound:
            raise bad("expected one of " + ", ".join(bound))
        return value
    if kind in ("int", "num", "cpu_reserve", "auto_int", "auto_int_off"):
        if kind in ("cpu_reserve", "auto_int", "auto_int_off") and value == "auto":
            return "auto"
        if kind == "auto_int_off" and value == "off":
            return "off"
        if from_text and isinstance(value, str):
            try:
                value = float(value) if kind == "num" else int(value)
            except ValueError:
                raise bad("expected a number") from None
        ok = (isinstance(value, (int, float)) and not isinstance(value, bool)) if kind == "num" \
            else _is_int(value)
        if not ok:
            raise bad('expected "auto", "off" or an integer' if kind == "auto_int_off"
                      else 'expected "auto" or an integer' if kind in ("cpu_reserve", "auto_int")
                      else "expected a number")
        if value < bound:
            raise bad(f"must be >= {bound}")
        return float(value) if kind == "num" else value
    if kind in ("strs", "regexes"):
        if from_text and isinstance(value, str):
            value = [part.strip() for part in value.split(",") if part.strip()]
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise bad("expected a list of strings")
        if kind == "regexes":
            for pattern in value:
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise bad(f"bad regular expression {pattern!r}: {exc}") from None
        return tuple(value)
    if kind == "guards":
        if bound == "prompt" and isinstance(value, str):
            value = [value]
        if not isinstance(value, list) or not value:
            raise bad("expected a non-empty list")
        if bound == "prompt":
            if not all(isinstance(v, str) and v.strip() for v in value):
                raise bad("expected sentences (strings)")
        elif not all(isinstance(v, (dict, str)) for v in value):
            raise bad("expected a list of guardrail entries (tables)")
        return tuple(value)
    if kind == "prices":
        if not isinstance(value, dict):
            raise bad('expected tables such as [prices."gpt-4o"] with input and output (USD per million tokens)')
        try:
            return {str(model): validate_price(entry, f"[prices.{model!r}]") for model, entry in value.items()}
        except ValueError as exc:
            raise bad(str(exc)) from None
    if kind == "services":                 # shape only; the names and values are checked by the deploy tool
        if not isinstance(value, dict) or not all(isinstance(v, dict) for v in value.values()):
            raise bad("expected tables such as [deploy.services.billing]")
        allowed = {"path", "workflow", "run", "ref", "port", "env", "secrets", "calls", "peers", "cpu", "memory", "volume", "instances"}
        for name, entry in value.items():
            extra = sorted(set(entry) - allowed)
            if extra:
                raise bad(f"[deploy.services.{name}] has unknown key(s): {', '.join(extra)}")
            if not isinstance(entry.get("peers", {}), dict) or not all(isinstance(v, dict) for v in entry.get("peers", {}).values()):
                raise bad(f"[deploy.services.{name}.peers] must hold tables such as [deploy.services.{name}.peers.other]")
        return {str(k): dict(v) for k, v in value.items()}
    if kind == "hook":
        if not isinstance(value, str) or not _HOOK.fullmatch(value.strip()):
            raise bad('expected "module:function"')
        return value.strip()
    if kind == "tags":
        if from_text and isinstance(value, str):
            value = [part.strip() for part in value.split(",") if part.strip()]
        if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
            raise bad('expected a list of "key=value" strings')
        try:
            return tuple(f"{k}={v}" for k, v in parse_tags(value).items())
        except ValueError as exc:
            raise bad(str(exc)) from None
    if kind == "providers":
        if not isinstance(value, dict):
            raise bad("expected a table of endpoints")
        out: Dict[str, int] = {}
        for endpoint, entry in value.items():
            limit = entry.get("max_concurrency") if isinstance(entry, dict) else None
            if (not isinstance(entry, dict) or set(entry) - {"max_concurrency"}
                    or not _is_int(limit) or limit < 1):
                raise bad(f"{endpoint!r} needs max_concurrency >= 1 and no other keys")
            out[endpoint] = limit
        return out
    raise AssertionError(kind)  # pragma: no cover


def _validate_tree(tree: Mapping[str, Any], origin: str) -> Dict[str, Any]:
    flat = _flatten(tree)
    unknown = sorted(set(flat) - set(_KEYS))
    if unknown:
        raise ConfigError(f"{origin}: unknown configuration key(s): {', '.join(unknown)}")
    return {key: _coerce(key, value, origin, from_text=False) for key, value in flat.items()}


def _read_toml(path: str) -> Dict[str, Any]:
    try:
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError:
        raise ConfigError(f"configuration file not found: {path}") from None
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from None


def find_project_root(start: str) -> str:
    """The nearest folder at or above ``start`` holding ``motif-ai.toml`` or ``pyproject.toml``;
    ``start`` itself when there is none."""
    start = os.path.abspath(start)
    current = start
    while True:
        if any(os.path.isfile(os.path.join(current, marker)) for marker in ROOT_MARKERS):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return start
        current = parent


def load_config(start_dir: str, *, config_file: Optional[str] = None,
                env: Optional[Mapping[str, str]] = None,
                overrides: Optional[Mapping[str, Any]] = None) -> Tuple[Config, str]:
    """Merge every source and return ``(config, project_root)``.

    ``overrides`` holds CLI flags as dotted keys (``{"runtime.parallelism": "off"}``).
    ``config_file`` replaces ``motif-ai.toml`` and must exist.
    """
    env = os.environ if env is None else env
    root = find_project_root(start_dir)
    merged: Dict[str, Any] = {}
    sources: List[str] = []

    pyproject = os.path.join(root, "pyproject.toml")
    if os.path.isfile(pyproject):
        section = _read_toml(pyproject).get("tool", {}).get("motif-ai")
        if section is not None:
            if not isinstance(section, dict):
                raise ConfigError(f"{pyproject}: [tool.motif-ai] must be a table")
            merged.update(_validate_tree(section, pyproject))
            sources.append(pyproject)

    local = config_file if config_file else os.path.join(root, "motif-ai.toml")
    if config_file or os.path.isfile(local):
        merged.update(_validate_tree(_read_toml(local), local))
        sources.append(os.path.abspath(local))

    for key, (_, _, variable) in _KEYS.items():
        if variable and env.get(variable) not in (None, ""):
            merged[key] = _coerce(key, env[variable], f"environment {variable}", from_text=True)

    for key, value in (overrides or {}).items():
        if key not in _KEYS:
            raise ConfigError(f"unknown configuration key {key!r}")
        merged[key] = _coerce(key, value, "command line", from_text=False)

    values = {_FIELD_OF_KEY[key]: value for key, value in merged.items() if key in _FIELD_OF_KEY}
    lacking = sorted(set(values.get("adaptive_providers", ())) - set(values.get("providers", {})))
    if lacking:
        raise ConfigError("runtime.adaptive_providers: no max_concurrency (the ceiling) in "
                          f"[runtime.providers] for {', '.join(lacking)}")
    if values.get("code_ignore"):
        from motif_ai.runtime import coderef
        try:
            values["code_ignore"] = coderef.check_ignore(values["code_ignore"])
        except ValueError as exc:
            raise ConfigError(f"runtime.code_ignore: {exc}") from None
    keep = agentos_runs_keep(env)
    if keep is not None:                       # Agent OS is authoritative for retention
        values["runs_keep"] = keep
        values["retention_source"] = "agentos"
    return Config(sources=tuple(sources), **values), root
