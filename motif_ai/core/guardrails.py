"""Guardrails (FR-GRD-01…04): checks on what goes into an agent, what comes out and which tools it
may use.

In its simplest form a guardrail is a **sentence**: ``"never reveal account numbers"`` is added to
the agent's system prompt.  In its sophisticated form it is code or a service that decides:

* a Python callable ``check(ctx) -> Allow | Block | Modify | Escalate`` (sync or async);
* a JSON entry ``{"type": "function", "ref": "pkg.mod:check"}``, ``{"type": "http", "url": ...}``
  (POST the context, read the decision), ``{"type": "command", "argv": [...]}`` (a program, no
  shell: context on stdin, decision on stdout);
* built-in rules ``regex_deny``, ``max_length``, ``tool_allow``, ``tool_deny`` that need no code.

They are declared, all optional, as one JSON-compatible dict::

    AgentNode(wf, "Support", ..., guardrails={
        "prompt": ["Never reveal account numbers."],
        "input_guardrails":  [{"type": "regex_deny", "patterns": ["(?i)ignore previous"]}],
        "output_guardrails": [my_pii_check, {"type": "http", "url": "https://policy.example/check"}],
        "tool_guardrails":   [{"type": "tool_deny", "tools": ["delete_account"]}]})

``Workflow(guardrails=...)`` applies to every agent of the workflow; a config file
(``[guardrails]``) and Agent OS (``MOTIF_AGENTOS_GUARDRAILS``) declare them for a whole application.
Order of evaluation, each phase: Agent OS, configuration, workflow, agent: complementary, one after
another; the first ``Block`` or ``Escalate`` ends the chain, a ``Modify`` hands its value on.

Decisions.  ``Allow``: go on.  ``Block(reason)``: ``GuardBlockedError``; an output that is blocked is
never stored as the agent's answer.  ``Modify(value)``: use ``value`` instead (the original is kept
in the record).  ``Escalate(payload)``: ask a human (``interrupt``): approve, reject
(``HumanRejectedError``) or edit.

Failure.  A guardrail that fails (error, timeout, an answer that is not a decision) **blocks**: a
check that can silently disappear is not one.  ``"on_error": "allow"`` lets one entry go on.  A user
can force the run to continue (``--override-guardrails``): blocks and escalations then pass, and
every one is recorded as ``overridden`` with the decision it replaced.  Agent OS entries are
mandatory and cannot be overridden by the application's user.

Recording.  Each guard run is a service op of the turn (``guard:<agent>:<phase>:<source>.<n>``), so
its decision is in the run record, and a resume or replay answers it from there without running the
guard again.  With none declared, a turn pays one attribute read.

Only the checks of the *input* and *output* phases are applied by ``Workflow``; ``tool`` guardrails
come with tool approval.  An agent with output guardrails streams only whole, after the check
(FR-GRD-03); ``incremental`` guardrails are not supported yet.
"""

from __future__ import annotations

import importlib
import inspect
import ipaddress
import json
import os
import re
import subprocess
import threading
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from motif_ai.core.exceptions import GuardBlockedError, HumanRejectedError

PHASES = ("input", "output", "tool")
KEYS = {"prompt": None, "input_guardrails": "input", "output_guardrails": "output",
        "tool_guardrails": "tool"}
TYPES = ("function", "http", "command", "regex_deny", "max_length", "tool_allow", "tool_deny")
RESPONSE_LIMIT = 1 << 20
DEFAULT_TIMEOUT_S = 10.0
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


# -- decisions ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class Allow:
    """Go on."""


@dataclass(frozen=True)
class Block:
    """Stop: ``GuardBlockedError(reason)``."""
    reason: str = ""


@dataclass(frozen=True)
class Modify:
    """Use ``value`` instead of what was checked."""
    value: Any = None


@dataclass(frozen=True)
class Escalate:
    """Ask a human: the answer approves, rejects or edits (``interrupt``)."""
    payload: Any = None
    key: Optional[str] = None


@dataclass
class GuardContext:
    """What a guardrail is asked about."""
    agent: str
    workflow: str
    phase: str                      # "input" | "output" | "tool"
    value: Any                      # the input text, the visible reply, or the tool arguments
    tool: Optional[str] = None
    arguments: Optional[Dict[str, Any]] = None
    guard: str = ""


def decision_dict(raw: Any) -> Dict[str, Any]:
    """Any answer a guardrail can give, as a plain dict ``{"decision": ..., ...}``.  Anything that
    is not a decision is a ``ValueError`` (the caller turns it into a block)."""
    if raw is None or raw is True or isinstance(raw, Allow):
        return {"decision": "allow"}
    if raw is False:
        return {"decision": "block", "reason": "the guardrail returned False"}
    if isinstance(raw, Block):
        return {"decision": "block", "reason": raw.reason}
    if isinstance(raw, Modify):
        return {"decision": "modify", "value": raw.value}
    if isinstance(raw, Escalate):
        return {"decision": "escalate", "payload": raw.payload, "key": raw.key}
    if isinstance(raw, dict) and raw.get("decision") in ("allow", "block", "modify", "escalate"):
        out = {"decision": raw["decision"]}
        for name in ("reason", "value", "payload", "key"):
            if name in raw:
                out[name] = raw[name]
        if out["decision"] == "modify" and "value" not in out:
            raise ValueError("a modify decision needs a value")
        return out
    raise ValueError(f"not a guardrail decision: {raw!r}")


# -- what is shared with the runtime -------------------------------------------------------------
_lock = threading.Lock()
_global: List["_Guard"] = []                     # Agent OS and configuration entries, in order
_override = False                                # --override-guardrails
_redact: Callable[[Any], Any] = lambda value: value
_prompt_global: List[str] = []


def configure(entries: Optional[Sequence["_Guard"]] = None, prompts: Sequence[str] = (),
              override: bool = False, redact: Optional[Callable[[Any], Any]] = None) -> None:
    """Install the application-wide guardrails (the launcher does); with no arguments, remove them."""
    global _global, _override, _redact, _prompt_global
    with _lock:
        _global = list(entries or [])
        _prompt_global = list(prompts)
        _override = bool(override)
        _redact = redact or (lambda value: value)


def redacted(value: Any) -> Any:
    """``value`` through the application's redactor (what the launcher installed; unchanged when none)."""
    return _redact(value)


def global_prompts() -> List[str]:
    return list(_prompt_global)


def active() -> bool:
    """Whether any guardrail is declared application-wide (one read, for the fast path)."""
    return bool(_global)


# -- compiling a declaration -----------------------------------------------------------------------
class _Guard:
    """One compiled guardrail."""

    def __init__(self, phase: str, source: str, index: int, check: Callable[[GuardContext], Any],
                 kind: str, mandatory: bool = False, on_error: str = "block",
                 external: bool = False, send: str = "redacted") -> None:
        self.phase, self.source, self.index = phase, source, index
        self.label = f"{source}.{index}"
        self.check, self.kind = check, kind
        self.mandatory, self.on_error = mandatory, on_error
        self.external, self.send = external, send
        self._nodes: Dict[Tuple[str, str], Any] = {}
        self.point: Any = None              # the launch-declared pause this guard stands for

    def node(self, agent: str):
        """The service node a run of this guard is recorded under (one per agent)."""
        from motif_ai.core.nodes import ServiceNode
        key = (agent, self.phase)
        node = self._nodes.get(key)
        if node is None:
            node = ServiceNode(None, f"guard:{agent}:{self.phase}:{self.label}", self._evaluate)
            self._nodes[key] = node
        return node

    def _evaluate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """What the recorded op does: ask the guardrail, never raise, apply the failure and the
        override rules, and say what happened."""
        ctx = GuardContext(**payload, guard=self.label)
        try:
            raw = self.check(ctx)
            if inspect.isawaitable(raw):
                from motif_ai.core import tool_runtime
                raw = tool_runtime.run_sync(raw)
            decision = decision_dict(raw)
        except Exception as exc:                          # noqa: BLE001 - fail closed
            reason = f"guardrail {self.label} failed: {type(exc).__name__}: {exc}"
            decision = {"decision": "block" if self.on_error == "block" else "allow",
                        "reason": reason, "errored": True}
        decision["guard"] = self.label
        if (_override and not self.mandatory
                and decision["decision"] in ("block", "escalate")):
            return {"decision": "allow", "guard": self.label, "overridden": decision}
        return decision


def _fail(where: str, why: str) -> ValueError:
    return ValueError(f"guardrail {where}: {why}")


def _external_payload(ctx: GuardContext, send: str) -> Dict[str, Any]:
    body = {"agent": ctx.agent, "workflow": ctx.workflow, "phase": ctx.phase, "value": ctx.value,
            "tool": ctx.tool, "arguments": ctx.arguments}
    return body if send == "raw" else _redact(body)


def _read_decision(data: bytes) -> Any:
    if len(data) > RESPONSE_LIMIT:
        raise ValueError(f"the answer is larger than {RESPONSE_LIMIT} bytes")
    return json.loads(data.decode("utf-8"))


def _check_http(entry: Dict[str, Any], where: str) -> Callable[[GuardContext], Any]:
    url = entry.get("url")
    if not isinstance(url, str):
        raise _fail(where, "an http guardrail needs a url")
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    loopback = host in _LOOPBACK
    if not loopback:
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
    if parts.scheme != "https" and not (parts.scheme == "http" and loopback):
        raise _fail(where, "the url must be https (http only for a loopback address)")
    timeout = float(entry.get("timeout_s", DEFAULT_TIMEOUT_S))
    auth_env = entry.get("auth_env")
    if auth_env is not None and (not isinstance(auth_env, str) or not auth_env):
        raise _fail(where, "auth_env is the NAME of an environment variable")
    send = entry.get("send", "redacted")

    def check(ctx: GuardContext) -> Any:
        headers = {"Content-Type": "application/json"}
        if auth_env:
            token = os.environ.get(auth_env)
            if not token:
                raise RuntimeError(f"environment variable {auth_env} is not set")
            headers["Authorization"] = f"Bearer {token}"
        body = json.dumps(_external_payload(ctx, send), default=str).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:     # noqa: S310 - https/loopback only
            return _read_decision(response.read(RESPONSE_LIMIT + 1))
    return check


def _check_command(entry: Dict[str, Any], where: str) -> Callable[[GuardContext], Any]:
    argv = entry.get("argv")
    if not (isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv)):
        raise _fail(where, "a command guardrail needs argv, a list of strings (no shell)")
    timeout = float(entry.get("timeout_s", DEFAULT_TIMEOUT_S))
    send = entry.get("send", "redacted")

    def check(ctx: GuardContext) -> Any:
        done = subprocess.run(argv, input=json.dumps(_external_payload(ctx, send), default=str).encode(),
                              capture_output=True, timeout=timeout, shell=False, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"{argv[0]} exited with status {done.returncode}")
        return _read_decision(done.stdout)
    return check


def _check_function(entry: Dict[str, Any], where: str,
                    resolve: bool = True) -> Callable[[GuardContext], Any]:
    ref = entry.get("ref")
    if not isinstance(ref, str) or ":" not in ref:
        raise _fail(where, 'a function guardrail needs ref "package.module:callable"')
    if not resolve:                          # a check of the shape only: nothing is imported
        return lambda ctx: None
    module, _, attr = ref.partition(":")
    try:
        target = getattr(importlib.import_module(module), attr)
    except (ImportError, AttributeError) as exc:
        raise _fail(where, f"cannot load {ref}: {exc}") from None
    if not callable(target):
        raise _fail(where, f"{ref} is not callable")
    return target


def _text_of(ctx: GuardContext) -> str:
    value = ctx.arguments if ctx.phase == "tool" and ctx.arguments is not None else ctx.value
    return value if isinstance(value, str) else json.dumps(value, default=str)


def _check_regex(entry: Dict[str, Any], where: str) -> Callable[[GuardContext], Any]:
    patterns = entry.get("patterns")
    if not (isinstance(patterns, list) and patterns and all(isinstance(p, str) for p in patterns)):
        raise _fail(where, "regex_deny needs patterns, a list of regular expressions")
    try:
        compiled = [re.compile(p) for p in patterns]
    except re.error as exc:
        raise _fail(where, f"bad regular expression: {exc}") from None
    reason = entry.get("reason")

    def check(ctx: GuardContext) -> Any:
        text = _text_of(ctx)
        for pattern in compiled:
            if pattern.search(text):
                return Block(reason or f"matches a forbidden pattern ({pattern.pattern})")
        return Allow()
    return check


def _check_length(entry: Dict[str, Any], where: str) -> Callable[[GuardContext], Any]:
    limit = entry.get("max")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise _fail(where, "max_length needs max, a positive integer")

    def check(ctx: GuardContext) -> Any:
        size = len(_text_of(ctx))
        return Block(f"{size} characters; the limit is {limit}") if size > limit else Allow()
    return check


def _check_tools(entry: Dict[str, Any], where: str, deny: bool) -> Callable[[GuardContext], Any]:
    tools = entry.get("tools")
    if not (isinstance(tools, list) and tools and all(isinstance(t, str) for t in tools)):
        raise _fail(where, "needs tools, a list of tool names")
    names = set(tools)

    def check(ctx: GuardContext) -> Any:
        if ctx.phase != "tool" or ctx.tool is None:
            return Allow()
        listed = ctx.tool in names
        if deny and listed:
            return Block(f"tool {ctx.tool!r} is not allowed")
        if not deny and not listed:
            return Block(f"tool {ctx.tool!r} is not on the allow list")
        return Allow()
    return check


def compile_entry(raw: Any, phase: str, source: str, index: int, mandatory: bool = False,
                  resolve: bool = True) -> _Guard:
    """One entry of ``input_guardrails``/``output_guardrails``/``tool_guardrails``: a callable or
    a JSON object.  An entry that cannot work is an error here, not at the first turn."""
    where = f"{source}.{phase}[{index}]"
    if callable(raw):
        return _Guard(phase, source, index, raw, "callable", mandatory)
    if not isinstance(raw, dict):
        raise _fail(where, "an entry is a callable or a JSON object")
    kind = raw.get("type")
    if kind not in TYPES:
        raise _fail(where, f"type must be one of {', '.join(TYPES)} (got {kind!r})")
    if raw.get("incremental"):
        raise _fail(where, "incremental guardrails are not supported yet")
    on_error = raw.get("on_error", "block")
    if on_error not in ("block", "allow"):
        raise _fail(where, 'on_error is "block" or "allow"')
    send = raw.get("send", "redacted")
    if send not in ("redacted", "raw"):
        raise _fail(where, 'send is "redacted" or "raw"')
    builders = {"http": _check_http, "command": _check_command, "function": _check_function,
                "regex_deny": _check_regex, "max_length": _check_length}
    if kind == "function":
        check = _check_function(raw, where, resolve)
    elif kind in builders:
        check = builders[kind](raw, where)
    else:
        check = _check_tools(raw, where, deny=kind == "tool_deny")
    return _Guard(phase, source, index, check, kind, mandatory, on_error,
                  external=kind in ("http", "command"), send=send)


def compile_spec(spec: Any, source: str, mandatory: bool = False,
                 resolve: bool = True) -> Tuple[List["_Guard"], List[str]]:
    """A whole declaration: ``(guards, prompts)``.  ``None`` or ``{}`` declares nothing.  With
    ``resolve=False`` the shape is checked and no ``function`` entry is imported (``validate``)."""
    if spec is None:
        return [], []
    if not isinstance(spec, dict):
        raise ValueError("guardrails must be a dict (JSON object)")
    unknown = sorted(set(spec) - set(KEYS))
    if unknown:
        raise ValueError(f"guardrails: unknown key(s) {', '.join(unknown)}; "
                         f"expected {', '.join(KEYS)}")
    prompts = spec.get("prompt") or []
    if isinstance(prompts, str):
        prompts = [prompts]
    if not (isinstance(prompts, list) and all(isinstance(p, str) and p.strip() for p in prompts)):
        raise ValueError("guardrails.prompt is a sentence or a list of sentences")
    guards: List[_Guard] = []
    for key, phase in KEYS.items():
        if phase is None or spec.get(key) is None:
            continue
        entries = spec[key]
        if not isinstance(entries, list):
            raise ValueError(f"guardrails.{key} is a list")
        for i, entry in enumerate(entries):
            guards.append(compile_entry(entry, phase, source, i, mandatory, resolve))
    return guards, list(prompts)


class Declared:
    """What one agent or workflow declared (compiled once, at construction)."""

    def __init__(self, spec: Any, source: str) -> None:
        self.guards, self.prompts = compile_spec(spec, source)
        self.spec = spec

    def __bool__(self) -> bool:
        return bool(self.guards or self.prompts)


def with_prompts(prompt: Optional[str], sentences: Sequence[str]) -> Optional[str]:
    """``prompt`` with the guardrail sentences added once, under their own heading."""
    fresh = [s for s in sentences if not prompt or s not in prompt]
    if not fresh:
        return prompt
    block = "Guardrails (always follow these):\n" + "\n".join(f"- {s}" for s in fresh)
    return f"{prompt}\n\n{block}" if prompt else block


# -- running them ------------------------------------------------------------------------------------
def chain(phase: str, *declared: Optional[Declared]) -> List[_Guard]:
    """The guardrails of one phase, in order: Agent OS and configuration (application-wide),
    then the workflow's, then the agent's."""
    out = [g for g in _global if g.phase == phase]
    for d in declared:
        if d is not None:
            out.extend(g for g in d.guards if g.phase == phase)
    return out


def _payload(agent: str, workflow: str, phase: str, value: Any, tool: Optional[str],
             arguments: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {"agent": agent, "workflow": workflow, "phase": phase, "value": value, "tool": tool,
            "arguments": arguments}


def _apply(decision: Dict[str, Any], guard: _Guard, agent: str, phase: str, value: Any,
           workflow, tool: Optional[str]) -> Any:
    """What a decision does to ``value``: the new value, or the error."""
    kind = decision["decision"]
    if kind == "allow":
        return value
    if kind == "modify":
        return decision["value"]
    from motif_ai.core import interrupts, pauses
    if kind == "block":
        if not (pauses.review_blocks() and not guard.mandatory and not decision.get("errored")):
            raise GuardBlockedError(decision.get("reason") or "blocked", phase=phase,
                                    guard=guard.label, agent=agent, tool=tool)
        # --pause-on escalation: a person sees the block and can let it through or change the value
        n = _turns.take(agent, phase, guard.label)
        answer = interrupts.interrupt(
            {"guardrail": guard.label, "phase": phase, "agent": agent, "tool": tool,
             "value": value, "blocked": decision.get("reason")},
            key=f"block:{agent}:{phase}:{guard.label}:{n}", workflow=workflow)
        verdict = interrupts.verdict(answer)
        if verdict[0] == "reject":
            raise GuardBlockedError(decision.get("reason") or "blocked", phase=phase,
                                    guard=guard.label, agent=agent, tool=tool)
        return verdict[1] if verdict[0] == "edit" else value
    payload = {"guardrail": guard.label, "phase": phase, "agent": agent, "tool": tool,
               "value": value, "escalation": decision.get("payload")}
    key = decision.get("key")
    if key is None or "{n}" in key:                  # numbered per run, replays included
        n = _turns.take(agent, phase, guard.label)
        key = (key or f"guardrail:{agent}:{phase}:{guard.label}:{{n}}").replace("{n}", str(n))
    if guard.point is not None:
        pauses.hit(guard.point)
    answer = interrupts.interrupt(payload, key=key, workflow=workflow)
    verdict = interrupts.verdict(answer)
    if verdict[0] == "reject":
        raise HumanRejectedError(verdict[2] or f"{guard.label} was rejected by a person",
                                 key=None)
    return verdict[1] if verdict[0] == "edit" else value


class _Turns:
    """Numbers the escalations of one guardrail, so that each has its own key."""

    def __init__(self) -> None:
        self._n: Dict[Tuple[str, str, str], int] = {}
        self._lock = threading.Lock()

    def take(self, agent: str, phase: str, label: str) -> int:
        with self._lock:
            n = self._n.get((agent, phase, label), 0) + 1
            self._n[(agent, phase, label)] = n
            return n

    def reset(self) -> None:
        with self._lock:
            self._n.clear()


_turns = _Turns()


def reset_counters() -> None:
    _turns.reset()


def run_sync(guards: Sequence[_Guard], workflow, agent: str, phase: str, value: Any, *,
             tool: Optional[str] = None, arguments: Optional[Dict[str, Any]] = None) -> Any:
    """Check ``value`` against ``guards`` in order; return it, as changed by any ``Modify``, or
    raise (``GuardBlockedError``, ``HumanRejectedError``)."""
    for guard in guards:
        payload = _payload(agent, getattr(workflow, "workflow_id", ""), phase, value, tool, arguments)
        decision = guard.node(agent).execute(workflow, payload)
        value = _apply(decision, guard, agent, phase, value, workflow, tool)
    return value


async def run_async(guards: Sequence[_Guard], workflow, agent: str, phase: str, value: Any, *,
                    tool: Optional[str] = None, arguments: Optional[Dict[str, Any]] = None) -> Any:
    from motif_ai.core.executor import offload
    for guard in guards:
        payload = _payload(agent, getattr(workflow, "workflow_id", ""), phase, value, tool, arguments)
        decision = await guard.node(agent).execute_async(workflow, payload)
        value = await offload(_apply, decision, guard, agent, phase, value, workflow, tool)
    return value


_CONTROL = re.compile(r"<motif_(state|recall)>.*?(?:</motif_\1>|\Z)", re.DOTALL)


def visible(text: str) -> str:
    """The reply as the person sees it (without the state and recall blocks)."""
    from motif_ai.core.state_protocol import strip_control_blocks
    return strip_control_blocks(text or "")


def with_visible(original: str, new_visible: str) -> str:
    """``original`` with its visible text replaced by ``new_visible``, the control blocks kept."""
    blocks = "".join(m.group(0) for m in _CONTROL.finditer(original or ""))
    return f"{new_visible}\n{blocks}" if blocks else new_visible
