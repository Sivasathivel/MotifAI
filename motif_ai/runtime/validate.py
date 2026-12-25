"""``validate PATH``: checks that need no import and no run (FR-CLI).

Nothing of the application is imported or executed.  What is checked:

* every ``.py`` file parses;
* the project's configuration loads, including ``[guardrails]``, ``[policy]`` and ``[hitl]``
  (guardrail ``function`` entries are checked for shape, not imported);
* the Agent OS variables that are set parse: ``MOTIF_AGENTOS_POLICY``, ``_RESOURCES``,
  ``_GUARDRAILS``;
* the interrupt points declared in the configuration are well formed, and ``--pause-on budget``
  has a limit to pause at;
* the names those points select exist in the code, where the code names them with string literals
  (``Workflow("x")``, ``AgentNode(wf, "A", ...)``, ``ServiceNode(wf, "n", ...)``); a selector that
  matches nothing is a *warning* (names can be built at run time);
* the static analysis totals (what ``explain`` shows), as notes.

Errors fail the check; warnings fail it only with ``strict``.
"""

from __future__ import annotations

import ast
import json
import os
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

SCHEMA = 1


def _literal(node: ast.AST) -> Optional[str]:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _call_name(node: ast.Call) -> str:
    func = node.func
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""


def names_in(tree: ast.AST) -> Tuple[Set[str], Set[str], Set[str], bool]:
    """``(workflows, agents, services, dynamic)`` named by string literals; ``dynamic`` when a
    node of those kinds is created with a name that is not a literal."""
    workflows: Set[str] = set()
    agents: Set[str] = set()
    services: Set[str] = set()
    dynamic = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        kind = _call_name(node)
        if kind == "Workflow":
            arg = node.args[0] if node.args else next(
                (k.value for k in node.keywords if k.arg == "name"), None)
            name = _literal(arg) if arg is not None else None
            (workflows.add(name) if name else None)
            dynamic = dynamic or name is None
        elif kind in ("AgentNode", "ServiceNode"):
            arg = node.args[1] if len(node.args) > 1 else next(
                (k.value for k in node.keywords if k.arg == "name"), None)
            name = _literal(arg) if arg is not None else None
            if name:
                (agents if kind == "AgentNode" else services).add(name)
            else:
                dynamic = True
    return workflows, agents, services, dynamic


def _selector_problems(config, workflows: Set[str], agents: Set[str], services: Set[str]
                       ) -> List[str]:
    out: List[str] = []
    named = agents | services
    for flag, values in (("--pause-before", config.hitl_pause_before),
                         ("--pause-after", config.hitl_pause_after)):
        for text in values:
            parts = text.split(":")
            if parts == ["*"]:
                continue
            if parts[0] != "*" and parts[0] not in workflows:
                out.append(f"{flag} {text}: no workflow named {parts[0]!r} in the code")
            elif len(parts) == 2 and parts[1] != "*" and parts[1] not in named:
                out.append(f"{flag} {text}: no agent or service node named {parts[1]!r} in the code")
    for text in config.hitl_approve:
        parts = text.split(":")
        if len(parts) == 3:
            if parts[0] != "*" and parts[0] not in workflows:
                out.append(f"--approve {text}: no workflow named {parts[0]!r} in the code")
            elif parts[1] != "*" and parts[1] not in agents:
                out.append(f"--approve {text}: no agent named {parts[1]!r} in the code")
    return out


def validate(path: str, *, config_file: Optional[str] = None,
             env: Optional[Mapping[str, str]] = None, strict: bool = False) -> Dict[str, Any]:
    from motif_ai.core import guardrails, pauses, policy
    from motif_ai.runtime import resources
    from motif_ai.runtime.analysis import analyse_file, python_files
    from motif_ai.runtime.config import ConfigError, load_config
    environment = os.environ if env is None else env
    errors: List[str] = []
    warnings: List[str] = []
    notes: List[str] = []

    files = python_files(path)
    workflows: Set[str] = set()
    agents: Set[str] = set()
    services: Set[str] = set()
    dynamic = False
    totals = {"functions": 0, "refused": 0, "sites": 0, "overlapped": 0}
    for file in files:
        report = analyse_file(file)
        if report.error:
            errors.append(f"{file}: {report.error}")
            continue
        try:
            with open(file, "rb") as handle:
                tree = ast.parse(handle.read(), file)
        except (SyntaxError, ValueError, OSError) as exc:        # analyse_file reports it too
            errors.append(f"{file}: {type(exc).__name__}: {exc}")
            continue
        found = names_in(tree)
        workflows |= found[0]
        agents |= found[1]
        services |= found[2]
        dynamic = dynamic or found[3]
        for key in totals:
            totals[key] += report.totals()[key]
    notes.append(f"{len(files)} file(s); {totals['functions']} function(s) analysed, "
                 f"{totals['sites']} managed call site(s), {totals['overlapped']} started early, "
                 f"{totals['refused']} function(s) the analyser refuses")

    start = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    config = None
    try:
        config, _ = load_config(start, config_file=config_file, env=environment)
    except ConfigError as exc:
        errors.append(f"configuration: {exc}")

    merged = None
    if config is not None:
        try:
            guardrails.compile_spec(config.guardrails_spec() or None, "config", resolve=False)
        except ValueError as exc:
            errors.append(f"[guardrails]: {exc}")
        try:
            pauses.configure(config.hitl_approve, config.hitl_pause_before,
                             config.hitl_pause_after, config.hitl_pause_on)
        except ValueError as exc:
            errors.append(f"[hitl]: {exc}")
        finally:
            pauses.configure()
        try:
            local = config.policy_spec()
            merged = policy.parse(local, "[policy]") if local else None
        except ValueError as exc:
            errors.append(str(exc))
    raw = environment.get("MOTIF_AGENTOS_POLICY")
    if raw and raw.strip():
        try:
            merged = policy.merge(merged, policy.parse(json.loads(raw), "MOTIF_AGENTOS_POLICY"))
        except ValueError as exc:
            errors.append(f"MOTIF_AGENTOS_POLICY: {exc}")
    if config is not None and "budget" in config.hitl_pause_on and (
            merged is None or not merged.limited()):
        errors.append("[hitl] pause_on budget needs max_turns or max_tokens in the policy")
    try:
        resources.parse_contract(environment.get(resources.CONTRACT_ENV))
    except ValueError as exc:
        errors.append(str(exc))
    raw = environment.get("MOTIF_AGENTOS_GUARDRAILS")
    if raw and raw.strip():
        try:
            guardrails.compile_spec(json.loads(raw), "agentos", mandatory=True, resolve=False)
        except ValueError as exc:
            errors.append(f"MOTIF_AGENTOS_GUARDRAILS: {exc}")

    if config is not None and (config.hitl_approve or config.hitl_pause_before
                               or config.hitl_pause_after):
        if not (workflows or agents or services):
            notes.append("the code names no workflow, agent or node with a string literal: "
                         "interrupt point selectors were not checked against it")
        else:
            problems = _selector_problems(config, workflows, agents, services)
            for text in problems:
                warnings.append(text + (" (names built at run time are not seen)" if dynamic else ""))

    ok = not errors and not (strict and warnings)
    return {"schema": SCHEMA, "path": path, "ok": ok, "errors": errors, "warnings": warnings,
            "notes": notes, "names": {"workflows": sorted(workflows), "agents": sorted(agents),
                                      "services": sorted(services)}, "analysis": totals}
