"""Evaluation (FR-EVAL-01..04, spec 14E): cases that check what an application did.

A *case* is one named scenario: how to start it (``source``, a recorded run to replay, or ``entry`` and ``args``,
a script to run), and what to expect of it (``expect``).  A *suite* is a file or a folder of cases.

Two modes.  ``recorded`` replays the case's source run against the code as it is now, with every op answered from
the record: no model and no tool is called, so a change in the application's own logic is tested at no cost.  The
replay is forced (the code is expected to differ from the record's); a call the record does not answer is a
divergence and fails the case.  ``live`` runs the script for real (it costs what the models cost) and judges the
run it made.  Each case runs in its own process, so a case cannot disturb the next one or this one.

What a check reads: the application's standard output (``output``), the record of the run that was judged (the
replayed source in recorded mode, the new run in live mode) for the trajectory, memory, tokens, cost and time.  A
check that cannot be made (a cost with no price, a rubric in recorded mode) is never a pass.  Results are stored as
a run of kind ``eval`` with a row per case; ``--json`` and JUnit XML are for CI.
"""
from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

try:                                         # pragma: no cover - 3.11+
    import tomllib
except ImportError:                          # pragma: no cover
    import tomli as tomllib                  # type: ignore[no-redef]

MODES = ("recorded", "live")
ORDERS = ("exact", "subsequence", "set")
DEFAULT_TIMEOUT_S = 600.0
MAX_JOBS = 16                                # cases run at once, at most
STDOUT_CAP = 4 * 1024 * 1024                 # standard output kept for the checks
EXCERPT = 200
_NAME = re.compile(r"[A-Za-z0-9_.:-][A-Za-z0-9_. :-]{0,127}")
_CASE_KEYS = {"name", "source", "entry", "args", "timeout_s", "expect"}
_EXPECT_KEYS = {"trajectory", "order", "output", "memory", "budget", "exit_code"}
_OUTPUT_KEYS = {"exact", "contains", "regex", "schema", "rubric", "agent", "judge"}
_MEMORY_KEYS = {"agent", "variable", "equals"}
_BUDGET_KEYS = {"tokens", "cost_usd", "latency_s"}
_STEP_KEYS = {"agent", "node", "tool"}


class EvalError(ValueError):
    """A suite or a case that cannot be used; the message says which and why."""


@dataclass
class Case:
    name: str
    source: Optional[str] = None
    entry: Optional[str] = None
    args: List[str] = field(default_factory=list)
    timeout_s: float = DEFAULT_TIMEOUT_S
    expect: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Suite:
    path: str
    cases: List[Case]
    judge: Optional[str] = None
    threshold: float = 0.7


@dataclass
class Check:
    name: str
    ok: bool
    message: str = ""


@dataclass
class CaseResult:
    name: str
    status: str                              # passed | failed | error | skipped
    mode: str
    checks: List[Check] = field(default_factory=list)
    duration_s: float = 0.0
    run_id: Optional[str] = None             # the run that was judged (recorded: the source) or made (live)
    application_id: Optional[str] = None
    message: str = ""
    cost_usd: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "status": self.status, "mode": self.mode, "duration_s": round(self.duration_s, 3),
                "run_id": self.run_id, "message": self.message, "cost_usd": self.cost_usd,
                "checks": [{"name": c.name, "ok": c.ok, "message": c.message} for c in self.checks]}


# -- loading -----------------------------------------------------------------------------------
def load_suite(path: str) -> Suite:
    """A suite from a ``.toml`` or ``.json`` file, or every such file of a folder (in name order)."""
    if os.path.isdir(path):
        files = sorted(os.path.join(path, n) for n in os.listdir(path) if n.endswith((".toml", ".json")))
        if not files:
            raise EvalError(f"{path}: no .toml or .json files")
    elif os.path.isfile(path):
        files = [path]
    else:
        raise EvalError(f"{path}: no such file or folder")
    cases: List[Case] = []
    judge, threshold = None, 0.7
    for file in files:
        data = _read(file)
        extra = set(data) - {"case", "eval"}
        if extra:
            raise EvalError(f"{file}: unknown top-level key(s) {sorted(extra)}; use [[case]] and [eval]")
        settings = data.get("eval") or {}
        if not isinstance(settings, dict) or set(settings) - {"judge", "threshold"}:
            raise EvalError(f"{file}: [eval] takes judge and threshold only")
        if "judge" in settings:
            judge = _text(settings["judge"], f"{file}: [eval] judge")
        if "threshold" in settings:
            threshold = _number(settings["threshold"], f"{file}: [eval] threshold", low=0.0, high=1.0)
        listed = data.get("case")
        if not isinstance(listed, list) or not listed:
            raise EvalError(f"{file}: no [[case]] tables")
        cases.extend(_case(item, file) for item in listed)
    seen = set()
    for case in cases:
        if case.name in seen:
            raise EvalError(f"two cases are named {case.name!r}")
        seen.add(case.name)
    return Suite(path=path, cases=cases, judge=judge, threshold=threshold)


def _read(file: str) -> Dict[str, Any]:
    try:
        with open(file, "rb") as handle:
            raw = handle.read()
        data = tomllib.loads(raw.decode("utf-8")) if file.endswith(".toml") else json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:           # tomllib errors are ValueError
        raise EvalError(f"{file}: cannot read ({exc})") from None
    if not isinstance(data, dict):
        raise EvalError(f"{file}: expected a table of cases")
    return data


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvalError(f"{what} must be non-empty text")
    return value


def _number(value: Any, what: str, low: Optional[float] = None, high: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EvalError(f"{what} must be a finite number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise EvalError(f"{what} must be between {low} and {high}")
    return float(value)


def _case(item: Any, file: str) -> Case:
    if not isinstance(item, dict):
        raise EvalError(f"{file}: a [[case]] must be a table")
    unknown = set(item) - _CASE_KEYS
    if unknown:
        raise EvalError(f"{file}: case has unknown key(s) {sorted(unknown)}; known: {sorted(_CASE_KEYS)}")
    name = _text(item.get("name"), f"{file}: a case's name")
    if not _NAME.fullmatch(name):
        raise EvalError(f"{file}: case name {name!r}: use up to 128 letters, digits, space and _ . : -")
    where = f"case {name!r}"
    case = Case(name=name)
    if "source" in item:
        case.source = _text(item["source"], f"{where}: source")
    if "entry" in item:
        case.entry = _text(item["entry"], f"{where}: entry")
    if case.source is None and case.entry is None:
        raise EvalError(f"{where}: give source (a recorded run, for recorded mode) or entry (a script, for live)")
    args = item.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise EvalError(f"{where}: args must be a list of text")
    case.args = list(args)
    if "timeout_s" in item:
        case.timeout_s = _number(item["timeout_s"], f"{where}: timeout_s", low=1.0)
    case.expect = _expect(item.get("expect", {}), where)
    return case


def _expect(expect: Any, where: str) -> Dict[str, Any]:
    if not isinstance(expect, dict):
        raise EvalError(f"{where}: expect must be a table")
    unknown = set(expect) - _EXPECT_KEYS
    if unknown:
        raise EvalError(f"{where}: expect has unknown key(s) {sorted(unknown)}; known: {sorted(_EXPECT_KEYS)}")
    out: Dict[str, Any] = {}
    if "trajectory" in expect:
        steps = expect["trajectory"]
        if not isinstance(steps, list) or not steps:
            raise EvalError(f"{where}: trajectory must be a non-empty list")
        out["trajectory"] = [_step(s, where) for s in steps]
    order = expect.get("order", "subsequence")
    if order not in ORDERS:
        raise EvalError(f"{where}: order {order!r}: use one of {', '.join(ORDERS)}")
    out["order"] = order
    if "output" in expect:
        out["output"] = _output(expect["output"], where)
    if "memory" in expect:
        mem = expect["memory"]
        if not isinstance(mem, dict) or set(mem) != _MEMORY_KEYS:
            raise EvalError(f"{where}: memory needs agent, variable and equals (and nothing else)")
        out["memory"] = {"agent": _text(mem["agent"], f"{where}: memory.agent"),
                         "variable": _text(mem["variable"], f"{where}: memory.variable"), "equals": mem["equals"]}
    if "budget" in expect:
        budget = expect["budget"]
        if not isinstance(budget, dict) or not budget or set(budget) - _BUDGET_KEYS:
            raise EvalError(f"{where}: budget takes {sorted(_BUDGET_KEYS)}")
        out["budget"] = {k: _number(v, f"{where}: budget.{k}", low=0.0) for k, v in budget.items()}
    if "exit_code" in expect:
        code = expect["exit_code"]
        if isinstance(code, bool) or not isinstance(code, int):
            raise EvalError(f"{where}: exit_code must be an integer")
        out["exit_code"] = code
    return out


def _step(step: Any, where: str) -> Tuple[str, str]:
    """A trajectory step as (kind, name): ``"Agent"`` (an agent or a service node), ``{tool = "t"}``,
    ``{agent = "A"}``, ``{node = "N"}`` or ``{tool = "t", approval = true}`` (a call of the tool that a person
    approved: kind ``approved_tool``)."""
    if isinstance(step, str) and step.strip():
        return ("any", step)
    if isinstance(step, dict) and set(step) == {"tool", "approval"}:
        if step["approval"] is not True:
            raise EvalError(f"{where}: approval must be true (a step that must not have been approved is not "
                            f"supported): {step!r}")
        return ("approved_tool", _text(step["tool"], f"{where}: trajectory tool"))
    if isinstance(step, dict) and len(step) == 1 and set(step) <= _STEP_KEYS:
        (kind, name), = step.items()
        return (kind, _text(name, f"{where}: trajectory {kind}"))
    raise EvalError(f"{where}: a trajectory step is a name, or a table with exactly one of "
                    f"{sorted(_STEP_KEYS)} (or {{tool = 't', approval = true}}): {step!r}")


def _output(output: Any, where: str) -> Dict[str, Any]:
    if not isinstance(output, dict) or not output or set(output) - _OUTPUT_KEYS:
        raise EvalError(f"{where}: output takes {sorted(_OUTPUT_KEYS)}")
    out = dict(output)
    if "contains" in out:
        items = out["contains"]
        if isinstance(items, str):
            items = [items]
        if not isinstance(items, list) or not all(isinstance(i, str) and i for i in items):
            raise EvalError(f"{where}: output.contains must be text or a list of text")
        out["contains"] = items
    if "regex" in out:
        try:
            re.compile(_text(out["regex"], f"{where}: output.regex"))
        except re.error as exc:
            raise EvalError(f"{where}: output.regex: {exc}") from None
    if "exact" in out and not isinstance(out["exact"], str):
        raise EvalError(f"{where}: output.exact must be text")
    for key in ("rubric", "agent", "judge"):
        if key in out:
            _text(out[key], f"{where}: output.{key}")
    if "judge" in out and "rubric" not in out:
        raise EvalError(f"{where}: output.judge names the model that scores output.rubric; give a rubric")
    if "schema" in out:
        if not isinstance(out["schema"], dict):
            raise EvalError(f"{where}: output.schema must be a JSON Schema table")
        problem = _schema_problem(out["schema"])
        if problem:
            raise EvalError(f"{where}: output.schema: {problem}")
    return out


# -- JSON Schema: the library when it is installed, else a subset that refuses what it cannot check ----------
_SUBSET = {"type", "required", "properties", "items", "enum", "minimum", "maximum", "minLength", "maxLength",
           "additionalProperties", "description", "title", "const"}
_TYPES = {"string": str, "boolean": bool, "array": list, "object": dict, "null": type(None)}


def _schema_problem(schema: Mapping[str, Any]) -> Optional[str]:
    try:
        import jsonschema                                        # noqa: F401
        return None
    except ImportError:
        pass
    for key, value in schema.items():
        if key not in _SUBSET:
            return f"keyword {key!r} needs the jsonschema package (supported without it: {sorted(_SUBSET)})"
        if key == "properties" and isinstance(value, dict):
            for sub in value.values():
                problem = _schema_problem(sub) if isinstance(sub, dict) else None
                if problem:
                    return problem
        if key == "items" and isinstance(value, dict):
            problem = _schema_problem(value)
            if problem:
                return problem
    return None


def validate_schema(value: Any, schema: Mapping[str, Any]) -> List[str]:
    """Problems of ``value`` against ``schema`` (an empty list when it fits)."""
    try:
        import jsonschema
    except ImportError:
        return _subset(value, schema, "$")
    return [f"{'/'.join(str(p) for p in e.absolute_path) or '$'}: {e.message}"
            for e in jsonschema.Draft202012Validator(schema).iter_errors(value)][:5]


def _subset(value: Any, schema: Mapping[str, Any], path: str) -> List[str]:
    out: List[str] = []
    kind = schema.get("type")
    if kind is not None:
        if kind == "number":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif kind == "integer":
            ok = isinstance(value, int) and not isinstance(value, bool)
        else:
            ok = kind in _TYPES and isinstance(value, _TYPES[kind])
        if not ok:
            return [f"{path}: expected {kind}"]
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{path}: not one of {schema['enum']}")
    if "const" in schema and value != schema["const"]:
        out.append(f"{path}: not {schema['const']!r}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            out.append(f"{path}: below {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            out.append(f"{path}: above {schema['maximum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            out.append(f"{path}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            out.append(f"{path}: longer than {schema['maxLength']}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                out.append(f"{path}: missing {key!r}")
        props = schema.get("properties", {})
        for key, sub in props.items():
            if key in value:
                out.extend(_subset(value[key], sub, f"{path}.{key}"))
        if schema.get("additionalProperties") is False:
            out.extend(f"{path}: unexpected {k!r}" for k in value if k not in props)
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            out.extend(_subset(item, schema["items"], f"{path}[{index}]"))
    return out[:5]


# -- the record of a run -----------------------------------------------------------------------
@dataclass
class Record:
    steps: List[Tuple[str, str]]             # ("agent"|"node"|"tool", name) in issue order
    tokens: int
    cost_usd: Optional[float]
    unpriced: List[str]
    duration_s: Optional[float]
    replies: Dict[str, str]                  # agent -> its last reply
    variables: Dict[str, Dict[str, Any]]     # agent -> variable -> value, as its last turn left them
    approved: frozenset = frozenset()        # indexes in ``steps`` of tool calls a person approved


def _approved_tool(node: str) -> Optional[str]:
    """The tool an approval interrupt (``interrupt:approve:<workflow>:<agent>:<tool>:<n>``) is for.  The key is
    all the record is sure to hold; a tool name with ``:`` in it is cut at its last one."""
    if not node.startswith("interrupt:approve:"):
        return None
    parts = node[len("interrupt:approve:"):].rsplit(":", 2)
    return parts[1] if len(parts) == 3 and parts[1] else None


def read_record(store: Any, run_id: str, prices: Optional[Mapping[str, Mapping[str, float]]] = None) -> Record:
    from motif_ai.runtime import stats
    from motif_ai.runtime.inspection import _json, _text as blob_text
    steps: List[Tuple[str, str]] = []
    row = stats._row("x")
    unpriced: List[str] = []
    replies: Dict[str, str] = {}
    variables: Dict[str, Dict[str, Any]] = {}
    approvals: Dict[str, int] = {}               # tool -> approvals that were not rejected
    for op in store._query("SELECT * FROM ops WHERE run_id=? ORDER BY seq, op_id", (run_id,)):
        if op["kind"] == "service":
            node = op.get("node_id") or "-"
            steps.append(("node", node))
            tool = _approved_tool(node)
            if tool is not None and not op.get("error_json"):
                approvals[tool] = approvals.get(tool, 0) + 1
            continue
        agent = op.get("agent_id") or "-"
        steps.append(("agent", agent))
        turn = (store._query("SELECT * FROM turn_provenance WHERE run_id=? AND op_id=?", (run_id, op["op_id"])) or [None])[0]
        if not turn:
            continue
        phases = _json(store, turn.get("phases_json")) or {}
        for tool in phases.get("tools") or []:
            if isinstance(tool, dict) and tool.get("name"):
                steps.append(("tool", str(tool["name"])))
        for request in _json(store, turn.get("model_json")) or []:
            before = row["unpriced"]
            stats._add_request(row, request, request.get("served") or request.get("model") or "-", prices or {})
            if row["unpriced"] > before:
                unpriced.append(str(request.get("served") or request.get("model") or "-"))
        reply = blob_text(store, turn.get("reply_text"))
        if reply:
            replies[agent] = reply
        written = _json(store, turn.get("written_json")) or {}
        if isinstance(written, dict) and isinstance(written.get("state_variables"), dict):
            variables[agent] = {k: (v.get("value") if isinstance(v, dict) else v)
                                for k, v in written["state_variables"].items()}
    approved, left = set(), dict(approvals)          # an approval answers the next call of its tool
    for index, (kind, name) in enumerate(steps):
        if kind == "tool" and left.get(name):
            approved.add(index)
            left[name] -= 1
    run = (store._query("SELECT started, ended FROM runs WHERE run_id=?", (run_id,)) or [{}])[0]
    duration = (run["ended"] - run["started"]) if run.get("ended") and run.get("started") else None
    return Record(steps=steps, tokens=row["prompt_tokens"] + row["completion_tokens"],
                  cost_usd=round(row["cost_usd"], 8) if row["priced"] else None,
                  unpriced=sorted(set(unpriced)), duration_s=duration, replies=replies, variables=variables,
                  approved=frozenset(approved))


# -- checks ------------------------------------------------------------------------------------
def _matches(step: Tuple[str, str], want: Tuple[str, str], approved: bool = False) -> bool:
    kind, name = want
    if kind == "approved_tool":
        return step[0] == "tool" and step[1] == name and approved
    return step[1] == name and (kind == "any" and step[0] in ("agent", "node") or kind == step[0])


def check_trajectory(record: Record, want: Sequence[Tuple[str, str]], order: str) -> Check:
    have = [(h, i in record.approved) for i, h in enumerate(record.steps)]
    label = " > ".join(n + (" (approved)" if k == "approved_tool" else "") for k, n in want)
    seen = " > ".join(h[1] + (" (approved)" if a else "") for h, a in have) or "(nothing)"
    if order == "exact":
        ok = len(have) == len(want) and all(_matches(h, w, a) for (h, a), w in zip(have, want))
    elif order == "subsequence":
        it = iter(have)
        ok = all(any(_matches(h, w, a) for h, a in it) for w in want)
    else:
        ok = all(any(_matches(h, w, a) for h, a in have) for w in want) and \
            all(any(_matches(h, w, a) for w in want) for h, a in have)
    return Check(f"trajectory ({order})", ok, "" if ok else f"expected {label}; the run did {seen}")


def check_budget(record: Record, budget: Mapping[str, float], took_s: Optional[float]) -> List[Check]:
    out: List[Check] = []
    if "tokens" in budget:
        ok = record.tokens <= budget["tokens"]
        out.append(Check("budget tokens", ok, "" if ok else f"{record.tokens} tokens, budget {budget['tokens']:g}"))
    if "cost_usd" in budget:
        if record.unpriced or record.cost_usd is None:
            what = ", ".join(record.unpriced) or "any model"
            out.append(Check("budget cost_usd", False, f"cost unknown: no price for {what} (give one in [prices])"))
        else:
            ok = record.cost_usd <= budget["cost_usd"]
            out.append(Check("budget cost_usd", ok, "" if ok else f"${record.cost_usd:.6f}, budget ${budget['cost_usd']:g}"))
    if "latency_s" in budget:
        taken = record.duration_s if record.duration_s is not None else took_s
        if taken is None:
            out.append(Check("budget latency_s", False, "the run's time is not recorded"))
        else:
            ok = taken <= budget["latency_s"]
            out.append(Check("budget latency_s", ok, "" if ok else f"{taken:.2f}s, budget {budget['latency_s']:g}s"))
    return out


def check_memory(record: Record, want: Mapping[str, Any]) -> Check:
    agent, variable = want["agent"], want["variable"]
    mine = record.variables.get(agent)
    if mine is None:
        return Check("memory", False, f"agent {agent!r} left no state in the record")
    if variable not in mine:
        return Check("memory", False, f"{agent}.{variable} is not set (it has: {sorted(mine)})")
    ok = mine[variable] == want["equals"]
    return Check("memory", ok, "" if ok else f"{agent}.{variable} is {mine[variable]!r}, expected {want['equals']!r}")


Judge = Callable[[str, str], Tuple[float, str, Dict[str, Any]]]      # (rubric, text) -> score, reason, record


def check_output(text: str, expect: Mapping[str, Any], redact: Callable[[str], str], mode: str,
                 judge: Optional[Judge], threshold: float, judged: List[Dict[str, Any]]) -> List[Check]:
    out: List[Check] = []

    def excerpt() -> str:
        flat = " ".join(text.split())
        return redact(flat[:EXCERPT]) + ("..." if len(flat) > EXCERPT else "")
    if "exact" in expect:
        ok = text.strip() == expect["exact"].strip()
        out.append(Check("output exact", ok, "" if ok else f"output is {excerpt()!r}"))
    for needle in expect.get("contains", []):
        ok = needle in text
        out.append(Check(f"output contains {needle[:40]!r}", ok, "" if ok else f"not in the output: {excerpt()!r}"))
    if "regex" in expect:
        ok = re.search(expect["regex"], text, re.MULTILINE) is not None
        out.append(Check("output regex", ok, "" if ok else f"no match in {excerpt()!r}"))
    if "schema" in expect:
        try:
            problems = validate_schema(json.loads(text.strip()), expect["schema"])
        except ValueError:
            problems = [f"the output is not JSON: {excerpt()!r}"]
        out.append(Check("output schema", not problems, "; ".join(redact(p) for p in problems)))
    if "rubric" in expect:
        if mode != "live" or judge is None:
            out.append(Check("output rubric", False, "needs --mode live and a judge ([eval] judge or --judge): "
                                                      "not checked"))
        else:
            try:
                score, reason, trace = judge(expect["rubric"], text)
            except Exception as exc:                           # noqa: BLE001 - the judge is a model call
                out.append(Check("output rubric", False, f"the judge failed ({type(exc).__name__}: {redact(str(exc))[:200]})"))
            else:
                judged.append({k: redact(v) if isinstance(v, str) else v for k, v in trace.items()})
                ok = score >= threshold
                out.append(Check("output rubric", ok, f"score {score:g} (needs {threshold:g}): {redact(reason)[:200]}"
                                 if not ok else ""))
    return out


def llm_judge(model: str, prices: Optional[Mapping[str, Any]] = None) -> Judge:
    """A judge that asks ``model`` to grade a text against a rubric (an ordinary model call: it costs and needs
    the model's key in the environment).  The judge's model, prompt, reply and what it used (tokens, and the cost
    when the model has a price) are returned for the case's record, and its cost counts toward ``--max-cost``."""
    def judge(rubric: str, text: str) -> Tuple[float, str, Dict[str, Any]]:
        import contextvars
        from motif_ai.core.llm import LLM
        from motif_ai.core.observability import LLMRequestEnd, bind_call
        used: List[Any] = []

        class Tally:                                           # what the judge's requests used
            def on_event(self, event: Any) -> None:
                if isinstance(event, LLMRequestEnd):
                    used.append(event)
        prompt = ("You grade an answer against a rubric. Reply with only a JSON object "
                  '{"score": a number from 0 to 1, "reason": one sentence}.\n\n'
                  f"RUBRIC:\n{rubric}\n\nANSWER:\n{text[:20000]}")
        context = contextvars.copy_context()
        context.run(bind_call, Tally(), "", "")
        reply = context.run(LLM(model=model).generate, prompt)
        found = re.search(r"\{.*\}", reply, re.DOTALL)
        usage: Dict[str, Any] = {"prompt_tokens": sum(e.prompt_tokens for e in used),
                                 "completion_tokens": sum(e.completion_tokens for e in used)}
        costs = [e.cost_usd for e in used]
        if used and all(c is not None for c in costs):
            usage["cost_usd"] = round(sum(costs), 8)
        else:
            from motif_ai.core import pricing
            price = pricing.lookup(prices or {}, (used[-1].served_model or used[-1].model) if used else model) \
                or pricing.lookup(prices or {}, model)
            if price is not None and used:
                usage["cost_usd"] = pricing.cost_usd(price, usage["prompt_tokens"], usage["completion_tokens"], {})
        try:
            data = json.loads(found.group(0)) if found else {}
            return _number(data["score"], "score", low=0.0, high=1.0), str(data.get("reason", "")), \
                {"judge_model": model, "prompt": prompt, "reply": reply, **usage}
        except (ValueError, KeyError, EvalError):
            raise ValueError("the judge's reply was not {\"score\": 0..1, \"reason\": ...}") from None
    return judge


# -- running a case ----------------------------------------------------------------------------
def _spawn(cmd: List[str], timeout_s: float, env: Mapping[str, str]) -> Tuple[Optional[int], str, str, bool]:
    """Run ``cmd`` in its own process group; (exit code, stdout, stderr, timed out).  A case that outlives its
    time takes its whole group down."""
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, errors="replace", env=dict(env), start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return proc.returncode, out[:STDOUT_CAP], err[-4000:], False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            proc.kill()
        out, err = proc.communicate()
        return None, (out or "")[:STDOUT_CAP], (err or "")[-4000:], True


_PAYLOAD = re.compile(r'\{\n  "schema": 1,')


def _split_payload(stdout: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """``replay --json`` prints its report after the application's own output."""
    marks = list(_PAYLOAD.finditer(stdout))
    if not marks:
        return stdout, None
    start = marks[-1].start()
    try:
        return stdout[:start], json.loads(stdout[start:])
    except ValueError:
        return stdout, None


class Runner:
    """Runs the cases of a suite.  ``prices`` and ``redact`` come from the configuration; ``judge`` is for rubrics."""

    def __init__(self, suite: Suite, mode: str, *, prices: Optional[Mapping[str, Any]] = None,
                 judge: Optional[Judge] = None, redact: Optional[Callable[[str], str]] = None,
                 max_cost: Optional[float] = None, env: Optional[Mapping[str, str]] = None,
                 eval_id: str = "", jobs: int = 1,
                 judge_for: Optional[Callable[[str], Judge]] = None) -> None:
        if mode not in MODES:
            raise EvalError(f"--mode {mode!r}: use recorded or live")
        if isinstance(jobs, bool) or not isinstance(jobs, int) or not 1 <= jobs <= MAX_JOBS:
            raise EvalError(f"--jobs {jobs!r}: use a whole number from 1 to {MAX_JOBS}")
        self.jobs = jobs
        self._judge_for = judge_for              # a case's own judge model -> a judge (default: a model call)
        self._judges: Dict[str, Judge] = {}
        self._lock = threading.Lock()
        self.suite, self.mode = suite, mode
        self.prices = prices or {}
        self.judge = judge
        self.redact = redact or (lambda s: s)
        self.max_cost = max_cost
        self.env = dict(os.environ if env is None else env)
        self.eval_id = eval_id
        self.spent = 0.0
        self.unpriced_spend: List[str] = []

    def run(self, only: Sequence[str] = ()) -> List[CaseResult]:
        chosen = [c for c in self.suite.cases if not only or c.name in only]
        missing = sorted(set(only) - {c.name for c in self.suite.cases})
        if missing:
            raise EvalError(f"no case named {', '.join(map(repr, missing))}")
        if self.jobs == 1 or len(chosen) < 2:
            return [self._turn(case, number) for number, case in enumerate(chosen, 1)]
        # Several at once, each in its own process; the results keep the suite's order.  --max-cost is looked at
        # as each case starts, so up to jobs-1 cases already running may spend past it.
        with ThreadPoolExecutor(max_workers=min(self.jobs, len(chosen)), thread_name_prefix="motif-eval") as pool:
            futures = [pool.submit(self._turn, case, number) for number, case in enumerate(chosen, 1)]
            return [f.result() for f in futures]

    def _turn(self, case: Case, number: int) -> CaseResult:
        if self.mode == "live" and self.max_cost is not None:
            with self._lock:
                spent = self.spent
            if spent >= self.max_cost:
                return CaseResult(case.name, "skipped", self.mode,
                                  message=f"--max-cost ${self.max_cost:g} reached (${spent:.4f} spent)")
        return self.run_case(case, number)

    def _spend(self, cost: Optional[float], unpriced: Sequence[str] = ()) -> None:
        with self._lock:
            if cost is not None:
                self.spent += cost
            for name in unpriced:
                if name not in self.unpriced_spend:
                    self.unpriced_spend.append(name)

    def run_case(self, case: Case, number: int) -> CaseResult:
        started = time.time()
        try:
            result = self._recorded(case) if self.mode == "recorded" else self._live(case, number)
        except Exception as exc:                                # noqa: BLE001 - one case must not end the suite
            result = CaseResult(case.name, "error", self.mode, message=f"{type(exc).__name__}: {self.redact(str(exc))[:300]}")
        result.duration_s = time.time() - started
        return result

    # -- recorded: replay the source against the code as it is ----------------------------
    def _recorded(self, case: Case) -> CaseResult:
        if not case.source:
            return CaseResult(case.name, "skipped", self.mode, message="no source: this case is for live mode")
        cmd = [sys.executable, "-m", "motif_ai", "replay", case.source, "--force", "--json", "-p", "error"]
        if case.args:
            cmd += ["--", *case.args]
        code, out, err, timed_out = _spawn(cmd, case.timeout_s, self.env)
        if timed_out:
            return CaseResult(case.name, "error", self.mode, message=f"timed out after {case.timeout_s:g}s")
        text, payload = _split_payload(out)
        if payload is None:
            return CaseResult(case.name, "error", self.mode, message=f"replay did not report (exit {code}): "
                              + self.redact(err.strip().splitlines()[-1] if err.strip() else "no message")[:300])
        result = CaseResult(case.name, "passed", self.mode, run_id=payload.get("source_run_id"))
        if payload.get("status") == "diverged":
            report = payload.get("report") or {}
            result.checks.append(Check("replay", False, "the code diverged from the record: "
                                       + self.redact(json.dumps(report, default=str))[:300]))
            result.status, result.message = "failed", result.checks[0].message
            return result
        return self._judge(result, case, text, payload.get("app_exit") if payload.get("app_exit") is not None else code)

    # -- live: run the script, judge the run it made --------------------------------------
    def _live(self, case: Case, number: int) -> CaseResult:
        if not case.entry:
            return CaseResult(case.name, "skipped", self.mode, message="no entry: this case is for recorded mode")
        tag = f"{self.eval_id[:8]}.{number}"
        cmd = [sys.executable, "-m", "motif_ai", "run", case.entry, "--tag", f"motif.eval={tag}", "-p", "error"]
        if case.args:
            cmd += ["--", *case.args]
        code, out, err, timed_out = _spawn(cmd, case.timeout_s, self.env)
        if timed_out:
            return CaseResult(case.name, "error", self.mode, message=f"timed out after {case.timeout_s:g}s")
        result = CaseResult(case.name, "passed", self.mode)
        made = find_tagged_run("motif.eval", tag)
        if made is None:
            result.status, result.message = "error", "the run was not recorded (is the run store available?)"
            return result
        result.run_id, result.application_id = made
        return self._judge(result, case, out, code)

    def _judge(self, result: CaseResult, case: Case, text: str, app_exit: Optional[int]) -> CaseResult:
        from motif_ai.runtime.runstore import AmbiguousRun, RunNotFound, find_run
        expect = case.expect
        want_exit = expect.get("exit_code", 0)
        result.checks.append(Check("exit code", app_exit == want_exit,
                                   "" if app_exit == want_exit else f"exited {app_exit}, expected {want_exit}"))
        record: Optional[Record] = None
        needs_record = any(k in expect for k in ("trajectory", "memory", "budget")) or \
            (expect.get("output") or {}).get("agent") or self.mode == "live"
        if result.run_id:                                       # always: it names the application the eval belongs to
            try:
                store, row = find_run(result.run_id)
            except (RunNotFound, AmbiguousRun) as exc:
                result.checks.append(Check("record", False, str(exc)))
            else:
                try:
                    result.application_id = row["application_id"]
                    result.run_id = row["run_id"]
                    if needs_record:
                        record = read_record(store, row["run_id"], self.prices)
                finally:
                    store.close()
        if record is not None:
            result.cost_usd = record.cost_usd
            if self.mode == "live":
                self._spend(record.cost_usd, record.unpriced)
        return self._finish(result, case, record, text)

    def _judge_of(self, out_expect: Mapping[str, Any]) -> Optional[Judge]:
        """The case's own judge model, else the one given for the run (--judge, else the suite's [eval] judge)."""
        model = out_expect.get("judge")
        if not model:
            return self.judge
        if self.mode != "live":
            return None
        with self._lock:
            if model not in self._judges:
                self._judges[model] = self._judge_for(model) if self._judge_for else llm_judge(model, self.prices)
            return self._judges[model]

    def _count_judges(self, result: CaseResult, judged: Sequence[Mapping[str, Any]]) -> None:
        """What the judge's calls cost is part of the case's cost and of --max-cost.  A call with tokens and no
        price is named as unpriced, never counted as free."""
        total, unpriced = None, []
        for call in judged:
            if call.get("cost_usd") is not None:
                total = (total or 0.0) + call["cost_usd"]
            elif call.get("prompt_tokens") or call.get("completion_tokens"):
                unpriced.append(str(call.get("judge_model") or "judge"))
        if total is not None:
            result.cost_usd = round((result.cost_usd or 0.0) + total, 8)
        if self.mode == "live":
            self._spend(total, unpriced)

    def _finish(self, result: CaseResult, case: Case, record: Optional[Record], text: str) -> CaseResult:
        expect = case.expect
        if record is not None:
            if "trajectory" in expect:
                result.checks.append(check_trajectory(record, expect["trajectory"], expect["order"]))
            if "memory" in expect:
                result.checks.append(check_memory(record, expect["memory"]))
            if "budget" in expect:
                result.checks.extend(check_budget(record, expect["budget"], result.duration_s or None))
        elif any(k in expect for k in ("trajectory", "memory", "budget")) \
                and not any(c.name == "record" for c in result.checks):
            result.checks.append(Check("record", False, "no record to check the trajectory, memory or budget against"))
        out_expect = expect.get("output")
        if out_expect:
            subject = text
            if out_expect.get("agent"):
                subject = (record.replies.get(out_expect["agent"]) if record else None) or ""
                if not subject:
                    result.checks.append(Check("output agent", False,
                                               f"the record has no reply of agent {out_expect['agent']!r}"))
            judged: List[Dict[str, Any]] = []
            result.checks.extend(check_output(subject, out_expect, self.redact, self.mode,
                                              self._judge_of(out_expect), self.suite.threshold, judged))
            if judged:
                result.message = json.dumps({"judge": judged})
                self._count_judges(result, judged)
        failed = [c for c in result.checks if not c.ok]
        result.status = "failed" if failed else "passed"
        if failed and not result.message:
            result.message = failed[0].message or failed[0].name
        return result


def find_tagged_run(key: str, value: str) -> Optional[Tuple[str, str]]:
    """(run id, application id) of the newest run carrying the tag ``key=value``, across the stores."""
    from motif_ai.runtime.runstore import open_all
    wanted = f"{key}={value}"
    best: Optional[Tuple[float, str, str]] = None
    for store in open_all():
        try:
            for row in store.list_runs():
                try:
                    tags = (json.loads(row.get("config_json") or "{}").get("observability") or {}).get("tags") or []
                except (ValueError, AttributeError):
                    continue
                if wanted in tags and (best is None or row["started"] > best[0]):
                    best = (row["started"], row["run_id"], row["application_id"])
        finally:
            store.close()
    return None if best is None else (best[1], best[2])


# -- results -----------------------------------------------------------------------------------
_RANK = {"passed": 0, "skipped": 1, "failed": 2, "error": 2}


def diff_evals(before: Sequence[Mapping[str, Any]], after: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compare the case rows of two eval runs (``eval_cases_of``), by case name.  A *regression* is a case that
    got worse (passed -> skipped, failed or error; skipped -> failed or error), or a new case that failed or
    errored; a *fix* is one that got better.  Costs and times are the cases' own (``None`` when unknown)."""
    def row(case: Mapping[str, Any]) -> Dict[str, Any]:
        try:
            details = json.loads(case.get("details_json") or "{}")
        except (ValueError, TypeError):
            details = {}
        cost = details.get("cost_usd") if isinstance(details, dict) else None
        return {"status": case.get("status"), "duration_s": case.get("duration_s"), "cost_usd": cost,
                "run_id": case.get("case_run_id")}
    a, b = {c["name"]: row(c) for c in before}, {c["name"]: row(c) for c in after}
    out: Dict[str, Any] = {"regressions": [], "fixes": [], "added": [], "removed": [], "unchanged": 0, "cases": []}
    for name in sorted(set(a) | set(b)):
        x, y = a.get(name), b.get(name)
        entry = {"name": name, "before": x, "after": y}
        if x is None or y is None:
            out["added" if x is None else "removed"].append(name)
            if x is None and _RANK.get(y["status"], 2) >= 2:
                out["regressions"].append(name)
        else:
            rx, ry = _RANK.get(x["status"], 2), _RANK.get(y["status"], 2)
            if ry > rx:
                out["regressions"].append(name)
            elif ry < rx:
                out["fixes"].append(name)
            elif x["status"] == y["status"]:
                out["unchanged"] += 1
            for key in ("cost_usd", "duration_s"):
                if x[key] is not None and y[key] is not None:
                    entry[f"{key}_change"] = round(y[key] - x[key], 6)
        out["cases"].append(entry)
    return out


def summarize(results: Sequence[CaseResult]) -> Dict[str, int]:
    counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    for r in results:
        counts[r.status] += 1
    return counts


def _suite_code_ref(suite) -> dict:
    """Code reference of the repository the suite lives in (the code it checked, with its test cases)."""
    from motif_ai.runtime import coderef
    path = os.path.abspath(suite.path)
    return coderef.collect(path if os.path.isdir(path) else os.path.dirname(path))[0]


def exit_code_of(results: Sequence[CaseResult]) -> int:
    counts = summarize(results)
    return 1 if counts["failed"] or counts["error"] else 0


_XML_BAD = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def junit_xml(suite_name: str, results: Sequence[CaseResult]) -> str:
    """JUnit XML (one testsuite, a testcase per case) for CI."""
    from xml.etree import ElementTree as ET

    def clean(text: str) -> str:
        return _XML_BAD.sub("", text)
    counts = summarize(results)
    root = ET.Element("testsuite", name=clean(suite_name), tests=str(len(results)),
                      failures=str(counts["failed"]), errors=str(counts["error"]), skipped=str(counts["skipped"]),
                      time=f"{sum(r.duration_s for r in results):.3f}")
    for r in results:
        case = ET.SubElement(root, "testcase", classname=clean(suite_name), name=clean(r.name), time=f"{r.duration_s:.3f}")
        if r.status == "skipped":
            ET.SubElement(case, "skipped", message=clean(r.message))
        elif r.status == "error":
            ET.SubElement(case, "error", message=clean(r.message)).text = clean(r.message)
        elif r.status == "failed":
            bad = [c for c in r.checks if not c.ok]
            failure = ET.SubElement(case, "failure", message=clean(bad[0].message or bad[0].name) if bad else "failed")
            failure.text = clean("\n".join(f"{c.name}: {c.message}" for c in bad))
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def report_text(results: Sequence[CaseResult]) -> str:
    lines = []
    for r in results:
        lines.append(f"{r.status.upper():7} {r.name}  ({r.duration_s:.2f}s)" + (f"  {r.message}" if r.status in ("skipped", "error") else ""))
        for c in r.checks:
            if not c.ok:
                lines.append(f"          - {c.name}: {c.message}")
    counts = summarize(results)
    lines.append(f"{counts['passed']} passed, {counts['failed']} failed, {counts['error']} error, {counts['skipped']} skipped")
    return "\n".join(lines)


# -- capture -----------------------------------------------------------------------------------
_SLACK = 1.5


def capture(store: Any, row: Mapping[str, Any], ops: Optional[Sequence[str]] = None,
            prices: Optional[Mapping[str, Any]] = None) -> str:
    """A case (TOML) made from a recorded run: its source, the agents and tools it used, and budgets of the
    recorded figures plus 50%.  The output expectation is left for the person: it is not guessed."""
    record = read_record(store, row["run_id"], prices)
    steps = record.steps
    if ops:
        chosen = set()
        for op in store._query("SELECT op_id, agent_id, node_id, kind FROM ops WHERE run_id=?", (row["run_id"],)):
            if any(op["op_id"].startswith(o[3:] if o.startswith("op:") else o) for o in ops):
                chosen.add(op["agent_id"] or op["node_id"])
        if not chosen:
            raise EvalError(f"--op: none of {list(ops)} is an op of run {row['run_id']}")
        steps = [s for s in steps if s[1] in chosen or s[0] == "tool"]
    try:
        argv = json.loads(row.get("argv_redacted") or "[]")
    except ValueError:
        argv = []
    entry, args = (argv[0], argv[1:]) if argv else (None, [])
    redacted_args = any("REDACTED" in a.upper() for a in args)
    name = f"{(row.get('application_id') or 'app')[:24]}-{row['run_id'][:8]}"

    def q(text: Any) -> str:
        return json.dumps(text)
    lines = [f"# captured from run {row['run_id']}", "[[case]]", f"name = {q(name)}", f"source = {q(row['run_id'])}"]
    if entry:
        lines.append(f"entry = {q(entry)}")
    if args and not redacted_args:
        lines.append("args = [" + ", ".join(q(a) for a in args) + "]")
    elif redacted_args:
        lines.append("# args = []   # the run's arguments were redacted: write them here for live mode")
    lines += ["", "[case.expect]"]
    if steps:
        items = [("{ tool = " + q(n) + " }") if k == "tool" else q(n) for k, n in steps]
        lines.append("trajectory = [" + ", ".join(items) + "]")
        lines.append('order = "subsequence"')
    lines.append('# output = { contains = [""] }   # what the application should print or reply: write it here')
    budget = [f"tokens = {math.ceil(record.tokens * _SLACK)}"] if record.tokens else []
    if record.cost_usd is not None and not record.unpriced and record.cost_usd > 0:
        budget.append(f"cost_usd = {record.cost_usd * _SLACK:.6f}")
    if record.duration_s:
        budget.append(f"latency_s = {max(1, math.ceil(record.duration_s * _SLACK))}")
    if budget:
        lines.append("budget = { " + ", ".join(budget) + " }")
    return "\n".join(lines) + "\n"


# -- storing -----------------------------------------------------------------------------------
def store_report(suite: Suite, mode: str, results: Sequence[CaseResult], eval_id: str,
                 started: float) -> Optional[str]:
    """Write the eval as a run of kind ``eval`` with a row per case, in the store of the application the cases
    judged (the first one that names it).  Returns that application id, or None when no case reached a run (all
    skipped or failed to start): then there is nothing to attach the eval to."""
    from motif_ai.runtime.runstore import RunStore, db_path_for
    app = next((r.application_id for r in results if r.application_id), None)
    if app is None:
        return None
    store = RunStore(db_path_for(app), create=True, best_effort=True)
    if not store.available:
        return None
    try:
        counts = summarize(results)
        store.begin_run(run_id=eval_id, application_id=app, argv=["eval", os.path.basename(suite.path.rstrip("/"))],
                        code_hash=None, config={"eval": {"mode": mode, "cases": len(results), **counts}},
                        host={}, kind="eval", code_ref=_suite_code_ref(suite))
        for r in results:
            store.add_eval_case(eval_id, r.name, r.status, r.mode, r.run_id, r.duration_s,
                                {"checks": [{"name": c.name, "ok": c.ok, "message": c.message} for c in r.checks],
                                 "message": r.message, "cost_usd": r.cost_usd})
        store.finish_run(eval_id, "failed" if exit_code_of(results) else "finished", exit_code_of(results))
    finally:
        store.close()
    return app
