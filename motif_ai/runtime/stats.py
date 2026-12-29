"""Totals over the run store (M7b-7c): ``motif-ai stats`` and ``motif-ai prompts``.

Reads only.  A group is by agent, model, prompt (the hash of the agent's own system prompt) or day.  A request
recorded without a cost is priced here from the prices given now (``[prices]``), so a price given late reaches
old runs; it is marked, and a request with no price anywhere is counted as unpriced, never as free."""
from __future__ import annotations

import json
import re
import time
from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional

from motif_ai.core import pricing
from motif_ai.runtime.runstore import BLOB_PREFIX, RunStore

BY = ("agent", "model", "prompt", "day", "run")


class StatsError(ValueError):
    pass


def parse_since(text: Optional[str], now: Optional[float] = None) -> Optional[float]:
    """``7d``, ``12h``, ``30m`` (ago) or a date ``YYYY-MM-DD`` (local midnight) as a time; None for no limit."""
    if not text:
        return None
    now = time.time() if now is None else now
    match = re.fullmatch(r"(\d+)([dhm])", text.strip())
    if match:
        return now - int(match.group(1)) * {"d": 86400, "h": 3600, "m": 60}[match.group(2)]
    try:
        return time.mktime(time.strptime(text.strip(), "%Y-%m-%d"))
    except ValueError:
        raise StatsError(f"--since {text!r}: use 7d, 12h, 30m or a date YYYY-MM-DD") from None


def _row(key: str) -> Dict[str, Any]:
    return {"key": key, "turns": 0, "runs": set(), "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "cost_usd": 0.0, "priced": 0, "unpriced": 0, "estimated": 0, "latency_s": 0.0, "failed": 0,
            "feedback": [], "ops": set()}


def collect(store: RunStore, by: str, since: Optional[float] = None, agent: Optional[str] = None,
            prices: Optional[Mapping[str, Mapping[str, float]]] = None,
            runs: Optional[Collection[str]] = None) -> List[Dict[str, Any]]:
    """Groups of turns (and their model requests) of every run in the store (of the runs named
    in ``runs``, when given), largest cost first."""
    if by not in BY:
        raise StatsError(f"--by {by!r}: use one of {', '.join(BY)}")
    prices = prices or {}
    feedback: Dict[tuple, List[float]] = {}
    try:
        for f in store._query("SELECT run_id, op_id, score FROM feedback WHERE score IS NOT NULL"):
            feedback.setdefault((f["run_id"], f["op_id"]), []).append(f["score"])
    except Exception:                                                  # noqa: BLE001 - a store older than schema 6
        pass
    groups: Dict[str, Dict[str, Any]] = {}
    sql = ("SELECT t.run_id, t.op_id, t.agent_id, t.phases_json, t.model_json, o.state, o.issued "
           "FROM turn_provenance t LEFT JOIN ops o ON o.run_id=t.run_id AND o.op_id=t.op_id")
    params: tuple = ()
    if runs is not None and 0 < len(runs) <= 500:                      # let the store skip the other runs' turns
        params = tuple(runs)
        sql += f" WHERE t.run_id IN ({','.join('?' * len(params))})"
    for turn in store.iter_query(sql, params):
        if runs is not None and turn["run_id"] not in runs:
            continue
        issued = turn["issued"] or 0.0
        if since is not None and issued < since:
            continue
        if agent and turn["agent_id"] != agent:
            continue
        phases = _load(store, turn["phases_json"], {})
        requests = _load(store, turn["model_json"], [])
        failed = 1 if turn["state"] in ("failed", "outcome_unknown") else 0
        scores = feedback.get((turn["run_id"], turn["op_id"]), [])
        if by == "agent":
            keys = [turn["agent_id"] or "-"]
        elif by == "prompt":
            keys = [(phases.get("prompt_hash") or "-")[:12]]
        elif by == "run":
            keys = [turn["run_id"]]
        elif by == "day":
            keys = [time.strftime("%Y-%m-%d", time.localtime(issued))] if issued else ["-"]
        else:
            keys = sorted({r.get("served") or r.get("model") or "-" for r in requests}) or ["-"]
        for key in keys:
            row = groups.setdefault(key, _row(key))
            if (turn["run_id"], turn["op_id"]) in row["ops"]:
                continue
            row["ops"].add((turn["run_id"], turn["op_id"]))
            row["turns"] += 1
            row["runs"].add(turn["run_id"])
            row["failed"] += failed
            row["feedback"].extend(scores)
            for request in requests:
                name = request.get("served") or request.get("model") or "-"
                if by == "model" and name != key:
                    continue
                _add_request(row, request, name, prices)
    out = []
    for row in groups.values():
        row["runs"] = len(row["runs"])
        del row["ops"]
        scores = row.pop("feedback")
        row["feedback_avg"] = round(sum(scores) / len(scores), 4) if scores else None
        row["feedback_n"] = len(scores)
        row["cost_usd"] = round(row["cost_usd"], 8) if row["priced"] else None
        row["latency_s"] = round(row["latency_s"], 3)
        out.append(row)
    return sorted(out, key=lambda r: (-(r["cost_usd"] or 0.0), -r["turns"], r["key"]))


def _add_request(row: Dict[str, Any], request: Mapping[str, Any], model: str,
                 prices: Mapping[str, Mapping[str, float]]) -> None:
    row["requests"] += 1
    prompt, completion = request.get("prompt_tokens") or 0, request.get("completion_tokens") or 0
    row["prompt_tokens"] += prompt
    row["completion_tokens"] += completion
    row["latency_s"] += request.get("latency_s") or 0.0
    cost = request.get("cost_usd")
    if cost is None and (prompt or completion):
        price = pricing.lookup(prices, model)
        if price is not None:
            cost = pricing.cost_usd(price, prompt, completion, {})
            row["estimated"] += 1                                # priced now, not when it was recorded
    if cost is not None:
        row["cost_usd"] += cost
        row["priced"] += 1
    elif prompt or completion:
        row["unpriced"] += 1


def prompts(store: RunStore, agent: Optional[str] = None) -> List[Dict[str, Any]]:
    """Each distinct prompt (agent and hash) with how often and when it was used, its cost and its feedback."""
    found: Dict[tuple, Dict[str, Any]] = {}
    sql = ("SELECT t.run_id, t.op_id, t.workflow_id, t.agent_id, t.phases_json, t.model_json, o.issued "
           "FROM turn_provenance t LEFT JOIN ops o ON o.run_id=t.run_id AND o.op_id=t.op_id")
    scores: Dict[tuple, List[float]] = {}
    try:
        for f in store._query("SELECT run_id, op_id, score FROM feedback WHERE score IS NOT NULL"):
            scores.setdefault((f["run_id"], f["op_id"]), []).append(f["score"])
    except Exception:                                                  # noqa: BLE001
        pass
    for turn in store.iter_query(sql):
        if agent and turn["agent_id"] != agent:
            continue
        digest = _load(store, turn["phases_json"], {}).get("prompt_hash")
        if not digest:
            continue
        issued = turn["issued"] or 0.0
        row = found.setdefault((turn["workflow_id"], turn["agent_id"], digest), {
            "workflow": turn["workflow_id"], "agent": turn["agent_id"], "hash": digest, "turns": 0,
            "runs": set(), "first": issued, "last": issued, "cost_usd": None, "feedback": []})
        row["turns"] += 1
        row["runs"].add(turn["run_id"])
        row["first"], row["last"] = min(row["first"], issued), max(row["last"], issued)
        for request in _load(store, turn["model_json"], []):
            if request.get("cost_usd") is not None:
                row["cost_usd"] = (row["cost_usd"] or 0.0) + request["cost_usd"]
        row["feedback"].extend(scores.get((turn["run_id"], turn["op_id"]), []))
    out = []
    for row in found.values():
        row["runs"] = len(row["runs"])
        marks = row.pop("feedback")
        row["feedback_avg"] = round(sum(marks) / len(marks), 4) if marks else None
        row["cost_usd"] = None if row["cost_usd"] is None else round(row["cost_usd"], 8)
        out.append(row)
    return sorted(out, key=lambda r: r["last"], reverse=True)


def merge(groups: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Combine the groups of several stores (one per application) that share a key."""
    total: Dict[str, Dict[str, Any]] = {}
    for g in groups:
        t = total.get(g["key"])
        if t is None:
            total[g["key"]] = dict(g, _scores=[(g["feedback_avg"], g["feedback_n"])] if g["feedback_n"] else [])
            continue
        for k in ("turns", "runs", "requests", "prompt_tokens", "completion_tokens", "priced", "unpriced",
                  "estimated", "failed", "latency_s", "feedback_n"):
            t[k] += g[k]
        if g["cost_usd"] is not None:
            t["cost_usd"] = (t["cost_usd"] or 0.0) + g["cost_usd"]
        if g["feedback_n"]:
            t["_scores"].append((g["feedback_avg"], g["feedback_n"]))
    out = []
    for t in total.values():
        marks = t.pop("_scores")
        count = sum(n for _, n in marks)
        t["feedback_avg"] = round(sum(a * n for a, n in marks) / count, 4) if count else None
        out.append(t)
    return sorted(out, key=lambda r: (-(r["cost_usd"] or 0.0), -r["turns"], r["key"]))


def _load(store: RunStore, text: Optional[str], default: Any) -> Any:
    if not text:
        return default
    if text.startswith(BLOB_PREFIX):                       # a large value is a file, named by its hash
        try:
            text = store.read_blob(text)
        except (OSError, ValueError, KeyError):
            return default
    try:
        value = json.loads(text)
    except ValueError:
        return default
    return value if isinstance(value, type(default)) else default
