"""What the UI page asks for, as plain data.  Everything reads the run store through the functions the CLI uses
(``inspection``, ``views``, ``stats``, ``sessions``), so the page shows exactly what ``motif-ai`` shows: what the
store holds, which was redacted when it was written.  Nothing here writes."""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Set, Tuple

MAX_LIMIT = 500
MAX_TIMELINE_OPS = 5000
_ID = re.compile(r"[0-9A-Za-z_:.-]{1,200}")


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _id(value: Optional[str], what: str) -> str:
    if not value or not _ID.fullmatch(value):
        raise ApiError(400, f"{what}: not an id")
    return value


def _int(query: Mapping[str, str], key: str, default: int, low: int = 1, high: int = MAX_LIMIT) -> int:
    try:
        value = int(query.get(key, default))
    except ValueError:
        raise ApiError(400, f"{key} must be a whole number") from None
    if not low <= value <= high:
        raise ApiError(400, f"{key} must be between {low} and {high}")
    return value


def _text(query: Mapping[str, str]) -> str:
    text = query.get("q", "").strip().lower()
    if len(text) > 200:
        raise ApiError(400, "q must be at most 200 characters")
    return text


def _open_run(prefix: str):
    from motif_ai.runtime.runstore import AmbiguousRun, RunNotFound, find_run
    try:
        return find_run(_id(prefix, "run"))
    except RunNotFound as exc:
        raise ApiError(404, str(exc)) from None
    except AmbiguousRun as exc:
        raise ApiError(400, str(exc)) from None


def _public(row: Dict[str, Any]) -> Dict[str, Any]:
    from motif_ai.cli.commands import _public as public
    return public(row)


def runs(query: Mapping[str, str]) -> Dict[str, Any]:
    from motif_ai.cli.commands import _has_tags
    from motif_ai.runtime.config import parse_tags
    from motif_ai.runtime.runstore import open_all
    from motif_ai.runtime.sessions import runs_of_session
    limit = _int(query, "limit", 50)
    kind = query.get("kind")
    if kind not in (None, "", "run", "eval"):
        raise ApiError(400, "kind must be run or eval")
    try:
        wanted = parse_tags([t for t in query.get("tag", "").split(",") if t])
    except ValueError as exc:
        raise ApiError(400, f"tag: {exc}") from None
    rows: List[Dict[str, Any]] = []
    for store in open_all(query.get("app") or None):
        try:
            keep = set(runs_of_session(store, query["session"])) if query.get("session") else None
            rows.extend(r for r in store.list_runs() if keep is None or r["run_id"] in keep)
        finally:
            store.close()
    if wanted:
        rows = [r for r in rows if _has_tags(r, wanted)]
    if kind:
        rows = [r for r in rows if (r.get("kind") or "run") == kind]
    if query.get("commit"):
        from motif_ai.runtime import coderef
        rows = [r for r in rows if coderef.matches(coderef.parse(r.get("code_ref")), query["commit"])]
    text = _text(query)
    if text:
        rows = [r for r in rows if _matches(r, text)]
    rows.sort(key=lambda r: r["started"], reverse=True)
    shown = [_public(r) for r in rows[:limit]]
    costs = _run_costs(query.get("app") or None, {r["run_id"] for r in shown})
    for row in shown:
        row["cost"] = costs.get(row["run_id"])
    return {"runs": shown, "total": len(rows)}


def _matches(row: Dict[str, Any], text: str) -> bool:
    """Whether a run row holds ``text`` (case ignored) in its id, application, status, kind, command
    line, tags or error."""
    try:
        tags = json.loads(row.get("config_json") or "{}").get("observability", {}).get("tags") or []
    except (ValueError, AttributeError):
        tags = []
    fields = (row.get("run_id"), row.get("application_id"), row.get("status"), row.get("kind"),
              row.get("argv_redacted"), row.get("error_json"), " ".join(str(t) for t in tags))
    return any(text in str(f).lower() for f in fields if f)


def _run_costs(app: Optional[str], run_ids: Set[str]) -> Dict[str, Dict[str, Any]]:
    """Turns, cost and unpriced requests of each of ``run_ids``, from one pass over each store's turns."""
    from motif_ai.runtime import stats
    from motif_ai.runtime.runstore import open_all
    out: Dict[str, Dict[str, Any]] = {}
    if not run_ids:
        return out
    for store in open_all(app):
        try:
            for group in stats.collect(store, "run", prices=_prices(), runs=run_ids):
                out[group["key"]] = {k: group[k] for k in ("turns", "cost_usd", "unpriced", "estimated")}
        finally:
            store.close()
    return out


def run(prefix: str, query: Mapping[str, str]) -> Dict[str, Any]:
    store, row = _open_run(prefix)
    try:
        run_id = row["run_id"]
        from motif_ai.runtime import stats
        split = {by: [{k: g[k] for k in ("key", "turns", "cost_usd", "unpriced", "estimated")}
                      for g in stats.collect(store, by, prices=_prices(), runs={run_id})]
                 for by in ("agent", "model")}
        out = {"run": _public(row), "ops": store.ops_summary(run_id), "totals": _run_totals(store, run_id),
               "cost_split": split,
               "has_events": _has_events(store, run_id), "feedback": store.feedback_of(run_id)[:200]}
        from motif_ai.runtime import coderef
        out["history"] = coderef.history({r["run_id"]: r for r in store.list_runs()}, row)
        if row.get("code_snapshot"):
            try:
                out["code_diff"] = store.read_blob(row["code_snapshot"])
            except (OSError, KeyError, ValueError):
                out["code_diff"] = None
        if row.get("kind") == "eval":
            out["eval_cases"] = _eval_cases(store, run_id)
        if row["status"] == "suspended" or row["status"] in _active():
            out["pending"] = _pending_of(store, run_id, _redactor().redact)
        return out
    finally:
        store.close()


def _has_events(store: Any, run_id: str) -> bool:
    from motif_ai.runtime import views
    return views.has_events(store, run_id)


def _run_totals(store: Any, run_id: str) -> Dict[str, Any]:
    """Tokens, estimated cost and turns of one run (cost is None when nothing was priced)."""
    from motif_ai.runtime.eval import read_record
    from motif_ai.runtime.inspection import _json
    turns = tokens = 0
    for turn in store.iter_query("SELECT model_json FROM turn_provenance WHERE run_id=?", (run_id,)):
        turns += 1
        for request in _json(store, turn["model_json"]) or []:
            tokens += (request.get("prompt_tokens") or 0) + (request.get("completion_tokens") or 0)
    record = read_record(store, run_id)
    return {"turns": turns, "tokens": tokens, "cost_usd": record.cost_usd, "unpriced": record.unpriced,
            "duration_s": record.duration_s}


def _eval_cases(store: Any, run_id: str) -> List[Dict[str, Any]]:
    cases = store.eval_cases_of(run_id)
    for case in cases:
        try:
            case["details"] = json.loads(case.pop("details_json") or "{}")
        except ValueError:
            case["details"] = {}
    return cases


def _redactor():
    from motif_ai.cli.commands import _configured
    from motif_ai.runtime.redact import build_redactor
    return build_redactor(_configured().redact_patterns)


def _pending_of(store: Any, run_id: str, redact: Any) -> List[Dict[str, Any]]:
    from motif_ai.runtime import answers
    waiting = answers.pending(store, run_id)
    left = set(answers.waiting(store.answers_path(run_id), waiting))
    return [{"key": k, "payload": redact(v), "answer_left": k in left} for k, v in waiting.items()]


def pending(query: Mapping[str, str]) -> Dict[str, Any]:
    """Runs that wait for an answer (suspended, or active and asking), with what they ask."""
    from motif_ai.runtime.runstore import ACTIVE, open_all
    redact = _redactor().redact
    out: List[Dict[str, Any]] = []
    for store in open_all(query.get("app") or None):
        try:
            for row in store.list_runs():
                if row["status"] != "suspended" and row["status"] not in ACTIVE:
                    continue
                asks = _pending_of(store, row["run_id"], redact)
                if asks:
                    out.append({"run_id": row["run_id"], "status": row["status"], "started": row["started"],
                                "application_id": row["application_id"], "interrupts": asks})
        finally:
            store.close()
    out.sort(key=lambda r: r["started"], reverse=True)
    return {"pending": out[:MAX_LIMIT]}


def answer(body: Mapping[str, Any]) -> Dict[str, Any]:
    """Leave an answer for an interrupt (the UI's one write).  The run is not touched: the answer goes to its
    mailbox, where a run started with ``--hitl ui`` or ``resume`` takes it."""
    from motif_ai.runtime import answers
    run_ref, key = body.get("run"), body.get("key")
    if not isinstance(run_ref, str) or not isinstance(key, str) or "answer" not in body:
        raise ApiError(400, "an answer names run, key and answer")
    store, row = _open_run(run_ref)
    try:
        if row["status"] != "suspended" and row["status"] not in _active():
            raise ApiError(409, f"run {row['run_id']} is {row['status']}: it is not waiting for answers")
        try:
            answers.answer(store, row["run_id"], key, body["answer"], "ui")
        except answers.AnswerError as exc:
            raise ApiError(exc.status, str(exc)) from None
        return {"ok": True, "run_id": row["run_id"], "key": key}
    finally:
        store.close()


def _active():
    from motif_ai.runtime.runstore import ACTIVE
    return ACTIVE


def timeline(prefix: str, query: Mapping[str, str]) -> Dict[str, Any]:
    from motif_ai.runtime import views
    store, row = _open_run(prefix)
    try:
        spans: List[Dict[str, Any]] = []
        omitted = 0
        for number, op in enumerate(views.iter_ops(store, row["run_id"], session=query.get("session") or None)):
            if number >= MAX_TIMELINE_OPS:
                omitted += 1
                continue
            spans.extend(views._spans(store, row["run_id"], op))
        return {"run_id": row["run_id"], "started": row["started"], "ended": row.get("ended"),
                "spans": spans, "omitted_ops": omitted}
    finally:
        store.close()


def graph(prefix: str, query: Mapping[str, str]) -> Dict[str, Any]:
    from motif_ai.runtime import views
    store, row = _open_run(prefix)
    try:
        return views.graph_data(store, row["run_id"], _int(query, "max_ops", 500, 1, 5000))
    finally:
        store.close()


def ops_list(prefix: str, query: Mapping[str, str]) -> Dict[str, Any]:
    """The ops of a run in issue order, narrowed by ``q`` (case ignored, in the id, kind, agent or
    service name or state) and ``state``."""
    from motif_ai.runtime import views
    text, state = _text(query), query.get("state", "")
    limit = _int(query, "limit", 200, 1, 2000)
    store, row = _open_run(prefix)
    try:
        found: List[Dict[str, Any]] = []
        total = 0
        for item in views.iter_ops(store, row["run_id"], order="seq, op_id"):
            if state and item.get("state") != state:
                continue
            who = views._who(item)
            if text and not any(text in str(f).lower()
                                for f in (item["op_id"], item["kind"], who, item.get("workflow_id"),
                                          item.get("state"))):
                continue
            total += 1
            if len(found) < limit:
                found.append({"op_id": item["op_id"], "kind": item["kind"], "who": who,
                              "workflow": item.get("workflow_id"), "state": item.get("state"),
                              "seq": item.get("seq"), "started": item.get("started"),
                              "ended": item.get("ended")})
        return {"run_id": row["run_id"], "ops": found, "total": total}
    finally:
        store.close()


def op(prefix: str, op_ref: str) -> Dict[str, Any]:
    from motif_ai.runtime import inspection
    store, row = _open_run(prefix)
    try:
        try:
            found = inspection.find_by_op(store, row["run_id"], _id(op_ref, "op"))
        except inspection.InspectError as exc:
            raise ApiError(400, str(exc)) from None
        if not found:
            raise ApiError(404, f"no op {op_ref} in run {row['run_id']}")
        if len(found) > 1:
            raise ApiError(400, f"op {op_ref} matches {len(found)} ops; use more characters")
        return inspection.build(store, row["run_id"], found[0])
    finally:
        store.close()


def diff(query: Mapping[str, str]) -> Dict[str, Any]:
    from motif_ai.runtime import views
    store_a, row_a = _open_run(query.get("a", ""))
    try:
        store_b, row_b = _open_run(query.get("b", ""))
    except ApiError:
        store_a.close()
        raise
    try:
        return views.diff_runs(store_a, row_a["run_id"], store_b, row_b["run_id"])
    finally:
        store_a.close()
        store_b.close()


def stats_table(query: Mapping[str, str]) -> Dict[str, Any]:
    from motif_ai.runtime import stats
    from motif_ai.runtime.runstore import open_all
    by = query.get("by", "agent")
    try:
        since = stats.parse_since(query.get("since"))
        groups: List[Dict[str, Any]] = []
        for store in open_all(query.get("app") or None):
            try:
                groups.extend(stats.collect(store, by, since, query.get("agent") or None, _prices()))
            finally:
                store.close()
    except stats.StatsError as exc:
        raise ApiError(400, str(exc)) from None
    return {"by": by, "groups": stats.merge(groups)}


def _prices() -> Mapping[str, Any]:
    from motif_ai.cli.commands import _configured
    return _configured().prices


def prompts_table(query: Mapping[str, str]) -> Dict[str, Any]:
    from motif_ai.runtime import stats
    from motif_ai.runtime.runstore import open_all
    rows: List[Dict[str, Any]] = []
    for store in open_all(query.get("app") or None):
        try:
            rows.extend(stats.prompts(store, query.get("agent") or None))
        finally:
            store.close()
    rows.sort(key=lambda r: r["last"], reverse=True)
    return {"prompts": rows[:MAX_LIMIT]}


def sessions_table(query: Mapping[str, str]) -> Dict[str, Any]:
    from motif_ai.runtime.runstore import open_all
    from motif_ai.runtime.sessions import list_sessions
    found: List[Dict[str, Any]] = []
    for store in open_all(query.get("app") or None):
        try:
            found.extend(list_sessions(store))
        finally:
            store.close()
    found.sort(key=lambda e: e["last"], reverse=True)
    return {"sessions": found[:_int(query, "limit", 100)]}


def versions_table(query: Mapping[str, str]) -> Dict[str, Any]:
    from motif_ai.runtime import coderef
    from motif_ai.runtime.runstore import open_all
    rows: List[Dict[str, Any]] = []
    for store in open_all(query.get("app") or None):
        try:
            rows.extend(store.list_runs(_int(query, "runs", 500)))
        finally:
            store.close()
    rows.sort(key=lambda r: r["started"], reverse=True)
    groups = coderef.versions(rows[:_int(query, "runs", 500)])
    for g in groups:
        g.pop("run_ids", None)
    return {"versions": groups[:_int(query, "limit", 100)]}


KINDS_MAX = 20
BATCH = 500


def event_stream(prefix: str, query: Mapping[str, str], follow: bool) -> Tuple[Any, Iterator[Optional[Dict[str, Any]]]]:
    """(the open store, events).  The events are those the run recorded, in the order the store received them;
    with ``follow`` it goes on while the run is active, yielding None on each idle poll so the caller can tell
    that the reader has gone.  The caller closes the store when the stream ends."""
    from motif_ai.runtime import views
    from motif_ai.runtime.runstore import ACTIVE
    store, row = _open_run(prefix)
    run_id = row["run_id"]
    kinds = [k for k in query.get("kinds", "").split(",") if k][:KINDS_MAX]
    where, params = "run_id=?", [run_id]
    if kinds:
        where += f" AND kind IN ({','.join('?' * len(kinds))})"
        params += kinds

    def events() -> Iterator[Optional[Dict[str, Any]]]:
        cursor = 0
        while True:
            status = store._query("SELECT status FROM runs WHERE run_id=?", (run_id,))
            running = follow and bool(status) and status[0]["status"] in ACTIVE
            rows = store._query(f"SELECT rowid AS _rid, * FROM events WHERE {where} AND rowid>? "
                                f"ORDER BY rowid LIMIT {BATCH}", params + [cursor])
            for event in rows:
                cursor = max(cursor, event.pop("_rid"))
                yield views._event_row(event)
            if not rows:
                if not running:
                    return
                yield None
                time.sleep(views.POLL_S)
    return store, events()


ROUTES: List[Tuple[re.Pattern, Callable[..., Dict[str, Any]]]] = [
    (re.compile(r"/api/runs"), lambda m, q: runs(q)),
    (re.compile(r"/api/run/([^/]+)"), lambda m, q: run(m.group(1), q)),
    (re.compile(r"/api/run/([^/]+)/timeline"), lambda m, q: timeline(m.group(1), q)),
    (re.compile(r"/api/run/([^/]+)/ops"), lambda m, q: ops_list(m.group(1), q)),
    (re.compile(r"/api/run/([^/]+)/graph"), lambda m, q: graph(m.group(1), q)),
    (re.compile(r"/api/run/([^/]+)/op/([^/]+)"), lambda m, q: op(m.group(1), m.group(2))),
    (re.compile(r"/api/pending"), lambda m, q: pending(q)),
    (re.compile(r"/api/diff"), lambda m, q: diff(q)),
    (re.compile(r"/api/stats"), lambda m, q: stats_table(q)),
    (re.compile(r"/api/prompts"), lambda m, q: prompts_table(q)),
    (re.compile(r"/api/sessions"), lambda m, q: sessions_table(q)),
    (re.compile(r"/api/versions"), lambda m, q: versions_table(q)),
]


def dispatch(path: str, query: Mapping[str, str]) -> Optional[Dict[str, Any]]:
    """The answer for ``path`` (None when no route fits)."""
    for pattern, handler in ROUTES:
        match = pattern.fullmatch(path)
        if match:
            return handler(match, query)
    return None
