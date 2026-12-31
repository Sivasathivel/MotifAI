"""Read-only views of a recorded run: ``trace``, ``graph``, ``logs``, ``diff``, ``export``
(spec 17.1, FR-REP-04).

Everything here reads the run store and nothing else: no application code is imported or run, and
values are not redacted again (they were redacted when written).  Every view reads rows one at a
time, so a run of any size is shown in constant memory; only ``diff`` keeps one op of each run at
once, and ``graph`` keeps the ids of the ops it draws (capped).

What the run store holds decides what can be shown.  The ``events`` table is reserved for the
event stream (FR-EVT) and is empty; ``logs`` is therefore the events of the SDK that the recorder
kept per op (model requests, retries, tool calls) with the op's own start and end.  A run recorded
with ``capture=refs`` has types and timing, not values, and ``diff`` says so rather than guessing.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import mimetypes
import os
import re
import sys
import tempfile
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from motif_ai.runtime.inspection import _json, _text
from motif_ai.runtime.runstore import ACTIVE, BLOB_PREFIX, RunStore

POLL_S = 0.5                    # ``logs --follow``
MAX_GRAPH_OPS = 2000            # ``graph`` default cap
EXPORT_BLOB_LIMIT = 1 << 20     # a blob over this many bytes is listed, not inlined
EXPORT_VERSION = 1


class ViewError(Exception):
    """A request that cannot be answered from the run store."""


# -- common reading ----------------------------------------------------------------------------
def _filters(run_id: str, workflow: Optional[str], agent: Optional[str], node: Optional[str],
             alias: str = "") -> Tuple[str, List[Any]]:
    where, params = [f"{alias}run_id=?"], [run_id]
    for column, value in (("workflow_id", workflow), ("agent_id", agent), ("node_id", node)):
        if value is not None:
            where.append(f"{alias}{column}=?")
            params.append(value)
    return " AND ".join(where), params


_ISSUE_ORDER = "COALESCE(issued, started, ended), seq, op_id"


def iter_ops(store: RunStore, run_id: str, workflow: Optional[str] = None,
             agent: Optional[str] = None, node: Optional[str] = None,
             order: str = _ISSUE_ORDER, session: Optional[str] = None) -> Iterator[Dict[str, Any]]:
    where, params = _filters(run_id, workflow, agent, node)
    rows = store.iter_query(f"SELECT * FROM ops WHERE {where} ORDER BY {order}", params)
    if session is None:
        return rows
    from motif_ai.runtime.sessions import ops_of_session
    keep = set(ops_of_session(store, run_id, session))
    return (op for op in rows if op["op_id"] in keep)


def _turn(store: RunStore, run_id: str, op_id: str) -> Optional[Dict[str, Any]]:
    rows = store._query("SELECT * FROM turn_provenance WHERE run_id=? AND op_id=?",
                        (run_id, op_id))
    return rows[0] if rows else None


def _who(op: Dict[str, Any]) -> str:
    return op.get("agent_id") or op.get("node_id") or "-"


def _error_type(store: RunStore, op: Dict[str, Any]) -> Optional[str]:
    error = _json(store, op.get("error_json"))
    if isinstance(error, dict):
        return error.get("type") or "error"
    return None if error is None else str(error)


def get_run(store: RunStore, run_id: str) -> Dict[str, Any]:
    rows = store._query("SELECT * FROM runs WHERE run_id=?", (run_id,))
    if not rows:
        raise ViewError(f"no such run: {run_id}")
    return rows[0]


def capture_of(run: Dict[str, Any]) -> str:
    try:
        config = json.loads(run.get("config_json") or "{}")
        return (config.get("observability") or {}).get("capture") \
            or config.get("observability.capture") or "full"
    except (ValueError, AttributeError):
        return "full"


# -- trace -------------------------------------------------------------------------------------
def _spans(store: RunStore, run_id: str, op: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The op and what is known of its inside, as spans (seconds since the epoch).  The first is
    the op itself.  Waiting before the start is the queue; ``attrs["waits"]`` says how much of it was a
    provider permit, the agent's FIFO or a CPU permit (``permits_waited_json``), the rest being unattributed."""
    issued, started, ended = op.get("issued"), op.get("started"), op.get("ended")
    begin = started if started is not None else issued
    if begin is None:
        begin = ended or 0.0
    end = ended if ended is not None else begin
    base = {"op_id": op["op_id"], "workflow": op.get("workflow_id"), "agent": op.get("agent_id"),
            "node": op.get("node_id")}
    spans = [dict(base, name=f"{op['kind']} {_who(op)}", cat="op", start=begin, end=end,
                  attrs={"state": op.get("state"), "kind": op["kind"], "seq": op.get("seq"),
                         "after_failure": bool(op.get("after_failure")),
                         "cpu_time_s": op.get("cpu_time_s"), "finished": ended is not None}),]
    if issued is not None and started is not None and started > issued:
        try:
            waits = json.loads(op.get("permits_waited_json") or "null") or {}
        except ValueError:
            waits = {}
        spans.append(dict(base, name="queued", cat="wait", start=issued, end=started,
                          attrs={"waits": waits} if waits else {}))
    turn = _turn(store, run_id, op["op_id"]) if op["kind"] != "service" else None
    if turn:
        for request in _json(store, turn.get("model_json")) or []:
            at, took = request.get("started"), request.get("latency_s")
            if at is None:
                continue
            spans.append(dict(base, name=f"model {request.get('n')} ({request.get('reason')})",
                              cat="model", start=at, end=at + (took or 0.0),
                              attrs={k: request.get(k) for k in
                                     ("model", "attempt", "status", "prompt_tokens",
                                      "completion_tokens", "finish_reason", "ttft_s", "cost_usd",
                                      "served")}))
        phases = _json(store, turn.get("phases_json")) or {}
        sent, made = phases.get("media_in") or [], phases.get("media_out") or []
        if sent or made:                       # what went in and came out as media, never the bytes
            spans[0]["attrs"]["media_in"] = len(sent)
            spans[0]["attrs"]["media_out"] = len(made)
        for tool in phases.get("tools") or []:
            at = tool.get("started")
            if at is None:
                continue
            spans.append(dict(base, name=f"tool {tool.get('name')}", cat="tool", start=at,
                              end=at + (tool.get("latency_s") or 0.0),
                              attrs={"is_error": tool.get("is_error")}))
    return spans


def trace_text(store: RunStore, run: Dict[str, Any], workflow=None, agent=None, node=None, session=None
               ) -> Iterator[str]:
    t0 = run["started"]
    yield (f"run {run['run_id']}  {run['status']}  started "
           f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0))}")
    for op in iter_ops(store, run["run_id"], workflow, agent, node, session=session):
        spans = _spans(store, run["run_id"], op)
        top = spans[0]
        error = _error_type(store, op)
        note = "" if top["attrs"]["finished"] else "  (not finished)"
        media = top["attrs"].get("media_in") or top["attrs"].get("media_out")
        yield (f"+{top['start'] - t0:9.3f}s  {op['kind']:<8} {op.get('workflow_id') or '-'}:"
               f"{_who(op)}  {op['state']}  {top['end'] - top['start']:.3f}s  "
               f"op:{op['op_id']}" + (f"  {error}" if error else "") + note
               + (f"  media:{top['attrs']['media_in']}in/{top['attrs']['media_out']}out" if media else ""))
        for span in spans[1:]:
            yield (f"  +{span['start'] - t0:9.3f}s  {span['cat']:<6} {span['name']}  "
                   f"{span['end'] - span['start']:.3f}s")


def trace_chrome(store: RunStore, run: Dict[str, Any], workflow=None, agent=None, node=None, session=None
                 ) -> Iterator[str]:
    """Chrome trace-event JSON (opens in Perfetto), written as it is read."""
    t0 = run["started"]
    pids: Dict[str, int] = {}
    tids: Dict[Tuple[int, str], int] = {}
    yield '{"displayTimeUnit":"ms","traceEvents":[\n'
    first = True
    for op in iter_ops(store, run["run_id"], workflow, agent, node, session=session):
        for span in _spans(store, run["run_id"], op):
            wf = span["workflow"] or "-"
            pid = pids.setdefault(wf, len(pids) + 1)
            who = span["agent"] or span["node"] or "-"
            tid = tids.setdefault((pid, who), len(tids) + 1)
            args = {k: v for k, v in span["attrs"].items() if v is not None}
            args["op_id"] = span["op_id"]
            event = {"name": span["name"], "cat": span["cat"], "ph": "X",
                     "ts": round((span["start"] - t0) * 1e6),
                     "dur": max(0, round((span["end"] - span["start"]) * 1e6)),
                     "pid": pid, "tid": tid, "args": args}
            yield ("" if first else ",\n") + json.dumps(event, default=str)
            first = False
    for wf, pid in pids.items():
        yield ("" if first else ",\n") + json.dumps(
            {"name": "process_name", "ph": "M", "pid": pid, "args": {"name": wf}})
        first = False
    for (pid, who), tid in tids.items():
        yield ",\n" + json.dumps({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid,
                                  "args": {"name": who}})
    yield "\n]}\n"


def _hex_id(*parts: str, size: int) -> str:
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:size]


def _otlp_value(value: Any) -> Dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}


OTLP_PREVIEW = 200
OTLP_FULL_CAP = 32_000


def _otlp_extras(store: RunStore, run_id: str, op: Dict[str, Any], content: str, session: Optional[str]
                 ) -> Dict[str, Any]:
    """Attributes of an op's span beyond its timing: cost, session, prompt hash, served model, and (by
    ``content``) the objective, the reply and the prompt.  The record was redacted when it was written."""
    out: Dict[str, Any] = {}
    if session:
        out["motif.session"] = session
    turn = _turn(store, run_id, op["op_id"]) if op["kind"] != "service" else None
    if not turn:
        return out
    phases = _json(store, turn.get("phases_json")) or {}
    requests = _json(store, turn.get("model_json")) or []
    costs = [r["cost_usd"] for r in requests if r.get("cost_usd") is not None]
    if costs:
        out["motif.cost_usd"] = round(sum(costs), 8)
    served = sorted({r["served"] for r in requests if r.get("served")})
    if served:
        out["motif.model.served"] = ",".join(served)
    if phases.get("prompt_hash"):
        out["motif.prompt_hash"] = phases["prompt_hash"]
    if content == "off":
        return out
    cut = OTLP_PREVIEW if content == "preview" else OTLP_FULL_CAP
    objective = (phases.get("objective") or {}).get("text")
    if objective:
        out["motif.objective"] = objective[:cut]
    reply = _text(store, turn.get("reply_text"))
    if reply:
        out["motif.reply"] = reply[:cut]
    if content == "full":
        prompt = _text(store, turn.get("system_prompt"))
        if prompt:
            out["motif.system_prompt"] = prompt[:cut]
    return out


def trace_otlp(store: RunStore, run: Dict[str, Any], workflow=None, agent=None, node=None, session=None,
               content: str = "preview") -> Iterator[str]:
    """OTLP/JSON spans: one root span for the run, a span per op under it, model requests and
    tool calls under their op.  Trace id: the run's own (the OTel trace of the run, FR-OBS-01)."""
    run_id = run["run_id"]
    trace_id = run.get("trace_id") or _hex_id(run_id, size=32)
    if len(trace_id) != 32:
        trace_id = _hex_id(trace_id, size=32)
    root = _hex_id(run_id, "root", size=16)

    def nano(ts: float) -> str:
        return str(int(ts * 1e9))

    def span(span_id, parent, name, start, end, attrs) -> str:
        body = {"traceId": trace_id, "spanId": span_id, "name": name, "kind": 1,
                "startTimeUnixNano": nano(start), "endTimeUnixNano": nano(end),
                "attributes": [{"key": k, "value": _otlp_value(v)}
                               for k, v in attrs.items() if v is not None]}
        if parent:
            body["parentSpanId"] = parent
        return json.dumps(body, default=str)

    yield ('{"resourceSpans":[{"resource":{"attributes":[{"key":"service.name","value":'
           '{"stringValue":' + json.dumps(run["application_id"]) + '}},{"key":"motif.run.id",'
           '"value":{"stringValue":' + json.dumps(run_id) + '}}]},"scopeSpans":[{"scope":'
           '{"name":"motif_ai.trace"},"spans":[\n')
    end = run.get("ended") or run["started"]
    root_attrs: Dict[str, Any] = {"motif.run.status": run["status"]}
    try:
        tags = (json.loads(run.get("config_json") or "{}").get("observability") or {}).get("tags") or []
    except (ValueError, AttributeError):
        tags = []
    for tag in tags:
        key, _, value = str(tag).partition("=")
        root_attrs[f"motif.tag.{key}"] = value
    yield span(root, None, f"run {run['application_id']}", run["started"], end, root_attrs)
    from motif_ai.runtime.sessions import session_of_ops
    sessions = session_of_ops(store, run_id)
    for op in iter_ops(store, run_id, workflow, agent, node, session=session):
        spans = _spans(store, run_id, op)
        op_span = _hex_id(run_id, op["op_id"], size=16)
        for index, item in enumerate(spans):
            attrs = {"motif.workflow.id": item["workflow"], "motif.agent.id": item["agent"],
                     "motif.node.id": item["node"], "motif.op.id": item["op_id"]}
            attrs.update({f"motif.{k}": v for k, v in item["attrs"].items()})
            if index == 0:
                attrs.update(_otlp_extras(store, run_id, op, content, sessions.get(op["op_id"])))
            sid = op_span if index == 0 else _hex_id(run_id, op["op_id"], str(index), size=16)
            yield ",\n" + span(sid, root if index == 0 else op_span, item["name"],
                               item["start"], item["end"], attrs)
    yield "\n]}]}]}\n"


# -- graph -------------------------------------------------------------------------------------
def graph_data(store: RunStore, run_id: str, max_ops: int = MAX_GRAPH_OPS
               ) -> Dict[str, Any]:
    """The first ``max_ops`` ops in issue order and the edges between them; ``omitted`` counts
    the ops left out."""
    nodes: List[Dict[str, Any]] = []
    for op in itertools.islice(iter_ops(store, run_id, order="seq, op_id"), max_ops):
        nodes.append({"id": op["op_id"], "kind": op["kind"], "workflow": op.get("workflow_id"),
                      "who": _who(op), "state": op.get("state"), "seq": op.get("seq")})
    total = store._query("SELECT COUNT(*) AS n FROM ops WHERE run_id=?", (run_id,))[0]["n"]
    keep = {n["id"] for n in nodes}
    edges = [{"from": e["parent_id"], "to": e["op_id"], "kind": e["kind"]}
             for e in store.iter_query(
                 "SELECT op_id, parent_id, kind FROM op_parents WHERE run_id=?", (run_id,))
             if e["op_id"] in keep and e["parent_id"] in keep]
    return {"run_id": run_id, "ops": len(nodes), "omitted": max(0, total - len(nodes)),
            "nodes": nodes, "edges": edges}


def _label(node: Dict[str, Any]) -> str:
    return f"{node['kind']} {node['workflow'] or '-'}:{node['who']}\\n{node['state']}"


def graph_text(data: Dict[str, Any], fmt: str) -> Iterator[str]:
    index = {n["id"]: f"n{i}" for i, n in enumerate(data["nodes"])}
    note = (f"{data['omitted']} more op{'s' if data['omitted'] != 1 else ''} not drawn "
            "(--max-ops)" if data["omitted"] else "")

    def quote(text: str) -> str:
        return text.replace("\\", "\\\\").replace('"', "'")

    if fmt == "mermaid":
        yield "flowchart TD"
        for n in data["nodes"]:
            label = quote(f"{n['kind']} {n['workflow'] or '-'}:{n['who']}") + "<br/>" + \
                quote(str(n["state"]))
            yield f'  {index[n["id"]]}["{label}"]'
        for e in data["edges"]:
            yield f'  {index[e["from"]]} -->|{e["kind"]}| {index[e["to"]]}'
        if note:
            yield f"  %% {note}"
    else:
        yield "digraph run {"
        yield "  rankdir=TB;"
        for n in data["nodes"]:
            yield f'  {index[n["id"]]} [label="{quote(_label(n))}"];'
        for e in data["edges"]:
            yield f'  {index[e["from"]]} -> {index[e["to"]]} [label="{e["kind"]}"];'
        if note:
            yield f"  // {note}"
        yield "}"


# -- logs --------------------------------------------------------------------------------------
def op_events(store: RunStore, run_id: str, op: Dict[str, Any]) -> List[Tuple[float, str, Dict]]:
    """The events of one op, in order: issued, started, each model request and tool call, and
    the end.  Derived from what the recorder kept; times are the recorded ones."""
    out: List[Tuple[float, str, Dict]] = []
    if op.get("issued") is not None:
        out.append((op["issued"], "op.issued", {"seq": op.get("seq"), "kind": op["kind"]}))
    if op.get("started") is not None:
        out.append((op["started"], "op.started", {"worker": op.get("worker")}))
    turn = _turn(store, run_id, op["op_id"]) if op["kind"] != "service" else None
    if turn:
        for request in _json(store, turn.get("model_json")) or []:
            at = request.get("started")
            if at is None:
                continue
            out.append((at, "model.request", {k: request.get(k) for k in
                                              ("n", "reason", "attempt", "model")}))
            if request.get("latency_s") is not None:
                out.append((at + request["latency_s"], "model.response",
                            {k: request.get(k) for k in
                             ("n", "status", "latency_s", "prompt_tokens",
                              "completion_tokens", "finish_reason")}))
        for tool in (_json(store, turn.get("phases_json")) or {}).get("tools") or []:
            at = tool.get("started")
            if at is None:
                continue
            out.append((at, "tool.call", {"name": tool.get("name")}))
            if tool.get("latency_s") is not None:
                out.append((at + tool["latency_s"], "tool.result",
                            {"name": tool.get("name"), "is_error": tool.get("is_error")}))
    if op.get("state") == "cancelled":
        out.append((op.get("ended") or op.get("issued") or 0.0, "op.cancelled", {}))
    elif op.get("ended") is not None:
        data = {"state": op.get("state")}
        error = _error_type(store, op)
        if error:
            data["error"] = error
        out.append((op["ended"], "op.finished", data))
    out.sort(key=lambda e: e[0])            # stable: issued before started at one instant
    return out


def _event(op: Dict[str, Any], ts: float, kind: str, data: Dict) -> Dict[str, Any]:
    return {"ts": ts, "kind": kind, "op_id": op["op_id"], "workflow_id": op.get("workflow_id"),
            "agent_id": op.get("agent_id"), "node_id": op.get("node_id"),
            "data": {k: v for k, v in data.items() if v is not None}}


def iter_logs(store: RunStore, run_id: str, workflow=None, agent=None, node=None
              ) -> Iterator[Dict[str, Any]]:
    """Every event of the run in time order.  Events go through a temporary table, which
    SQLite sorts without holding them in memory."""
    conn = store._conn
    with store._lock:
        conn.execute("CREATE TEMP TABLE IF NOT EXISTS motif_log(ts REAL, n INTEGER, "
                     "body TEXT)")
        conn.execute("DELETE FROM motif_log")
        n = 0
        with conn:
            for op in iter_ops(store, run_id, workflow, agent, node):
                for ts, kind, data in op_events(store, run_id, op):
                    n += 1
                    conn.execute("INSERT INTO motif_log VALUES(?,?,?)",
                                 (ts, n, json.dumps(_event(op, ts, kind, data), default=str)))
        try:
            for ts, _, body in conn.execute("SELECT ts, n, body FROM motif_log "
                                            "ORDER BY ts, n"):
                yield json.loads(body)
        finally:
            conn.execute("DROP TABLE IF EXISTS motif_log")


def follow_logs(store: RunStore, run_id: str, workflow=None, agent=None, node=None,
                poll: float = POLL_S) -> Iterator[Dict[str, Any]]:
    """Events as the run writes them, until the run is over.  An op is seen when it starts
    (issued, started) and again when it ends (the rest); events come in the order the store
    received them, which is the order ops finished."""
    where, params = _filters(run_id, workflow, agent, node)
    cursor = 0
    sent: Dict[str, int] = {}                       # ops seen unfinished -> events already sent
    while True:
        active = store._query("SELECT status FROM runs WHERE run_id=?", (run_id,))
        running = bool(active) and active[0]["status"] in ACTIVE
        rows = store._query(f"SELECT rowid AS _rid, * FROM ops WHERE {where} AND rowid>? "
                            "ORDER BY rowid", params + [cursor])
        for op in rows:
            cursor = max(cursor, op.pop("_rid"))
            events = op_events(store, run_id, op)
            done = sent.pop(op["op_id"], 0)
            for ts, kind, data in events[done:]:
                yield _event(op, ts, kind, data)
            if op.get("ended") is None:
                sent[op["op_id"]] = len(events)
        if not running and not rows:
            return
        if not rows:
            time.sleep(poll)


# -- events (FR-EVT-02): the stream a run recorded ---------------------------------------------
def _event_row(row: Dict[str, Any]) -> Dict[str, Any]:
    body = json.loads(row["data"] or "{}")
    return {"v": 1, "seq": row["seq"], "ts": body.get("ts"), "run_id": row["run_id"],
            "op_id": row["op_id"], "workflow_id": row["workflow_id"], "agent_id": row["agent_id"],
            "node_id": row["node_id"], "parents": body.get("parents", []), "kind": row["kind"],
            "data": body.get("data", {})}


def has_events(store: RunStore, run_id: str) -> bool:
    return bool(store._query("SELECT 1 FROM events WHERE run_id=? LIMIT 1", (run_id,)))


def iter_events(store: RunStore, run_id: str, kinds=None, workflow=None, agent=None,
                node=None) -> Iterator[Dict[str, Any]]:
    """The events a run recorded, in sequence order (``token`` events are never recorded)."""
    where, params = _filters(run_id, workflow, agent, node)
    if kinds:
        where += f" AND kind IN ({','.join('?' * len(kinds))})"
        params += list(kinds)
    for row in store.iter_query(f"SELECT * FROM events WHERE {where} ORDER BY seq", params):
        yield _event_row(row)


def follow_events(store: RunStore, run_id: str, kinds=None, workflow=None, agent=None,
                  node=None, poll: float = POLL_S) -> Iterator[Dict[str, Any]]:
    """Events as the run writes them, until it is over.  In the order the store received them
    (which can differ from ``seq`` by a few places when ops finish together)."""
    where, params = _filters(run_id, workflow, agent, node)
    if kinds:
        where += f" AND kind IN ({','.join('?' * len(kinds))})"
        params += list(kinds)
    cursor = 0
    while True:
        status = store._query("SELECT status FROM runs WHERE run_id=?", (run_id,))
        running = bool(status) and status[0]["status"] in ACTIVE
        rows = store._query(f"SELECT rowid AS _rid, * FROM events WHERE {where} AND rowid>? "
                            "ORDER BY rowid", params + [cursor])
        for row in rows:
            cursor = max(cursor, row.pop("_rid"))
            yield _event_row(row)
        if not running and not rows:
            return
        if not rows:
            time.sleep(poll)


def event_line(event: Dict[str, Any], t0: float) -> str:
    data = " ".join(f"{k}={v}" for k, v in event["data"].items())
    where = f"{event['workflow_id'] or '-'}:{event['agent_id'] or event['node_id'] or '-'}"
    return (f"#{event['seq']:<5} +{(event['ts'] or t0) - t0:9.3f}s  {event['kind']:<17} "
            f"{where:<28} {('op:' + event['op_id']) if event['op_id'] else '':<12} {data}")


def log_line(event: Dict[str, Any], t0: float) -> str:
    data = " ".join(f"{k}={v}" for k, v in event["data"].items())
    where = f"{event['workflow_id'] or '-'}:{event['agent_id'] or event['node_id'] or '-'}"
    return f"+{event['ts'] - t0:9.3f}s  {event['kind']:<15} {where:<28} op:{event['op_id']}  {data}"


# -- diff --------------------------------------------------------------------------------------
def _record(store: RunStore, run_id: str, op: Dict[str, Any]) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"state": op.get("state"), "error": _error_type(store, op),
                           "latency_s": None if op.get("ended") is None or op.get("started") is None
                           else op["ended"] - op["started"]}
    if op["kind"] == "service":
        rows = store._query("SELECT inputs, outputs FROM service_io WHERE run_id=? AND op_id=?",
                            (run_id, op["op_id"]))
        io = rows[0] if rows else {}
        rec["input"], rec["output"] = _text(store, io.get("inputs")), _text(store,
                                                                            io.get("outputs"))
        return rec
    turn = _turn(store, run_id, op["op_id"])
    if turn:
        phases = _json(store, turn.get("phases_json")) or {}
        rec.update(input=phases.get("input"), output=_text(store, turn.get("reply_text")),
                   system_prompt=_text(store, turn.get("system_prompt")),
                   usage=_json(store, turn.get("usage_json")))
    return rec


DIFF_FIELDS = ("state", "error", "input", "output", "system_prompt", "usage")


def _ops_by_key(store: RunStore, run_id: str) -> Iterator[Tuple[Tuple[str, str], List[Dict]]]:
    rows = store.iter_query(
        "SELECT * FROM ops WHERE run_id=? ORDER BY COALESCE(workflow_id,''), "
        "COALESCE(agent_id,node_id,''), seq, op_id", (run_id,))
    return itertools.groupby(rows, key=lambda o: (o.get("workflow_id") or "",
                                                  o.get("agent_id") or o.get("node_id") or ""))


def diff_runs(store_a: RunStore, run_a: str, store_b: RunStore, run_b: str
              ) -> Dict[str, Any]:
    """Align the ops of two runs by (workflow, agent or node, order within it) and compare
    state, error, input, output, system prompt and usage.  Timing is reported, not compared:
    it differs between any two runs.  Aligning by position within an agent, not by global issue
    number, keeps the match when parallelism changes the order calls were issued in."""
    a_groups, b_groups = _ops_by_key(store_a, run_a), _ops_by_key(store_b, run_b)
    only_a: List[str] = []
    only_b: List[str] = []
    counts = {"a": 0, "b": 0, "matched": 0, "different": 0, "only_a": 0, "only_b": 0}
    differences: List[Dict[str, Any]] = []
    lat_a = lat_b = 0.0

    def nxt(it):
        return next(it, None)

    ga, gb = nxt(a_groups), nxt(b_groups)
    while ga is not None or gb is not None:
        if gb is None or (ga is not None and ga[0] < gb[0]):
            ops_a, ops_b, key = list(ga[1]), [], ga[0]
            ga = nxt(a_groups)
        elif ga is None or gb[0] < ga[0]:
            ops_a, ops_b, key = [], list(gb[1]), gb[0]
            gb = nxt(b_groups)
        else:
            ops_a, ops_b, key = list(ga[1]), list(gb[1]), ga[0]
            ga, gb = nxt(a_groups), nxt(b_groups)
        counts["a"] += len(ops_a)
        counts["b"] += len(ops_b)
        for index in range(max(len(ops_a), len(ops_b))):
            op_a = ops_a[index] if index < len(ops_a) else None
            op_b = ops_b[index] if index < len(ops_b) else None
            label = f"{key[0] or '-'}:{key[1] or '-'}#{index}"
            if op_a is None or op_b is None:
                side = "only_b" if op_a is None else "only_a"
                counts[side] += 1
                (only_b if op_a is None else only_a).append(
                    f"{label} op:{(op_b or op_a)['op_id']}")
                continue
            counts["matched"] += 1
            ra, rb = _record(store_a, run_a, op_a), _record(store_b, run_b, op_b)
            lat_a += ra["latency_s"] or 0.0
            lat_b += rb["latency_s"] or 0.0
            changed = {}
            for field in DIFF_FIELDS:
                va, vb = ra.get(field), rb.get(field)
                if va != vb:
                    changed[field] = {"a": va, "b": vb,
                                      "recorded": [va is not None, vb is not None]}
            if changed:
                counts["different"] += 1
                differences.append({"at": label, "kind": op_a["kind"], "op_a": op_a["op_id"],
                                    "op_b": op_b["op_id"], "changed": changed,
                                    "latency_s": [ra["latency_s"], rb["latency_s"]]})
    return {"run_a": run_a, "run_b": run_b, "counts": counts,
            "latency_s": {"a": round(lat_a, 6), "b": round(lat_b, 6)},
            "differences": differences, "only_a": only_a, "only_b": only_b,
            "identical": not (differences or only_a or only_b)}


def _short(value: Any, limit: int = 160) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = text.replace("\n", "\\n")
    return text if len(text) <= limit else text[:limit] + f"... [{len(text)} chars]"


def diff_text(result: Dict[str, Any], limit: int = 25) -> Iterator[str]:
    c = result["counts"]
    yield f"A  {result['run_a']}  {c['a']} ops"
    yield f"B  {result['run_b']}  {c['b']} ops"
    yield (f"matched {c['matched']}   different {c['different']}   only in A {c['only_a']}   "
           f"only in B {c['only_b']}")
    yield f"time in matched ops  A {result['latency_s']['a']:.3f}s   B {result['latency_s']['b']:.3f}s"
    if result["identical"]:
        yield "no difference in state, error, input, output, system prompt or usage"
        return
    for diff in result["differences"][:limit]:
        yield f"\n{diff['at']}  ({diff['kind']})  A op:{diff['op_a']}  B op:{diff['op_b']}"
        for field, change in diff["changed"].items():
            note = ""
            if change["recorded"] != [True, True]:
                note = "  (not recorded in " + " and ".join(
                    s for s, r in zip("AB", change["recorded"]) if not r) + ")"
            yield f"  {field}{note}"
            yield f"    A: {_short(change['a'])}"
            yield f"    B: {_short(change['b'])}"
    if len(result["differences"]) > limit:
        yield f"\n... {len(result['differences']) - limit} more differing ops (use --json)"
    for title, items in (("only in A", result["only_a"]), ("only in B", result["only_b"])):
        if items:
            yield f"\n{title}:"
            for item in items[:limit]:
                yield f"  {item}"
            if len(items) > limit:
                yield f"  ... {len(items) - limit} more"


# -- export ------------------------------------------------------------------------------------
_EXPORT_TABLES = ("ops", "op_parents", "turn_provenance", "service_io", "events", "run_messages",
                  "run_blobs")


def _inline(store: RunStore, row: Dict[str, Any], limit: int, stats: Dict[str, int]
            ) -> Dict[str, Any]:
    """The row with every blob reference replaced by the blob (or by what became of it)."""
    out = {}
    for key, value in row.items():
        if isinstance(value, str) and value.startswith(BLOB_PREFIX):
            path = os.path.join(store.blob_dir, value[len(BLOB_PREFIX):])
            try:
                size = os.path.getsize(path)
            except OSError:
                stats["missing_blobs"] += 1
                value = {"$blob": value, "missing": True}
            else:
                if size > limit:
                    stats["omitted_blobs"] += 1
                    value = {"$blob": value, "omitted": f"{size} bytes over the limit"}
                else:
                    value = {"$blob": value, "text": store.read_blob(value)}
        out[key] = value
    return out


def export_run(store: RunStore, run: Dict[str, Any], dest: Optional[str], *,
               include_values: bool = False, blob_limit: int = EXPORT_BLOB_LIMIT) -> Dict[str, Any]:
    """Write the run as gzip-compressed JSON lines: a manifest, then ``{"table", "row"}`` lines,
    then an ``end`` line with the SHA-256 of every byte before it.  Written to a temporary file
    next to ``dest`` and renamed, mode 0600, so a failed export leaves nothing half-written.

    Values were redacted when they were recorded; nothing is redacted or unredacted here.  A run
    recorded with ``capture=full`` holds the application's inputs and outputs, so it is exported
    only with ``include_values``.
    """
    run_id = run["run_id"]
    capture = capture_of(run)
    if capture == "full" and not include_values:
        raise ViewError(
            f"run {run_id} was recorded with capture=full: its export holds the values the "
            "application sent and received (redacted).  Pass --include-values to export it.")
    counts = {t: store._query(f"SELECT COUNT(*) AS n FROM {t} WHERE run_id=?", (run_id,))[0]["n"]
              for t in _EXPORT_TABLES}
    stats = {"missing_blobs": 0, "omitted_blobs": 0}
    try:
        import motif_ai
        version = motif_ai.__version__
    except Exception:                                       # noqa: BLE001
        version = None
    digest = hashlib.sha256()
    target = dest if dest else None
    handle, tmp = None, None
    if target:
        folder = os.path.dirname(os.path.abspath(target))
        fd, tmp = tempfile.mkstemp(prefix=".motif-export-", dir=folder)
        handle = os.fdopen(fd, "wb")
    else:
        handle = sys.stdout.buffer                          # streamed, never held whole
    try:
        with gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as gz:
            def put(obj: Dict[str, Any]) -> None:
                line = (json.dumps(obj, default=str, sort_keys=True) + "\n").encode("utf-8")
                digest.update(line)
                gz.write(line)
            put({"type": "manifest", "format": "motif-export", "version": EXPORT_VERSION,
                 "motif_ai": version, "run_id": run_id, "application_id": run["application_id"],
                 "capture": capture, "values_included": capture != "full" or include_values,
                 "counts": counts, "blob_limit": blob_limit, "created": time.time()})
            put({"table": "runs", "row": _inline(store, run, blob_limit, stats)})
            for table in _EXPORT_TABLES:
                for row in store.iter_query(f"SELECT * FROM {table} WHERE run_id=?", (run_id,)):
                    put({"table": table, "row": _inline(store, row, blob_limit, stats)})
            end = {"type": "end", "sha256": digest.hexdigest(), **stats}
            gz.write((json.dumps(end, sort_keys=True) + "\n").encode("utf-8"))
        if tmp:
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.chmod(tmp, 0o600)
            os.replace(tmp, target)
            tmp = None
    finally:
        if tmp:
            try:
                handle.close()
            except Exception:                               # noqa: BLE001
                pass
            try:
                os.unlink(tmp)
            except OSError:
                pass
    if not target:
        handle.flush()
    return {"run_id": run_id, "counts": counts, "sha256": end["sha256"], **stats,
            "path": target}


# -- media ---------------------------------------------------------------------------------------
def _file_name(index: int, direction: str, record: Dict[str, Any]) -> str:
    """A name for a stored media file that cannot leave its folder: the position, the direction, the
    start of the hash and an extension from the type; the recorded name only as a cleaned suffix."""
    ext = mimetypes.guess_extension(record.get("mime_type") or "") or ".bin"
    stem = os.path.splitext(os.path.basename(str(record.get("name") or "")))[0]
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:60].strip("._")
    return f"{index:02d}-{direction}-{(record.get('sha256') or 'x')[:12]}" + (f"-{label}" if label else "") + ext


def export_media(store: RunStore, run: Dict[str, Any], call: str, out_dir: str) -> List[Dict[str, Any]]:
    """Write the media a turn was sent and made into ``out_dir`` (made if missing; nothing is overwritten).
    Returns one entry per part: ``direction``, ``file`` (or ``None``) and why not (``stored``)."""
    ops = [o for o in iter_ops(store, run["run_id"]) if o["op_id"] == call or o["op_id"].startswith(call)]
    if len(ops) != 1:
        raise ViewError(f"no single op of this run starts with {call!r}" if not ops else
                        f"{call!r} matches {len(ops)} ops; give more of its id")
    turn = _turn(store, run["run_id"], ops[0]["op_id"])
    phases = _json(store, turn.get("phases_json")) if turn else None
    if not phases or not (phases.get("media_in") or phases.get("media_out")):
        raise ViewError("this op has no recorded media")
    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    listed: List[Dict[str, Any]] = []
    for direction, key in (("in", "media_in"), ("out", "media_out")):
        for index, record in enumerate(phases.get(key) or []):
            entry: Dict[str, Any] = {"direction": direction, "kind": record.get("kind"),
                                     "mime_type": record.get("mime_type"), "stored": record.get("stored"),
                                     "file": None}
            if record.get("url"):
                entry["url"] = record["url"]
            if record.get("ref"):
                path = os.path.join(out_dir, _file_name(index, direction, record))
                try:
                    data = store.read_media(record["ref"], record.get("sha256"))
                    with open(path, "xb") as handle:
                        handle.write(data)
                    entry["file"] = path
                except FileExistsError:
                    raise ViewError(f"{path} exists; use an empty folder") from None
                except OSError as exc:
                    entry["stored"] = f"unreadable: {exc}"
            listed.append(entry)
    return listed
