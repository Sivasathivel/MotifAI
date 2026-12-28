"""``motif-ai inspect``: what the run store recorded of one op (FR-REP-01).

Reads the run store only.  It imports and runs no application code, and it does not redact
again: values were redacted when they were written, and the store is what ``replay`` reads, so
changing the output here cannot change a replay.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from motif_ai.runtime.runstore import BLOB_PREFIX, RunStore

CUT_AT = 2000                    # characters of one value shown in text output without --full


class InspectError(Exception):
    """A request that matches nothing, or cannot be understood."""


# -- finding ops -------------------------------------------------------------------------------
def _like(prefix: str) -> str:
    return prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def find_by_op(store: RunStore, run_id: str, ref: str) -> List[Dict[str, Any]]:
    """Ops whose id is ``ref`` (with or without ``op:``), else those it is a prefix of."""
    ref = ref[3:] if ref.startswith("op:") else ref
    if not re.fullmatch(r"[0-9A-Za-z_-]+", ref or ""):
        raise InspectError(f"not an op id: {ref!r}")
    exact = store._query("SELECT * FROM ops WHERE run_id=? AND op_id=?", (run_id, ref))
    if exact:
        return exact
    return store._query("SELECT * FROM ops WHERE run_id=? AND op_id LIKE ? ESCAPE '\\' "
                        "ORDER BY seq", (run_id, _like(ref)))


def parse_turn(spec: str) -> Tuple[Optional[str], Optional[str], Optional[str], int]:
    """``[WF:]AGENT[:CONV]:TURN`` as (workflow, agent, conversation, turn); a part that is not
    given is ``None`` and matches anything.  With three parts the middle one is told by what
    the run holds (see :func:`find_by_turn`), so the first two are returned as (p0, p1, None)
    and the caller tries both readings."""
    parts = spec.split(":")
    try:
        turn = int(parts[-1])
    except ValueError:
        raise InspectError(f"--turn must end in a turn number: WF:AGENT[:CONV]:TURN, got {spec!r}"
                           ) from None
    head = parts[:-1]
    if not 1 <= len(head) <= 3 or not all(head):
        raise InspectError(f"--turn is WF:AGENT[:CONV]:TURN (WF and CONV optional), got {spec!r}")
    if len(head) == 1:
        return None, head[0], None, turn
    if len(head) == 3:
        return head[0], head[1], head[2], turn
    return head[0], head[1], None, turn            # WF:AGENT or AGENT:CONV: both are tried


def find_by_turn(store: RunStore, run_id: str, spec: str) -> List[Dict[str, Any]]:
    """Every op of the run that is that turn.  Parts left out match anything, so a developer who
    does not know the workflow or the conversation gets all the turns that fit."""
    workflow, agent, conversation, turn = parse_turn(spec)
    rows = store._query(
        "SELECT o.* FROM ops o JOIN turn_provenance t ON t.run_id=o.run_id AND t.op_id=o.op_id "
        "WHERE t.run_id=? AND t.turn=? ORDER BY o.seq", (run_id, turn))
    two = spec.count(":") == 2                      # a:b:TURN is WF:AGENT or AGENT:CONV
    conv_of = {r["op_id"]: r["conversation_id"] for r in store._query(
        "SELECT op_id, conversation_id FROM turn_provenance WHERE run_id=? AND turn=?",
        (run_id, turn))}

    def fits(row) -> bool:
        conv = conv_of.get(row["op_id"])
        if two:
            return ((row["workflow_id"] == workflow and row["agent_id"] == agent)
                    or (row["agent_id"] == workflow and conv == agent))
        return ((workflow is None or row["workflow_id"] == workflow)
                and row["agent_id"] == agent
                and (conversation is None or conv == conversation))
    return [row for row in rows if fits(row)]


def available_turns(store: RunStore, run_id: str, spec: str) -> str:
    """For a ``--turn`` that matched nothing: the turn numbers the run holds for that agent
    (numbers also count the notes an application ``remember()``s, so they are not 0, 1, 2...)."""
    try:
        agent = parse_turn(spec)[1]
    except InspectError:
        return ""
    rows = store._query(
        "SELECT workflow_id, conversation_id, turn FROM turn_provenance WHERE run_id=? AND "
        "agent_id=? ORDER BY turn", (run_id, agent))
    if not rows:
        return f"; the run holds no turn of agent {agent!r}"
    shown = ", ".join(f"{r['workflow_id']}:{agent}:{r['turn']}" for r in rows[:12])
    more = f" (and {len(rows) - 12} more)" if len(rows) > 12 else ""
    return (f"; turns of {agent!r} in this run: {shown}{more}.  Turn numbers also count notes "
            "the application remembers, so they need not be consecutive")


# -- reading what was recorded -----------------------------------------------------------------
def _text(store: RunStore, value: Optional[str]) -> Optional[str]:
    if isinstance(value, str) and value.startswith(BLOB_PREFIX):
        try:
            return store.read_blob(value)
        except (OSError, ValueError, KeyError):
            return f"[blob not available: {value}]"
    return value


def _json(store: RunStore, value: Optional[str]) -> Any:
    text = _text(store, value)
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


def _edges(store: RunStore, run_id: str, op_id: str) -> Dict[str, List[Dict[str, Any]]]:
    """One hop each way: the ops this one came after, and the ops that came after it."""
    def side(sql: str, key: str) -> List[Dict[str, Any]]:
        out = []
        for edge in store._query(sql, (run_id, op_id)):
            other = store._query("SELECT op_id, kind, workflow_id, agent_id, node_id, state "
                                 "FROM ops WHERE run_id=? AND op_id=?", (run_id, edge[key]))
            row = other[0] if other else {"op_id": edge[key]}
            out.append({"edge": edge["kind"], "op_id": row["op_id"], "kind": row.get("kind"),
                        "workflow_id": row.get("workflow_id"), "node_id": row.get("node_id"),
                        "agent_id": row.get("agent_id"), "state": row.get("state")})
        return out
    return {"parents": side("SELECT parent_id, kind FROM op_parents WHERE run_id=? AND op_id=?",
                            "parent_id"),
            "children": side("SELECT op_id, kind FROM op_parents WHERE run_id=? AND parent_id=?",
                             "op_id")}


def _context(store: RunStore, run_id: str, recorded: Any) -> Any:
    """The messages of a turn's first request.  A context is recorded as the ids of its messages
    (each stored once per run); an older store holds the list itself."""
    if not (isinstance(recorded, dict) and isinstance(recorded.get("messages"), list)):
        return recorded
    messages = []
    for sha in recorded["messages"]:
        rows = store._query("SELECT body FROM run_messages WHERE run_id=? AND sha256=?",
                            (run_id, sha))
        message = _json(store, rows[0]["body"]) if rows else None
        messages.append(message if message is not None
                        else {"role": None, "content": f"[message {sha[:12]} was not recorded]"})
    return messages


def build(store: RunStore, run_id: str, op: Dict[str, Any]) -> Dict[str, Any]:
    """Everything recorded for one op, values resolved (blobs read), as plain data."""
    op_id = op["op_id"]
    view: Dict[str, Any] = {
        "run_id": run_id, "op_id": op_id, "kind": op["kind"],
        "workflow_id": op["workflow_id"], "agent_id": op["agent_id"], "node_id": op["node_id"],
        "state": op["state"], "issued": op["issued"], "started": op["started"],
        "ended": op["ended"], "cpu_time_s": op.get("cpu_time_s"),
        "error": _json(store, op.get("error_json")), "links": _edges(store, run_id, op_id)}
    notes = store._query("SELECT key, value FROM op_annotations WHERE run_id=? AND op_id=? ORDER BY key",
                         (run_id, op_id))
    if notes:                                    # labels from motif_ai.annotate
        view["annotations"] = {n["key"]: _json(store, n["value"]) for n in notes}
    given = store.feedback_of(run_id, op_id)
    if given:
        view["feedback"] = [{k: f[k] for k in ("key", "score", "comment", "ts", "source")} for f in given]
    if op["kind"] == "service":
        rows = store._query("SELECT * FROM service_io WHERE run_id=? AND op_id=?",
                            (run_id, op_id))
        io = rows[0] if rows else {}
        view["service"] = {"inputs": _json(store, io.get("inputs")),
                           "outputs": _json(store, io.get("outputs"))}
        return view
    rows = store._query("SELECT * FROM turn_provenance WHERE run_id=? AND op_id=?",
                        (run_id, op_id))
    if rows:
        t = rows[0]
        context = _context(store, run_id, _json(store, t["context_json"]))
        phases = _json(store, t["phases_json"]) or {}
        view["turn"] = {
            "conversation_id": t["conversation_id"], "turn": t["turn"],
            "input": phases.get("input"),
            "shown": _json(store, t["shown_json"]),
            "retrievals": _json(store, t["retrieval_json"]),
            "system_prompt": _text(store, t["system_prompt"]),
            "context": context,
            "model_requests": _json(store, t["model_json"]),
            "reply": _text(store, t.get("reply_text")),
            "phases": phases,
            "usage": _json(store, t["usage_json"]),
            "written": _json(store, t.get("written_json")),
            "state": _json(store, op.get("state_json"))}
    return view


# -- text output -------------------------------------------------------------------------------
class _Cut:
    """Cuts long values for text output and counts them."""

    def __init__(self, full: bool) -> None:
        self.full, self.count = full, 0

    def __call__(self, value: Any) -> str:
        text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
        if self.full or len(text) <= CUT_AT:
            return text
        self.count += 1
        return f"{text[:CUT_AT]}\n[... {len(text) - CUT_AT} more characters; --full shows them]"


def _indent(text: str, by: str = "  ") -> str:
    return "\n".join(by + line for line in text.splitlines()) or by


def _link_line(link: Dict[str, Any]) -> str:
    who = link.get("agent_id") or link.get("node_id") or "-"
    return (f"  {link['edge']:8} {link['op_id']}  {link.get('kind') or '?'}  "
            f"{link.get('workflow_id') or '-'}:{who}  {link.get('state') or ''}")


def render(view: Dict[str, Any], full: bool = False) -> Tuple[str, int]:
    """The text of one op, and how many values were cut (0 with ``full``)."""
    cut = _Cut(full)
    out: List[str] = []

    def section(title: str, body: Any) -> None:
        if body is None or body == [] or body == {}:
            return
        out.append(f"\n{title}\n{_indent(cut(body))}")

    who = view["agent_id"] or view["node_id"] or "-"
    out.append(f"op        {view['op_id']}   {view['kind']}   {view['state']}")
    out.append(f"run       {view['run_id']}")
    out.append(f"node      {view['workflow_id'] or '-'} : {who}")
    if view["started"] is not None and view["ended"] is not None:
        cpu = view["cpu_time_s"]
        out.append(f"latency   {view['ended'] - view['started']:.3f}s"
                   + (f"   cpu {cpu:.3f}s" if cpu is not None else ""))
    for f in view.get("feedback") or ():
        out.append("feedback  " + f["key"] + ("" if f["score"] is None else f" {f['score']:g}")
                   + (f"  {f['comment']!r}" if f["comment"] else "") + f"  ({f['source']})")
    if view.get("annotations"):
        out.append("labels    " + "  ".join(f"{k}={json.dumps(v)}" for k, v in view["annotations"].items()))
    turn = view.get("turn")
    if turn:
        out.append(f"turn      {turn['turn']}   conversation {turn['conversation_id']}")
        requests = turn["model_requests"] or []
        priced = [r["cost_usd"] for r in requests if r.get("cost_usd") is not None]
        if priced or any(r.get("prompt_tokens") for r in requests):
            out.append("cost      " + (f"${sum(priced):.6f} (an estimate from the prices given)"
                                       if priced else "n/a (no price for this model: LLM(price=...) or [prices])"))
        objective = (turn["phases"] or {}).get("objective")
        if objective:
            out.append(f"objective {objective['text']}   [{objective['source']}]"
                       + (f"   belief {objective['belief']}" if objective.get("belief") else ""))
        if (turn["phases"] or {}).get("prompt_hash"):
            out.append(f"prompt    {turn['phases']['prompt_hash'][:12]}   (hash of the agent's own system prompt)")
        section("INPUT", turn["input"])
        shown = turn["shown"] or {}
        section("NOTES SHOWN", [f"{n.get('agent_id')}/{n.get('node_id')} v{n.get('version')} "
                                f"({n.get('kind')})" for n in shown.get("shown", [])])
        section("REFS", shown.get("refs"))
        for number, search in enumerate(turn["retrievals"] or [], 1):
            section(f"RETRIEVAL {number}", search)
        section("SYSTEM PROMPT", turn["system_prompt"])
        section("CONTEXT", turn["context"])
        for number, request in enumerate(turn["model_requests"] or [], 1):
            section(f"MODEL REQUEST {number}", request)
        section("REPLY", turn["reply"])
        tools = (turn["phases"] or {}).get("tools")
        for tool in tools or []:
            section(f"TOOL {tool.get('name')}", tool)
        written = turn["written"]
        if written:
            block = written.get("state_block")
            note = {"missing": "the reply had no state block: the node is an excerpt of the reply",
                    "unusable": "the state block could not be read: "
                                + "; ".join(written.get("problems") or ["no reason recorded"])
                    }.get(block)
            section("MEMORY NODE WRITTEN" + (f"  [state block {block}: {note}]" if note else ""),
                    written)
        section("USAGE", turn["usage"])
    service = view.get("service")
    if service:
        section("INPUTS", service["inputs"])
        section("OUTPUT", service["outputs"])
    if view["error"]:
        section("ERROR", view["error"])
    links = view["links"]
    for title, key in (("AFTER (parents)", "parents"), ("BEFORE (children)", "children")):
        if links[key]:
            out.append(f"\n{title}\n" + "\n".join(_link_line(link) for link in links[key]))
    return "\n".join(out) + "\n", cut.count
