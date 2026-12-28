"""Sessions of the run store (M7b-7b): the conversation an op belongs to, across runs.

A session is the ``conversation_id`` of an agent turn (a stable id the workflow gives a conversation), or the
value of the label ``session`` the code gave with ``motif_ai.annotate(session=...)`` when it has its own idea of
one (a user, a ticket).  A replay or resume is a new run of the same session, linked by ``parent_run_id``: it
shows under the session of its source, marked ``replay of RUN``, and a live replay holds only the ops it ran
live, so nothing is counted twice.  Reads only; a store older than schema 6 has everything this needs."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from motif_ai.runtime.runstore import RunStore


def session_of_ops(store: RunStore, run_id: str) -> Dict[str, str]:
    """op id -> session of a run (ops with neither a label nor a conversation are left out)."""
    out: Dict[str, str] = {}
    for row in store._query("SELECT op_id, conversation_id FROM turn_provenance WHERE run_id=?", (run_id,)):
        if row["conversation_id"]:
            out[row["op_id"]] = str(row["conversation_id"])
    for row in store._query("SELECT op_id, value FROM op_annotations WHERE run_id=? AND key='session'", (run_id,)):
        try:
            value = json.loads(row["value"])
        except (TypeError, ValueError):
            continue
        if value not in (None, ""):
            out[row["op_id"]] = str(value)
    return out


def list_sessions(store: RunStore, run_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """One row per session: its runs (newest first, each with the run it replays), turns, first and last time.
    ``run_ids`` narrows it to those runs."""
    runs = {r["run_id"]: r for r in store.list_runs()}
    wanted = list(runs) if run_ids is None else [r for r in run_ids if r in runs]
    sessions: Dict[str, Dict[str, Any]] = {}
    for run_id in wanted:
        run = runs[run_id]
        counts: Dict[str, int] = {}
        for session in session_of_ops(store, run_id).values():
            counts[session] = counts.get(session, 0) + 1
        for session, turns in counts.items():
            entry = sessions.setdefault(session, {"session": session, "runs": [], "turns": 0,
                                                  "first": run["started"], "last": run["started"]})
            entry["runs"].append({"run_id": run_id, "turns": turns, "started": run["started"],
                                  "replay_of": run.get("parent_run_id")})
            entry["turns"] += turns
            entry["first"] = min(entry["first"], run["started"])
            entry["last"] = max(entry["last"], run["ended"] or run["started"])
    # a replay or resume answers from its source's record, so it may hold no op of its own: it still belongs
    # to its source's sessions (oldest first, so a replay of a replay follows)
    for run_id in sorted(wanted, key=lambda r: runs[r]["started"]):
        parent = runs[run_id].get("parent_run_id")
        for entry in sessions.values():
            if any(r["run_id"] == parent for r in entry["runs"]) and not any(r["run_id"] == run_id for r in entry["runs"]):
                run = runs[run_id]
                entry["runs"].append({"run_id": run_id, "turns": 0, "started": run["started"], "replay_of": parent})
                entry["last"] = max(entry["last"], run["ended"] or run["started"])
    for entry in sessions.values():
        entry["runs"].sort(key=lambda r: r["started"], reverse=True)
    return sorted(sessions.values(), key=lambda e: e["last"], reverse=True)


def runs_of_session(store: RunStore, session: str) -> List[str]:
    """Ids of the runs holding ops of ``session`` (an exact id), oldest first."""
    found = [r["run_id"] for e in list_sessions(store) if e["session"] == session for r in e["runs"]]
    runs = {r["run_id"]: r["started"] for r in store.list_runs()}
    return sorted(found, key=lambda rid: runs[rid])


def ops_of_session(store: RunStore, run_id: str, session: str) -> List[str]:
    return [op for op, s in session_of_ops(store, run_id).items() if s == session]
