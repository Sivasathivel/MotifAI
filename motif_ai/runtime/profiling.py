"""``motif-ai profile`` (M8a): where the time of a run went.

Two sources, kept apart because they cost differently:

* **the run record** (free): every op has when it was issued, started and ended, its CPU time, the latency of
  each model request and tool call inside it, and why it waited (``permits_waited_json``: a provider permit, the
  agent's FIFO, a CPU permit).  From these, :func:`breakdown` gives the wall-clock summary (parallelism achieved,
  idle share, the critical path), a table by node and the slowest ops.  It reads the store only, so
  ``profile --run RUN`` needs no code to run;
* **cProfile** (slows the code: often 1.5 to 3 times): :class:`Hotspots` runs for the whole process, threads
  included (Python 3.12 and later profile every thread through one profiler; earlier versions get one profiler per
  thread through ``threading.setprofile``, merged at the end), and sorts the functions into the application's code,
  ``motif_ai``, libraries and waiting (a lock, a socket, a sleep).  Only ``motif-ai profile PATH`` turns it on, never a
  normal run; its numbers are thread-seconds, so they can add up to more than the wall clock.

The report contains names and numbers, never the content of an op."""
from __future__ import annotations

import cProfile
import json
import os
import pstats
import sys
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple

from motif_ai.runtime.runstore import RunStore

#: builtin or C functions in which a thread sits waiting rather than working
_WAITING = ("acquire", "sleep", "select", "poll", "recv", "recv_into", "wait", "kevent", "epoll", "accept",
            "read of '_ssl", "_wait", "_select", "get of '_queue", "join")


_WAITING_MODULES = ("threading.py", "queue.py", "selectors.py", "socket.py", "ssl.py", "subprocess.py", "asyncio.py")


def name_is_wait(function: str) -> bool:
    return function in ("wait", "acquire", "get", "join", "select", "sleep", "recv", "read", "accept", "_wait",
                        "wait_for", "communicate")


# -- from the record -----------------------------------------------------------------------------
def _num(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


def breakdown(store: RunStore, run_id: str, top: int = 10) -> Dict[str, Any]:
    """The report of one run, from its record."""
    from motif_ai.runtime.inspection import _json
    run = (store._query("SELECT * FROM runs WHERE run_id=?", (run_id,)) or [None])[0]
    if run is None:
        raise LookupError(f"no run {run_id}")
    ops = store._query("SELECT * FROM ops WHERE run_id=?", (run_id,))
    edges = store._query("SELECT op_id, parent_id, kind FROM op_parents WHERE run_id=?", (run_id,))
    turns = {t["op_id"]: t for t in store._query(
        "SELECT op_id, model_json, phases_json FROM turn_provenance WHERE run_id=?", (run_id,))}
    nested = {e["op_id"] for e in edges if e["kind"] == "call"}      # a service op made by the code of another op
    rows: List[Dict[str, Any]] = []
    for op in ops:
        started, ended, issued = op.get("started"), op.get("ended"), op.get("issued")
        ran = (ended - started) if started is not None and ended is not None else 0.0
        queued = (started - issued) if started is not None and issued is not None else 0.0
        model_s = tool_s = 0.0
        tokens = 0
        turn = turns.get(op["op_id"])
        if turn:
            for request in _json(store, turn.get("model_json")) or []:
                model_s += _num(request.get("latency_s"))
                tokens += int(_num(request.get("prompt_tokens")) + _num(request.get("completion_tokens")))
            for tool in (_json(store, turn.get("phases_json")) or {}).get("tools") or []:
                if isinstance(tool, dict):
                    tool_s += _num(tool.get("latency_s"))
        try:
            waits = json.loads(op.get("permits_waited_json") or "null") or {}
        except ValueError:
            waits = {}
        rows.append({"op_id": op["op_id"], "kind": op["kind"], "node": (op.get("workflow_id") or "-") + ":" +
                     str(op.get("agent_id") or op.get("node_id") or "-"), "state": op.get("state"),
                     "started": started, "ended": ended, "run_s": max(ran, 0.0), "queued_s": max(queued, 0.0),
                     "model_s": model_s, "tool_s": tool_s, "cpu_s": _num(op.get("cpu_time_s")),
                     "waits": waits, "tokens": tokens, "nested": op["op_id"] in nested})
    last = max([r["ended"] for r in rows if r["ended"] is not None] + [run.get("ended") or 0.0])
    wall = max((run.get("ended") or last) - run["started"], 0.0)
    own = [r for r in rows if not r["nested"]]               # nested ones are inside their caller's time
    busy = _union([(r["started"], r["ended"]) for r in own if r["started"] is not None and r["ended"] is not None])
    op_seconds = sum(r["run_s"] for r in own)
    path, path_s = _critical_path(rows, edges)
    on_path = set(path)
    causes: Dict[str, float] = {}
    for r in rows:
        for cause, seconds in r["waits"].items():
            causes[cause] = causes.get(cause, 0.0) + _num(seconds)
    queued_total = sum(r["queued_s"] for r in own)
    nodes: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        n = nodes.setdefault(r["node"], {"node": r["node"], "ops": 0, "failed": 0, "queued_s": 0.0, "run_s": 0.0,
                                         "model_s": 0.0, "tool_s": 0.0, "cpu_s": 0.0, "tokens": 0, "waits": {}})
        n["ops"] += 1
        n["failed"] += r["state"] in ("failed", "outcome_unknown")
        for key in ("queued_s", "run_s", "model_s", "tool_s", "cpu_s", "tokens"):
            n[key] += r[key]
        for cause, seconds in r["waits"].items():
            n["waits"][cause] = n["waits"].get(cause, 0.0) + _num(seconds)
    slow = sorted(rows, key=lambda r: r["run_s"], reverse=True)[:top]
    return {
        "run_id": run_id, "status": run["status"], "wall_s": round(wall, 6), "ops": len(rows),
        "op_seconds": round(op_seconds, 6),
        "parallelism": round(op_seconds / wall, 3) if wall > 0 else None,
        "busy_s": round(busy, 6), "idle_s": round(max(wall - busy, 0.0), 6),
        "idle_share": round(max(wall - busy, 0.0) / wall, 4) if wall > 0 else None,
        "critical_path": {"ops": len(path), "seconds": round(path_s, 6),
                          "share_of_wall": round(path_s / wall, 4) if wall > 0 else None,
                          "op_ids": path[:50]},
        "waits": {"by_cause_s": {k: round(v, 6) for k, v in sorted(causes.items())},
                  "queued_s": round(queued_total, 6),
                  "unattributed_s": round(max(queued_total - sum(causes.values()), 0.0), 6)},
        "nodes": [_rounded(n) for n in sorted(nodes.values(), key=lambda n: n["run_s"], reverse=True)],
        "slowest": [dict(_rounded(r), on_critical_path=r["op_id"] in on_path) for r in slow],
        "note": ("op times are those of the record; model and tool seconds are inside an op's running time and "
                 "overlap when a turn makes requests in parallel"),
    }


def _change(before: Optional[float], after: Optional[float]) -> Dict[str, Any]:
    """``{"before", "after", "change", "percent"}``: ``None`` where a side or the base is missing or zero."""
    out: Dict[str, Any] = {"before": before, "after": after, "change": None, "percent": None}
    if before is not None and after is not None:
        out["change"] = round(after - before, 6)
        if before:
            out["percent"] = round((after - before) / before * 100, 1)
    return out


def diff_breakdowns(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """What changed between the reports of two runs (:func:`breakdown`), after minus before.  Times are those of the
    two records: runs of different inputs or machines differ for reasons that are not the code, so the figures say
    what changed, not why.  Hot spots (cProfile) are not in a record and are not compared."""
    keys = ("wall_s", "op_seconds", "parallelism", "busy_s", "idle_s")
    out: Dict[str, Any] = {"before": before["run_id"], "after": after["run_id"],
                           "totals": {k: _change(before.get(k), after.get(k)) for k in keys}}
    out["totals"]["ops"] = _change(float(before["ops"]), float(after["ops"]))
    out["critical_path_s"] = _change(before["critical_path"]["seconds"], after["critical_path"]["seconds"])
    bw, aw = before["waits"], after["waits"]
    causes = sorted(set(bw["by_cause_s"]) | set(aw["by_cause_s"]))
    out["waits"] = {"queued_s": _change(bw["queued_s"], aw["queued_s"]),
                    "by_cause_s": {c: _change(bw["by_cause_s"].get(c, 0.0), aw["by_cause_s"].get(c, 0.0))
                                   for c in causes}}
    a_nodes = {n["node"]: n for n in before["nodes"]}
    b_nodes = {n["node"]: n for n in after["nodes"]}
    rows = []
    for name in sorted(set(a_nodes) | set(b_nodes)):
        x, y = a_nodes.get(name), b_nodes.get(name)
        row: Dict[str, Any] = {"node": name, "status": "changed" if x and y else ("added" if y else "removed")}
        for key in ("ops", "run_s", "model_s", "tool_s", "cpu_s", "queued_s", "tokens"):
            row[key] = _change(float(x[key]) if x else None, float(y[key]) if y else None)
        rows.append(row)
    rows.sort(key=lambda r: abs(r["run_s"]["change"] or 0.0), reverse=True)     # the biggest movers first
    out["nodes"] = rows
    out["note"] = ("figures are those of the two records (after minus before); a different input, load or machine "
                   "changes them too; cProfile hot spots are not part of a record")
    return out


def render_diff(d: Dict[str, Any]) -> Iterator[str]:
    def cell(c: Dict[str, Any], unit: str = "s") -> str:
        if c["change"] is None:
            return f"{_fmt(c['before'])} -> {_fmt(c['after'])}"
        sign = "+" if c["change"] > 0 else ""
        pct = f" ({sign}{c['percent']:g}%)" if c["percent"] is not None else ""
        return f"{_fmt(c['before'])} -> {_fmt(c['after'])}  {sign}{c['change']:.3f}{unit}{pct}"
    yield f"profile {d['before'][:12]} -> {d['after'][:12]}"
    for key, label in (("wall_s", "wall"), ("op_seconds", "op-seconds"), ("idle_s", "idle"), ("busy_s", "busy")):
        yield f"{label:11} {cell(d['totals'][key])}"
    yield f"{'parallelism':11} {cell(d['totals']['parallelism'], '')}"
    yield f"{'critical':11} {cell(d['critical_path_s'])}"
    yield f"{'queued':11} {cell(d['waits']['queued_s'])}"
    for cause, c in d["waits"]["by_cause_s"].items():
        yield f"  wait {cause}: {cell(c)}"
    yield ""
    yield f"{'NODE':32} {'RUN_S':>26}  {'MODEL_S':>8} {'TOOL_S':>8} {'QUEUED_S':>8}  {'OPS':>7}"
    for n in d["nodes"]:
        def short(key: str) -> str:
            c = n[key]
            return "-" if c["change"] is None else f"{c['change']:+.3f}"
        run = n["run_s"]
        yield (f"{n['node'][:32]:32} {_fmt(run['before']):>8} -> {_fmt(run['after']):>8} {short('run_s'):>8}  "
               f"{short('model_s'):>8} {short('tool_s'):>8} {short('queued_s'):>8}  "
               f"{_fmt(n['ops']['before'], 0)}->{_fmt(n['ops']['after'], 0)}"
               + ("" if n["status"] == "changed" else f"  [{n['status']}]"))
    yield ""
    yield "note: " + d["note"]


def _fmt(value: Optional[float], places: int = 3) -> str:
    return "-" if value is None else f"{value:.{places}f}"


def _rounded(row: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for key, value in row.items():
        if key in ("started", "ended", "nested"):
            continue
        out[key] = round(value, 6) if isinstance(value, float) else (
            {k: round(v, 6) for k, v in value.items()} if isinstance(value, dict) else value)
    return out


def _union(intervals: List[Tuple[float, float]]) -> float:
    total, end = 0.0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def _critical_path(rows: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> Tuple[List[str], float]:
    """The longest chain of ops that had to follow one another (the edges that say one op waited for another:
    the agent's FIFO, data, the episode), by running time.  A call made from inside another op's code is part of
    that op's time, not a step after it."""
    by_id = {r["op_id"]: r for r in rows}
    parents: Dict[str, List[str]] = {}
    for e in edges:
        if e["kind"] != "call" and e["parent_id"] in by_id and e["op_id"] in by_id:
            parents.setdefault(e["op_id"], []).append(e["parent_id"])
    best: Dict[str, Tuple[float, Optional[str]]] = {}

    def solve(start: str) -> None:                               # iterative: a chain can be long
        stack = [(start, False)]
        visiting: set = set()
        while stack:
            node, done = stack.pop()
            if node in best:
                continue
            if done:
                visiting.discard(node)
                lead = max(((best[p][0], p) for p in parents.get(node, ()) if p in best), default=(0.0, None))
                best[node] = (lead[0] + by_id[node]["run_s"], lead[1])
                continue
            if node in visiting:
                continue                                          # a cycle: ignore the edge
            visiting.add(node)
            stack.append((node, True))
            stack.extend((p, False) for p in parents.get(node, ()) if p not in best and p not in visiting)
    for r in rows:
        if not r["nested"]:
            solve(r["op_id"])
    if not best:
        return [], 0.0
    end = max(best, key=lambda k: best[k][0])
    path, node = [], end
    while node is not None and len(path) <= len(rows):
        path.append(node)
        node = best[node][1]
    return list(reversed(path)), best[end][0]


def render(report: Dict[str, Any], hotspots: Optional[Dict[str, Any]] = None) -> Iterator[str]:
    """The report as text."""
    r = report
    yield f"run {r['run_id']}  ({r['status']})"
    wall = r["wall_s"]
    yield (f"wall {wall:.3f}s   {r['ops']} op(s), {r['op_seconds']:.3f} op-seconds   "
           f"parallelism {r['parallelism'] if r['parallelism'] is not None else '-'}   idle {r['idle_s']:.3f}s"
           + (f" ({r['idle_share'] * 100:.0f}%)" if r["idle_share"] is not None else ""))
    cp = r["critical_path"]
    yield (f"critical path {cp['ops']} op(s), {cp['seconds']:.3f}s"
           + (f" ({cp['share_of_wall'] * 100:.0f}% of wall)" if cp["share_of_wall"] is not None else "")
           + ": time that only shrinks if these ops get faster; the rest of the wall clock is overlap or waiting")
    w = r["waits"]
    parts = ", ".join(f"{k} {v:.3f}s" for k, v in w["by_cause_s"].items()) or "none recorded"
    yield f"waiting  queued {w['queued_s']:.3f}s in all: {parts}; {w['unattributed_s']:.3f}s not attributed to a limit"
    yield ""
    yield f"{'NODE':32} {'OPS':>4} {'FAIL':>4} {'RUN_S':>8} {'MODEL_S':>8} {'TOOL_S':>8} {'CPU_S':>8} {'QUEUED_S':>8} {'TOKENS':>8}"
    for n in r["nodes"]:
        yield (f"{n['node'][:32]:32} {n['ops']:>4} {n['failed']:>4} {n['run_s']:>8.3f} {n['model_s']:>8.3f} "
               f"{n['tool_s']:>8.3f} {n['cpu_s']:>8.3f} {n['queued_s']:>8.3f} {n['tokens']:>8}")
    yield ""
    yield f"slowest ops   (* = on the critical path)"
    for o in r["slowest"]:
        yield (f"  {o['op_id'][:13]:13} {o['node'][:30]:30} {o['kind']:8} run {o['run_s']:.3f}s  queued {o['queued_s']:.3f}s  "
               f"model {o['model_s']:.3f}s  tool {o['tool_s']:.3f}s{'  *' if o['on_critical_path'] else ''}")
    if hotspots:
        yield ""
        yield from render_hotspots(hotspots)
    yield ""
    yield "note: " + r["note"]


def render_hotspots(h: Dict[str, Any]) -> Iterator[str]:
    yield (f"cProfile (the run was slowed by profiling: use `profile --run RUN` or --no-cprofile for timings)")
    yield "thread-seconds by kind: " + ", ".join(f"{k} {v:.3f}s" for k, v in h["by_kind_s"].items())
    yield f"{'KIND':12} {'TOTAL_S':>8} {'CUM_S':>8} {'CALLS':>8}  FUNCTION"
    for f in h["functions"]:
        yield f"{f['kind']:12} {f['total_s']:>8.3f} {f['cumulative_s']:>8.3f} {f['calls']:>8}  {f['function']}"


# -- cProfile ------------------------------------------------------------------------------------
class Hotspots:
    """cProfile for the whole process while the block runs (threads included)."""

    def __init__(self, root: str) -> None:
        self.root = os.path.realpath(root)
        self.profile = cProfile.Profile()
        self.per_thread: List[cProfile.Profile] = []
        self._lock = threading.Lock()

    def _hook(self, frame, event, arg) -> None:               # Python before 3.12: one profiler per thread
        profile = cProfile.Profile()
        with self._lock:
            self.per_thread.append(profile)
        profile.enable()

    def __enter__(self) -> "Hotspots":
        if sys.version_info < (3, 12):
            threading.setprofile(self._hook)
        self.profile.enable()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.profile.disable()
        if sys.version_info < (3, 12):
            threading.setprofile(None)
            for p in self.per_thread:
                try:
                    p.disable()
                except Exception:                              # noqa: BLE001 - a thread that is gone
                    pass

    def stats(self) -> pstats.Stats:
        stats = pstats.Stats(self.profile)
        for p in self.per_thread:
            try:
                stats.add(p)
            except Exception:                                  # noqa: BLE001 - a profiler that never ran
                pass
        return stats

    def kind_of(self, filename: str, function: str) -> str:
        if filename == "~" or filename.startswith("<"):
            return "waiting" if any(w in function for w in _WAITING) else "builtin"
        real = os.path.realpath(filename)
        if os.path.basename(real) in _WAITING_MODULES and name_is_wait(function):
            return "waiting"
        if os.sep + "motif_ai" + os.sep in real:
            return "motif_ai"
        if real.startswith(self.root + os.sep) and "site-packages" not in real:
            return "application"
        return "libraries"

    def summary(self, top: int = 10) -> Dict[str, Any]:
        stats = self.stats().stats                               # {(file, line, name): (cc, nc, tt, ct, callers)}
        rows = []
        by_kind: Dict[str, float] = {}
        for (filename, line, name), (cc, nc, tt, ct, _callers) in stats.items():
            kind = self.kind_of(filename, name)
            by_kind[kind] = by_kind.get(kind, 0.0) + tt
            where = name if filename == "~" else f"{os.path.relpath(filename, self.root) if filename.startswith(self.root) else os.path.basename(filename)}:{line}({name})"
            rows.append({"kind": kind, "function": where, "calls": nc, "total_s": round(tt, 6),
                         "cumulative_s": round(ct, 6)})
        rows.sort(key=lambda r: r["total_s"], reverse=True)
        return {"by_kind_s": {k: round(v, 6) for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1])},
                "functions": rows[:top]}

    def dump(self, path: str) -> None:
        """Write the profile for ``pstats`` or snakeviz (owner-only file: it names code paths)."""
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.close(fd)
        self.stats().dump_stats(path)
