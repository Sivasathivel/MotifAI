"""Command handlers.  Exit codes (spec 17.3): 0 success, 2 usage/configuration, 5 runtime."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

from motif_ai.cli import PROG


class CliError(Exception):
    def __init__(self, message: str, code: int = 2):
        super().__init__(message)
        self.code = code


def dispatch(ns, app_args: List[str]) -> int:
    if ns.command == "run":
        return _run(ns, app_args)
    if ns.command == "replay":
        return _replay(ns, app_args)
    if ns.command == "resume":
        return _resume(ns, app_args)
    if ns.command == "profile":
        return _profile(ns, app_args)
    if ns.command == "interrupts":
        return _interrupts(ns)
    if ns.command == "resources":
        return _resources(ns)
    if ns.command == "explain":
        return _explain(ns)
    if ns.command == "inspect":
        return _inspect(ns)
    if ns.command == "deploy":
        from motif_ai.runtime.deploy.cli import run as _deploy
        return _deploy(ns)
    handler = {"trace": _trace, "graph": _graph, "logs": _logs, "events": _events, "diff": _diff,
               "ps": _ps, "stop": _stop, "validate": _validate, "serve": _serve, "bench": _bench,
               "export": _export, "media": _media, "feedback": _feedback, "sessions": _sessions, "versions": _versions,
               "stats": _stats, "prompts": _prompts, "eval": _eval, "ui": _ui, "answer": _answer}.get(ns.command)
    if handler:
        return handler(ns)
    if ns.command == "train":
        return {"data": _train_data, "submit": _train_submit, "status": _train_status,
                "backends": _train_backends}[ns.train_command](ns)
    return {"list": _runs_list, "show": _runs_show, "prune": _runs_prune}[ns.runs_command](ns)


def _emit(payload: Dict[str, Any]) -> None:
    print(json.dumps({"schema": 1, **payload}, indent=2, default=str))


def _fmt_time(ts) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)) if ts else "-"


# -- run ---------------------------------------------------------------------------------------
def _hitl_of(ns, reject_rest: bool = False):
    """``--hitl``, ``--input KEY=JSON`` and ``--override-guardrails`` as the launcher takes them."""
    from motif_ai.runtime.launcher import Hitl
    inputs: Dict[str, Any] = {}
    for item in ns.input:
        key, sep, text = item.partition("=")
        if not sep or not key:
            raise CliError(f"--input needs KEY=JSON (got {item!r})")
        if text.startswith("@"):
            try:
                with open(text[1:], encoding="utf-8") as handle:
                    text = handle.read()
            except OSError as exc:
                raise CliError(f"--input {key}: cannot read {text[1:]}: {exc}") from None
        try:
            inputs[key] = json.loads(text)
        except ValueError as exc:
            raise CliError(f"--input {key}: not JSON ({exc}); strings need quotes") from None
    return Hitl(mode=ns.hitl, inputs=inputs, reject_rest=reject_rest,
                override_guardrails=ns.override_guardrails,
                approve=tuple(getattr(ns, "approve", ())),
                pause_before=tuple(getattr(ns, "pause_before", ())),
                pause_after=tuple(getattr(ns, "pause_after", ())),
                pause_on=tuple(getattr(ns, "pause_on", ())),
                events=getattr(ns, "events", None))


def _run(ns, app_args: List[str]) -> int:
    from motif_ai.runtime.launcher import LaunchError, run_application
    overrides = {}
    if ns.parallelism:
        overrides["runtime.parallelism"] = ns.parallelism
    if ns.capture:
        overrides["observability.capture"] = ns.capture
    if ns.tag:
        overrides["observability.tags"] = list(ns.tag)
    try:
        return run_application(ns.path, app_args, config_file=ns.config, overrides=overrides,
                               print_level=ns.print_level, hitl=_hitl_of(ns))
    except LaunchError as exc:
        raise CliError(str(exc), exc.code) from None


# -- replay ------------------------------------------------------------------------------------
def _replay(ns, app_args: List[str]) -> int:
    from motif_ai.runtime.launcher import LaunchError, replay_application
    from motif_ai.runtime.replay import LivePlan, ReplayUnavailable, parse_sets, report_text
    try:
        def names(values):
            return [n.strip() for v in values for n in v.split(",") if n.strip()]
        plan = LivePlan(selector=ns.from_op, on_divergence=ns.live, sets=parse_sets(ns.sets),
                        branch=ns.branch, reuse=names(ns.reuse), rerun=names(ns.rerun),
                        allow_effects=names(ns.allow_effects), downstream=ns.downstream)
    except ReplayUnavailable as exc:
        raise CliError(str(exc), 4) from None
    if ns.sets and not ns.from_op:
        raise CliError("--set needs --from: it changes the op the live part starts at")
    if ns.downstream and not ns.from_op:
        raise CliError("--downstream needs --from: it says which op the others depend on")
    if (ns.reuse or ns.rerun or ns.allow_effects) and not (ns.from_op or ns.live):
        raise CliError("--reuse, --rerun and --allow-effects say what the live part may do: "
                       "they need --from or --live")
    try:
        result = replay_application(ns.run, app_args or None, config_file=ns.config,
                                    force=ns.force, allow_network=ns.allow_network,
                                    keep_fork=ns.keep_fork, plan=plan, print_level=ns.print_level)
    except LaunchError as exc:
        if ns.json:
            _emit({"replayed": False, "error": str(exc)})
        raise CliError(str(exc), exc.code) from None
    if ns.json:
        _emit({"replayed": result.status in ("replayed", "live"), "run_id": result.run_id,
               "source_run_id": result.source_run_id, "status": result.status,
               "exit_code": result.code, "application_exit": result.app_exit,
               "ops_answered": result.answered, "branch_id": result.branch_id,
               "live_from": result.live_info, "report": result.report,
               "downstream": result.downstream, "blocked_network": result.blocked, "forks": result.fork_paths})
    elif result.status == "diverged" and result.report:
        print(report_text(result.report), file=sys.stderr)
        print(f"kept as branch {result.branch_id} (run {result.run_id}) of run "
              f"{result.source_run_id}", file=sys.stderr)
    elif result.status == "live":
        if result.report:
            print(report_text(result.report), file=sys.stderr)
        print(f"live replay of run {result.source_run_id}: {result.answered} op(s) answered from "
              f"the record, the rest live; recorded as branch {result.branch_id} (run "
              f"{result.run_id})", file=sys.stderr)
        if result.downstream:
            d = result.downstream
            print(f"downstream of the changed op: {len(d['live'])} op(s) ran live; "
                  f"{len(d['found_by_input'])} found by a changed input, {len(d['skipped'])} recorded "
                  "op(s) never issued", file=sys.stderr)
            for late in d["found_by_input"]:
                print(f"  live by input: {late['workflow_id']}:{late['node']}: {late['why']}",
                      file=sys.stderr)
    else:
        print(f"replayed run {result.source_run_id} as {result.run_id}: {result.answered} op(s) "
              "answered from the record, none called", file=sys.stderr)
    return result.code


# -- resume ------------------------------------------------------------------------------------
def _resume(ns, app_args: List[str]) -> int:
    from motif_ai.runtime.launcher import LaunchError, resume_application
    from motif_ai.runtime.replay import report_text
    retry = [n.strip() for v in ns.retry_effects for n in v.split(",") if n.strip()]
    try:
        result = resume_application(ns.run, app_args or None, config_file=ns.config,
                                    force=ns.force, from_divergence=ns.from_divergence,
                                    retry_effects=retry, parallelism=ns.parallelism,
                                    print_level=ns.print_level,
                                    hitl=_hitl_of(ns, ns.reject_rest))
    except LaunchError as exc:
        if ns.json:
            _emit({"resumed": False, "error": str(exc)})
        raise CliError(str(exc), exc.code) from None
    if ns.json:
        _emit({"resumed": result.status == "resumed", "run_id": result.run_id,
               "source_run_id": result.source_run_id, "status": result.status,
               "exit_code": result.code, "application_exit": result.app_exit,
               "ops_answered": result.answered, "live_from": result.live_info,
               "report": result.report})
    elif result.status == "diverged":
        if result.report:
            print(report_text(result.report), file=sys.stderr)
        print(f"the resume stopped; run {result.run_id} holds everything done so far and can be "
              "resumed", file=sys.stderr)
    else:
        print(f"resumed run {result.source_run_id} as {result.run_id}: {result.answered} call(s) "
              "answered from the journal, the rest run", file=sys.stderr)
    return result.code


# -- interrupts --------------------------------------------------------------------------------
def _interrupts(ns) -> int:
    from motif_ai.runtime.runjournal import read_journal, unanswered
    from motif_ai.runtime.runstore import AmbiguousRun, RunNotFound, find_run
    try:
        store, run = find_run(ns.run)
    except (RunNotFound, AmbiguousRun) as exc:
        raise CliError(str(exc)) from None
    try:
        path = store.journal_path(run["run_id"])
        from motif_ai.runtime import answers as _answers
        try:
            waiting = unanswered(read_journal(path))
            left = set(_answers.waiting(store.answers_path(run["run_id"]), waiting))
        except FileNotFoundError:
            note = json.loads(run.get("config_json") or "{}").get("resumed_by")
            raise CliError(f"run {run['run_id']} has no journal: " + (
                f"it was resumed as {note}" if note else f"it is {run['status']}")) from None
    finally:
        store.close()
    if ns.json:
        _emit({"run_id": run["run_id"], "status": run["status"],
               "interrupts": [{"key": k, "payload": v, "answer_left": k in left} for k, v in waiting.items()]})
        return 0
    if not waiting:
        print(f"run {run['run_id']} ({run['status']}) is not waiting for anything")
        return 0
    print(f"run {run['run_id']} ({run['status']}) is waiting for {len(waiting)} answer(s):")
    for key, payload in waiting.items():
        print(f"  {key}: {json.dumps(payload, default=str)}" + ("   [answer left, not yet used]" if key in left else ""))
    print(f"answer with: {PROG} answer {run['run_id'][:12]} KEY --json VALUE   (or: {PROG} resume {run['run_id'][:12]} "
          + " ".join(f"--input {k}=JSON" for k in waiting) + ")")
    return 0


# -- resources ---------------------------------------------------------------------------------
def _resources(ns) -> int:
    from motif_ai.runtime.config import ConfigError, load_config
    from motif_ai.runtime.resources import discover
    try:
        config, _ = load_config(os.getcwd(), config_file=ns.config)
    except ConfigError as exc:
        raise CliError(str(exc)) from None
    from motif_ai.runtime import resources as res
    try:
        contract = res.parse_contract(os.environ.get(res.CONTRACT_ENV))
    except ValueError as exc:
        raise CliError(str(exc)) from None
    data = res.apply_contract(discover(), contract).to_dict(config.cpu_reserve)
    if contract:
        data["contract"] = contract
    if ns.json:
        _emit(data)
        return 0
    order = ["platform", "cpu_count", "cpus_allowed", "cpu_quota", "cpu_eff", "cpu_reserve",
             "cpu_permits", "memory_bytes", "memory_source", "pressure"]
    for key in order:
        value = data[key]
        if key == "memory_bytes" and value is not None:
            value = f"{value} ({value / 2**30:.1f} GiB)"
        reason = data["unknown"].get(key)
        cap = data.get("capped", {}).get(key if key != "cpu_eff" else "cpu")
        print(f"{key:15} {value if value is not None else 'unknown'}"
              + (f"   ({reason})" if value is None and reason else "")
              + (f"   (capped by the Agent OS contract, was {cap['from']})" if cap else ""))
    if data.get("contract"):
        print(f"{'contract':15} {json.dumps(data['contract'])}")
    return 0


# -- explain -----------------------------------------------------------------------------------
def _explain(ns) -> int:
    from dataclasses import asdict
    from motif_ai.runtime.analysis import analyse_file, python_files
    if not os.path.exists(ns.path):
        raise CliError(f"{ns.path}: no such file or folder")
    reports = [analyse_file(p) for p in python_files(ns.path)]
    totals = {k: sum(r.totals()[k] for r in reports)
              for k in ("functions", "refused", "opted_out", "sites", "deferred", "overlapped")}
    totals["files"] = len(reports)
    totals["unreadable"] = sum(1 for r in reports if r.error)
    if ns.json:
        _emit({"totals": totals, "files": [
            {"path": r.path, "error": r.error or None, "totals": r.totals(),
             "module_sites": [s.to_dict() for s in r.module_sites],
             "functions": [{"name": f.qualname, "line": f.line, "status": f.status,
                            "reason": f.reason or None, "sites": [s.to_dict() for s in f.sites],
                            "barriers": [asdict(b) for b in f.barriers],
                            "loops": [l.to_dict() for l in f.loops]} for f in r.functions]}
            for r in reports]})
        return 0
    for r in reports:
        shown = [f for f in r.functions if f.sites or f.loops]
        if r.error:
            print(f"{r.path}\n  cannot be analysed: {r.error}")
        elif shown or r.module_sites:
            print(r.path)
        for site in r.module_sites:
            print(f"  line {site.line:<5} {site.method:<6} not started early: {site.reason}")
        for f in shown:
            print(f"  {f.qualname} (line {f.line}): {f.status}"
                  + (f", {f.reason}" if f.reason else "")
                  + f"; {len(f.sites)} managed call(s), {f.deferred} started early")
            for s in f.sites:
                if s.deferred:
                    note = f"result needed at line {s.waited_at} ({s.wait_reason})"
                    note += "; overlaps another call" if s.overlapped else "; nothing to overlap with"
                    if s.data_from:
                        note += f"; given the result of {', '.join(s.data_from)}"
                    print(f"    line {s.line:<5} {s.method:<6} -> {s.target}: started early; {note}")
                else:
                    print(f"    line {s.line:<5} {s.method:<6} runs where it is: {s.reason}")
            for b in f.barriers:
                if b.waits_for:
                    print(f"    line {b.line:<5} barrier ({b.kind}): waits for "
                          f"{', '.join(b.waits_for)}; {b.reason}")
            for lp in f.loops:
                if lp.eligible:
                    print(f"    line {lp.line:<5} loop over {lp.iterable}: iterations can overlap; "
                          f"{len(lp.sites)} managed call(s), {len(lp.reductions)} reduction(s) "
                          "committed in order")
                    for note in lp.assumptions:
                        print(f"      assumed: {note}")
                else:
                    print(f"    line {lp.line:<5} loop over {lp.iterable}: runs one iteration at a "
                          f"time: {lp.reason}")
    print(f"\n{totals['files']} file(s), {totals['functions']} function(s) "
          f"({totals['refused']} refused, {totals['opted_out']} opted out), "
          f"{totals['sites']} managed call(s): {totals['deferred']} could start early, "
          f"{totals['overlapped']} of them overlapping another call"
          + (f"; {totals['unreadable']} file(s) could not be read" if totals['unreadable'] else ""))
    return 0


# -- runs --------------------------------------------------------------------------------------
def _runs_list(ns) -> int:
    from motif_ai.runtime.runstore import open_all
    if ns.limit < 1:
        raise CliError("--limit must be at least 1")
    from motif_ai.runtime.config import parse_tags
    try:
        wanted = parse_tags(ns.tag)
    except ValueError as exc:
        raise CliError(f"--tag: {exc}") from None
    rows: List[Dict[str, Any]] = []
    for store in open_all(ns.app):
        try:
            if ns.session:
                from motif_ai.runtime.sessions import runs_of_session
                keep = set(runs_of_session(store, ns.session))
                rows.extend(r for r in store.list_runs() if r["run_id"] in keep)
            else:
                rows.extend(store.list_runs())
        finally:
            store.close()
    if wanted:
        rows = [r for r in rows if _has_tags(r, wanted)]
    if ns.kind:
        rows = [r for r in rows if (r.get("kind") or "run") == ns.kind]
    if ns.commit:
        from motif_ai.runtime import coderef
        rows = [r for r in rows if coderef.matches(coderef.parse(r.get("code_ref")), ns.commit)]
    rows.sort(key=lambda r: r["started"], reverse=True)
    rows = rows[:ns.limit]
    if ns.json:
        _emit({"runs": [_public(r) for r in rows]})
        return 0
    if not rows:
        print("no runs recorded")
        return 0
    from motif_ai.runtime import coderef
    print(f"{'RUN':36}  {'STATUS':11}  {'EXIT':>4}  {'STARTED':19}  {'CODE':9}  APPLICATION")
    for r in rows:
        code = "-" if r["exit_code"] is None else r["exit_code"]
        print(f"{r['run_id']:36}  {r['status']:11}  {code!s:>4}  "
              f"{_fmt_time(r['started'])}  {coderef.short(coderef.parse(r.get('code_ref'))):9}  {r['application_id']}")
    return 0


def _has_tags(row: Dict[str, Any], wanted: Dict[str, str]) -> bool:
    """Whether a run (its recorded configuration) carries every wanted ``key=value`` tag."""
    try:
        have = json.loads(row.get("config_json") or "{}").get("observability", {}).get("tags") or []
    except (ValueError, AttributeError):
        return False
    have_pairs = dict(str(t).partition("=")[::2] for t in have)
    return all(have_pairs.get(k) == v for k, v in wanted.items())


def _public(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    for key, public in (("argv_redacted", "argv"), ("config_json", "config"),
                        ("host_json", "host"), ("error_json", "error")):
        try:
            out[public] = json.loads(out.pop(key) or "null")
        except ValueError:
            out[public] = None
    out["code"] = _coderef().parse(out.pop("code_ref", None))
    return out


def _coderef():
    from motif_ai.runtime import coderef
    return coderef


def _inspect(ns) -> int:
    """Print what the run store holds of one op or turn.  Reads the store only (FR-REP-01)."""
    from motif_ai.runtime import inspection
    from motif_ai.runtime.runstore import AmbiguousRun, RunNotFound, find_run
    try:
        store, row = find_run(ns.run)
    except (RunNotFound, AmbiguousRun) as exc:
        raise CliError(str(exc)) from None
    try:
        run_id = row["run_id"]
        try:
            if ns.op is not None:
                ops = inspection.find_by_op(store, run_id, ns.op)
                if len(ops) > 1:
                    raise CliError(f"op id prefix {ns.op!r} matches {len(ops)} ops; use more "
                                   "characters: " + ", ".join(o["op_id"] for o in ops[:5]))
            else:
                ops = inspection.find_by_turn(store, run_id, ns.turn)
        except inspection.InspectError as exc:
            raise CliError(str(exc)) from None
        if not ops:
            hint = "" if ns.op is not None else inspection.available_turns(store, run_id, ns.turn)
            raise CliError(f"nothing recorded in run {run_id} for "
                           + (f"op {ns.op}" if ns.op is not None else f"turn {ns.turn}") + hint)
        views = [inspection.build(store, run_id, op) for op in ops]
    finally:
        store.close()
    if ns.json:
        _emit({"run_id": run_id, "ops": views})
        return 0
    cut = 0
    if len(views) > 1:
        print(f"{len(views)} turns fit {ns.turn!r}; showing all.  Name the workflow or "
              "conversation to narrow it.\n")
    for number, view in enumerate(views):
        text, cut_here = inspection.render(view, ns.full)
        cut += cut_here
        print(("\n" + "=" * 72 + "\n\n" if number else "") + text, end="")
    if cut:
        print(f"{PROG}: warning: {cut} value{'s' if cut != 1 else ''} longer than "
              f"{inspection.CUT_AT} characters {'was' if cut == 1 else 'were'} cut. "
              "Use --full to print them whole (--json always does).", file=sys.stderr)
    return 0


def _runs_show(ns) -> int:
    from motif_ai.runtime.runstore import AmbiguousRun, RunNotFound, find_run
    try:
        store, row = find_run(ns.run)
    except (RunNotFound, AmbiguousRun) as exc:
        raise CliError(str(exc)) from None
    coderef = _coderef()
    try:
        if ns.code_diff:
            if not row.get("code_snapshot"):
                ref = coderef.parse(row.get("code_ref")) or {}
                why = {"too_large": "the diff was too large to keep", "none": "only untracked files differed"}.get(
                    ref.get("snapshot"), "no snapshot was kept (set runtime.code_snapshot = diff before the run)"
                    if ref.get("dirty") else "the tree was clean: the commit is the code")
                raise CliError(f"run {row['run_id']}: {why}")
            sys.stdout.write(store.read_blob(row["code_snapshot"]))
            return 0
        nodes = store.ops_summary(row["run_id"], ns.workflow, ns.agent, ns.node)
        every = {r["run_id"]: r for r in store.list_runs()} if ns.history else {}
        history = coderef.history(every, row) if ns.history else None
        later = coderef.descendants(every.values(), row["run_id"]) if ns.history else None
    finally:
        store.close()
    run = _public(row)
    if ns.json:
        _emit({"run": run, "nodes": nodes, **({"history": history, "descendants": later}
                                              if history is not None else {})})
        return 0
    print(f"run          {run['run_id']}")
    print(f"application  {run['application_id']}")
    print(f"status       {run['status']}   exit {run['exit_code'] if run['exit_code'] is not None else '-'}")
    print(f"started      {_fmt_time(run['started'])}")
    print(f"ended        {_fmt_time(run['ended'])}")
    print(f"argv         {' '.join(run['argv'] or [])}")
    print(f"code         {coderef.label(run['code'])}" + ("  (diff kept: --code-diff)" if row.get("code_snapshot") else ""))
    if history is not None:
        print("history      " + ("-" if len(history) < 2 else ""))
        for h in history:
            print(f"  {h['run_id']}  {h['kind']:4} {h['status']:10} {_fmt_time(h['started'])}  {h['code']}"
                  + ("   (code changed from the run below)" if h.get("changed") else ""))
        if later:
            print("made from it " + f"({len(later)})")
            for d in later:
                print(f"  {'  ' * (d['depth'] - 1)}{d['run_id']}  {d['kind']:4} {d['status']:10} "
                      f"{_fmt_time(d['started'])}  {d['code']}" + ("   (code changed from its source)" if d["changed"] else ""))
    if run.get("error"):
        print(f"error        {run['error']['type']}: {run['error']['message']}")
        print("\n" + run["error"]["traceback"].rstrip())
    if run["dropped"]:
        print(f"dropped      {run['dropped']} records")
    if nodes:
        print(f"\n{'WORKFLOW':20} {'AGENT':16} {'NODE':16} {'OPS':>5} {'ERR':>4} {'LATENCY_S':>10}")
        for n in nodes:
            print(f"{n['workflow_id'] or '-':20} {n['agent_id'] or '-':16} "
                  f"{n['node_id'] or '-':16} {n['ops']:>5} {n['errors']:>4} {n['latency_s']:>10.3f}")
    else:
        print("\nno ops recorded")
    return 0


def _runs_prune(ns) -> int:
    from motif_ai.runtime.config import ConfigError, load_config
    from motif_ai.runtime.runstore import open_all
    try:
        configured = load_config(os.getcwd())[0].runs_keep     # includes the Agent OS contract
        from motif_ai.runtime.config import agentos_runs_keep
        contract = agentos_runs_keep()
    except ConfigError as exc:
        raise CliError(str(exc)) from None
    # With the Agent OS contract, an operator may keep fewer runs but never more.
    keep = configured if ns.keep is None else (min(ns.keep, contract) if contract else ns.keep)
    if keep < 1:
        raise CliError("--keep must be at least 1")
    removed = 0
    for store in open_all(ns.app):
        try:
            removed += store.prune(keep)
        finally:
            store.close()
    print(f"removed {removed} run(s)")
    return 0


# -- read-only views (M6-1) ---------------------------------------------------------------------
def _open(prefix: str):
    from motif_ai.runtime.runstore import AmbiguousRun, RunNotFound, find_run
    try:
        return find_run(prefix)
    except (RunNotFound, AmbiguousRun) as exc:
        raise CliError(str(exc)) from None


def _write_lines(lines) -> None:
    """Print lines as they come; a reader that goes away (``| head``) ends the command quietly."""
    try:
        for line in lines:
            sys.stdout.write(line if line.endswith("\n") else line + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except OSError:
            pass


def _trace(ns) -> int:
    from motif_ai.runtime import views
    store, row = _open(ns.run)
    try:
        render = {"text": views.trace_text, "chrome": views.trace_chrome,
                  "otlp": views.trace_otlp}[ns.format]
        if ns.format == "otlp":
            content = ns.content or _configured().otlp_content
            _write_lines(render(store, row, ns.workflow, ns.agent, ns.node, ns.session, content))
        else:
            if ns.content:
                raise CliError("--content applies to --format otlp")
            _write_lines(render(store, row, ns.workflow, ns.agent, ns.node, ns.session))
    finally:
        store.close()
    return 0


def _answer(ns) -> int:
    from motif_ai.runtime import answers
    if ns.approve:
        value: Any = {"action": "approve"}
    elif ns.reject is not None:
        value = {"action": "reject", "reason": ns.reject}
    else:
        text = ns.edit if ns.edit is not None else ns.value
        if text.startswith("@"):
            try:
                with open(text[1:], encoding="utf-8") as handle:
                    text = handle.read(answers.MAX_ANSWER_BYTES + 1)
            except OSError as exc:
                raise CliError(f"cannot read {text[1:]}: {exc}") from None
        try:
            value = json.loads(text)
        except ValueError as exc:
            raise CliError(f"not JSON ({exc}); strings need quotes") from None
        if ns.edit is not None:
            value = {"action": "edit", "value": value}
    store, row = _open(ns.run)
    try:
        answers.answer(store, row["run_id"], ns.key, value, "cli")
    except answers.AnswerError as exc:
        raise CliError(str(exc), 2) from None
    finally:
        store.close()
    print(f"answer to {ns.key} left for run {row['run_id']}"
          + ("" if row["status"] in ("inprogress", "running", "starting", "draining")
             else f"; continue it with: {PROG} resume {row['run_id'][:12]}"))
    return 0


def _ui(ns) -> int:
    from motif_ai.cli.ui import server
    if not 0 <= ns.port <= 65535:
        raise CliError("--port must be 0-65535")
    try:
        return server.serve(ns.port, ready_file=ns.ready_file, allow_answers=ns.allow_answers)
    except OSError as exc:
        raise CliError(f"cannot listen on 127.0.0.1:{ns.port}: {exc}", 5) from None


def _eval(ns) -> int:
    from motif_ai.runtime import eval as ev
    if ns.target == "capture":
        return _eval_capture(ns)
    if ns.target == "show":
        return _eval_show(ns)
    if ns.target == "diff":
        return _eval_diff(ns)
    if ns.rest:
        raise CliError(f"unexpected argument(s) {ns.rest}: eval takes one suite (or capture RUN, show RUN, diff A B)")
    if ns.max_cost is not None and (ns.max_cost <= 0 or ns.mode != "live"):
        raise CliError("--max-cost needs --mode live and a positive amount")
    from motif_ai.runtime.identity import uuid7
    from motif_ai.runtime.redact import build_redactor
    try:
        suite = ev.load_suite(ns.target)
        config = _configured()
        redactor = build_redactor(config.redact_patterns)
        model = ns.judge or suite.judge
        judge = ev.llm_judge(model, config.prices) if (model and ns.mode == "live") else None
        eval_id = uuid7()
        runner = ev.Runner(suite, ns.mode, prices=config.prices, judge=judge, redact=redactor.redact_text,
                           max_cost=ns.max_cost, eval_id=eval_id, jobs=ns.jobs)
        started = time.time()
        results = runner.run(ns.case)
    except ev.EvalError as exc:
        raise CliError(str(exc)) from None
    app = ev.store_report(suite, ns.mode, results, eval_id, started)
    if ns.junit:
        try:
            with open(ns.junit, "w", encoding="utf-8") as handle:
                handle.write(ev.junit_xml(os.path.basename(ns.target.rstrip("/")) or "eval", results))
        except OSError as exc:
            raise CliError(f"cannot write {ns.junit}: {exc}", 5) from None
    if ns.json:
        _emit({"eval_run_id": eval_id if app else None, "mode": ns.mode, "summary": ev.summarize(results),
               "cases": [r.to_dict() for r in results]})
    else:
        print(ev.report_text(results))
        if app:
            print(f"stored as eval run {eval_id}  ({PROG} eval show {eval_id[:12]})")
        else:
            print("not stored: no case reached a run")
    if runner.unpriced_spend and ns.max_cost is not None:
        print(f"{PROG}: warning: no price for {', '.join(runner.unpriced_spend)}: --max-cost could not count them",
              file=sys.stderr)
    return ev.exit_code_of(results)


def _eval_capture(ns) -> int:
    from motif_ai.runtime import eval as ev
    if len(ns.rest) != 1:
        raise CliError("eval capture takes one RUN")
    store, row = _open(ns.rest[0])
    try:
        try:
            text = ev.capture(store, row, ns.op, _configured().prices)
        except ev.EvalError as exc:
            raise CliError(str(exc)) from None
    finally:
        store.close()
    if not ns.out:
        sys.stdout.write(text)
        return 0
    try:
        with open(ns.out, "x", encoding="utf-8") as handle:             # never overwrites
            handle.write(text)
    except FileExistsError:
        raise CliError(f"{ns.out} exists; capture does not overwrite (choose another --out)") from None
    except OSError as exc:
        raise CliError(f"cannot write {ns.out}: {exc}", 5) from None
    print(f"wrote {ns.out}: fill in the output expectation, then {PROG} eval {ns.out}")
    return 0


def _eval_diff(ns) -> int:
    from motif_ai.runtime import eval as ev
    if len(ns.rest) != 2:
        raise CliError("eval diff takes two eval runs: eval diff BEFORE AFTER")
    sides = []
    for ref in ns.rest:
        store, row = _open(ref)
        try:
            if row.get("kind") != "eval":
                raise CliError(f"run {row['run_id']} is not an eval run")
            sides.append((row, store.eval_cases_of(row["run_id"])))
        finally:
            store.close()
    (first, before), (second, after) = sides
    diff = ev.diff_evals(before, after)
    modes = sorted(({c.get("mode") for c in before} | {c.get("mode") for c in after}) - {None})
    diff.update(before=first["run_id"], after=second["run_id"], modes=modes)
    if ns.json:
        _emit(diff)
        return 1 if diff["regressions"] else 0
    print(f"eval {first['run_id'][:12]} -> {second['run_id'][:12]}"
          + (f"  (modes differ: {', '.join(modes)})" if len(modes) > 1 else ""))
    for label, names in (("REGRESSED", diff["regressions"]), ("FIXED", diff["fixes"]),
                         ("ADDED", [n for n in diff["added"] if n not in diff["regressions"]]),
                         ("REMOVED", diff["removed"])):
        for name in names:
            case = next(c for c in diff["cases"] if c["name"] == name)
            was = (case["before"] or {}).get("status", "-")
            now = (case["after"] or {}).get("status", "-")
            print(f"{label:9} {name}  {was} -> {now}")
    for case in diff["cases"]:
        for key, unit in (("cost_usd", "$"), ("duration_s", "s")):
            change = case.get(f"{key}_change")
            if change:
                print(f"          {case['name']}: {key} {'+' if change > 0 else ''}{change:g}{'' if unit == '$' else unit}")
    print(f"{len(diff['regressions'])} regressed, {len(diff['fixes'])} fixed, {len(diff['added'])} added, "
          f"{len(diff['removed'])} removed, {diff['unchanged']} unchanged")
    return 1 if diff["regressions"] else 0


def _eval_show(ns) -> int:
    if len(ns.rest) != 1:
        raise CliError("eval show takes one RUN")
    store, row = _open(ns.rest[0])
    try:
        if row.get("kind") != "eval":
            raise CliError(f"run {row['run_id']} is not an eval run")
        cases = store.eval_cases_of(row["run_id"])
    finally:
        store.close()
    for c in cases:
        try:
            c["details"] = json.loads(c.pop("details_json") or "{}")
        except ValueError:
            c["details"] = {}
    if ns.json:
        _emit({"eval_run_id": row["run_id"], "status": row["status"], "cases": cases})
        return 0
    print(f"eval run {row['run_id']}  {row['status']}  {_fmt_time(row['started'])}")
    for c in cases:
        print(f"{c['status'].upper():7} {c['name']}  ({c['duration_s'] or 0:.2f}s)"
              + (f"  run {c['case_run_id']}" if c["case_run_id"] else ""))
        for check in c["details"].get("checks", []):
            if not check["ok"]:
                print(f"          - {check['name']}: {check['message']}")
    return 0


def _configured():
    """The configuration of the working directory's project (defaults when there is none)."""
    from motif_ai.runtime.config import ConfigError, load_config
    try:
        return load_config(os.getcwd())[0]
    except ConfigError as exc:
        raise CliError(str(exc)) from None


def _stats(ns) -> int:
    import csv
    from motif_ai.runtime import stats
    from motif_ai.runtime.runstore import open_all
    try:
        since = stats.parse_since(ns.since)
    except stats.StatsError as exc:
        raise CliError(str(exc)) from None
    prices = _configured().prices
    groups: List[Dict[str, Any]] = []
    for store in open_all(ns.app):
        try:
            groups.extend(stats.collect(store, ns.by, since, ns.agent, prices))
        finally:
            store.close()
    rows = stats.merge(groups)
    cols = ("key", "turns", "runs", "requests", "prompt_tokens", "completion_tokens", "cost_usd", "unpriced",
            "estimated", "failed", "latency_s", "feedback_avg", "feedback_n")
    if ns.json:
        _emit({"by": ns.by, "groups": rows})
        return 0
    if ns.csv:
        writer = csv.writer(sys.stdout)
        writer.writerow((ns.by,) + cols[1:])
        for r in rows:
            writer.writerow([r[c] if r[c] is not None else "" for c in cols])
        return 0
    if not rows:
        print("no turns recorded" + (" in that time" if since else ""))
        return 0
    print(f"{ns.by.upper():24}  {'TURNS':>5}  {'REQS':>5}  {'IN TOK':>9}  {'OUT TOK':>9}  {'COST USD':>10}  "
          f"{'FAILED':>6}  {'FEEDBACK':>8}")
    for r in rows:
        cost = "n/a" if r["cost_usd"] is None else f"{r['cost_usd']:.4f}"
        note = ("+" if r["unpriced"] else "") + ("~" if r["estimated"] else "")
        mark = "-" if r["feedback_avg"] is None else f"{r['feedback_avg']:g}"
        print(f"{str(r['key'])[:24]:24}  {r['turns']:>5}  {r['requests']:>5}  {r['prompt_tokens']:>9}  "
              f"{r['completion_tokens']:>9}  {cost + note:>10}  {r['failed']:>6}  {mark:>8}")
    if any(r["unpriced"] for r in rows):
        print("+ some requests have no price (give one in [prices] or LLM(price=)); their cost is left out")
    if any(r["estimated"] for r in rows):
        print("~ some requests were priced now from [prices], not when they were recorded")
    return 0


def _prompts(ns) -> int:
    from motif_ai.runtime import stats
    from motif_ai.runtime.runstore import open_all
    rows: List[Dict[str, Any]] = []
    for store in open_all(ns.app):
        try:
            rows.extend(stats.prompts(store, ns.agent))
        finally:
            store.close()
    rows.sort(key=lambda r: r["last"], reverse=True)
    if ns.json:
        _emit({"prompts": rows})
        return 0
    if not rows:
        print("no prompts recorded")
        return 0
    print(f"{'AGENT':20}  {'HASH':12}  {'TURNS':>5}  {'RUNS':>4}  {'COST USD':>10}  {'FEEDBACK':>8}  LAST USED")
    for r in rows:
        cost = "n/a" if r["cost_usd"] is None else f"{r['cost_usd']:.4f}"
        mark = "-" if r["feedback_avg"] is None else f"{r['feedback_avg']:g}"
        print(f"{(r['workflow'] or '-') + ':' + (r['agent'] or '-'):20.20}  {r['hash'][:12]}  {r['turns']:>5}  "
              f"{r['runs']:>4}  {cost:>10}  {mark:>8}  {_fmt_time(r['last'])}")
    return 0


def _feedback(ns) -> int:
    from motif_ai.events import check_feedback
    from motif_ai.runtime import inspection
    try:
        score = check_feedback(ns.key, ns.score, ns.comment)
    except ValueError as exc:
        raise CliError(str(exc)) from None
    store, row = _open(ns.run)
    try:
        try:
            ops = inspection.find_by_op(store, row["run_id"], ns.op)
        except inspection.InspectError as exc:
            raise CliError(str(exc)) from None
        if len(ops) != 1:
            raise CliError(f"op {ns.op!r} matches {len(ops)} ops of run {row['run_id']}; "
                           "give one op id or a longer prefix")
        fid = store.add_feedback(row["run_id"], ops[0]["op_id"], ns.key, score, ns.comment)
        if not store.available:
            raise CliError("the run store could not be written; the feedback was not saved", 5)
    finally:
        store.close()
    payload = {"run_id": row["run_id"], "op_id": ops[0]["op_id"], "feedback": fid, "key": ns.key,
               "score": score, "comment": ns.comment}
    if ns.json:
        _emit(payload)
    else:
        print(f"saved {ns.key}" + (f" {score:g}" if score is not None else "") + f" on op {ops[0]['op_id']} of run {row['run_id']}")
    return 0


def _profile(ns, app_args: List[str]) -> int:
    """Run an application with cProfile and report where its time went, or report a recorded run."""
    import uuid
    from motif_ai.runtime import profiling
    from motif_ai.runtime.runstore import AmbiguousRun, RunNotFound, find_run, open_all
    if ns.top < 1:
        raise CliError("--top must be at least 1")
    if ns.diff:
        return _profile_diff(ns, app_args)
    if bool(ns.path) == bool(ns.run):
        raise CliError("give an application PATH to run, or --run RUN to read a recorded run, or --diff A B")
    if ns.run and (app_args or ns.no_cprofile or ns.pstats or ns.parallelism or ns.config):
        raise CliError("--run reads a record: arguments, --no-cprofile, --pstats, --config and --parallelism "
                       "belong to running a PATH")
    hot = None
    if ns.path:
        from motif_ai.runtime.launcher import LaunchError, run_application
        mark = uuid.uuid4().hex
        overrides = {"observability.tags": [f"motif.profile={mark}"]}
        if ns.parallelism:
            overrides["runtime.parallelism"] = ns.parallelism
        spot = None if ns.no_cprofile else profiling.Hotspots(os.path.dirname(os.path.abspath(ns.path)))
        try:
            if spot is not None:
                with spot:
                    code = run_application(ns.path, app_args, config_file=ns.config, overrides=overrides,
                                           print_level=ns.print_level)
            else:
                code = run_application(ns.path, app_args, config_file=ns.config, overrides=overrides,
                                       print_level=ns.print_level)
        except LaunchError as exc:
            raise CliError(str(exc), exc.code) from None
        run_id = None
        for store in open_all():
            try:
                found = [r for r in store.list_runs(50) if _has_tags(r, {"motif.profile": mark})]
            finally:
                store.close()
            if found:
                run_id = found[0]["run_id"]
                break
        if run_id is None:
            raise CliError(f"the application ended with status {code} and left no record to report (is the "
                           "run store unavailable?)", 1)
        if spot is not None:
            hot = spot.summary(ns.top)
            if ns.pstats:
                spot.dump(ns.pstats)
    else:
        code = 0
        run_id = ns.run
    try:
        store, row = find_run(run_id)
    except (RunNotFound, AmbiguousRun) as exc:
        raise CliError(str(exc)) from None
    try:
        report = profiling.breakdown(store, row["run_id"], ns.top)
    finally:
        store.close()
    if ns.json:
        _emit({"profile": report, "hotspots": hot, "application_exit": code if ns.path else None})
    else:
        print()
        _write_lines(profiling.render(report, hot))
    return code if ns.path else 0


def _profile_diff(ns, app_args: List[str]) -> int:
    """Compare the records of two runs (no code is run)."""
    from motif_ai.runtime import profiling
    from motif_ai.runtime.runstore import AmbiguousRun, RunNotFound, find_run
    if ns.path or ns.run or app_args or ns.no_cprofile or ns.pstats or ns.parallelism or ns.config:
        raise CliError("--diff A B reads two records: no PATH, --run, arguments or run options with it")
    reports = []
    for ref in ns.diff:
        try:
            store, row = find_run(ref)
        except (RunNotFound, AmbiguousRun) as exc:
            raise CliError(str(exc)) from None
        try:
            if row.get("kind") == "eval":
                raise CliError(f"run {row['run_id']} is an eval run, not an application run")
            reports.append(profiling.breakdown(store, row["run_id"], ns.top))
        finally:
            store.close()
    diff = profiling.diff_breakdowns(*reports)
    if ns.json:
        _emit({"profile_diff": diff})
    else:
        _write_lines(profiling.render_diff(diff))
    return 0


def _versions(ns) -> int:
    """Runs grouped by the code they ran (git commit and uncommitted changes), newest first."""
    from motif_ai.runtime import coderef
    from motif_ai.runtime.runstore import open_all
    if ns.limit < 1:
        raise CliError("--limit must be at least 1")
    rows: List[Dict[str, Any]] = []
    deployed: Dict[str, int] = {}
    for store in open_all(ns.app):
        try:
            rows.extend(store.list_runs(ns.runs))
            for d in store.deployments(1000):
                deployed[d["commit_id"]] = deployed.get(d["commit_id"], 0) + 1
        finally:
            store.close()
    rows.sort(key=lambda r: r["started"], reverse=True)
    groups = coderef.versions(rows[:ns.runs], cost_of=_run_cost if ns.cost else None)[:ns.limit]
    for g in groups:
        g["deployments"] = deployed.get(g["commit"], 0) if g.get("commit") else 0
    if ns.json:
        _emit({"versions": groups})
        return 0
    if not groups:
        print("no runs recorded")
        return 0
    shown = any(g["deployments"] for g in groups)
    print(f"{'VERSION':34}  {'RUNS':>4}  {'REPLAYS':>7}  {'FAILED':>6}  {'EVALS':>7}" + ("  DEPLOYED" if shown else "")
          + f"  {'LAST':19}" + ("  COST" if ns.cost else ""))
    for g in groups:
        evals = f"{g['evals_passed']}/{g['evals']}" if g["evals"] else "-"
        cost = "" if not ns.cost else "  " + ("-" if g["cost_usd"] is None else f"${g['cost_usd']:.4f}")
        print(f"{g['version'][:34]:34}  {g['runs']:>4}  {g['replays']:>7}  {g['failed']:>6}  {evals:>7}  "
              + (f"{g['deployments'] or '-':>8}  " if shown else "") + f"{_fmt_time(g['last'])}{cost}")
    return 0


def _run_cost(run_id: str):
    from motif_ai.runtime.eval import read_record
    from motif_ai.runtime.runstore import find_run
    try:
        store, _ = find_run(run_id)
    except Exception:                                                  # noqa: BLE001 - a pruned run
        return None
    try:
        return read_record(store, run_id).cost_usd
    except Exception:                                                  # noqa: BLE001 - a record without turns
        return None
    finally:
        store.close()


def _sessions(ns) -> int:
    from motif_ai.runtime.runstore import open_all
    from motif_ai.runtime.sessions import list_sessions
    if ns.limit < 1:
        raise CliError("--limit must be at least 1")
    found: List[Dict[str, Any]] = []
    for store in open_all(ns.app):
        try:
            found.extend(list_sessions(store))
        finally:
            store.close()
    if ns.session:
        found = [e for e in found if e["session"] == ns.session]
        if not found:
            raise CliError(f"no session {ns.session!r} recorded")
    found.sort(key=lambda e: e["last"], reverse=True)
    found = found[:ns.limit]
    if ns.json:
        _emit({"sessions": found})
        return 0
    if not found:
        print("no sessions recorded")
        return 0
    if not ns.session:
        print(f"{'SESSION':40}  {'RUNS':>4}  {'TURNS':>5}  LAST")
        for e in found:
            print(f"{e['session'][:40]:40}  {len(e['runs']):>4}  {e['turns']:>5}  {_fmt_time(e['last'])}")
        return 0
    for e in found:
        print(f"session {e['session']}: {len(e['runs'])} run(s), {e['turns']} turn(s)")
        for r in e["runs"]:
            note = f"  replay of {r['replay_of']}" if r["replay_of"] else ""
            print(f"  {r['run_id']}  {_fmt_time(r['started'])}  {r['turns']} turn(s){note}")
    return 0


def _media(ns) -> int:
    from motif_ai.runtime import views
    store, row = _open(ns.run)
    try:
        try:
            listed = views.export_media(store, row, ns.call, ns.out)
        except views.ViewError as exc:
            raise CliError(str(exc)) from None
        except OSError as exc:
            raise CliError(f"cannot write the media: {exc}", 5) from None
    finally:
        store.close()
    _emit({"run_id": row["run_id"], "call": ns.call, "media": listed})
    return 0


def _graph(ns) -> int:
    from motif_ai.runtime import views
    if ns.max_ops < 1:
        raise CliError("--max-ops must be at least 1")
    store, row = _open(ns.run)
    try:
        data = views.graph_data(store, row["run_id"], ns.max_ops)
    finally:
        store.close()
    if ns.format == "json":
        _emit(data)
    else:
        _write_lines(views.graph_text(data, ns.format))
    if data["omitted"]:
        print(f"{PROG}: warning: {data['omitted']} more ops are not drawn; raise --max-ops",
              file=sys.stderr)
    return 0


def _logs(ns) -> int:
    from motif_ai.runtime import views
    store, row = _open(ns.run)
    try:
        t0 = row["started"]
        source = (views.follow_logs if ns.follow else views.iter_logs)(
            store, row["run_id"], ns.workflow, ns.agent, ns.node)
        lines = (json.dumps(e, default=str) if ns.json else views.log_line(e, t0)
                 for e in source)
        try:
            _write_lines(lines)
        except KeyboardInterrupt:
            return 130
    finally:
        store.close()
    return 0


def _ps(ns) -> int:
    from motif_ai.runtime import procs
    if ns.limit < 1:
        raise CliError("--limit must be at least 1")
    rows = procs.list_runs(ns.app, ns.all, ns.limit)
    if ns.json:
        _emit({"runs": rows})
        return 0
    if not rows:
        print("no active runs")
        return 0
    print(f"{'RUN':36}  {'STATUS':11}  {'PROCESS':10}  {'PID':>7}  {'OPS':>5}  {'STARTED':19}  APPLICATION")
    for r in rows:
        print(f"{r['run_id']:36}  {r['status']:11}  {r['process']:10}  {r['pid'] or '-'!s:>7}  "
              f"{r['ops']:>5}  {_fmt_time(r['started'])}  {r['application_id']}")
    return 0


def _stop(ns) -> int:
    from motif_ai.runtime import procs
    if ns.wait is not None and ns.wait < 0:
        raise CliError("--wait must not be negative")
    store, row = _open(ns.run)
    store.close()
    try:
        result = procs.stop(row, force=ns.force, wait=ns.wait)
    except procs.StopRefused as exc:
        raise CliError(str(exc), exc.code) from None
    if result["stopped"]:
        print(f"run {row['run_id']}: process {result['pid']} ended after {result['signal']}")
        return 0
    print(f"{PROG}: run {row['run_id']}: process {result['pid']} is still running after "
          f"{result['signal']}; use --force to kill it", file=sys.stderr)
    return 1


def _serve(ns) -> int:
    from motif_ai.runtime import serve
    from motif_ai.runtime.launcher import LaunchError
    token = None
    if ns.token_env:
        token = os.environ.get(ns.token_env)
        if not token:
            raise CliError(f"--token-env {ns.token_env}: the variable is not set or is empty")
    options = serve.Options(attr=ns.workflow, transport=ns.transport, host=ns.host, port=ns.port,
                            token=token, ready_file=ns.ready_file, max_sessions=ns.max_sessions,
                            idle_s=ns.session_idle_s, max_message=ns.max_message_bytes,
                            max_ops=ns.max_ops, interrupt_timeout_s=ns.interrupt_timeout_s,
                            progress_interval_s=ns.progress_interval_s,
                            allow_mcp_answers=ns.allow_mcp_answers, approve=tuple(ns.approve),
                            pause_before=tuple(ns.pause_before), pause_after=tuple(ns.pause_after),
                            pause_on=tuple(ns.pause_on))
    try:
        serve.prepare(options)
        return serve.serve_application(ns.path, options, config_file=ns.config,
                                       print_level=ns.print_level)
    except serve.ServeError as exc:
        raise CliError(str(exc), exc.code) from None
    except LaunchError as exc:
        raise CliError(str(exc), exc.code) from None


def _validate(ns) -> int:
    from motif_ai.runtime import validate
    if not os.path.exists(ns.path):
        raise CliError(f"{ns.path}: no such file or folder")
    report = validate.validate(ns.path, config_file=ns.config, strict=ns.strict)
    if ns.json:
        _emit(report)
    else:
        for label, key in (("error", "errors"), ("warning", "warnings"), ("note", "notes")):
            for text in report[key]:
                print(f"{label}: {text}")
        print("ok" if report["ok"] else "not ok")
    return 0 if report["ok"] else 1


def _bench(ns) -> int:
    import subprocess
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.dirname(here)
    script = os.path.join(root, "tests", "benchmarks", "runtime", "run_all.py")
    if not os.path.isfile(script):
        raise CliError("the benchmarks are not part of the installed package; run `bench` from a "
                       "source checkout of motifai (tests/benchmarks/runtime)", 2)
    sys.path.insert(0, root)
    try:
        from tests.benchmarks.runtime import run_all, harness
    finally:
        sys.path.remove(root)
    suite = run_all.SUITE
    if ns.list:
        for name in sorted(suite):
            print(f"{name}  {suite[name].__doc__.splitlines()[0]}")
        return 0
    unknown = [s for s in ns.suite if s not in suite]
    if unknown:
        raise CliError(f"unknown benchmark(s): {', '.join(unknown)}; known: {', '.join(sorted(suite))}")
    if ns.compare and len(ns.suite) != 1:
        raise CliError("--compare needs exactly one benchmark")
    if ns.reps is not None and ns.reps < 1:
        raise CliError("--reps must be at least 1")
    out = ns.out or harness.DEFAULT_OUT
    cmd = [sys.executable, "-m", "tests.benchmarks.runtime.run_all", "--out", out]
    if ns.reps:
        cmd += ["--reps", str(ns.reps)]
    if ns.quick:
        cmd.append("--quick")
    if ns.suite:
        cmd += ["--only", *ns.suite]
    env = {**os.environ, "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    code = subprocess.call(cmd, cwd=root, env=env)
    if code != 0 or not ns.compare:
        return code
    indexes = sorted(f for f in os.listdir(out) if f.startswith("index-"))
    with open(os.path.join(out, indexes[-1]), encoding="utf-8") as handle:
        produced = json.load(handle)["files"][ns.suite[0]]
    return subprocess.call([sys.executable, "-m", "tests.benchmarks.runtime.compare",
                            ns.compare, os.path.join(out, produced)], cwd=root, env=env)


def _events(ns) -> int:
    from motif_ai import events as bus
    from motif_ai.runtime import views
    from motif_ai.runtime.runstore import ACTIVE
    kinds = [k.strip() for k in (ns.kinds or "").split(",") if k.strip()]
    unknown = sorted(set(kinds) - set(bus.KINDS))
    if unknown:
        raise CliError(f"unknown event kind(s): {', '.join(unknown)}; known: {', '.join(bus.KINDS)}")
    store, row = _open(ns.run)
    try:
        if not views.has_events(store, row["run_id"]) and row["status"] not in ACTIVE:
            raise CliError(f"run {row['run_id']} recorded no events (it ran before the event "
                           "stream, or with observability.events = off); `logs` shows its ops", 4)
        t0 = row["started"]
        source = (views.follow_events if ns.follow else views.iter_events)(
            store, row["run_id"], kinds or None, ns.workflow, ns.agent, ns.node)
        lines = (json.dumps(e, default=str) if ns.json else views.event_line(e, t0)
                 for e in source)
        try:
            _write_lines(lines)
        except KeyboardInterrupt:
            return 130
    finally:
        store.close()
    return 0


def _diff(ns) -> int:
    from motif_ai.runtime import views
    store_a, row_a = _open(ns.run_a)
    try:
        store_b, row_b = _open(ns.run_b)
    except CliError:
        store_a.close()
        raise
    try:
        result = views.diff_runs(store_a, row_a["run_id"], store_b, row_b["run_id"])
    finally:
        store_a.close()
        store_b.close()
    if ns.json:
        _emit(result)
    else:
        _write_lines(views.diff_text(result))
    return 0 if result["identical"] else 1


def _export(ns) -> int:
    from motif_ai.runtime import views
    if ns.blob_limit < 0:
        raise CliError("--blob-limit must not be negative")
    store, row = _open(ns.run)
    try:
        dest = None if ns.output == "-" else (ns.output or f"{row['run_id']}.motif-export.jsonl.gz")
        if dest is None and sys.stdout.isatty():
            raise CliError("not writing a compressed bundle to a terminal; use -o FILE")
        try:
            result = views.export_run(store, row, dest, include_values=ns.include_values,
                                      blob_limit=ns.blob_limit)
        except views.ViewError as exc:
            raise CliError(str(exc)) from None
        except OSError as exc:
            raise CliError(f"cannot write the export: {exc}", 5) from None
    finally:
        store.close()
    notes = []
    if result["missing_blobs"]:
        notes.append(f"{result['missing_blobs']} blob(s) were missing from the blob folder")
    if result["omitted_blobs"]:
        notes.append(f"{result['omitted_blobs']} blob(s) over --blob-limit are listed, not inlined")
    where = result["path"] or "standard output"
    print(f"{PROG}: exported run {result['run_id']} to {where}  sha256 {result['sha256']}"
          + (" ; " + "; ".join(notes) if notes else ""), file=sys.stderr)
    return 0


# -- train: the training/inference seam --------------------------------------------------------
def _train_backend(ns):
    """The backend named on the command line, or the configured one (training.backend)."""
    from motif_ai.runtime.training import TrainingError, get_trainer
    name = getattr(ns, "backend", None) or _configured().training_backend
    try:
        return get_trainer(name), name
    except TrainingError as exc:
        raise CliError(str(exc)) from None


def _train_data(ns) -> int:
    from motif_ai.runtime.redact import build_redactor
    from motif_ai.runtime.runstore import open_all
    from motif_ai.runtime.training import TrainingError, export_training_data
    redact = build_redactor(_configured().redact_patterns).redact_text
    wanted = list(ns.run) if ns.run else None
    out = {"mode": ns.mode, "records": 0, "runs": 0, "rewards_present": None, "path": ns.out}
    records: List[Dict[str, Any]] = []
    try:
        for store in open_all(ns.app):
            try:
                part = export_training_data(store, run_ids=wanted, mode=ns.mode, redact=redact,
                                            agent=ns.agent, out=None)
            finally:
                store.close()
            records.extend(part.get("records_list", []))
            out["records"] += part["records"]
            out["runs"] += part["runs"]
            if part["rewards_present"]:
                out["rewards_present"] = True
    except TrainingError as exc:
        raise CliError(str(exc)) from None
    if ns.mode == "rl" and out["rewards_present"] is None:
        out["rewards_present"] = False
    if ns.out:
        with open(ns.out, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if ns.json:
            _emit(out)
        else:
            print(f"{PROG}: wrote {out['records']} {ns.mode} record(s) from {out['runs']} run(s) to {ns.out}"
                  + ("" if ns.mode != "rl" else f" (rewards present: {out['rewards_present']})"), file=sys.stderr)
        return 0
    if ns.json:
        _emit({**out, "records_list": records})
        return 0
    for record in records:
        print(json.dumps(record, ensure_ascii=False))
    if not records:
        print(f"{PROG}: no turns to export", file=sys.stderr)
    return 0


def _train_submit(ns) -> int:
    from motif_ai.runtime.training import JobSpec, TrainingError
    backend, name = _train_backend(ns)
    spec = JobSpec(model_id=ns.model_id, base_model=ns.base, dataset=ns.dataset, mode=ns.mode)
    try:
        spec.validate()
        job_id = backend.submit(spec)
    except TrainingError as exc:
        raise CliError(str(exc), code=5) from None
    if ns.json:
        _emit({"backend": name, "job_id": job_id, "model_id": ns.model_id, "mode": ns.mode})
    else:
        print(f"{PROG}: submitted job {job_id} to backend {name!r}", file=sys.stderr)
    return 0


def _train_status(ns) -> int:
    from motif_ai.runtime.training import TrainingError
    backend, name = _train_backend(ns)
    try:
        status = backend.status(ns.job)
    except TrainingError as exc:
        raise CliError(str(exc), code=5) from None
    if ns.json:
        _emit({"backend": name, **status.to_dict()})
        return 0
    model = status.model.ref() if status.model else "-"
    print(f"job {status.job_id}  {status.state}  epoch {status.epoch}"
          + (f"/{status.epochs_total}" if status.epochs_total else "") + f"  model {model}")
    if status.error:
        print(f"  error: {status.error}")
    return 0


def _train_backends(ns) -> int:
    from motif_ai.runtime.training import known_trainers
    names = known_trainers()
    configured = _configured().training_backend
    if ns.json:
        _emit({"backends": names, "configured": configured})
        return 0
    for backend_name in names:
        print(f"{backend_name}{'  (configured)' if backend_name == configured else ''}")
    return 0
