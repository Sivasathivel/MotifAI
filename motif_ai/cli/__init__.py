"""``motif-ai`` command line (spec section 17).  Argument parsing and output only; the logic
lives in ``motif_ai.runtime``.  Read commands never import or execute application code."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Sequence

PROG = "motif-ai"            # one constant, for the planned rename


def _hitl_options(cmd) -> None:
    cmd.add_argument("--hitl", choices=("auto", "interactive", "suspend", "ui"),
                     help="how interrupts are answered: interactive (prompt in the terminal), "
                          "suspend (end the run, exit 7, answer with 'resume --input'); default "
                          "auto: interactive on a terminal, else suspend")
    cmd.add_argument("--input", action="append", default=[], metavar="KEY=JSON",
                     help="the answer to an interrupt (JSON, or @FILE); repeatable")
    cmd.add_argument("--override-guardrails", action="store_true",
                     help="let guardrail blocks and escalations through (each is recorded as "
                          "overridden); guardrails of Agent OS still apply")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description="MotifAI runtime and tools")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    ans = sub.add_parser("answer", help="answer an interrupt a run is waiting for",
                         description="Leaves the answer in the run's mailbox: a run started with --hitl ui takes it "
                                     "at once, `resume` uses it for a suspended run (an explicit --input wins). "
                                     "`interrupts RUN` lists what is waited on. Tool approvals and escalations take "
                                     "--approve, --reject or --edit; any other interrupt takes --json.")
    ans.add_argument("run", metavar="RUN")
    ans.add_argument("key", metavar="KEY")
    how = ans.add_mutually_exclusive_group(required=True)
    how.add_argument("--approve", action="store_true")
    how.add_argument("--reject", nargs="?", const="", metavar="REASON")
    how.add_argument("--edit", metavar="JSON", help="approve with these arguments (a JSON object, or @FILE)")
    how.add_argument("--json", dest="value", metavar="JSON", help="the answer as JSON (or @FILE)")

    itr = sub.add_parser("interrupts", help="the interrupts a suspended run is waiting for")
    itr.add_argument("run", metavar="RUN")
    itr.add_argument("--json", action="store_true")

    run = sub.add_parser("run", help="run an application under the runtime",
                         usage=f"{PROG} run PATH [--config F] [--parallelism on|off] "
                               "[--capture full|refs] [-p info|all|warn|error] [-- ARGS]")
    run.add_argument("path", metavar="PATH")
    run.add_argument("--config", metavar="FILE")
    run.add_argument("--parallelism", choices=("on", "off"))
    run.add_argument("--capture", choices=("full", "refs"))
    _hitl_options(run)
    run.add_argument("--events", metavar="FILE", help="write the run's events (JSON lines, "
                     "secrets redacted) to FILE as they happen; - for standard output, where they "
                     "mix with the application's own output")
    run.add_argument("--approve", action="append", default=[], metavar="SELECTOR",
                     help="ask a person before a tool runs: all, effects, TOOL or WF:AGENT:TOOL; "
                          "repeatable")
    run.add_argument("--pause-before", action="append", default=[], metavar="SELECTOR",
                     help="pause before an agent turn or service call: *, WF, WF:AGENT or "
                          "WF:NODE; repeatable")
    run.add_argument("--pause-after", action="append", default=[], metavar="SELECTOR",
                     help="pause after one, before its result is used; same selectors")
    run.add_argument("--pause-on", action="append", default=[], metavar="KIND",
                     help="escalation: a guardrail block is shown to a person (error and budget "
                          "are not available yet)")
    run.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE",
                     help="label this run (repeatable); `runs list --tag KEY=VALUE` finds it again; "
                          "replaces the tags of the configuration")
    run.add_argument("-p", "--print", dest="print_level", choices=("error", "warn", "info", "all"),
                     default="warn", metavar="{info,all,warn,error}",
                     help="runtime diagnostics on stderr: error, warn (default), info, or all "
                          "(adds debug detail)")

    prof = sub.add_parser("profile", help="where the time of a run went (run it with cProfile, or read a recorded run)",
                          usage=f"{PROG} profile (PATH | --run RUN | --diff A B) [--top N] [--json] [--no-cprofile] "
                                "[--pstats FILE] [--config F] [--parallelism on|off] [-p LEVEL] [-- ARGS]",
                          description="PATH runs the application under the runtime as a normal recorded run "
                                      "(tagged motif.profile=ID) with cProfile on, then reports. cProfile slows "
                                      "the code, so wall times of that run are inflated: --no-cprofile, or "
                                      "--run RUN on a run recorded without it, gives timings. The report has the "
                                      "wall clock, parallelism, the critical path, why ops waited (provider, "
                                      "agent FIFO, CPU permits), a table by node, the slowest ops and the "
                                      "hot spots. --diff A B compares the records of two runs (what moved, node by node; "
                                      "no code is run).")
    prof.add_argument("path", nargs="?", metavar="PATH")
    prof.add_argument("--run", metavar="RUN", help="report a recorded run; no code is run")
    prof.add_argument("--diff", nargs=2, metavar=("A", "B"), help="compare two recorded runs (after minus before)")
    prof.add_argument("--top", type=int, default=10, metavar="N")
    prof.add_argument("--json", action="store_true")
    prof.add_argument("--no-cprofile", action="store_true")
    prof.add_argument("--pstats", metavar="FILE", help="write the cProfile data (owner-only) for pstats or snakeviz")
    prof.add_argument("--config", metavar="FILE")
    prof.add_argument("--parallelism", choices=("on", "off"))
    prof.add_argument("-p", "--print", dest="print_level", choices=("error", "warn", "info", "all"),
                      default="warn", metavar="{info,all,warn,error}")

    rep = sub.add_parser("replay", help="run a recorded run again, every op answered from its record",
                         usage=f"{PROG} replay RUN [--from OP] [--live] [--set K=V ...] [--branch ID] "
                               "[--downstream] [--reuse T,...] [--rerun T,...] [--allow-effects T,...] "
                               "[--force] [--allow-network] [--keep-fork] [--json] [--config F] "
                               "[-p LEVEL] [-- ARGS]",
                         description="Without --from or --live no model or tool is called: every "
                                     "op is answered from the record.  With them the ops before "
                                     "the start of the live part are answered from the record and "
                                     "the rest run for real, against a copy of memory as it was "
                                     "there; the live part is recorded as a branch of RUN.  Exit "
                                     "status: the application's own when the replay is faithful "
                                     "or live; 4 when the run cannot be replayed or the replay "
                                     "diverged from the record.")
    rep.add_argument("run", metavar="RUN")
    rep.add_argument("--config", metavar="FILE")
    rep.add_argument("--from", dest="from_op", metavar="OP",
                     help="start the live part at this op (op:ID) or turn (WF:AGENT[:CONV]:TURN)")
    rep.add_argument("--live", action="store_true",
                     help="run for real from the first call the record does not answer "
                          "(with --from: from that op)")
    rep.add_argument("--downstream", action="store_true",
                     help="with --from: run live only the ops that depend on that op (by the causal "
                          "edges the run recorded); every other op is still answered from the "
                          "record")
    rep.add_argument("--set", dest="sets", action="append", default=[], metavar="K=V",
                     help="change the op --from starts at: input=TEXT, system_prompt=TEXT, "
                          "model=ID, param.NAME=VALUE (@FILE reads a value from a file)")
    for flag, text in (("--reuse", "answer these tools' calls in the live part from the record"),
                       ("--rerun", "run these tools again in the live part (the default for a "
                                   "tool without effects)"),
                       ("--allow-effects", "let --rerun run these tools that have effects (a tool "
                                           "with effects is otherwise refused in the live part)")):
        rep.add_argument(flag, action="append", default=[], metavar="TOOLS",
                         help=text + "; TOOL, AGENT:TOOL, WF:AGENT:TOOL, effects or all, "
                                     "comma separated")
    rep.add_argument("--branch", metavar="ID",
                     help="follow this branch of RUN where it has several (or trunk); chosen "
                          "from the application's input when that is clear")
    rep.add_argument("--force", action="store_true",
                     help="replay although the code or configuration differs from the run")
    rep.add_argument("--allow-network", action="store_true",
                     help="do not refuse outbound connections to other machines")
    rep.add_argument("--keep-fork", action="store_true",
                     help="keep the copy of memory the replay used")
    rep.add_argument("--json", action="store_true")
    rep.add_argument("-p", "--print", dest="print_level", choices=("error", "warn", "info", "all"),
                     default="warn", metavar="{info,all,warn,error}")

    rsm = sub.add_parser("resume", help="continue a run that did not finish",
                         usage=f"{PROG} resume RUN [--from-divergence] [--retry-effects NODE,...] "
                               "[--parallelism on|off] [--force] [--json] [--config F] "
                               "[-p LEVEL] [-- ARGS]",
                         description="Runs the application again.  Every call the run finished is "
                                     "answered from its journal (no model or tool is called "
                                     "again); the call it died in and the calls after run for "
                                     "real, against the run's own memory.  A run that crashed, "
                                     "failed, was interrupted or is suspended can be resumed.  "
                                     "Exit status: the application's own; 4 when the run cannot "
                                     "be resumed or the application no longer matches its "
                                     "journal.  The code may have changed since the run (that is "
                                     "the point); a call that no longer matches stops the "
                                     "resume.")
    rsm.add_argument("run", metavar="RUN")
    rsm.add_argument("--config", metavar="FILE")
    rsm.add_argument("--from-divergence", action="store_true",
                     help="when a call no longer matches the journal, run for real from there "
                          "instead of stopping")
    rsm.add_argument("--retry-effects", action="append", default=[], metavar="NODES",
                     help="run again a service with effects that the run died in (it may have "
                          "done its work); comma separated, or all")
    rsm.add_argument("--parallelism", choices=("on", "off"), default="off",
                     help="run the resumed application with parallelism on (default off)")
    rsm.add_argument("--force", action="store_true",
                     help="resume although MotifAI or the redaction patterns differ")
    rsm.add_argument("--json", action="store_true")
    _hitl_options(rsm)
    rsm.add_argument("--reject-rest", action="store_true",
                     help="reject the interrupts the run is waiting for that have no --input")
    rsm.add_argument("-p", "--print", dest="print_level", choices=("error", "warn", "info", "all"),
                     default="warn", metavar="{info,all,warn,error}")

    res = sub.add_parser("resources", help="show CPU and memory budgets")
    res.add_argument("--json", action="store_true")
    res.add_argument("--config", metavar="FILE")

    exp = sub.add_parser("explain", help="where calls could overlap, and what stops them (static)")
    exp.add_argument("path", metavar="PATH", help="a Python file, or a folder of them")
    exp.add_argument("--json", action="store_true")

    ins = sub.add_parser("inspect", help="what a run recorded of one op or turn",
                         usage=f"{PROG} inspect RUN (--op ID | --turn [WF:]AGENT[:CONV]:TURN) "
                               "[--full] [--json]")
    ins.add_argument("run", metavar="RUN")
    pick = ins.add_mutually_exclusive_group(required=True)
    pick.add_argument("--op", metavar="ID", help="an op id or a unique prefix of it (op: allowed)")
    pick.add_argument("--turn", metavar="WF:AGENT[:CONV]:TURN",
                      help="a turn; workflow and conversation may be left out, and every "
                           "turn that fits is shown")
    ins.add_argument("--full", action="store_true",
                     help="print long values whole (text output cuts each at 2000 characters)")
    ins.add_argument("--json", action="store_true")

    def scoped(cmd):
        cmd.add_argument("run", metavar="RUN")
        cmd.add_argument("--workflow", metavar="WF")
        group = cmd.add_mutually_exclusive_group()
        group.add_argument("--agent", metavar="A")
        group.add_argument("--node", metavar="N")

    trc = sub.add_parser("trace", help="timeline of the ops of a run")
    scoped(trc)
    trc.add_argument("--content", choices=("off", "preview", "full"), default=None,
                     help="text in --format otlp: none, a 200-character preview, or whole "
                          "(default observability.otlp_content, preview)")
    trc.add_argument("--session", metavar="ID", help="only the ops of this session (see `sessions`)")
    trc.add_argument("--format", choices=("text", "chrome", "otlp"), default="text",
                     help="text (default); chrome (trace-event JSON for Perfetto); otlp (OTLP/JSON)")

    ui = sub.add_parser("ui", help="a local, read-only web page over the run store",
                        description="Serves runs, timeline, op graph, turn inspector, diff, stats, sessions, "
                                    "prompts, live events and eval reports on 127.0.0.1 only. Read only. The "
                                    "address printed holds a random token after #; open that address.")
    ui.add_argument("--allow-answers", action="store_true",
                    help="let the page answer interrupts (default: read only). The answer goes to the run's mailbox; "
                         "a run started with --hitl ui takes it, `resume` uses it for a suspended one")
    ui.add_argument("--port", type=int, default=0, metavar="N", help="port (default: a free one)")
    ui.add_argument("--ready-file", metavar="FILE", help="write the address to FILE (owner-only) once listening")

    evl = sub.add_parser("eval", help="check what an application does: eval cases, recorded or live",
                         usage=f"{PROG} eval SUITE [--mode recorded|live] [--case NAME] [--junit FILE] [--json] "
                               f"[--max-cost USD] [--judge MODEL] [--jobs N]\n       {PROG} eval capture RUN "
                               f"[--op ID] [--out FILE]\n       {PROG} eval show RUN [--json]\n       "
                               f"{PROG} eval diff BEFORE AFTER [--json]",
                         description="A case names how to start a scenario (source: a recorded run; or entry and "
                                     "args: a script) and what to expect (agents and tools in order, output, memory, "
                                     "budgets). Recorded mode replays the source with every op answered from the "
                                     "record (no model or tool call; the code may differ). Live mode runs the script "
                                     "for real and costs what the models cost. Exit 0 when every case passed or was "
                                     "skipped, 1 when one failed or errored. `eval diff` compares two stored eval runs case "
                                     "by case and exits 1 when a case got worse.")
    evl.add_argument("target", metavar="SUITE|capture|show|diff")
    evl.add_argument("rest", nargs="*", metavar="RUN")
    evl.add_argument("--mode", choices=("recorded", "live"), default="recorded")
    evl.add_argument("--case", action="append", default=[], metavar="NAME", help="only this case (repeatable)")
    evl.add_argument("--junit", metavar="FILE", help="also write JUnit XML to FILE")
    evl.add_argument("--max-cost", type=float, metavar="USD",
                     help="live: skip the remaining cases once this much is spent (an estimate from recorded costs)")
    evl.add_argument("--judge", metavar="MODEL", help="the model that scores rubrics (live; else [eval] judge)")
    evl.add_argument("--jobs", type=int, default=1, metavar="N",
                     help="run N cases at once, each in its own process (1 to 16; default 1). --max-cost is "
                          "looked at as each case starts, so cases already running may spend past it")
    evl.add_argument("--op", action="append", default=[], metavar="ID", help="capture: only these ops (repeatable)")
    evl.add_argument("--out", metavar="FILE", help="capture: write the case here (never overwrites)")
    evl.add_argument("--json", action="store_true")

    sts = sub.add_parser("stats", help="turns, tokens, cost, time and feedback, grouped",
                         description="Totals over the recorded runs. Cost is an estimate from the prices given "
                                     "(requests recorded without one are priced from [prices] now, and counted "
                                     "as `estimated`); a request with no price anywhere is `unpriced`, never free.")
    sts.add_argument("--by", choices=("agent", "model", "prompt", "day", "run"), default="agent")
    sts.add_argument("--since", metavar="WHEN", help="7d, 12h, 30m or a date YYYY-MM-DD")
    sts.add_argument("--agent", metavar="A")
    sts.add_argument("--app", metavar="APPLICATION_ID")
    fmt = sts.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true")
    fmt.add_argument("--csv", action="store_true")

    prm = sub.add_parser("prompts", help="each distinct agent prompt: use, cost and feedback",
                         description="Prompts are told apart by the hash of the agent's own system prompt, "
                                     "so a change to the text is a new row.")
    prm.add_argument("--agent", metavar="A")
    prm.add_argument("--app", metavar="APPLICATION_ID")
    prm.add_argument("--json", action="store_true")

    fbk = sub.add_parser("feedback", help="record feedback on an op of a finished run",
                         description="Feedback on how good an answer was: a score, a comment or both, kept with "
                                     "the run (code can do the same with motif_ai.feedback).")
    fbk.add_argument("run", metavar="RUN")
    fbk.add_argument("op", metavar="OP", help="an op id or a unique prefix of it")
    fbk.add_argument("--key", default="rating", metavar="NAME", help="what is rated (default rating)")
    fbk.add_argument("--score", type=float, metavar="N", help="a number (1/0 for thumbs up/down)")
    fbk.add_argument("--comment", metavar="TEXT")
    fbk.add_argument("--json", action="store_true")

    ver = sub.add_parser("versions", help="runs grouped by the code they ran (git commit, changes)",
                         description="Git owns the code history; each run records a reference to it (commit, "
                                     "branch, tags, uncommitted changes). This groups runs by that reference: "
                                     "runs, replays, failures, eval results, optionally cost.")
    ver.add_argument("--app", metavar="APPLICATION_ID")
    ver.add_argument("--runs", type=int, default=500, metavar="N", help="look at the newest N runs (default 500)")
    ver.add_argument("--limit", type=int, default=20, help="versions to show")
    ver.add_argument("--cost", action="store_true", help="add the estimated cost of each version (reads the runs' records)")
    ver.add_argument("--json", action="store_true")

    ses = sub.add_parser("sessions", help="conversations across runs, replays marked",
                         description="A session is the conversation an agent turn belongs to (or the label "
                                     "`session` given with motif_ai.annotate). A replay or resume is a run of the "
                                     "same session and is marked `replay of RUN`.")
    ses.add_argument("--app", metavar="APPLICATION_ID")
    ses.add_argument("--session", metavar="ID", help="only this session, with each run")
    ses.add_argument("--limit", type=int, default=20)
    ses.add_argument("--json", action="store_true")

    med = sub.add_parser("media", help="write the media of one call of a run to a folder",
                         description="The pictures, documents, sound or video a call was sent and made, as the run "
                                     "kept them (runs.media=store). The folder is made if missing and nothing in it "
                                     "is overwritten. Parts the run did not keep are listed with why.")
    med.add_argument("run", metavar="RUN")
    med.add_argument("call", metavar="CALL", help="the op id of the call (or its start)")
    med.add_argument("--out", required=True, metavar="DIR")

    grp = sub.add_parser("graph", help="the ops of a run and what each came after")
    grp.add_argument("run", metavar="RUN")
    grp.add_argument("--format", choices=("mermaid", "dot", "json"), default="mermaid")
    grp.add_argument("--max-ops", type=int, default=2000, metavar="N",
                     help="draw the first N ops (default 2000)")

    lgs = sub.add_parser("logs", help="the events of a run, in time order")
    scoped(lgs)
    lgs.add_argument("--follow", "-f", action="store_true",
                     help="keep reading while the run is active")
    lgs.add_argument("--json", action="store_true", help="one JSON object per line")

    evt = sub.add_parser("events", help="the event stream of a run, recorded or live",
                         description="Events (schema v1) a run recorded: run.*, op.*, tool.*, "
                                     "state.stored, interrupt.*, guard.decision, custom, gap. "
                                     "Tokens are live only (run --events, motif_ai.events).")
    scoped(evt)
    evt.add_argument("--follow", "-f", action="store_true",
                     help="keep reading while the run is active")
    evt.add_argument("--kinds", metavar="K,...", help="only these kinds")
    evt.add_argument("--json", action="store_true", help="one JSON object per line")

    pss = sub.add_parser("ps", help="the active runs of this user, and their processes",
                         description="Active runs in every application's run store. Read-only: a "
                                     "run whose process is gone is shown as dead; the next run "
                                     "of the application marks it crashed.")
    pss.add_argument("--all", action="store_true", help="also recent finished runs")
    pss.add_argument("--app", metavar="APPLICATION_ID", help="only this application")
    pss.add_argument("--limit", type=int, default=100, metavar="N")
    pss.add_argument("--json", action="store_true")

    stp = sub.add_parser("stop", help="end an active run: SIGTERM, or SIGKILL with --force",
                         description="Signals the run's process only after checking that its pid "
                                     "is still that process. Exit 0 stopped, 1 still running, 2 "
                                     "unknown or not active, 4 cannot be verified. POSIX only.")
    stp.add_argument("run", metavar="RUN")
    stp.add_argument("--force", action="store_true", help="SIGKILL instead of SIGTERM (the run "
                     "then reads as crashed; it can be resumed)")
    stp.add_argument("--wait", type=float, metavar="SECONDS",
                     help="how long to wait for the process to end (default: the run's "
                          "shutdown_grace_s plus 5)")

    srv = sub.add_parser("serve", help="serve a workflow as an MCP service, one conversation per "
                         "client session",
                         description="Loads PATH (it is not run as __main__) and serves what "
                                     "--workflow names: a function make(session) that returns "
                                     "Workflow(..., instance=session), or a Workflow (one "
                                     "conversation for every client). The server is one run: "
                                     "ops of every session are recorded in it. SSE on an address "
                                     "other than loopback needs a token (--token-env). Exit 0 "
                                     "stopped by signal after draining, 143 calls cancelled after "
                                     "the grace period, 2 usage or configuration, 6 policy. At most "
                                     "runtime.max_inflight (default 64) model calls run at once in the "
                                     "server; raise it for more concurrent sessions (about 75 KB per "
                                     "thread).")
    srv.add_argument("path", metavar="PATH")
    srv.add_argument("--workflow", required=True, metavar="ATTR",
                     help="name defined by the script: make(session) -> Workflow, or a Workflow")
    srv.add_argument("--transport", choices=("stdio", "sse"), default="sse")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000, help="0 picks a free port (see the ready line)")
    srv.add_argument("--token-env", metavar="VAR", help="environment variable holding the access "
                     "token (never on the command line); MOTIF_MCP_TOKEN is used when unset")
    srv.add_argument("--ready-file", metavar="FILE", help="write the ready line here (atomically) "
                     "once the server is listening")
    srv.add_argument("--max-sessions", type=int, default=64, metavar="N")
    srv.add_argument("--session-idle-s", type=float, default=900.0, metavar="SECONDS")
    srv.add_argument("--max-message-bytes", type=int, default=1 << 20, metavar="BYTES")
    srv.add_argument("--max-ops", type=int, metavar="N", help="stop cleanly (drain, exit 0) after N "
                     "ops are recorded, so a supervisor restarts the server: bounds the run's "
                     "rows and a policy budget (internal ops such as guards count)")
    srv.add_argument("--approve", action="append", default=[], metavar="SELECTOR",
                     help="ask a person before a tool runs: all, effects, TOOL or WF:AGENT:TOOL; "
                          "repeatable. The call waits for an answer (motif-ai answer, motif-ai ui "
                          "--allow-answers, or --allow-mcp-answers)")
    srv.add_argument("--pause-before", action="append", default=[], metavar="SELECTOR",
                     help="pause before an agent turn or service call; as for run")
    srv.add_argument("--pause-after", action="append", default=[], metavar="SELECTOR",
                     help="pause after one, before its result is used; same selectors")
    srv.add_argument("--pause-on", action="append", default=[], metavar="KIND",
                     help="escalation: a guardrail block is shown to a person")
    srv.add_argument("--interrupt-timeout-s", type=float, default=300.0, metavar="SECONDS",
                     help="how long a call waits for an answer before it fails (default 300; 0: no "
                          "limit); the server is never suspended")
    srv.add_argument("--progress-interval-s", type=float, default=15.0, metavar="SECONDS",
                     help="how often a call that waits for an answer tells a client that asked for progress "
                          "(1 to 600; default 15)")
    srv.add_argument("--allow-mcp-answers", action="store_true",
                     help="add the tool motif_answer so an MCP client can answer the interrupts of "
                          "its own session; off by default, because a client that is a language "
                          "model could approve its own actions")
    srv.add_argument("--config", metavar="FILE")
    srv.add_argument("-p", "--print", dest="print_level", choices=("error", "warn", "info", "all"),
                     default="warn", metavar="{info,all,warn,error}")

    val = sub.add_parser("validate", help="static checks of an application and its configuration",
                         description="Imports and runs nothing. Exit 0 ok, 1 errors found (or "
                                     "warnings with --strict), 2 usage.")
    val.add_argument("path", metavar="PATH")
    val.add_argument("--config", metavar="FILE")
    val.add_argument("--strict", action="store_true", help="warnings fail the check too")
    val.add_argument("--json", action="store_true")

    bnc = sub.add_parser("bench", help="run the benchmark suite (from a source checkout)",
                         description="Runs tests/benchmarks/runtime (not part of the installed "
                                     "package). With no suite, all of them.")
    bnc.add_argument("suite", nargs="*", metavar="BM-NN")
    bnc.add_argument("--list", action="store_true", help="list the benchmarks and exit")
    bnc.add_argument("--reps", type=int, metavar="N")
    bnc.add_argument("--quick", action="store_true", help="small sizes, a smoke run only")
    bnc.add_argument("--out", metavar="DIR", help="folder for the result files")
    bnc.add_argument("--compare", metavar="BASELINE",
                     help="compare the result of ONE suite with a baseline result file")

    dif = sub.add_parser("diff", help="compare two runs", description="Exit 0 when the runs do "
                         "not differ, 1 when they do (timing is shown, not compared).")
    dif.add_argument("run_a", metavar="RUN_A")
    dif.add_argument("run_b", metavar="RUN_B")
    dif.add_argument("--json", action="store_true")

    exp2 = sub.add_parser("export", help="a run as a redacted, checksummed bundle")
    exp2.add_argument("run", metavar="RUN")
    exp2.add_argument("-o", "--output", metavar="FILE",
                      help="file to write (default RUN.motif-export.jsonl.gz); - for stdout")
    exp2.add_argument("--include-values", action="store_true",
                      help="allow a run recorded with capture=full (its inputs and outputs)")
    exp2.add_argument("--blob-limit", type=int, default=1 << 20, metavar="BYTES",
                      help="blobs over this size are listed, not inlined (default 1 MiB)")

    from motif_ai.runtime.deploy.cli import add_parser as _add_deploy
    _add_deploy(sub)

    runs = sub.add_parser("runs", help="run history")
    parser.set_defaults(runs_parser=runs)
    runs_sub = runs.add_subparsers(dest="runs_command", metavar="{list,show,prune}")
    lst = runs_sub.add_parser("list", help="list runs, newest first")
    lst.add_argument("--app", metavar="APPLICATION_ID")
    lst.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE",
                     help="only runs with this tag (repeatable: all must match)")
    lst.add_argument("--session", metavar="ID", help="only runs with ops of this session")
    lst.add_argument("--kind", choices=("run", "eval"), help="only runs of this kind (default all)")
    lst.add_argument("--commit", metavar="SHA|BRANCH|TAG",
                     help="only runs of this git commit (prefix of 4 or more), branch or tag")
    lst.add_argument("--limit", type=int, default=20)
    lst.add_argument("--json", action="store_true")
    show = runs_sub.add_parser("show", help="show one run")
    show.add_argument("run", metavar="RUN")
    show.add_argument("--workflow", metavar="WF")
    group = show.add_mutually_exclusive_group()
    group.add_argument("--agent", metavar="A")
    group.add_argument("--node", metavar="N")
    show.add_argument("--history", action="store_true",
                      help="the runs this one replays or resumes, each with its code")
    show.add_argument("--code-diff", action="store_true",
                      help="print the uncommitted diff kept with the run (runtime.code_snapshot = diff)")
    show.add_argument("--json", action="store_true")
    prune = runs_sub.add_parser("prune", help="delete old finished runs")
    prune.add_argument("--keep", type=int, metavar="N",
                       help="runs to keep per application (default: runs.keep)")
    prune.add_argument("--app", metavar="APPLICATION_ID")

    trn = sub.add_parser("train", help="the training/inference seam: export data, submit and follow jobs",
                         description="MotifAI does not train models; it is the seam to a trainer and an "
                                     "inference server (at scale Agent OS drives it). Pick a backend with "
                                     "training.backend (default none).")
    parser.set_defaults(train_parser=trn)
    train_sub = trn.add_subparsers(dest="train_command", metavar="{data,submit,status,backends}")
    tdat = train_sub.add_parser("data", help="export recorded runs as a redacted training dataset")
    tdat.add_argument("run", nargs="*", metavar="RUN", help="run ids (default: every finished run)")
    tdat.add_argument("--app", metavar="APPLICATION_ID")
    tdat.add_argument("--agent", metavar="A", help="only this agent's turns")
    tdat.add_argument("--mode", choices=("sft", "rl"), default="sft")
    tdat.add_argument("--out", metavar="FILE", help="write JSON Lines here (default: stdout)")
    tdat.add_argument("--json", action="store_true", help="print the summary as JSON")
    tsub = train_sub.add_parser("submit", help="submit a training job to the configured backend")
    tsub.add_argument("--model-id", required=True, metavar="ID", help="logical name of the model to produce")
    tsub.add_argument("--base", required=True, metavar="MODEL", help="base model or a model: handle to fine-tune")
    tsub.add_argument("--dataset", required=True, metavar="FILE", help="dataset path or reference")
    tsub.add_argument("--mode", choices=("sft", "rl"), default="sft")
    tsub.add_argument("--backend", metavar="NAME", help="override training.backend for this call")
    tsub.add_argument("--json", action="store_true")
    tst = train_sub.add_parser("status", help="the state of a submitted job")
    tst.add_argument("job", metavar="JOB")
    tst.add_argument("--backend", metavar="NAME", help="override training.backend for this call")
    tst.add_argument("--json", action="store_true")
    tbk = train_sub.add_parser("backends", help="the registered training backends")
    tbk.add_argument("--json", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    app_args: List[str] = []
    if "--" in argv:                                   # everything after -- is the application's
        cut = argv.index("--")
        argv, app_args = argv[:cut], argv[cut + 1:]
    parser = _build_parser()
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:                          # argparse exits 2 on usage errors
        return exc.code if isinstance(exc.code, int) else 2
    if app_args and ns.command not in ("run", "replay", "resume", "profile"):
        print(f"{PROG}: arguments after -- are only valid for 'run', 'replay' and 'resume'", file=sys.stderr)
        return 2
    if not ns.command:
        parser.print_help(sys.stderr)
        return 2
    if ns.command == "deploy" and not ns.deploy_command:
        ns.deploy_parser.print_help(sys.stderr)
        return 2
    if ns.command == "runs" and not ns.runs_command:
        ns.runs_parser.print_help(sys.stderr)
        return 2
    if ns.command == "train" and not ns.train_command:
        ns.train_parser.print_help(sys.stderr)
        return 2
    from motif_ai.cli import commands
    try:
        return commands.dispatch(ns, app_args)
    except commands.CliError as exc:
        print(f"{PROG}: {exc}", file=sys.stderr)
        return exc.code
