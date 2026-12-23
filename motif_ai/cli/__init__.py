"""``motif-ai`` command line (spec section 17).  Argument parsing and output only; the logic
lives in ``motif_ai.runtime``.  Read commands never import or execute application code."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Sequence

PROG = "motif-ai"            # one constant, for the planned rename


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description="MotifAI runtime and tools")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    run = sub.add_parser("run", help="run an application under the runtime",
                         usage=f"{PROG} run PATH [--config F] [--parallelism on|off] "
                               "[--capture full|refs] [-p info|all|warn|error] [-- ARGS]")
    run.add_argument("path", metavar="PATH")
    run.add_argument("--config", metavar="FILE")
    run.add_argument("--parallelism", choices=("on", "off"))
    run.add_argument("--capture", choices=("full", "refs"))
    run.add_argument("-p", "--print", dest="print_level", choices=("error", "warn", "info", "all"),
                     default="warn", metavar="{info,all,warn,error}",
                     help="runtime diagnostics on stderr: error, warn (default), info, or all "
                          "(adds debug detail)")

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

    runs = sub.add_parser("runs", help="run history")
    parser.set_defaults(runs_parser=runs)
    runs_sub = runs.add_subparsers(dest="runs_command", metavar="{list,show,prune}")
    lst = runs_sub.add_parser("list", help="list runs, newest first")
    lst.add_argument("--app", metavar="APPLICATION_ID")
    lst.add_argument("--limit", type=int, default=20)
    lst.add_argument("--json", action="store_true")
    show = runs_sub.add_parser("show", help="show one run")
    show.add_argument("run", metavar="RUN")
    show.add_argument("--workflow", metavar="WF")
    group = show.add_mutually_exclusive_group()
    group.add_argument("--agent", metavar="A")
    group.add_argument("--node", metavar="N")
    show.add_argument("--json", action="store_true")
    prune = runs_sub.add_parser("prune", help="delete old finished runs")
    prune.add_argument("--keep", type=int, metavar="N",
                       help="runs to keep per application (default: runs.keep)")
    prune.add_argument("--app", metavar="APPLICATION_ID")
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
    if app_args and ns.command != "run":
        print(f"{PROG}: arguments after -- are only valid for 'run'", file=sys.stderr)
        return 2
    if not ns.command:
        parser.print_help(sys.stderr)
        return 2
    if ns.command == "runs" and not ns.runs_command:
        ns.runs_parser.print_help(sys.stderr)
        return 2
    from motif_ai.cli import commands
    try:
        return commands.dispatch(ns, app_args)
    except commands.CliError as exc:
        print(f"{PROG}: {exc}", file=sys.stderr)
        return exc.code
