"""Tier S1 source transformer (spec 9.2): rewrites the functions the analyser accepted so that a
managed call starts where it is written and is waited for where its result is first needed.

``transform_source`` is pure: source text in, a rewritten tree out.  It does not import, run or
write anything.  The edits come from the analyser's plan (``analysis.Plan``), the same plan the
``explain`` report is built from, so the report cannot say one thing and the rewrite do another.

For a function with a plan::

    reply = agent.send("a", "b", refs=r).content      ->   reply = __motif_rt__.issue(agent, "send", "content",
                                                                    ("a", "b"), {"refs": r})
    <first statement that needs ``reply``>            ->   reply = __motif_rt__.wait(reply)
                                                           <the statement>

Every generated node takes the line number of the statement it belongs to, so tracebacks and
debuggers keep pointing at the user's lines.  Functions the analyser refuses or that have nothing
to start early are left as they are.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import List, Optional

from motif_ai.runtime.analysis import FunctionReport, ModuleReport, analyse_tree

_STARTS_EARLY = re.compile(r"\.\s*(?:send|call|execute)\s*\(")   # the calls S1 starts early

RT_MODULE = "motif_ai.runtime.rt"
RT_NAME = "__motif_rt__"


@dataclass
class TransformResult:
    path: str
    tree: Optional[ast.Module] = None
    report: ModuleReport = field(default_factory=lambda: ModuleReport(path=""))
    functions: int = 0                    # functions rewritten
    issued: int = 0                       # calls now started early
    error: str = ""

    @property
    def changed(self) -> bool:
        return self.functions > 0

    def text(self) -> str:
        """The rewritten source (for tests and debugging; line numbers are not preserved here)."""
        return ast.unparse(self.tree) if self.tree is not None else ""

    def compile(self):
        """Code object of the rewritten module, with the original file name and line numbers."""
        if self.tree is None:
            raise ValueError(self.error or "nothing to compile")
        return compile(self.tree, self.path, "exec", dont_inherit=True)


def _loc(node: ast.AST, like: ast.AST) -> ast.AST:
    """``ast.copy_location``, without its checks: ``like`` is always a parsed node here."""
    node.lineno, node.col_offset = like.lineno, like.col_offset
    node.end_lineno, node.end_col_offset = like.end_lineno, like.end_col_offset
    return node


def _rt(attribute: str, like: ast.AST) -> ast.Attribute:
    return _loc(
        ast.Attribute(value=_loc(ast.Name(id=RT_NAME, ctx=ast.Load()), like),
                      attr=attribute, ctx=ast.Load()), like)


def _wait(name: str, before: ast.AST) -> ast.stmt:
    load = _loc(ast.Name(id=name, ctx=ast.Load()), before)
    call = _loc(ast.Call(func=_rt("wait", before), args=[load], keywords=[]), before)
    store = _loc(ast.Name(id=name, ctx=ast.Store()), before)
    return _loc(ast.Assign(targets=[store], value=call, lineno=0), before)


def hidden(name: str) -> str:
    return f"__motif_h_{name}"


def _keep(name: str, before: ast.AST) -> ast.stmt:
    """``__motif_h_a = a``: the handle of ``a``, kept for the call that is given its result."""
    load = _loc(ast.Name(id=name, ctx=ast.Load()), before)
    store = _loc(ast.Name(id=hidden(name), ctx=ast.Store()), before)
    return _loc(ast.Assign(targets=[store], value=load, lineno=0), before)


def _issue(stmt: ast.Assign, method: str, attribute: Optional[str],
           deps: Optional[List[str]] = None) -> None:
    """Replace the right-hand side of ``name = X.method(...)[.content]`` in place."""
    value = stmt.value
    call = value.value if isinstance(value, ast.Attribute) else value
    target = call.func.value
    arguments = _loc(ast.Tuple(elts=list(call.args), ctx=ast.Load()), call)
    keywords = _loc(ast.Dict(
        keys=[_loc(ast.Constant(k.arg), k.value) for k in call.keywords],
        values=[k.value for k in call.keywords]), call)
    args = [target, _loc(ast.Constant(method), value),
            _loc(ast.Constant(attribute), value), arguments, keywords]
    if deps:
        args.append(_loc(ast.Tuple(
            elts=[_loc(ast.Name(id=hidden(n), ctx=ast.Load()), value) for n in deps],
            ctx=ast.Load()), value))
    new = ast.Call(func=_rt("issue", value), args=args, keywords=[])
    stmt.value = _loc(new, value)


def _rewrite(function: FunctionReport) -> None:
    node, plan = function.node, function.plan
    body: List[ast.stmt] = []
    for index, stmt in enumerate(node.body):
        for name in plan.waits.get(index, []):
            if (index, name) in plan.keeps:
                body.append(_keep(name, stmt))
            body.append(_wait(name, stmt))
        site = plan.issues.get(index)
        if site is not None:
            _issue(stmt, site.method, site.attribute, plan.deps.get(index))
        body.append(stmt)
    last = node.body[-1]
    for name in plan.end_waits:
        waiting = _wait(name, last)
        waiting.lineno = waiting.end_lineno = node.end_lineno or last.lineno
        body.append(waiting)
    node.body = _bracket(node, body)


MARK = "__motif_mark__"


def _bracket(node: ast.AST, body: List[ast.stmt]) -> List[ast.stmt]:
    """``mark = rt.enter()`` and ``try: <body> finally: rt.leave(mark)``, so that a call started
    in the function is finished, and its failure reported, however the function ends (spec 9.5).
    A docstring stays first."""
    doc: List[ast.stmt] = []
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        doc, body = body[:1], body[1:]
    first = body[0]
    end = node.end_lineno or first.lineno
    enter = _loc(ast.Assign(
        targets=[_loc(ast.Name(id=MARK, ctx=ast.Store()), first)],
        value=_loc(ast.Call(func=_rt("enter", first), args=[], keywords=[]), first),
        lineno=0), first)
    leave_call = ast.Call(func=_rt("leave", first),
                          args=[_loc(ast.Name(id=MARK, ctx=ast.Load()), first)],
                          keywords=[])
    leave = _loc(ast.Expr(value=_loc(leave_call, first)), first)
    for n in ast.walk(leave):
        if hasattr(n, "lineno"):
            n.lineno = n.end_lineno = end
    guarded = _loc(ast.Try(body=body, handlers=[], orelse=[], finalbody=[leave]), first)
    guarded.end_lineno = end
    return doc + [enter, guarded]


def _import_position(tree: ast.Module) -> int:
    """After the docstring and any ``from __future__`` imports."""
    position = 0
    body = tree.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        position = 1
    while position < len(body) and isinstance(body[position], ast.ImportFrom) \
            and body[position].module == "__future__":
        position += 1
    return position


def transform_source(source: str, path: str = "<string>", rt_module: str = RT_MODULE) -> TransformResult:
    """Rewrite ``source``.  Never raises: a file that cannot be parsed comes back with ``error``
    set and no tree.  A source with no ``.send(``, ``.call(`` or ``.execute(`` in it is not even
    parsed (nothing in it could start early), so a syntax error in it is not reported here;
    compiling it reports it."""
    result = TransformResult(path=path)
    if not _STARTS_EARLY.search(source):
        return result                        # no call that could start early: nothing to parse
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as exc:
        result.report = ModuleReport(path=path, error=f"{type(exc).__name__}: {exc}")
        result.error = result.report.error
        return result
    report = analyse_tree(tree, path)
    result.tree, result.report = tree, report
    for function in report.functions:
        if function.status == "analysed" and function.plan:
            _rewrite(function)
            result.functions += 1
            result.issued += len(function.plan.issues)
    if result.changed:
        position = _import_position(tree)
        anchor = tree.body[position] if position < len(tree.body) else tree.body[-1]
        alias = _loc(ast.alias(name=rt_module, asname=RT_NAME), anchor)
        statement = _loc(ast.Import(names=[alias]), anchor)
        alias.end_lineno = statement.end_lineno = statement.lineno
        alias.end_col_offset = statement.end_col_offset = statement.col_offset
        tree.body.insert(position, statement)
    return result
