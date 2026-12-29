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
import copy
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
    loops: int = 0                        # loops whose iterations may now overlap
    loop_errors: List[str] = field(default_factory=list)   # loops left as written, and why
    error: str = ""

    @property
    def changed(self) -> bool:
        return self.functions > 0 or self.loops > 0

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


def _rewrite(function: FunctionReport, result: Optional["TransformResult"] = None) -> None:
    node, plan = function.node, function.plan
    loops = {lp.index: lp for lp in function.loops if lp.eligible and lp.index >= 0}
    body: List[ast.stmt] = []
    for index, stmt in enumerate(node.body):
        for name in plan.waits.get(index, []):
            if (index, name) in plan.keeps:
                body.append(_keep(name, stmt))
            body.append(_wait(name, stmt))
        site = plan.issues.get(index)
        if site is not None:
            _issue(stmt, site.method, site.attribute, plan.deps.get(index))
        loop = loops.get(index)
        if loop is not None:
            try:
                body.extend(_loop(loop, node))
                if result is not None:
                    result.loops += 1
                continue
            except Exception as exc:                        # noqa: BLE001
                if result is not None:                      # this loop runs as written
                    result.loop_errors.append(f"line {loop.line}: {type(exc).__name__}: {exc}")
        body.append(stmt)
    last = node.body[-1]
    for name in plan.end_waits:
        waiting = _wait(name, last)
        waiting.lineno = waiting.end_lineno = node.end_lineno or last.lineno
        body.append(waiting)
    node.body = _bracket(node, body) if plan else body


# -- Tier S2: a loop whose iterations may overlap -------------------------------------------------
LOOP_FUNCTION = "__motif_loop_{}"
ITEM, CTX = "__motif_item__", "__motif_ctx__"
_TEMPLATE = "def f(a, b):\n    pass\n"


def _load(node: ast.AST, like: ast.AST) -> ast.AST:
    """A copy of an assignment target, as an expression."""
    new = copy.deepcopy(node)
    if hasattr(new, "ctx"):
        new.ctx = ast.Load()
    return new


def _ctx_call(method: str, args: List[ast.expr], like: ast.AST) -> ast.Call:
    return _loc(ast.Call(
        func=_loc(ast.Attribute(value=_loc(ast.Name(id=CTX, ctx=ast.Load()), like), attr=method,
                                ctx=ast.Load()), like),
        args=args, keywords=[]), like)


class _LoopBody(ast.NodeTransformer):
    """The body of the loop as the body of the generated function: managed calls go through the
    gate, reductions are handed over to be committed in order, ``continue`` is ``return``."""

    def __init__(self, loop, function: ast.AST) -> None:
        self.sites = {id(s.node): s for s in loop.sites}
        self.reductions = {id(r.stmt): r for r in loop.reductions}
        self.depth = 0
        self.used: set = set()

    def visit_Call(self, node: ast.Call):
        self.generic_visit(node)                       # the arguments first (they run first)
        site = self.sites.get(id(node))
        if site is None:
            return node
        self.used.add(id(node))
        func = node.func                                # X.send / X.call / X.execute
        elements = [_loc(ast.Constant(site.position), node), func.value,
                    _loc(ast.Constant(func.attr), node), _loc(ast.Constant(None), node),
                    _loc(ast.Tuple(elts=list(node.args), ctx=ast.Load()), node),
                    _loc(ast.Dict(keys=[k.arg and _loc(ast.Constant(k.arg), node) for k in node.keywords],
                                  values=[k.value for k in node.keywords]), node)]
        return _ctx_call("issue", elements, node)

    def _loop(self, node):
        self.depth += 1
        try:
            return self.generic_visit(node)
        finally:
            self.depth -= 1
    visit_For = visit_While = visit_AsyncFor = _loop

    def visit_Continue(self, node: ast.Continue):
        return _loc(ast.Return(value=None), node) if self.depth == 0 else node

    def _reduction(self, node, build):
        reduction = self.reductions.get(id(node))
        if reduction is None:
            return self.generic_visit(node)
        self.generic_visit(node)                        # calls inside the expressions
        self.used.add(id(node))
        return ast.fix_missing_locations(_loc(ast.Expr(value=build(reduction)), node))

    def visit_Expr(self, node: ast.Expr):                # L.append(e), S.add(e), f(e), ...
        def build(reduction):
            call = node.value
            if reduction.kind == "setdefault_append":    # D.setdefault(k, d).append(e)
                inner = call.func.value
                return _ctx_call("reduce", [_rt("reduce_setdefault_append", node), inner.func.value,
                                            inner.args[0], inner.args[1], call.args[0]], node)
            if reduction.kind == "call":                 # a function declared @reduction
                args = ast.Tuple(elts=list(call.args), ctx=ast.Load())
                kwargs = ast.Dict(keys=[ast.Constant(k.arg) for k in call.keywords],
                                  values=[k.value for k in call.keywords])
                return _ctx_call("reduce", [_rt("reduce_call", node), call.func, args, kwargs], node)
            return _ctx_call("reduce", [call.func] + list(call.args), node)
        return self._reduction(node, build)

    def visit_AugAssign(self, node: ast.AugAssign):      # L += [e]   P.n += e   S |= e
        def build(reduction):
            target = node.target
            if reduction.kind == "ior":
                return _ctx_call("reduce", [_rt("reduce_ior", node), _load(target, node),
                                            node.value], node)
            if reduction.kind == "aug":
                op = _rt("isub" if isinstance(node.op, ast.Sub) else "iadd", node)
                if isinstance(target, ast.Attribute):
                    return _ctx_call("reduce", [_rt("reduce_attr_aug", node), op, target.value,
                                                ast.Constant(target.attr), node.value], node)
                return _ctx_call("reduce", [_rt("reduce_item_aug", node), op, target.value,
                                            target.slice, node.value], node)
            return _ctx_call("reduce", [_rt("reduce_iadd", node), _load(target, node),
                                        node.value], node)
        return self._reduction(node, build)

    def visit_Assign(self, node: ast.Assign):            # X[k] = X[k] + [e]   and   D[k] = e
        def build(reduction):
            target = node.targets[0]
            if reduction.kind == "concat":
                value = node.value.right
                return _ctx_call("reduce", [_rt("reduce_concat", node), target.value, target.slice,
                                            value], node)
            return _ctx_call("reduce", [_rt("reduce_setitem", node), target.value, target.slice,
                                        node.value], node)
        return self._reduction(node, build)


def _place(node: ast.AST, like: ast.AST) -> None:
    for n in ast.walk(node):
        if hasattr(n, "lineno"):
            n.lineno = n.end_lineno = like.lineno
            n.col_offset = n.end_col_offset = 0


def _constant_tuple(values, like: ast.AST) -> ast.Tuple:
    return _loc(ast.Tuple(elts=[_loc(ast.Constant(v), like) for v in values], ctx=ast.Load()), like)


def _loop(loop, function: ast.AST) -> List[ast.stmt]:
    """The statements that replace the ``for`` of ``loop``: the generated function holding the body
    and the call that runs it.  If anything is unexpected the original body is put back and the
    error is raised (the caller then leaves the loop as written)."""
    stmt: ast.For = loop.node
    backup = copy.deepcopy(stmt.body)
    try:
        walker = _LoopBody(loop, function)
        body = []
        for s in stmt.body:
            new = walker.visit(s)
            body.extend(new if isinstance(new, list) else [new])
        expected = len(loop.sites) + len(loop.reductions)
        if len(walker.used) != expected:
            raise ValueError(f"rewrote {len(walker.used)} of {expected} calls and reductions")
        fn = ast.parse(_TEMPLATE).body[0]
        _place(fn, stmt)
        fn.name = LOOP_FUNCTION.format(loop.line)
        fn.args.args[0].arg, fn.args.args[1].arg = ITEM, CTX
        unpack = _loc(ast.Assign(targets=[stmt.target],
                                 value=_loc(ast.Name(id=ITEM, ctx=ast.Load()), stmt), lineno=0), stmt)
        fn.body = [unpack] + body
        sites = _loc(ast.Tuple(elts=[
            _constant_tuple([s.position, s.kind, s.target, s.method, s.repeats, s.reads], stmt)
            for s in loop.sites], ctx=ast.Load()), stmt)
        run = _loc(ast.Expr(value=_loc(ast.Call(
            func=_rt("loop", stmt),
            args=[stmt.iter, _loc(ast.Name(id=fn.name, ctx=ast.Load()), stmt), sites],
            keywords=[]), stmt)), stmt)
        return [fn, run]
    except BaseException:
        stmt.body = backup
        raise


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
        if function.status != "analysed":
            continue
        if function.plan or any(lp.eligible and lp.index >= 0 for lp in function.loops):
            _rewrite(function, result)
            if function.plan:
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
