"""The one rewrite nondeterminism recording needs (spec FR-RSM-04): ``X.now(...)``,
``X.utcnow(...)`` and ``X.today(...)`` in application code become
``__motif_nd__.dt("<file>:<line>:<col>", X, "now", ...)``.

``datetime`` is a C type, so unlike ``time`` or ``random`` it cannot be replaced for the length of a
run; and what ``X`` is (``datetime``, an alias, ``dt.datetime``, a variable) is only known when the
line runs.  The runtime function checks that ``X`` is ``datetime.datetime`` or ``datetime.date`` and
otherwise makes the call as written, so ``Foo.today()`` on any other object behaves as before.
Arguments and their order of evaluation are those of the original call.  ``transform`` is pure: it
edits the tree it is given and returns how many calls it rewrote.
"""

from __future__ import annotations

import ast
import re
from typing import Optional

from motif_ai.runtime.transform import _import_position, _loc

ND_MODULE = "motif_ai.runtime.nondet"
ND_NAME = "__motif_nd__"
NAMES = ("now", "utcnow", "today")
CALLS = re.compile(rb"\.\s*(?:now|utcnow|today)\s*\(")      # nothing to parse without one


class _Rewrite(ast.NodeTransformer):
    def __init__(self, path: str) -> None:
        self.path = path
        self.count = 0

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr in NAMES):
            return node
        site = f"{self.path}:{node.lineno}:{node.col_offset}"
        target = _loc(ast.Attribute(value=_loc(ast.Name(id=ND_NAME, ctx=ast.Load()), node),
                                    attr="dt", ctx=ast.Load()), node)
        head = [_loc(ast.Constant(value=site), node), func.value,
                _loc(ast.Constant(value=func.attr), node)]
        self.count += 1
        return _loc(ast.Call(func=target, args=head + list(node.args), keywords=node.keywords), node)


def transform(tree: ast.Module, path: str, nd_module: str = ND_MODULE) -> int:
    """Rewrite ``tree`` in place; the number of calls rewritten (the import is added if > 0)."""
    rewrite = _Rewrite(path)
    rewrite.visit(tree)
    if rewrite.count:
        position = _import_position(tree)
        anchor: Optional[ast.stmt] = tree.body[position] if position < len(tree.body) else tree.body[-1]
        alias = _loc(ast.alias(name=nd_module, asname=ND_NAME), anchor)
        statement = _loc(ast.Import(names=[alias]), anchor)
        alias.end_lineno = statement.end_lineno = statement.lineno
        alias.end_col_offset = statement.end_col_offset = statement.col_offset
        tree.body.insert(position, statement)
        ast.fix_missing_locations(tree)
    return rewrite.count
