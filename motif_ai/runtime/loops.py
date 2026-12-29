"""Static analysis of ``for`` loops for Tier S2 (spec 9.3): may the iterations of this loop run
at the same time?  Nothing here runs or imports the analysed code, and nothing here changes it:
the result is a report (``motif-ai explain``) and, later, the input of the transformer.

Scope of version 1 (decided with the project owner, 2026-12-23):

* A loop is looked at when it is a statement of the body of a plain ``def`` and holds a managed
  call (``send``, ``call``, ``execute``).  Any other loop with a managed call is reported as not
  modelled.  Only the outermost loop goes concurrent; loops inside an iteration stay sequential.
* The loop is **refused** (it runs as written) unless every rule below holds.  The first rule
  that fails is the reason shown by ``explain``.

  1.  Shape: ``for`` (not ``async for``), no ``else``, a name or tuple of names as target, an
      iterable that is not a generator expression.  (The runtime also checks the iterable's
      type: list, tuple, ``range``, dict view, ``enumerate``/``zip`` of these.)
  2.  No ``return``, ``break``, ``yield``, ``await``, ``global``, ``nonlocal``, ``match``, no nested
      ``def``/``lambda``/``class``, no memory inspection (``get_history`` ...), no ``exec``/
      ``eval``/``locals``..., no ``send_async``/``stream``.  ``continue`` is allowed.
  3.  No output or randomness whose order is visible: ``print``, ``input``, ``open``, ``.write``,
      logging calls, ``random``/``secrets``/``uuid``.
  4.  **No dependence of one iteration on another.**  A name set in the body is read only after
      it is set in the same iteration on every path (``loop-carried`` otherwise), is not read by
      the code after the loop, and is not used by a nested function.  A write to anything that
      exists before the loop is allowed only as a *reduction*: ``L.append(e)``, ``L.extend(e)``,
      ``L += [e]``, ``S.add(e)``, ``D.update(e)``, ``S |= e``, ``D[k] = e``, ``X[k] = X[k] + [e]``,
      ``D.setdefault(k, []).append(e)``, a number added to an attribute or an entry
      (``self.total += e``, ``D[k] -= e``) or a call of a function declared ``@reduction`` (``L``,
      ``D``, ``X`` a name or a path of attributes and constant subscripts, e.g.
      ``self.state["escalations"]``).  A reduction target is not read elsewhere in the body, is not
      mixed with another kind of reduction, and is not the iterable.  Any other write (``a.b = v``,
      ``count += 1`` on a name, ``x.pop()``, ``next(it)``) is refused.
  5.  A call ``self.m(..)`` that is not managed must be a method of the same class that writes
      nothing reached through ``self`` and calls no other method of ``self``.

* **Assumption, shown by ``explain`` and not provable here:** a function given a reduction
  target's owner (for example ``self`` given to a service) is assumed not to read the target while
  the loop runs, and a call of a module-level function or of another object is assumed not to
  change state that another iteration reads.  ``@sequential`` opts a function out.

Positions: every managed call in the body gets a ``position`` (source order).  The ordering rule
of the runtime (3b) uses them: an iteration has *passed* a position when it has started a later
site or has finished.  A site inside an inner loop ``repeats`` (it is passed only when the inner
loop is left, which the position of the next site after the loop expresses).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Set, Tuple

from motif_ai.runtime.analysis import (MANAGED, MEMORY_INSPECTION, UNMODELLED_CALLS, _SCOPES,
                                       _managed_call, _walk)

NOT_IN_LOOPS = frozenset({"send_async", "stream", "stream_async"})
EFFECT_BUILTINS = frozenset({"print", "input", "open", "exit", "quit", "breakpoint"})
EFFECT_METHODS = frozenset({"write", "writelines", "flush", "info", "debug", "warning", "warn",
                            "error", "exception", "critical", "fatal"})
ORDER_MODULES = frozenset({"random", "secrets", "uuid"})
MUTATORS = frozenset({"append", "extend", "insert", "remove", "pop", "popleft", "appendleft",
                      "clear", "update", "add", "discard", "setdefault", "sort", "reverse",
                      "put", "popitem", "intersection_update", "difference_update",
                      "symmetric_difference_update"})
MUTATING_BUILTINS = frozenset({"next", "setattr", "delattr"})
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_LOOPS = (ast.For, ast.While, ast.AsyncFor)


@dataclass
class LoopSite:
    """A managed call in the body of a loop."""
    line: int
    col: int
    method: str
    kind: str                       # "agent" (constant name), "dynamic", "service"
    target: str                     # the agent or service name, or the text of the expression
    position: int                   # order in the body
    conditional: bool = False       # inside an ``if``/``try``/``with``/``match`` of the body
    repeats: bool = False           # inside an inner loop
    reads: bool = False             # passes ``refs=``: may read other agents' notes
    node: Optional[ast.AST] = field(default=None, repr=False, compare=False)   # the call

    def to_dict(self) -> Dict[str, object]:
        return {k: v for k, v in self.__dict__.items() if k != "node" and v not in (None, "", False)}


LIST_KINDS = frozenset({"append", "concat", "extend"})
SET_KINDS = frozenset({"add", "update", "ior"})
METHOD_KINDS = frozenset({"append", "extend", "add", "update"})     # ``T.m(e)`` as a statement
REDUCTION_DECORATORS = frozenset({"reduction"})


def declared_reduction(node: ast.AST) -> bool:
    """A function or method decorated ``@reduction`` (``@motif_ai.reduction``)."""
    for decorator in getattr(node, "decorator_list", []):
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None)
        if name in REDUCTION_DECORATORS:
            return True
    return False


@dataclass
class Reduction:
    line: int
    kind: str                       # append, extend, add, update (``T.m(e)``), concat (``L += [e]`` or
                                    # ``X[k] = X[k] + [e]``), item, ior (``S |= e``), aug (``T.a += n``,
                                    # ``D[k] -= n``), setdefault_append, call (a declared @reduction)
    path: str
    stmt: Optional[ast.AST] = field(default=None, repr=False, compare=False)   # the statement

    def to_dict(self) -> Dict[str, object]:
        return {k: v for k, v in self.__dict__.items() if k != "stmt"}


@dataclass
class LoopReport:
    line: int
    end_line: int
    index: int                      # index of the ``for`` statement in the function body (-1: not modelled)
    eligible: bool = False
    reason: str = ""                # why it is not eligible
    iterable: str = ""
    targets: List[str] = field(default_factory=list)
    locals: List[str] = field(default_factory=list)       # names set in the body (iteration-local)
    sites: List[LoopSite] = field(default_factory=list)
    reductions: List[Reduction] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    has_continue: bool = False
    node: Optional[ast.AST] = field(default=None, repr=False, compare=False)

    def to_dict(self) -> Dict[str, object]:
        out = {k: v for k, v in self.__dict__.items() if k != "node" and v not in (None, "", False, [])}
        out["eligible"] = self.eligible
        out["sites"] = [s.to_dict() for s in self.sites]
        out["reductions"] = [r.to_dict() for r in self.reductions]
        return out


class _Refuse(Exception):
    """The loop cannot run its iterations at the same time; the message says why."""


# -- names read and set, in order ---------------------------------------------------------------
def _names_of(node: ast.AST, loads: List[Tuple[str, int]], stores: Set[str]) -> None:
    """Names ``node`` reads (with line) and sets.  A comprehension's own variables are neither; a
    nested function, lambda or class reads every name written inside it (more than needed)."""
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Store):
                stores.add(n.id)
            else:
                loads.append((n.id, n.lineno))
        elif isinstance(n, _COMPREHENSIONS):
            bound: Set[str] = set()
            for gen in n.generators:
                for t in ast.walk(gen.target):
                    if isinstance(t, ast.Name):
                        bound.add(t.id)
            inner_loads: List[Tuple[str, int]] = []
            inner_stores: Set[str] = set()
            for child in ast.iter_child_nodes(n):
                _names_of(child, inner_loads, inner_stores)
            loads.extend(item for item in inner_loads if item[0] not in bound)
            stores.update(s for s in inner_stores if s not in bound)
        elif isinstance(n, _SCOPES):
            name = getattr(n, "name", None)
            if name:
                stores.add(name)
            for inner in ast.walk(n):
                if isinstance(inner, ast.Name):
                    loads.append((inner.id, inner.lineno))
        else:
            if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                loads.append((n.target.id, n.lineno))
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                stores.update((a.asname or a.name).split(".")[0] for a in n.names)
            if isinstance(n, ast.ExceptHandler) and n.name:
                stores.add(n.name)
            stack.extend(ast.iter_child_nodes(n))


def _flow(stmts: List[ast.stmt], assigned: Set[str], watch: Set[str], flagged: Dict[str, int]) -> None:
    """Walk ``stmts`` in order; a name of ``watch`` read before it is set on every path is put in
    ``flagged`` (name -> line).  ``assigned`` grows with what is set for certain.  Anything set only
    on some paths, or in a loop or ``try``, does not count as set (safe: more refusals)."""
    def reads(node: ast.AST, current: Set[str]) -> Set[str]:
        loads: List[Tuple[str, int]] = []
        stores: Set[str] = set()
        _names_of(node, loads, stores)
        for name, line in loads:
            if name in watch and name not in current:
                flagged.setdefault(name, line)
        return stores

    for stmt in stmts:
        if isinstance(stmt, ast.If):
            reads(stmt.test, assigned)
            a, b = set(assigned), set(assigned)
            _flow(stmt.body, a, watch, flagged)
            _flow(stmt.orelse, b, watch, flagged)
            assigned |= (a & b)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            reads(stmt.iter, assigned)
            inner = set(assigned) | {n.id for n in ast.walk(stmt.target) if isinstance(n, ast.Name)}
            _flow(stmt.body, inner, watch, flagged)
            _flow(stmt.orelse, set(assigned), watch, flagged)
        elif isinstance(stmt, ast.While):
            reads(stmt.test, assigned)
            _flow(stmt.body, set(assigned), watch, flagged)
            _flow(stmt.orelse, set(assigned), watch, flagged)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            inner = set(assigned)
            for item in stmt.items:
                inner |= reads(item.context_expr, inner)
                if item.optional_vars is not None:
                    inner |= reads(item.optional_vars, inner)
            _flow(stmt.body, inner, watch, flagged)
        elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
            _flow(stmt.body, set(assigned), watch, flagged)
            for handler in stmt.handlers:
                inner = set(assigned)
                if handler.type is not None:
                    reads(handler.type, inner)
                if handler.name:
                    inner.add(handler.name)
                _flow(handler.body, inner, watch, flagged)
            _flow(stmt.orelse, set(assigned), watch, flagged)
            _flow(stmt.finalbody, set(assigned), watch, flagged)
        elif isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                for n in ast.walk(target):
                    if isinstance(n, ast.Name) and n.id in watch and n.id not in assigned:
                        flagged.setdefault(n.id, n.lineno)
        else:
            assigned |= reads(stmt, assigned)


# -- access paths -------------------------------------------------------------------------------
def _path(node: ast.AST) -> Optional[Tuple[str, ...]]:
    """``a.b["k"].c`` -> ("a", "b", "['k']", "c"); a subscript that is not a constant is ``[?]``
    (any key).  ``None`` if the chain does not end in a name."""
    parts: List[str] = []
    while True:
        if isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Subscript):
            key = node.slice
            parts.append(f"[{key.value!r}]" if isinstance(key, ast.Constant) else "[?]")
            node = node.value
        elif isinstance(node, ast.Name):
            parts.append(node.id)
            return tuple(reversed(parts))
        else:
            return None


def _text(path: Tuple[str, ...]) -> str:
    out = path[0]
    for part in path[1:]:
        out += part if part.startswith("[") else "." + part
    return out


def _related(a: Tuple[str, ...], b: Tuple[str, ...]) -> bool:
    """One path is a prefix of the other (a ``[?]`` matches any key)."""
    for x, y in zip(a, b):
        if x != y and "[?]" not in (x, y):
            return False
    return True


def _is_concat(value: Optional[ast.AST], target: ast.AST) -> bool:
    """``X + [e]`` where ``X`` is the very expression assigned to (same text, so the same key)."""
    return (isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add)
            and isinstance(value.right, ast.List) and ast.unparse(value.left) == ast.unparse(target))


# -- one loop -----------------------------------------------------------------------------------
def _site_of(call: ast.Call, method: str) -> Tuple[str, str]:
    """(kind, target) of a managed call."""
    first: Optional[ast.AST] = call.args[0] if call.args else None
    if first is None:
        for k in call.keywords:
            if k.arg in ("agent_name", "service_name", "name"):
                first = k.value
    if method == "execute":
        return "service", ast.unparse(call.func.value) if isinstance(call.func, ast.Attribute) else "?"
    kind_const = "service" if method == "call" else "agent"
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        return kind_const, first.value
    return ("dynamic" if method == "send" else "service"), (ast.unparse(first) if first is not None else "?")


class _Loop:
    def __init__(self, stmt: ast.For, index: int, function: ast.AST, methods: Dict[str, ast.AST],
                 reducers: Optional[Set[str]] = None) -> None:
        self.stmt, self.index, self.function, self.methods = stmt, index, function, methods
        self.reducers = reducers or set()               # module-level functions declared @reduction
        self.report = LoopReport(line=stmt.lineno, end_line=stmt.end_lineno or stmt.lineno,
                                 index=index, iterable=ast.unparse(stmt.iter), node=stmt)

    # shape and constructs ------------------------------------------------------------------
    def shape(self) -> None:
        s = self.stmt
        if s.orelse:
            raise _Refuse("the loop has an else clause")
        targets: List[str] = []
        for n in ast.walk(s.target):
            if isinstance(n, ast.Name):
                targets.append(n.id)
            elif not isinstance(n, (ast.Tuple, ast.List, ast.Store, ast.Load)):
                raise _Refuse("the loop variable is not a plain name or a tuple of names")
        if isinstance(s.target, (ast.Attribute, ast.Subscript)):
            raise _Refuse("the loop variable is not a plain name or a tuple of names")
        self.report.targets = targets
        if isinstance(s.iter, ast.GeneratorExp) or any(
                isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await)) for n in ast.walk(s.iter)):
            raise _Refuse("the iterable is a generator or awaits")

    def constructs(self) -> None:
        body = self.stmt.body

        def visit(node: ast.AST, in_inner: bool, call_arg: bool) -> None:
            if isinstance(node, _SCOPES):
                raise _Refuse(f"the body defines a nested {type(node).__name__.replace('Def', '').lower()}"
                              " (it could run after the iteration)")
            if isinstance(node, ast.Return):
                raise _Refuse("the body has a return")
            if isinstance(node, ast.Break) and not in_inner:
                raise _Refuse("the body has a break")
            if isinstance(node, ast.Continue) and not in_inner:
                self.report.has_continue = True
            if isinstance(node, (ast.Yield, ast.YieldFrom)):
                raise _Refuse("the body yields")
            if isinstance(node, (ast.Await, ast.AsyncFor, ast.AsyncWith)):
                raise _Refuse("the body awaits")
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                raise _Refuse("the body declares global or nonlocal names")
            if hasattr(ast, "Match") and isinstance(node, ast.Match):
                raise _Refuse("the body has a match statement")
            if isinstance(node, ast.GeneratorExp) and not call_arg:
                raise _Refuse("the body builds a lazy generator that could outlive the iteration")
            if isinstance(node, ast.Name) and node.id == "__class__":
                raise _Refuse("__class__ does not work in the generated function")
            if isinstance(node, ast.Call):
                self.call_rules(node)
            inner = in_inner or isinstance(node, _LOOPS)
            for child in ast.iter_child_nodes(node):
                visit(child, inner, isinstance(node, ast.Call) and isinstance(child, ast.GeneratorExp))
        for stmt in body:
            visit(stmt, False, False)

    def call_rules(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in UNMODELLED_CALLS:
                raise _Refuse(f"{func.id}() can see or change any name")
            if func.id == "super" and not node.args:
                raise _Refuse("super() without arguments does not work in the generated function")
            if func.id in EFFECT_BUILTINS:
                raise _Refuse(f"{func.id}() has an effect whose order would change")
        elif isinstance(func, ast.Attribute):
            if func.attr in MEMORY_INSPECTION:
                raise _Refuse(f".{func.attr}() reads or changes the memory the calls use")
            if func.attr in NOT_IN_LOOPS:
                raise _Refuse(f"{func.attr} is not started early")
            if func.attr in EFFECT_METHODS:
                raise _Refuse(f".{func.attr}() has an effect whose order would change")
            root = _path(func.value)
            if root and root[0] in ORDER_MODULES:
                raise _Refuse(f"{root[0]} gives a different sequence when the order changes")

    # sets and reads ---------------------------------------------------------------------------
    def names(self) -> Set[str]:
        """The iteration-local names: the loop variables and every name set in the body."""
        loads: List[Tuple[str, int]] = []
        stores: Set[str] = set()
        for stmt in self.stmt.body:
            _names_of(stmt, loads, stores)
        # a name changed only by ``name += ...`` is not set here: it is a write to what exists
        # before the loop (a reduction, or refused by ``writes``)
        aug = {n.target.id for stmt in self.stmt.body for n in ast.walk(stmt)
               if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name)}
        if aug:
            aug_nodes = {id(n.target) for stmt in self.stmt.body for n in ast.walk(stmt)
                         if isinstance(n, ast.AugAssign)}
            real = {n.id for stmt in self.stmt.body for n in ast.walk(stmt)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                    and id(n) not in aug_nodes}
            stores = (stores - aug) | (aug & real)
        local = stores | set(self.report.targets)
        # a name the function's nested functions use cannot move into a closure
        escaping: Set[str] = set()
        for n in ast.walk(self.function):
            if n is not self.function and isinstance(n, _SCOPES):
                escaping |= {m.id for m in ast.walk(n) if isinstance(m, ast.Name)}
        clash = sorted(local & escaping)
        if clash:
            raise _Refuse(f"{clash[0]} is set in the loop and used by a nested function")
        self.report.locals = sorted(local - set(self.report.targets))
        return local

    def carried(self, local: Set[str]) -> None:
        flagged: Dict[str, int] = {}
        _flow(self.stmt.body, set(self.report.targets), local, flagged)
        if flagged:
            name, line = sorted(flagged.items(), key=lambda kv: kv[1])[0]
            raise _Refuse(f"{name} is read at line {line} before it is set in the same iteration "
                          "(an earlier iteration may have set it: loop-carried)")
        after: Dict[str, int] = {}
        _flow(self.function.body[self.index + 1:], set(), local, after)
        if after:
            name, line = sorted(after.items(), key=lambda kv: kv[1])[0]
            raise _Refuse(f"{name} is set in the loop and read at line {line} after it "
                          "(it would hold the last iteration's value)")

    # writes to what exists before the loop -------------------------------------------------------
    def writes(self, local: Set[str]) -> None:
        reductions: Dict[Tuple[str, ...], Tuple[str, int]] = {}
        own: Set[int] = set()            # nodes of reduction statements that belong to the reduction

        def shared(path: Optional[Tuple[str, ...]]) -> bool:
            return path is not None and path[0] not in local

        def reduce(path: Tuple[str, ...], kind: str, line: int, nodes: List[ast.AST],
                   stmt: ast.AST) -> None:
            known = reductions.get(path)
            if known and known[0] != kind and not {known[0], kind} <= LIST_KINDS \
                    and not {known[0], kind} <= SET_KINDS:
                raise _Refuse(f"{_text(path)} is changed in two ways ({known[0]} and {kind})")
            reductions.setdefault(path, (kind, line))
            self.report.reductions.append(Reduction(line, kind, _text(path), stmt))
            for n in nodes:
                own.update(id(m) for m in ast.walk(n))

        statements = {id(n.value): n for stmt in self.stmt.body for n in ast.walk(stmt)
                      if isinstance(n, ast.Expr)}          # call -> the statement it is
        handled: Set[int] = set()
        for statement in statements.values():              # D.setdefault(k, []).append(e)
            call = statement.value
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)):
                continue
            inner = call.func.value
            if (call.func.attr == "append" and len(call.args) == 1
                    and not call.keywords and isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Attribute) and inner.func.attr == "setdefault"
                    and len(inner.args) == 2 and not inner.keywords):
                p = _path(inner.func.value)
                if shared(p):
                    reduce(p, "setdefault_append", call.lineno, [call.func], statement)
                    handled.update((id(call), id(inner)))
        for stmt in self.stmt.body:
            for n in ast.walk(stmt):
                if id(n) in handled:
                    continue
                if isinstance(n, ast.Call) and self.declared_call(n) is not None:
                    name = self.declared_call(n)
                    statement = statements.get(id(n))
                    if statement is None:
                        raise _Refuse(f"{name}() is declared @reduction and its result is used")
                    if any(isinstance(a, ast.Starred) for a in n.args) or any(
                            k.arg is None for k in n.keywords):
                        raise _Refuse(f"{name}() is declared @reduction and is called with * or **")
                    self.report.reductions.append(Reduction(n.lineno, "call", name, statement))
                    own.add(id(n.func))
                    note = (f"{name}() is declared @reduction: it runs once the iteration is done, in "
                            "iteration order, and is assumed to read nothing the loop's other iterations "
                            "write and to change nothing the body reads")
                    if note not in self.report.assumptions:
                        self.report.assumptions.append(note)
                    continue
                if isinstance(n, ast.Assign) or isinstance(n, ast.AnnAssign):
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                    value = n.value
                    if len(targets) > 1 and any(isinstance(t, (ast.Subscript, ast.Attribute))
                                                and shared(_path(t)) for t in targets):
                        raise _Refuse("the body assigns to a value that exists before the loop in "
                                      "a chained assignment")
                    for target in targets:
                        for t in ([target] if not isinstance(target, (ast.Tuple, ast.List))
                                  else list(ast.walk(target))):
                            if isinstance(t, ast.Attribute):
                                if shared(_path(t)):
                                    raise _Refuse(f"the body sets {_text(_path(t) or ('?',))}, "
                                                  "which exists before the loop")
                            elif isinstance(t, ast.Subscript):
                                p = _path(t)
                                if p is None:
                                    raise _Refuse("the body assigns into a value it cannot name")
                                if not shared(p):
                                    continue
                                container = _path(t.value)
                                if container is None:
                                    raise _Refuse("the body assigns into a value it cannot name")
                                if isinstance(target, (ast.Tuple, ast.List)):
                                    raise _Refuse(f"the body assigns {_text(p)} in a tuple assignment")
                                if isinstance(n, ast.AnnAssign):
                                    raise _Refuse(f"the body assigns {_text(p)} with an annotation")
                                if _is_concat(value, t):
                                    reduce(p, "concat", n.lineno, [t, value.left], n)
                                else:
                                    reduce(container, "item", n.lineno, [t], n)
                elif isinstance(n, ast.AugAssign):
                    p = _path(n.target)
                    if shared(p):
                        plain = isinstance(n.target, (ast.Name, ast.Attribute, ast.Subscript))
                        if isinstance(n.op, ast.Add) and isinstance(n.value, ast.List) and plain:
                            reduce(p, "concat", n.lineno, [n.target], n)
                        elif isinstance(n.op, ast.BitOr) and plain:
                            reduce(p, "ior", n.lineno, [n.target], n)
                        elif isinstance(n.op, (ast.Add, ast.Sub)) \
                                and isinstance(n.target, (ast.Attribute, ast.Subscript)):
                            reduce(p, "aug", n.lineno, [n.target], n)
                        elif isinstance(n.target, ast.Name):
                            raise _Refuse(f"the body changes the name {_text(p)} with an augmented "
                                          "assignment: a name that exists before the loop cannot be "
                                          "updated from the generated function (keep the total in an "
                                          "attribute, `self.total += e`, or an entry, `totals[k] += e`)")
                        else:
                            raise _Refuse(f"the body changes {_text(p)} with an augmented assignment "
                                          "that is not `+= [e]`, `|= e`, or `+=`/`-=` of a number on an "
                                          "attribute or an entry")
                elif isinstance(n, ast.Delete):
                    for t in n.targets:
                        p = _path(t)
                        if shared(p) and not isinstance(t, ast.Name):
                            raise _Refuse(f"the body deletes from {_text(p)}")
                elif isinstance(n, ast.Call):
                    func = n.func
                    if isinstance(func, ast.Attribute) and func.attr in MUTATORS:
                        p = _path(func.value)
                        if p is None:
                            continue
                        if shared(p):
                            if func.attr in METHOD_KINDS and len(n.args) == 1 and not n.keywords \
                                    and not isinstance(n.args[0], ast.Starred):
                                statement = statements.get(id(n))
                                if statement is None:
                                    raise _Refuse(f"{_text(p)}.{func.attr}() is used as a value")
                                reduce(p, func.attr, n.lineno, [func], statement)
                            else:
                                raise _Refuse(f"{_text(p)}.{func.attr}() changes something that "
                                              "exists before the loop (the reductions are .append, "
                                              ".extend, .add and .update with one argument, and "
                                              ".setdefault(k, ..).append(e))")
                    elif isinstance(func, ast.Name) and func.id in MUTATING_BUILTINS:
                        for a in n.args[:1]:
                            p = _path(a)
                            if shared(p):
                                raise _Refuse(f"{func.id}({_text(p)}) changes something that "
                                              "exists before the loop")
        self.reductions = reductions
        self.own = own

    def reduction_reads(self) -> None:
        """A reduction target is read nowhere else in the body, and is not the iterable."""
        if not self.reductions:
            return
        iter_names = {n.id for n in ast.walk(self.stmt.iter) if isinstance(n, ast.Name)}
        for path in self.reductions:
            if path[0] in iter_names:
                raise _Refuse(f"{_text(path)} is changed by the body and is also what the loop iterates")
        parents: Dict[int, ast.AST] = {}
        for stmt in self.stmt.body:
            for n in ast.walk(stmt):
                for child in ast.iter_child_nodes(n):
                    parents[id(child)] = n
        for stmt in self.stmt.body:
            for n in ast.walk(stmt):
                if not isinstance(n, (ast.Name, ast.Attribute, ast.Subscript)) or id(n) in self.own:
                    continue
                parent = parents.get(id(n))
                if isinstance(parent, (ast.Attribute, ast.Subscript)) and parent.value is n:
                    continue                  # not the longest chain
                p = _path(n)
                if p is None:
                    continue
                for target in self.reductions:
                    if len(p) == 1 and len(target) > 1:
                        if p[0] == target[0]:
                            note = (f"{p[0]} is passed on or used while {_text(target)} is changed; "
                                    f"what receives it is assumed not to read {_text(target)}")
                            if note not in self.report.assumptions:
                                self.report.assumptions.append(note)
                        continue
                    if _related(p, target):
                        raise _Refuse(f"{_text(target)} is changed by the body and read at line "
                                      f"{n.lineno} ({_text(p)})")

    def declared_call(self, node: ast.Call) -> Optional[str]:
        """The name of the function when ``node`` calls one declared ``@reduction`` (a function of the
        module, or a method of this class through ``self``), else ``None``."""
        func = node.func
        if isinstance(func, ast.Name) and func.id in self.reducers:
            return func.id
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) \
                and func.value.id == "self" and "self" not in self.report.locals:
            method = self.methods.get(func.attr)
            if method is not None and declared_reduction(method):
                return f"self.{func.attr}"
        return None

    # self.method(...) -------------------------------------------------------------------------------
    def self_calls(self, local: Set[str]) -> None:
        for stmt in self.stmt.body:
            for n in ast.walk(stmt):
                if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
                    continue
                if _managed_call(n) or n.func.attr in MUTATORS or self.declared_call(n) is not None:
                    continue
                if isinstance(n.func.value, ast.Name) and n.func.value.id == "self" and "self" not in local:
                    self.check_method(n.func.attr)

    def check_method(self, name: str) -> None:
        method = self.methods.get(name)
        if method is None:
            raise _Refuse(f"self.{name}() is not a method of this class that can be checked")
        for n in ast.walk(method):
            if isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.ctx, (ast.Store, ast.Del)):
                p = _path(n)
                if p and p[0] == "self" and len(p) > 1:
                    raise _Refuse(f"self.{name}() changes {_text(p)}")
            elif isinstance(n, ast.AugAssign):
                p = _path(n.target)
                if p and p[0] == "self":
                    raise _Refuse(f"self.{name}() changes {_text(p)}")
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                func = n.func
                p = _path(func.value)
                if func.attr in MUTATORS and p and p[0] == "self":
                    raise _Refuse(f"self.{name}() changes {_text(p)} ({func.attr})")
                if func.attr in MANAGED:
                    raise _Refuse(f"self.{name}() makes a managed call")
                if isinstance(func.value, ast.Name) and func.value.id == "self" and func.attr != name:
                    raise _Refuse(f"self.{name}() calls self.{func.attr}() (not followed)")
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                raise _Refuse(f"self.{name}() declares global or nonlocal names")
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
                p = _path(n)
                if p and p[0] == "self":
                    for target in self.reductions:
                        if len(p) > 1 and _related(p, target):
                            raise _Refuse(f"self.{name}() reads {_text(p)}, which the loop changes")

    # sites -----------------------------------------------------------------------------------------
    def sites(self) -> None:
        found: List[LoopSite] = []

        def visit(node: ast.AST, conditional: bool, repeats: bool) -> None:
            cond = conditional or isinstance(node, (ast.If, ast.Try, ast.With, ast.IfExp, ast.BoolOp))
            rep = repeats or isinstance(node, (ast.For, ast.While) + _COMPREHENSIONS)
            for child in ast.iter_child_nodes(node):
                visit(child, cond, rep)
            managed = _managed_call(node)             # after its arguments: the order they run in
            if managed:
                kind, target = _site_of(*managed)
                found.append(LoopSite(node.lineno, node.col_offset, managed[1], kind, target, 0,
                                      conditional, repeats,
                                      any(k.arg == "refs" for k in node.keywords), node))
        for stmt in self.stmt.body:
            visit(stmt, False, False)
        for position, site in enumerate(found, start=1):
            site.position = position
        self.report.sites = found

    def run(self) -> LoopReport:
        try:
            self.shape()
            self.sites()
            if not self.report.sites:
                raise _Refuse("the body has no managed call")
            self.constructs()
            local = self.names()
            self.carried(local)
            self.writes(local)
            self.reduction_reads()
            self.self_calls(local)
            self.report.eligible = True
        except _Refuse as why:
            self.report.reason = str(why)
            self.report.eligible = False
        return self.report


def _has_managed(node: ast.AST) -> bool:
    return any(_managed_call(n) for n in _walk(node, into_scopes=False))


def analyse_loops(function: ast.AST, methods: Optional[Dict[str, ast.AST]] = None,
                  reducers: Optional[Set[str]] = None) -> List[LoopReport]:
    """The loops of ``function`` that hold a managed call.  ``methods`` maps the names of the
    methods of the class ``function`` belongs to onto their nodes (``self.m()`` is checked
    against them); ``reducers`` names the functions of the module declared ``@reduction``."""
    methods = methods or {}
    reports: List[LoopReport] = []
    from motif_ai.runtime.analysis import _scan
    direct = {id(s): i for i, s in enumerate(function.body)}
    nodes = (n for stmt in function.body
             if _scan(stmt).calls and _scan(stmt).loops for n in _walk(stmt, into_scopes=False))
    for node in nodes:
        if not isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            continue
        if not _has_managed(node):
            continue
        if id(node) in direct and isinstance(node, ast.For):
            reports.append(_Loop(node, direct[id(node)], function, methods, reducers).run())
        else:
            reports.append(LoopReport(
                line=node.lineno, end_line=node.end_lineno or node.lineno, index=-1,
                reason=("a loop inside another statement is not modelled in this version"
                        if isinstance(node, ast.For) else
                        f"{type(node).__name__} is not modelled (only `for` as a statement of the "
                        "function body)"),
                iterable=ast.unparse(node.iter) if isinstance(node, (ast.For, ast.AsyncFor)) else "",
                node=node))
    # a loop inside an analysed loop's body is part of it, not a loop of its own
    inside: Set[int] = set()
    for r in reports:
        if r.index >= 0:
            inside.update(id(n) for n in ast.walk(r.node) if n is not r.node)
    reports = [r for r in reports if id(r.node) not in inside]
    reports.sort(key=lambda r: r.line)
    return reports
