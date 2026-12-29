"""Static analysis of application code for Tier S1 (spec 9.2): where a managed call could start
early and where its result is first needed.  Nothing here runs or imports the analysed code, and
nothing here changes it: the result is a report (``motif-ai explain``), and, later, the input of
the transformer.

Scope of version 1 (decided with the project owner):

* Only ``name = X.send(...)``, ``name = X.call(...)``, ``name = X.execute(...)`` and the same
  followed by ``.content``, as statements of the body of a plain ``def`` (also a method or a
  nested function).  ``send_async``, ``stream`` and ``stream_async`` are never started early.
  Every other managed call stays where it is and waits for what is pending.
* A compound statement (``if``, ``for``, ``while``) is one unit: it never starts a call early, it
  waits for what it reads, and it is a barrier if it holds a barrier construct.
* Anything that is not modelled is a barrier.  A function that cannot be modelled at all
  (``async def``, a generator) is refused whole, with the reason.

The rules, per statement in order, with ``pending`` the names whose call has started:

1. The statement is a barrier (``return``, ``raise``, ``assert``, ``try``, ``with``, ``del``,
   ``global``, ``nonlocal``, ``match``, ``yield``, ``await``, ``exec``/``eval``/``locals``/
   ``vars``/``globals``/``compile``, a call of a memory-inspection API, or a managed call that is
   not started early): wait for everything pending, then run it.
2. Otherwise it waits for each pending name it reads, rebinds, or captures in a nested function.
3. It also waits for everything if it may change an object that a pending call was given as an
   argument (a method call on it, passing it to a call, assigning into it, ``+=`` on it).  For
   ``send`` only ``refs=`` counts: its two other arguments are strings.
4. A started call is waited for at the end of the function.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

DEFERRABLE = frozenset({"send", "call", "execute"})
NOT_DEFERRABLE = frozenset({"send_async", "stream", "stream_async"})
MANAGED = DEFERRABLE | NOT_DEFERRABLE
MEMORY_INSPECTION = frozenset({"get_history", "get_memory_state", "memory_graph", "memory_health",
                               "latest_node", "dump", "remember", "clear_history",
                               "run_maintenance"})
UNMODELLED_CALLS = frozenset({"exec", "eval", "locals", "vars", "globals", "compile"})
OPT_OUT_DECORATORS = frozenset({"sequential"})

_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_COMPOUND = (ast.If, ast.For, ast.While)


@dataclass
class Site:
    """A managed call found in the source."""
    line: int
    col: int
    method: str
    target: Optional[str] = None          # the name the result is assigned to
    attribute: Optional[str] = None       # "content" for ``... .content``
    deferred: bool = False
    reason: str = ""                      # why it is not deferred
    waited_at: Optional[int] = None       # line where its result is first needed
    wait_reason: str = ""                 # "read of v", "barrier: try", "end of function", ...
    overlapped: bool = False              # another call was started while this one ran
    data_from: List[str] = field(default_factory=list)   # names holding results this call is given

    def to_dict(self) -> Dict[str, object]:
        return {k: v for k, v in self.__dict__.items() if v not in (None, "", False) or k in
                ("deferred",)}


@dataclass
class Barrier:
    line: int
    kind: str
    reason: str
    waits_for: List[str] = field(default_factory=list)


@dataclass
class Plan:
    """What the transformer does to one function: the single source of truth for the report and
    for the rewrite.  Statements are named by their index in the function body."""
    issues: Dict[int, Site] = field(default_factory=dict)          # index -> site started there
    waits: Dict[int, List[str]] = field(default_factory=dict)      # index -> names to wait for first
    end_waits: List[str] = field(default_factory=list)             # names to wait for at the end
    deps: Dict[int, List[str]] = field(default_factory=dict)       # index -> names given as results
    keeps: Set[Tuple[int, str]] = field(default_factory=set)       # (wait index, name): keep handle

    def __bool__(self) -> bool:
        return bool(self.issues)


@dataclass
class FunctionReport:
    qualname: str
    line: int
    status: str                           # "analysed", "refused" or "opted-out"
    reason: str = ""
    sites: List[Site] = field(default_factory=list)
    barriers: List[Barrier] = field(default_factory=list)
    plan: Plan = field(default_factory=Plan, repr=False, compare=False)
    loops: List[Any] = field(default_factory=list)       # loops.LoopReport, for Tier S2
    node: Optional[ast.AST] = field(default=None, repr=False, compare=False)

    @property
    def deferred(self) -> int:
        return sum(1 for s in self.sites if s.deferred)

    @property
    def overlapped(self) -> int:
        return sum(1 for s in self.sites if s.overlapped)


@dataclass
class ModuleReport:
    path: str
    functions: List[FunctionReport] = field(default_factory=list)
    module_sites: List[Site] = field(default_factory=list)
    error: str = ""

    def sites(self) -> List[Site]:
        return self.module_sites + [s for f in self.functions for s in f.sites]

    def totals(self) -> Dict[str, int]:
        sites = self.sites()
        return {"functions": len(self.functions),
                "refused": sum(1 for f in self.functions if f.status == "refused"),
                "opted_out": sum(1 for f in self.functions if f.status == "opted-out"),
                "sites": len(sites), "deferred": sum(1 for s in sites if s.deferred),
                "overlapped": sum(1 for s in sites if s.overlapped)}


# -- small helpers ------------------------------------------------------------------------------
def _walk(node: ast.AST, into_scopes: bool = True) -> Iterator[ast.AST]:
    """``ast.walk``, optionally not entering the bodies of nested functions, lambdas and classes
    (the node itself is always visited)."""
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        if not into_scopes and current is node and isinstance(node, _SCOPES):
            continue                      # a scope's own body belongs to that scope
        for child in ast.iter_child_nodes(current):
            if into_scopes or not isinstance(child, _SCOPES):
                stack.append(child)


class _Facts:
    """Everything the analysis asks of one statement, found in a single walk."""
    __slots__ = ("names", "bound", "stores", "calls", "barrier", "yields", "scope_names",
                 "declared", "loops")

    def __init__(self) -> None:
        self.names: Set[str] = set()          # every Name, nested scopes included
        self.bound: Set[str] = set()          # names bound by def, class, import, except, global
        self.stores: Set[str] = set()         # Name in a Store/Del context
        self.calls: List[Tuple[ast.Call, str]] = []     # managed calls outside nested scopes
        self.barrier = False                  # may hold a barrier construct (outside nested scopes)
        self.yields = False
        self.scope_names: Set[str] = set()    # Names inside nested functions, lambdas, classes
        self.declared: Set[str] = set()       # global / nonlocal names
        self.loops = False                    # holds a for/while loop outside nested scopes


_BARRIER_NODES = (ast.Return, ast.Raise, ast.Assert, ast.Try, ast.With, ast.AsyncWith, ast.Delete,
                  ast.Await, ast.AsyncFor)
if hasattr(ast, "TryStar"):
    _BARRIER_NODES += (ast.TryStar,)
if hasattr(ast, "Match"):
    _BARRIER_NODES += (ast.Match,)

# What _scan does at each kind of node (nodes of any other kind only have their children visited).
_NAME, _DEF, _LAMBDA, _IMPORT, _HANDLER, _DECLARE, _CALL, _YIELD, _BARRIER, _LOOP = range(1, 11)
_CODES: Dict[type, int] = {ast.Name: _NAME, ast.FunctionDef: _DEF, ast.AsyncFunctionDef: _DEF,
                           ast.ClassDef: _DEF, ast.Lambda: _LAMBDA, ast.Import: _IMPORT,
                           ast.ImportFrom: _IMPORT, ast.ExceptHandler: _HANDLER,
                           ast.Global: _DECLARE, ast.Nonlocal: _DECLARE, ast.Call: _CALL,
                           ast.Yield: _YIELD, ast.YieldFrom: _YIELD, ast.For: _LOOP,
                           ast.While: _LOOP}
_CODES.update({kind: _BARRIER for kind in _BARRIER_NODES})
_FIELDS: Dict[type, Tuple[str, ...]] = {}
_AST = ast.AST


def _scan(stmt: ast.stmt) -> _Facts:
    """The facts of ``stmt``, found in one walk and kept on the node.  ``tops`` holds the nodes
    outside every nested function, lambda and class, ``inner`` those inside one."""
    facts = getattr(stmt, "_motif_facts", None)
    if facts is not None:
        return facts
    facts = _Facts()
    names, bound, stores, scope_names = facts.names, facts.bound, facts.stores, facts.scope_names
    calls, codes, fields_of = facts.calls, _CODES, _FIELDS
    tops: List[ast.AST] = [stmt]
    inner: List[ast.AST] = []
    while tops or inner:
        top = bool(tops)
        node = tops.pop() if top else inner.pop()
        kind = type(node)
        code = codes.get(kind, 0)
        into = tops if top else inner               # where the children of this node go
        if code:
            if code == _NAME:
                names.add(node.id)
                if not top:
                    scope_names.add(node.id)
                if isinstance(node.ctx, (ast.Store, ast.Del)):
                    stores.add(node.id)
                continue
            if code == _DEF or code == _LAMBDA:
                if code == _DEF:
                    bound.add(node.name)
                into = inner                        # what is inside belongs to that scope
            elif code == _IMPORT:
                bound.update((a.asname or a.name).split(".")[0] for a in node.names)
            elif code == _HANDLER:
                if node.name:
                    bound.add(node.name)
            elif code == _DECLARE:
                bound.update(node.names)
                facts.declared.update(node.names)
                if top:
                    facts.barrier = True
            elif code == _LOOP:
                if top:
                    facts.loops = True
            elif top and node is not stmt:
                if code == _CALL:
                    func = node.func
                    if func.__class__ is ast.Attribute:
                        if func.attr in MANAGED:
                            calls.append((node, func.attr))
                        if func.attr in MEMORY_INSPECTION:
                            facts.barrier = True
                    elif func.__class__ is ast.Name and func.id in UNMODELLED_CALLS:
                        facts.barrier = True
                else:                               # a barrier construct, or a yield
                    facts.barrier = True
                    if code == _YIELD:
                        facts.yields = True
        fields = fields_of.get(kind)
        if fields is None:
            fields = fields_of[kind] = tuple(node._fields)
        for name in fields:
            value = getattr(node, name, None)
            if value.__class__ is list:
                for item in value:
                    if isinstance(item, _AST):
                        into.append(item)
            elif isinstance(value, _AST):
                into.append(value)
    try:
        stmt._motif_facts = facts
    except AttributeError:                      # pragma: no cover
        pass
    return facts


def _managed_call(node: ast.AST) -> Optional[Tuple[ast.Call, str]]:
    """``(call, method)`` if ``node`` is ``X.<managed>(...)``."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr in MANAGED:
        return node, node.func.attr
    return None


def _deferrable_assign(stmt: ast.stmt) -> Optional[Tuple[ast.Call, str, Optional[str], str]]:
    """``(call, method, attribute, target)`` for ``name = X.send(...)`` (and ``.content``)."""
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 \
            or not isinstance(stmt.targets[0], ast.Name):
        return None
    value, attribute = stmt.value, None
    if isinstance(value, ast.Attribute) and value.attr == "content":
        value, attribute = value.value, "content"
    found = _managed_call(value)
    if found is None or found[1] not in DEFERRABLE:
        return None
    call = found[0]
    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        return None                       # *args / **kwargs: not modelled
    return call, found[1], attribute, stmt.targets[0].id


def _names(node: ast.AST, ctx) -> Set[str]:
    return {n.id for n in _walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ctx)}


def _touched(stmt: ast.stmt) -> Set[str]:
    """Every name the statement reads, rebinds or deletes, nested scopes included (a closure
    that mentions a name counts as touching it where it is defined)."""
    facts = _scan(stmt)
    return facts.names | facts.bound


def _argument_names(call: ast.Call, method: str) -> Set[str]:
    """Names of the objects a started call was given and might still be reading.  ``send`` takes
    two strings (immutable, and read when the call is made), so only its ``refs`` can change
    underneath it; ``call`` and ``execute`` take anything."""
    if method == "send":
        arguments = [k.value for k in call.keywords if k.arg == "refs"]
    else:
        arguments = list(call.args) + [k.value for k in call.keywords]
    names: Set[str] = set()
    for arg in arguments:
        names |= {n.id for n in _walk(arg) if isinstance(n, ast.Name)}
    return names


def _may_change(stmt: ast.stmt, names: Set[str], exempt: Optional[ast.Call] = None) -> Optional[str]:
    """A name in ``names`` that the statement may change in place, or ``None``.  ``exempt`` is a
    managed call that is itself started early: it only reads its arguments."""
    if not names:
        return None
    for n in _walk(stmt):
        if n is exempt:
            continue
        if isinstance(n, ast.Call):
            func = n.func
            while isinstance(func, (ast.Attribute, ast.Subscript)):
                func = func.value                      # a.b.c(...) acts on a
            candidates = [func] if isinstance(func, ast.Name) else []
            candidates += [a for a in list(n.args) + [k.value for k in n.keywords]
                           if isinstance(a, ast.Name)]
            for c in candidates:
                if c.id in names:
                    return c.id
        elif isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.ctx, (ast.Store, ast.Del)):
            base = n
            while isinstance(base, (ast.Attribute, ast.Subscript)):
                base = base.value
            if isinstance(base, ast.Name) and base.id in names:
                return base.id
        elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id in names:
            return n.target.id
    return None


def _stores(stmt: ast.stmt) -> Set[str]:
    """Every name the statement may bind, rebind or delete (nested scopes included: more than
    needed is safe)."""
    facts = _scan(stmt)
    return facts.stores | facts.bound


def _bare_argument_names(call: ast.Call) -> List[str]:
    """Names given to the call as themselves: ``f(a)``, ``f(k=a)``, ``refs=[a, b]``.  A value
    derived from a name (``a + "x"``, ``g(a)``, an f-string) is not the result of that call."""
    found: List[str] = []

    def take(node: ast.AST) -> None:
        if isinstance(node, ast.Name) and node.id not in found:
            found.append(node.id)
        elif isinstance(node, (ast.List, ast.Tuple)):
            for element in node.elts:
                take(element)
    for arg in call.args:
        take(arg)
    for keyword in call.keywords:
        take(keyword.value)
    return found


def _barrier_kind(stmt: ast.stmt) -> Optional[Tuple[str, str]]:
    """``(kind, reason)`` if the statement is a barrier by itself."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None                       # defining a function runs none of its body
    if isinstance(stmt, ast.ClassDef):
        return "unmodelled", "a class body runs where it is defined"
    simple = {ast.Return: "return", ast.Raise: "raise", ast.Assert: "assert", ast.Try: "try",
              ast.With: "with", ast.AsyncWith: "with", ast.Delete: "del", ast.Global: "global",
              ast.Nonlocal: "nonlocal"}
    for node_type, kind in simple.items():
        if isinstance(stmt, node_type):
            return kind, f"{kind} ends or changes what may be pending"
    if hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar):
        return "try", "try ends or changes what may be pending"
    if hasattr(ast, "Match") and isinstance(stmt, ast.Match):
        return "unmodelled", "match statement is not modelled"
    if not _scan(stmt).barrier:
        return None                       # the common case, found without a second walk
    for n in _walk(stmt, into_scopes=False):
        if n is stmt:
            continue
        for node_type, kind in simple.items():
            if isinstance(n, node_type):
                return kind, f"{kind} inside the statement"
        if hasattr(ast, "TryStar") and isinstance(n, ast.TryStar):
            return "try", "try inside the statement"
        if hasattr(ast, "Match") and isinstance(n, ast.Match):
            return "unmodelled", "match statement is not modelled"
        if isinstance(n, (ast.Yield, ast.YieldFrom)):
            return "yield", "yield inside the statement"
        if isinstance(n, (ast.Await, ast.AsyncFor)):
            return "await", "await inside the statement"
    for n in _walk(stmt, into_scopes=False):
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id in UNMODELLED_CALLS:
                return "unmodelled", f"{n.func.id}() can see or change any name"
            if isinstance(n.func, ast.Attribute) and n.func.attr in MEMORY_INSPECTION:
                return "memory-inspection", f".{n.func.attr}() reads or changes the memory a " \
                                            "pending call is using"
    return None


def _is_opted_out(node: ast.AST) -> bool:
    for decorator in getattr(node, "decorator_list", []):
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None)
        if name in OPT_OUT_DECORATORS:
            return True
    return False


def _escaping_names(node: ast.AST) -> Set[str]:
    """Names a started call must never be hidden behind a handle for: those used by a nested
    function, lambda or class (they can run while the call is pending, from anywhere) and those
    declared ``global`` or ``nonlocal`` (other code can see them)."""
    names: Set[str] = set()
    for stmt in node.body:
        facts = _scan(stmt)
        names |= facts.scope_names
        names |= facts.declared
    return names


# -- one function -------------------------------------------------------------------------------
class _Pending:
    __slots__ = ("site", "args")

    def __init__(self, site: Site, args: Set[str]) -> None:
        self.site, self.args = site, args


def _analyse_function(node: ast.AST, qualname: str,
                      methods: Optional[Dict[str, ast.AST]] = None,
                      reducers: Optional[Set[str]] = None) -> FunctionReport:
    report = FunctionReport(qualname=qualname, line=node.lineno, status="analysed")
    if _is_opted_out(node):
        report.status, report.reason = "opted-out", "decorated with @sequential"
    elif isinstance(node, ast.AsyncFunctionDef):
        report.status, report.reason = "refused", "async function (not transformed in this version)"
    elif any(_scan(stmt).yields for stmt in node.body):
        report.status, report.reason = "refused", "generator function"
    if report.status != "analysed":
        for stmt in node.body:                       # still report where the calls are
            for n in _walk(stmt, into_scopes=False):
                found = _managed_call(n)
                if found:
                    report.sites.append(Site(n.lineno, n.col_offset, found[1], reason=report.reason))
        return report

    pending: Dict[str, _Pending] = {}
    origins: Dict[str, List[Any]] = {}     # name -> [site, index of the wait that gave its value]
    plan = report.plan
    report.node = node
    escaping = _escaping_names(node)
    index = 0                                        # body index of the statement being read

    def settle(name: str, line: int, why: str) -> None:
        item = pending.pop(name)
        item.site.waited_at, item.site.wait_reason = line, why
        if name in origins and origins[name][0] is item.site:
            origins[name][1] = index
        waits = plan.waits.setdefault(index, [])
        if name not in waits:
            waits.append(name)

    def settle_all(line: int, why: str) -> List[str]:
        names = list(pending)
        for name in names:
            settle(name, line, why)
        return names

    for index, stmt in enumerate(node.body):
        barrier = _barrier_kind(stmt)
        assign = None if barrier else _deferrable_assign(stmt)
        hidden = ""
        if assign is not None and assign[3] in escaping:
            assign, hidden = None, (f"{stmt.targets[0].id} is used by a nested function or is "
                                    "global/nonlocal")
        calls = _scan(stmt).calls
        line = stmt.lineno
        if barrier is None and assign is None and calls:
            kinds = ", ".join(sorted({m for _, m in calls}))
            nested = isinstance(stmt, _COMPOUND)
            why = ("inside a compound statement" if nested
                   else hidden or "not a plain `name = call` assignment")
            for call, method in calls:
                report.sites.append(Site(call.lineno, call.col_offset, method,
                                         reason=f"{method}: {why}" if method in DEFERRABLE
                                         else f"{method} is not started early"))
            barrier = ("managed-call", f"{kinds} call that is not started early: it runs where it "
                                       "is, after the pending calls")
        elif barrier is not None:
            for call, method in calls:
                report.sites.append(Site(call.lineno, call.col_offset, method,
                                         reason=f"{method}: in a statement that is a barrier "
                                                f"({barrier[0]})"))
        if barrier is not None:
            waited = settle_all(line, f"barrier: {barrier[0]}")
            report.barriers.append(Barrier(line, barrier[0], barrier[1], waited))
            for name in _stores(stmt):
                origins.pop(name, None)
            continue
        touched = _touched(stmt)
        for name in [n for n in pending if n in touched]:
            settle(name, line, f"read of {name}")
        changed = _may_change(stmt, set().union(*[p.args for p in pending.values()])
                              if pending else set(), assign[0] if assign else None)
        if changed:
            waited = settle_all(line, f"{changed} may change while a call uses it")
            report.barriers.append(Barrier(line, "mutation", f"{changed} is an argument of a "
                                           "pending call and may change here", waited))
        given: List[str] = []
        origins_wait: Dict[str, int] = {}
        if assign is not None:                 # results of earlier calls this one is given
            given = [n for n in _bare_argument_names(assign[0])
                     if n in origins and origins[n][1] is not None]
            origins_wait = {n: origins[n][1] for n in given}
        for name in _stores(stmt):             # a name rebound here no longer holds a result
            origins.pop(name, None)
        if assign is not None:
            call, method, attribute, target = assign
            for other in pending.values():
                other.site.overlapped = True
            site = Site(call.lineno, call.col_offset, method, target=target, attribute=attribute,
                        deferred=True)
            if pending:
                site.overlapped = True
            report.sites.append(site)
            plan.issues[index] = site
            pending[target] = _Pending(site, _argument_names(call, method))
            origins[target] = [site, None]
            if given:
                site.data_from = list(given)
                plan.deps[index] = list(given)
                for name in given:
                    plan.keeps.add((origins_wait[name], name))
    end = node.end_lineno or node.lineno
    index = len(node.body)
    plan.end_waits = settle_all(end, "end of function")
    plan.waits.pop(index, None)
    from motif_ai.runtime.loops import analyse_loops
    report.loops = analyse_loops(node, methods, reducers)
    return report


# -- one module ---------------------------------------------------------------------------------
def analyse_source(source: str, path: str = "<string>") -> ModuleReport:
    """Analyse Python ``source``.  Never raises: a file that cannot be parsed is reported."""
    report = ModuleReport(path=path)
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as exc:
        report.error = f"{type(exc).__name__}: {exc}"
        return report
    return analyse_tree(tree, path)


def analyse_tree(tree: ast.Module, path: str = "<string>") -> ModuleReport:
    """Analyse an already parsed module.  Each function report keeps its node and its plan, so
    the transformer rewrites exactly what the report describes."""
    report = ModuleReport(path=path)
    from motif_ai.runtime.loops import declared_reduction
    reducers = {s.name for s in tree.body
                if isinstance(s, ast.FunctionDef) and declared_reduction(s)}

    def visit(body: List[ast.stmt], prefix: str, methods: Optional[Dict[str, ast.AST]] = None) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{stmt.name}"
                report.functions.append(_analyse_function(stmt, name, methods, reducers))
                visit(stmt.body, f"{name}.<locals>.", methods)
            elif isinstance(stmt, ast.ClassDef):
                visit(stmt.body, f"{prefix}{stmt.name}.",
                      {s.name: s for s in stmt.body if isinstance(s, ast.FunctionDef)})
            else:
                for child in ast.iter_child_nodes(stmt):      # defs inside if/try/with blocks
                    if isinstance(child, ast.stmt):
                        visit([child], prefix, methods)

    def module_level_sites(body: List[ast.stmt]) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(stmt, ast.ClassDef):
                module_level_sites(stmt.body)
                continue
            for n in _walk(stmt, into_scopes=False):
                found = _managed_call(n)
                if found:
                    report.module_sites.append(Site(n.lineno, n.col_offset, found[1],
                                                    reason="module-level code is not transformed"))

    visit(tree.body, "")
    module_level_sites(tree.body)
    report.functions.sort(key=lambda f: f.line)
    return report


def analyse_file(path: str) -> ModuleReport:
    try:
        with open(path, "rb") as handle:
            data = handle.read()
        source = data.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return ModuleReport(path=path, error=f"{type(exc).__name__}: {exc}")
    return analyse_source(source, path)


SKIP_DIRS = frozenset({"__pycache__", "site-packages", "node_modules", "build", "dist"})


def python_files(path: str) -> List[str]:
    """A file, or the ``.py`` files under a folder, leaving out hidden folders, virtualenvs
    (a folder with ``pyvenv.cfg``), ``site-packages`` and build output."""
    if os.path.isfile(path):
        return [path]
    found: List[str] = []
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")
                         and not os.path.exists(os.path.join(root, d, "pyvenv.cfg"))
                         and not d.endswith(".egg-info"))
        found.extend(os.path.join(root, f) for f in sorted(files) if f.endswith(".py"))
    return found
