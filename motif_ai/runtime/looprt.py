"""Tier S2 at run time (spec 9.3): the iterations of a loop run at the same time, and the program
cannot tell.  Transformed code calls ``rt.loop(items, body, sites)``; ``body(item, ctx)`` is the
loop body, every managed call in it goes through ``ctx.issue`` and every write to something that
exists before the loop through ``ctx.reduce`` (analysis: ``runtime/loops.py``).

* **Iterations** run on the ``motif-loop`` pool, at most ``window`` at a time, each in a copy of
  the caller's context.  A call made by an iteration is made in that iteration's thread.
* **Calls** (``ctx.issue``) pass a gate that, in one step under the loop's lock, waits until the
  ordering rule allows the call (``runtime/ordering.py``), takes the call's place in the agent's
  queue, takes ``issue_seq`` and publishes how far the iteration has got.  Calls to one agent are
  thus queued in iteration order.  A call that has effects (an effect-marked agent, a service
  declared ``effects=True``), a call that cannot be classified, and a call by or to an agent that
  reads through graph search, wait until every earlier iteration has finished.  The lowest
  unfinished iteration is never held back.
* **Reductions** (``ctx.reduce(fn, *args)``) are buffered per iteration and committed by the
  calling thread in iteration order, so what the program sees afterwards is what a sequential
  run gives.
* **Failure** (spec 9.5 at iteration level): later iterations stop at their next gate (their
  buffered reductions are dropped), iterations before the failing one finish and commit, the
  failing iteration commits what it had done before it failed, and the earliest failure is raised
  when the loop ends, the others attached as notes.  Exceptions that are not ``Exception``
  (``SystemExit`` ...) are raised in the calling thread the same way.

When the runtime is off, ``runtime.loops`` is off, agent queues are off, the loop is entered from a
worker or an agent's turn, the iterable is not a plain one, or there is only one item, the body
runs in order on the calling thread with the same ``ctx``: the same result, no overlap.
"""

from __future__ import annotations

import contextvars
import threading
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from motif_ai.core import provenance_sink
from motif_ai.core.agent_fifo import _inside, agent_fifo_settings, reserve_turn
from motif_ai.runtime import ordering, rt
from motif_ai.runtime.ordering import ANY, Earlier, Gate, OrderingRuleError, SiteInfo

_WAIT_S = 0.5                       # a waiting gate looks again at least this often


class _Aborted(BaseException):
    """An iteration stopped at a gate because an earlier iteration failed (not an error)."""


# -- which iterables are run at once -----------------------------------------------------------
_SAFE_ITERATORS = tuple({type(iter([])), type(iter(())), type(iter(range(0))), type(iter({}.keys())),
                         type(iter({}.values())), type(iter({}.items())), type(iter(reversed([])))})
_SAFE_VIEWS = (list, tuple, range, type({}.keys()), type({}.values()), type({}.items()))


def _plain(items: Any, depth: int = 0) -> bool:
    """A list, tuple, ``range``, dict view, or ``enumerate``/``zip`` of those (not yet started):
    reading it all first changes nothing."""
    if isinstance(items, _SAFE_VIEWS):
        return True
    if depth < 3 and isinstance(items, (enumerate, zip)):
        try:
            parts = items.__reduce__()[1]
        except Exception:                                   # noqa: BLE001
            return False
        sources = parts if isinstance(items, zip) else parts[:1]
        return bool(sources) and all(isinstance(p, _SAFE_ITERATORS) or _plain(p, depth + 1)
                                     for p in sources)
    return False


# -- the loop ----------------------------------------------------------------------------------
class _Iteration:
    __slots__ = ("index", "position", "finished", "error", "aborted", "reductions", "done",
                 "inflight", "sink", "scope", "started", "handle")

    def __init__(self, index: int) -> None:
        self.index = index
        self.position = 0                    # last site started
        self.finished = False
        self.error: Optional[BaseException] = None
        self.aborted = False
        self.reductions: List[Tuple[Callable[..., Any], tuple]] = []
        self.done = threading.Event()
        self.inflight: Optional[Tuple[str, FrozenSet[str]]] = None     # (agent, names it reads)
        self.sink = None                     # recorder ticket of the call in flight
        self.scope = rt._Scope()
        self.started = False
        self.handle: Any = None              # the call in flight, to cancel it if it is still queued


class _Loop:
    def __init__(self, count: int, sites: Tuple[SiteInfo, ...], rule: Any) -> None:
        self.cv = threading.Condition()
        self.its = [_Iteration(i) for i in range(count)]
        self.sites = sites
        self.rule = rule
        self.failed_min: Optional[int] = None      # lowest index of an iteration that failed
        self.low = 0                               # lowest unfinished iteration
        self.turns: Dict[Tuple[int, str], List[int]] = {}   # service -> [next ticket, being served]
        self._graph: Dict[int, FrozenSet[str]] = {}
        self._views: Dict[int, Tuple[SiteInfo, ...]] = {}

    # called with the lock held ----------------------------------------------------------------
    def check_abort(self, it: _Iteration) -> None:
        if self.failed_min is not None and it.index > self.failed_min:
            it.aborted = True
            raise _Aborted()

    def advance_low(self) -> None:
        while self.low < len(self.its) and self.its[self.low].finished:
            self.low += 1

    def graph_agents(self, workflow: Any) -> FrozenSet[str]:
        """The agents of ``workflow`` that read the whole graph (search scope ``graph``)."""
        key = id(workflow)
        found = self._graph.get(key)
        if found is None:
            names = set()
            for name, state in getattr(workflow, "agent_states", {}).items():
                memory = getattr(state, "memory", None)
                if memory is not None and getattr(memory.config, "search_scope", "agent") == "graph":
                    names.add(name)
            found = self._graph[key] = frozenset(names)
        return found

    def sites_for(self, workflow: Any) -> Tuple[SiteInfo, ...]:
        """The sites with ``reads`` filled in: a call of a graph-search agent reads everything."""
        key = id(workflow)
        view = self._views.get(key)
        if view is None:
            graph = self.graph_agents(workflow)
            view = tuple(
                s if (s.reads or s.kind != "agent" or not graph
                      or not (s.target == ANY or s.target in graph))
                else SiteInfo(s.position, s.kind, s.target, s.repeats, True, s.limit)
                for s in self.sites)
            self._views[key] = view
        return view

    def conflicting_inflight(self, it: _Iteration, name: Optional[str], reads: FrozenSet[str]) -> bool:
        """An earlier iteration has a call in flight on an agent this call reads, or that reads
        this call's agent (spec 9.1)."""
        for other in self.its[:it.index]:
            flight = other.inflight
            if flight is None or flight[0] == name:
                continue                           # the same agent is ordered by its queue
            if flight[0] in reads or ANY in reads:
                return True
            if name is not None and (name in flight[1] or ANY in flight[1]):
                return True
        return False

    def fail(self, it: _Iteration) -> None:
        with self.cv:
            if self.failed_min is None or it.index < self.failed_min:
                self.failed_min = it.index
            queued = []
            for later in self.its[it.index + 1:]:
                if later.sink is not None:
                    later.sink.after_failure = True      # a call still running past the failure
                handle = later.handle
                if handle is not None:
                    with handle.scope.lock:
                        if handle.state == "queued":     # not started: it will not be
                            handle.state = "cancelled"
                            queued.append(handle)
            self.cv.notify_all()
        for handle in queued:
            if handle.ticket is not None:
                handle.ticket.cancel()

    def finish(self, it: _Iteration) -> None:
        with self.cv:
            it.finished = True
            self.advance_low()
            self.cv.notify_all()


class _Ctx:
    """What the body of one iteration is given."""

    __slots__ = ("loop", "it")

    def __init__(self, loop: _Loop, it: _Iteration) -> None:
        self.loop, self.it = loop, it

    def reduce(self, fn: Callable[..., Any], *args: Any) -> None:
        """Do ``fn(*args)`` to something that exists before the loop, in iteration order."""
        self.it.reductions.append((fn, args))

    def issue(self, position: int, target: Any, method: str, attribute: Optional[str],
              args: tuple, kwargs: dict, deps: tuple = ()) -> Any:
        """Make ``target.method(*args, **kwargs)[.attribute]`` and return its value, when the
        ordering allows."""
        loop, it = self.loop, self.it
        plan = rt._classify(target, method, args, kwargs)
        if plan is not None and plan.kind == "send" and not agent_fifo_settings()["enabled"]:
            plan = None
        if plan is None:                           # unclassified: after every earlier iteration
            self._enter(position, lambda: False, None)
            return rt._direct(target, method, attribute, args, kwargs).value
        workflow = plan.workflow
        name = plan.name if plan.kind == "send" else None
        everything = any(isinstance(r, tuple) and r[0] == rt.ALL for r in plan.reads)
        names = frozenset(r[1] for r in plan.reads if isinstance(r, tuple) and r[0] == id(workflow)
                          and isinstance(r[1], str))
        if plan.effectful or everything:
            check: Callable[[], bool] = lambda: False       # only when every earlier one is done
        else:
            def check() -> bool:
                if loop.conflicting_inflight(it, name, names):
                    return False
                return self._rule(plan, position, names)
        ticket, sink, turn = self._enter(position, check, plan, name, names)
        handle = rt.Handle(it.scope, plan.agent, plan.reads)
        handle.ticket, handle.sink_ticket = ticket, sink
        it.handle = handle
        try:
            if turn is not None:                   # a service: calls to it come one at a time
                with loop.cv:                      # in iteration order, as calls to an agent do
                    while loop.turns[turn[0]][1] != turn[1]:
                        loop.cv.wait(_WAIT_S)
                    loop.check_abort(it)           # an earlier iteration failed: do not call it
            rt._run(handle, plan, attribute)
            handle.last_done = provenance_sink._last_done.get()
        finally:
            with loop.cv:
                it.inflight, it.sink, it.handle = None, None, None
                if turn is not None:
                    loop.turns[turn[0]][1] += 1
                loop.cv.notify_all()
            handle.done.set()
        if handle.error is not None:
            raise handle.error
        if handle.state == "cancelled":
            raise _Aborted()                       # an earlier iteration failed while it waited
        return handle.value

    def _rule(self, plan: Any, position: int, names: FrozenSet[str]) -> bool:
        loop, it = self.loop, self.it
        earlier = tuple(Earlier(o.index, o.position, o.finished) for o in loop.its[:it.index])
        reads = frozenset({ANY}) if (plan.kind == "send" and ANY in names) else names
        gate = Gate(it.index, position, "agent" if plan.kind == "send" else "service", plan.name,
                    reads, loop.sites_for(plan.workflow), earlier)
        try:
            return bool(loop.rule.may_issue(gate))
        except Exception as exc:                            # noqa: BLE001
            raise OrderingRuleError(f"the ordering rule failed: {type(exc).__name__}: {exc}") from exc

    def _enter(self, position: int, check: Callable[[], bool], plan: Any, name: Optional[str] = None,
               names: FrozenSet[str] = frozenset()):
        """Wait until the call may be made, then, in one step, take its place in the agent's
        queue and number it, and publish the iteration's progress."""
        loop, it = self.loop, self.it
        with loop.cv:
            while True:
                loop.check_abort(it)
                if it.index == loop.low or check():
                    break
                loop.cv.wait(_WAIT_S)
            ticket = sink = turn = None
            if plan is not None:
                ticket = reserve_turn(plan.fifo) if plan.fifo is not None else None
                sink = provenance_sink.new_issue(plan.kind, plan.workflow, plan.name)
                it.inflight, it.sink = (name or "", names), sink
                if plan.kind == "service":
                    key = (id(plan.workflow), plan.name)
                    counts = loop.turns.setdefault(key, [0, 0])
                    turn = (key, counts[0])
                    counts[0] += 1
            it.position = max(it.position, position)
            loop.cv.notify_all()
            return ticket, sink, turn


# -- running ------------------------------------------------------------------------------------
def _sequential(items: Any, body: Callable[[Any, Any], None]) -> None:
    ctx = _SequentialCtx()
    for item in items:
        body(item, ctx)


class _SequentialCtx:
    """The same interface, one iteration after another on the calling thread."""

    __slots__ = ()

    def reduce(self, fn: Callable[..., Any], *args: Any) -> None:
        fn(*args)

    def issue(self, position: int, target: Any, method: str, attribute: Optional[str],
              args: tuple, kwargs: dict, deps: tuple = ()) -> Any:
        return rt._direct(target, method, attribute, args, kwargs).value


def _normal(sites: Sequence[Sequence[Any]]) -> Tuple[SiteInfo, ...]:
    """``(position, kind, target, method, repeats, reads)`` -> ``SiteInfo``.  A site whose target is
    not known beforehand (``dynamic``, a service reached by ``execute``) is any target of its
    kind."""
    rows = []
    for position, kind, target, method, repeats, reads in sites:
        if kind == "dynamic":
            kind, target = "agent", ANY
        elif kind == "service" and method == "execute":
            target = ANY
        rows.append((int(position), kind, target, bool(repeats), bool(reads)))
    return ordering.site_limits(rows)


def run(items: Any, body: Callable[[Any, Any], None], sites: Sequence[Sequence[Any]] = ()) -> None:
    """Run ``body(item, ctx)`` for every item of ``items``: at the same time if the runtime may
    (see the module text), else in order."""
    config = rt._config
    if (not (config.enabled and config.loops) or config.loop_pool is None or rt._in_worker.get()
            or _inside.get() or not agent_fifo_settings()["enabled"] or not _plain(items)):
        return _sequential(items, body)
    items = list(items)
    if len(items) < 2:
        return _sequential(items, body)
    scope = rt._scope()
    rt._settle(scope, float("inf"))               # calls started before the loop finish first
    loop = _Loop(len(items), _normal(sites), config.rule or ordering.DefaultRule())
    slots = threading.BoundedSemaphore(config.window)
    submitted: List[_Iteration] = []
    error: Optional[BaseException] = None
    try:
        for index, item in enumerate(items):
            slots.acquire()
            with loop.cv:
                stop = loop.failed_min is not None
            if stop:
                slots.release()
                break
            it = loop.its[index]
            submitted.append(it)
            config.loop_pool.submit(_iteration, loop, it, item, body, slots,
                                    contextvars.copy_context())
        for it in submitted:                      # commit, in iteration order
            it.done.wait()
            if it.aborted:
                break
            try:
                for fn, args in it.reductions:
                    fn(*args)
            except BaseException as exc:          # noqa: BLE001
                it.error = it.error or exc
                loop.fail(it)
            if it.error is not None:
                break
    except BaseException:                         # e.g. Ctrl-C while waiting: stop the rest
        with loop.cv:
            loop.failed_min = -1
            loop.cv.notify_all()
        raise
    finally:
        for it in submitted:
            it.done.wait()
    failed = [it for it in loop.its if it.error is not None and not it.aborted]
    if failed:
        first = failed[0].error
        for other in failed[1:]:
            rt._note(first, f"also failed (iteration {other.index}): "
                            f"{type(other.error).__name__}: {other.error}")
        raise first


def _iteration(loop: _Loop, it: _Iteration, item: Any, body: Callable[[Any, Any], None],
               slots: threading.BoundedSemaphore, context: contextvars.Context) -> None:
    def go() -> None:
        rt._in_worker.set(True)
        with loop.cv:
            loop.check_abort(it)
            it.started = True
        body(item, _Ctx(loop, it))
    try:
        context.run(go)
    except _Aborted:
        it.aborted = True
    except BaseException as exc:                  # noqa: BLE001
        it.error = exc
        loop.fail(it)
    finally:
        loop.finish(it)
        slots.release()
        it.done.set()
