"""What transformed application code calls (spec 9.2, 9.5): ``rt.issue`` starts a managed call
where it is written and returns a handle, ``rt.wait`` returns its result where it is first
needed, ``rt.enter`` / ``rt.leave`` bracket a transformed function.

Nothing here is used unless the runtime turned it on with :func:`configure`; until then (and for
any target that is not a workflow or a service node) ``issue`` is the plain call and ``wait``
passes the value through, so transformed code behaves like the original.

How a call is started early:

1. The calling thread decides, in program order, everything that must stay in order: it waits
   for earlier calls that conflict with this one (a call that reads another agent's notes, spec
   9.1), takes the agent's place in the queue (``agent_fifo.reserve_turn``), and takes a number
   for the call (``issue_seq``, the order of the program).
2. A worker of the ``issue`` pool (``window`` threads; a full window makes the caller wait)
   waits for its turn in the queue and makes the call.  Calls to one agent therefore run in the
   order they were issued, calls to different agents overlap.
3. A call to an agent with effect-marked tools, or to a service declared ``effects=True``,
   completes before ``issue`` returns (FR-INF-04).
4. Code that runs inside a worker, or inside an agent's turn, calls directly: it is not started
   early again.

Failures (spec 9.5): when a call fails, calls issued later that have not started are cancelled
(recorded ``cancelled``), calls running are left to finish and recorded ``after_failure``, calls
issued from then on are cancelled too, and the earliest failure by ``issue_seq`` is raised at the
calling thread's next ``wait`` (or at the end of the function); the others are attached to it as
notes.
"""

from __future__ import annotations

import contextvars
import itertools
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from motif_ai.core import provenance_sink
from motif_ai.core.agent_fifo import (agent_fifo_settings, deferred_service, reserve_turn,
                                      ticket_turn)

DEFAULT_WINDOW = 8
ALL = "*"                          # in a read set: every agent of the workflow


class CancelledOp(RuntimeError):
    """Raised when the result of a call is asked for that never ran, because an earlier call
    failed (the failure itself is raised first, so this is only seen if that was caught)."""


# -- configuration -----------------------------------------------------------------------------
class _Config:
    def __init__(self) -> None:
        self.enabled = False
        self.window = DEFAULT_WINDOW
        self.pool: Optional[ThreadPoolExecutor] = None
        self.slots: Optional[threading.BoundedSemaphore] = None
        self.loops = False                                  # Tier S2: iterations at the same time
        self.rule: Any = None                               # the ordering rule (runtime/ordering.py)
        self.loop_pool: Optional[ThreadPoolExecutor] = None


_config = _Config()
_config_lock = threading.Lock()
_counter = itertools.count(1)
_in_worker: "contextvars.ContextVar[bool]" = contextvars.ContextVar("motif_in_issue_worker",
                                                                     default=False)
_local = threading.local()


def configure(enabled: bool = True, window: int = DEFAULT_WINDOW, loops: bool = True,
              rule: Any = None) -> None:
    """Turn early starts on or off.  Turning off waits for calls still running.  ``loops`` lets
    the iterations of eligible loops run at the same time (Tier S2) under ``rule`` (default:
    ``ordering.DefaultRule``)."""
    global _config
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be a positive integer, got {window!r}")
    with _config_lock:
        old, new = _config, _Config()
        if enabled:
            new.enabled, new.window = True, window
            new.pool = ThreadPoolExecutor(max_workers=window, thread_name_prefix="motif-issue")
            new.slots = threading.BoundedSemaphore(window)
            if loops:
                new.loops, new.rule = True, rule
                new.loop_pool = ThreadPoolExecutor(max_workers=window, thread_name_prefix="motif-loop")
        _config = new
    for pool in (old.pool, old.loop_pool):
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


def enabled() -> bool:
    return _config.enabled


# -- handles and the per-thread scope ----------------------------------------------------------
class Handle:
    """A call that was started, or ran at once, or was cancelled."""

    __slots__ = ("seq", "state", "value", "error", "raised", "done", "agent", "reads",
                 "ticket", "sink_ticket", "last_done", "scope", "slots")

    def __init__(self, scope: "_Scope", agent: Optional[Tuple[int, str]],
                 reads: FrozenSet[Any]) -> None:
        self.seq = next(_counter)
        self.state = "queued"              # queued -> running -> done, or queued -> cancelled
        self.value: Any = None
        self.error: Optional[BaseException] = None
        self.raised = False
        self.done = threading.Event()
        self.agent, self.reads, self.scope = agent, reads, scope
        self.ticket = None                 # the place in the agent's queue
        self.sink_ticket = None            # the recorder's record of the issue
        self.last_done = ""
        self.slots: Optional[threading.BoundedSemaphore] = None


class _Scope:
    """The calls one thread has issued and not yet left behind (one per thread)."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.handles: List[Handle] = []

    def stopped(self) -> bool:
        """An earlier call failed and the failure has not been raised yet."""
        return any(h.error is not None and not h.raised for h in self.handles)


def _scope() -> _Scope:
    scope = getattr(_local, "scope", None)
    if scope is None:
        scope = _local.scope = _Scope()
    return scope


def _note(exc: BaseException, text: str) -> None:
    if hasattr(exc, "add_note"):
        exc.add_note(text)
    else:                                               # Python 3.10
        exc.__dict__.setdefault("__notes__", []).append(text)


# -- what may start early ----------------------------------------------------------------------
class _Plan:
    __slots__ = ("kind", "workflow", "agent", "name", "reads", "effectful", "call", "fifo")


def _classify(target: Any, method: str, args: tuple, kwargs: dict) -> Optional[_Plan]:
    """How to start this call early, or ``None`` if it is to run where it is."""
    from motif_ai.core.nodes import ServiceNode
    from motif_ai.core.workflow import Workflow
    plan = _Plan()
    try:
        if isinstance(target, Workflow) and method == "send":
            name = args[0] if args else kwargs.get("agent_name")
            if not isinstance(name, str):
                return None
            state = target._get_agent_state(name)
            plan.kind, plan.workflow, plan.name = "send", target, name
            plan.agent = (id(target), name)
            plan.effectful = bool(getattr(state.agent, "has_effects", lambda: False)())
            plan.fifo = state.fifo
            plan.reads = _reads(target, state, kwargs.get("refs"))
            plan.call = lambda: target.send(*args, **kwargs)
            return plan
        if isinstance(target, Workflow) and method == "call":
            name = args[0] if args else kwargs.get("service_name")
            node = target._service(name) if isinstance(name, str) else None
            if node is None or _is_coroutine(node):
                return None
            plan.kind, plan.workflow, plan.name = "service", target, name
            plan.call = lambda: target.call(*args, **kwargs)
        elif isinstance(target, ServiceNode) and method == "execute":
            if _is_coroutine(target) or not args or not isinstance(args[0], Workflow):
                return None
            node = target
            plan.kind, plan.workflow, plan.name = "service", args[0], target.name
            plan.call = lambda: target.execute(*args, **kwargs)
        else:
            return None
        plan.agent, plan.reads, plan.fifo = None, frozenset(), None
        plan.effectful = bool(getattr(node, "effects", False))
        return plan
    except Exception:                                   # noqa: BLE001
        return None                 # let the direct call raise whatever is wrong with it


def _is_coroutine(node: Any) -> bool:
    import inspect
    return inspect.iscoroutinefunction(node.service_fn)


def _reads(workflow: Any, state: Any, refs: Any) -> FrozenSet[Any]:
    """The agents whose notes this call may read besides its own (spec 9.1)."""
    memory = state.memory
    if memory is not None and getattr(memory.config, "search_scope", "agent") == "graph":
        return frozenset({(ALL, id(workflow))})
    found = set()
    for ref in refs or ():
        if isinstance(ref, str):
            found.add((id(workflow), ref))
        elif isinstance(getattr(ref, "agent_id", None), str):
            found.add((id(workflow), ref.agent_id))
        elif isinstance(ref, dict) and isinstance(ref.get("agent_id"), str):
            found.add((id(workflow), ref["agent_id"]))
        else:
            return frozenset({(ALL, id(workflow))})
    return frozenset(found)


def _reads_agent(reads: FrozenSet[Any], agent: Optional[Tuple[int, str]]) -> bool:
    return agent is not None and (agent in reads or (ALL, agent[0]) in reads)


def _conflicts(new: _Plan, earlier: Handle) -> bool:
    """Spec 9.1 for an earlier call still pending.  The same agent is ordered by its queue."""
    if new.agent is None or earlier.agent is None or new.agent == earlier.agent:
        return False
    return _reads_agent(earlier.reads, new.agent) or _reads_agent(new.reads, earlier.agent)


# -- issue -------------------------------------------------------------------------------------
def _data_from(deps: tuple) -> tuple:
    """The call ids of the ops whose results the call is given (``deps`` are their handles)."""
    return tuple(d.last_done for d in deps if isinstance(d, Handle) and d.last_done)


def issue(target: Any, method: str, attribute: Optional[str], args: tuple, kwargs: dict,
          deps: tuple = ()) -> Handle:
    """Start ``target.method(*args, **kwargs)[.attribute]`` early if it is a managed call, else
    make it now.  ``deps`` are the handles of earlier calls whose results are among the
    arguments (the run store records a ``data`` edge from each).  Returns a handle for
    :func:`wait`."""
    config = _config
    plan = None
    if config.enabled and not _in_worker.get():
        plan = _classify(target, method, args, kwargs)
        if plan is not None and plan.kind == "send" and not agent_fifo_settings()["enabled"]:
            plan = None                       # without the queue the calls to one agent would race
    data = _data_from(deps) if deps else ()
    if plan is None:
        return _direct(target, method, attribute, args, kwargs, data)

    scope = _scope()
    with scope.lock:
        earlier = [h for h in scope.handles if not h.done.is_set() and _conflicts(plan, h)]
    for h in earlier:
        h.done.wait()                         # it conflicts: this call comes after it, as written

    if plan.effectful:
        # An effect must not happen if the program would never have got this far: every earlier
        # call has to finish first, and if one failed its failure is raised here, before this
        # call is made (found by the differential suite; spec 9.1 (c), FR-INF-04).
        _settle(scope, float("inf"))
    config.slots.acquire()                    # a full window holds the caller back
    handle = Handle(scope, plan.agent, plan.reads)
    handle.slots = config.slots
    handle.ticket = reserve_turn(plan.fifo) if plan.fifo is not None else None
    if plan.kind == "send" and handle.ticket is None:
        config.slots.release()                # inside a turn: no queue place, run it here
        return _direct(target, method, attribute, args, kwargs, data)
    handle.sink_ticket = provenance_sink.new_issue(plan.kind, plan.workflow, plan.name)
    with scope.lock:
        stopped = scope.stopped()
        scope.handles.append(handle)
    if stopped:                               # an earlier call failed: stop issuing (spec 9.5)
        _finish_cancelled(handle)
        config.slots.release()
        return handle

    context = contextvars.copy_context()
    config.pool.submit(_work, handle, plan, attribute, context, data)
    if plan.effectful:                        # FR-INF-04: done before the next statement
        _settle(scope, handle.seq)
    return handle


def _direct(target: Any, method: str, attribute: Optional[str], args: tuple,
            kwargs: dict, data: tuple = ()) -> Handle:
    if data:
        provenance_sink.bind_data(data)
    try:
        value = getattr(target, method)(*args, **kwargs)
    finally:
        if data:
            provenance_sink.bind_data(())
    if attribute:
        value = getattr(value, attribute)
    handle = Handle(_scope(), None, frozenset())
    handle.value, handle.state = value, "done"
    handle.last_done = provenance_sink._last_done.get()     # the op that just returned here
    handle.done.set()
    return handle


def _work(handle: Handle, plan: _Plan, attribute: Optional[str],
          context: contextvars.Context, data: tuple = ()) -> None:
    """On a worker: wait for the agent's turn, then make the call in the caller's context."""
    try:
        context.run(_run, handle, plan, attribute, data)
        handle.last_done = context.run(provenance_sink._last_done.get)
    finally:
        handle.slots.release()
        handle.done.set()


def _run(handle: Handle, plan: _Plan, attribute: Optional[str], data: tuple = ()) -> None:
    _in_worker.set(True)
    try:
        if handle.ticket is not None:
            with ticket_turn(handle.ticket) as granted:
                if not granted or not _start(handle):
                    _finish_cancelled(handle)
                    return
                _call(handle, plan, attribute, data)
        else:
            if not _start(handle):
                _finish_cancelled(handle)
                return
            _call(handle, plan, attribute, data)
    except BaseException as exc:                          # noqa: BLE001
        _fail(handle, exc)


def _start(handle: Handle) -> bool:
    with handle.scope.lock:
        if handle.state == "cancelled":
            return False
        handle.state = "running"
        return True


def _call(handle: Handle, plan: _Plan, attribute: Optional[str], data: tuple = ()) -> None:
    provenance_sink.bind_issue(handle.sink_ticket)
    if data:
        provenance_sink.bind_data(data)
    if plan.kind == "service" and not plan.effectful:
        deferred_service.set(plan.name)
    value = plan.call()
    if attribute:
        value = getattr(value, attribute)
    with handle.scope.lock:
        handle.value, handle.state = value, "done"


def _finish_cancelled(handle: Handle) -> None:
    with handle.scope.lock:
        handle.state = "cancelled"
    provenance_sink.op_cancelled(handle.sink_ticket)
    if handle.ticket is not None:
        handle.ticket.cancel()
    handle.done.set()


def _fail(handle: Handle, exc: BaseException) -> None:
    """The call failed: stop issuing, cancel what has not started, flag what is running."""
    scope = handle.scope
    to_cancel: List[Handle] = []
    with scope.lock:
        handle.error, handle.state = exc, "done"
        for other in scope.handles:
            if other.seq <= handle.seq or other.done.is_set():
                continue
            if other.state == "queued":
                other.state = "cancelled"
                to_cancel.append(other)
            elif other.state == "running" and other.sink_ticket is not None:
                other.sink_ticket.after_failure = True
    for other in to_cancel:
        if other.ticket is not None:
            other.ticket.cancel()                          # wakes its worker, which finishes it


# -- wait --------------------------------------------------------------------------------------
def wait(handle: Any) -> Any:
    """The result of ``handle``.  Before it returns, every call issued earlier by this thread
    has finished, and the earliest failure among them, this call's own included, is raised."""
    if not isinstance(handle, Handle):
        return handle                                      # not ours: nothing to wait for
    _settle(handle.scope, handle.seq)
    if handle.error is not None:
        raise handle.error                                 # asked for again after it was raised
    if handle.state == "cancelled":
        raise CancelledOp("the call was cancelled because an earlier call failed")
    if handle.last_done:
        provenance_sink._last_done.set(handle.last_done)   # it has now returned to this code
    return handle.value


def _settle(scope: _Scope, upto: int) -> None:
    """Let every call issued up to ``upto`` finish, then raise the earliest failure among them."""
    with scope.lock:
        before = [h for h in scope.handles if h.seq <= upto]
    for h in before:
        h.done.wait()
    _raise_failures(scope, upto)


def _raise_failures(scope: _Scope, upto: int) -> None:
    """Raise the earliest unraised failure among the calls up to ``upto``; the rest become notes."""
    with scope.lock:
        failed = sorted((h for h in scope.handles
                         if h.error is not None and not h.raised and h.seq <= upto),
                        key=lambda h: h.seq)
        for h in failed:
            h.raised = True
    if not failed:
        return
    first = failed[0].error
    for other in failed[1:]:
        _note(first, f"also failed (issue_seq {other.seq}): "
                     f"{type(other.error).__name__}: {other.error}")
    raise first


# -- function bracket --------------------------------------------------------------------------
def enter() -> int:
    """Called when a transformed function starts: where its calls begin in this thread's list."""
    scope = _scope()
    with scope.lock:
        return len(scope.handles)


def leave(mark: int) -> None:
    """Called when a transformed function ends, by any route: every call it started finishes;
    a failure nobody has raised yet is raised now, or, if the function is already ending with
    an exception, attached to it."""
    scope = _scope()
    with scope.lock:
        mine = scope.handles[mark:]
    for h in mine:
        h.done.wait()
    in_flight = sys.exc_info()[1]
    try:
        if in_flight is None:
            _raise_failures(scope, float("inf"))
        else:
            with scope.lock:
                failed = sorted((h for h in mine if h.error is not None and not h.raised),
                                key=lambda h: h.seq)
                for h in failed:
                    h.raised = True
            failed = [h for h in failed if h.error is not in_flight]
            if failed and isinstance(in_flight, Exception):
                # The statements after a call that failed run ahead of the failure.  One of them
                # raised first, but in the program the earlier call failed first: that is the
                # error the caller must see (it decides which ``except`` catches it).  The other
                # one is kept as the context and in a note.
                first = failed[0].error
                _note(first, f"a later statement then raised {type(in_flight).__name__}: {in_flight}")
                for h in failed[1:]:
                    _note(first, f"also failed (issue_seq {h.seq}): {type(h.error).__name__}: {h.error}")
                raise first
            for h in failed:
                _note(in_flight, f"a call started earlier also failed (issue_seq {h.seq}): "
                                 f"{type(h.error).__name__}: {h.error}")
    finally:
        with scope.lock:
            del scope.handles[mark:]


# -- loops (Tier S2) ---------------------------------------------------------------------------
def loop(items: Any, body: Any, sites: Any = ()) -> None:
    """Run ``body(item, ctx)`` for each item: the iterations at the same time when the runtime
    may, else in order (``runtime/looprt.py``)."""
    from motif_ai.runtime import looprt
    looprt.run(items, body, sites)


def reduce_iadd(target: Any, value: Any) -> None:
    """``target += value`` for a loop reduction: in place, as ``+=`` is for a list.  A target that
    cannot be updated in place cannot be committed later, so it is an error, not a guess."""
    method = getattr(type(target), "__iadd__", None)
    if method is None or method(target, value) is not target:
        raise TypeError(f"a loop reduction `+=` needs a target that is updated in place "
                        f"(a list), got {type(target).__name__}")


def reduce_ior(target: Any, value: Any) -> None:
    """``target |= value`` for a loop reduction (a set or a dict), in place or an error."""
    method = getattr(type(target), "__ior__", None)
    if method is None or method(target, value) is not target:
        raise TypeError(f"a loop reduction `|=` needs a target that is updated in place "
                        f"(a set or a dict), got {type(target).__name__}")


def iadd(a: Any, b: Any) -> Any:
    return a + b


def isub(a: Any, b: Any) -> Any:
    return a - b


def reduce_attr_aug(op: Any, obj: Any, name: str, value: Any) -> None:
    """``obj.name += value`` (or ``-=``) at commit time, on the value as it is then."""
    setattr(obj, name, op(getattr(obj, name), value))


def reduce_item_aug(op: Any, container: Any, key: Any, value: Any) -> None:
    """``container[key] += value`` (or ``-=``) at commit time."""
    container[key] = op(container[key], value)


def reduce_setdefault_append(container: Any, key: Any, default: Any, value: Any) -> None:
    """``container.setdefault(key, default).append(value)`` at commit time."""
    container.setdefault(key, default).append(value)


def reduce_call(fn: Any, args: Any, kwargs: Any) -> None:
    """Call a function declared ``@reduction`` at commit time, in iteration order."""
    fn(*args, **kwargs)


def reduce_concat(container: Any, key: Any, value: Any) -> None:
    """``container[key] = container[key] + value``, at commit time."""
    container[key] = container[key] + value


def reduce_setitem(container: Any, key: Any, value: Any) -> None:
    """``container[key] = value``, at commit time."""
    container[key] = value
