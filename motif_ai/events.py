"""The event stream (FR-EVT-01/02/03): what a run does, as typed events.

    from motif_ai import events
    sub = events.subscribe(print, kinds=["op.finished", "tool.call"])
    ...
    sub.close()

Every event is a dict (schema v1)::

    {"v": 1, "seq": n, "ts": t, "run_id": ..., "op_id": ..., "workflow_id": ...,
     "agent_id": ..., "node_id": ..., "parents": [...], "kind": "...", "data": {...}}

Kinds: ``run.started``, ``run.finished``, ``op.issued``, ``op.started``, ``op.phase``,
``op.finished``, ``token``, ``tool.call``, ``tool.result``, ``state.stored``,
``interrupt.raised``, ``interrupt.resolved``, ``guard.decision``, ``custom`` (see :func:`emit`) and
``gap`` (events a slow subscriber missed).

* Under ``motif-ai run`` the run records them (all but ``token``) in the run store, so
  ``motif-ai events RUN`` shows the same sequence a live subscriber saw; ``op.*``, ``tool.*``,
  ``state.stored``, ``interrupt.*`` and ``guard.decision`` come from the runtime's recorder.  Without
  the runtime there are no ops: subscribers see ``token`` (a stream read through a workflow) and
  ``custom`` events.
* Emitting never blocks and never raises into the application.  Each subscriber has its own bounded
  buffer and its own delivery thread; when a buffer is full the event is dropped for that subscriber
  only, and a ``gap`` event with the count is delivered before the next one (FR-EVT-03).
* With no subscriber and no run store, :func:`publish` is one attribute read.
"""

from __future__ import annotations

import collections
import itertools
import json
import re
import threading
import time
from typing import Any, Callable, Dict, Iterable, Optional, Sequence

SCHEMA = 1
KINDS = ("run.started", "run.finished", "op.issued", "op.started", "op.phase", "op.finished",
         "token", "tool.call", "tool.result", "state.stored", "interrupt.raised",
         "interrupt.resolved", "guard.decision", "feedback", "custom", "gap")
DEFAULT_BUFFER = 1000


class Subscription:
    """A subscriber: its buffer, its delivery thread, and what it has missed."""

    def __init__(self, callback: Callable[[Dict[str, Any]], Any], kinds: Optional[Iterable[str]],
                 workflow: Optional[str], agent: Optional[str], node: Optional[str],
                 buffer: int) -> None:
        self.callback = callback
        self.kinds = frozenset(kinds) if kinds is not None else None
        self.workflow, self.agent, self.node = workflow, agent, node
        self.buffer = buffer
        self.dropped = 0                      # events not delivered because the buffer was full
        self.errors = 0                       # exceptions the callback raised (swallowed)
        self._queue: "collections.deque[Dict[str, Any]]" = collections.deque()
        self._pending_gap = 0
        self._cond = threading.Condition()
        self._closed = False
        self._busy = False
        self._thread = threading.Thread(target=self._deliver, name="motif-events", daemon=True)
        self._thread.start()

    def wants(self, kind: str) -> bool:
        return self.kinds is None or kind in self.kinds

    def _matches(self, event: Dict[str, Any]) -> bool:
        if self.kinds is not None and event["kind"] not in self.kinds:
            return False
        if self.workflow is not None and event["workflow_id"] != self.workflow:
            return False
        if self.agent is not None and event["agent_id"] != self.agent:
            return False
        return self.node is None or event["node_id"] == self.node

    def offer(self, event: Dict[str, Any]) -> None:
        """Called on the application's thread: O(1), never blocks."""
        if not self._matches(event):
            return
        with self._cond:
            if self._closed:
                return
            if len(self._queue) >= self.buffer:
                self.dropped += 1
                self._pending_gap += 1
            else:
                self._queue.append(event)
            self._cond.notify()

    def _deliver(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._pending_gap and not self._closed:
                    self._cond.wait()
                if self._closed and not self._queue:
                    return
                if self._pending_gap and not self._queue:
                    event = _gap(self._pending_gap)
                    self._pending_gap = 0
                else:
                    event = self._queue.popleft()
                    if self._pending_gap:       # say what was missed before the next event
                        self._queue.appendleft(event)
                        event = _gap(self._pending_gap)
                        self._pending_gap = 0
                self._busy = True
            try:
                self.callback(event)
            except Exception:                   # noqa: BLE001 - a subscriber never hurts the run
                self.errors += 1
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until everything offered so far was delivered; False on timeout."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while (self._queue or self._pending_gap or self._busy) and not self._closed:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._cond.wait(left)
        return True

    def close(self, drain: bool = True, timeout: float = 5.0) -> None:
        """Stop the subscription; by default what is already buffered is delivered first."""
        if drain:
            self.flush(timeout)
        with self._cond:
            self._closed = True
            self._queue.clear()
            self._cond.notify_all()
        _remove(self)


def _gap(n: int) -> Dict[str, Any]:
    return {"v": SCHEMA, "seq": next(_bus.counter), "ts": time.time(), "run_id": _bus.run_id,
            "op_id": None, "workflow_id": None, "agent_id": None, "node_id": None, "parents": [],
            "kind": "gap", "data": {"dropped": n}}


class _Bus:
    def __init__(self) -> None:
        self.subs: tuple = ()                      # copy on write: read without a lock
        self.sink: Optional[Callable[[Dict[str, Any]], None]] = None
        self.run_id: Optional[str] = None
        self.counter = itertools.count(1)
        self.lock = threading.Lock()
        self.tokens = False                        # whether a subscriber wants ``token``
        self.on = False                            # subscribers or a sink: the one read of the fast path


_bus = _Bus()


def _refresh() -> None:
    _bus.tokens = any(s.wants("token") for s in _bus.subs)
    _bus.on = bool(_bus.subs or _bus.sink)


def _remove(sub: Subscription) -> None:
    with _bus.lock:
        _bus.subs = tuple(s for s in _bus.subs if s is not sub)
        _refresh()


def subscribe(callback: Callable[[Dict[str, Any]], Any], kinds: Optional[Sequence[str]] = None, *,
              workflow: Optional[str] = None, agent: Optional[str] = None,
              node: Optional[str] = None, buffer: int = DEFAULT_BUFFER) -> Subscription:
    """Call ``callback(event)`` for the events of the run, on a thread of its own, in order.

    ``kinds`` limits what is delivered (default all); ``workflow``, ``agent``, ``node`` filter by
    identity.  ``buffer`` events may wait for a slow callback; more are dropped for this subscriber
    and reported by a ``gap`` event.  Returns the subscription; ``close()`` it when done."""
    if kinds is not None:
        unknown = sorted(set(kinds) - set(KINDS))
        if unknown:
            raise ValueError(f"unknown event kind(s): {', '.join(unknown)}; known: {', '.join(KINDS)}")
    if buffer < 1:
        raise ValueError("buffer must be at least 1")
    sub = Subscription(callback, kinds, workflow, agent, node, buffer)
    with _bus.lock:
        _bus.subs = _bus.subs + (sub,)
        _refresh()
    return sub


def active() -> bool:
    """Whether anything listens (a subscriber, or the run store): the fast path of every emitter."""
    return _bus.on


def wants_tokens() -> bool:
    return _bus.tokens


def publish(kind: str, *, op_id: Optional[str] = None, workflow_id: Optional[str] = None,
            agent_id: Optional[str] = None, node_id: Optional[str] = None,
            parents: Sequence[str] = (), data: Optional[Dict[str, Any]] = None,
            ts: Optional[float] = None) -> None:
    """Emit one event.  Never blocks, never raises."""
    bus = _bus
    if not bus.on:
        return
    try:
        event = {"v": SCHEMA, "seq": next(bus.counter), "ts": time.time() if ts is None else ts,
                 "run_id": bus.run_id, "op_id": op_id, "workflow_id": workflow_id,
                 "agent_id": agent_id, "node_id": node_id, "parents": list(parents),
                 "kind": kind, "data": data or {}}
        for sub in bus.subs:
            sub.offer(event)
        sink = bus.sink
        if sink is not None and kind != "token":
            sink(event)
    except Exception:                                # noqa: BLE001
        pass


def emit(name: str, data: Optional[Dict[str, Any]] = None) -> None:
    """A ``custom`` event of the application: ``{"name": name, **data}``.  Inside an agent turn or
    a service call it carries that op's identity."""
    if not _bus.on:
        return
    from motif_ai.core.observability import current_call
    call = current_call()
    sink = _sink_of_ops()
    ident = sink.identity(call.span_id) if (sink is not None and call is not None) else {}
    publish("custom", data={"name": name, **(data or {})}, **ident)


_KEY = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
MAX_ANNOTATION_CHARS = 2000


def annotate(**values: Any) -> None:
    """Attach labels to the agent turn or service call the code is running in, recorded with its op under the
    runtime (``inspect`` shows them) and ignored outside it::

        motif_ai.annotate(customer="acme", plan="pro", session="s-42")

    A key is 1-64 letters, digits and ``_ . : -``; a value must be JSON (at most 2000 characters once written).
    A wrong key or value is a ``ValueError`` at once; more than 20 keys on one op, or a call outside an op, is
    dropped (with a warning once) so a label never breaks a turn."""
    if not values:
        return
    for key, value in values.items():
        if not _KEY.fullmatch(key):
            raise ValueError(f"annotation key {key!r}: use 1-64 letters, digits and _ . : -")
        try:
            text = json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"annotation {key!r} is not JSON: {exc}") from None
        if len(text) > MAX_ANNOTATION_CHARS:
            raise ValueError(f"annotation {key!r} is over {MAX_ANNOTATION_CHARS} characters")
    sink = _sink_of_ops()
    if sink is None or not hasattr(sink, "annotate"):
        return
    from motif_ai.core.observability import current_call
    from motif_ai.core.provenance_sink import current_service_op
    call = current_call()
    op_id = call.span_id if call is not None else current_service_op()    # an agent turn, else a service call
    if op_id:
        sink.annotate(op_id, values)


MAX_COMMENT_CHARS = 2000


def check_feedback(key: Any, score: Any, comment: Any) -> Any:
    """Validate feedback (shared by ``motif_ai.feedback`` and ``motif-ai feedback``); returns the score as a float."""
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        raise ValueError(f"feedback key {key!r}: use 1-64 letters, digits and _ . : -")
    if score is not None:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or score != score or abs(score) == float("inf"):
            raise ValueError(f"feedback score {score!r} must be a finite number (a bool is not one: use 1 or 0)")
        score = float(score)
    if comment is not None and (not isinstance(comment, str) or len(comment) > MAX_COMMENT_CHARS):
        raise ValueError(f"feedback comment must be text of at most {MAX_COMMENT_CHARS} characters")
    if score is None and not comment:
        raise ValueError("feedback needs a score or a comment")
    return score


def feedback(key: str, score: Optional[float] = None, comment: Optional[str] = None,
             op: Optional[str] = None) -> None:
    """Record how good an answer was, with the op it is about, under the runtime (ignored outside it)::

        motif_ai.feedback("helpful", 1, comment="solved it")           # the turn or service call running now
        motif_ai.feedback("helpful", 0, op="3f2a...")                  # an op of this run, by its id

    ``key`` is 1-64 letters, digits and ``_ . : -``; ``score`` a finite number (use 1/0 for thumbs); a comment
    up to 2000 characters, redacted like the rest of the record.  A wrong value is a ``ValueError`` at once;
    feedback with no op to name (outside an op) is ignored; at most 1000 pieces per run are kept.  Read it with
    ``motif-ai inspect`` and ``motif-ai stats``; feedback on a finished run: ``motif-ai feedback RUN OP``."""
    score = check_feedback(key, score, comment)
    sink = _sink_of_ops()
    if sink is None or not hasattr(sink, "feedback"):
        return
    if op is None:
        from motif_ai.core.observability import current_call
        from motif_ai.core.provenance_sink import current_service_op
        call = current_call()
        op = call.span_id if call is not None else current_service_op()
    if op:
        sink.feedback(op, key, score, comment)


def _sink_of_ops():
    from motif_ai.core.provenance_sink import current_sink
    sink = current_sink()
    return sink if hasattr(sink, "identity") else None


def token(workflow: Any, agent: str, text: str) -> None:
    """A piece of visible text of a stream (called by ``Workflow.stream``)."""
    if not _bus.tokens or not text:
        return
    from motif_ai.core.provenance_sink import workflow_label
    name = workflow_label(workflow)
    sink = _sink_of_ops()
    op = sink.last_op(name, agent) if sink is not None else None
    publish("token", op_id=op, workflow_id=name, agent_id=agent, data={"text": text})


# -- the run's side: the launcher attaches the store, the recorder emits -------------------------
def begin_run(run_id: str, sink: Optional[Callable[[Dict[str, Any]], None]]) -> None:
    """Start numbering the events of a run and, with ``sink``, record them."""
    with _bus.lock:
        _bus.run_id = run_id
        _bus.counter = itertools.count(1)
        _bus.sink = sink
        _refresh()


def end_run(timeout: float = 5.0) -> None:
    """Let the subscribers receive what was emitted, then stop recording."""
    for sub in _bus.subs:
        sub.flush(timeout)
    with _bus.lock:
        _bus.sink = None
        _bus.run_id = None
        _refresh()


def reset() -> None:
    """Remove every subscriber and the sink (for tests)."""
    for sub in _bus.subs:
        sub.close(drain=False)
    with _bus.lock:
        _bus.subs, _bus.sink, _bus.run_id = (), None, None
        _bus.counter = itertools.count(1)
        _refresh()
