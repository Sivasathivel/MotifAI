"""Nondeterministic calls in application code, recorded and answered (FR-RSM-04, FR-RSM-06).

A run is only resumable or replayable if the application does the same thing again.  Clocks, random
numbers and uuids make it do something else, so a call made by *application code* is recorded the
first time and answered from the record when the run is resumed or replayed:

``time.time``/``time_ns`` (and ``localtime``/``gmtime``/``ctime``/``asctime``/``strftime`` without a
time, which read the clock), ``datetime.now``/``utcnow``/``today``, ``date.today``, the ``random``
module functions, an unseeded ``random.Random()``, ``uuid.uuid1``/``uuid4``, ``os.urandom`` and
``secrets.*``.  ``time.monotonic`` and ``perf_counter`` measure durations and are not recorded.

* **How.** The functions of the standard library that can be replaced are replaced for the length of
  a run by a wrapper that looks at who called: a caller in the standard library, ``site-packages``
  or MotifAI itself gets the plain call (counted, not recorded); anything else is application code
  and is recorded.  This covers aliases (``from time import time as now``), calls through ``getattr``
  and a function handed on as a value (``default_factory=time.time``).  ``datetime`` is a C type that
  cannot be replaced, so the import hook (``importhook.py``) rewrites the calls ``X.now(...)``,
  ``X.utcnow(...)`` and ``X.today(...)`` of application code to :func:`dt`, which checks at run time
  that ``X`` is ``datetime.datetime`` or ``datetime.date``.
* **What is recorded.** The value, in the codec (``codec.py``), in the order the calls were made, with
  the call site (``file:line:col``) for the report.  An answer is matched on order and kind, not on the
  site, so a line that moved is reported (``moved``) but does not stop a resume; a call of another kind
  than the record has is a divergence.  ``random.choice/choices/sample/shuffle`` record the indices
  they picked, so the application's own objects are never written down.  ``datetime.now(tz)`` records
  the UTC instant and answers it in ``tz``.
* **Where.** In the run journal (``N`` records, so a resume has them) and, for a replay, in a blob of
  the run store.  Values of ``os.urandom`` and ``secrets.*`` are keys and tokens: they are kept in the
  journal only, which is deleted when the run completes, and never in the store.  A replay of a run
  that made such calls therefore cannot answer them, and refuses unless ``--force``.
* **Calls inside an op.**  A call made while an op of the same thread is open (a service function, a
  tool, a model callable) belongs to that op: when the op is answered whole its function does not run
  and neither does the call; when it runs again the call is made and recorded again.  Only the calls
  made between ops are answered in order.
* **No gaps.**  A run is *exact* when everything it did that varies was recorded.  It is not when the
  record stopped at the cap (``runs.nondeterminism_cap``), when an application module that uses
  ``datetime`` could not be rewritten, when top-level calls were made by more than one thread (their
  order is not the program's), or when application code used a source that cannot be recorded
  (``random.SystemRandom``).  The run says so (``nondet.exact`` in its note and an ``F`` record in its
  journal) and resume and replay refuse it unless ``--force``.

``version_gate(name)`` (re-exported by ``motif_ai``) is ``True`` in a new run, which records it, and
the recorded value (``False`` for a name the run never saw) in a resumed or replayed one.
"""

from __future__ import annotations

import datetime as _datetime
import functools
import logging
import os
import random as _random
import secrets as _secrets
import site
import sys
import sysconfig
import threading
import time as _time
import uuid as _uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from motif_ai.runtime import codec

log = logging.getLogger("motif_ai.runtime")

DEFAULT_CAP = 15000
VERSION = 1                                    # the journal header says which runs have records

_state: Optional["NondetState"] = None
_stack = threading.local()                     # the ops open on this thread (innermost last)
_busy = threading.local()                      # a real call is being made: do not record inside it


# -- which code is the application's -------------------------------------------------------------
def _library_dirs() -> Tuple[str, ...]:
    dirs = set()
    paths = sysconfig.get_paths()
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        if paths.get(key):
            dirs.add(os.path.realpath(paths[key]))
    try:
        dirs.update(os.path.realpath(p) for p in site.getsitepackages())
    except Exception:                          # noqa: BLE001
        pass
    dirs.add(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))      # motif_ai/
    return tuple(sorted(d + os.sep for d in dirs))


_LIBRARY = _library_dirs()
_library_cache: Dict[str, bool] = {}
_positions: Dict[Any, List[Tuple]] = {}


def is_library(filename: str) -> bool:
    """The standard library, installed packages and MotifAI itself; ``<string>`` and the like are
    code the application made (a dataclass ``__init__``) and count as the application's."""
    hit = _library_cache.get(filename)
    if hit is None:
        if filename.startswith("<"):
            hit = filename.startswith("<frozen ")
        else:
            hit = os.path.realpath(filename).startswith(_LIBRARY)
        if len(_library_cache) < 4096:
            _library_cache[filename] = hit
    return hit


def _site(frame) -> str:
    code = frame.f_code
    try:
        table = _positions.get(code)
        if table is None:
            table = list(code.co_positions())
            if len(_positions) < 2048:
                _positions[code] = table
        line, _end, col, _ = table[frame.f_lasti // 2]
        return f"{code.co_filename}:{line if line is not None else frame.f_lineno}:{col or 0}"
    except Exception:                          # noqa: BLE001
        return f"{code.co_filename}:{frame.f_lineno}:0"


# -- the ops open on a thread --------------------------------------------------------------------
def enter(op_id: str, shared: bool = False) -> None:
    """An op was issued on this thread.  ``shared``: an async op, whose thread also runs other
    tasks, so a call made while it is open cannot be told to belong to it."""
    if _state is not None:
        ops = getattr(_stack, "ops", None)
        if ops is None:
            ops = _stack.ops = []
        ops.append((op_id, shared))


def leave(op_id: str) -> None:
    if _state is not None:
        ops = getattr(_stack, "ops", None)
        if ops:
            for i in range(len(ops) - 1, -1, -1):
                if ops[i][0] == op_id:
                    del ops[i]
                    break


def _current_op() -> Tuple[Optional[str], bool]:
    """The innermost op open on this thread, and whether any open op is shared."""
    ops = getattr(_stack, "ops", None)
    if not ops:
        return None, False
    return ops[-1][0], any(shared for _, shared in ops)


# -- the state of one run ------------------------------------------------------------------------
class NondetState:
    """Records the calls of a new run and answers those of a run being resumed or replayed.

    ``answers`` are the records to answer, in order (``{"k": kind, "s": site, "v": value, "o": op}``;
    those with an ``o`` were made inside an op and are not answered); ``journal`` receives what is
    recorded; ``gates`` is the recorded value of each gate (``None``: a new run)."""

    def __init__(self, cap: int = DEFAULT_CAP, journal: Any = None,
                 answers: Optional[List[Dict[str, Any]]] = None,
                 gates: Optional[Dict[str, bool]] = None,
                 on_mismatch: Optional[Callable[..., bool]] = None,
                 beyond_is_live: Callable[[], bool] = lambda: True,
                 live_probe: Callable[[], bool] = lambda: False) -> None:
        self.cap = cap
        self.journal = journal
        self.answering = answers is not None
        self._answers = [a for a in (answers or []) if not a.get("o")]
        self._cursor = 0
        self.gates: Dict[str, bool] = dict(gates or {})
        self.replaying_gates = gates is not None
        self.on_mismatch = on_mismatch
        self.beyond_is_live = beyond_is_live
        self.live_probe = live_probe              # the ops went live (replay/resume): so do we
        self.live = False                         # answering stopped: calls run and are recorded
        self.records: List[List[Any]] = []        # [kind, site, value or None (secret), op]
        self.count = 0
        self.answered = 0
        self.library_calls = 0
        self.secrets = 0
        self.moved: List[str] = []
        self.flags: Dict[str, Any] = {}
        self._threads: set = set()
        self._lock = threading.Lock()

    # -- flags ------------------------------------------------------------------------------
    def flag(self, name: str, detail: Any = True) -> None:
        """The run is not exact (see the module note); said once, in the journal as well."""
        with self._lock:
            if name in self.flags:
                return
            self.flags[name] = detail
        log.warning("nondeterminism: %s (%s): this run cannot be resumed or replayed exactly",
                    name, detail)
        if self.journal is not None:
            self.journal.write({"t": "F", "flag": name, "detail": detail})

    @property
    def exact(self) -> bool:
        return not self.flags

    # -- calls ------------------------------------------------------------------------------
    def handle(self, kind: str, site: str, produce: Callable[[], Tuple[Any, Any]],
               restore: Callable[[Any], Any], secret: bool = False) -> Any:
        """One call of application code.  ``produce()`` makes the real call and returns
        ``(encoded value, result)``; ``restore(decoded)`` turns a recorded value into the result."""
        op, shared = _current_op()
        if shared:
            self.flag("async", "a call was made while an async op was open on its thread, so it "
                               "cannot be told whether the op or the application made it")
        if self.answering and op is None and not self.live and not self.live_probe():
            hit = self._answer(kind, site)
            if hit is not _NO:
                try:
                    return restore(codec.decode(hit))
                except Exception as exc:       # noqa: BLE001 - a record that cannot be used
                    self._mismatch(f"the recorded value of a {kind} call at {site} cannot be "
                                   f"restored ({type(exc).__name__}: {exc})", kind=kind, site=site)
        _busy.on = True
        try:
            value, result = produce()
        finally:
            _busy.on = False
        self._record(kind, site, value, op, secret)
        return result

    def _answer(self, kind: str, site: str) -> Any:
        with self._lock:
            if self._cursor >= len(self._answers):
                if self.beyond_is_live():
                    return _NO                  # past the record: a call the run never got to
                reason = (f"the application made a {kind} call at {site} that the run did not "
                          "make (every recorded call was already answered)")
            else:
                rec = self._answers[self._cursor]
                if rec["k"] != kind:
                    reason = (f"the application made a {kind} call at {site}; the run made a "
                              f"{rec['k']} call (at {rec.get('s')}) at this point")
                elif "v" not in rec or rec.get("secret"):
                    self._cursor += 1
                    self.secrets += 1
                    return _NO                  # a key or token: never stored, so made again
                else:
                    self._cursor += 1
                    self.answered += 1
                    if rec.get("s") != site:
                        self.moved.append(f"{rec.get('s')} -> {site}")
                    return rec["v"]
        self._mismatch(reason, kind=kind, site=site)
        return _NO

    def _mismatch(self, reason: str, **detail: Any) -> None:
        """Stop (the callback raises) or, with ``--from-divergence``, go on live from here."""
        if self.on_mismatch is None or self.on_mismatch(reason, **detail):
            self.live = True

    def _record(self, kind: str, site: str, value: Any, op: Optional[str], secret: bool) -> None:
        thread = threading.get_ident()
        with self._lock:
            if self.count >= self.cap:
                capped = "capped" not in self.flags
            else:
                capped = False
                self.count += 1
                if op is None:
                    self._threads.add(thread)
                self.records.append([kind, site, None if secret else value, op])
                if self.journal is not None:
                    self.journal.write({"t": "N", "k": kind, "s": site, "v": value, "o": op,
                                        **({"secret": True} if secret else {})})
                if secret:
                    self.secrets += 1
            many = len(self._threads) > 1
        if capped:
            self.flag("capped", f"more than {self.cap} calls: later ones are not recorded")
        elif many and "threads" not in self.flags:
            self.flag("threads", "calls between ops were made by more than one thread, so their "
                                 "order is not the program's")

    def unconsumed(self) -> int:
        """Recorded calls the application never made (a divergence, unless the run is live)."""
        with self._lock:
            return 0 if self.live or self.live_probe() else len(self._answers) - self._cursor

    # -- gates ------------------------------------------------------------------------------
    def gate(self, name: str) -> bool:
        with self._lock:
            if self.replaying_gates:
                return bool(self.gates.get(name, False))
            first = name not in self.gates
            self.gates[name] = True
        if first and self.journal is not None:
            self.journal.write({"t": "G", "name": name, "v": True})
        return True

    # -- what the run says about itself -----------------------------------------------------
    def note(self) -> Dict[str, Any]:
        with self._lock:
            return {"v": VERSION, "recorded": self.count, "answered": self.answered,
                    "secret": self.secrets, "library_calls": self.library_calls,
                    "moved": len(self.moved), "cap": self.cap, "exact": not self.flags,
                    "flags": dict(self.flags), "gates": dict(self.gates)}

    def blob(self) -> Optional[str]:
        import json
        with self._lock:
            if not self.records:
                return None
            return json.dumps(self.records, separators=(",", ":"), default=str)


_NO = object()


def answers_from_blob(text: str) -> List[Dict[str, Any]]:
    import json
    out = []
    for kind, site, value, op in json.loads(text):
        rec: Dict[str, Any] = {"k": kind, "s": site, "o": op}
        if value is not None:
            rec["v"] = value
        else:
            rec["secret"] = True
        out.append(rec)
    return out


# -- wrappers for what can be replaced -------------------------------------------------------------
def _split(args: tuple, kw: dict, names: Tuple[str, ...]) -> Tuple[Any, tuple, dict]:
    """The sequence argument and the rest of the arguments."""
    if args:
        return args[0], args[1:], kw
    rest = dict(kw)
    for name in names:
        if name in rest:
            return rest.pop(name), (), rest
    raise TypeError("missing the sequence argument")


def _plan(kind: str, orig: Callable, args: tuple, kw: dict):
    """``(produce, restore)`` of one call, by what the function returns."""
    base = kind.rpartition(".")[2]
    if base in ("choice",):
        def produce():
            seq, rest, rkw = _split(args, kw, ("seq",))
            index = orig(range(len(seq)), *rest, **rkw)
            return index, seq[index]

        def restore(index):
            seq, _, _ = _split(args, kw, ("seq",))
            return seq[index]
        return produce, restore
    if base in ("choices", "sample"):
        def produce():
            seq, rest, rkw = _split(args, kw, ("population",))
            indices = orig(range(len(seq)), *rest, **rkw)
            return indices, [seq[i] for i in indices]

        def restore(indices):
            seq, _, _ = _split(args, kw, ("population",))
            return [seq[i] for i in indices]
        return produce, restore
    if base == "shuffle":
        def produce():
            seq, rest, rkw = _split(args, kw, ("x",))
            order = list(range(len(seq)))
            orig(order, *rest, **rkw)
            seq[:] = [seq[i] for i in order]
            return order, None

        def restore(order):
            seq, _, _ = _split(args, kw, ("x",))
            seq[:] = [seq[i] for i in order]
        return produce, restore

    def produce():
        value = orig(*args, **kw)
        return codec.encode(value), value
    return produce, lambda value: value


def _wrap(kind: str, orig: Callable, secret: bool = False) -> Callable:
    @functools.wraps(orig)
    def wrapper(*args, **kw):
        st = _state
        if st is None or getattr(_busy, "on", False):
            return orig(*args, **kw)
        frame = sys._getframe(1)
        if is_library(frame.f_code.co_filename):
            st.library_calls += 1
            return orig(*args, **kw)
        produce, restore = _plan(kind, orig, args, kw)
        return st.handle(kind, _site(frame), produce, restore, secret)
    wrapper.__motif_nondet__ = kind             # type: ignore[attr-defined]
    return wrapper


def _wrap_clock(kind: str, orig: Callable, takes: int) -> Callable:
    """``localtime()``, ``strftime(fmt)`` and the like: with no time given they read the clock, so
    the clock reading is the recorded call and the function is then called with it."""
    @functools.wraps(orig)
    def wrapper(*args, **kw):
        st = _state
        if (st is None or getattr(_busy, "on", False) or kw
                or (len(args) >= takes and args[takes - 1] is not None)):
            return orig(*args, **kw)
        frame = sys._getframe(1)
        if is_library(frame.f_code.co_filename):
            st.library_calls += 1
            return orig(*args, **kw)

        def produce():
            seconds = _ORIGINAL["time.time"]()
            return seconds, seconds
        seconds = st.handle("time.time", _site(frame), produce, lambda value: value)
        if kind == "time.strftime":
            return orig(args[0], _ORIGINAL["time.localtime"](seconds))
        if kind == "time.asctime":
            return orig(_ORIGINAL["time.localtime"](seconds))
        return orig(seconds)
    return wrapper


def _random_init(orig: Callable) -> Callable:
    @functools.wraps(orig)
    def init(self, x=None):
        st = _state
        if st is None or getattr(_busy, "on", False) or x is not None:
            return orig(self, x)
        frame = sys._getframe(1)
        if is_library(frame.f_code.co_filename):
            return orig(self, x)
        if isinstance(self, _random.SystemRandom):
            st.flag("untracked", "random.SystemRandom cannot be recorded "
                                    f"(created at {_site(frame)})")
            return orig(self, x)

        def produce():
            seed = int.from_bytes(os.urandom(16), "big")
            return seed, seed
        seed = st.handle("random.Random", _site(frame), produce, lambda value: value)
        return orig(self, seed)
    return init


_ORIGINAL: Dict[str, Callable] = {}
_patched: List[Tuple[Any, str, Any]] = []

_RANDOM = ("random", "uniform", "triangular", "randint", "choice", "randrange", "sample",
           "shuffle", "choices", "normalvariate", "lognormvariate", "expovariate",
           "vonmisesvariate", "gammavariate", "gauss", "betavariate", "paretovariate",
           "weibullvariate", "getrandbits", "randbytes")
_SECRETS = ("token_bytes", "token_hex", "token_urlsafe", "randbelow", "randbits", "choice")


def _patch(owner: Any, name: str, value: Any) -> None:
    _patched.append((owner, name, getattr(owner, name)))
    setattr(owner, name, value)


def install(state: "NondetState") -> None:
    """Turn recording on for the run: replace what can be replaced.  ``uninstall`` puts it back."""
    global _state
    if _state is not None:
        uninstall()
    _ORIGINAL.update({"time.time": _time.time, "time.localtime": _time.localtime})
    _state = state
    for name in ("time", "time_ns"):
        _patch(_time, name, _wrap(f"time.{name}", getattr(_time, name)))
    _patch(_time, "localtime", _wrap_clock("time.localtime", _time.localtime, 1))
    _patch(_time, "gmtime", _wrap_clock("time.gmtime", _time.gmtime, 1))
    _patch(_time, "ctime", _wrap_clock("time.ctime", _time.ctime, 1))
    _patch(_time, "asctime", _wrap_clock("time.asctime", _time.asctime, 1))
    _patch(_time, "strftime", _wrap_clock("time.strftime", _time.strftime, 2))
    for name in _RANDOM:
        if hasattr(_random, name):
            _patch(_random, name, _wrap(f"random.{name}", getattr(_random, name)))
    _patch(_random.Random, "__init__", _random_init(_random.Random.__init__))
    for name in ("uuid1", "uuid4"):
        _patch(_uuid, name, _wrap(f"uuid.{name}", getattr(_uuid, name)))
    _patch(os, "urandom", _wrap("os.urandom", os.urandom, secret=True))
    for name in _SECRETS:
        if hasattr(_secrets, name):
            _patch(_secrets, name, _wrap(f"secrets.{name}", getattr(_secrets, name), secret=True))


def uninstall() -> None:
    global _state
    _state = None
    while _patched:
        owner, name, value = _patched.pop()
        setattr(owner, name, value)


def current() -> Optional[NondetState]:
    return _state


# -- what transformed code calls --------------------------------------------------------------------
def dt(site: str, recv: Any, name: str, *args: Any, **kw: Any) -> Any:
    """``recv.now(...)`` / ``utcnow`` / ``today`` as written in application code."""
    st = _state
    if st is None or (recv is not _datetime.datetime and recv is not _datetime.date) \
            or getattr(_busy, "on", False):
        return getattr(recv, name)(*args, **kw)
    method = getattr(recv, name)                # a missing one is the caller's AttributeError
    kind = f"{recv.__name__}.{name}"
    zone = None
    call_args, call_kw = args, kw
    if name == "now":
        zone = args[0] if args else kw.get("tz")
        if zone is not None:                    # the instant, in UTC; answered in the zone given
            call_args, call_kw = (_datetime.timezone.utc,), {}

    def produce():
        value = method(*call_args, **call_kw)
        return codec.encode(value), (value if zone is None else value.astimezone(zone))

    def restore(value):
        return value if zone is None else value.astimezone(zone)
    return st.handle(kind, site, produce, restore)


def version_gate_value(name: str) -> bool:
    st = _state
    return True if st is None else st.gate(name)
