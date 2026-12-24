"""The value codec of the run record: what an op's inputs, outputs and errors are written as, so
that a replay can give the application back the value it got (spec 14, "no guessing").

Plain JSON turns a tuple into a list and cannot hold a set or bytes, so a replay of such a value
would quietly hand the application something else.  Here a value that JSON cannot carry exactly
is written as a tagged object, ``{"$t": "tuple", "v": [...]}``, and read back as what it was.  A
value this codec does not know (an instance of an application class, a subclass of a built-in
type, a function) is written as ``{"_lossy": "<repr>"}``: it is shown in ``inspect`` and ``diff``
as before, and a replay that would have to return it stops there instead of inventing it.

Applied before redaction, so redaction still sees every string and key.  Tags are plain data:
nothing here imports a class or runs code from the record.
"""

from __future__ import annotations

import base64
import datetime
import decimal
import uuid
from typing import Any, Callable, Dict, List

CODEC = "motif-json-1"
LOSSY = "_lossy"
TAG = "$t"
MAX_DEPTH = 100
LOSSY_CHARS = 200

_NATIVE = (str, int, float, bool, type(None))


class NotRestorable(Exception):
    """The recorded value holds something that was written as ``_lossy`` (or an unknown tag)."""

    def __init__(self, what: str) -> None:
        super().__init__(what)
        self.what = what


def encode(value: Any, _depth: int = 0) -> Any:
    """``value`` as JSON-native data (dicts, lists, strings, numbers, booleans, ``None``)."""
    kind = type(value)
    if kind in _NATIVE:
        return value
    if _depth > MAX_DEPTH:
        return {LOSSY: f"{kind.__name__} nested too deep"}
    depth = _depth + 1
    if kind is list:
        return [encode(v, depth) for v in value]
    if kind is dict:
        if all(type(k) is str for k in value) and TAG not in value and LOSSY not in value:
            return {k: encode(v, depth) for k, v in value.items()}
        return {TAG: "dict", "v": [[encode(k, depth), encode(v, depth)] for k, v in value.items()]}
    if kind is tuple:
        return {TAG: "tuple", "v": [encode(v, depth) for v in value]}
    if kind in (set, frozenset):
        try:
            items = sorted(value, key=lambda v: (type(v).__name__, repr(v)))
        except Exception:                                   # noqa: BLE001
            items = list(value)
        return {TAG: kind.__name__, "v": [encode(v, depth) for v in items]}
    if kind is bytes:
        return {TAG: "bytes", "v": base64.b64encode(value).decode("ascii")}
    if kind is datetime.datetime:
        return {TAG: "datetime", "v": value.isoformat()}
    if kind is datetime.date:
        return {TAG: "date", "v": value.isoformat()}
    if kind is datetime.time:
        return {TAG: "time", "v": value.isoformat()}
    if kind is datetime.timedelta:
        return {TAG: "timedelta", "v": [value.days, value.seconds, value.microseconds]}
    if kind is decimal.Decimal:
        return {TAG: "decimal", "v": str(value)}
    if kind is uuid.UUID:
        return {TAG: "uuid", "v": str(value)}
    return {LOSSY: _repr(value)}


def _repr(value: Any) -> str:
    try:
        text = repr(value)
    except Exception:                                       # noqa: BLE001
        text = f"<{type(value).__name__}>"
    return text[:LOSSY_CHARS]


_DECODERS: Dict[str, Callable[[Any, Callable[[Any], Any]], Any]] = {
    "tuple": lambda v, d: tuple(d(x) for x in v),
    "set": lambda v, d: {d(x) for x in v},
    "frozenset": lambda v, d: frozenset(d(x) for x in v),
    "dict": lambda v, d: {d(k): d(x) for k, x in v},
    "bytes": lambda v, d: base64.b64decode(v.encode("ascii"), validate=True),
    "datetime": lambda v, d: datetime.datetime.fromisoformat(v),
    "date": lambda v, d: datetime.date.fromisoformat(v),
    "time": lambda v, d: datetime.time.fromisoformat(v),
    "timedelta": lambda v, d: datetime.timedelta(days=v[0], seconds=v[1], microseconds=v[2]),
    "decimal": lambda v, d: decimal.Decimal(v),
    "uuid": lambda v, d: uuid.UUID(v),
}


def decode(data: Any, _depth: int = 0) -> Any:
    """The value ``data`` stands for.  Raises :class:`NotRestorable` for a ``_lossy`` value, an
    unknown tag or malformed data: never a guess."""
    if type(data) in _NATIVE:
        return data
    if _depth > MAX_DEPTH:
        raise NotRestorable("nested too deep")
    depth = _depth + 1

    def inner(item: Any) -> Any:
        return decode(item, depth)

    if isinstance(data, list):
        return [inner(v) for v in data]
    if isinstance(data, dict):
        if LOSSY in data:
            raise NotRestorable(f"a value of a type the record cannot restore ({data[LOSSY]!r})")
        if TAG in data:
            name = data[TAG]
            decoder = _DECODERS.get(name) if isinstance(name, str) else None
            if decoder is None or "v" not in data:
                raise NotRestorable(f"an unknown tag {name!r}")
            try:
                return decoder(data["v"], inner)
            except NotRestorable:
                raise
            except Exception as exc:                        # noqa: BLE001
                raise NotRestorable(f"a malformed {name} value ({type(exc).__name__})") from None
        return {k: inner(v) for k, v in data.items()}
    raise NotRestorable(f"data of type {type(data).__name__}")


def has_lossy(data: Any) -> bool:
    """Whether ``data`` (as recorded) holds a value that cannot be restored."""
    stack: List[Any] = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if LOSSY in item:
                return True
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return False


def normalise(data: Any) -> Any:
    """``data`` with every ``_lossy`` repr replaced by a fixed mark, for comparing an input with
    the recorded one: a repr can hold an address that differs from run to run."""
    if isinstance(data, dict):
        if LOSSY in data:
            return {LOSSY: "*"}
        return {k: normalise(v) for k, v in data.items()}
    if isinstance(data, list):
        return [normalise(v) for v in data]
    return data


def error_record(exc: BaseException) -> Dict[str, Any]:
    """What a replay needs to raise ``exc`` again: where its class lives and its arguments."""
    kind = type(exc)
    return {"module": kind.__module__, "qualname": kind.__qualname__,
            "args": encode(list(exc.args))}


def rebuild_error(type_name: str, record: Dict[str, Any], message: str) -> BaseException:
    """The exception that was recorded, or :class:`NotRestorable`.

    The class is looked up by module and qualified name in modules the application already
    imported (a replay runs the application, so its classes are there); it must be an exception
    class, and it is built from the recorded arguments.  Nothing is imported from the record.
    """
    import builtins
    import sys

    module, qualname = record.get("module"), record.get("qualname")
    if not isinstance(module, str) or not isinstance(qualname, str):
        raise NotRestorable(f"the class of the error {type_name!r} was not recorded")
    holder: Any = builtins if module == "builtins" else sys.modules.get(module)
    if holder is None:
        raise NotRestorable(f"the module {module!r} of the error {type_name!r} is not loaded")
    for part in qualname.split("."):
        holder = getattr(holder, part, None)
        if holder is None:
            raise NotRestorable(f"the class {module}.{qualname} no longer exists")
    if not (isinstance(holder, type) and issubclass(holder, BaseException)):
        raise NotRestorable(f"{module}.{qualname} is not an exception class")
    try:
        args = decode(record.get("args", []))
        return holder(*args)
    except NotRestorable:
        raise
    except Exception as exc:                                # noqa: BLE001
        raise NotRestorable(f"the error {module}.{qualname} cannot be built from its recorded "
                            f"arguments ({type(exc).__name__}); message was {message!r}") from None
