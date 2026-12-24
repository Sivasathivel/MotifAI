"""The value codec of recorded replay (M6-3): exact where it can be, never a guess."""
from __future__ import annotations

import datetime as dt
import decimal
import json
import uuid

import pytest

from motif_ai.runtime import codec


def round_trip(value):
    return codec.decode(json.loads(json.dumps(codec.encode(value))))


@pytest.mark.parametrize("value", [
    None, True, 3, 2.5, "text", [1, [2, 3]], {"a": {"b": [1]}},
    (1, 2), {1, 2, 3}, frozenset({"a"}), {1: "x", (2, 3): "y"}, b"\x00\xff",
    dt.datetime(2026, 1, 2, 3, 4, 5, 6), dt.date(2026, 1, 2), dt.time(1, 2, 3),
    dt.timedelta(days=1, seconds=2), decimal.Decimal("1.10"),
    uuid.UUID("12345678-1234-5678-1234-567812345678"), {"nested": ({1, 2}, (3,))},
])
def test_values_come_back_equal_and_of_the_same_type(value):
    again = round_trip(value)
    assert again == value and type(again) is type(value)


def test_a_value_it_cannot_write_is_marked_lossy_and_refused_on_the_way_back():
    class Thing:
        def __repr__(self):
            return "Thing()"
    data = codec.encode({"x": Thing()})
    assert codec.has_lossy(data)
    with pytest.raises(codec.NotRestorable):
        codec.decode(data)
    assert not codec.has_lossy(codec.encode({"x": (1, 2)}))


def test_lossy_reprs_do_not_decide_whether_inputs_match():
    class Thing:
        def __repr__(self):
            return "Thing at 0x1234"
    a, b = codec.encode(Thing()), codec.encode(Thing())
    a["_lossy"], b["_lossy"] = "Thing at 0x1", "Thing at 0x2"
    assert codec.normalise(a) == codec.normalise(b)


def test_errors_are_rebuilt_by_class_and_arguments():
    try:
        raise KeyError("missing", 3)
    except KeyError as exc:
        record = codec.error_record(exc)
    again = codec.rebuild_error("KeyError", json.loads(json.dumps(record)), "")
    assert type(again) is KeyError and again.args == ("missing", 3)


def test_an_error_class_that_cannot_be_found_is_not_guessed():
    record = {"module": "no_such_module_xyz", "qualname": "Gone", "args": ["x"]}
    with pytest.raises(codec.NotRestorable):
        codec.rebuild_error("Gone", record, "x")
