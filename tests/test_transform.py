"""M4b 2a: the S1 transformer rewrites exactly what the analyser's plan says (no import hook, no
runtime).  A stub ``rt`` runs each call at issue time and logs issue/wait, so the tests can check
placement and that results are unchanged."""
import ast
import sys
import textwrap
import types

import pytest

from motif_ai.runtime.analysis import analyse_source
from motif_ai.runtime.transform import RT_NAME, transform_source

STUB = "stub_rt_for_transform_tests"


class _Handle:
    def __init__(self, value):
        self.value = value


@pytest.fixture
def log(monkeypatch):
    events = []
    stub = types.ModuleType(STUB)

    def issue(target, method, attribute, args, kwargs, deps=()):
        events.append(("issue", method))
        value = getattr(target, method)(*args, **kwargs)
        return _Handle(getattr(value, attribute) if attribute else value)

    def wait(handle):
        events.append(("wait",))
        assert isinstance(handle, _Handle), "a handle must be waited for exactly once"
        return handle.value

    stub.issue, stub.wait = issue, wait
    stub.enter = lambda: 0
    stub.leave = lambda mark: None
    monkeypatch.setitem(sys.modules, STUB, stub)
    return events


class Fake:
    def __init__(self, events=None):
        self.events = events if events is not None else []

    def send(self, a, b, refs=None):
        self.events.append(("send", a))
        return types.SimpleNamespace(content=f"{a}:{b}")

    def call(self, *args, **kwargs):
        self.events.append(("call",) + args)
        return sum(args)

    def execute(self, *args):
        return list(args)


def run(source, name, *args, path="m.py"):
    result = transform_source(textwrap.dedent(source), path, rt_module=STUB)
    namespace = {}
    exec(result.compile(), namespace)
    return result, namespace[name](*args)


def plain(source, name, *args):
    namespace = {}
    exec(compile(textwrap.dedent(source), "m.py", "exec"), namespace)
    return namespace[name](*args)


BASIC = """
def f(a, b):
    x = a.send("p", "q").content
    y = b.call(1, 2)
    print("between")
    z = x + "!"
    return z, y
"""


def test_issue_then_wait_at_first_read(log):
    result, value = run(BASIC, "f", Fake(), Fake())
    assert result.functions == 1 and result.issued == 2
    assert log == [("issue", "send"), ("issue", "call"), ("wait",), ("wait",)]
    assert value == plain(BASIC, "f", Fake(), Fake())


def test_wait_placed_before_the_reading_statement():
    text = transform_source(textwrap.dedent(BASIC), "m.py", rt_module=STUB).text()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    assert lines.index(f"x = {RT_NAME}.wait(x)") == lines.index("z = x + '!'") - 1


def test_end_of_function_waits_for_what_is_left(log):
    source = """
    def f(a):
        r = a.send("p", "q")
        print("no read")
    """
    result, _ = run(source, "f", Fake())
    assert log == [("issue", "send"), ("wait",)]


def test_barrier_waits_for_everything_pending(log):
    source = """
    def f(a, b):
        x = a.call(1)
        y = b.call(2)
        try:
            pass
        finally:
            pass
        return 0
    """
    run(source, "f", Fake(), Fake())
    assert log == [("issue", "call"), ("issue", "call"), ("wait",), ("wait",)]


def test_plan_matches_report():
    report = analyse_source(textwrap.dedent(BASIC), "m.py")
    function = report.functions[0]
    assert sorted(function.plan.issues) == [0, 1]
    assert function.plan.waits == {3: ["x"], 4: ["y"]}
    assert [s.waited_at for s in function.sites] == [6, 7]     # the report reads the same plan


def test_args_and_keywords_keep_evaluation(log):
    source = """
    def f(a):
        r = a.send("p", "q", refs=[1, 2]).content
        return r
    """
    _, value = run(source, "f", Fake())
    assert value == "p:q"


def test_line_numbers_are_preserved():
    source = textwrap.dedent("""
    def f(a, b):
        x = a.send("p", "q").content
        y = b.call(1, 2)
        z = x + "!"
        return z, y
    """)
    result = transform_source(source, "m.py", rt_module=STUB)
    original = {n.lineno for n in ast.walk(ast.parse(source)) if hasattr(n, "lineno")}
    rewritten = {n.lineno for n in ast.walk(result.tree) if hasattr(n, "lineno")}
    assert rewritten <= original | {2}
    assert all(getattr(n, "lineno", 1) >= 1 for n in ast.walk(result.tree))
    # the original statements keep their line numbers
    guarded = result.tree.body[-1].body[-1]            # the try that brackets the function
    assert isinstance(guarded, ast.Try)
    stmts = {s.lineno for s in guarded.body}
    assert {3, 4, 5, 6} <= stmts


def test_traceback_points_at_the_users_line(log):
    source = textwrap.dedent("""
    def f(a):
        x = a.send("p", "q")
        raise ValueError("boom")
    """)
    result = transform_source(source, "m.py", rt_module=STUB)
    namespace = {}
    exec(result.compile(), namespace)
    with pytest.raises(ValueError) as info:
        namespace["f"](Fake())
    assert info.traceback[-1].lineno + 1 == 4          # pytest line is 0-based


@pytest.mark.parametrize("source", [
    "async def f(a):\n    x = a.send('p', 'q')\n    return x\n",
    "def f(a):\n    x = a.send('p', 'q')\n    yield x\n",
    "@sequential\ndef f(a):\n    x = a.send('p', 'q')\n    return x\n",
])
def test_refused_functions_are_untouched(source):
    result = transform_source(source, "m.py", rt_module=STUB)
    assert not result.changed
    assert RT_NAME not in result.text()


def test_unmodelled_calls_are_not_rewritten():
    source = """
    def f(a):
        a.send_async("p", "q")
        x = a.stream("p", "q")
        for i in range(2):
            y = a.send("p", "q")
        print(a.send("p", "q"))
        return x
    """
    result = transform_source(textwrap.dedent(source), "m.py", rt_module=STUB)
    assert not result.changed


def test_name_used_by_nested_function_is_not_hidden(log):
    source = """
    def f(a):
        def show():
            return v
        v = a.send("p", "q").content
        return show()
    """
    result, value = run(source, "f", Fake())
    assert not result.changed and value == "p:q"


def test_global_target_is_not_hidden():
    source = """
    def f(a):
        global v
        v = a.send("p", "q")
        return 1
    """
    assert not transform_source(textwrap.dedent(source), "m.py", rt_module=STUB).changed


def test_rebinding_waits_first(log):
    source = """
    def f(a):
        v = a.call(1)
        v = a.call(2)
        return v
    """
    _, value = run(source, "f", Fake())
    assert value == 2
    assert log == [("issue", "call"), ("wait",), ("issue", "call"), ("wait",)]


def test_import_goes_after_docstring_and_future():
    source = '"""doc"""\nfrom __future__ import annotations\n\ndef f(a):\n    x = a.call(1)\n    return 0\n'
    tree = transform_source(source, "m.py").tree
    assert isinstance(tree.body[2], ast.Import) and tree.body[2].names[0].asname == RT_NAME


def test_syntax_error_is_reported_not_raised():
    result = transform_source("def f(:\n    x = a.send(1)\n", "bad.py")
    assert result.error and result.tree is None and not result.changed


def test_method_and_nested_function(log):
    source = """
    class C:
        def m(self, a):
            x = a.call(1)
            return x + 1
    def outer(a):
        def inner(b):
            y = b.call(2)
            return y
        return inner(a)
    """
    namespace = {}
    result = transform_source(textwrap.dedent(source), "m.py", rt_module=STUB)
    exec(result.compile(), namespace)
    assert result.functions == 2
    assert namespace["C"]().m(Fake()) == 2 and namespace["outer"](Fake()) == 2
