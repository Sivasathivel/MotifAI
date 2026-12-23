"""Tier S1 analysis (spec 9.2, FR-INF-04/05): where a managed call may start early and where its
result is first needed.  Static: nothing here runs the analysed code."""
from __future__ import annotations

import json
import os
import sys
import textwrap

import pytest

from motif_ai.runtime.analysis import analyse_file, analyse_source, python_files


def fn(source, index=0):
    report = analyse_source(textwrap.dedent(source), "t.py")
    assert not report.error, report.error
    return report.functions[index]


def sites(source, index=0):
    return {(s.line, s.target): s for s in fn(source, index).sites}


# -- what is started early, and when it is waited for -----------------------------------------
def test_independent_calls_overlap_and_are_waited_for_at_their_first_read():
    f = fn('''
        def run(wf, text):
            a = wf.send("A", text)
            b = wf.send("B", text).content
            print(a, b)
    ''')
    a, b = f.sites
    assert (a.deferred, b.deferred) == (True, True)
    assert a.attribute is None and b.attribute == "content"
    assert a.overlapped and b.overlapped
    assert (a.waited_at, a.wait_reason) == (5, "read of a")
    assert (b.waited_at, b.wait_reason) == (5, "read of b")


def test_a_single_call_has_nothing_to_overlap_with():
    f = fn('''
        def run(wf):
            a = wf.send("A", "x")
            return a
    ''')
    assert f.sites[0].deferred and not f.sites[0].overlapped and f.overlapped == 0


def test_a_read_waits_only_for_the_names_it_reads():
    f = fn('''
        def run(wf):
            a = wf.send("A", "1")
            b = wf.send("B", "2")
            c = wf.send("C", "3")
            use(a)
            use2(b)
            use3(c)
    ''')
    assert [(s.target, s.waited_at) for s in f.sites] == [("a", 6), ("b", 7), ("c", 8)]


def test_the_end_of_the_function_waits_for_what_is_left():
    f = fn('''
        def run(wf):
            wf.beliefs
            a = wf.send("A", "x")
            x = 1
    ''')
    assert (f.sites[0].waited_at, f.sites[0].wait_reason) == (5, "end of function")


def test_the_same_text_sent_to_two_agents_does_not_count_as_a_change():
    f = fn('''
        def run(wf, text):
            a = wf.send("A", text)
            b = wf.send("B", text)
            c = wf.send("C", text + "!")
            return a, b, c
    ''')
    assert [s.deferred for s in f.sites] == [True, True, True]
    assert not [b for b in f.barriers if b.kind == "mutation"]


@pytest.mark.parametrize("method", ["send", "call", "execute"])
def test_all_three_deferrable_methods_are_recognised(method):
    f = fn(f'''
        def run(x):
            a = x.{method}("A", "q")
            return a
    ''')
    assert f.sites[0].deferred and f.sites[0].method == method


# -- barriers -----------------------------------------------------------------------------------
BARRIERS = {
    "return": "return 1",
    "raise": "raise ValueError()",
    "assert": "assert flag",
    "try": "try:\n                pass\n            finally:\n                pass",
    "with": "with open('f') as h:\n                pass",
    "del": "del other",
    "global": "global G",
    "unmodelled-exec": "exec('1')",
    "unmodelled-eval": "eval('1')",
    "unmodelled-locals": "locals()",
    "unmodelled-vars": "vars()",
    "unmodelled-globals": "globals()",
    "unmodelled-compile": "compile('1', 'f', 'eval')",
}


@pytest.mark.parametrize("name", sorted(BARRIERS))
def test_each_barrier_waits_for_everything_pending(name):
    body = BARRIERS[name]
    source = f'''
        def run(wf, flag, other):
            a = wf.send("A", "1")
            b = wf.send("B", "2")
            {body}
    '''
    f = fn(source)
    assert [s.waited_at for s in f.sites] == [5, 5], name
    assert all(s.wait_reason.startswith("barrier") for s in f.sites)
    assert f.barriers[0].waits_for == ["a", "b"]


@pytest.mark.parametrize("api", ["get_history", "get_memory_state", "memory_graph", "memory_health",
                                 "latest_node", "dump", "remember", "clear_history",
                                 "run_maintenance"])
def test_memory_inspection_calls_are_barriers(api):
    f = fn(f'''
        def run(wf):
            a = wf.send("A", "1")
            wf.{api}("A")
            return 1
    ''')
    assert f.sites[0].waited_at == 4 and f.barriers[0].kind == "memory-inspection"


def test_a_match_statement_is_a_barrier():
    if sys.version_info < (3, 10):
        pytest.skip("match needs 3.10")
    f = fn('''
        def run(wf, v):
            a = wf.send("A", "1")
            match v:
                case 1:
                    pass
            return 1
    ''')
    assert f.sites[0].waited_at == 4 and f.barriers[0].kind == "unmodelled"


def test_a_managed_call_that_is_not_started_early_waits_for_what_is_pending():
    f = fn('''
        def run(wf):
            a = wf.send("A", "1")
            wf.send("B", "2")
            b = wf.stream("A", "3")
            c = wf.send_async("A", "4")
            d = fn(wf.send("A", "5"))
            return a
    ''')
    by_line = {s.line: s for s in f.sites}
    assert by_line[3].deferred and by_line[3].waited_at == 4
    for line in (4, 5, 6, 7):
        assert not by_line[line].deferred and by_line[line].reason
    assert "not a plain" in by_line[7].reason and "not started early" in by_line[5].reason


@pytest.mark.parametrize("form", [
    "x, y = wf.send('A', 'q'), 1", "obj.attr = wf.send('A', 'q')", "d['k'] = wf.send('A', 'q')",
    "a = b = wf.send('A', 'q')", "a = wf.send('A', *args)", "a = wf.send('A', **kw)",
    "a: str = wf.send('A', 'q')", "a += wf.send('A', 'q')", "a = [wf.send('A', 'q')]",
    "a = [wf.send(n, 'q') for n in names]",
    "a = wf.send('A', 'q').content.strip()", "a = await_it(wf.send('A', 'q'))",
    "a = wf.send('A', 'q') if cond else None", "(a := wf.send('A', 'q'))"])
def test_other_forms_are_not_started_early(form):
    f = fn(f'''
        def run(wf, args, kw, names, cond, obj, d, a=0):
            {form}
            return 1
    ''')
    assert f.sites and not any(s.deferred for s in f.sites), form


# -- compound statements, nested scopes -------------------------------------------------------
def test_a_call_inside_a_compound_statement_stays_where_it_is():
    for head in ("if cond:", "for i in range(3):", "while cond:"):
        f = fn(f'''
            def run(wf, cond):
                {head}
                    a = wf.send("A", "q")
                    break
        ''')
        assert not f.sites[0].deferred and "compound" in f.sites[0].reason, head


def test_a_compound_statement_that_does_not_touch_a_pending_name_does_not_wait():
    f = fn('''
        def run(wf, items):
            a = wf.send("A", "q")
            for i in items:
                total = i * 2
            if items:
                x = 1
            return a
    ''')
    assert f.sites[0].waited_at == 8 and f.sites[0].wait_reason.startswith("barrier")


def test_a_compound_statement_that_reads_a_pending_name_waits_there():
    f = fn('''
        def run(wf, items):
            a = wf.send("A", "q")
            b = wf.send("B", "q")
            for i in items:
                use(a)
            return b
    ''')
    assert (f.sites[0].waited_at, f.sites[0].wait_reason) == (5, "read of a")


@pytest.mark.parametrize("inner", ["return 1", "raise E()",
                                   "try:\n                    pass\n                finally:\n                    pass",
                                   "with cm:\n                    pass", "exec('1')"])
def test_a_barrier_inside_a_compound_statement_makes_it_a_barrier(inner):
    f = fn(f'''
        def run(wf, cond, cm):
            a = wf.send("A", "q")
            if cond:
                {inner}
            x = 1
    ''')
    assert f.sites[0].waited_at == 4 and f.sites[0].wait_reason.startswith("barrier")


def test_a_nested_function_that_mentions_a_pending_name_waits_where_it_is_defined():
    f = fn('''
        def run(wf):
            a = wf.send("A", "q")
            def later():
                return a
            b = wf.send("B", "q")
            return later, b
    ''')
    # a name a nested function mentions is never hidden behind a handle (M4b 2a)
    assert not f.sites[0].deferred and "nested function" in f.sites[0].reason


def test_a_lambda_that_captures_a_pending_name_waits_where_it_is_defined():
    f = fn('''
        def run(wf):
            a = wf.send("A", "q")
            g = lambda: a
            return g
    ''')
    assert not f.sites[0].deferred and "nested function" in f.sites[0].reason


def test_a_nested_function_is_analysed_on_its_own_and_its_return_is_not_ours():
    report = analyse_source(textwrap.dedent('''
        def outer(wf):
            a = wf.send("A", "q")
            def inner(x):
                b = x.send("B", "q")
                return b
            c = wf.send("C", "q")
            return a, c
    '''))
    names = [f.qualname for f in report.functions]
    assert names == ["outer", "outer.<locals>.inner"]
    outer, inner = report.functions
    assert outer.sites[0].deferred and outer.sites[0].waited_at == 8   # not at the nested return
    assert inner.sites[0].deferred and inner.sites[0].waited_at == 6


def test_a_class_defined_in_a_function_is_a_barrier():
    f = fn('''
        def run(wf):
            a = wf.send("A", "q")
            class K:
                pass
            return a
    ''')
    assert f.sites[0].waited_at == 4 and f.barriers[0].kind == "unmodelled"


def test_methods_get_qualified_names():
    report = analyse_source(textwrap.dedent('''
        class W:
            def go(self):
                a = self.send("A", "q")
                return a
            class Inner:
                def deep(self):
                    pass
    '''))
    assert [f.qualname for f in report.functions] == ["W.go", "W.Inner.deep"]


# -- rebinding, deleting, changing arguments --------------------------------------------------
@pytest.mark.parametrize("rebind", ["a = 5", "a += 1", "for a in items:\n                pass",
                                    "import os as a", "def a():\n                pass", "(a := 3)",
                                    "a, b = 1, 2"])
def test_rebinding_a_pending_name_waits_first(rebind):
    f = fn(f'''
        def run(wf, items):
            a = wf.send("A", "q")
            {rebind}
            return 1
    ''')
    assert f.sites[0].waited_at == 4 and f.sites[0].wait_reason == "read of a", rebind


def test_a_name_reassigned_to_a_new_call_waits_for_the_old_one_first():
    f = fn('''
        def run(wf):
            a = wf.send("A", "1")
            a = wf.send("B", "2")
            return a
    ''')
    first, second = f.sites
    assert first.waited_at == 4 and first.wait_reason == "read of a"
    assert second.waited_at == 5 and not first.overlapped


@pytest.mark.parametrize("change", ["items.append(1)", "items[0] = 1", "items.x = 1",
                                    "items += [1]", "helper(items)", "del items[0]",
                                    "items.sort()"])
def test_changing_a_list_given_as_refs_waits_for_the_call(change):
    f = fn(f'''
        def run(wf, items, helper):
            a = wf.send("A", "q", refs=items)
            {change}
            return a
    ''')
    assert f.sites[0].waited_at == 4, change
    assert any(b.kind in ("mutation", "del") for b in f.barriers)


def test_reading_a_list_given_as_refs_is_not_a_change_but_passing_it_on_is_assumed_to_be():
    plain = fn("""
        def run(wf, items):
            a = wf.send("A", "q", refs=items)
            n = items[0]
            return a, n
    """)
    assert not [b for b in plain.barriers if b.kind == "mutation"]
    assert plain.sites[0].waited_at == 5            # at the return, not at the read
    passed_on = fn("""
        def run(wf, items):
            a = wf.send("A", "q", refs=items)
            n = len(items)
            return a, n
    """)
    assert passed_on.sites[0].waited_at == 4        # len(items) might be any function: assumed to change it


@pytest.mark.parametrize("method", ["call", "execute"])
def test_every_argument_of_call_and_execute_counts(method):
    f = fn(f'''
        def run(svc, data, helper):
            a = svc.{method}("S", data)
            helper(data)
            return a
    ''')
    assert f.sites[0].waited_at == 4 and f.barriers[0].kind == "mutation"


def test_passing_an_unrelated_name_to_a_function_does_not_wait():
    f = fn('''
        def run(wf, other, helper):
            a = wf.send("A", "q")
            helper(other)
            return 1
    ''')
    assert f.sites[0].waited_at == 5 and f.sites[0].wait_reason.startswith("barrier")
    assert f.sites[0].waited_at != 4


# -- functions that are refused or opted out --------------------------------------------------
def test_async_functions_are_refused_with_the_reason_and_their_calls_are_listed():
    f = fn('''
        async def run(wf):
            a = wf.send_async("A", "q")
            return await a
    ''')
    assert f.status == "refused" and "async" in f.reason
    assert f.sites and not f.sites[0].deferred


def test_generators_are_refused():
    f = fn('''
        def run(wf):
            a = wf.send("A", "q")
            yield a
    ''')
    assert f.status == "refused" and "generator" in f.reason and not f.sites[0].deferred


def test_a_yield_in_a_nested_function_does_not_make_the_outer_one_a_generator():
    f = fn('''
        def run(wf):
            a = wf.send("A", "q")
            def gen():
                yield 1
            return a
    ''')
    assert f.status == "analysed" and f.sites[0].deferred


@pytest.mark.parametrize("decorator", ["@sequential", "@motif_ai.sequential", "@sequential()",
                                       "@motif_ai.sequential()"])
def test_the_sequential_decorator_opts_a_function_out(decorator):
    f = fn(f'''
        {decorator}
        def run(wf):
            a = wf.send("A", "q")
            return a
    ''')
    assert f.status == "opted-out" and not f.sites[0].deferred


# -- modules ----------------------------------------------------------------------------------
def test_module_level_calls_are_listed_and_not_started_early():
    report = analyse_source(textwrap.dedent('''
        wf = make()
        reply = wf.send("A", "q")
        class K:
            x = wf.send("B", "q")
        def f():
            pass
    '''))
    assert [(s.line, s.method) for s in report.module_sites] == [(3, "send"), (5, "send")]
    assert all(not s.deferred and "module-level" in s.reason for s in report.module_sites)


def test_a_file_that_cannot_be_parsed_is_reported_not_raised(tmp_path):
    bad = analyse_source("def broken(:\n")
    assert "SyntaxError" in bad.error and bad.functions == []
    path = tmp_path / "bin.py"
    path.write_bytes(b"\xff\xfe\x00bad")
    assert "UnicodeDecodeError" in analyse_file(str(path)).error
    assert "No such file" in analyse_file(str(tmp_path / "missing.py")).error
    assert analyse_source("").functions == [] and not analyse_source("").error


def test_functions_in_blocks_are_found():
    report = analyse_source(textwrap.dedent('''
        if True:
            def a(): pass
        try:
            def b(): pass
        except Exception:
            pass
    '''))
    assert sorted(f.qualname for f in report.functions) == ["a", "b"]


def test_a_method_called_send_on_something_else_is_still_listed():
    """The analysis cannot know the type; at run time a non-managed target runs as written."""
    f = fn('''
        def run(sock):
            n = sock.send(b"x")
            return n
    ''')
    assert f.sites[0].method == "send" and f.sites[0].deferred


def test_the_analysis_never_raises_and_is_repeatable_on_real_code():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    count = 0
    for folder in ("motif_ai", "tests", "examples"):
        for path in python_files(os.path.join(root, folder)):
            first, second = analyse_file(path), analyse_file(path)
            def dump(o):
                if isinstance(o, (set, frozenset)):
                    return sorted(o)
                return {k: v for k, v in o.__dict__.items() if k != "node"}
            assert json.dumps(first, default=dump, sort_keys=True) == \
                json.dumps(second, default=dump, sort_keys=True)
            count += 1
    assert count > 100


def test_python_files_skips_virtualenvs_hidden_and_build_folders(tmp_path):
    for rel in ("a.py", "pkg/b.py", ".hidden/c.py", "venv/lib/d.py", "build/e.py",
                "x/site-packages/f.py", "__pycache__/g.py", "pkg/data.txt", "y.egg-info/h.py"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n")
    (tmp_path / "venv" / "pyvenv.cfg").write_text("")
    found = sorted(os.path.relpath(p, tmp_path) for p in python_files(str(tmp_path)))
    assert found == ["a.py", os.path.join("pkg", "b.py")]
    assert python_files(str(tmp_path / "a.py")) == [str(tmp_path / "a.py")]


def test_totals_add_up():
    report = analyse_source(textwrap.dedent('''
        def a(wf):
            x = wf.send("A", "1")
            y = wf.send("B", "2")
            return x, y
        async def b(wf):
            pass
        @sequential
        def c(wf):
            pass
        top = wf.send("A", "q")
    '''))
    totals = report.totals()
    assert totals == {"functions": 3, "refused": 1, "opted_out": 1, "sites": 3,
                      "deferred": 2, "overlapped": 2}


def test_a_call_inside_a_lambda_is_the_lambdas_own_and_is_not_started_early():
    f = fn("""
        def run(wf):
            g = lambda: wf.send("A", "q")
            return g
    """)
    assert not any(s.deferred for s in f.sites)


def test_a_nonlocal_statement_is_a_barrier():
    report = analyse_source(textwrap.dedent("""
        def outer(wf):
            count = 0
            def inner():
                a = wf.send("A", "q")
                nonlocal count
                count += 1
                return a
            return inner
    """))
    inner = report.functions[1]
    assert (inner.sites[0].waited_at, inner.sites[0].wait_reason) == (6, "barrier: nonlocal")
    assert inner.barriers[0].kind == "nonlocal" and inner.barriers[0].waits_for == ["a"]
