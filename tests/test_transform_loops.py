"""M4b 3c: the transformer rewrites eligible loops into ``rt.loop`` (Tier S2).  Checks the shape of the
rewrite, the safety net, and that the rewritten program gives what the original gives with the
iterations run in order and at the same time."""
from __future__ import annotations

import textwrap
from types import SimpleNamespace

import pytest

from motif_ai.core.agent_fifo import agent_fifo_settings, configure_agent_fifo
from motif_ai.runtime import rt, transform
from motif_ai.runtime.transform import transform_source
from tests.test_rt import make


@pytest.fixture(autouse=True)
def fifo_on():
    old = agent_fifo_settings()
    configure_agent_fifo(True)
    yield
    rt.configure(False)
    configure_agent_fifo(old["enabled"], old["timeout_s"], old["on_timeout"])


def src(text: str) -> str:
    return textwrap.dedent(text)


# -- the shape of the rewrite ---------------------------------------------------------------------
BASIC = src('''
    def run(wf, items, results):
        for i, item in enumerate(items):
            r = wf.send("A", item).content
            results.append(r)
''')


def test_an_eligible_loop_becomes_a_generated_function_and_a_call_of_rt_loop():
    result = transform_source(BASIC, "m.py")
    text = result.text()
    assert result.loops == 1 and result.changed and result.functions == 0
    assert "def __motif_loop_3(__motif_item__, __motif_ctx__):" in text
    assert "i, item = __motif_item__" in text.replace("(i, item) =", "i, item =")   # 3.10 parenthesises
    assert "__motif_ctx__.issue(1, wf, 'send', None, ('A', item), {}).content" in text
    assert "__motif_ctx__.reduce(results.append, r)" in text
    assert "__motif_rt__.loop(enumerate(items), __motif_loop_3, ((1, 'agent', 'A', 'send', False, False),))" in text
    assert "__motif_mark__" not in text           # no early start in this function: no bracket
    result.compile()


def test_a_loop_that_is_not_eligible_is_left_as_written():
    text = transform_source(src('''
        def run(wf, items):
            prev = ""
            for item in items:
                prev = wf.send("A", prev + item).content
    '''), "m.py").text()
    assert "__motif_loop" not in text


def test_continue_becomes_return_but_not_inside_an_inner_loop():
    text = transform_source(src('''
        def run(wf, items, results):
            for item in items:
                if not item:
                    continue
                for part in item:
                    if not part:
                        continue
                    results.append(part)
                results.append(wf.send("A", item).content)
    '''), "m.py").text()
    body = text[text.index("def __motif_loop"):]
    assert body.count("return") == 1 and body.count("continue") == 1


def test_nested_managed_calls_are_numbered_in_the_order_they_run():
    result = transform_source(src('''
        def run(wf, items, results):
            for item in items:
                results.append(wf.send("A", wf.send("B", item).content).content)
    '''), "m.py")
    text = result.text()
    assert "issue(1, wf, 'send', None, ('B', item), {})" in text
    assert "issue(2, wf, 'send', None, ('A', " in text


@pytest.mark.parametrize("stmt,helper", [
    ("results += [r]", "reduce_iadd"),
    ("state['k'] = state['k'] + [r]", "reduce_concat"),
    ("state[item] = r", "reduce_setitem"),
    ("results.extend([r])", "reduce"),
    ("state |= {r}", "reduce_ior"),
    ("state[item] += 1", "reduce_item_aug"),
    ("state.count -= 1", "reduce_attr_aug"),
    ("state.setdefault(item, []).append(r)", "reduce_setdefault_append"),
    ("save(r, k=1)", "reduce_call"),
])
def test_each_kind_of_reduction_is_handed_to_the_engine(stmt, helper):
    text = transform_source(src(f'''
        import motif_ai

        @motif_ai.reduction
        def save(r, k=0):
            pass

        def run(wf, items, results, state):
            for item in items:
                r = wf.send("A", item).content
                {stmt}
    '''), "m.py").text()
    assert f"__motif_ctx__.reduce(__motif_rt__.{helper}" in text or (
        helper == "reduce" and "__motif_ctx__.reduce(results.extend" in text)


def test_a_function_with_both_kinds_of_rewrite_keeps_its_bracket():
    result = transform_source(src('''
        def run(wf, items, results):
            first = wf.send("A", "x").content
            for item in items:
                results.append(wf.send("B", item).content)
            results.append(first)
    '''), "m.py")
    text = result.text()
    assert result.functions == 1 and result.loops == 1
    assert "__motif_mark__ = __motif_rt__.enter()" in text and "__motif_rt__.loop(" in text


def test_a_loop_the_rewrite_cannot_handle_is_left_as_written(monkeypatch):
    def broken(self, node):
        raise RuntimeError("unexpected shape")
    monkeypatch.setattr(transform._LoopBody, "visit_Call", broken)
    result = transform_source(BASIC, "m.py")
    assert result.loops == 0 and not result.changed
    assert result.loop_errors and "unexpected shape" in result.loop_errors[0]
    text = result.text()
    assert "for i, item in enumerate(items):" in text.replace("for (i, item) in", "for i, item in")   # 3.10
    assert "__motif_ctx__" not in text
    assert "wf.send('A', item).content" in text            # the body is the original one


# -- the rewritten program does what the original does --------------------------------------------
def run_program(source: str, mode: str, setup=None):
    """Run ``run(wf, out, state)`` of ``source``: ``plain`` is the original, ``seq`` the rewritten
    code with the iterations in order, ``par`` with them at the same time."""
    wf, log = make(["A", "B", "C"], delay=0.01)
    out, state = [], {"k": [], "d": {}}
    namespace = {"LOG": log}
    if mode == "plain":
        code = compile(source, "prog.py", "exec")
    else:
        result = transform_source(source, "prog.py")
        assert result.loops >= 1, result.loop_errors
        code = result.compile()
        rt.configure(True, window=8, loops=(mode == "par"))
    exec(code, namespace)
    error = None
    try:
        value = namespace["run"](wf, out, state)
    except BaseException as exc:                              # noqa: BLE001
        value, error = None, f"{type(exc).__name__}: {exc}"
    finally:
        rt.configure(False)
    hist = {n: [(m.role, m.content) for m in wf.get_history(n)] for n in "ABC"}
    return SimpleNamespace(value=value, out=out, state=state, hist=hist, error=error)


def same(source: str):
    plain, seq, par = (run_program(source, m) for m in ("plain", "seq", "par"))
    for other in (seq, par):
        assert (other.value, other.out, other.state, other.hist, other.error) == \
               (plain.value, plain.out, plain.state, plain.hist, plain.error)
    return plain


PROGRAMS = {
    "pipeline with reductions": '''
def run(wf, out, state):
    for i, item in enumerate(["x", "y", "z", "w"], start=1):
        a = wf.send("A", f"{i}:{item}").content
        b = wf.send("B", a).content
        out.append(b)
        state["k"] = state["k"] + [i]
        state["d"][item] = a
    return len(out)
''',
    "continue and a conditional call": '''
def run(wf, out, state):
    for item in ["a", "", "b", "c", ""]:
        if not item:
            continue
        r = wf.send("A", item).content
        if item == "b":
            r = wf.send("C", r).content
        out.append(r)
''',
    "dynamic target": '''
def run(wf, out, state):
    for n in range(6):
        who = "ABC"[n % 3]
        out.append(wf.send(who, f"m{n}").content)
''',
    "nested calls and kwargs": '''
def run(wf, out, state):
    kw = {"refs": None}
    for item in ("p", "q", "r"):
        out.append(wf.send("A", wf.send("B", item).content, **kw).content)
''',
    "list += and zip": '''
def run(wf, out, state):
    names = ["A", "B", "C"]
    for who, text in zip(names, ["one", "two", "three"]):
        out += [wf.send(who, text).content]
''',
    "service in the body": '''
def run(wf, out, state):
    for item in range(4):
        d = wf.send("A", str(item)).content
        out.append(d.upper())
''',
    "failure in the middle": '''
def run(wf, out, state):
    for item in [1, 2, 3, 4, 5]:
        out.append(("first", item))
        r = wf.send("A", str(item)).content
        if item == 3:
            raise ValueError("stop at three")
        out.append(("second", item))
''',
    "empty and single": '''
def run(wf, out, state):
    for item in []:
        out.append(wf.send("A", "never").content)
    for item in ["only"]:
        out.append(wf.send("A", item).content)
''',
    "break-free early items": '''
def run(wf, out, state):
    for item in "abc":
        for k in range(2):
            out.append(wf.send("A", item * (k + 1)).content)
''',
}


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_the_rewritten_program_gives_the_original_result(name):
    plain = same(PROGRAMS[name])
    if name == "failure in the middle":
        assert plain.error == "ValueError: stop at three"
        assert plain.out[-1] == ("first", 3)
    if name == "empty and single":
        assert len(plain.out) == 1


def test_the_rewritten_loop_really_overlaps_the_iterations():
    import time
    wf, log = make(["A", "B"], delay=0.1)
    source = src('''
        def run(wf, out):
            for item in range(4):
                a = wf.send("A", str(item)).content
                out.append(wf.send("B", a).content)
    ''')
    namespace = {}
    exec(transform_source(source, "p.py").compile(), namespace)
    rt.configure(True, window=8, loops=True)
    out = []
    began = time.monotonic()
    namespace["run"](wf, out)
    took = time.monotonic() - began
    assert out == [f"reply B#{i}" for i in range(1, 5)]
    assert took < 0.8 * 0.85, took                    # sequential: 0.8 s


def test_the_headline_example_is_rewritten_and_compiles():
    source = open("examples/customer_ops_url.py", encoding="utf-8").read()
    result = transform_source(source, "examples/customer_ops_url.py")
    assert result.loops == 1 and not result.loop_errors
    result.compile()
