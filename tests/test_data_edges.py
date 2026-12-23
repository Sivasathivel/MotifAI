"""M4b 2d: ``data`` edges from a call to the earlier calls whose results it is given."""
from __future__ import annotations

import textwrap

import pytest

from motif_ai import AgentNode, CustomLLM, Workflow
from motif_ai.core.agent_fifo import agent_fifo_settings, configure_agent_fifo
from motif_ai.runtime import rt
from motif_ai.runtime.analysis import analyse_source
from motif_ai.runtime.provenance import ProvenanceRecorder
from motif_ai.runtime.redact import build_redactor
from motif_ai.runtime.runstore import RunStore
from motif_ai.runtime.transform import transform_source


def plan_of(source):
    return analyse_source(textwrap.dedent(source), "m.py").functions[0]


# -- the analysis ------------------------------------------------------------------------------
def test_a_name_given_to_a_later_call_is_a_dependency():
    f = plan_of('''
        def run(wf):
            a = wf.send("A", "q").content
            b = wf.send("B", a).content
            return b
    ''')
    assert f.plan.deps == {1: ["a"]}
    assert f.sites[1].data_from == ["a"] and f.sites[0].data_from == []
    assert f.plan.keeps == {(1, "a")}                     # the wait for `a`, before statement 1


def test_keyword_arguments_and_lists_count():
    f = plan_of('''
        def run(wf):
            a = wf.call("s")
            b = wf.call("t")
            c = wf.call("u", x=a, y=[b, 1])
            return c
    ''')
    assert f.plan.deps == {2: ["a", "b"]}


def test_a_derived_value_is_not_a_dependency():
    f = plan_of('''
        def run(wf):
            a = wf.send("A", "q").content
            b = wf.send("B", a + "!").content
            c = wf.send("B", f"{a}").content
            d = wf.send("B", str(a)).content
            return b, c, d
    ''')
    assert f.plan.deps == {}


def test_a_rebound_name_no_longer_holds_the_result():
    f = plan_of('''
        def run(wf):
            a = wf.send("A", "q").content
            a = "plain"
            b = wf.send("B", a).content
            return b
    ''')
    assert f.plan.deps == {}


def test_a_name_rebound_inside_a_compound_statement_is_not_trusted():
    f = plan_of('''
        def run(wf, flag):
            a = wf.send("A", "q").content
            if flag:
                a = "other"
            b = wf.send("B", a).content
            return b
    ''')
    assert f.plan.deps == {}


def test_a_result_waited_for_long_before_is_still_a_dependency():
    f = plan_of('''
        def run(wf):
            a = wf.send("A", "q").content
            print(a)
            print("more")
            b = wf.send("B", a).content
            return b
    ''')
    assert f.plan.deps == {3: ["a"]} and f.plan.keeps == {(1, "a")}


def test_a_name_that_is_not_a_call_result_is_not_a_dependency():
    f = plan_of('''
        def run(wf, text):
            a = wf.send("A", text).content
            b = wf.send("B", text).content
            return a, b
    ''')
    assert f.plan.deps == {}


# -- the rewrite -------------------------------------------------------------------------------
def test_the_rewrite_keeps_the_handle_and_passes_it():
    text = transform_source(textwrap.dedent('''
        def run(wf):
            a = wf.send("A", "q").content
            b = wf.send("B", a).content
            return b
    '''), "m.py").text()
    assert "__motif_h_a = a" in text and "a = __motif_rt__.wait(a)" in text
    assert text.index("__motif_h_a = a") < text.index("a = __motif_rt__.wait(a)")
    assert "(__motif_h_a,)" in text


# -- the run store -----------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def runtime_on():
    old = agent_fifo_settings()
    configure_agent_fifo(True)
    rt.configure(True, window=8)
    yield
    rt.configure(False)
    configure_agent_fifo(old["enabled"], old["timeout_s"], old["on_timeout"])


@pytest.fixture
def store(tmp_path):
    s = RunStore(str(tmp_path / "r.db"))
    s.begin_run(run_id="r", application_id="app", argv=["a"], code_hash="h", config={}, host={})
    recorder = ProvenanceRecorder(s, "r", build_redactor(env={}), "full")
    recorder.install()
    yield s
    recorder.uninstall()
    s.close()


def workflow(*names):
    wf = Workflow("wf", memory=None)
    for n in names:
        AgentNode(wf, n, role="r", llm=CustomLLM(lambda p, context=None, n=n, **k: f"from {n}"))
    return wf


def run_source(source, wf, name="run"):
    namespace = {}
    exec(transform_source(textwrap.dedent(source), "m.py").compile(), namespace)
    return namespace[name](wf)


def graph(store):
    assert store.flush(10)
    ops = {o["op_id"]: (o["seq"], o["node_id"]) for o in store._query("SELECT * FROM ops")}
    edges = {}
    for e in store._query("SELECT * FROM op_parents"):
        edges.setdefault(ops[e["op_id"]], set()).add((ops[e["parent_id"]], e["kind"]))
    return edges


def test_the_run_store_has_a_data_edge_and_no_seq_edge_to_the_same_parent(store):
    wf = workflow("A", "B")
    run_source('''
        def run(wf):
            a = wf.send("A", "q").content
            b = wf.send("B", a).content
            return b
    ''', wf)
    edges = graph(store)
    assert edges[(2, "B")] == {((1, "A"), "data")}


def test_a_derived_argument_has_no_data_edge(store):
    wf = workflow("A", "B")
    run_source('''
        def run(wf):
            a = wf.send("A", "q").content
            b = wf.send("B", a + "!").content
            return b
    ''', wf)
    kinds = {kind for _, kind in graph(store).get((2, "B"), set())}
    assert "data" not in kinds


def test_the_data_edge_survives_other_ops_in_between(store):
    wf = workflow("A", "B", "C")
    run_source('''
        def run(wf):
            a = wf.send("A", "q").content
            c = wf.send("C", "other").content
            print(a, c)
            b = wf.send("B", a).content
            return b
    ''', wf)
    edges = graph(store)
    assert ((1, "A"), "data") in edges[(3, "B")]          # not C, which returned last


def test_the_same_agent_gets_both_fifo_and_data(store):
    wf = workflow("A")
    run_source('''
        def run(wf):
            a = wf.send("A", "q").content
            b = wf.send("A", a).content
            return b
    ''', wf)
    assert graph(store)[(2, "A")] == {((1, "A"), "fifo"), ((1, "A"), "data")}


def test_services_are_data_sources_and_sinks_too(store):
    from motif_ai import ServiceNode
    wf = workflow("A")
    ServiceNode(wf, "svc", lambda x: x)
    run_source('''
        def run(wf):
            a = wf.send("A", "q").content
            b = wf.call("svc", a)
            return b
    ''', wf)
    assert ((1, "A"), "data") in graph(store)[(2, "svc")]


def test_results_are_unchanged(store):
    wf = workflow("A", "B")
    source = '''
        def run(wf):
            a = wf.send("A", "q").content
            b = wf.send("B", a).content
            return a, b
    '''
    assert run_source(source, wf) == ("from A", "from B")


def test_an_unmanaged_target_ignores_the_dependency():
    class Thing:
        def call(self, x):
            return x
    first = rt.issue(Thing(), "call", None, (1,), {})
    assert rt.wait(rt.issue(Thing(), "call", None, (2,), {}, (first,))) == 2


def test_without_a_recorder_nothing_changes():
    wf = workflow("A", "B")
    assert run_source('''
        def run(wf):
            a = wf.send("A", "q").content
            return wf.send("B", a).content
    ''', wf) == "from B"
