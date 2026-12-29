"""M4b 3b: the loop engine (``rt.loop``, ``runtime/looprt.py``) and Ordering Contract v1
(``runtime/ordering.py``), driven by hand-written bodies (the transformer arrives in 3c)."""
from __future__ import annotations

import threading
import time

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from motif_ai import ServiceNode
from motif_ai.core.agent_fifo import agent_fifo_settings, configure_agent_fifo
from motif_ai.runtime import ordering, rt
from motif_ai.runtime.config import ConfigError
from motif_ai.runtime.ordering import DefaultRule, OrderingError, OrderingRuleError, build_rule
from tests.test_rt import Log, make, memory_config


@pytest.fixture(autouse=True)
def runtime_on():
    old = agent_fifo_settings()
    configure_agent_fifo(True)
    rt.configure(True, window=8, loops=True)
    yield
    rt.configure(False)
    configure_agent_fifo(old["enabled"], old["timeout_s"], old["on_timeout"])


def site(position, kind, target, method="send", repeats=False, reads=False):
    return (position, kind, target, method, repeats, reads)


def two_step(wf, results):
    """``r = A.send(item); s = B.send(r); results.append(s)`` for each item."""
    def body(item, ctx):
        r = ctx.issue(1, wf, "send", "content", ("A", f"a{item}"), {})
        s = ctx.issue(2, wf, "send", "content", ("B", f"b{item} {r}"), {})
        ctx.reduce(results.append, s)
    return body


SITES = [site(1, "agent", "A"), site(2, "agent", "B")]


def starts(log, agent):
    return [e[1] for e in log.events if e[0] == "start" and e[1].startswith(agent + "#")]


# -- overlap and equality with a sequential run ------------------------------------------------
def test_iterations_overlap_and_give_the_sequential_result():
    wf, log = make(["A", "B"], delay=0.15)
    results = []
    began = time.monotonic()
    rt.loop(list(range(4)), two_step(wf, results), SITES)
    took = time.monotonic() - began
    assert results == [f"reply B#{i}" for i in range(1, 5)]
    assert starts(log, "A") == [f"A#{i}" for i in range(1, 5)]
    assert took < 0.15 * 8 * 0.85, took            # sequential would be 1.2 s


def test_the_agents_histories_equal_a_sequential_run():
    def run(on):
        rt.configure(on, window=8, loops=True)
        wf, log = make(["A", "B"], delay=0.02)
        results = []
        rt.loop(list(range(5)), two_step(wf, results), SITES)
        hist = {n: [(m.role, m.content) for m in wf.get_history(n)] for n in ("A", "B")}
        return results, hist
    assert run(True) == run(False)


def test_a_dynamic_target_keeps_each_agents_order():
    wf, log = make(["A", "B"], delay=0.03)
    seen = []

    def body(item, ctx):
        name = "A" if item % 2 == 0 else "B"
        ctx.issue(1, wf, "send", "content", (name, f"m{item}"), {})
        ctx.reduce(seen.append, item)
    rt.loop(list(range(6)), body, [site(1, "dynamic", "name")])
    assert seen == list(range(6))
    assert [m.content for m in wf.get_history("A") if m.role == "user"] == ["m0", "m2", "m4"]
    assert [m.content for m in wf.get_history("B") if m.role == "user"] == ["m1", "m3", "m5"]


def test_reductions_are_committed_in_iteration_order_whatever_finishes_first():
    wf, log = make(["A"], delay=0.0)
    out = []

    def body(item, ctx):
        time.sleep(0.2 if item == 0 else 0.0)        # iteration 0 finishes last
        ctx.reduce(out.append, item)
    rt.loop(list(range(5)), body, [])
    assert out == [0, 1, 2, 3, 4]


def test_a_service_called_by_name_keeps_iteration_order():
    wf, _ = make(["A"])
    seen = []
    ServiceNode(wf, "svc", lambda x: (time.sleep(0.02), seen.append(x), x)[2])

    def body(item, ctx):
        ctx.issue(1, wf, "call", None, ("svc", item), {})
    rt.loop(list(range(6)), body, [site(1, "service", "svc", "call")])
    assert seen == list(range(6))


# -- when it runs in order instead ---------------------------------------------------------------
def thread_names(items, loops=True, **kw):
    rt.configure(True, window=8, loops=loops)
    names = []

    def body(item, ctx):
        names.append(threading.current_thread().name)
    rt.loop(items, body, [])
    return names


def test_it_runs_in_order_on_the_calling_thread_when_it_may_not_overlap():
    here = threading.current_thread().name
    assert thread_names(list(range(3)), loops=False) == [here] * 3        # runtime.loops off
    rt.configure(False)
    names = []
    rt.loop([1, 2, 3], lambda i, c: names.append(threading.current_thread().name), [])
    assert names == [here] * 3                                                # runtime off
    assert thread_names([1]) == [here]                                        # one item
    assert thread_names(x for x in range(3)) == [here] * 3                    # a generator
    configure_agent_fifo(False)
    assert thread_names(list(range(3))) == [here] * 3                         # no agent queues


def test_the_iterations_run_on_the_loop_pool():
    names = thread_names(list(range(4)))
    assert all(n.startswith("motif-loop") for n in names)


def test_which_iterables_are_read_in_full_first():
    from motif_ai.runtime.looprt import _plain
    data = {"a": 1}
    assert all(_plain(x) for x in ([1], (1,), range(3), data.keys(), data.values(), data.items(),
                                   enumerate([1]), zip([1], (2,)), enumerate(zip([1], [2]))))
    assert not any(_plain(x) for x in ((i for i in range(3)), iter([1]), map(str, [1]),
                                       enumerate(i for i in range(3)), zip([1], (i for i in [2])),
                                       open(__file__)))


def test_a_loop_started_inside_an_iteration_runs_in_order():
    inner = []

    def outer(item, ctx):
        rt.loop([1, 2, 3], lambda i, c: inner.append((item, threading.current_thread().name)), [])
    rt.loop([0, 1], outer, [])
    assert all(n.startswith("motif-loop") for _, n in inner) and len(inner) == 6
    assert [t for _, t in inner[:3]] == [inner[0][1]] * 3            # one thread per outer item


def test_the_window_bounds_the_iterations_in_flight():
    rt.configure(True, window=2, loops=True)
    now, peak, lock = [0], [0], threading.Lock()

    def body(item, ctx):
        with lock:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        time.sleep(0.05)
        with lock:
            now[0] -= 1
    rt.loop(list(range(8)), body, [])
    assert peak[0] == 2


# -- effects and conflicts ----------------------------------------------------------------------
def test_an_effectful_call_waits_for_every_earlier_iteration_to_finish():
    wf, _ = make(["A"])
    events, lock = [], threading.Lock()

    def eff(item):
        with lock:
            events.append(("eff", item))
    ServiceNode(wf, "eff", eff, effects=True)

    def body(item, ctx):
        time.sleep(0.15 if item == 0 else 0.01)
        ctx.issue(1, wf, "call", None, ("eff", item), {})
        with lock:
            events.append(("done", item))
    rt.loop(list(range(4)), body, [site(1, "service", "eff", "call")])
    assert [e for e in events if e[0] == "eff"] == [("eff", i) for i in range(4)]
    # no iteration's effect before the earlier iteration was done
    for i in range(1, 4):
        assert events.index(("done", i - 1)) < events.index(("eff", i))


def test_a_call_that_reads_another_agents_notes_waits_for_the_agents_earlier_calls():
    wf, log = make(["A", "B"], delay=0.05, memory=memory_config())
    seen = []

    def body(item, ctx):
        ctx.issue(1, wf, "send", "content", ("B", f"b{item}"), {})
        reply = ctx.issue(2, wf, "send", "content", ("A", f"a{item}"), {"refs": ["B"]})
        ctx.reduce(seen.append, reply)
    rt.loop(list(range(3)), body, [site(1, "agent", "B"), site(2, "agent", "A", reads=True)])
    events = [e for e in log.events if e[0] in ("start", "end")]
    order = [f"{e[0]} {e[1]}" for e in events]
    # A's call i reads B's notes: B's later calls must not have started before it ended
    for i in (1, 2):
        assert order.index(f"end A#{i}") < order.index(f"start B#{i + 1}") if i < 3 else True
    assert seen == [f"reply A#{i}" for i in (1, 2, 3)]


# -- failure ------------------------------------------------------------------------------------
def failing_body(wf, out, fail_at):
    def body(item, ctx):
        ctx.reduce(out.append, ("first", item))
        ctx.issue(1, wf, "call", None, ("step", item), {})
        ctx.reduce(out.append, ("second", item))
    return body


def test_the_earliest_failure_is_raised_and_reductions_follow_the_sequential_run():
    wf, _ = make(["A"])
    ran = []

    def step(item):
        ran.append(item)
        if item == 2:
            raise ValueError("two")
        time.sleep(0.05)
    ServiceNode(wf, "step", step)
    out = []
    with pytest.raises(ValueError, match="two"):
        rt.loop(list(range(8)), failing_body(wf, out, 2), [site(1, "service", "step", "call")])
    # sequential: 0 and 1 complete, 2 appends "first" and then fails
    assert out == [("first", 0), ("second", 0), ("first", 1), ("second", 1), ("first", 2)]
    assert not any(i > 4 for i in ran)                     # the later ones were stopped


def test_two_failures_raise_the_earlier_and_note_the_other():
    wf, _ = make(["A"])

    def make_step(i):
        def step():
            time.sleep(0.05 if i == 3 else 0.2)
            if i in (1, 3):
                raise ValueError(f"fail {i}")
        return step
    for i in range(5):
        ServiceNode(wf, f"s{i}", make_step(i))

    def body(item, ctx):
        ctx.issue(1, wf, "call", None, (f"s{item}",), {})
    with pytest.raises(ValueError, match="fail 1") as caught:
        rt.loop(list(range(5)), body, [site(1, "service", "*", "call")])
    assert any("iteration 3" in n for n in getattr(caught.value, "__notes__", []))


def test_a_system_exit_in_an_iteration_is_raised_in_the_caller():
    def body(item, ctx):
        if item == 1:
            raise SystemExit(3)
    with pytest.raises(SystemExit):
        rt.loop(list(range(4)), body, [])


def test_a_reduction_that_raises_fails_the_loop_where_a_sequential_run_would():
    out = []

    def boom(x):
        if x == 2:
            raise KeyError("bad")
        out.append(x)

    def body(item, ctx):
        ctx.reduce(boom, item)
    with pytest.raises(KeyError):
        rt.loop(list(range(5)), body, [])
    assert out == [0, 1]


def test_the_loop_can_be_used_again_after_a_failure():
    wf, _ = make(["A"])
    ServiceNode(wf, "step", lambda i: 1 / (i - 1))
    with pytest.raises(ZeroDivisionError):
        rt.loop(list(range(4)), failing_body(wf, [], 1), [site(1, "service", "step", "call")])
    out = []
    rt.loop(list(range(3)), lambda i, c: c.reduce(out.append, i), [])
    assert out == [0, 1, 2]


# -- the rule -------------------------------------------------------------------------------------
class Never:
    def may_issue(self, gate):
        return False


def test_a_rule_that_always_says_no_slows_the_run_but_cannot_deadlock_it():
    rt.configure(True, window=8, loops=True, rule=Never())
    wf, log = make(["A", "B"], delay=0.01)
    results = []
    rt.loop(list(range(4)), two_step(wf, results), SITES)
    assert results == [f"reply B#{i}" for i in range(1, 5)]


def test_a_rule_that_raises_fails_the_iteration_with_a_clear_error():
    class Broken:
        def may_issue(self, gate):
            raise RuntimeError("rule bug")
    rt.configure(True, window=8, loops=True, rule=Broken())
    wf, _ = make(["A", "B"], delay=0.1)       # the lowest iteration is never asked: keep it busy
    with pytest.raises(OrderingRuleError, match="rule bug"):
        rt.loop(list(range(3)), two_step(wf, []), SITES)


def test_the_rule_sees_the_call_the_iteration_and_the_earlier_iterations():
    seen = []

    class Spy(DefaultRule):
        def may_issue(self, gate):
            seen.append(gate)
            return super().may_issue(gate)
    rt.configure(True, window=8, loops=True, rule=Spy())
    wf, _ = make(["A", "B"], delay=0.02)
    rt.loop(list(range(3)), two_step(wf, []), SITES)
    gates = [g for g in seen if g.iteration > 0]
    assert gates and all(g.kind == "agent" and g.target in ("A", "B") for g in gates)
    assert all(len(g.earlier) == g.iteration for g in gates)
    assert {s.position for s in gates[0].sites} == {1, 2}


# -- the contract ---------------------------------------------------------------------------------
def test_without_a_factory_the_default_rule_is_used():
    assert isinstance(build_rule({}), DefaultRule)


def make_factory(tmp_path, monkeypatch, text):
    import importlib
    import sys
    name = "ordmod_" + tmp_path.name.replace("-", "_").replace(".", "_")
    (tmp_path / f"{name}.py").write_text(text)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    monkeypatch.setattr(sys, "modules", sys.modules)      # the module is dropped with the test
    return name


def test_a_factory_is_given_the_default_rule_and_may_wrap_it(tmp_path, monkeypatch):
    name = make_factory(tmp_path, monkeypatch, "class R:\n    def __init__(self, d): self.d = d\n"
                 "    def may_issue(self, g): return self.d.may_issue(g)\n"
                 "def factory(default): return R(default)\n")
    rule = build_rule({"MOTIF_AGENTOS_ORDERING": f"{name}:factory"})
    assert type(rule).__name__ == "R" and isinstance(rule.d, DefaultRule)


@pytest.mark.parametrize("spec,text", [
    ("nocolon", "expected 'package.module:factory'"),
    ("no_such_module_xyz:f", "cannot load"),
    ("ordmod:missing", "cannot load"),
    ("ordmod:not_callable", "is not callable"),
    ("ordmod:raises", "failed: RuntimeError"),
    ("ordmod:no_rule", "did not return a rule"),
])
def test_an_unusable_factory_is_a_config_error_never_a_fallback(tmp_path, monkeypatch, spec, text):
    name = make_factory(tmp_path, monkeypatch, "not_callable = 3\n"
                        "def raises(d): raise RuntimeError('x')\n"
                        "def no_rule(d): return object()\n")
    with pytest.raises(OrderingError, match=text) as caught:
        build_rule({"MOTIF_AGENTOS_ORDERING": spec.replace("ordmod", name)})
    assert isinstance(caught.value, ConfigError)


def test_the_launcher_turns_a_bad_factory_into_a_launch_error(tmp_path, monkeypatch):
    from motif_ai.runtime.launcher import LaunchError, run_application
    script = tmp_path / "app.py"
    script.write_text("print('ran')\n")
    env = {"MOTIF_AGENTOS_ORDERING": "no_such_module_xyz:f", "MOTIF_AI_DATA_DIR": str(tmp_path / "data")}
    with pytest.raises(LaunchError, match="MOTIF_AGENTOS_ORDERING"):
        run_application(str(script), [], env=env)


def test_the_default_rule_on_a_hand_made_gate():
    sites = ordering.site_limits([(1, "agent", "A", False, False), (2, "agent", "*", False, False),
                                  (3, "agent", "B", True, False), (4, "service", "*", False, False)])
    rule = DefaultRule()

    def gate(kind, target, earlier, reads=frozenset()):
        return ordering.Gate(1, 9, kind, target, reads, sites,
                             tuple(ordering.Earlier(i, p, f) for i, (p, f) in enumerate(earlier)))
    assert rule.may_issue(gate("agent", "A", [(0, True)]))              # finished
    assert not rule.may_issue(gate("agent", "A", [(0, False)]))         # may still call A
    assert not rule.may_issue(gate("agent", "Z", [(1, False)]))         # the dynamic site is ahead
    assert rule.may_issue(gate("agent", "Z", [(2, False)]))             # past it
    assert not rule.may_issue(gate("agent", "B", [(3, False)]))         # inside an inner loop
    assert rule.may_issue(gate("agent", "B", [(4, False)]))             # left it
    assert not rule.may_issue(gate("service", "s", [(3, False)]))       # a service site is ahead
    assert rule.may_issue(gate("service", "s", [(4, False)]))
    assert not rule.may_issue(gate("agent", "Q", [(3, False)], reads=frozenset({"B"})))


# -- a property: the order of calls to every agent is the sequential one ---------------------------
@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(plan=st.lists(st.tuples(st.booleans(), st.booleans(), st.booleans()), min_size=2, max_size=6),
       delays=st.lists(st.sampled_from([0.0, 0.005, 0.02]), min_size=3, max_size=3))
def test_calls_to_each_agent_come_in_iteration_order(plan, delays):
    wf, log = make(["A", "B", "C"], delay={"A": delays[0], "B": delays[1], "C": delays[2]})
    agents = ["A", "B", "C"]
    sites = [site(k + 1, "agent", agents[k]) for k in range(3)]

    def body(item, ctx):
        for k, name in enumerate(agents):
            if plan[item][k]:
                ctx.issue(k + 1, wf, "send", "content", (name, f"m{item}"), {})
    rt.loop(list(range(len(plan))), body, sites)
    for k, name in enumerate(agents):
        expected = [f"m{i}" for i in range(len(plan)) if plan[i][k]]
        assert [m.content for m in wf.get_history(name) if m.role == "user"] == expected


# -- cancellation of a call that was queued behind a failing one ------------------------------------
def test_a_later_iterations_queued_call_is_cancelled_when_an_earlier_iteration_fails():
    wf, log = make(["A", "B"], delay=0.2, fail=("A",))
    # iteration 0 calls A (slow, then fails); iteration 1 queues its call to A behind it

    def body(item, ctx):
        ctx.issue(1, wf, "send", "content", ("A", f"m{item}"), {})
    with pytest.raises(RuntimeError, match="A failed"):
        rt.loop([0, 1, 2], body, [site(1, "agent", "A")])
    assert [e for e in log.events if e[0] == "start"] == [("start", "A#1")]


def test_a_read_of_another_agents_notes_waits_for_that_agents_call_in_flight():
    wf, log = make(["A", "B"], delay=0.2, memory=memory_config())
    order = []

    def body(item, ctx):
        if item == 0:
            ctx.issue(1, wf, "send", "content", ("B", "b0"), {})
            order.append("b0 done")
        else:
            order.append("a1 asks")
            ctx.issue(2, wf, "send", "content", ("A", "a1"), {"refs": ["B"]})
            order.append("a1 done")
    rt.loop([0, 1], body, [site(1, "agent", "B"), site(2, "agent", "A", reads=True)])
    events = [(e[0], e[1]) for e in log.events]
    assert events.index(("end", "B#1")) < events.index(("start", "A#1"))
    assert order.index("b0 done") < order.index("a1 done")


def test_a_graph_search_agent_waits_for_every_earlier_iteration_to_finish():
    from motif_ai import MaintenanceConfig, MemoryConfig
    graph = MemoryConfig(durable=False, require_vectors=False, min_similarity=None, ledger_tokens=0,
                         search_scope="graph", maintenance=MaintenanceConfig(enabled=False))
    wf, log = make(["A", "B"], delay=0.05, memory=graph)
    done = []

    def body(item, ctx):
        if item == 0:
            time.sleep(0.2)                                  # the first iteration is slow
            ctx.issue(1, wf, "send", "content", ("B", "slow"), {})
            done.append(0)
        else:
            ctx.issue(1, wf, "send", "content", ("A", f"fast{item}"), {})     # reads everything
            done.append(item)
    rt.loop([0, 1, 2], body, [site(1, "agent", "B"), site(1, "agent", "A")])
    assert done == [0, 1, 2]
    names = [(e[0], e[1]) for e in log.events]
    assert names.index(("end", "B#1")) < names.index(("start", "A#1"))


# -- the commit helpers of the wider reductions -------------------------------------------------
def test_the_commit_helpers_do_what_the_statement_says():
    class P:
        n = 10
    p, d, g, s = P(), {"a": 5}, {}, {1}
    rt.reduce_attr_aug(rt.iadd, p, "n", 3)
    rt.reduce_attr_aug(rt.isub, p, "n", 1)
    rt.reduce_item_aug(rt.iadd, d, "a", 4)
    rt.reduce_item_aug(rt.isub, d, "a", 1)
    rt.reduce_setdefault_append(g, "k", [], 1)
    rt.reduce_setdefault_append(g, "k", [], 2)
    rt.reduce_ior(s, {2})
    seen = []
    rt.reduce_call(lambda a, b, c=0: seen.append((a, b, c)), (1, 2), {"c": 3})
    assert (p.n, d["a"], g, s, seen) == (12, 8, {"k": [1, 2]}, {1, 2}, [(1, 2, 3)])


def test_an_in_place_update_of_something_immutable_is_an_error_not_a_guess():
    for target in (frozenset({1}), (1,)):
        with pytest.raises(TypeError, match="updated in place"):
            rt.reduce_ior(target, {2})
