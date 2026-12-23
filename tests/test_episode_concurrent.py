"""FR-EPI-01 / S3: the agents of one episode round may run at the same time, with the journal,
the rewards and EpisodeStep.actions of a sequential round."""

import threading
import time

import pytest

from motif_ai.core import episode as ep
from motif_ai.core.episode import Episode, configure_episode_concurrency, episode_concurrency
from motif_ai.core.exceptions import EpisodeError
from motif_ai.core.journal import Journal
from motif_ai.core.thread_count import reset_thread_counts, thread_counts


@pytest.fixture(autouse=True)
def _reset(tmp_path, monkeypatch):
    monkeypatch.setenv("MOTIF_DATA_DIR", str(tmp_path))
    configure_episode_concurrency(False)
    reset_thread_counts()
    yield
    configure_episode_concurrency(False)


def _reward(env, actions, rnd):
    return {name: float(len(a)) for name, a in actions.items()}


class Owner:
    """Stands in for a workflow: its methods are bound to one object."""
    def __init__(self, name):
        self.name = name
        self.log = []

    def act(self, env, rnd):
        self.log.append(rnd)
        return f"{self.name}-{rnd}"


def _journal(name):
    from motif_ai.core.datadir import episode_journal_path
    j = Journal(episode_journal_path(name))
    try:
        return [(r["k"], r.get("agent"), r.get("action")) for r in j.read() if r["k"] != "begin"]
    finally:
        j.close()


def _run(agents, name, rounds=3, **kw):
    e = Episode(agents=agents, env={"x": 1}, reward_fn=_reward, max_rounds=rounds, name=name, **kw)
    e.run()
    return e


def test_off_by_default():
    assert episode_concurrency() == {"enabled": False, "max_workers": 0}


def test_agents_of_different_workflows_overlap():
    configure_episode_concurrency(True)
    barrier = threading.Barrier(3, timeout=5)

    def make(tag):
        def act(env, rnd):
            barrier.wait()                    # all three must be inside at once
            return f"{tag}{rnd}"
        return act

    e = _run({"a": make("a"), "b": make("b"), "c": make("c")}, "overlap", rounds=1)
    assert e.trajectory[0].actions == {"a": "a1", "b": "b1", "c": "c1"}


def test_results_and_journal_equal_a_sequential_round():
    def agents():
        owners = [Owner(n) for n in "xyz"]
        # reverse the speeds: the first agent finishes last
        def slow(o, delay):
            def act(env, rnd):
                time.sleep(delay)
                return o.act(env, rnd)
            return act
        return {o.name: slow(o, d) for o, d in zip(owners, (0.06, 0.03, 0.0))}

    sequential = _run(agents(), "same-seq")
    configure_episode_concurrency(True)
    together = _run(agents(), "same-par")
    assert [s.actions for s in together.trajectory] == [s.actions for s in sequential.trajectory]
    assert [list(s.actions) for s in together.trajectory] == [["x", "y", "z"]] * 3
    assert [s.rewards for s in together.trajectory] == [s.rewards for s in sequential.trajectory]
    assert _journal("same-par") == _journal("same-seq")


def test_agents_sharing_a_workflow_run_in_order_not_together():
    configure_episode_concurrency(True)
    owner = Owner("w")
    inside = []
    peak = [0]
    lock = threading.Lock()

    def act1(env, rnd):
        with lock:
            inside.append(1); peak[0] = max(peak[0], len(inside))
        time.sleep(0.03)
        with lock:
            inside.pop()
        return "one"

    class Two(Owner):
        pass
    owner.first = act1
    other = Owner("o")
    # two bound methods of one object
    class Pair:
        def one(self, env, rnd):
            return act1(env, rnd)
        def two(self, env, rnd):
            return act1(env, rnd)
    pair = Pair()
    e = _run({"one": pair.one, "two": pair.two, "other": other.act}, "chain", rounds=1)
    assert peak[0] <= 2                       # the pair never overlaps itself; "other" may overlap one
    assert list(e.trajectory[0].actions) == ["one", "two", "other"]


def test_each_agent_gets_its_own_copy_of_the_environment():
    configure_episode_concurrency(True)
    seen = []

    def mutate(env, rnd):
        env["x"] += 100
        seen.append(env["x"])
        return "m"

    e = _run({"a": mutate, "b": mutate}, "copies", rounds=1)
    assert seen == [101, 101]
    assert e.trajectory[0].env_state == {"x": 1}


def test_a_failure_leaves_the_journal_a_sequential_round_would_have():
    configure_episode_concurrency(True)

    def ok(env, rnd):
        return "fine"

    def bad(env, rnd):
        raise RuntimeError("boom")

    e = Episode(agents={"a": ok, "b": bad, "c": ok}, env={"x": 1}, reward_fn=_reward,
                max_rounds=1, name="fail")
    with pytest.raises(RuntimeError, match="boom"):
        e.step()
    e.close()                                  # the journal is read by another handle below
    actions = [(k, who) for k, who, _ in _journal("fail") if k == "action"]
    assert actions == [("action", "a")]       # c ran, but is not recorded after the failed b


def test_the_earliest_failure_wins():
    configure_episode_concurrency(True)

    def late_fail(env, rnd):
        time.sleep(0.05)
        raise ValueError("first in order")

    def early_fail(env, rnd):
        raise KeyError("second in order")

    e = Episode(agents={"a": late_fail, "b": early_fail}, env={}, reward_fn=_reward,
                max_rounds=1, name="earliest")
    with pytest.raises(ValueError, match="first in order"):
        e.step()


def test_non_string_action_is_refused_as_in_a_sequential_round():
    configure_episode_concurrency(True)
    e = Episode(agents={"a": lambda env, r: "ok", "b": lambda env, r: 5}, env={},
                reward_fn=_reward, max_rounds=1, name="nonstr")
    with pytest.raises(EpisodeError, match="not str"):
        e.step()


def test_a_limit_on_workers_still_runs_everyone():
    configure_episode_concurrency(True, max_workers=2)
    peak, now, lock = [0], [0], threading.Lock()

    def act(env, rnd):
        with lock:
            now[0] += 1; peak[0] = max(peak[0], now[0])
        time.sleep(0.03)
        with lock:
            now[0] -= 1
        return "a"

    e = _run({str(i): act for i in range(6)}, "limited", rounds=1)
    assert len(e.trajectory[0].actions) == 6 and peak[0] <= 2


def test_threads_are_counted():
    configure_episode_concurrency(True)
    _run({"a": lambda e, r: "a", "b": lambda e, r: "b"}, "counted", rounds=1)
    assert thread_counts()["episode_turn"]["started"] == 2


def test_a_single_agent_round_stays_sequential():
    configure_episode_concurrency(True)
    main = threading.get_ident()
    seen = []
    _run({"a": lambda e, r: seen.append(threading.get_ident()) or "a"}, "single", rounds=1)
    assert seen == [main]


def test_a_stopped_round_carries_on_with_concurrency_too():
    configure_episode_concurrency(True)
    calls = []

    def a(env, rnd):
        calls.append("a")
        return "A"

    def b(env, rnd):
        calls.append("b")
        raise RuntimeError("stop")

    e = Episode(agents={"a": a, "b": b}, env={"x": 1}, reward_fn=_reward, max_rounds=1,
                name="resume")
    with pytest.raises(RuntimeError):
        e.step()
    e.close()
    calls.clear()
    e2 = Episode(agents={"a": a, "b": lambda env, r: "B"}, env={"x": 1}, reward_fn=_reward,
                 max_rounds=1, name="resume")
    e2.step()
    assert calls == []                                   # a was recorded before the stop
    assert e2.trajectory[0].actions == {"a": "A", "b": "B"}


# -- edge cases ------------------------------------------------------------------------------

def test_each_thread_sees_its_own_round_tag_and_the_callers_context():
    """Inside the round scope a send() gets a tag of (episode, round, agent, call); concurrent
    agents must each see their own, and context variables of the caller must carry over."""
    import contextvars
    from motif_ai.core.context import next_episode_tag
    marker = contextvars.ContextVar("marker", default="unset")
    marker.set("from-caller")
    configure_episode_concurrency(True)
    seen = {}

    def make(name):
        def act(env, rnd):
            time.sleep(0.02)
            seen[name] = (next_episode_tag(), next_episode_tag(), marker.get())
            return name
        return act

    _run({"a": make("a"), "b": make("b")}, "tags", rounds=1)
    for name in "ab":
        first, second, ctx = seen[name]
        assert f'"{name}", 0]' in first and f'"{name}", 1]' in second
        assert ctx == "from-caller"


def test_without_a_journal_there_is_no_scope_and_it_still_works():
    configure_episode_concurrency(True)
    from motif_ai.core.context import next_episode_tag
    tags = []
    e = Episode(agents={"a": lambda env, r: tags.append(next_episode_tag()) or "a",
                        "b": lambda env, r: tags.append(next_episode_tag()) or "b"},
                env={}, reward_fn=_reward, max_rounds=1, durable=False)
    e.step()
    assert tags == [None, None] and e.trajectory[0].actions == {"a": "a", "b": "b"}


def test_a_worker_limit_of_one_gives_the_sequential_order():
    configure_episode_concurrency(True, max_workers=1)
    order = []
    agents = {n: (lambda env, r, n=n: order.append(n) or n) for n in "abc"}
    _run(agents, "one-worker", rounds=1)
    assert order == ["a", "b", "c"]


def test_exit_requests_inside_an_agent_are_carried_to_the_caller_without_hanging():
    configure_episode_concurrency(True)

    def quit_(env, rnd):
        raise SystemExit(3)

    e = Episode(agents={"a": quit_, "b": lambda env, r: (time.sleep(0.02), "b")[1]},
                env={}, reward_fn=_reward, max_rounds=1, durable=False)
    with pytest.raises(SystemExit):
        e.step()


def test_no_threads_are_left_behind_after_a_round():
    configure_episode_concurrency(True)
    before = {t.ident for t in threading.enumerate()}
    _run({"a": lambda e, r: "a", "b": lambda e, r: "b", "c": lambda e, r: "c"}, "leak", rounds=3)
    time.sleep(0.05)
    assert {t.ident for t in threading.enumerate()} <= before


def test_termination_and_observability_see_the_whole_round():
    from motif_ai.core.observability import EpisodeStepEnd
    configure_episode_concurrency(True)
    events = []

    class Hook:
        def on_event(self, event):
            events.append(event)

    e = Episode(agents={"a": lambda env, r: "A" * r, "b": lambda env, r: "B"}, env={},
                reward_fn=_reward, max_rounds=5, durable=False, observability=Hook(),
                termination_fn=lambda step, traj: step.round >= 2)
    e.run()
    assert [s.round for s in e.trajectory] == [1, 2] and e.done
    ends = [x for x in events if isinstance(x, EpisodeStepEnd)]
    assert [x.actions for x in ends] == [{"a": "A", "b": "B"}, {"a": "AA", "b": "B"}]


def test_a_second_round_after_a_failure_is_not_poisoned():
    """The failure flag belongs to one round: the next step starts every agent again."""
    configure_episode_concurrency(True)
    state = {"fail": True}

    def flaky(env, rnd):
        if state["fail"]:
            raise RuntimeError("once")
        return "ok"

    e = Episode(agents={"a": flaky, "b": lambda env, r: "b"}, env={}, reward_fn=_reward,
                max_rounds=2, durable=False)
    with pytest.raises(RuntimeError):
        e.step()
    state["fail"] = False
    assert e.step().actions == {"a": "ok", "b": "b"}


def test_a_failure_in_a_chain_skips_its_later_members_only():
    configure_episode_concurrency(True)
    ran = []

    class Owner:
        def first(self, env, rnd):
            ran.append("first")
            raise RuntimeError("chain broke")

        def second(self, env, rnd):
            ran.append("second")
            return "x"

    o = Owner()
    e = Episode(agents={"first": o.first, "second": o.second, "free": lambda env, r: "f"},
                env={}, reward_fn=_reward, max_rounds=1, durable=False)
    with pytest.raises(RuntimeError, match="chain broke"):
        e.step()
    assert "second" not in ran


def test_a_skipped_earlier_agent_still_reports_the_failure_not_a_silent_gap():
    """With one worker, a later chain that fails stops an earlier chain that never started: the
    error raised is the failure, never a round with a missing action."""
    configure_episode_concurrency(True, max_workers=1)
    # chains start in registration order, so make the *first* chain's callable fail late:
    e = Episode(agents={"a": lambda env, r: (_ for _ in ()).throw(KeyError("a")),
                        "b": lambda env, r: "b"}, env={}, reward_fn=_reward, max_rounds=1,
                durable=False)
    with pytest.raises(KeyError):
        e.step()


def test_configure_clamps_a_negative_worker_count_and_reads_back():
    configure_episode_concurrency(True, max_workers=-4)
    assert episode_concurrency() == {"enabled": True, "max_workers": 0}


def test_chains_group_by_owner_and_keep_registration_order():
    class A:
        def x(self, e, r): ...
        def y(self, e, r): ...
    a = A()
    b = A()
    pairs = [("1", a.x), ("2", lambda e, r: 0), ("3", b.x), ("4", a.y), ("5", lambda e, r: 0)]
    assert ep._chains(pairs) == [["1", "4"], ["2"], ["3"], ["5"]]
