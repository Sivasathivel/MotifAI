"""An episode carries on where it stopped; each agent acts once per round (phase 6b)."""

import json
import os
import signal
import subprocess
import sys
import textwrap
from dataclasses import dataclass

import pytest

from motif_ai import Episode, EpisodeError
from motif_ai.core.journal import Journal

COMMON = textwrap.dedent('''
    import json, os, signal, sys
    from motif_ai import AgentNode, CustomLLM, Episode, MaintenanceConfig, MemoryConfig, Workflow

    def note(kind, text):
        with open(os.environ["ACT_LOG"], "a") as f:
            f.write(kind + " " + text + "\\n")

    def make_agent(name, kill_in_round=None):
        def act(env, rnd):
            note("act", f"{name} {rnd}")
            if kill_in_round == rnd:
                os.kill(os.getpid(), signal.SIGKILL)          # dies in the middle of the round
            return f"{name}-r{rnd}-x{env['x']}"
        return act

    def build(kill=None, **kw):
        agents = {"A": make_agent("A"), "B": make_agent("B"), "C": make_agent("C", kill)}
        return Episode(
            agents=agents, env={"x": 0}, name="ep-test", max_rounds=4,
            reward_fn=lambda e, a, r: {k: float(r) for k in a},
            env_update_fn=lambda e, a, r: {"x": e["x"] + 1}, **kw)

    class Talker(Workflow):
        def __init__(self, crash_after_reply_in=None):
            super().__init__("talker", memory=MemoryConfig(
                require_vectors=False, maintenance=MaintenanceConfig(enabled=False)))
            self.calls = 0
            def generate(prompt, context=None, **kwargs):
                self.calls += 1
                note("model", str(self.calls))
                return f"Answer {self.calls}. <motif_state>{{}}</motif_state>"
            self.agent = AgentNode(self, "A", role="r", llm=CustomLLM(generate))
            self.crash_in = crash_after_reply_in

        def act(self, env, rnd):
            reply = self.send("A", f"round {rnd} x {env['x']}").content
            note("reply", f"{rnd} {reply}")
            if self.crash_in == rnd:
                os.kill(os.getpid(), signal.SIGKILL)     # the reply is stored, the episode has not
            return reply                                 # recorded it

    def build_talk(crash_in=None):
        talker = Talker(crash_in)
        episode = Episode(
            agents={"T": talker.act}, env={"x": 0}, max_rounds=4,
            reward_fn=lambda e, a, r: {"T": 1.0}, env_update_fn=lambda e, a, r: {"x": e["x"] + 1})
        return talker, episode
''')
NS = {}
exec(COMMON, NS)


def child(tmp_path, code):
    return subprocess.run(
        [sys.executable, "-I", "-c", COMMON + textwrap.dedent(code)], capture_output=True,
        text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path),
             "MOTIF_AI_DATA_DIR": str(tmp_path / "motif-data"),
             "ACT_LOG": str(tmp_path / "act.log")})


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.setenv("ACT_LOG", str(tmp_path / "act.log"))

    def read(kind=None):
        path = tmp_path / "act.log"
        lines = path.read_text().splitlines() if path.exists() else []
        return [l.split(" ", 1)[1] for l in lines if kind is None or l.startswith(kind + " ")]
    return read


def reference(monkeypatch, tmp_path):
    """The same episode played straight through, without keeping anything."""
    monkeypatch.setenv("ACT_LOG", str(tmp_path / "reference.log"))
    return NS["build"](durable=False).run()


def same(a, b):
    return [(s.round, s.env_state, s.actions, s.rewards) for s in a] == \
           [(s.round, s.env_state, s.actions, s.rewards) for s in b]


# ---------------------------------------------------------------------------
# Carrying on
# ---------------------------------------------------------------------------

def test_an_episode_carries_on_after_it_is_closed(log):
    first = NS["build"]()
    first.step(); first.step()
    first.close()
    second = NS["build"]()
    assert second.round == 0                                  # nothing is read until it runs
    second.step()
    assert second.round == 3 and [s.round for s in second.trajectory] == [1, 2, 3]
    second.run()
    assert second.done and second.round == 4
    assert log("act").count("A 1") == 1 and log("act").count("A 4") == 1     # never twice


def test_the_result_is_the_same_as_playing_it_straight_through(tmp_path, monkeypatch, log):
    straight = reference(monkeypatch, tmp_path)
    monkeypatch.setenv("ACT_LOG", str(tmp_path / "act.log"))
    first = NS["build"]()
    first.step(); first.step()
    first.close()
    resumed = NS["build"]()
    assert same(resumed.run(), straight)


def test_a_finished_episode_is_not_resumed(log):
    first = NS["build"]()
    first.run()
    second = NS["build"]()
    second.step()
    assert second.round == 1 and len(second.trajectory) == 1  # a new episode, from round 1
    assert second.episode_id != first.episode_id


def test_reset_starts_a_new_episode(log):
    ep = NS["build"]()
    ep.step()
    ep.reset()
    ep.step()
    assert ep.round == 1
    ep.close()
    again = NS["build"]()
    again.step()
    assert again.round == 2                                   # carries on the second one


def test_replay_gives_back_the_recorded_rounds_without_running_anything(log):
    ep = NS["build"]()
    played = ep.run()
    before = len(log("act"))
    replayed = Episode.replay("ep-test")
    assert same(replayed, played)
    assert len(log("act")) == before                          # no agent was called
    assert Episode.replay("never-recorded") == []


def test_replay_of_an_episode_cut_short_has_its_complete_rounds(log):
    ep = NS["build"]()
    ep.step(); ep.step()
    ep.close()
    assert [s.round for s in Episode.replay("ep-test")] == [1, 2]


# ---------------------------------------------------------------------------
# Real stops
# ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform == "win32", reason="uses SIGKILL")
class TestKilled:
    def test_in_the_middle_of_a_round_the_actions_taken_are_not_asked_again(
            self, tmp_path, monkeypatch, log):
        straight = reference(monkeypatch, tmp_path)
        monkeypatch.setenv("ACT_LOG", str(tmp_path / "act.log"))
        crashed = child(tmp_path, 'build(kill=2).run()')
        assert crashed.returncode == -signal.SIGKILL, crashed.stderr
        assert log("act") == ["A 1", "B 1", "C 1", "A 2", "B 2", "C 2"]

        resumed = NS["build"]()
        trajectory = resumed.run()
        assert same(trajectory, straight)
        acts = log("act")
        assert acts.count("A 2") == 1 and acts.count("B 2") == 1     # taken before the stop
        assert acts.count("C 2") == 2                                # the one that was cut off
        assert acts.count("A 3") == 1 and acts.count("A 4") == 1

    def test_a_reply_that_was_stored_but_not_recorded_is_not_asked_of_the_model_again(
            self, tmp_path, monkeypatch, log):
        crashed = child(tmp_path, 'talker, ep = build_talk(crash_in=2); ep.run()')
        assert crashed.returncode == -signal.SIGKILL, crashed.stderr
        assert log("model") == ["1", "2"]

        talker, episode = NS["build_talk"]()
        trajectory = episode.run()
        assert [s.actions["T"] for s in trajectory][:2] == ["Answer 1.", "Answer 2."]
        assert log("model") == ["1", "2", "1", "2"]               # rounds 3 and 4 only: two calls
        users = [m.content for m in talker.get_history("A") if m.role == "user"]
        assert len(users) == 4 and len(set(users)) == 4            # one turn per round, no twin
        talker.close_sync()

    def test_a_kill_between_rounds_loses_nothing(self, tmp_path, monkeypatch, log):
        straight = reference(monkeypatch, tmp_path)
        monkeypatch.setenv("ACT_LOG", str(tmp_path / "act.log"))
        crashed = child(tmp_path, 'ep = build(); ep.step(); ep.step(); '
                                  'os.kill(os.getpid(), signal.SIGKILL)')
        assert crashed.returncode == -signal.SIGKILL
        assert same(NS["build"]().run(), straight)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def test_another_version_does_not_carry_on(log):
    first = NS["build"](version="1")
    first.step()
    first.close()
    with pytest.raises(EpisodeError, match="version"):
        NS["build"](version="2").step()
    NS["build"](version="1").step()                           # the same version can


def test_the_same_name_cannot_be_open_twice(log):
    first = NS["build"]()
    first.step()
    with pytest.raises(EpisodeError, match="already open"):
        NS["build"]().step()
    first.close()
    NS["build"]().step()


def test_an_env_that_cannot_be_stored_says_what_to_do(log):
    ep = Episode(agents={"A": lambda e, r: "x"}, env={"bad": {1, 2}}, name="sets",
                 reward_fn=lambda e, a, r: {"A": 1.0})
    with pytest.raises(EpisodeError, match="env_codec"):
        ep.step()
    ok = Episode(agents={"A": lambda e, r: "x"}, env={"bad": {1, 2}}, name="sets2",
                 reward_fn=lambda e, a, r: {"A": 1.0}, durable=False)
    ok.step()


@dataclass
class State:
    price: float
    offers: list


def test_a_codec_lets_any_env_be_kept(log):
    codec = (lambda s: {"price": s.price, "offers": s.offers}, lambda d: State(**d))

    def build():
        return Episode(
            agents={"A": lambda env, r: f"price {env.price}"}, env=State(1.0, []), name="dc",
            max_rounds=3, reward_fn=lambda e, a, r: {"A": e.price},
            env_update_fn=lambda e, a, r: State(e.price + 1, e.offers + [r]), env_codec=codec)

    first = build()
    first.step()
    first.close()
    second = build()
    trajectory = second.run()
    assert [s.actions["A"] for s in trajectory] == ["price 1.0", "price 2.0", "price 3.0"]
    assert isinstance(second.env, State) and second.env.offers == [1, 2, 3]


def test_durable_false_keeps_nothing(tmp_path, log):
    ep = NS["build"](durable=False)
    ep.run()
    assert not os.path.exists(tmp_path / "motif-data")


def test_the_default_name_is_the_same_every_run_and_names_the_workflows(log):
    class Fake:
        name = "USA"

        def propose(self, env, rnd):
            return "x"

    a = Episode(agents={"N": Fake().propose}, env={}, reward_fn=lambda e, a, r: {"N": 1.0})
    b = Episode(agents={"N": Fake().propose}, env={}, reward_fn=lambda e, a, r: {"N": 1.0})
    assert a.name == b.name == "episode-N@USA"
    c = Episode(agents={"N": lambda e, r: "x"}, env={}, reward_fn=lambda e, a, r: {"N": 1.0})
    assert c.name == "episode-N"


def test_a_stop_just_before_the_end_was_recorded_ends_it_on_resume(tmp_path):
    from motif_ai.core.datadir import episode_journal_path
    journal = Journal(episode_journal_path("cut"))
    journal.append({"k": "begin", "id": "e1", "version": "", "env": {"x": 0}, "max_rounds": 1})
    journal.append({"k": "round", "round": 1, "env": {"x": 0}})
    journal.append({"k": "action", "round": 1, "agent": "A", "action": "a"})
    journal.append({"k": "commit", "round": 1, "rewards": {"A": 1.0}, "env": {"x": 1}})
    journal.close()                                           # no "end": the stop came here
    ep = Episode(agents={"A": lambda e, r: "again"}, env={"x": 0}, name="cut", max_rounds=1,
                 reward_fn=lambda e, a, r: {"A": 1.0})
    with pytest.raises(EpisodeError, match="already done"):
        ep.step()
    assert ep.done and [s.actions for s in ep.trajectory] == [{"A": "a"}]
    assert ep.episode_id == "e1"


def test_a_round_left_open_by_a_failing_agent_does_not_break_the_next_step(log):
    calls = {"n": 0}

    def flaky(env, rnd):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return "ok"

    ep = Episode(agents={"A": flaky}, env={}, name="flaky", max_rounds=5,
                 reward_fn=lambda e, a, r: {"A": 1.0})
    with pytest.raises(RuntimeError):
        ep.step()
    ep.step()
    ep.close()
    resumed = Episode(agents={"A": flaky}, env={}, name="flaky", max_rounds=5,
                      reward_fn=lambda e, a, r: {"A": 1.0})
    resumed.step()
    assert [s.actions["A"] for s in resumed.trajectory] == ["ok", "ok"]
