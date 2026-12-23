"""Multi-agent episode loop for motif-ai.

An :class:`Episode` orchestrates a round-based MARL game across any number of
:class:`~motif_ai.core.workflow.Workflow` subclasses.  Each participating
workflow exposes an *action method* — a plain Python callable that receives the
current environment state and the round index and returns an action string.

Design principles
-----------------
* **Environment is external** — any Python object or dict; the framework never
  owns or mutates it directly.
* **Reward function is injected** — a callable you supply; the framework calls
  it after all agents act each round.
* **Policy update is external** — collect the returned trajectory and update
  your policies however you like (tabular, gradient, etc.).
* **Termination is a callable** — supply your own criterion or use the built-in
  :func:`nash_convergence_detector` helper.

Quick-start example::

    import copy
    from motif_ai.core.episode import Episode, nash_convergence_detector
    from motif_ai.core.workflow import Workflow
    from motif_ai.core.nodes import AgentNode
    from motif_ai.core.llm import CustomLLM

    # --- define workflows ---
    class CountryWorkflow(Workflow):
        def __init__(self, country, llm):
            super().__init__(country)
            self.negotiator = AgentNode(self, "Negotiator", role=f"{country} negotiator", llm=llm)

        def propose(self, env_state: dict, round: int) -> str:
            self.beliefs.observe("round", round, confidence=1.0, step=round)
            return self.send("Negotiator", str(env_state)).content

    usa = CountryWorkflow("USA", llm=CustomLLM(lambda p, **kw: "lower tariffs"))
    can = CountryWorkflow("Canada", llm=CustomLLM(lambda p, **kw: "maintain supply chain"))
    mex = CountryWorkflow("Mexico", llm=CustomLLM(lambda p, **kw: "protect agriculture"))

    # --- define environment update and reward ---
    def update_env(env_state, actions, round):
        new_state = dict(env_state)
        new_state["proposals"] = actions
        new_state["round"] = round
        return new_state

    def reward_fn(env_state, actions, round):
        # dummy: reward every country +1 per round as a placeholder
        return {name: 1.0 for name in actions}

    # --- run the episode ---
    ep = Episode(
        agents={"USA": usa.propose, "Canada": can.propose, "Mexico": mex.propose},
        env={"round": 0, "proposals": {}},
        reward_fn=reward_fn,
        env_update_fn=update_env,
        termination_fn=nash_convergence_detector(window=3, reward_threshold=0.01),
        max_rounds=20,
    )
    trajectory = ep.run()
    print(f"Converged in {len(trajectory)} rounds")
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import copy
import json
import logging
import os
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from motif_ai.core.context import episode_turn_scope
from motif_ai.core.datadir import episode_journal_path
from motif_ai.core.exceptions import EpisodeError, MemoryStoreError
from motif_ai.core.journal import Journal, MemoryInUseError
from motif_ai.core.thread_count import track

logger = logging.getLogger(__name__)
from motif_ai.core.observability import (
    ObservabilityHook,
    EpisodeStepStart,
    EpisodeStepEnd,
    new_trace_id,
    new_span_id,
    _safe_emit,
)


# ---------------------------------------------------------------------------
# Concurrent rounds (FR-EPI-01)
# ---------------------------------------------------------------------------

_concurrent_rounds = False
_concurrent_max = 0                 # 0: as many threads as there are chains


def configure_episode_concurrency(enabled: bool, max_workers: int = 0) -> None:
    """Run the agents of one round at the same time (off by default: each runs in turn).

    Agents bound to the same workflow object still run one after another, in registration
    order, since they share that workflow's state; agents of different workflows run together.
    Each concurrent agent gets its own copy of the round's environment snapshot.  The journal,
    the rewards and ``EpisodeStep.actions`` are those of a sequential round.
    """
    global _concurrent_rounds, _concurrent_max
    _concurrent_rounds = bool(enabled)
    _concurrent_max = max(0, int(max_workers))


def episode_concurrency() -> Dict[str, Any]:
    return {"enabled": _concurrent_rounds, "max_workers": _concurrent_max}


def _chains(agents: List[Tuple[str, Callable[..., Any]]]) -> List[List[str]]:
    """Group agent names that must not overlap: callables bound to one object share a chain
    (kept in registration order); any other callable is its own chain."""
    chains: List[List[str]] = []
    owners: Dict[int, List[str]] = {}
    for name, fn in agents:
        owner = getattr(fn, "__self__", None)
        if owner is None:
            chains.append([name])
        elif id(owner) in owners:
            owners[id(owner)].append(name)
        else:
            owners[id(owner)] = [name]
            chains.append(owners[id(owner)])
    return chains


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class EpisodeStep:
    """A snapshot of one completed round in the episode.

    Attributes
    ----------
    round:
        1-based round index.
    env_state:
        A shallow copy of the environment state *before* actions were taken
        this round.
    actions:
        Mapping of agent name → action string returned by each workflow.
    rewards:
        Mapping of agent name → scalar reward for this round.
    """

    round: int
    env_state: Dict[str, Any]
    actions: Dict[str, str]
    rewards: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Episode
# ---------------------------------------------------------------------------

class Episode:
    """Orchestrates a round-based MARL game across multiple workflows.

    Parameters
    ----------
    agents:
        Mapping of agent name → action callable.  Each callable must have the
        signature ``(env_state: dict, round: int) -> str``.  Typically this
        is a method on a :class:`~motif_ai.core.workflow.Workflow` subclass
        (e.g. ``usa_workflow.propose``).
    env:
        The initial environment state.  Any Python value; a shallow copy is
        taken at the start of each round so the original is never mutated by
        the framework.  Pass a dict for simplicity or a dataclass for
        structure.
    reward_fn:
        Called after all agents act each round.  Signature::

            reward_fn(env_state: dict, actions: Dict[str, str], round: int)
                -> Dict[str, float]

        Must return a reward scalar for every agent name in ``agents``.
    env_update_fn:
        Optional.  Called after ``reward_fn`` to produce the next environment
        state.  Signature::

            env_update_fn(env_state: dict, actions: Dict[str, str], round: int)
                -> new_env_state

        When omitted the environment state is not modified between rounds —
        useful when the environment object manages its own state.
    termination_fn:
        Optional callable that decides whether the episode is over.
        Signature::

            termination_fn(step: EpisodeStep, trajectory: List[EpisodeStep])
                -> bool

        Called after each completed round.  When ``None``, the episode runs
        for exactly ``max_rounds`` rounds.  Use :func:`nash_convergence_detector`
        for a ready-made Nash-equilibrium criterion.
    max_rounds:
        Hard upper bound on the number of rounds regardless of the
        ``termination_fn`` result.  Defaults to 100.

    Attributes
    ----------
    trajectory:
        List of completed :class:`EpisodeStep` objects, populated incrementally
        as :meth:`run` or :meth:`step` is called.
    round:
        Current round index (0 before the episode starts).
    done:
        ``True`` once the episode has terminated.
    """

    def __init__(
        self,
        agents: Dict[str, Callable[[Dict[str, Any], int], str]],
        env: Any,
        reward_fn: Callable[[Dict[str, Any], Dict[str, str], int], Dict[str, float]],
        env_update_fn: Optional[Callable[[Dict[str, Any], Dict[str, str], int], Any]] = None,
        termination_fn: Optional[Callable[["EpisodeStep", List["EpisodeStep"]], bool]] = None,
        max_rounds: int = 100,
        observability: Optional[ObservabilityHook] = None,
        name: Optional[str] = None,
        version: str = "",
        durable: bool = True,
        env_codec: Optional[Tuple[Callable[[Any], Any], Callable[[Any], Any]]] = None,
    ) -> None:
        if not agents:
            raise ValueError("Episode requires at least one agent.")
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1.")

        self.agents = agents
        self._env = env
        self._initial_env = copy.deepcopy(env)   # preserved for reset()
        self.reward_fn = reward_fn
        self.env_update_fn = env_update_fn
        self.termination_fn = termination_fn
        self.max_rounds = max_rounds

        self.trajectory: List[EpisodeStep] = []
        self.round: int = 0
        self.done: bool = False

        self._observability: Optional[ObservabilityHook] = observability
        self.episode_id: str = new_trace_id()   # stable ID for this episode
        self.name: str = name or _default_name(agents)
        self.version = version
        self.durable = durable
        self._codec = env_codec
        self._journal: Optional[Journal] = None
        self._started = False
        self._open_round: Optional[Dict[str, Any]] = None   # a round the last run stopped in

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def env(self) -> Any:
        """The current environment state."""
        return self._env

    def step(self) -> EpisodeStep:
        """Execute one round and return the completed :class:`EpisodeStep`.

        Raises
        ------
        RuntimeError
            If the episode is already done.
        """
        self._ensure_started()
        if self.done:
            raise EpisodeError(
                "Episode is already done. Call reset() to start a new episode.",
                episode_id=self.episode_id,
            )
        if self.round >= self.max_rounds:
            self.done = True
            self._finish_journal()
            raise EpisodeError(
                f"Episode reached max_rounds ({self.max_rounds}) without terminating.",
                episode_id=self.episode_id,
            )

        self.round += 1
        recorded: Dict[str, str] = {}
        if self._open_round is not None and self._open_round["round"] == self.round:
            # The last run stopped in this round: its env and the actions already taken are used.
            env_snapshot = self._open_round["env"]
            recorded = self._open_round["actions"]
        else:
            env_snapshot = copy.deepcopy(self._env)
            self._log({"k": "round", "round": self.round, "env": self._encode(env_snapshot)})
        self._open_round = None
        step_span_id = new_span_id()

        if self._observability:
            _safe_emit(self._observability, EpisodeStepStart(
                trace_id=self.episode_id,
                span_id=step_span_id,
                episode_id=self.episode_id,
                round_number=self.round,
                agent_names=list(self.agents),
            ))

        step_start = time.time()

        # collect actions from all agents in registration order
        actions: Dict[str, str] = {}
        pending = [(name, fn) for name, fn in self.agents.items() if name not in recorded]
        if _concurrent_rounds and len(pending) > 1:
            self._act_together(pending, recorded, env_snapshot, actions)
        else:
            for name, act_fn in self.agents.items():
                if name in recorded:
                    actions[name] = recorded[name]      # taken before the stop: not asked again
                    continue
                # Inside the scope a workflow answers a send() it has already answered in this
                # round (the stop came after the agent's reply but before it was recorded here).
                with (episode_turn_scope(self.episode_id, self.round, name)
                      if self._journal is not None else contextlib.nullcontext()):
                    actions[name] = act_fn(env_snapshot, self.round)
                self._record_action(name, actions[name])

        # compute rewards
        rewards = self.reward_fn(env_snapshot, actions, self.round)

        # update environment
        if self.env_update_fn is not None:
            self._env = self.env_update_fn(self._env, actions, self.round)

        episode_step = EpisodeStep(
            round=self.round,
            env_state=env_snapshot,
            actions=actions,
            rewards=rewards,
        )
        self._log({"k": "commit", "round": self.round,
                   "rewards": {str(k): float(v) for k, v in rewards.items()},
                   "env": self._encode(self._env)})
        self.trajectory.append(episode_step)

        # check termination
        if self.termination_fn is not None and self.termination_fn(episode_step, self.trajectory):
            self.done = True
        elif self.round >= self.max_rounds:
            self.done = True
        if self.done:
            self._finish_journal()

        if self._observability:
            _safe_emit(self._observability, EpisodeStepEnd(
                trace_id=self.episode_id,
                span_id=step_span_id,
                episode_id=self.episode_id,
                round_number=self.round,
                actions={k: str(v)[:120] for k, v in actions.items()},
                rewards=rewards,
                done=self.done,
                latency_s=time.time() - step_start,
            ))

        return episode_step

    def _record_action(self, name: str, action: Any) -> None:
        if self._journal is not None and not isinstance(action, str):
            raise EpisodeError(
                f"Agent {name!r} returned {type(action).__name__}, not str: an episode "
                "that is kept needs str actions (or durable=False).", episode_id=self.episode_id)
        self._log({"k": "action", "round": self.round, "agent": name, "action": action})

    def _act_together(self, pending: List[Tuple[str, Callable[..., Any]]],
                      recorded: Dict[str, str], env_snapshot: Any,
                      actions: Dict[str, str]) -> None:
        """FR-EPI-01: ask the agents of one round at the same time, then record them as a
        sequential round would: in registration order, each once every earlier one is recorded.

        Chains of agents that share a workflow run in order inside one thread.  After a failure
        no chain starts another agent; those running finish, and the failure raised is that of
        the earliest agent in registration order, with every earlier action recorded, as a
        sequential round would have left it.
        """
        fns = dict(pending)
        chains = _chains(pending)
        results: Dict[str, Tuple[bool, Any]] = {}          # name -> (ok, action or exception)
        failed = threading.Event()
        journal_on = self._journal is not None
        episode_id, round_number = self.episode_id, self.round

        def run_chain(chain: List[str], env: Any) -> None:
            for name in chain:
                if failed.is_set():
                    return
                try:
                    with track("episode_turn"):
                        with (episode_turn_scope(episode_id, round_number, name)
                              if journal_on else contextlib.nullcontext()):
                            results[name] = (True, fns[name](env, round_number))
                except BaseException as exc:               # carried to the caller below
                    results[name] = (False, exc)
                    failed.set()
                    return

        workers = len(chains) if not _concurrent_max else min(len(chains), _concurrent_max)
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="motif-episode") as pool:
            futures = [pool.submit(contextvars.copy_context().run, run_chain, chain,
                                   copy.deepcopy(env_snapshot)) for chain in chains]
            concurrent.futures.wait(futures)
        for future in futures:
            future.result()
        for name in self.agents:                           # registration order
            if name in recorded:
                actions[name] = recorded[name]
                continue
            if name not in results:                        # never started: a failure came first
                for later in self.agents:
                    if later in results and not results[later][0]:
                        raise results[later][1]
                raise EpisodeError(f"Agent {name!r} did not run.", episode_id=self.episode_id)
            ok, value = results[name]
            if not ok:
                raise value
            actions[name] = value
            self._record_action(name, value)

    def run(self) -> List[EpisodeStep]:
        """Run the episode to completion and return the full trajectory.

        Calls :meth:`step` in a loop until ``done`` is ``True`` or
        ``max_rounds`` is reached.
        """
        while not self.done:
            self.step()
        return self.trajectory

    def reset(self, env: Optional[Any] = None) -> None:
        """Reset the episode so it can be run again.

        Parameters
        ----------
        env:
            New initial environment state.  When omitted, the original
            ``env`` passed at construction is reused unchanged.
        """
        if env is not None:
            self._env = env
            self._initial_env = copy.deepcopy(env)
        else:
            # Restore to the state the episode was constructed with.
            self._env = copy.deepcopy(self._initial_env)
        self._finish_journal()                  # a new episode begins at the next step
        self._started = False
        self._open_round = None
        self.trajectory = []
        self.round = 0
        self.done = False

    # ------------------------------------------------------------------
    # Durability: the journal of the episode, and carrying on after a stop
    # ------------------------------------------------------------------

    def _encode(self, value: Any) -> Any:
        if self._journal is None:
            return None                       # nothing is kept, so nothing to check
        try:
            encoded = self._codec[0](value) if self._codec else value
            json.dumps(encoded)
        except (TypeError, ValueError) as exc:
            raise EpisodeError(
                f"The environment of episode {self.name!r} cannot be stored ({exc}). Make it "
                "JSON-serializable, pass env_codec=(to_json, from_json), or use durable=False.",
                episode_id=self.episode_id) from exc
        return encoded

    def _decode(self, obj: Any) -> Any:
        return self._codec[1](obj) if self._codec else obj

    def _log(self, record: Dict[str, Any]) -> None:
        if self._journal is None:
            return
        try:
            self._journal.append(record)
        except (MemoryStoreError, TypeError, ValueError) as exc:
            raise EpisodeError(f"Episode {self.name!r} could not be recorded: {exc}",
                               episode_id=self.episode_id) from exc

    def _ensure_started(self) -> None:
        """On the first step: open the journal and carry on the episode it holds, or begin one."""
        if self._started:
            return
        self._started = True
        if not self.durable:
            return
        try:
            self._journal = Journal(episode_journal_path(self.name))
        except MemoryInUseError as exc:
            self._started = False
            raise EpisodeError(
                f"The episode {self.name!r} is already open (in this process or another). Give "
                "this one another name=..., or close the other.",
                episode_id=self.episode_id) from exc
        weakref.finalize(self, self._journal.close)
        state = _load(self._journal.read())
        if state is None or state["ended"]:
            if self._journal.size() > _JOURNAL_COMPACT_BYTES:
                self._journal.reset()               # older, finished episodes are dropped
            self._log({"k": "begin", "id": self.episode_id, "version": self.version,
                       "env": self._encode(self._env), "max_rounds": self.max_rounds})
            return
        if state["version"] != self.version:
            version = state["version"]
            self._journal.close()
            self._journal, self._started = None, False
            raise EpisodeError(
                f"Episode {self.name!r} was recorded by version {version!r}, this is version "
                f"{self.version!r}. Use the same version to carry on, or reset() it.",
                episode_id=self.episode_id)
        self.episode_id = state["id"]
        self.trajectory = [
            EpisodeStep(round=r["round"], env_state=self._decode(r["env"]), actions=r["actions"],
                        rewards=r["rewards"]) for r in state["rounds"]]
        self.round = len(self.trajectory)
        self._env = self._decode(state["rounds"][-1]["next_env"] if state["rounds"]
                                 else state["env"])
        if state["open"] is not None:
            open_round = dict(state["open"], env=self._decode(state["open"]["env"]))
            if open_round["round"] != self.round + 1:
                raise EpisodeError(f"Episode {self.name!r} has a damaged record (round "
                                   f"{open_round['round']} after {self.round}).",
                                   episode_id=self.episode_id)
            self._open_round = open_round
        elif self.trajectory and (
                (self.termination_fn is not None
                 and self.termination_fn(self.trajectory[-1], self.trajectory))
                or self.round >= self.max_rounds):
            self.done = True                         # the stop came just before the end was recorded
            self._finish_journal()
        logger.info("Episode %r carries on at round %d.", self.name, self.round + 1)

    def _finish_journal(self) -> None:
        """The episode is over (or reset): say so, and let another process use the file."""
        journal, self._journal = self._journal, None
        if journal is not None:
            try:
                journal.append({"k": "end"})
            except (MemoryStoreError, OSError):
                pass
            journal.close()

    def close(self) -> None:
        """Let go of the journal without ending the episode: it carries on at the next step, here
        or in another process."""
        journal, self._journal = self._journal, None
        if journal is not None:
            journal.close()
        self._started = False

    @staticmethod
    def replay(
        name: str, env_codec: Optional[Tuple[Callable[[Any], Any], Callable[[Any], Any]]] = None
    ) -> List["EpisodeStep"]:
        """The rounds of the last episode recorded under ``name``, as they were played: the
        environment before each round, every action and every reward.  Nothing is run: no agent
        and no model is called."""
        path = episode_journal_path(name)
        if not os.path.exists(path):
            return []
        journal = Journal(path)
        try:
            state = _load(journal.read())
        finally:
            journal.close()
        if state is None:
            return []
        decode = env_codec[1] if env_codec else (lambda value: value)
        return [EpisodeStep(round=r["round"], env_state=decode(r["env"]), actions=r["actions"],
                            rewards=r["rewards"]) for r in state["rounds"]]

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        """Return a plain-dict summary of the completed episode.

        Includes per-agent cumulative rewards and the number of rounds played.
        """
        if not self.trajectory:
            return {"rounds": 0, "cumulative_rewards": {}}

        cumulative: Dict[str, float] = {name: 0.0 for name in self.agents}
        for step in self.trajectory:
            for name, r in step.rewards.items():
                cumulative[name] = cumulative.get(name, 0.0) + r

        return {
            "rounds": self.round,
            "done": self.done,
            "cumulative_rewards": cumulative,
            "final_actions": self.trajectory[-1].actions if self.trajectory else {},
        }


# ---------------------------------------------------------------------------
# The journal of an episode
# ---------------------------------------------------------------------------

_JOURNAL_COMPACT_BYTES = 8 * 1024 * 1024    # a new episode empties a journal bigger than this


def _default_name(agents: Dict[str, Callable[..., Any]]) -> str:
    """A name that is the same in every run: the agents, with the workflow each belongs to."""
    parts = []
    for agent, fn in sorted(agents.items()):
        workflow = getattr(getattr(fn, "__self__", None), "name", None)
        parts.append(f"{agent}@{workflow}" if isinstance(workflow, str) else str(agent))
    return "episode-" + "+".join(parts)


def _load(records: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The last episode of a journal: its rounds, the round it stopped in (if any), whether it ended."""
    begin = None
    for index in range(len(records) - 1, -1, -1):
        if records[index].get("k") == "begin":
            begin = index
            break
    if begin is None:
        return None
    first = records[begin]
    # "open" starts as None and is checked before each use below; pylint infers only the None
    # pylint: disable=unsubscriptable-object
    state: Dict[str, Any] = {"id": first["id"], "version": first.get("version", ""),
                             "env": first["env"], "rounds": [], "open": None, "ended": False}
    for record in records[begin + 1:]:
        kind = record.get("k")
        if kind == "round":               # a round that was started again replaces one left open
            state["open"] = {"round": record["round"], "env": record["env"], "actions": {}}
        elif kind == "action" and state["open"] is not None \
                and state["open"]["round"] == record["round"]:
            state["open"]["actions"][record["agent"]] = record["action"]
        elif kind == "commit" and state["open"] is not None \
                and state["open"]["round"] == record["round"]:
            open_round = state["open"]
            state["rounds"].append({"round": record["round"], "env": open_round["env"],
                                    "actions": open_round["actions"],
                                    "rewards": record["rewards"], "next_env": record["env"]})
            state["open"] = None
        elif kind == "end":
            state["ended"] = True
    return state


# ---------------------------------------------------------------------------
# Built-in termination helpers
# ---------------------------------------------------------------------------

def nash_convergence_detector(
    window: int = 3,
    reward_threshold: float = 0.01,
) -> Callable[[EpisodeStep, List[EpisodeStep]], bool]:
    """Return a termination function that fires when rewards have stabilised.

    The detector considers the episode converged when, over the last
    ``window`` rounds, the per-agent reward range (max − min) stays within
    ``reward_threshold`` for *all* agents.  This is a practical proxy for
    Nash equilibrium: if no agent's reward is changing, no agent has
    incentive to deviate unilaterally.

    Parameters
    ----------
    window:
        Number of recent rounds to inspect.  Must be >= 2.
    reward_threshold:
        Maximum allowed reward variance (max − min) within the window.

    Returns
    -------
    Callable
        A ``termination_fn`` compatible with :class:`Episode`.

    Example
    -------
    ::

        ep = Episode(..., termination_fn=nash_convergence_detector(window=5, reward_threshold=0.05))
    """
    if window < 2:
        raise ValueError("window must be >= 2 for Nash convergence detection.")

    def _detect(step: EpisodeStep, trajectory: List[EpisodeStep]) -> bool:
        if len(trajectory) < window:
            return False
        recent = trajectory[-window:]
        agent_names = list(recent[0].rewards)
        for name in agent_names:
            values = [s.rewards.get(name, 0.0) for s in recent]
            if max(values) - min(values) > reward_threshold:
                return False
        return True

    return _detect


def max_rounds_terminator(n: int) -> Callable[[EpisodeStep, List[EpisodeStep]], bool]:
    """Return a termination function that fires after exactly ``n`` rounds.

    Equivalent to setting ``max_rounds=n`` on the :class:`Episode`, but
    composable with other criteria via ``or``/``and`` wrappers if needed.
    """
    def _detect(_step: EpisodeStep, trajectory: List[EpisodeStep]) -> bool:
        return len(trajectory) >= n

    return _detect
