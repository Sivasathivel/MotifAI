"""BM-08 Episode rounds: N agents per round, sequential against concurrent (FR-EPI-01, S3).

Each of N agents asks a model that takes ``latency`` seconds, once per round, for ``rounds``
rounds.  Layouts: ``separate`` (every agent in a workflow of its own: rounds can overlap) and
``shared`` (all agents bound to one object: they form one chain and must not gain or lose
against sequential).  Variants run interleaved: ``sequential`` and ``concurrent``
(``configure_episode_concurrency``).  Reported per layout and N: round time, speed-up, and
``identical``: whether actions and rewards of the concurrent run equal the sequential run.
Ideal round time for ``separate`` is ``latency``.  Slots in force are recorded in the metadata.
"""

from __future__ import annotations

import sys
import types

from tests.benchmarks.runtime import harness as h
from tests.benchmarks.runtime.models import fixed_latency_llm
from motif_ai import AgentNode, Workflow
from motif_ai.core.episode import (Episode, configure_episode_concurrency,
                                   episode_concurrency)

LATENCY_S = 0.05


def _act(workflow: Workflow, agent: str):
    def act(self, env, rnd):
        return workflow.send(agent, f"round {rnd}").content
    return act


def _reward(env, actions, rnd):
    return {name: float(len(text)) for name, text in actions.items()}


def _build(n: int, layout: str):
    workflows, agents = [], {}
    hub = types.SimpleNamespace()                    # one owner for the "shared" layout
    shared = Workflow("bm08-shared", memory=None) if layout == "shared" else None
    for i in range(n):
        wf = shared or Workflow(f"bm08-{i}", memory=None)
        AgentNode(wf, f"A{i}", role="r", llm=fixed_latency_llm(LATENCY_S))
        if shared is None:
            workflows.append(wf)
        owner = hub if layout == "shared" else wf
        agents[f"A{i}"] = types.MethodType(_act(wf, f"A{i}"), owner)
    return (workflows or [shared]), agents


def _one_run(n: int, layout: str, rounds: int, concurrent: bool) -> dict:
    workflows, agents = _build(n, layout)
    configure_episode_concurrency(concurrent)
    try:
        episode = Episode(agents=agents, env={"x": 1}, reward_fn=_reward, max_rounds=rounds,
                          durable=False)
        for wf in workflows:                         # one turn each, before timing
            for name in wf.agent_states:
                wf.send(name, "warm up")
        with h.Probe() as probe:
            trajectory = episode.run()
    finally:
        configure_episode_concurrency(False)
    for wf in workflows:
        wf.close_sync()
    return {"wall_s": probe.wall, "cpu_s": probe.cpu,
            "result": [(s.actions, s.rewards) for s in trajectory]}


def run(reps: int = 5, quick: bool = False) -> dict:
    sizes = [3, 8] if quick else [1, 3, 4, 8, 16]
    rounds = 2 if quick else 5
    variants, summary = {}, {}
    with h.scratch_data_dir():
        for layout in ("separate", "shared"):
            for n in sizes:
                runs = h.interleave(
                    {"sequential": lambda n=n, l=layout: _one_run(n, l, rounds, False),
                     "concurrent": lambda n=n, l=layout: _one_run(n, l, rounds, True)}, reps)
                identical = all(a["result"] == b["result"]
                                for a, b in zip(runs["sequential"], runs["concurrent"]))
                medians = {}
                for name, items in runs.items():
                    walls = [r["wall_s"] / rounds for r in items]      # per round
                    medians[name] = h.median(walls)
                    variants.setdefault(f"{layout}/{name}", {})[str(n)] = {
                        "round_s_per_rep": walls, "round_ms": h.summarize_ms(walls),
                        "ratio_to_ideal": medians[name] / LATENCY_S,
                        "cpu_s_per_rep": [r["cpu_s"] for r in items]}
                    summary[f"BM-08 {layout} {name} N={n} round p50"] = {
                        "value": medians[name] * 1000.0, "unit": "ms", "gate": None}
                speedup = medians["sequential"] / medians["concurrent"]
                variants.setdefault(f"{layout}/comparison", {})[str(n)] = {
                    "speedup": speedup, "identical": identical}
                summary[f"BM-08 {layout} N={n} speed-up"] = {"value": speedup, "unit": "x",
                                                             "gate": None}
                summary[f"BM-08 {layout} N={n} identical results"] = {
                    "value": 1.0 if identical else 0.0, "unit": "1=yes", "gate": None}
    return h.make_result("BM-08", "Episode rounds, sequential vs concurrent",
                         {"agents": sizes, "rounds": rounds, "model_latency_s": LATENCY_S,
                          "reps": reps, "episode_concurrency_default": episode_concurrency()},
                         variants, summary)


if __name__ == "__main__":
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
