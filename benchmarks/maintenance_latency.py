"""Does the background compactor slow ``send()`` down?  Uses a dummy model, so it needs no key.

    python3 benchmarks/maintenance_latency.py [turns] [pause_ms]
    python3 benchmarks/maintenance_latency.py durability [turns] [repeats]

Compares ``send()`` latency with maintenance off and on, back to back and with a pause between
calls (as a real model call leaves).  Each configuration runs several times, interleaved, and the
medians are compared; the aim is a difference within the noise of the machine.  The ``durability``
form compares memory only, a durable store (journal, file database) and a durable store that
flushes the disk on every turn.
"""

import json
import os
import statistics
import sys
import tempfile
import time

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow


def reply(prompt, context=None, **kw):
    state = {"topic": "shipping", "summary": "a short summary of the turn",
             "beliefs": {"level1": {"k": {"value": 1, "confidence": 0.9}}}}
    return "Answer. <motif_state>" + json.dumps(state) + "</motif_state>"


def run(maintenance, turns, pause, durable=False, fsync="never"):
    class W(Workflow):
        def __init__(self):
            super().__init__("bench", memory=MemoryConfig(
                maintenance=maintenance, durable=durable, fsync=fsync))
            self.agent = AgentNode(self, "A", role="r", llm=CustomLLM(reply))

    with tempfile.TemporaryDirectory() as folder:       # a new history for every run
        os.environ["MOTIF_AI_DATA_DIR"] = folder
        return _measure(W(), turns, pause)


def _measure(wf, turns, pause):
    wf.send("A", "warm up")
    samples = []
    for i in range(turns):
        start = time.perf_counter()
        wf.send("A", f"message {i} about shipping schedules and delays")
        samples.append(time.perf_counter() - start)
        if pause:
            time.sleep(pause)
    live = len(wf.agent_states["A"].memory.graph)
    wf.close_sync()
    return samples, live


def durability(turns, reps=3):
    """The cost of a durable store (journal, file database) against memory only, back to back."""
    on = MaintenanceConfig(interval=0.01, min_new_turns=1)
    medians = {"memory": [], "durable": [], "durable, fsync each turn": []}
    for _ in range(reps):
        for label, kwargs in (("memory", {}), ("durable", {"durable": True}),
                              ("durable, fsync each turn", {"durable": True, "fsync": "commit"})):
            samples, _ = run(on, turns, 0.0, **kwargs)
            medians[label].append(statistics.median(samples) * 1000)
    base = statistics.median(medians["memory"])
    for label, values in medians.items():
        m = statistics.median(values)
        print(f"{label:26s}: send() median {m:5.2f} ms ({m - base:+.2f} ms)")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "durability":
        durability(int(sys.argv[2]) if len(sys.argv) > 2 else 200,
                   int(sys.argv[3]) if len(sys.argv) > 3 else 3)
        return
    turns = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    pause = (float(sys.argv[2]) if len(sys.argv) > 2 else 50) / 1000
    off = MaintenanceConfig(enabled=False)
    on = MaintenanceConfig(interval=0.01, min_new_turns=1)
    for label, gap in (("back to back", 0.0), (f"{pause * 1000:.0f} ms pause", pause)):
        medians = {"off": [], "on": []}
        live = {}
        for _ in range(3):
            for name, config in (("off", off), ("on", on)):
                samples, live[name] = run(config, turns, gap)
                medians[name].append(statistics.median(samples) * 1000)
        a, b = statistics.median(medians["off"]), statistics.median(medians["on"])
        print(f"{label:14s}: send() median off {a:5.2f} ms, on {b:5.2f} ms ({b - a:+.2f} ms); "
              f"live nodes at the end {live['off']} off, {live['on']} on")


if __name__ == "__main__":
    main()
