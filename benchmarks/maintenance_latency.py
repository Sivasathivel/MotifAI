"""Does the background compactor slow ``send()`` down?  Uses a dummy model, so it needs no key.

    python3 benchmarks/maintenance_latency.py [turns] [pause_ms]

Compares ``send()`` latency with maintenance off and on, back to back and with a pause between
calls (as a real model call leaves).  Each configuration runs several times, interleaved, and the
medians are compared; the aim is a difference within the noise of the machine.
"""

import json
import statistics
import sys
import time

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow


def reply(prompt, context=None, **kw):
    state = {"topic": "shipping", "summary": "a short summary of the turn",
             "beliefs": {"level1": {"k": {"value": 1, "confidence": 0.9}}}}
    return "Answer. <motif_state>" + json.dumps(state) + "</motif_state>"


def run(maintenance, turns, pause):
    class W(Workflow):
        def __init__(self):
            super().__init__("bench", memory=MemoryConfig(maintenance=maintenance))
            self.agent = AgentNode(self, "A", role="r", llm=CustomLLM(reply))

    wf = W()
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


def main():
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
