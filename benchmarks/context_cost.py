"""What an agent is shown per turn, and what a turn costs, with refs and graph search.

Uses a dummy model (no key, no network stalls): the numbers are the framework's own cost.

    python3 benchmarks/context_cost.py [turns] [repeats]

Two agents talk about different things.  Agent B is asked, every turn, a question that depends on
what A noted.  Compared: the whole history sent every turn (what a plain chat loop does), B on its
own notes, B with ``search_scope="graph"``, and B given ``refs=["A"]``.  Tokens are counted as
characters / 4, which is rough but the same for every row.
"""

import json
import os
import statistics
import sys
import tempfile
import time

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow

FACTS = ["The vault code is {n}.", "Shipment {n} leaves from the Rotterdam dock.",
         "Invoice {n} was approved by Priya.", "The client in Lisbon asked for plan {n}."]


def run(label, turns, **options):
    seen, answered = [], []

    def generate(who):
        def fn(prompt, context=None, **kw):
            if who == "B":
                seen.append(sum(len(m.content) for m in context) / 4)
            text = context[-1].content.split("\n")[0]
            state = {"topic": f"{who} work", "summary": f"{who} noted {text}"}
            return f"Answer. <motif_state>{json.dumps(state)}</motif_state>"
        return CustomLLM(fn)

    refs = options.pop("refs", False)
    config = MemoryConfig(durable=False, maintenance=MaintenanceConfig(interval=0.01, min_new_turns=1),
                          **options)

    class W(Workflow):
        def __init__(self):
            super().__init__("cost", memory=config)
            self.a = AgentNode(self, "A", role="notes facts", llm=generate("A"))
            self.b = AgentNode(self, "B", role="answers questions", llm=generate("B"))

    with tempfile.TemporaryDirectory() as folder:
        os.environ["MOTIF_AI_DATA_DIR"] = folder
        wf = W()
        wf.send("A", "warm up")
        wf.send("B", "warm up")
        history, samples = 0, []
        for n in range(turns):
            fact = FACTS[n % len(FACTS)].format(n=n)
            wf.send("A", fact)
            question = f"What did the other agent note about item {n}?"
            start = time.perf_counter()
            wf.send("B", question, refs=["A"] if refs else None)
            samples.append(time.perf_counter() - start)
        wf.close_sync()
    return seen, samples


def main():
    turns = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    rows = {"B alone": {}, "B, search_scope=graph": {"search_scope": "graph"},
            "B, refs=['A']": {"refs": True}}
    # what a plain loop sends: the fixed part B sees on its first turn plus every earlier
    # question and its short reply, in full
    first, _ = run("first", 1, search_scope="agent")
    fixed = first[0]
    per_turn = (len("What did the other agent note about item 00?") + len("Answer.")) / 4
    full = [fixed + n * per_turn for n in range(turns)]
    print(f"{turns} turns of B after A has noted {turns} facts")
    print(f"  {'':24s} tokens/turn (last 10 turns)   send() median")
    print(f"  {'whole history':24s} {statistics.mean(full[-10:]):10.0f}                  n/a")
    for label, options in rows.items():
        tokens, medians = [], []
        for _ in range(repeats):
            seen, samples = run(label, turns, **dict(options))
            tokens.append(statistics.mean(seen[-10:]))
            medians.append(statistics.median(samples) * 1000)
        print(f"  {label:24s} {statistics.median(tokens):10.0f}                "
              f"{statistics.median(medians):7.2f} ms")


if __name__ == "__main__":
    main()
