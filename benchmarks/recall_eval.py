#!/usr/bin/env python3
"""Recall with a real model: 24 facts told earlier, 24 reworded questions, ledger on and off.

    OPENAI_API_KEY=... python benchmarks/recall_eval.py [--model gpt-4.1-mini] [--repeats 1]

The history (every fact among four filler turns, 120 turns) is built with a dummy model that
writes a content-free summary, so the notes carry no facts: the only ways to the answer are
retrieval and, with the ledger on, the ledger.  Then the real model answers the questions with
the memory settings of production (default similarity cut).  An answer counts as right when it
contains the fact (a small pattern per question); the reply that says it lacks the information
is counted too.  Costs about 50 short requests per variant.  The key is read from the environment.
"""

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import retrieval_eval as data  # noqa: E402
import state_protocol_compliance as spc  # noqa: E402
from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, Workflow  # noqa: E402

# What a correct answer to each question in data.CASES contains.
EXPECTED = [r"ten percent|10 ?(%|percent)", r"peanut|nut", r"march", r"text", r"4,?000", r"lisbon",
            r"88213", r"vegetarian|alcohol", r"postgres", r"priya", r"supply management|dairy",
            r"6:40|6\.40|18:40", r"2027", r"weekend|night", r"90|ninety", r"12",
            r"stop|no longer|not (still|being|currently)|discontinu", r"typed|static",
            r"projector|fourth floor", r"sector", r"electric|hatchback", r"30", r"disk|full",
            r"toronto"]
assert len(EXPECTED) == len(data.CASES)


def filler_reply(prompt, context=None, **kwargs):
    state = {"topic": "chat", "summary": "The conversation continues."}
    return "Noted. <motif_state>" + json.dumps(state) + "</motif_state>"


def run(make_llm, **config):
    class W(Workflow):
        def __init__(self):
            super().__init__("recall-eval", memory=MemoryConfig(
                durable=False, early_return=False,
                maintenance=MaintenanceConfig(interval=0.01, min_new_turns=1), **config))
            self.agent = AgentNode(self, "A", role="a helpful assistant",
                                   llm=CustomLLM(filler_reply))

    with tempfile.TemporaryDirectory() as folder:
        os.environ["MOTIF_AI_DATA_DIR"] = folder
        wf = W()
        for i, (fact, _) in enumerate(data.CASES):
            wf.send("A", fact)
            for o in range(4):
                wf.send("A", data.FILLER[(i * 4 + o) % len(data.FILLER)])
        wf.memory_store.flush()
        wf.memory_store.wait_for_embeddings(120)
        real = make_llm()
        wf.agent.llm = real
        right, lacks, asked, missed = 0, 0, 0, []
        for (fact, question), pattern in zip(data.CASES, EXPECTED):
            text = wf.send("A", question).content or ""
            ok = bool(re.search(pattern, text, re.I))
            right += ok
            lacks += bool(spc.LACKS_INFO.search(text))
            if not ok:
                missed.append((question, text.replace("\n", " ")[:90]))
        asked = sum("<motif_recall>" in c["raw"] for c in real.calls)
        context = statistics.mean(c["context_chars"] for c in real.calls)
        seconds = statistics.median(c["seconds"] for c in real.calls)
        wf.close_sync()
    return right, lacks, asked, context, seconds, missed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        sys.exit("Set OPENAI_API_KEY in the environment.")

    def make_llm():
        return spc.RecordingLLM(api_key=key, endpoint="https://api.openai.com",
                                model=args.model, timeout=120)

    print(f"model: {args.model}; {len(data.CASES)} facts among {len(data.CASES) * 5} turns")
    for label, config in (("ledger off (search only)", {"ledger_tokens": 0}),
                          ("ledger on (default)", {})):
        for _ in range(args.repeats):
            right, lacks, asked, context, seconds, missed = run(make_llm, **config)
            print(f"{label:24s} right {right}/{len(data.CASES)}  said it lacks information {lacks}  "
                  f"asked for notes {asked}  context {context:.0f} chars  call {seconds:.2f} s")
            for question, answer in missed:
                print(f"    missed: {question!r} -> {answer!r}")


if __name__ == "__main__":
    main()
