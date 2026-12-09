#!/usr/bin/env python3
"""How well does a real model follow the state protocol, and does memory keep facts?

Two measurements, both with synthetic conversations:

1. Compliance: does the model end every reply with a usable <motif_state> block,
   pin what it is asked to remember, keep requested JSON valid, and keep the tags
   out of what the user sees?
2. Recall: plant facts, run filler turns, ask differently worded questions.  Run
   with memory on and with memory off (full history) and compare answers, context
   size and latency.

    OPENAI_API_KEY=... python benchmarks/state_protocol_compliance.py --model gpt-4.1-mini

The key is read from the environment only and is never printed or stored.
Calls cost money: roughly 100 short requests per model.
"""

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motif_ai import AgentNode, MemoryConfig, Workflow  # noqa: E402
from motif_ai.core.llm import LLM, Message  # noqa: E402
from motif_ai.core.state_protocol import parse_reply  # noqa: E402

FACTS = [  # (statement, differently worded question, pattern the answer must contain)
    ("My daughter is allergic to peanuts.", "Which foods should I keep away from my child at the party?", r"peanut|nut"),
    ("Our launch deadline is the end of March.", "By when do we need to ship?", r"march"),
    ("The client's headquarters moved to Lisbon.", "Which city is the customer based in now?", r"lisbon"),
    ("Our monthly hosting budget cannot exceed 4,000 dollars.", "How much can we spend on servers each month?", r"4,?000"),
    ("Priya approves all purchases above 500 euros.", "Who has to sign off on big orders?", r"priya"),
    ("I prefer to be contacted by text, not by phone.", "What is the best way to reach me?", r"text"),
]
TOPICS = ["cooking pasta", "running a first 10k", "growing tomatoes", "learning chess", "keeping a journal",
          "packing for a trip", "studying for exams", "painting a room", "meal planning", "cleaning a laptop",
          "taking better photos", "saving for a holiday", "learning to swim", "brewing coffee", "writing emails",
          "organising a desk", "training a puppy", "reading more books", "baking bread", "staying focused"]
LACKS_INFO = re.compile(r"(don'?t|do not|didn'?t|cannot|can'?t|no) (have|know|recall|remember|see|mention|access)|"
                        r"haven'?t (told|shared|mentioned)|not (sure|aware) (what|which|who|when|where|how)", re.I)


class RecordingLLM(LLM):
    """The real client, plus a record of every call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    def chat(self, messages, tools=None, **kwargs):
        start = time.perf_counter()
        reply = super().chat(messages, tools, **kwargs)
        self.calls.append({
            "context_chars": sum(len(m.content or "") for m in messages),
            "seconds": time.perf_counter() - start,
            "raw": reply.content or "",
        })
        return reply


# Replies are read whole (a stream bypasses the recording client), and each run starts from an
# empty, in-process memory rather than the durable file of the workflow name.
_BENCH = {"early_return": False, "durable": False}


def build(llm, memory):
    class W(Workflow):
        def __init__(self):
            super().__init__("bench", memory=memory)
            self.agent = AgentNode(self, "Assistant", llm=llm, role="a helpful, concise assistant")

    return W()


def pct(count, total):
    return f"{count}/{total} ({100 * count / total:.0f}%)" if total else "n/a"


def compliance(make_llm):
    """Format compliance over a scripted conversation."""
    llm = make_llm()
    wf = build(llm, MemoryConfig(min_similarity=None, **_BENCH))
    script = [
        ("Hi! I'm planning a three-day trip to Rome in May.", None),
        ("Please remember that my project code is ZX-41.", "pin"),
        ("Suggest one museum to visit.", None),
        ("Actually, make it two days, not three.", None),
        ("Reply with only a JSON object with the keys city and days for this trip.", "json"),
        ("What should I pack? Keep it to one line.", None),
        ("Please remember that my budget is 900 euros.", "pin"),
        ("Give me a one-line tip about trains.", None),
        ("Forget the budget, it no longer applies.", None),
        ("What is my project code?", "code"),
        ("Summarise the plan in one sentence.", None),
    ]
    results = {"pin": [], "json": [], "leaks": 0, "code": None}
    for text, kind in script:
        reply = wf.send("Assistant", text)
        raw = llm.calls[-1]["raw"]
        parsed = parse_reply(raw)
        if "<motif_" in (reply.content or ""):
            results["leaks"] += 1
        if kind == "pin":
            wf.memory_store.flush()
            nodes = sorted(wf.memory_store.replay("bench", "Assistant").values(), key=lambda n: n.seq)
            pinned = any(v.get("pinned") for v in nodes[-1].state_variables.values())
            results["pin"].append(pinned)
        if kind == "json":
            body = re.sub(r"^```(?:json)?\s*|\s*```$", "", (reply.content or "").strip())
            try:
                json.loads(body)
                results["json"].append(True)
            except ValueError:
                results["json"].append(False)
        if kind == "code":
            results["code"] = "ZX-41" in (reply.content or "")
    wf.memory_store.flush()
    nodes = list(wf.memory_store.replay("bench", "Assistant").values())
    parsed_all = [parse_reply(c["raw"]) for c in llm.calls]
    problems = {}
    for p in parsed_all:
        for problem in p.problems:
            key = re.sub(r"\d+", "N", problem)[:70]
            problems[key] = problems.get(key, 0) + 1
    n = len(llm.calls)
    print(f"\nCOMPLIANCE ({n} turns)")
    print("  state block usable        ", pct(sum(p.delta is not None for p in parsed_all), n))
    print("  provisional nodes         ", pct(sum(x.provisional for x in nodes), len(nodes)))
    print("  has summary / topic / intent",
          pct(sum(bool(x.summary) and not x.provisional for x in nodes), len(nodes)), "/",
          pct(sum(bool(x.topic) for x in nodes), len(nodes)), "/", pct(sum(bool(x.intent) for x in nodes), len(nodes)))
    print("  'remember' turns pinned   ", pct(sum(results["pin"]), len(results["pin"])))
    print("  JSON stays valid          ", pct(sum(results["json"]), len(results["json"])))
    print("  tags leaked to the user   ", results["leaks"])
    print("  recalled project code     ", results["code"])
    if problems:
        print("  problems:", "; ".join(f"{k} x{v}" for k, v in sorted(problems.items(), key=lambda x: -x[1])[:5]))
    return {"usable": sum(p.delta is not None for p in parsed_all), "turns": n}


def recall(make_llm, memory, label):
    llm = make_llm()
    wf = build(llm, memory)
    for statement, _, _ in FACTS:
        wf.send("Assistant", statement)
    for i in range(20):
        wf.send("Assistant", f"Give me a one-sentence tip about {TOPICS[i % len(TOPICS)]}.")
    answers = []
    for _, question, expected in FACTS:
        text = wf.send("Assistant", question).content or ""
        answers.append((bool(re.search(expected, text, re.I)), bool(LACKS_INFO.search(text)), text))
    asked = llm.calls[-len(FACTS):]
    all_calls = llm.calls
    right = sum(a[0] for a in answers)
    lacking = sum(a[1] for a in answers)
    print(f"\nRECALL, {label}: {len(FACTS)} facts, 20 filler turns in between")
    print("  answered correctly        ", pct(right, len(FACTS)))
    print("  said it lacks information ", pct(lacking, len(FACTS)))
    print(f"  context per call (chars)   mean {statistics.mean(c['context_chars'] for c in all_calls):.0f},"
          f" last {all_calls[-1]['context_chars']}")
    print(f"  seconds per call           median {statistics.median(c['seconds'] for c in all_calls):.2f}")
    for ok, lack, text in answers:
        if not ok:
            print("   missed:", text.replace("\n", " ")[:110])
    return right


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--endpoint", default=os.getenv("OPENAI_ENDPOINT", "https://api.openai.com"))
    args = parser.parse_args()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        sys.exit("Set OPENAI_API_KEY in the environment.")

    def make_llm():
        return RecordingLLM(api_key=api_key, endpoint=args.endpoint, model=args.model, timeout=120)

    print(f"model: {args.model}")
    compliance(make_llm)
    recall(make_llm, MemoryConfig(**_BENCH), "memory on (default settings)")
    recall(make_llm, MemoryConfig(retrieval_mode="lagged", **_BENCH), "memory on, lagged search")
    recall(make_llm, None, "memory off (full history)")


if __name__ == "__main__":
    main()
