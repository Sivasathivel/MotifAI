#!/usr/bin/env python3
"""What the state block costs in output tokens and time, and what it buys in recall.

    OPENAI_API_KEY=... python benchmarks/state_block_cost.py [--model gpt-4.1-mini] [--repeats 2]

Runs the recall scenario of ``state_protocol_compliance.py`` (facts, 20 filler turns, reworded
questions) with memory on, without streaming (usage is only reported for whole replies), and
reports per call: output tokens, the share of the reply taken by the state block, the call time,
and how many questions were answered correctly.  Variants change only the protocol limits, so a
change that saves time but loses facts shows up in the recall line.  The key is read from the
environment only.
"""

import argparse
import os
import re
import statistics
import sys
from dataclasses import replace
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import state_protocol_compliance as spc  # noqa: E402
from motif_ai import MemoryConfig  # noqa: E402
from motif_ai.core.state_protocol import CLOSE_TAG as CLOSE, OPEN_TAG as OPEN  # noqa: E402
from motif_ai.core.state_protocol import StateProtocolConfig, parse_reply  # noqa: E402

OUTPUT = []                                  # completion tokens of each non-streamed call
_post = requests.Session.post


def _recording_post(self, *args, **kwargs):
    response = _post(self, *args, **kwargs)
    if not kwargs.get("stream"):
        try:
            OUTPUT.append(response.json().get("usage", {}).get("completion_tokens", 0))
        except ValueError:
            pass
    return response


requests.Session.post = _recording_post

COMPACT = f"""\
End every reply with one state block: {OPEN}{{"topic": "", "summary": "", "state_variables": {{"key": {{"value": "", "pinned": false}}}}}}{CLOSE}
JSON only, no fence, never mentioned to the user. Use the fewest tokens: topic 2-4 words; summary only if this turn added a fact, one terse line with just the new facts (else ""); omit every empty or unchanged part; "pinned": true only for what the user asks you to remember."""

def _old():
    ns = {"OPEN_TAG": OPEN, "CLOSE_TAG": CLOSE}
    exec(open(os.environ["OLD_INSTR"]).read(), ns)
    return ns["_INSTRUCTION"]


VARIANTS = {
    "default": StateProtocolConfig(),
    **({"previous": StateProtocolConfig(instruction=_old())} if os.getenv("OLD_INSTR") else {}),
    "tight limits": replace(StateProtocolConfig(), max_summary_chars=250, max_changes=6,
                            max_value_chars=120, max_topic_chars=60, max_intent_chars=80),
}


def run(make_llm, protocol):
    llm = make_llm()
    wf = spc.build(llm, MemoryConfig(min_similarity=None, early_return=False, durable=False,
                                     protocol=protocol))
    first = len(OUTPUT)
    for statement, _, _ in spc.FACTS:
        wf.send("Assistant", statement)
    for i in range(20):
        wf.send("Assistant", f"Give me a one-sentence tip about {spc.TOPICS[i % len(spc.TOPICS)]}.")
    right = 0
    for _, question, expected in spc.FACTS:
        right += bool(re.search(expected, wf.send("Assistant", question).content or "", re.I))
    tokens = OUTPUT[first:]
    blocks = [len(c["raw"]) - len(parse_reply(c["raw"]).text) for c in llm.calls]
    share = [b / max(len(c["raw"]), 1) for b, c in zip(blocks, llm.calls)]
    usable = sum(parse_reply(c["raw"]).delta is not None for c in llm.calls)
    return {"tokens": statistics.mean(tokens), "share": statistics.mean(share),
            "seconds": statistics.median(c["seconds"] for c in llm.calls),
            "usable": usable, "calls": len(llm.calls), "right": right}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        sys.exit("Set OPENAI_API_KEY in the environment.")

    def make_llm():
        return spc.RecordingLLM(api_key=key, endpoint="https://api.openai.com",
                                model=args.model, timeout=120)

    print(f"model: {args.model}")
    for name, protocol in VARIANTS.items():
        runs = [run(make_llm, protocol) for _ in range(args.repeats)]
        total = lambda k: sum(r[k] for r in runs)  # noqa: E731
        print(f"{name:13s} output {statistics.mean(r['tokens'] for r in runs):5.0f} tokens/call, "
              f"state block {statistics.mean(r['share'] for r in runs):4.0%} of the reply, "
              f"call {statistics.median(r['seconds'] for r in runs):.2f} s, "
              f"usable blocks {total('usable')}/{total('calls')}, "
              f"facts recalled {total('right')}/{len(spc.FACTS) * args.repeats}")


if __name__ == "__main__":
    main()
