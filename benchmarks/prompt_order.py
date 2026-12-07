#!/usr/bin/env python3
"""Does putting the state instruction before the memory help the provider's prompt cache,
and does it cost compliance?  Needs a real model.

    OPENAI_API_KEY=... python benchmarks/prompt_order.py [--model gpt-4.1-mini] [--repeats 2]

Streaming is off (``early_return=False``) because a stream does not report token usage.
``current``: role prompt, memory, state instruction (what the SDK sends).
``instruction first``: role prompt, state instruction, memory.
The key is read from the environment only.  Costs a few dozen short requests.
"""

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import state_protocol_compliance as spc  # noqa: E402
from motif_ai import AgentNode, MemoryConfig, Workflow  # noqa: E402
from motif_ai.core import agent_memory  # noqa: E402
from motif_ai.core.state_protocol import parse_reply, state_instruction  # noqa: E402

USAGE = []                                   # (prompt_tokens, cached_tokens) per call
_post = requests.post


def _recording_post(*args, **kwargs):
    response = _post(*args, **kwargs)
    if kwargs.get("stream"):                 # a stream is read by the caller, not here
        return response
    try:
        usage = response.json().get("usage", {})
        USAGE.append((usage.get("prompt_tokens", 0),
                      (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)))
    except ValueError:
        pass
    return response


requests.post = _recording_post
_original = agent_memory.add_state_instruction


def instruction_first(prompt, config=None):
    head, marker, memory = prompt.partition("\n\nMemory (your notes")
    text = _original(head, config)
    return text + marker + memory if marker else text


ORDERS = {"current": _original, "instruction first": instruction_first}
LONG_ROLE = ("You are a careful assistant for a logistics company. " +
             "Follow the company handbook: be concise, cite item numbers, never guess. " * 90)


def long_prompt_run(make_llm, turns=12):
    """Cached share of the prompt over a conversation, with a role prompt long enough to cache."""
    llm = make_llm()

    class W(Workflow):
        def __init__(self):
            super().__init__("order", memory=MemoryConfig(min_similarity=None, early_return=False, durable=False))
            self.agent = AgentNode(self, "A", llm=llm, role=LONG_ROLE)

    wf = W()
    start = len(USAGE)
    times = []
    for i in range(turns):
        t = time.perf_counter()
        wf.send("A", f"Note {i}: shipment {100 + i} left the dock; say ok in a few words.")
        times.append(time.perf_counter() - t)
    used = USAGE[start:]
    prompt = sum(p for p, _ in used)
    cached = sum(c for _, c in used)
    return cached / prompt if prompt else 0.0, statistics.median(times), prompt / len(used)


def compliance_rate(make_llm):
    llm = make_llm()
    wf = spc.build(llm, MemoryConfig(min_similarity=None, early_return=False, durable=False))
    script = ["Hi! I'm planning a three-day trip to Rome in May.",
              "Please remember that my project code is ZX-41.", "Suggest one museum to visit.",
              "Actually, make it two days, not three.", "What should I pack? One line.",
              "Please remember that my budget is 900 euros.", "Give me a one-line tip about trains.",
              "Summarise the plan in one sentence.", "What is my project code?"]
    for text in script:
        wf.send("Assistant", text)
    usable = sum(parse_reply(c["raw"]).delta is not None for c in llm.calls)
    return usable, len(llm.calls)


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

    print(f"model: {args.model}; instruction is about "
          f"{len(state_instruction(MemoryConfig().protocol)) // 4} tokens")
    for name, function in ORDERS.items():
        agent_memory.add_state_instruction = function
        usable = total = 0
        shares, medians, sizes = [], [], []
        for _ in range(args.repeats):
            u, t = compliance_rate(make_llm)
            usable += u
            total += t
            share, median, size = long_prompt_run(make_llm)
            shares.append(share)
            medians.append(median)
            sizes.append(size)
        print(f"{name:18s} usable state blocks {usable}/{total}   "
              f"long role prompt: ~{statistics.mean(sizes):.0f} prompt tokens, "
              f"cached {statistics.mean(shares):.0%}, send() median {statistics.median(medians):.2f} s")


if __name__ == "__main__":
    main()
