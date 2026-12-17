"""Deterministic stand-in models for the benchmarks (spec section 19).

``fixed_latency_llm`` is a ``CustomLLM`` that sleeps a fixed time and returns a fixed reply, so
latency and concurrency are the only things measured.  No network and no key are involved.
"""

from __future__ import annotations

import json
import time

from motif_ai import CustomLLM

_STATE = {"topic": "shipping", "summary": "a short summary of the turn",
          "beliefs": {"level1": {"k": {"value": 1, "confidence": 0.9}}}}
STATE_REPLY = "Answer. <motif_state>" + json.dumps(_STATE) + "</motif_state>"


def fixed_latency_llm(seconds: float = 0.0, with_state: bool = False) -> CustomLLM:
    """A model answering after ``seconds``.  ``with_state`` appends the state block that agents
    with memory expect."""
    reply = STATE_REPLY if with_state else "Answer."

    def generate(prompt, context=None, **kwargs):
        if seconds > 0:
            time.sleep(seconds)
        return reply

    return CustomLLM(generate)
