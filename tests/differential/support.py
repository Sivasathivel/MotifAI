"""Helpers a program under differential test imports (``from tests.differential.support import``
via ``sys.path``; see ``harness.run_program``).

The program uses ``recording_llm`` for its models.  Every model call appends one JSON line
(agent, prompt, reply) to the file named by ``MOTIF_DIFF_TRACE``, so the harness can compare the
per-agent call sequences of two runs.  The program prints its result as one JSON object on the
last line of stdout (``emit_result``).
"""

from __future__ import annotations

import json
import os
import threading

from motif_ai import CustomLLM

_lock = threading.Lock()


def _record(agent: str, prompt: str, reply: str) -> None:
    path = os.environ.get("MOTIF_DIFF_TRACE")
    if not path:
        return
    with _lock, open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"agent": agent, "prompt": prompt, "reply": reply}) + "\n")


def recording_llm(agent: str, reply_fn=None) -> CustomLLM:
    """A deterministic model: the reply is ``reply_fn(prompt)`` or ``"<agent>:<prompt>"``."""
    def generate(prompt, context=None, **kwargs):
        reply = reply_fn(prompt) if reply_fn else f"{agent}:{prompt}"
        _record(agent, prompt, reply)
        return reply
    return CustomLLM(generate)


def emit_result(value) -> None:
    print(json.dumps(value, sort_keys=True))
