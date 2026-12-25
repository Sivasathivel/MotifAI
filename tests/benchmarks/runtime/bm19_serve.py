"""BM-19 serve: what a client call through ``motif-ai serve`` costs over a direct ``send_async``.

A ``serve`` process (SSE on loopback, instant model, agent with durable memory) is called by an MCP
client over HTTP; the same workflow is also called directly in this process.  Reported: warm p50 of
each, the difference (the cost of the transport, the session lookup and the MCP framing), and the
first call of a new session (its workflow is built then).  Memory per session is not reported: the
operating system's resident size is too noisy at this scale (it fell while sessions were added);
recorded as a deferral in the spec.  No gate until a baseline exists (spec 19).
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict

from tests.benchmarks.runtime import harness as h
from motif_ai import AgentNode, CustomLLM, Workflow

REPLY = "Answer. <motif_state>" + json.dumps({"topic": "t", "summary": "s", "beliefs": {}}) + "</motif_state>"
APP = '''
from motif_ai import AgentNode, CustomLLM, Workflow
def make(session):
    wf = Workflow("bm19", instance=session)
    AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **kw: %r))
    return wf
''' % REPLY


async def _measure(url: str, ops: int, sessions: int) -> Dict[str, Any]:
    from mcp import ClientSession
    from mcp.client.sse import sse_client
    async with sse_client(url) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            warm = []
            for i in range(ops):
                started = time.perf_counter()
                await client.call_tool("A", {"message": f"question number {i}"})
                warm.append(time.perf_counter() - started)
            first = []
            for i in range(sessions):
                started = time.perf_counter()
                await client.call_tool("A", {"message": "hello", "session": f"s{i}"})
                first.append(time.perf_counter() - started)
            return {"warm": warm, "first": first}


def _one_run(ops: int, sessions: int) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        script, ready = os.path.join(tmp, "app.py"), os.path.join(tmp, "ready.json")
        with open(script, "w") as handle:
            handle.write(APP)
        env = dict(os.environ, MOTIF_AI_DATA_DIR=os.path.join(tmp, "data"))
        proc = subprocess.Popen([sys.executable, "-m", "motif_ai", "serve", script, "--workflow",
                                 "make", "--port", "0", "--ready-file", ready,
                                 "--max-sessions", str(sessions + 8)], env=env, cwd=tmp,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.time() + 60
            while not os.path.exists(ready):
                if proc.poll() is not None or time.time() > deadline:
                    raise RuntimeError("serve did not start")
                time.sleep(0.05)
            info = json.load(open(ready))
            result = asyncio.run(_measure(info["url"], ops, sessions))
        finally:
            proc.terminate()
            proc.wait(30)
    wf = Workflow("bm19-direct", instance="direct")
    try:
        AgentNode(wf, "A", role="r", llm=CustomLLM(lambda p, context=None, **kw: REPLY))

        async def direct():
            out = []
            for i in range(ops):
                started = time.perf_counter()
                await wf.send_async("A", f"question number {i}")
                out.append(time.perf_counter() - started)
            return out
        result["direct"] = asyncio.run(direct())
    finally:
        wf.close_sync()
    return result


def run(reps: int = 5, quick: bool = False) -> Dict[str, Any]:
    ops, sessions = (60, 20) if quick else (300, 100)
    runs = [_one_run(ops, sessions) for _ in range(reps)]
    warm_after = h.WARM_AFTER if ops > h.WARM_AFTER * 2 else 5
    served = [h.percentile([x * 1000 for x in r["warm"][warm_after:]], 50) for r in runs]
    direct = [h.percentile([x * 1000 for x in r["direct"][warm_after:]], 50) for r in runs]
    first_served = [h.percentile([x * 1000 for x in r["first"]], 50) for r in runs]
    variants = {"served": {"warm": h.summarize_ms([x for r in runs for x in r["warm"][warm_after:]]),
                           "warm_p50_ms_per_rep": served, "first_p50_ms_per_rep": first_served},
                "direct": {"warm": h.summarize_ms([x for r in runs for x in r["direct"][warm_after:]]),
                           "warm_p50_ms_per_rep": direct}}
    summary = {"BM-19 served call, warm p50": {"value": h.median(served), "unit": "ms", "gate": None},
               "BM-19 serve overhead p50": {"value": h.median([a - b for a, b in zip(served, direct)]),
                                            "unit": "ms", "gate": None},
               "BM-19 new session, first call p50": {"value": h.median(first_served), "unit": "ms",
                                                     "gate": None}}
    return h.make_result("BM-19", "Serve: cost per call and per first call of a session",
                         {"ops_per_rep": ops, "sessions": sessions, "reps": reps,
                          "model": "instant", "memory": "durable", "transport": "sse loopback",
                          "gate": "none until a baseline exists"}, variants, summary)
