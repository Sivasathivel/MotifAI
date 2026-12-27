"""BM-16 providers: what an adapter costs over raw HTTP, and time to first token.

A local server (the same for every variant) answers instantly; each variant makes sequential calls:

* ``raw``: ``requests.post`` of the provider's JSON, parsed with ``json`` (the floor);
* ``openai``: ``LLM(provider="openai").chat`` (Chat Completions);
* ``openai-responses``: ``LLM(provider="openai-responses").chat``;
* ``anthropic``: ``LLM(provider="anthropic").chat`` (Messages API; includes merging turns and the
  system prompt);
* ``gemini``: ``LLM(provider="gemini").chat`` (generateContent; routes parameters, nests the system prompt);
* ``bedrock``: ``LLM(provider="bedrock").chat`` (Converse, **with SigV4 signing of every request**; the stream is
  AWS binary event-stream frames).

Reported: warm p50 of each, the cost over raw (the adapter and the shared loop: permits, retries
bookkeeping, observability, meta), and, for a stream whose server waits ``FIRST_S`` before the first
text and ``GAP_S`` between pieces, the time to first token over the raw stream.  No gate until a
baseline exists (spec 19).
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

import requests

from motif_ai.core.llm import LLM, Message
from motif_ai.core.providers import BedrockConverse
from tests.benchmarks.runtime import harness as h
from tests.eventstream_util import event as frame

FIRST_S, GAP_S, PIECES = 0.05, 0.005, 5
CHAT = {"id": "c", "model": "m", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
RESPONSES = {"id": "r", "model": "m", "status": "completed", "usage": {"input_tokens": 3, "output_tokens": 1},
             "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}
MESSAGES = {"id": "m", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 3, "output_tokens": 1}}
GENERATE = {"candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1}}
CONVERSE = {"output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}}, "stopReason": "end_turn",
            "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4}, "metrics": {"latencyMs": 1}}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        responses = self.path.endswith("/responses")
        messages = self.path.endswith("/messages")
        gemini = ":generateContent" in self.path or ":streamGenerateContent" in self.path
        converse = "/converse" in self.path
        if body.get("stream") or ":streamGenerateContent" in self.path or self.path.endswith("/converse-stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            time.sleep(FIRST_S)
            for i in range(PIECES):
                if converse:
                    self._chunk(frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": f"t{i}"}}), binary=True)
                    time.sleep(GAP_S)
                    continue
                if gemini:
                    event = {"candidates": [{"content": {"role": "model", "parts": [{"text": f"t{i}"}]}}]}
                elif messages:
                    event = {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "text_delta", "text": f"t{i}"}}
                elif responses:
                    event = {"type": "response.output_text.delta", "delta": f"t{i}"}
                else:
                    event = {"choices": [{"delta": {"content": f"t{i}"}}]}
                self._chunk(f"data: {json.dumps(event)}\n\n")
                time.sleep(GAP_S)
            if converse:
                self._chunk(frame("messageStop", {"stopReason": "end_turn"}) +
                            frame("metadata", {"usage": {"inputTokens": 3, "outputTokens": 5}}), binary=True)
            elif gemini:
                self._chunk('data: {"candidates": [{"finishReason": "STOP"}], '
                            '"usageMetadata": {"candidatesTokenCount": 5}}\n\n')
            elif messages:
                self._chunk('data: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, '
                            '"usage": {"output_tokens": 5}}\n\n')
                self._chunk('data: {"type": "message_stop"}\n\n')
            elif responses:
                self._chunk('data: {"type": "response.completed", "response": {"usage": {}}}\n\n')
            else:
                self._chunk('data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n')
                self._chunk("data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            return
        data = json.dumps(CONVERSE if converse else GENERATE if gemini else MESSAGES if messages else RESPONSES if responses else CHAT).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _chunk(self, text, binary: bool = False) -> None:
        raw = text if binary else text.encode()
        self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
        self.wfile.flush()

    def log_message(self, *a):
        pass


def _calls(url: str, count: int) -> Dict[str, Any]:
    session = requests.Session()
    messages = [Message("user", "hi")]
    chat = LLM(endpoint=url, model="m")
    resp = LLM(endpoint=url, model="m", provider="openai-responses")
    claude = LLM(endpoint=url, model="m", provider="anthropic", api_key="k")
    gem = LLM(endpoint=url, model="m", provider="gemini", api_key="k")
    bed = LLM(endpoint=url, model="m", provider=BedrockConverse(region="us-east-1",
                                                               credentials=lambda: ("AKID", "SECRET")))

    def raw(i):
        session.post(f"{url}/v1/chat/completions", json={"model": "m", "messages": [
            {"role": "user", "content": "hi"}]}).json()["choices"][0]["message"]["content"]

    def raw_stream():
        started = time.perf_counter()
        with session.post(f"{url}/v1/chat/completions", json={"model": "m", "stream": True, "messages": [
                {"role": "user", "content": "hi"}]}, stream=True) as r:
            for line in r.iter_lines():
                if line.startswith(b"data: ") and b'"t0"' in line:
                    return time.perf_counter() - started
        return float("nan")

    def ttft(llm):
        started = time.perf_counter()
        for _ in llm.stream_chat(messages):
            return time.perf_counter() - started
        return float("nan")
    out = {"raw": h.time_ops(raw, count),
           "openai": h.time_ops(lambda i: chat.chat(messages), count),
           "openai-responses": h.time_ops(lambda i: resp.chat(messages), count),
           "anthropic": h.time_ops(lambda i: claude.chat(messages), count),
           "gemini": h.time_ops(lambda i: gem.chat(messages), count),
           "bedrock": h.time_ops(lambda i: bed.chat(messages), count),
           "ttft": {"raw": [raw_stream() for _ in range(10)],
                    "openai": [ttft(chat) for _ in range(10)],
                    "openai-responses": [ttft(resp) for _ in range(10)],
                    "anthropic": [ttft(claude) for _ in range(10)],
                    "gemini": [ttft(gem) for _ in range(10)],
                    "bedrock": [ttft(bed) for _ in range(10)]}}
    return out


def run(reps: int = 5, quick: bool = False) -> Dict[str, Any]:
    count = 60 if quick else 300
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    try:
        runs = [_calls(url, count) for _ in range(reps)]
    finally:
        srv.shutdown()
    warm = lambda k: h.median([h.percentile([x * 1000 for x in r[k][20:]], 50) for r in runs])      # noqa: E731
    first = lambda k: h.median([h.percentile([x * 1000 for x in r["ttft"][k]], 50) for r in runs])  # noqa: E731
    summary: Dict[str, Dict[str, Any]] = {}
    for name in ("raw", "openai", "openai-responses", "anthropic", "gemini", "bedrock"):
        summary[f"BM-16 call p50, {name}"] = {"value": warm(name), "unit": "ms", "gate": None}
    for name in ("openai", "openai-responses", "anthropic", "gemini", "bedrock"):
        summary[f"BM-16 adapter cost over raw, {name}"] = {
            "value": warm(name) - warm("raw"), "unit": "ms", "gate": None}
        summary[f"BM-16 time to first token over raw, {name}"] = {
            "value": first(name) - first("raw"), "unit": "ms", "gate": None}
    summary["BM-16 time to first token, raw"] = {"value": first("raw"), "unit": "ms", "gate": None}
    return h.make_result("BM-16", "Providers: adapter cost over raw HTTP and time to first token",
                         {"calls": count, "reps": reps, "first_s": FIRST_S, "gap_s": GAP_S}, {
                             k: {"warm_p50_ms_per_rep": [h.percentile([x * 1000 for x in r[k][20:]], 50) for r in runs]}
                             for k in ("raw", "openai", "openai-responses", "anthropic", "gemini", "bedrock")}, summary)
