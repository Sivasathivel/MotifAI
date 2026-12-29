"""BM-20 async provider I/O: what native async HTTP would buy over the thread offload that ``send_async`` uses.

``LLM.chat_async`` runs the blocking ``requests`` call in the SDK's ``model`` pool (64 threads by default).  This
measures whether that is a bottleneck, by making N concurrent calls to a local server that answers after
``LATENCY_S``, each variant in a **fresh process** (so thread counts and resident size are its own):

* ``threads``: the SDK as it is (``LLM(...).chat_async``, pool of 64 threads);
* ``threads_n``: the same with the pool sized to N (``configure_executor(model_workers=N)``), what a user would do
  today to lift the cap;
* ``httpx``: one ``httpx.AsyncClient`` and ``asyncio.gather`` of N posts of the same body, parsed with ``json``: the
  floor of a native adapter (the shared loop's permits, retries and events would be added to it, as they are to
  the threaded call);
* ``streams``: the same N posts over ``asyncio.open_connection`` with a hand-written HTTP/1.1 request and a
  content-length read (standard library only; a floor, not a candidate: no chunked replies, proxies, redirects or
  HTTP/2).

Reported per N: wall over the ideal (one latency), process CPU seconds, peak threads, peak resident size, errors.
The server is a separate process (raw asyncio, keep-alive), so its work is not in the numbers.  No gate until a
baseline exists (spec 19); the numbers decide whether M8d builds a native async path (see the spec).
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from typing import Any, Dict

from tests.benchmarks.runtime import harness as h

LATENCY_S = 0.2
CHAT = {"id": "c", "model": "m", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
VARIANTS = ("threads", "threads_n", "httpx", "streams")

SERVER = r'''
import asyncio, json, sys
BODY = json.dumps(%r).encode()
LATENCY = float(sys.argv[1])
async def handle(reader, writer):
    try:
        while True:
            head = await reader.readuntil(b"\r\n\r\n")
            length = 0
            for line in head.split(b"\r\n"):
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":")[1])
            if length:
                await reader.readexactly(length)
            await asyncio.sleep(LATENCY)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                         + str(len(BODY)).encode() + b"\r\n\r\n" + BODY)
            await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        writer.close()
async def main():
    server = await asyncio.start_server(handle, "127.0.0.1", 0, backlog=4096)
    print(server.sockets[0].getsockname()[1], flush=True)
    async with server:
        await server.serve_forever()
asyncio.run(main())
''' % (CHAT,)


class _Server:
    def __enter__(self) -> "_Server":
        self.proc = subprocess.Popen([sys.executable, "-c", SERVER, str(LATENCY_S)],
                                     stdout=subprocess.PIPE, text=True)
        self.port = int(self.proc.stdout.readline())
        return self

    def __exit__(self, *exc) -> None:
        self.proc.kill()
        self.proc.wait()


def _worker(variant: str, n: int, port: int) -> Dict[str, Any]:
    """Make ``n`` concurrent calls in this process and print what it cost."""
    import asyncio
    peak = {"threads": 0}
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            peak["threads"] = max(peak["threads"], threading.active_count())
            time.sleep(0.005)
    errors = 0
    url = f"http://127.0.0.1:{port}/v1/chat/completions"

    if variant in ("threads", "threads_n"):
        from motif_ai.core.executor import configure_executor
        from motif_ai.core.llm import LLM, Message
        if variant == "threads_n":
            configure_executor(model_workers=max(n, 1))
        llm = LLM(endpoint=f"http://127.0.0.1:{port}/v1", api_key="k", model="m")
        messages = [Message(role="user", content="hi")]

        async def one():
            await llm.chat_async(messages)

        async def main():
            await one()                                   # warm up: pool, session, first connection
            sampler = threading.Thread(target=sample, daemon=True)
            sampler.start()
            t0, c0 = time.perf_counter(), time.process_time()
            results = await asyncio.gather(*(one() for _ in range(n)), return_exceptions=True)
            return time.perf_counter() - t0, time.process_time() - c0, results
    elif variant == "streams":
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
        request = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer k\r\n"
                   b"Content-Type: application/json\r\nContent-Length: " + str(len(body)).encode()
                   + b"\r\n\r\n" + body)

        async def one():
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(request)
                await writer.drain()
                head = await reader.readuntil(b"\r\n\r\n")
                length = 0
                for line in head.split(b"\r\n"):
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":")[1])
                json.loads((await reader.readexactly(length)).decode())
            finally:
                writer.close()

        async def main():
            await one()
            sampler = threading.Thread(target=sample, daemon=True)
            sampler.start()
            t0, c0 = time.perf_counter(), time.process_time()
            results = await asyncio.gather(*(one() for _ in range(n)), return_exceptions=True)
            return time.perf_counter() - t0, time.process_time() - c0, results
    else:
        import httpx
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}

        async def main():
            limits = httpx.Limits(max_connections=n + 1, max_keepalive_connections=n + 1)
            async with httpx.AsyncClient(limits=limits, timeout=60) as client:
                async def one():
                    reply = await client.post(url, json=payload, headers={"Authorization": "Bearer k"})
                    reply.raise_for_status()
                    json.loads(reply.text)
                await one()
                sampler = threading.Thread(target=sample, daemon=True)
                sampler.start()
                t0, c0 = time.perf_counter(), time.process_time()
                results = await asyncio.gather(*(one() for _ in range(n)), return_exceptions=True)
                return time.perf_counter() - t0, time.process_time() - c0, results

    wall, cpu, results = asyncio.run(main())
    stop.set()
    errors = sum(1 for r in results if isinstance(r, BaseException))
    return {"wall_s": wall, "cpu_s": cpu, "threads": peak["threads"] - 1,
            "rss_mb": h.peak_rss_bytes() / 1e6, "errors": errors}


def _spawn(variant: str, n: int, port: int) -> Dict[str, Any]:
    done = subprocess.run([sys.executable, "-m", "tests.benchmarks.runtime.bm20_async_io", "--worker",
                           variant, str(n), str(port)], capture_output=True, text=True, timeout=300)
    if done.returncode != 0:
        raise RuntimeError(f"{variant} N={n}: {done.stderr[-400:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def run(reps: int = 5, quick: bool = False) -> dict:
    sizes = [16, 64, 256] if quick else [16, 64, 128, 256, 512, 1024]
    variants: Dict[str, Any] = {}
    summary: Dict[str, Any] = {}
    with _Server() as server:
        for n in sizes:
            runs = h.interleave({v: (lambda v=v, n=n: _spawn(v, n, server.port)) for v in VARIANTS}, reps)
            for name, items in runs.items():
                walls = [r["wall_s"] for r in items]
                ratio = h.median(walls) / LATENCY_S
                variants.setdefault(name, {})[str(n)] = {
                    "wall_s_per_rep": walls, "wall_ms": h.summarize_ms(walls), "ratio_to_ideal": ratio,
                    "cpu_s_per_rep": [r["cpu_s"] for r in items],
                    "threads_per_rep": [r["threads"] for r in items],
                    "rss_mb_per_rep": [r["rss_mb"] for r in items],
                    "errors": sum(r["errors"] for r in items)}
                summary[f"BM-20 {name} N={n} ratio to ideal"] = {"value": ratio, "unit": "x", "gate": None}
                summary[f"BM-20 {name} N={n} cpu"] = {
                    "value": h.median([r["cpu_s"] for r in items]) * 1000.0, "unit": "ms", "gate": None}
                summary[f"BM-20 {name} N={n} threads"] = {
                    "value": h.median([r["threads"] for r in items]), "unit": "threads", "gate": None}
                summary[f"BM-20 {name} N={n} rss"] = {
                    "value": h.median([r["rss_mb"] for r in items]), "unit": "MB", "gate": None}
    return h.make_result("BM-20", "async provider I/O: thread offload against native async",
                         {"concurrent_calls": sizes, "server_latency_s": LATENCY_S, "reps": reps},
                         variants, summary)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print(json.dumps(_worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))))
        sys.exit(0)
    sys.exit(h.main_for(run, __doc__.splitlines()[0]))
