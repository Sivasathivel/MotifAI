"""A fake credential service for tests: ``svc.routes[(METHOD, path)]`` is ``(status, headers, body)`` or a list
of them (served in turn, the last one repeating); ``svc.calls`` records each request."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class Service:
    def __init__(self):
        self.routes, self.calls, self.delay = {}, [], 0.0


@pytest.fixture
def svc():
    """A fake credential service: ``routes[(METHOD, path)]`` is ``(status, headers, body)`` or a list of them."""
    state = Service()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle_any(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            path, _, query = self.path.partition("?")
            state.calls.append({"method": self.command, "path": path, "query": query, "body": body,
                                "headers": {k.lower(): v for k, v in self.headers.items()}})
            if state.delay:
                time.sleep(state.delay)
            answer = state.routes.get((self.command, path), (404, {}, b""))
            if isinstance(answer, list):
                answer = answer.pop(0) if len(answer) > 1 else answer[0]
            status, headers, payload = answer
            if isinstance(payload, (dict, list)):
                payload = json.dumps(payload).encode()
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_PUT = do_POST = handle_any

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{srv.server_port}"
    yield state
    srv.shutdown()
