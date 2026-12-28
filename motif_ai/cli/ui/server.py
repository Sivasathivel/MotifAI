"""The UI's HTTP server: loopback only, a random token, and the checks that go with them.  Read only, unless it was
started with ``--allow-answers``: then one write exists, ``POST /api/answer``, which leaves an answer in a run's
mailbox (never touching the run or starting anything), with the same checks plus a JSON body of at most 64 KiB.

* Bound to 127.0.0.1; the port is the one asked for or a free one.
* ``GET`` only (and the one POST above).  The page and its script are served without the token (they hold nothing); every ``/api`` call
  needs it, sent as the header ``X-Motif-Token`` (compared in constant time).  The token is in the address the
  command prints, after ``#``, so it is never sent to a server, a log or a Referer; the page keeps it in memory.
* The ``Host`` header must name this server (``127.0.0.1`` or ``localhost`` with its port) and an ``Origin``, when
  there is one, must be this server: a page on another site, or a name that points here by DNS rebinding, is refused.
* No cookies, no CORS headers, a strict Content-Security-Policy, ``nosniff``, ``no-store``.
* Bounded: a request is read for 30 s at most, a JSON answer is at most 8 MiB, at most 8 live streams at once.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import parse_qsl, urlsplit

from motif_ai.cli.ui import api

log = logging.getLogger("motif_ai.ui")

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
_FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/style.css": ("style.css", "text/css; charset=utf-8")}
MAX_BODY = 8 * 1024 * 1024
MAX_POST = 70 * 1024
MAX_STREAMS = 8
REQUEST_TIMEOUT_S = 30
KEEPALIVE_S = 15
POLL_S = 0.5
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


_STREAM = re.compile(r"/api/run/([^/]+)/events")


class UIServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32

    def __init__(self, port: int = 0, token: Optional[str] = None, allow_answers: bool = False) -> None:
        self.token = token or secrets.token_urlsafe(32)
        self.allow_answers = allow_answers
        self.streams = threading.BoundedSemaphore(MAX_STREAMS)
        self.stopping = threading.Event()
        super().__init__(("127.0.0.1", port), _Handler)
        self.hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/#token={self.token}"

    def shutdown(self) -> None:
        self.stopping.set()
        super().shutdown()


class _Handler(BaseHTTPRequestHandler):
    server: UIServer
    timeout = REQUEST_TIMEOUT_S
    protocol_version = "HTTP/1.1"
    server_version = "motif-ai-ui"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:             # noqa: A002 - never logs a request
        log.debug("ui request: %s", format % args)

    # -- the checks every request passes ----------------------------------------------------
    def _refuse(self, status: int, message: str) -> None:
        body = json.dumps({"schema": 1, "error": message}).encode()
        self.send_response(status)
        self._headers("application/json; charset=utf-8", len(body))
        self.end_headers()
        self.wfile.write(body)

    def _headers(self, kind: str, length: Optional[int]) -> None:
        self.send_header("Content-Type", kind)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")

    def _allowed(self) -> bool:
        host = (self.headers.get("Host") or "").lower()
        if host not in self.server.hosts:
            self._refuse(403, "this server answers only to its own address")
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() not in {f"http://{h}" for h in self.server.hosts}:
            self._refuse(403, "cross-origin requests are refused")
            return False
        return True

    def _authorized(self) -> bool:
        given = self.headers.get("X-Motif-Token") or ""
        if not hmac.compare_digest(given.encode("utf-8", "replace"), self.server.token.encode()):
            self._refuse(401, "missing or wrong token: open the address `motif-ai ui` printed")
            return False
        return True

    def _method_not_allowed(self) -> None:
        self.send_response(405)
        self.send_header("Allow", "GET")
        body = b'{"schema": 1, "error": "the UI is read only: GET only"}'
        self._headers("application/json; charset=utf-8", len(body))
        self.end_headers()
        self.wfile.write(body)

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _method_not_allowed                    # noqa: N815

    def do_POST(self) -> None:                                           # noqa: N802
        if not (self.server.allow_answers and urlsplit(self.path).path == "/api/answer"):
            self.close_connection = True
            return self._method_not_allowed()
        if not self._allowed() or not self._authorized():
            self.close_connection = True
            return
        try:
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                self.close_connection = True
                return self._refuse(415, "send application/json")
            try:
                length = int(self.headers.get("Content-Length") or "")
            except ValueError:
                self.close_connection = True
                return self._refuse(411, "send a Content-Length")
            if not 0 < length <= MAX_POST:
                self.close_connection = True
                return self._refuse(413, f"the body must be 1 to {MAX_POST} bytes")
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._refuse(400, "the body is not JSON")
            if not isinstance(body, dict):
                return self._refuse(400, "the body must be a JSON object")
            data = json.dumps({"schema": 1, **api.answer(body)}).encode("utf-8")
            self.send_response(200)
            self._headers("application/json; charset=utf-8", len(data))
            self.end_headers()
            self.wfile.write(data)
        except api.ApiError as exc:
            self._refuse(exc.status, str(exc))
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            return
        except Exception:                                                # noqa: BLE001
            log.exception("ui answer failed")
            self._refuse(500, "the request failed; the details are in the log of `motif-ai ui` (-p all)")

    # -- GET --------------------------------------------------------------------------------
    def do_GET(self) -> None:                                           # noqa: N802
        if not self._allowed():
            return
        parts = urlsplit(self.path)
        path = parts.path
        if path in _FILES:
            return self._static(*_FILES[path])
        if not path.startswith("/api/"):
            return self._refuse(404, "not found")
        if not self._authorized():
            return
        query: Dict[str, str] = dict(parse_qsl(parts.query, keep_blank_values=True, max_num_fields=20))
        try:
            stream = _STREAM.fullmatch(path)
            if stream:
                return self._events(stream.group(1), query)
            data = api.dispatch(path, query)
            if data is None:
                return self._refuse(404, "not found")
            body = json.dumps({"schema": 1, "answers_allowed": self.server.allow_answers, **data},
                              default=str).encode("utf-8")
            if len(body) > MAX_BODY:
                return self._refuse(413, "the answer is over 8 MiB; narrow the request (limit, max_ops)")
            self.send_response(200)
            self._headers("application/json; charset=utf-8", len(body))
            self.end_headers()
            self.wfile.write(body)
        except api.ApiError as exc:
            self._refuse(exc.status, str(exc))
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            return
        except Exception:                                                # noqa: BLE001 - one request must not end the server
            log.exception("ui request failed")
            self._refuse(500, "the request failed; the details are in the log of `motif-ai ui` (-p all)")

    def _static(self, name: str, kind: str) -> None:
        try:
            with open(os.path.join(STATIC, name), "rb") as handle:
                body = handle.read()
        except OSError:
            return self._refuse(500, "the page is missing from this installation")
        self.send_response(200)
        self._headers(kind, len(body))
        self.end_headers()
        self.wfile.write(body)

    def _events(self, prefix: str, query: Dict[str, str]) -> None:
        """Server-sent events of a run: what it recorded, then (``follow=1``) what it records while it is active."""
        if not self.server.streams.acquire(blocking=False):
            return self._refuse(429, f"at most {MAX_STREAMS} live streams at once")
        store = None
        try:
            store, events = api.event_stream(prefix, query, query.get("follow") == "1")
            self.send_response(200)
            self._headers("text/event-stream", None)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            idle = 0.0
            for event in events:
                if self.server.stopping.is_set():
                    break
                if event is None:                                      # idle: a ping tells us when the reader left
                    idle += POLL_S
                    if idle >= KEEPALIVE_S:
                        idle = 0.0
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                    continue
                idle = 0.0
                self.wfile.write(b"data: " + json.dumps(event, default=str).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"event: end\ndata: {}\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass
        finally:
            self.server.streams.release()
            if store is not None:
                store.close()


def serve(port: int = 0, token: Optional[str] = None, ready_file: Optional[str] = None,
          announce=lambda text: print(text, flush=True), allow_answers: bool = False) -> int:
    """Run the server until interrupted.  Returns 0."""
    server = UIServer(port, token, allow_answers)
    announce(f"motif-ai ui: {server.url}")
    announce("motif-ai ui: " + ("can leave answers to interrupts (--allow-answers), " if allow_answers else "read only, ")
             + "this machine only; Ctrl-C to stop")
    if ready_file:
        tmp = f"{ready_file}.{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump({"url": server.url, "port": server.server_port, "pid": os.getpid()}, handle)
        os.replace(tmp, ready_file)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
