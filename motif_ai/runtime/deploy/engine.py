"""The container engine (docker or podman), called as an argument list with a small environment.

The engine gets what it needs to find its daemon and credentials, and nothing else: no API key of the operator's shell
reaches a build.  Output is kept bounded and passed through the redactor before it is shown."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from motif_ai.runtime.deploy.errors import DeployError
from motif_ai.runtime.redact import DefaultRedactor

BUILD_TIMEOUT_S = 1800.0
TAIL_LINES = 20
_PASS = ("PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT", "DOCKER_CERT_PATH",
         "DOCKER_TLS_VERIFY", "XDG_RUNTIME_DIR", "CONTAINER_HOST", "REGISTRY_AUTH_FILE", "BUILDKIT_PROGRESS")
_DIGEST = re.compile(r"digest:\s*(sha256:[0-9a-f]{64})")


def find(preferred: Optional[str] = None) -> Optional[str]:
    """``docker`` or ``podman`` on PATH (``MOTIF_AI_CONTAINER_ENGINE`` or ``preferred`` first); None when neither exists."""
    for name in ([preferred] if preferred else []) + ["docker", "podman"]:
        if name in ("docker", "podman") and shutil.which(name):
            return name
    return None


def clean_env() -> Dict[str, str]:
    return {k: v for k, v in os.environ.items() if k in _PASS}


def _run(args: List[str], cwd: Optional[str], timeout: float, env: Optional[Dict[str, str]] = None,
         stdout_to: Optional[str] = None) -> Tuple[int, List[str]]:
    """Run a helper as an argument list; the last lines of its output.  With ``stdout_to`` (a path) its standard output goes
    to that file (created here, 0600, never followed through a link) and only its standard error is read as the tail."""
    redactor = DefaultRedactor()
    tail: Deque[str] = deque(maxlen=TAIL_LINES)
    sink = None
    try:
        if stdout_to is not None:
            sink = os.fdopen(os.open(stdout_to, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600), "wb")
        proc = subprocess.Popen(args, cwd=cwd, env=env if env is not None else clean_env(), stdin=subprocess.DEVNULL,
                                stdout=sink if sink is not None else subprocess.PIPE,
                                stderr=subprocess.PIPE if sink is not None else subprocess.STDOUT, text=sink is None,
                                errors="replace" if sink is None else None)
    except OSError as exc:
        raise DeployError(1, f"could not start {args[0]}: {exc.strerror or exc}") from None
    finally:
        if sink is not None:
            sink.close()                                   # the child has its own copy of the descriptor

    def pump() -> None:
        for line in (proc.stdout if sink is None else (b.decode("utf-8", "replace") for b in proc.stderr)):
            tail.append(redactor.redact_text(line.rstrip("\n"))[:500])
    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise DeployError(1, f"{os.path.basename(args[0])} {args[1]} took more than {timeout:g} s and was stopped") from None
    except KeyboardInterrupt:
        proc.kill()
        proc.wait()
        raise DeployError(130, "interrupted") from None
    reader.join(5)
    return code, list(tail)


def run_tool(args: List[str], cwd: str, timeout: float = 120.0, stdout_to: Optional[str] = None) -> Tuple[int, List[str]]:
    """Run a helper (a lock-file exporter) as an argument list in ``cwd`` with the small environment; ``(exit code, last lines)``.
    ``stdout_to`` is the file its standard output is written to (for an exporter that prints the requirements)."""
    return _run(args, cwd, timeout, stdout_to=stdout_to)


def run_signer(args: List[str], env_names: List[str], cwd: str, timeout: float = 300.0) -> Tuple[int, List[str]]:
    """Run the operator's signer (or verifier) as an argument list.  It gets the small environment plus the variables the
    operator named (``[deploy] sign_env``), passed through by name: the tool never reads or shows their values."""
    env = clean_env()
    env.update({n: os.environ[n] for n in env_names if n in os.environ})
    return _run(args, cwd, timeout, env)


def build(engine: str, context: str, image: str, timeout: float = BUILD_TIMEOUT_S) -> None:
    code, tail = _run([engine, "build", "-t", image, context], None, timeout)
    if code != 0:
        raise DeployError(1, f"{engine} build failed (exit {code}):\n  " + "\n  ".join(tail[-TAIL_LINES:]),
                          "the base image must be present or pullable by the engine; check the last lines")


def push(engine: str, image: str, timeout: float = BUILD_TIMEOUT_S) -> Optional[str]:
    """Push ``image``; returns the digest the registry reported (None when the engine did not print one)."""
    code, tail = _run([engine, "push", image], None, timeout)
    if code != 0:
        raise DeployError(1, f"{engine} push failed (exit {code}):\n  " + "\n  ".join(tail[-TAIL_LINES:]),
                          f"log in with `{engine} login REGISTRY` (the tool never asks for a password)")
    for line in reversed(tail):
        found = _DIGEST.search(line)
        if found:
            return found.group(1)
    return None
