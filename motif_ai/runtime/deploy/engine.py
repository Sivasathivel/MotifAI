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


def _run(args: List[str], cwd: Optional[str], timeout: float, env: Optional[Dict[str, str]] = None) -> Tuple[int, List[str]]:
    redactor = DefaultRedactor()
    tail: Deque[str] = deque(maxlen=TAIL_LINES)
    try:
        proc = subprocess.Popen(args, cwd=cwd, env=env if env is not None else clean_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
    except OSError as exc:
        raise DeployError(1, f"could not start {args[0]}: {exc.strerror or exc}") from None

    def pump() -> None:
        for line in proc.stdout:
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


def run_tool(args: List[str], cwd: str, timeout: float = 120.0) -> Tuple[int, List[str]]:
    """Run a helper (a lock-file exporter) as an argument list in ``cwd`` with the small environment; ``(exit code, last lines)``."""
    return _run(args, cwd, timeout)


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
