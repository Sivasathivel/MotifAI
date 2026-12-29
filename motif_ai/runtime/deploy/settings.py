"""Choices that belong to the operator and have no default: the base image and the registry (MOTIF-DEPLOY-SPEC §6).

Order: the command line, then ``[deploy]`` in the configuration, then (in a terminal) one question that offers to save the
answer to ``motif-ai.toml``, and in CI (no terminal) a refusal that names the key.  Nothing is saved without a yes."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from typing import Callable, Optional

from motif_ai.runtime.deploy.errors import DeployError


def _input(prompt: str) -> str:
    return input(prompt)


def _tty() -> bool:
    try:
        return sys.stdin.isatty() and sys.stderr.isatty()
    except (AttributeError, ValueError):
        return False


def _say(text: str) -> None:
    print(text, file=sys.stderr)


@dataclass
class Io:
    """What the tool needs of a terminal, injectable so that tests never wait on one."""

    ask: Callable[[str], str] = _input
    interactive: Callable[[], bool] = _tty
    say: Callable[[str], None] = _say


def resolve(key: str, cli: Optional[str], configured: Optional[str], check: Callable[[str], str], question: str,
            repo_root: str, io: Io) -> str:
    """The value of ``[deploy] key``: ``check`` (a validator) returns it or raises."""
    if cli:
        return check(cli)
    if configured:
        return check(configured)
    flag = "--" + key.replace("_", "-")
    if not io.interactive():
        raise DeployError(2, f"no {key.replace('_', ' ')} is set",
                          f"pass {flag}, or set [deploy] {key} in motif-ai.toml (or MOTIF_AI_DEPLOY_{key.upper()})")
    try:
        answer = io.ask(f"{question} ").strip()
    except (EOFError, KeyboardInterrupt):
        raise DeployError(2, f"no {key.replace('_', ' ')} was given", f"pass {flag}") from None
    value = check(answer)
    try:
        save = io.ask(f"save it as [deploy] {key} in motif-ai.toml? [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        save = False
    if save:
        io.say(save_key(repo_root, key, value))
    return value


def save_key(repo_root: str, key: str, value: str) -> str:
    """Write ``key = "value"`` under ``[deploy]`` of ``<repo>/motif-ai.toml``; a file that has the section already is left
    alone (the tool does not edit what a person wrote)."""
    path = os.path.join(repo_root, "motif-ai.toml")
    text = ""
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    if re.search(r"^\s*\[deploy\]", text, re.MULTILINE):
        return f"motif-ai.toml has a [deploy] section already: add  {key} = {json.dumps(value)}  to it yourself"
    new = text + ("\n" if text and not text.endswith("\n") else "") + f"\n[deploy]\n{key} = {json.dumps(value)}\n"
    fd, tmp = tempfile.mkstemp(prefix=".motif-ai.toml.", dir=repo_root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(new)
        if os.path.exists(path):
            os.chmod(tmp, os.stat(path).st_mode & 0o777)
        else:
            os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return f"saved [deploy] {key} in {path}"
