"""The answer mailbox (FR-HITL-05, M7c-3): how an answer from outside reaches a run.

A run that waits for a person (``--hitl ui``) and a suspended run that ``resume`` continues both read the same
place: an owner-only folder, ``<run id>.answers``, next to the run's journal.  ``motif-ai answer`` and the UI write
there; nothing else is needed, and no process is started by the writer, so a page or a second terminal can answer
without ever running application code.

One file per interrupt key (named by the key's hash, holding the key, the answer, the time and where it came from).
It is created with an atomic link, so the first answer wins and a second one is refused.  The reader deletes the file
once it has used the answer: the raw answer is on disk only while it waits.  An answer is at most 64 KiB of JSON.

The contract for going live in the middle of a replay (``replay:go_live:<op>``) is here too: a question the replay
engine can ask and any channel above can answer.  The engine does not ask it yet (spec ledger).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from typing import Any, Dict, Iterable, Optional, Tuple

MAX_ANSWER_BYTES = 64 * 1024
SOURCES = ("ui", "cli", "mcp")
ACTIONS = ("approve", "reject", "edit")


class AnswerError(Exception):
    """An answer that cannot be taken; ``status`` is the HTTP status the UI gives it."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _file(folder: str, key: str) -> str:
    return os.path.join(folder, hashlib.sha256(key.encode("utf-8")).hexdigest() + ".json")


def check_answer(payload: Any, answer: Any) -> None:
    """Refuse an answer that the run would only reject later.  A tool approval or an escalation takes
    ``approve``, ``reject``, ``edit`` (``{"action": ..., "value": ..., "reason": ...}``, or the short forms); an
    edit of tool arguments must be an object.  Any other interrupt takes any JSON."""
    try:
        size = len(json.dumps(answer).encode("utf-8"))
    except (TypeError, ValueError):
        raise AnswerError("the answer is not JSON") from None
    if size > MAX_ANSWER_BYTES:
        raise AnswerError(f"the answer is over {MAX_ANSWER_BYTES // 1024} KiB", 413)
    if isinstance(payload, dict) and payload.get("approval"):
        from motif_ai.core.exceptions import HumanRejectedError
        from motif_ai.core.interrupts import verdict
        try:
            action, value, _ = verdict(answer)
        except HumanRejectedError as exc:
            raise AnswerError(str(exc)) from None
        if action == "edit" and not isinstance(value, dict):
            raise AnswerError("an edit of tool arguments must be an object")


def post(folder: str, key: str, answer: Any, source: str = "cli") -> None:
    """Leave an answer for ``key``.  Refused when one is already waiting (the first wins)."""
    if source not in SOURCES:
        raise AnswerError(f"unknown source {source!r}")
    if not isinstance(key, str) or not key or len(key) > 500:
        raise AnswerError("an interrupt key is a non-empty text of at most 500 characters")
    body = json.dumps({"key": key, "answer": answer, "ts": time.time(), "source": source}).encode("utf-8")
    if len(body) > MAX_ANSWER_BYTES + 4096:
        raise AnswerError(f"the answer is over {MAX_ANSWER_BYTES // 1024} KiB", 413)
    os.makedirs(folder, mode=0o700, exist_ok=True)
    try:
        os.chmod(folder, 0o700)
    except OSError:
        pass
    final = _file(folder, key)
    tmp = f"{final}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(body)
        try:
            os.link(tmp, final)                              # atomic, and fails when an answer is there
        except FileExistsError:
            raise AnswerError(f"interrupt {key!r} already has an answer waiting", 409) from None
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def read(folder: str, key: str) -> Optional[Tuple[Any, str]]:
    """``(answer, source)`` waiting for ``key``, or None.  A file that cannot be read is not an answer."""
    try:
        with open(_file(folder, key), "rb") as handle:
            data = json.loads(handle.read(MAX_ANSWER_BYTES + 8192).decode("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("key") != key or "answer" not in data:
        return None
    return data["answer"], str(data.get("source", "cli"))


def waiting(folder: str, keys: Optional[Iterable[str]] = None) -> Dict[str, Tuple[Any, str]]:
    """Answers waiting in ``folder`` (those for ``keys``, when given), by key."""
    out: Dict[str, Tuple[Any, str]] = {}
    try:
        names = os.listdir(folder)
    except OSError:
        return out
    wanted = None if keys is None else set(keys)
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(folder, name), "rb") as handle:
                data = json.loads(handle.read(MAX_ANSWER_BYTES + 8192).decode("utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get("key"), str) and "answer" in data \
                and (wanted is None or data["key"] in wanted):
            out[data["key"]] = (data["answer"], str(data.get("source", "cli")))
    return out


def discard(folder: Optional[str], key: str) -> None:
    """Delete the answer for ``key`` (it has been used)."""
    if folder:
        try:
            os.unlink(_file(folder, key))
        except OSError:
            pass


def remove_all(folder: str) -> None:
    shutil.rmtree(folder, ignore_errors=True)


# -- going live in the middle of a replay (contract only) --------------------------------------
GO_LIVE_PREFIX = "replay:go_live:"


def go_live_key(op_id: str) -> str:
    return GO_LIVE_PREFIX + op_id


def go_live_payload(op_id: str, workflow: Optional[str], agent: Optional[str], turn: Optional[int],
                    recorded: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """What a replay asks before it runs an op live instead of answering it from the record."""
    return {"go_live": True, "op": op_id, "workflow": workflow, "agent": agent, "turn": turn,
            "recorded": recorded or {}, "answers": ["continue", "live"]}


def parse_go_live(answer: Any) -> Tuple[str, Dict[str, str]]:
    """``(decision, sets)`` from an answer: ``"continue"``, ``"live"``, or ``{"action": "live", "set": {...}}``
    (``set`` takes what ``replay --set`` takes: input, system_prompt, model, param.NAME).  Anything else is an
    error: an unclear answer never starts live calls."""
    if answer in ("continue", "live"):
        return answer, {}
    if isinstance(answer, dict) and answer.get("action") in ("continue", "live"):
        sets = answer.get("set") or {}
        if answer["action"] == "continue" and sets:
            raise AnswerError("a continue answer takes no set")
        if not isinstance(sets, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in sets.items()):
            raise AnswerError("set must map names to text")
        for name in sets:
            if name not in ("input", "system_prompt", "model") and not name.startswith("param."):
                raise AnswerError(f"cannot set {name!r}: use input, system_prompt, model or param.NAME")
        return answer["action"], dict(sets)
    raise AnswerError(f"not an answer to go_live: {answer!r} (continue or live)")


# -- what a run is waiting for, and answering it ------------------------------------------------
def pending(store: Any, run_id: str) -> Dict[str, Any]:
    """The interrupts ``run_id`` waits for, by key (payloads as the application raised them).  A run with no
    journal (finished and pruned, or never suspended) waits for nothing."""
    from motif_ai.runtime.runjournal import read_journal, unanswered
    try:
        return dict(unanswered(read_journal(store.journal_path(run_id))))
    except (OSError, ValueError):
        return {}


def answer(store: Any, run_id: str, key: str, value: Any, source: str) -> None:
    """Leave ``value`` as the answer to ``key`` of ``run_id`` after checking that the run waits on it and that the
    value fits.  Raises :class:`AnswerError` (409 when the run is not waiting on that key)."""
    waiting_on = pending(store, run_id)
    if key not in waiting_on:
        have = ", ".join(sorted(waiting_on)) or "nothing"
        raise AnswerError(f"run {run_id} is not waiting on {key!r} (it waits on: {have})", 409)
    check_answer(waiting_on[key], value)
    post(store.answers_path(run_id), key, value, source)
