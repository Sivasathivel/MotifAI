"""Code reference of a run (M7d): which code a run executed, as git names it.

Git owns the history of the code; the runtime records a *reference*: the commit, the branch and tags, whether
the working tree had uncommitted changes, and a hash of those changes.  Nothing is copied unless the operator
asks for the diff of a dirty tree (``runtime.code_snapshot = diff``).

Safety and cost, because this runs at every launch:

* read-only ``git`` calls (``rev-parse``, ``symbolic-ref``, ``tag --points-at``, ``diff``, ``ls-files``);
  no remote, no credentials, no prompt, no pager, no hooks; external diff drivers, text conversion and
  ``core.fsmonitor`` (which can run programs named by a repository's config) are switched off;
* one overall budget (``BUDGET_S``) for all of them; when git is missing, the directory is not in a repository,
  git refuses it or the budget runs out, the reference is ``{"source": "none"}`` and the run goes on;
* ``runtime.code_ignore`` names paths (git globs from the repository root, ``**`` allowed) that an application
  writes into its own repository (logs, caches, outputs): they count for neither "dirty" nor the change hash.
  Git does the matching (``:(top,exclude,glob)`` pathspecs); a pattern that is absolute, climbs (``..``), begins
  with ``:`` (git's own pathspec syntax) or holds a control character is refused, and the patterns used are
  recorded in the reference (``"ignore"``), so that two runs are compared with the same rules;
* the change hash reads at most ``HASH_CAP`` bytes (diff and untracked files together); beyond it the hash is
  ``None`` and comparisons fall back to the entry-script hash.

A reference is a plain dict so that it is stored as JSON and read by anyone:
``{"source": "git", "commit", "branch", "tags", "dirty", "diff_hash", "root"}`` (+ ``"snapshot"``)."""
from __future__ import annotations

import hashlib
import os
import subprocess
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

BUDGET_S = 5.0                      # all git calls of one launch together
HASH_CAP = 64 << 20                 # bytes read to hash uncommitted changes
SNAPSHOT_CAP = 1 << 20              # bytes of diff kept when runtime.code_snapshot is diff
MAX_IGNORE = 100                    # patterns of runtime.code_ignore
MAX_IGNORE_LEN = 200
NONE: Dict[str, Any] = {"source": "none"}

_GIT = ("git", "-c", "core.fsmonitor=false", "-c", "core.quotepath=off", "-c", "protocol.ext.allow=never")


def _env() -> Dict[str, str]:
    env = dict(os.environ)
    env.update(GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0", GIT_PAGER="cat", GIT_EDITOR="true",
               GIT_ASKPASS="true", LC_ALL="C")
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_EXTERNAL_DIFF", "GIT_SSH_COMMAND"):
        env.pop(name, None)
    return env


class _Git:
    """A few read-only calls in one directory sharing a time budget."""

    def __init__(self, directory: str, budget: float):
        self.directory = directory
        self.deadline = time.monotonic() + budget
        self.env = _env()

    def left(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("git budget used up")
        return remaining

    def text(self, *args: str) -> Optional[str]:
        """Standard output of ``git -C dir ARGS`` without its final newline; None on a non-zero exit."""
        done = subprocess.run([*_GIT, "-C", self.directory, *args], capture_output=True,
                              timeout=self.left(), env=self.env, stdin=subprocess.DEVNULL)
        if done.returncode != 0:
            return None
        return done.stdout.decode("utf-8", "replace").rstrip("\n")

    def stream(self, args: Iterable[str], digest: Any, keep: int = 0) -> Tuple[bool, bytes, bool]:
        """Feed standard output of a call to ``digest`` up to ``HASH_CAP`` bytes.  Returns
        (complete, first ``keep`` bytes, whether more than ``keep`` bytes came)."""
        proc = subprocess.Popen([*_GIT, "-C", self.directory, *args], stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=self.env)
        total, head, complete = 0, b"", True
        try:
            while True:
                self.left()
                chunk = proc.stdout.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > HASH_CAP:
                    complete = False
                    break
                digest.update(chunk)
                if len(head) < keep + 1:
                    head += chunk[:keep + 1 - len(head)]
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.stdout.close()
            proc.wait()
        if complete and proc.returncode != 0:
            raise OSError(f"git {' '.join(args)} failed")
        return complete, head[:keep], len(head) > keep


def check_ignore(patterns: Iterable[str]) -> Tuple[str, ...]:
    """The patterns of ``runtime.code_ignore``, checked.  Raises ``ValueError`` naming the first bad one."""
    out: List[str] = []
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError("a code_ignore pattern is a non-empty string")
        if len(pattern) > MAX_IGNORE_LEN or any(ord(ch) < 32 or ord(ch) == 127 for ch in pattern):
            raise ValueError(f"code_ignore pattern {pattern[:40]!r}: too long or holds a control character")
        if pattern.startswith(("/", ":", "!", "\\")) or pattern.startswith("~") \
                or any(part == ".." for part in pattern.replace("\\", "/").split("/")):
            raise ValueError(f"code_ignore pattern {pattern!r}: write it from the repository root, without "
                             "'/', '~', '!', ':' or '..' at the start or '..' inside")
        out.append(pattern)
    if len(out) > MAX_IGNORE:
        raise ValueError(f"code_ignore takes at most {MAX_IGNORE} patterns")
    return tuple(dict.fromkeys(out))


def _pathspec(ignore: Tuple[str, ...]) -> List[str]:
    """``["--", ":(top)", ":(top,exclude,glob)PATTERN", ...]``: everything in the repository but these (git does
    the matching); empty without patterns, so that git's own behaviour is unchanged."""
    if not ignore:
        return []
    return ["--", ":(top)", *(f":(top,exclude,glob){p}" for p in ignore)]


def collect(directory: str, snapshot: bool = False, ignore: Iterable[str] = ()) -> Tuple[Dict[str, Any], Optional[str]]:
    """``(reference, diff text)`` of the repository holding ``directory``.  The diff text is None unless
    ``snapshot`` was asked, the tree is dirty and the diff fits ``SNAPSHOT_CAP`` (the reference then says
    ``snapshot: "diff"``, or ``"too_large"`` / ``"none"`` when it was asked and cannot be kept).  ``ignore``:
    paths that do not count as changes (see :func:`check_ignore`; a bad pattern makes the reference ``none``)."""
    try:
        return _collect(directory, snapshot, check_ignore(ignore))
    except (OSError, subprocess.SubprocessError, TimeoutError, ValueError):
        return dict(NONE), None


def _collect(directory: str, snapshot: bool, ignore: Tuple[str, ...] = ()) -> Tuple[Dict[str, Any], Optional[str]]:
    git = _Git(directory, BUDGET_S)
    spec = _pathspec(ignore)
    top = git.text("rev-parse", "--show-toplevel")
    if not top:
        return dict(NONE), None
    commit = git.text("rev-parse", "--verify", "-q", "HEAD")      # None in a repository without commits
    branch = git.text("symbolic-ref", "-q", "--short", "HEAD") or None
    tags = sorted(t for t in (git.text("tag", "--points-at", "HEAD") or "").split("\n") if t) if commit else []
    status = git.text("status", "--porcelain", "--untracked-files=normal", *spec)
    dirty = bool(status)
    diff_hash: Optional[str] = None
    diff_text: Optional[str] = None
    note: Optional[str] = None
    if dirty:
        digest = hashlib.sha256()
        keep = SNAPSHOT_CAP if snapshot else 0
        complete = True
        head, more = b"", False
        if commit:
            complete, head, more = git.stream(("diff", "--no-ext-diff", "--no-textconv", "--binary", "HEAD", *spec),
                                              digest, keep)
        if complete:
            complete = _hash_untracked(git, top, digest, spec)
        diff_hash = digest.hexdigest() if complete else None
        if snapshot:
            if more or not complete:
                note = "too_large"
            elif head:
                diff_text, note = head.decode("utf-8", "replace"), "diff"
            else:
                note = "none"                                    # only untracked files: nothing to keep
    ref: Dict[str, Any] = {"source": "git", "commit": commit, "branch": branch, "tags": tags,
                           "dirty": dirty, "diff_hash": diff_hash, "root": top}
    if note:
        ref["snapshot"] = note
    if ignore:
        ref["ignore"] = list(ignore)
    return ref, diff_text


def _hash_untracked(git: _Git, top: str, digest: Any, spec: Sequence[str] = ()) -> bool:
    """Add the names and contents of untracked (not ignored) files; False when over the cap."""
    names = git.text("ls-files", "-o", "--exclude-standard", "-z", "--full-name", *spec)
    budget = HASH_CAP
    for name in sorted(n for n in (names or "").split("\0") if n):
        path = os.path.join(top, name)
        digest.update(b"\0untracked\0" + name.encode("utf-8", "replace") + b"\0")
        try:
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            with open(path, "rb") as handle:
                while True:
                    git.left()
                    chunk = handle.read(65536)
                    if not chunk:
                        break
                    budget -= len(chunk)
                    if budget < 0:
                        return False
                    digest.update(chunk)
        except OSError:
            continue
    return True


# -- reading -------------------------------------------------------------------------------------
def short(ref: Optional[Dict[str, Any]]) -> str:
    """``3f2a9c1``, ``3f2a9c1*`` when the tree had uncommitted changes, ``-`` when nothing is known."""
    if not ref or ref.get("source") != "git":
        return "-"
    return ((ref.get("commit") or "no-commit")[:7]) + ("*" if ref.get("dirty") else "")


def label(ref: Optional[Dict[str, Any]]) -> str:
    """For people: ``v1.2 (3f2a9c1)``, ``main@3f2a9c1, uncommitted changes``, ``not under git``."""
    if not ref or ref.get("source") != "git":
        return "not under git"
    name = ", ".join(ref.get("tags") or []) or (f"{ref['branch']}@" if ref.get("branch") else "")
    sha = (ref.get("commit") or "no commit")[:7]
    base = f"{name} ({sha})" if ref.get("tags") else f"{name}{sha}"
    return base + (", uncommitted changes" if ref.get("dirty") else "")


def parse(text: Optional[str]) -> Optional[Dict[str, Any]]:
    import json
    try:
        value = json.loads(text) if text else None
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def compare(recorded: Optional[Dict[str, Any]], current: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """``("same" | "differs" | "unknown", sentence)``: whether the code of a run is the code now.  Unknown
    when either side is not under git or has an uncomparable change set, so the caller uses the
    entry-script hash."""
    def usable(ref):
        return bool(ref) and ref.get("source") == "git" and ref.get("commit") and (
            not ref.get("dirty") or ref.get("diff_hash"))
    if not usable(recorded) or not usable(current):
        return "unknown", ""
    if (recorded["commit"] == current["commit"] and bool(recorded.get("dirty")) == bool(current.get("dirty"))
            and recorded.get("diff_hash") == current.get("diff_hash")):
        return "same", ""
    return "differs", f"the code changed since the run: recorded at {label(recorded)}, now {label(current)}"


def matches(ref: Optional[Dict[str, Any]], wanted: str) -> bool:
    """``--commit`` filter: a commit prefix, a branch or a tag."""
    if not ref or ref.get("source") != "git" or not wanted:
        return False
    commit = ref.get("commit") or ""
    return (len(wanted) >= 4 and commit.startswith(wanted.lower())) or wanted == ref.get("branch") \
        or wanted in (ref.get("tags") or [])


def version_key(row: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Group key of a run: its commit and change hash; the entry-script hash when not under git."""
    ref = parse(row.get("code_ref"))
    if ref and ref.get("source") == "git" and ref.get("commit"):
        return f"{ref['commit']}:{ref.get('diff_hash') or ('dirty' if ref.get('dirty') else '')}", ref
    return f"script:{row.get('code_hash') or 'unknown'}", dict(NONE)


def versions(rows: List[Dict[str, Any]], cost_of=None) -> List[Dict[str, Any]]:
    """Runs grouped by code version, newest first.  ``cost_of(run_id)`` may give a run's cost (or None)."""
    groups: Dict[str, Dict[str, Any]] = {}
    for row in sorted(rows, key=lambda r: r["started"]):
        key, ref = version_key(row)
        g = groups.setdefault(key, {
            "version": label(ref) if ref.get("source") == "git" else f"script {(row.get('code_hash') or 'unknown')[:8]}",
            "commit": ref.get("commit"), "branch": ref.get("branch"), "tags": ref.get("tags") or [],
            "dirty": bool(ref.get("dirty")), "diff_hash": ref.get("diff_hash"), "source": ref.get("source"),
            "runs": 0, "replays": 0, "failed": 0, "evals": 0, "evals_passed": 0, "cost_usd": None,
            "first": row["started"], "last": row["started"], "applications": [], "run_ids": []})
        if (row.get("kind") or "run") == "eval":
            g["evals"] += 1
            g["evals_passed"] += 1 if row["status"] == "finished" else 0
        else:
            if row.get("parent_run_id"):
                g["replays"] += 1
            else:
                g["runs"] += 1
            g["failed"] += 1 if row["status"] in ("failed", "crashed") else 0
            if cost_of is not None:
                cost = cost_of(row["run_id"])
                if cost is not None:
                    g["cost_usd"] = (g["cost_usd"] or 0.0) + cost
        g["last"] = max(g["last"], row["started"])
        if row["application_id"] not in g["applications"]:
            g["applications"].append(row["application_id"])
        g["run_ids"].append(row["run_id"])
    return sorted(groups.values(), key=lambda g: g["last"], reverse=True)


def history(rows_by_id: Dict[str, Dict[str, Any]], row: Dict[str, Any], limit: int = 50) -> List[Dict[str, Any]]:
    """The run and the runs it replays or resumes, oldest source last (links, never copies), each with its
    code reference; ``changed`` is True where the code differs from that of the run it came from."""
    out: List[Dict[str, Any]] = []
    seen = set()
    while row and row["run_id"] not in seen and len(out) < limit:
        seen.add(row["run_id"])
        ref = parse(row.get("code_ref"))
        out.append({"run_id": row["run_id"], "kind": row.get("kind") or "run", "status": row["status"],
                    "started": row["started"], "code": label(ref), "commit": (ref or {}).get("commit"),
                    "parent_run_id": row.get("parent_run_id"), "_ref": ref, "_hash": row.get("code_hash")})
        row = rows_by_id.get(row.get("parent_run_id") or "")
    for newer, older in zip(out, out[1:]):
        newer["changed"] = (compare(older["_ref"], newer["_ref"])[0] == "differs"
                            or (compare(older["_ref"], newer["_ref"])[0] == "unknown"
                                and bool(older["_hash"] and newer["_hash"] and older["_hash"] != newer["_hash"])))
    if out:
        out[-1]["changed"] = False
    for item in out:
        item.pop("_ref"), item.pop("_hash")
    return out


def descendants(rows: Iterable[Dict[str, Any]], run_id: str, limit: int = 200, depth: int = 8) -> List[Dict[str, Any]]:
    """The runs made from ``run_id`` (its replays and resumes), and theirs in turn, oldest first: each with its
    ``depth`` (1 for a direct one), kind, status, start and code reference, and ``changed`` where its code differs
    from that of the run it came from.  At most ``limit`` runs and ``depth`` generations (a cycle ends)."""
    children: Dict[str, List[Dict[str, Any]]] = {}
    by_id: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        by_id[row["run_id"]] = row
        if row.get("parent_run_id"):
            children.setdefault(row["parent_run_id"], []).append(row)
    out: List[Dict[str, Any]] = []
    seen = {run_id}
    frontier = [(run_id, 0)]
    while frontier and len(out) < limit:
        parent, level = frontier.pop(0)
        if level >= depth:
            continue
        for row in sorted(children.get(parent, []), key=lambda r: (r.get("started") or 0.0, r["run_id"])):
            if row["run_id"] in seen or len(out) >= limit:
                continue
            seen.add(row["run_id"])
            ref, before = parse(row.get("code_ref")), parse(by_id[parent].get("code_ref"))
            verdict = compare(before, ref)[0]
            changed = verdict == "differs" or (verdict == "unknown" and bool(
                by_id[parent].get("code_hash") and row.get("code_hash")
                and by_id[parent]["code_hash"] != row["code_hash"]))
            out.append({"run_id": row["run_id"], "parent_run_id": parent, "depth": level + 1,
                        "kind": row.get("kind") or "run", "status": row["status"], "started": row["started"],
                        "code": label(ref), "changed": changed})
            frontier.append((row["run_id"], level + 1))
    return out
