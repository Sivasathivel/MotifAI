"""Where the SDK keeps durable memory.

The location is chosen by the SDK, not by the application: a ``memory`` folder under the user's
data directory, one database file per workflow name.  (AgentOS decides this for deployments that
use it.)  ``MOTIF_AI_DATA_DIR`` moves the whole folder; it is meant for containers, tests and
operators, not for applications.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys

from motif_ai.core.exceptions import MemoryStoreError


def data_dir() -> str:
    override = os.environ.get("MOTIF_AI_DATA_DIR")
    if override:
        return override
    home = os.path.expanduser("~")
    if sys.platform == "darwin":
        base = os.path.join(home, "Library", "Application Support")
    elif sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share")
    return os.path.join(base, "motif-ai")


def _file_name(name: str, suffix: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")[:60] or "unnamed"
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:10]
    return f"{readable}-{digest}{suffix}"


def episode_journal_path(episode_name: str) -> str:
    """The journal file of an episode, creating its folder (owner only) if needed."""
    folder = os.path.join(data_dir(), "episodes")
    try:
        os.makedirs(folder, mode=0o700, exist_ok=True)
    except OSError as exc:
        raise MemoryStoreError(f"Could not create the episode folder {folder!r}: {exc}") from exc
    return os.path.join(folder, _file_name(episode_name, ".journal"))


def workflow_db_path(workflow_name: str, instance=None) -> str:
    """The database file of a workflow, creating its folder (owner only) if needed.

    ``instance`` (a workflow that does not share the file of its name, ``reuse=False``) makes it
    ``<name>~<instance>``: a file of its own, apart from the shared one and from other instances.

    The name is part of the file name, with a short hash so that two names that differ only in
    characters a file name cannot hold stay apart.
    """
    folder = os.path.join(data_dir(), "memory")
    try:
        os.makedirs(folder, mode=0o700, exist_ok=True)
    except OSError as exc:
        raise MemoryStoreError(f"Could not create the memory folder {folder!r}: {exc}") from exc
    if instance is not None:
        workflow_name = f"{workflow_name}~{instance}"
    readable = re.sub(r"[^A-Za-z0-9._-]+", "_", workflow_name).strip("._")[:60] or "workflow"
    digest = hashlib.sha256(workflow_name.encode("utf-8")).hexdigest()[:10]
    return os.path.join(folder, f"{readable}-{digest}.db")


_BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def check_branch_id(branch_id: str) -> str:
    """A branch id is 1 to 64 letters, digits, ``.``, ``_`` or ``-`` (it is part of a file name)."""
    if not isinstance(branch_id, str) or not _BRANCH.fullmatch(branch_id):
        raise ValueError("branch_id must be 1 to 64 characters of letters, digits, '.', '_' "
                         "or '-', starting with a letter or digit")
    return branch_id


def fork_db_path(db_path: str, branch_id: str) -> str:
    """The file of a fork of the store at ``db_path``: next to it, ``<name>~fork~<branch>.db``."""
    check_branch_id(branch_id)
    stem, ext = os.path.splitext(db_path)
    return f"{stem}~fork~{branch_id}{ext or '.db'}"
