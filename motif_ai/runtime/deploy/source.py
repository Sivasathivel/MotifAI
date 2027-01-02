"""The code an image holds: a commit of the local repository, read with read-only git calls and extracted safely.

Nothing here touches the working tree.  ``git archive COMMIT`` is read as a stream; every name is checked against the
commit's own tree listing before a byte is written, and every file is written inside one new owner-only directory:

* a name that is absolute, holds ``..`` or is not valid UTF-8 is refused; so is a submodule, a hard link, a device or a
  link that points outside the archive;
* a file that looks like a secret (by name, or by a recognisable credential inside it) is refused **by path only**;
* the number of files and bytes is capped.

The git calls are those of :mod:`motif_ai.runtime.coderef` (no remote, no credential, no prompt, no pager, no hook)."""
from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

from motif_ai.runtime import coderef
from motif_ai.runtime.deploy.errors import DeployError
from motif_ai.runtime.redact import MIN_SECRET_LENGTH, SECRET_NAME_PATTERNS

MAX_FILES = 100_000
MAX_BYTES = 512 << 20
GIT_TIMEOUT_S = 120.0
SCAN_BYTES = 1 << 20                      # the most of a file read for credentials

#: file names that hold credentials; ``.env.example`` and friends are meant to be committed
_SECRET_NAMES = (".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
                 "credentials", "credentials.*", ".netrc", ".pypirc", "*.tfstate", "*.kdbx")
_NOT_SECRET = (".env.example", ".env.sample", ".env.template", ".env.dist", "*.pub")
_CREDENTIALS = (
    ("a private key", re.compile(rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED |PGP )?PRIVATE KEY")),
    ("an API key (sk-)", re.compile(rb"\bsk-[A-Za-z0-9_-]{20,}")),
    ("an AWS access key id", re.compile(rb"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("a GitHub token", re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{36,}")),
    ("a Slack token", re.compile(rb"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("a bearer token", re.compile(rb"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{24,}")),
)


def _git(root: str, *args: str, timeout: float = GIT_TIMEOUT_S, binary: bool = False):
    try:
        done = subprocess.run([*coderef._GIT, "-C", root, *args], capture_output=True, timeout=timeout,
                              env=coderef._env(), stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        raise DeployError(2, "git was not found", "install git: the tool reads the repository with it") from None
    except subprocess.TimeoutExpired:
        raise DeployError(1, f"git {args[0]} took more than {timeout:g} s") from None
    if done.returncode != 0:
        return None
    return done.stdout if binary else done.stdout.decode("utf-8", "replace").rstrip("\n")


def repo_root(directory: str) -> str:
    root = _git(directory, "rev-parse", "--show-toplevel")
    if not root:
        raise DeployError(2, f"{directory!r} is not inside a git repository", "run the tool from the repository, or pass --repo")
    return root


def resolve(root: str, ref: str) -> str:
    """The full commit a ref names (``ref^{commit}``), or an error naming the ref."""
    commit = _git(root, "rev-parse", "--verify", "-q", f"{ref}^{{commit}}")
    if not commit or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise DeployError(2, f"{ref!r} names no commit in {root}", "check the ref with `git rev-parse`")
    return commit


def commit_time(root: str, commit: str) -> str:
    """The commit's own time in UTC (``2026-12-29T15:00:00Z``): the same for every build of the commit."""
    from datetime import datetime, timezone
    raw = _git(root, "show", "-s", "--format=%cI", commit)
    try:
        # git writes strict ISO with a trailing "Z" for UTC commits; datetime.fromisoformat rejects "Z" before 3.11.
        return datetime.fromisoformat((raw or "").replace("Z", "+00:00")).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return ""


@dataclass
class Entry:
    path: str
    mode: str
    kind: str                                  # "blob", "commit" (a submodule)


def tree(root: str, commit: str) -> List[Entry]:
    """Every entry of the commit's tree, checked: valid UTF-8 names that stay inside the tree, no submodule."""
    raw = _git(root, "ls-tree", "-r", "-z", "--full-tree", commit, binary=True)
    if raw is None:
        raise DeployError(1, f"could not list the tree of {commit[:12]}")
    entries: List[Entry] = []
    for item in raw.split(b"\0"):
        if not item:
            continue
        head, _, name = item.partition(b"\t")
        mode, kind, _sha = head.decode("ascii", "replace").split(" ", 2)
        try:
            path = name.decode("utf-8")
        except UnicodeDecodeError:
            raise DeployError(6, "a file name in the commit is not valid UTF-8", "rename it before deploying") from None
        _check_member(path)
        if kind == "commit" or mode == "160000":
            raise DeployError(6, f"{path!r} is a git submodule", "submodules are not followed: vendor it, or install it as a dependency")
        entries.append(Entry(path, mode, kind))
        if len(entries) > MAX_FILES:
            raise DeployError(6, f"the commit has more than {MAX_FILES} files", "deploy a smaller repository or a subfolder repository")
    return entries


def _check_member(path: str) -> None:
    parts = path.split("/")
    if (not path or path.startswith("/") or "\\" in path or "\0" in path
            or any(p in ("", ".", "..") for p in parts)):
        raise DeployError(6, f"the name {path!r} would leave the build context", "rename or remove it")


def is_secret_name(path: str, allowed: Sequence[str] = ()) -> bool:
    if any(fnmatch.fnmatchcase(path, p) or fnmatch.fnmatchcase(os.path.basename(path), p) for p in allowed):
        return False
    base = os.path.basename(path).lower()
    if any(fnmatch.fnmatchcase(base, p) for p in _NOT_SECRET):
        return False
    return any(fnmatch.fnmatchcase(base, p) for p in _SECRET_NAMES)


def environment_secrets(extra_names: Iterable[str] = ()) -> List[bytes]:
    """Values of the environment that are secrets by the runtime's own rule (names like ``*KEY*``, ``*TOKEN*``), and of the
    names the operator listed: read only to make sure none of them is written anywhere."""
    names = set(extra_names)
    out = []
    for name, value in os.environ.items():
        if (name in names or any(fnmatch.fnmatchcase(name.upper(), p) for p in SECRET_NAME_PATTERNS)) \
                and len(value) >= max(MIN_SECRET_LENGTH, 12):
            out.append(value.encode("utf-8", "ignore"))
    return out


def scan_names(entries: Sequence[Entry], allowed: Sequence[str] = ()) -> None:
    for entry in entries:
        if is_secret_name(entry.path, allowed):
            raise DeployError(6, f"{entry.path!r} looks like a file of secrets (by its name)",
                              "remove it from the commit, or list it in [deploy] allow_files / --allow-file if it is safe")


def scan_content(path: str, data: bytes, secrets: Sequence[bytes]) -> Optional[str]:
    """What kind of credential a file holds, or ``None``; never the credential."""
    if b"\0" in data[:8192]:
        return None
    for label, pattern in _CREDENTIALS:
        if pattern.search(data):
            return label
    for value in secrets:
        if value in data:
            return "the value of a secret from the environment"
    return None


@dataclass
class Context:
    """The extracted commit: a directory, the files in it (sorted) and a hash of what they hold."""

    directory: str
    files: List[Tuple[str, int, str]] = field(default_factory=list)       # (path, size, sha256)
    total_bytes: int = 0
    context_hash: str = ""

    def names(self) -> List[str]:
        return [p for p, _, _ in self.files]

    def refresh(self) -> None:
        """Sort the files and hash the list (call again after a file is added)."""
        self.files.sort()
        h = hashlib.sha256()
        for path, size, digest in self.files:
            h.update(f"{path}\0{size}\0{digest}\n".encode("utf-8"))
        self.context_hash = h.hexdigest()

    def add(self, name: str) -> None:
        """Record a file the tool itself wrote into the directory (an exported requirements file)."""
        path = os.path.join(self.directory, name)
        with open(path, "rb") as handle:
            data = handle.read()
        self.files = [f for f in self.files if f[0] != name] + [(name, len(data), hashlib.sha256(data).hexdigest())]
        self.total_bytes = sum(f[1] for f in self.files)
        self.refresh()


def extract(root: str, commit: str, entries: Sequence[Entry], parent: Optional[str] = None,
            allowed: Sequence[str] = (), secrets: Sequence[bytes] = ()) -> Context:
    """``git archive COMMIT`` into a new owner-only directory (under ``parent``).  On any error the directory is removed."""
    dest = tempfile.mkdtemp(prefix="motif-deploy-", dir=parent)
    try:
        return _extract(root, commit, {e.path for e in entries}, dest, allowed, secrets)
    except BaseException:
        remove_tree(dest)
        raise


def _extract(root: str, commit: str, known: set, dest: str, allowed: Sequence[str],
             secrets: Sequence[bytes]) -> Context:
    base = os.path.realpath(dest)
    ctx = Context(directory=dest)
    proc = subprocess.Popen([*coderef._GIT, "-C", root, "archive", "--format=tar", commit], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=coderef._env())
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for member in tar:
                name = member.name.rstrip("/")
                if member.isdir():
                    continue
                if name not in known:
                    raise DeployError(6, f"the archive holds {name!r}, which the commit's tree does not list")
                _check_member(name)
                target = os.path.join(base, *name.split("/"))
                if not os.path.realpath(os.path.dirname(target)).startswith(base):
                    raise DeployError(6, f"the name {name!r} would leave the build context")
                os.makedirs(os.path.dirname(target), mode=0o700, exist_ok=True)
                if member.issym():
                    link = member.linkname
                    resolved = os.path.normpath(os.path.join(os.path.dirname(name), link))
                    if os.path.isabs(link) or resolved.startswith("..") or "\0" in link:
                        raise DeployError(6, f"the link {name!r} points outside the repository")
                    os.symlink(link, target)
                    continue
                if not member.isreg():
                    raise DeployError(6, f"{name!r} is not a plain file (hard link, device or other)")
                ctx.total_bytes += member.size
                if ctx.total_bytes > MAX_BYTES:
                    raise DeployError(6, f"the commit holds more than {MAX_BYTES >> 20} MiB", "deploy a smaller repository")
                digest = hashlib.sha256()
                head = bytearray()
                fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "wb") as out:
                    source = tar.extractfile(member)
                    while True:
                        chunk = source.read(1 << 20)
                        if not chunk:
                            break
                        digest.update(chunk)
                        out.write(chunk)
                        if len(head) < SCAN_BYTES:
                            head += chunk[:SCAN_BYTES - len(head)]
                os.chmod(target, 0o755 if member.mode & stat.S_IXUSR else 0o644)
                os.utime(target, (0, 0))
                if not any(fnmatch.fnmatchcase(name, p) or fnmatch.fnmatchcase(os.path.basename(name), p) for p in allowed):
                    found = scan_content(name, bytes(head), secrets)
                    if found:
                        raise DeployError(6, f"{name!r} holds {found}",
                                          "remove it from the commit, or list the file in [deploy] allow_files / --allow-file if it is safe")
                ctx.files.append((name, member.size, digest.hexdigest()))
        proc.stdout.close()
        if proc.wait(timeout=GIT_TIMEOUT_S) != 0:
            raise DeployError(1, f"git archive failed for {commit[:12]}")
    except tarfile.TarError as exc:
        raise DeployError(1, f"the archive could not be read: {exc}") from None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    ctx.refresh()
    return ctx


def remove_tree(path: str) -> None:
    """Remove a directory this tool made (no following of links)."""
    for folder, dirs, files in os.walk(path, topdown=False):
        for name in files:
            try:
                os.unlink(os.path.join(folder, name))
            except OSError:
                pass
        for name in dirs:
            full = os.path.join(folder, name)
            try:
                (os.unlink if os.path.islink(full) else os.rmdir)(full)
            except OSError:
                pass
    try:
        os.rmdir(path)
    except OSError:
        pass
