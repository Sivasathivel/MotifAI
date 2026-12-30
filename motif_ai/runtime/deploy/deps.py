"""Dependencies of the image: a ``requirements.txt`` in which every requirement is pinned (``name==version``).

An unpinned requirement makes two builds of one commit differ, so it is refused (policy, exit 6) unless the operator passes
``--allow-unpinned``.  Lock files other than ``requirements.txt`` are not read yet (MOTIF-DEPLOY-SPEC §14, M10b)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from motif_ai.runtime.deploy.errors import DeployError

REQUIREMENTS = "requirements.txt"
_PIN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._,-]+\])?\s*===?\s*[A-Za-z0-9][A-Za-z0-9._+!-]*"
                  r"(\s*;\s*[^#]+)?(\s+--hash=sha256:[0-9a-f]{64})*\s*(\\)?$")
_HASH_ONLY = re.compile(r"^--hash=sha256:[0-9a-f]{64}\s*(\\)?$")


@dataclass
class Dependencies:
    present: bool = False
    pinned: bool = True
    problems: List[str] = field(default_factory=list)
    names: List[str] = field(default_factory=list)       # normalised project names pinned in the file

    def pins(self, name: str) -> bool:
        return _norm(name) in self.names


_NAME_VERSION = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*===?\s*([A-Za-z0-9][A-Za-z0-9._+!-]*)")
_HASH = re.compile(r"--hash=sha256:([0-9a-f]{64})")


def parse_pins(text: Optional[str]) -> List[tuple]:
    """``[(name, version, [sha256, ...])]`` of the pinned requirements of a file, in file order (hash lines are joined to
    their requirement); a line that is not a pin is left out (the plan has already said so)."""
    if not text:
        return []
    out: List[tuple] = []
    logical = ""
    for raw in text.splitlines():
        line = raw.split(" #")[0].rstrip()
        if line.startswith("#") or not line.strip():
            continue
        if line.endswith("\\"):
            logical += line[:-1] + " "
            continue
        logical += line
        found = _NAME_VERSION.match(logical.strip())
        if found:
            out.append((_norm(found.group(1)), found.group(2), _HASH.findall(logical)))
        logical = ""
    return out


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def read(text: Optional[str]) -> Dependencies:
    """Judge a requirements file's text (``None``: there is no file)."""
    if text is None:
        return Dependencies(present=False, pinned=False, problems=[f"there is no {REQUIREMENTS}"])
    deps = Dependencies(present=True)
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split(" #")[0].strip()
        if not line or line.startswith("#") or _HASH_ONLY.match(line):
            continue
        if _PIN.match(line):
            deps.names.append(_norm(re.split(r"[\[=\s;]", line, maxsplit=1)[0]))
            continue
        deps.pinned = False
        deps.problems.append(f"line {number}: {line[:60]!r} is not pinned with ==")
    return deps


#: lock files the tool turns into a hashed requirements file when there is no requirements.txt (the file wins when both exist)
#: ``(lock file, tool, arguments, prints the requirements to standard output)``; the first one found is used, in this order
_EXPORTERS = (
    ("uv.lock", "uv", ["uv", "export", "--frozen", "--no-dev", "--no-emit-project", "--format", "requirements-txt",
                       "--output-file", REQUIREMENTS], False),
    ("poetry.lock", "poetry", ["poetry", "export", "--format", "requirements.txt", "--output", REQUIREMENTS], False),
    ("pdm.lock", "pdm", ["pdm", "export", "--format", "requirements", "--prod"], True),
    ("Pipfile.lock", "pipenv", ["pipenv", "requirements", "--hash"], True),
)
#: environments of conda: a different kind of package, not exported (see :func:`conda_note`)
_CONDA = ("conda-lock.yml", "conda-lock.yaml", "environment.yml", "environment.yaml")


def export_lock(directory: str) -> Optional[str]:
    """Make ``requirements.txt`` from ``uv.lock`` or ``poetry.lock`` in the extracted commit.  Returns a sentence for the plan,
    or None when there is nothing to export.  The exporter runs as an argument list, in the private directory, with the
    small environment; a missing or failing exporter is an error, never a silent fallback to unpinned installs."""
    import os
    import shutil
    from motif_ai.runtime.deploy import engine
    if os.path.exists(os.path.join(directory, REQUIREMENTS)):
        return None
    found = [e for e in _EXPORTERS if os.path.isfile(os.path.join(directory, e[0]))]
    if not found:
        return None
    lock, tool, args, prints = found[0]
    if not shutil.which(tool):
        raise DeployError(2, f"the commit has {lock} but {tool} is not on PATH",
                          f"install {tool}, or commit a pinned {REQUIREMENTS} (pip freeze)")
    target = os.path.join(directory, REQUIREMENTS)
    code, tail = engine.run_tool(args, directory, stdout_to=target if prints else None)
    if code != 0 or not os.path.isfile(target):
        raise DeployError(1, f"{tool} could not export {lock} (exit {code}):\n  " + "\n  ".join(tail[-10:]))
    sentence = f"{REQUIREMENTS} was exported from {lock} with {tool}"
    if len(found) > 1:                                    # the order is fixed; what is not used is said, never hidden
        sentence += "; also found " + ", ".join(e[0] for e in found[1:]) + " (not used: commit a " + REQUIREMENTS + " to choose)"
    return sentence


def conda_note(directory: str) -> Optional[str]:
    """A sentence when the commit describes a conda environment (which this tool does not turn into pip requirements)."""
    import os
    names = [n for n in _CONDA if os.path.isfile(os.path.join(directory, n))]
    if not names:
        return None
    return (f"the commit has {', '.join(names)} (conda): a conda environment is not exported, because it installs conda "
            f"packages and not the wheels this image installs; commit a pinned {REQUIREMENTS} (pip freeze, or pip-compile)")


def require(deps: Dependencies, allow_unpinned: bool, note: Optional[str] = None) -> List[str]:
    """Warnings, or ``DeployError(6)`` when the dependencies are not pinned and the operator did not allow it.  ``note`` is
    a sentence about why (a conda environment): it is added to the hint, or to the warnings."""
    if deps.pinned and deps.present:
        return []
    if not allow_unpinned:
        shown = "; ".join(deps.problems[:3]) + ("; ..." if len(deps.problems) > 3 else "")
        raise DeployError(6, f"the dependencies are not pinned: {shown}",
                          note or f"pin every requirement in {REQUIREMENTS} (pip freeze > {REQUIREMENTS}), or pass --allow-unpinned")
    return ["the dependencies are not pinned: two builds of this commit can differ"] + ([note] if note else [])
