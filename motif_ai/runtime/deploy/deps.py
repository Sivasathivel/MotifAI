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


def require(deps: Dependencies, allow_unpinned: bool) -> List[str]:
    """Warnings, or ``DeployError(6)`` when the dependencies are not pinned and the operator did not allow it."""
    if deps.pinned and deps.present:
        return []
    if not allow_unpinned:
        shown = "; ".join(deps.problems[:3]) + ("; ..." if len(deps.problems) > 3 else "")
        raise DeployError(6, f"the dependencies are not pinned: {shown}",
                          f"pin every requirement in {REQUIREMENTS} (pip freeze > {REQUIREMENTS}), or pass --allow-unpinned")
    return ["the dependencies are not pinned: two builds of this commit can differ"]
