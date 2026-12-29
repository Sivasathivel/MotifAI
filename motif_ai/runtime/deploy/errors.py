"""What the deploy tool says when it stops.  Exit codes: ``2`` usage or configuration, ``6`` policy (a refusal the
operator can lift: no pins, a secret in the files), ``7`` the run does not match the ref (new, MOTIF-DEPLOY-SPEC §4),
``1`` a build or other failure, ``130`` interrupted."""
from __future__ import annotations

from typing import Optional


class DeployError(Exception):
    def __init__(self, code: int, message: str, advice: Optional[str] = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.advice = advice

    def __str__(self) -> str:
        return self.message + (f" ({self.advice})" if self.advice else "")
