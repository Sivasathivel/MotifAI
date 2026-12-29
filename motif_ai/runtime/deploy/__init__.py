"""``motif-ai deploy``: the code of a tested run, as an image and the files to start it (MOTIF-DEPLOY-SPEC-001).

Use :mod:`motif_ai.runtime.deploy.service` (``Request``, ``plan``, ``build``); this package imports nothing heavy, so the
command line starts as fast as before."""
from motif_ai.runtime.deploy.errors import DeployError

__all__ = ["DeployError"]
