"""The contract between a run and a ref (MOTIF-DEPLOY-SPEC §4): a deployment ships code that was tested.

The run must be finished and must have run the commit the ref names.  A run of uncommitted changes is promoted only with
``allow_dirty_run`` and only if the repository's tree, plus its changes, is still what the run saw; the image holds the
*commit*, so the changes are not in it, and the image says so in a label."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from motif_ai.runtime import coderef
from motif_ai.runtime.deploy.errors import DeployError

_FINISHED = ("completed",)


@dataclass
class Promotion:
    run_id: str
    commit: str
    dirty: bool
    sdk: Optional[str]
    warnings: List[str]


def check(row: Dict[str, Any], commit: str, root: str, installed_sdk: str, allow_dirty_run: bool = False) -> Promotion:
    """Raise ``DeployError(7, ...)`` unless the run ``row`` ran the commit.  Returns what the plan records."""
    run_id = row["run_id"]
    status = row.get("status")
    if status not in _FINISHED:
        raise DeployError(7, f"run {run_id[:12]} is {status}, not completed", "promote a run that finished well")
    ref = coderef.parse(row.get("code_ref"))
    if not ref or ref.get("source") != "git" or not ref.get("commit"):
        raise DeployError(7, f"run {run_id[:12]} did not record a git commit",
                          "run it again from the repository (the runtime records the commit when the code is under git)")
    if ref["commit"] != commit:
        raise DeployError(7, f"run {run_id[:12]} ran {ref['commit'][:12]}, the ref is {commit[:12]}",
                          "deploy the commit the run ran, or run the tests again on the ref")
    warnings: List[str] = []
    dirty = bool(ref.get("dirty"))
    if dirty:
        if not allow_dirty_run:
            raise DeployError(7, f"run {run_id[:12]} ran uncommitted changes on {commit[:12]}",
                              "commit them and run again, or pass --allow-dirty-run (the image holds the commit only)")
        current, _ = coderef.collect(root, ignore=ref.get("ignore") or ())     # as the run was recorded
        if current.get("commit") != commit or not ref.get("diff_hash") or current.get("diff_hash") != ref.get("diff_hash"):
            raise DeployError(7, f"the changes the run saw on {commit[:12]} are not the changes in the working tree now",
                              "commit them, so that the run and the image are the same code")
        warnings.append("the run had uncommitted changes that the image does not contain")
    try:
        config = json.loads(row.get("config_json") or "{}")
    except ValueError:
        config = {}
    marker = config.get("replay_code") if isinstance(config, dict) else None
    sdk = marker.get("motif_ai") if isinstance(marker, dict) else None
    if sdk is None:
        warnings.append("the run did not record the SDK version; the image installs the version installed here")
    elif sdk != installed_sdk:
        raise DeployError(7, f"run {run_id[:12]} ran motif-ai {sdk}, this is {installed_sdk}",
                          f"install motif-ai=={sdk} to deploy it, or run the tests again with {installed_sdk}")
    return Promotion(run_id, commit, dirty, sdk, warnings)
