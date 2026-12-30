"""Signing and verifying an image, with the operator's tool (MOTIF-DEPLOY-SPEC §17).

The tool holds no key.  By default it writes the standard Sigstore commands (``cosign sign``, ``cosign attest`` of the SBOM)
into ``SIGNING.md`` for the pushed digest.  With ``--sign`` it runs them, as argument lists, only after a push.  An organisation
that signs another way sets ``[deploy] sign_command`` (one argument list, ``{image}`` and ``{sbom}`` replaced) and, if the signer
needs variables, ``sign_env`` (names only, passed through, never read).  Nothing here goes through a shell."""
from __future__ import annotations

import os
import re
from typing import List, Optional, Sequence, Tuple

from motif_ai.runtime.deploy import engine
from motif_ai.runtime.deploy.errors import DeployError
from motif_ai.runtime.deploy.names import check_env_name
from motif_ai.runtime.deploy.targets import Plan

DEFAULT_SIGN: List[List[str]] = [
    ["cosign", "sign", "--yes", "{image}"],
    ["cosign", "attest", "--yes", "--type", "cyclonedx", "--predicate", "{sbom}", "{image}"],
]
_PROGRAM = re.compile(r"[A-Za-z0-9_./+-]{1,200}")


def check_command(argv: Sequence[str], what: str) -> List[str]:
    """An argument list the operator configured: plain strings, a program name first."""
    if (not argv or len(argv) > 40 or not all(isinstance(a, str) and 0 < len(a) <= 300 and "\0" not in a and "\n" not in a for a in argv)
            or not _PROGRAM.fullmatch(argv[0])):
        raise DeployError(2, f"[deploy] {what} is not an argument list", 'e.g. ["cosign", "sign", "--yes", "{image}"]')
    return list(argv)


def commands(configured: Sequence[str]) -> List[List[str]]:
    return [check_command(configured, "sign_command")] if configured else [list(c) for c in DEFAULT_SIGN]


def fill(argv: Sequence[str], image: str, sbom: str) -> List[str]:
    return [a.replace("{image}", image).replace("{sbom}", sbom) for a in argv]


def sign(plan: Plan, folder: str, configured: Sequence[str], env_names: Sequence[str]) -> Tuple[bool, Optional[str], str]:
    """Run the signer for one pushed image.  ``(signed, reference, message)``; never raises for a failed signer."""
    if not plan.image_digest:
        return False, None, "the registry did not report a digest, so there is nothing to sign"
    names = [check_env_name(n) for n in env_names]
    sbom = os.path.join(folder, "sbom.cdx.json")
    last: List[str] = []
    for argv in commands(configured):
        if not _which(argv[0]):
            return False, None, f"{argv[0]} is not on PATH: sign by hand, the commands are in SIGNING.md"
        code, last = engine.run_signer(fill(argv, plan.image_ref, sbom), names, folder)
        if code != 0:
            return False, None, f"{argv[0]} failed (exit {code}): " + " | ".join(last[-3:])
    return True, plan.image_ref, "signed"


def _which(program: str) -> bool:
    import shutil
    return shutil.which(program) is not None


def notes(plans: List[Plan], folders: List[str], configured: Sequence[str]) -> str:
    """``SIGNING.md``: the commands for the pushed digests, and how to check them."""
    lines = ["# Signing and checking the images", "",
             "The tool holds no key and signs nothing unless you pass `--sign`. These are the standard Sigstore commands for the images "
             "this build pushed; an organisation that signs another way sets `[deploy] sign_command` (see below).", ""]
    for plan, folder in zip(plans, folders):
        if not plan.image_digest:
            continue
        sbom = (folder + "/" if folder else "") + "sbom.cdx.json"
        lines += [f"## {plan.name}", "", "```", *(" ".join(fill(a, plan.image_ref, sbom)) for a in DEFAULT_SIGN), "```", ""]
    lines += ["## Checking", "", "```",
              "cosign verify --certificate-identity <IDENTITY> --certificate-oidc-issuer <ISSUER> <IMAGE@DIGEST>",
              "cosign verify-attestation --type cyclonedx --certificate-identity <IDENTITY> --certificate-oidc-issuer <ISSUER> <IMAGE@DIGEST>",
              "```", "",
              "(with a key instead of an identity: `--key cosign.pub`). `motif-ai deploy verify ID` runs `[deploy] verify_command` the same way.",
              "", "## Another signer", "",
              "Set `[deploy] sign_command = [\"your-signer\", \"--image\", \"{image}\", \"--sbom\", \"{sbom}\"]` (one argument list, run without a "
              "shell) and `sign_env = [\"NAME\", ...]` for the variables it needs (passed by name; the tool never reads them), then use "
              "`--sign`.", "",
              "Making a cluster or registry accept only signed images (Kyverno, Sigstore policy-controller, Binary Authorization, "
              "Azure Policy) is done where the cluster is run; the tool does not install policy."]
    return "\n".join(lines) + "\n"
