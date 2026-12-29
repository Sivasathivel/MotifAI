"""The developer's own templates (MOTIF-DEPLOY-SPEC §7.1): files of the repository, read from the commit being deployed.

A template is text with ``{{ name }}`` placeholders and nothing else: no conditions, loops, includes or code.  A file named
``X.service.Y`` is written once per service as ``X.NAME.Y``; any other file is written once.  An unknown placeholder is an
error, and every value is one the tool already checked (names, image, port, ...).  Templates replace the manifests of the
target; the tool says what hardening it cannot find in the result."""
from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

from motif_ai.runtime.deploy.errors import DeployError
from motif_ai.runtime.deploy.names import check_dir_path
from motif_ai.runtime.deploy.targets import Plan, peer_prefix

MAX_FILES = 50
MAX_FILE_BYTES = 256 << 10
_HOLE = re.compile(r"\{\{\s*([A-Za-z0-9_.-]+)\s*\}\}")
_ANY_BRACES = re.compile(r"\{\{|\}\}")

_HARDENING = (("a read-only root file system", ("read_only", "readOnlyRootFilesystem", "--read-only")),
              ("dropped capabilities", ("cap_drop", "drop:", "--cap-drop")),
              ("no privilege escalation", ("no-new-privileges", "allowPrivilegeEscalation")),
              ("a non-root user", ("runAsNonRoot", "runAsUser", "user:", "--user")))


def load(directory: str, folder: str) -> List[Tuple[str, str]]:
    """``[(file name, text)]`` of the template folder inside an extracted commit; links, odd names and big files refused."""
    check_dir_path(folder, "template folder")
    base = os.path.join(directory, *folder.split("/"))
    if not os.path.isdir(base) or os.path.islink(base):
        raise DeployError(2, f"the template folder {folder!r} is not in the commit", "commit it: templates are read from the ref, not the working tree")
    out: List[Tuple[str, str]] = []
    for name in sorted(os.listdir(base)):
        path = os.path.join(base, name)
        info = os.lstat(path)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", name) or not os.path.isfile(path) or os.path.islink(path):
            raise DeployError(6, f"{folder}/{name} is not a plain file with a plain name", "templates are flat folders of text files")
        if info.st_size > MAX_FILE_BYTES:
            raise DeployError(6, f"{folder}/{name} is larger than {MAX_FILE_BYTES >> 10} KiB")
        try:
            with open(path, "r", encoding="utf-8") as handle:
                out.append((name, handle.read()))
        except UnicodeDecodeError:
            raise DeployError(6, f"{folder}/{name} is not UTF-8 text") from None
        if len(out) > MAX_FILES:
            raise DeployError(6, f"more than {MAX_FILES} template files")
    if not out:
        raise DeployError(2, f"the template folder {folder!r} is empty")
    return out


def _addresses(plans: List[Plan]) -> Dict[str, str]:
    """``address.NAME`` (where a service is reached by default) and ``port.NAME`` of every service."""
    out: Dict[str, str] = {}
    for p in plans:
        out[f"address.{p.name}"] = f"http://{p.name}:{p.port}/sse"
        out[f"port.{p.name}"] = str(p.port)
    return out


def variables(plan: Plan, plans: List[Plan]) -> Dict[str, str]:
    v = {"name": plan.name, "image": plan.image_ref, "port": str(plan.port), "commit": plan.commit,
         "commit12": plan.commit[:12], "run": plan.run_id, "ref": plan.ref, "sdk": plan.sdk, "base_image": plan.base_image,
         "workflow": plan.workflow, "app": plan.app, "token_var": plan.token_var, "data_volume": f"{plan.name}-data",
         "uid": "10001"}
    v.update(_addresses(plans))
    for callee, peer in plan.peers.items():
        v[f"peer.{callee}.url"] = str(peer["url"])
        v[f"peer.{callee}.token_var"] = str(peer["token_var"])
        v[f"peer.{callee}.url_env"] = peer_prefix(callee) + "_URL"
        v[f"peer.{callee}.token_env"] = peer_prefix(callee) + "_TOKEN"
    return v


def group_variables(plans: List[Plan]) -> Dict[str, str]:
    v = {"services": ",".join(p.name for p in plans), "count": str(len(plans)), "sdk": plans[0].sdk,
         "base_image": plans[0].base_image, **_addresses(plans)}
    for key, getter in (("commit", lambda p: p.commit), ("commit12", lambda p: p.commit[:12]), ("ref", lambda p: p.ref)):
        values = {getter(p) for p in plans}
        if len(values) == 1:
            v[key] = values.pop()
    return v


def _fill(text: str, values: Dict[str, str], where: str) -> str:
    def one(match: "re.Match[str]") -> str:
        key = match.group(1)
        if key not in values:
            raise DeployError(2, f"{where}: {{{{ {key} }}}} is not a value the tool has here",
                              "known: " + ", ".join(sorted(values)) if values else None)
        return values[key]
    out = _HOLE.sub(one, text)
    return out


def render(files: List[Tuple[str, str]], plans: List[Plan]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name, text in files:
        stray = _ANY_BRACES.search(_HOLE.sub("", text))
        if stray:
            raise DeployError(2, f"{name}: '{{{{' or '}}}}' that is not a {{{{ name }}}} placeholder",
                              "templates have placeholders only: no conditions, loops or code")
        if ".service." in name:
            for plan in plans:
                out[name.replace(".service.", f".{plan.name}.", 1)] = _fill(text, variables(plan, plans), f"{name} ({plan.name})")
        else:
            out[name] = _fill(text, group_variables(plans), name)
    return out


def hardening_gaps(rendered: Dict[str, str]) -> List[str]:
    """Settings of the generated manifests that no file of the template mentions: a warning, never a refusal."""
    text = "\n".join(rendered.values())
    return [what for what, marks in _HARDENING if not any(m in text for m in marks)]
