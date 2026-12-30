"""The developer's own templates (MOTIF-DEPLOY-SPEC §7.1): files of the repository, read from the commit being deployed.

A template is text in a logic-less subset of Mustache: ``{{ name }}`` placeholders and sections, and nothing else.
``{{#name}}...{{/name}}`` repeats its block for each item of a list (the item's fields are in scope) or shows it once for a
true flag or a non-empty text; ``{{^name}}...{{/name}}`` shows it when the value is empty, false or an empty list;
``{{! comment }}`` is dropped.  A line that holds only a section tag or a comment leaves no empty line.  There are no
includes (partials), functions, filters, expressions, unescaped output (``{{& }}``; a third brace is literal text, as it always was) or code, and the values
are the tool's own, already checked (names, image, port, ...).  An unknown name is an error (a typo never drops a block);
sections nest at most 4 deep, a file makes at most 100000 steps and 1024 KiB of output.  A file named
``X.service.Y`` is written once per service as ``X.NAME.Y``; any other file is written once.  Templates replace the
manifests of the target; the tool says what hardening it cannot find in the result."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Tuple

from motif_ai.runtime.deploy.errors import DeployError
from motif_ai.runtime.deploy.names import check_dir_path
from motif_ai.runtime.deploy.targets import Plan, peer_prefix

MAX_FILES = 50
MAX_FILE_BYTES = 256 << 10
MAX_DEPTH = 4
MAX_STEPS = 100_000
MAX_OUTPUT = 1 << 20
_NAME = r"[A-Za-z0-9_.-]+"
_TAG = re.compile(r"\{\{!.*?\}\}|\{\{\s*([#^/]?)\s*(" + _NAME + r")\s*\}\}", re.DOTALL)
_ANY_BRACES = re.compile(r"\{\{|\}\}")
Value = Any                                   # a text, a flag, or a list of such mappings (an item's fields)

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


def variables(plan: Plan, plans: List[Plan]) -> Dict[str, Value]:
    v: Dict[str, Value] = {"name": plan.name, "image": plan.image_ref, "port": str(plan.port), "commit": plan.commit,
         "commit12": plan.commit[:12], "run": plan.run_id, "ref": plan.ref, "sdk": plan.sdk, "base_image": plan.base_image,
         "workflow": plan.workflow, "app": plan.app, "token_var": plan.token_var, "data_volume": f"{plan.name}-data",
         "uid": "10001"}
    v.update(_addresses(plans))
    v.update({"has_peers": bool(plan.peers), "has_volume": bool(plan.volume), "called": bool(plan.callers),
              "volume": plan.volume or "", "env": [{"name": n} for n in plan.env], "secrets": [{"name": n} for n in plan.secrets],
              "callers": [{"name": n} for n in plan.callers],
              "peers": [{"callee": c, "url": str(peer["url"]), "token_var": str(peer["token_var"]),
                         "url_env": peer_prefix(c) + "_URL", "token_env": peer_prefix(c) + "_TOKEN"}
                        for c, peer in sorted(plan.peers.items())]})
    for callee, peer in plan.peers.items():
        v[f"peer.{callee}.url"] = str(peer["url"])
        v[f"peer.{callee}.token_var"] = str(peer["token_var"])
        v[f"peer.{callee}.url_env"] = peer_prefix(callee) + "_URL"
        v[f"peer.{callee}.token_env"] = peer_prefix(callee) + "_TOKEN"
    return v


def group_variables(plans: List[Plan]) -> Dict[str, Value]:
    v: Dict[str, Value] = {"services": ",".join(p.name for p in plans), "count": str(len(plans)), "sdk": plans[0].sdk,
                           "base_image": plans[0].base_image, **_addresses(plans)}
    v["service_list"] = [{"name": p.name, "image": p.image_ref, "port": str(p.port), "address": f"http://{p.name}:{p.port}/sse",
                          "commit12": p.commit[:12]} for p in plans]
    for key, getter in (("commit", lambda p: p.commit), ("commit12", lambda p: p.commit[:12]), ("ref", lambda p: p.ref)):
        values = {getter(p) for p in plans}
        if len(values) == 1:
            v[key] = values.pop()
    return v


def _parse(text: str, where: str) -> List[Any]:
    """The template as a tree: ``str`` (text), ``("var", name)`` and ``("sec", name, inverted, children)``.  A tag alone on
    its line (a section tag or a comment) takes the line with it."""
    root: List[Any] = []
    stack: List[Tuple[str, bool, List[Any]]] = []
    here, pos = root, 0
    for match in _TAG.finditer(text):
        sigil, name = match.group(1), match.group(2)
        start, end = match.start(), match.end()
        before = text[pos:start]
        if sigil != "" or text.startswith("{{!", start):         # a section tag or a comment alone on its line takes the line
            line = text.rfind("\n", 0, start) + 1
            newline = text.find("\n", end)
            stop = newline if newline >= 0 else len(text)
            if line >= pos and not text[line:start].strip(" \t") and not text[end:stop].strip(" \t"):
                before = text[pos:line]
                end = stop + (1 if newline >= 0 else 0)
        if before:
            here.append(before)
        pos = end
        if text.startswith("{{!", start):
            continue
        if sigil == "":
            here.append(("var", name))
        elif sigil in "#^":
            if len(stack) >= MAX_DEPTH:
                raise DeployError(2, f"{where}: sections nest more than {MAX_DEPTH} deep")
            children: List[Any] = []
            here.append(("sec", name, sigil == "^", children))
            stack.append((name, sigil == "^", here))
            here = children
        else:
            if not stack or stack[-1][0] != name:
                raise DeployError(2, f"{where}: {{{{/{name}}}}} closes a section that is not open")
            here = stack.pop()[2]
    if stack:
        raise DeployError(2, f"{where}: the section {{{{#{stack[-1][0]}}}}} is not closed")
    if text[pos:]:
        here.append(text[pos:])
    return root


class _Run:
    """One rendering: the scopes (outermost first) and the steps made, so that a template cannot run away."""

    def __init__(self, values: Dict[str, Value], where: str) -> None:
        self.scopes: List[Dict[str, Value]] = [values]
        self.where, self.steps, self.size = where, 0, 0

    def get(self, name: str) -> Value:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        known = sorted({k for scope in self.scopes for k in scope})
        raise DeployError(2, f"{self.where}: {{{{ {name} }}}} is not a value the tool has here", "known: " + ", ".join(known))

    def step(self) -> None:
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise DeployError(6, f"{self.where}: more than {MAX_STEPS} steps; the template is too big for what it lists")

    def emit(self, nodes: List[Any], out: List[str]) -> None:
        for node in nodes:
            self.step()
            if isinstance(node, str):
                out.append(node)
                self.size += len(node)
            elif node[0] == "var":
                value = self.get(node[1])
                if not isinstance(value, str):
                    raise DeployError(2, f"{self.where}: {{{{ {node[1]} }}}} is a list or a flag; use it as {{{{#{node[1]}}}}}...{{{{/{node[1]}}}}}")
                out.append(value)
                self.size += len(value)
            else:
                _, name, inverted, children = node
                value = self.get(name)
                if inverted:
                    if not value:
                        self.emit(children, out)
                elif isinstance(value, list):
                    for item in value:
                        self.scopes.append(item)
                        try:
                            self.emit(children, out)
                        finally:
                            self.scopes.pop()
                elif value:
                    self.emit(children, out)
            if self.size > MAX_OUTPUT:
                raise DeployError(6, f"{self.where}: more than {MAX_OUTPUT >> 10} KiB of output")


def _fill(text: str, values: Dict[str, Value], where: str) -> str:
    stray = _ANY_BRACES.search(_TAG.sub("", text))
    if stray:
        raise DeployError(2, f"{where}: '{{{{' or '}}}}' that is not a placeholder or a section tag",
                          "templates have {{ name }}, {{#name}}...{{/name}}, {{^name}}...{{/name}} and {{! comments }} only")
    run, out = _Run(values, where), []
    run.emit(_parse(text, where), out)
    return "".join(out)


def render(files: List[Tuple[str, str]], plans: List[Plan]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name, text in files:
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
