"""``plan`` and ``build``: the steps in order, each one refusing before the next one runs (MOTIF-DEPLOY-SPEC §5).

``plan`` changes nothing: it extracts the commit into a private temporary directory, looks, and removes it.  ``build``
writes ``--out``, then calls the container engine, then records the deployment in the store of the promoted run.  With
``dry_run`` it writes the same files, except ``app/`` (a ``context.txt`` lists the files instead), and calls nothing."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from motif_ai import __version__
from motif_ai.runtime import runstore
from motif_ai.runtime.deploy import contract, deps, engine, names, settings, source, targets
from motif_ai.runtime.deploy.errors import DeployError
from motif_ai.runtime.deploy.targets import Plan

PLAN_FILE = "plan.json"


@dataclass
class Request:
    ref: str
    run: str
    path: str                                  # the script, relative to the repository root
    workflow: str
    repo: str = "."
    name: Optional[str] = None
    target: str = "local"
    base_image: Optional[str] = None
    registry: Optional[str] = None
    image: Optional[str] = None
    port: int = targets.DEFAULT_PORT
    env: List[str] = field(default_factory=list)
    secrets: List[str] = field(default_factory=list)
    allow_files: List[str] = field(default_factory=list)
    allow_dirty_run: bool = False
    allow_unpinned: bool = False
    dry_run: bool = False
    push: bool = False
    out: Optional[str] = None
    application: Optional[str] = None
    runtime: Optional[str] = None
    # the configuration, read by the caller
    configured_base_image: Optional[str] = None
    configured_registry: Optional[str] = None
    configured_allow_files: Tuple[str, ...] = ()


@dataclass
class Result:
    plan: Plan
    out: Optional[str] = None
    deploy_id: Optional[str] = None
    status: str = "planned"
    image_digest: Optional[str] = None
    notes: List[str] = field(default_factory=list)


def _validate(req: Request) -> Tuple[str, str]:
    names.check_ref(req.ref)
    names.check_attr(req.workflow)
    names.check_app_path(req.path)
    names.check_port(req.port)
    for name in [*req.env, *req.secrets]:
        names.check_env_name(name)
    if req.name:
        names.check_label(req.name, "--name")
    if req.image:
        names.check_image(req.image)
    kind = targets.get_target(req.target, _blank()).name
    name = req.name or names.slug(os.path.splitext(os.path.basename(req.path))[0])
    return kind, names.check_label(name, "the service name")


def _blank() -> Plan:
    return Plan("x", "x", "0" * 40, "x", "x.py", "x", 1, "x", "x", "0", False, False)


def _prepare(req: Request, io: settings.Io, scratch: Optional[str]) -> Tuple[Plan, "source.Context", Any, Any]:
    """The checks and the extraction.  Returns (plan, extracted context, open store, promotion); the caller closes the
    store and removes the context."""
    kind, name = _validate(req)
    root = source.repo_root(req.repo)
    commit = source.resolve(root, req.ref)
    try:
        store, row = runstore.find_run(req.run, req.application)
    except (runstore.RunNotFound, runstore.AmbiguousRun) as exc:
        raise DeployError(2, str(exc), "motif-ai runs list shows the runs") from None
    try:
        promotion = contract.check(row, commit, root, __version__, req.allow_dirty_run)
        entries = source.tree(root, commit)
        if req.path not in {e.path for e in entries}:
            raise DeployError(2, f"{req.path} is not a file of {commit[:12]}", "commit the script, or name the right path")
        allowed = [*req.configured_allow_files, *req.allow_files]
        source.scan_names(entries, allowed)
        secrets = source.environment_secrets(req.secrets)
        ctx = source.extract(root, commit, entries, parent=scratch, allowed=allowed, secrets=secrets)
    except BaseException:
        store.close()
        raise
    try:
        req_path = os.path.join(ctx.directory, deps.REQUIREMENTS)
        text = None
        if os.path.isfile(req_path):
            with open(req_path, "r", encoding="utf-8", errors="replace") as handle:
                text = handle.read(1 << 20)
        dependencies = deps.read(text)
        warnings = list(promotion.warnings) + deps.require(dependencies, req.allow_unpinned)
        base = settings.resolve("base_image", req.base_image, req.configured_base_image, names.check_base_image,
                                "base image (NAME@sha256:DIGEST, the one your organisation builds on):", root, io)
        image = req.image
        registry = None
        if not image:
            if req.push or req.registry or req.configured_registry:
                registry = settings.resolve("registry", req.registry, req.configured_registry, names.check_registry,
                                            "registry prefix to push to (e.g. registry.example.com/team):", root, io)
            image = names.check_image(f"{registry}/{name}:{commit[:12]}" if registry else f"motif-{name}:{commit[:12]}")
        elif req.push and "/" not in image.split(":")[0]:
            raise DeployError(2, f"--push needs an image name with a registry, not {image!r}",
                              "e.g. registry.example.com/team/app:tag")
        plan = Plan(name=name, ref=req.ref, commit=commit, run_id=promotion.run_id, app=req.path, workflow=req.workflow,
                    port=req.port, base_image=base, image=image, sdk=__version__,
                    install_sdk=not dependencies.pins("motif-ai"), has_requirements=dependencies.present,
                    env=list(dict.fromkeys(req.env)), secrets=list(dict.fromkeys(req.secrets)),
                    dirty_run=promotion.dirty, target=kind, warnings=warnings, context_hash=ctx.context_hash,
                    files=len(ctx.files), total_bytes=ctx.total_bytes, runtime=engine.find(req.runtime))
        return plan, ctx, store, promotion
    except BaseException:
        store.close()
        source.remove_tree(ctx.directory)
        raise


def _assert_clean(texts: Dict[str, str]) -> None:
    """No value of a secret of the environment is in any generated file (SEC-DEP-01)."""
    values = [v for v in source.environment_secrets() if len(v) >= 12]
    for name, text in texts.items():
        data = text.encode("utf-8", "replace")
        if any(v in data for v in values):
            raise DeployError(1, f"a secret of the environment would be written to {name}; nothing was written",
                              "this is a bug of the tool: do not use the output")


def plan(req: Request, io: Optional[settings.Io] = None) -> Result:
    """Everything a build would do, checked; nothing is written and no engine is called."""
    plan_, ctx, store, _ = _prepare(req, io or settings.Io(), None)
    try:
        files = targets.get_target(plan_.target, plan_).files()
        _assert_clean({**files, PLAN_FILE: json.dumps(plan_.as_dict())})
        res = Result(plan_)
        res.notes = sorted(files)
        return res
    finally:
        store.close()
        source.remove_tree(ctx.directory)


def _write(directory: str, name: str, text: str) -> None:
    path = os.path.join(directory, name)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o700 if name.endswith(".sh") else 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


def _out_dir(req: Request, plan_: Plan) -> str:
    out = os.path.abspath(req.out or f"motif-deploy-{plan_.name}-{plan_.commit[:12]}")
    if os.path.exists(out):
        if not os.path.isdir(out) or os.listdir(out):
            raise DeployError(2, f"{out} exists and is not empty", "give --out a new folder")
    return out


def build(req: Request, io: Optional[settings.Io] = None) -> Result:
    """Write the context and the files of the target to ``--out``, then build (and push) the image."""
    io = io or settings.Io()
    out_parent = os.path.dirname(os.path.abspath(req.out)) if req.out else os.getcwd()
    if not os.path.isdir(out_parent):
        raise DeployError(2, f"{out_parent} is not a folder", "create it, or give --out inside an existing folder")
    plan_, ctx, store, _ = _prepare(req, io, out_parent)
    try:
        files = targets.get_target(plan_.target, plan_).files()
        listing = "".join(f"{p}\t{s}\t{h}\n" for p, s, h in ctx.files)
        _assert_clean({**files, PLAN_FILE: json.dumps(plan_.as_dict()), "context.txt": listing})
        out = _out_dir(req, plan_)
        os.makedirs(out, mode=0o700, exist_ok=True)
        for name, text in files.items():
            _write(out, name, text)
        _write(out, PLAN_FILE, json.dumps(plan_.as_dict(), indent=2, sort_keys=True) + "\n")
        res = Result(plan_, out=out)
        if req.dry_run:
            _write(out, "context.txt", listing)
            source.remove_tree(ctx.directory)
            res.status = "dry-run"
            return res
        os.rename(ctx.directory, os.path.join(out, "app"))
        os.chmod(os.path.join(out, "app"), 0o755)
        if not plan_.runtime:
            res.notes.append("neither docker nor podman is on PATH: the folder is ready, build it where one is")
            return res
        engine.build(plan_.runtime, out, plan_.image)
        res.status = "built"
        if req.push:
            res.image_digest = engine.push(plan_.runtime, plan_.image)
            res.status = "pushed"
        res.deploy_id = store.add_deployment({
            "ref": plan_.ref, "commit": plan_.commit, "run_id": plan_.run_id, "target": plan_.target,
            "workflow": plan_.workflow, "image": plan_.image, "image_digest": res.image_digest,
            "base_image": plan_.base_image, "plan": plan_.as_dict(), "status": res.status, "note": None})
        return res
    finally:
        store.close()
        if os.path.isdir(ctx.directory):
            source.remove_tree(ctx.directory)
