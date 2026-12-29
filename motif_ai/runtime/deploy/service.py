"""``plan`` and ``build``: the steps in order, each one refusing before the next one runs (MOTIF-DEPLOY-SPEC §5, §9).

``plan`` changes nothing: it extracts each commit into a private temporary directory, looks, and removes it.  ``build``
writes ``--out``, then calls the container engine, then records a deployment per service in the store of its promoted run.
With ``dry_run`` it writes the same files, except ``app/`` (a ``context.txt`` lists the files instead), and calls nothing.

One service is the M10a layout (files directly in ``--out``).  Several services each get a folder ``--out/NAME/`` (Dockerfile,
app, plan.json) and the files of the whole deployment (compose.yaml, manifests, chart) sit in ``--out``."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from motif_ai import __version__
from motif_ai.runtime import runstore
from motif_ai.runtime.deploy import contract, deps, engine, names, settings, sizing, source, targets, template
from motif_ai.runtime.deploy.errors import DeployError
from motif_ai.runtime.deploy.targets import Plan

PLAN_FILE = "plan.json"


@dataclass
class ServiceSpec:
    """One service of a deployment (``[deploy.services.NAME]``)."""

    name: str
    path: str
    workflow: str
    run: str
    ref: Optional[str] = None                   # default: the deployment's ref
    port: int = targets.DEFAULT_PORT
    env: List[str] = field(default_factory=list)
    secrets: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    peers: Dict[str, str] = field(default_factory=dict)     # callee -> address, when the developer sets it
    image: Optional[str] = None
    cpu: Optional[str] = None                   # overrides the estimate: "2", "500m"
    memory: Optional[str] = None                # "1Gi"
    volume: Optional[str] = None                # the platform's volume for /data (cloud targets)
    instances: int = 1


@dataclass
class Request:
    ref: str
    run: str = ""
    path: str = ""                             # the script, relative to the repository root (a single service)
    workflow: str = ""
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
    cpu: Optional[str] = None                  # the single service's overrides (see ServiceSpec)
    memory: Optional[str] = None
    volume: Optional[str] = None
    instances: int = 1
    services: List[ServiceSpec] = field(default_factory=list)     # several services; empty: the single one above
    template: Optional[str] = None             # a folder of the repository (read from the commit)
    cloud: Dict[str, str] = field(default_factory=dict)              # azure_location, ...: from the command line
    configured_cloud: Dict[str, str] = field(default_factory=dict)   # the same, from the configuration
    # the configuration, read by the caller
    configured_base_image: Optional[str] = None
    configured_registry: Optional[str] = None
    configured_template: Optional[str] = None
    configured_allow_files: Tuple[str, ...] = ()


@dataclass
class Result:
    plans: List[Plan]
    out: Optional[str] = None
    deploy_ids: List[str] = field(default_factory=list)
    status: str = "planned"
    image_digest: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    @property
    def plan(self) -> Plan:
        return self.plans[0]

    @property
    def deploy_id(self) -> Optional[str]:
        return self.deploy_ids[0] if self.deploy_ids else None


@dataclass
class _Item:
    spec: ServiceSpec
    plan: Plan
    ctx: "source.Context"
    store: Any


def _blank() -> Plan:
    return Plan("x", "x", "0" * 40, "x", "x.py", "x", 1, "x", "x", "0", False, False)


def _specs(req: Request) -> List[ServiceSpec]:
    if req.services:
        return list(req.services)
    name = req.name or names.slug(os.path.splitext(os.path.basename(req.path or "app.py"))[0])
    return [ServiceSpec(name=name, path=req.path, workflow=req.workflow, run=req.run, port=req.port, env=list(req.env),
                        secrets=list(req.secrets), image=req.image, cpu=req.cpu, memory=req.memory, volume=req.volume,
                        instances=req.instances)]


def _validate(req: Request) -> Tuple[str, List[ServiceSpec]]:
    names.check_ref(req.ref)
    kind = targets.get_target(req.target, _blank()).name
    if req.template:
        names.check_dir_path(req.template, "template folder")
    specs = _specs(req)
    tcls = targets.target_class(kind)
    if len({s.name for s in specs}) != len(specs):
        raise DeployError(2, "two services have the same name")
    if len(specs) > 1 and kind == "local":
        raise DeployError(2, "several services need a target that links them", "--target compose, k8s or helm")
    for s in specs:
        names.check_label(s.name, "the service name")
        names.check_attr(s.workflow)
        names.check_app_path(s.path)
        names.check_port(s.port)
        if not s.run:
            raise DeployError(2, f"service {s.name!r} has no promoted run", "--run RUN, or --run NAME=RUN for each service")
        if s.ref:
            names.check_ref(s.ref)
        if s.image:
            names.check_image(s.image)
        if s.cpu:
            sizing.parse_cpu(s.cpu)
        if s.memory:
            sizing.parse_memory_mib(s.memory)
        if isinstance(s.instances, bool) or not isinstance(s.instances, int) or not 1 <= s.instances <= 100:
            raise DeployError(2, f"service {s.name!r}: instances must be 1 to 100")
        if s.instances != 1 and not tcls.needs_registry:
            raise DeployError(2, f"service {s.name!r}: instances other than 1 is for the cloud targets",
                              f"{kind} has a volume, and a volume has one writer")
        if s.volume:
            tcls.check_volume(s.volume)
        for var in [*s.env, *s.secrets]:
            names.check_env_name(var)
            if var in targets.RESERVED_ENV or var.startswith("MOTIF_PEER_"):
                raise DeployError(2, f"{var} is set by the tool in every service", "choose another name")
        for callee in s.calls:
            if callee == s.name or callee not in {t.name for t in specs}:
                raise DeployError(2, f"service {s.name!r} calls {callee!r}, which is not another service of this deployment")
        for callee, url in s.peers.items():
            if callee not in s.calls:
                raise DeployError(2, f"service {s.name!r} sets an address for {callee!r} but does not call it", "add it to calls")
            names.check_peer_url(url)
    return kind, specs


def _link(plans: List[Plan], specs: List[ServiceSpec], kind: str, io: settings.Io) -> None:
    """Fill the links: each caller gets the address and the token variable of each callee; each callee its callers."""
    by_name = {p.name: p for p in plans}
    tcls = targets.target_class(kind)
    for plan, spec in zip(plans, specs):
        plan.multi = len(plans) > 1
    for plan, spec in zip(plans, specs):
        plan.calls = list(dict.fromkeys(spec.calls))
        for callee in plan.calls:
            other = by_name[callee]
            url = spec.peers.get(callee)
            chosen = url
            if chosen is None:
                chosen = tcls.default_address(other)
            if chosen is None:                          # a platform that tells the address only after the deploy
                chosen = _ask_address(plan.name, callee, kind, io)
                url = chosen                            # given by the developer, so not a default
            plan.peers[callee] = {"url": chosen, "port": other.port, "token_var": other.token_var, "default": url is None}
            other.callers.append(plan.name)


def _ask_address(caller: str, callee: str, kind: str, io: settings.Io) -> str:
    """The address of ``callee`` on a platform that knows it only after the deploy: from the developer, never guessed."""
    key = f"[deploy.services.{caller}.peers.{callee}] url"
    if not io.interactive():
        raise DeployError(2, f"{caller} calls {callee}, and on {kind} the address of {callee} is not known before it is deployed",
                          f"set {key} = \"https://...\"")
    try:
        answer = io.ask(f"address of {callee} for {caller} (https://HOST[:PORT]/PATH, from the deployed service): ").strip()
    except (EOFError, KeyboardInterrupt):
        raise DeployError(2, f"no address of {callee} was given", f"set {key}") from None
    return names.check_peer_url(answer)


def _dependencies(ctx: "source.Context", allow_unpinned: bool) -> Tuple[deps.Dependencies, List[str]]:
    directory = ctx.directory
    exported = deps.export_lock(directory)
    if exported:
        ctx.add(deps.REQUIREMENTS)
    path = os.path.join(directory, deps.REQUIREMENTS)
    text = None
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            text = handle.read(1 << 20)
    found = deps.read(text)
    return found, ([exported] if exported else []) + deps.require(found, allow_unpinned)


def _prepare_one(req: Request, spec: ServiceSpec, kind: str, io: settings.Io, scratch: Optional[str], root: str,
                 choices: Dict[str, str], count: int) -> _Item:
    ref = spec.ref or req.ref
    commit = source.resolve(root, ref)
    try:
        store, row = runstore.find_run(spec.run, req.application)
    except (runstore.RunNotFound, runstore.AmbiguousRun) as exc:
        raise DeployError(2, str(exc), "motif-ai runs list shows the runs") from None
    try:
        promotion = contract.check(row, commit, root, __version__, req.allow_dirty_run)
        entries = source.tree(root, commit)
        if spec.path not in {e.path for e in entries}:
            raise DeployError(2, f"{spec.path} is not a file of {commit[:12]}", "commit the script, or name the right path")
        allowed = [*req.configured_allow_files, *req.allow_files]
        source.scan_names(entries, allowed)
        ctx = source.extract(root, commit, entries, parent=scratch, allowed=allowed,
                             secrets=source.environment_secrets([*spec.secrets]))
    except BaseException:
        store.close()
        raise
    try:
        dependencies, dep_warnings = _dependencies(ctx, req.allow_unpinned)
        if "base" not in choices:
            choices["base"] = settings.resolve("base_image", req.base_image, req.configured_base_image, names.check_base_image,
                                               "base image (NAME@sha256:DIGEST, the one your organisation builds on):", root, io)
        tcls = targets.target_class(kind)
        cloud: Dict[str, str] = {}
        for key in tcls.settings_keys():                 # what the platform needs and the tool cannot know
            if key not in choices:
                choices[key] = settings.resolve(key, req.cloud.get(key), req.configured_cloud.get(key), tcls.validators()[key],
                                                f"{key.replace('_', ' ')}:", root, io)
            cloud[key] = choices[key]
        image = spec.image
        if not image:
            wants_registry = req.push or req.registry or req.configured_registry or tcls.needs_registry
            if wants_registry and "registry" not in choices:
                choices["registry"] = settings.resolve("registry", req.registry, req.configured_registry, names.check_registry,
                                                       "registry prefix to push to (e.g. registry.example.com/team):", root, io)
            registry = choices.get("registry")
            image = names.check_image(f"{registry}/{spec.name}:{commit[:12]}" if registry else f"motif-{spec.name}:{commit[:12]}")
        elif (req.push or tcls.needs_registry) and "/" not in image.split(":")[0]:
            raise DeployError(2, f"{kind} pulls the image from a registry: {image!r} has none", "e.g. registry.example.com/team/app:tag")
        plan = Plan(name=spec.name, ref=ref, commit=commit, run_id=promotion.run_id, app=spec.path, workflow=spec.workflow,
                    port=spec.port, base_image=choices["base"], image=image, sdk=__version__,
                    install_sdk=not dependencies.pins("motif-ai"), has_requirements=dependencies.present,
                    env=list(dict.fromkeys(spec.env)), secrets=list(dict.fromkeys(spec.secrets)),
                    dirty_run=promotion.dirty, target=kind, warnings=[*promotion.warnings, *dep_warnings],
                    instances=spec.instances, volume=spec.volume, cloud=cloud,
                    context_hash=ctx.context_hash, files=len(ctx.files), total_bytes=ctx.total_bytes,
                    runtime=engine.find(req.runtime))
        plan.sizing = tcls.fit(sizing.derive(store.op_load(promotion.run_id), spec.cpu, spec.memory), plan, bool(spec.cpu))
        plan.warnings.extend(plan.sizing.notes)
        return _Item(spec, plan, ctx, store)
    except BaseException:
        store.close()
        source.remove_tree(ctx.directory)
        raise


def _prepare(req: Request, io: settings.Io, scratch: Optional[str]) -> Tuple[List[_Item], Optional[List[Tuple[str, str]]]]:
    """All the checks and the extractions.  Returns the services and the developer's template files (None: none).  The
    caller closes the stores and removes the contexts (:func:`_release`)."""
    kind, specs = _validate(req)
    root = source.repo_root(req.repo)
    choices: Dict[str, str] = {}
    items: List[_Item] = []
    try:
        for spec in specs:
            items.append(_prepare_one(req, spec, kind, io, scratch, root, choices, len(specs)))
        _link([i.plan for i in items], specs, kind, io)
        for i in items:
            tcls = targets.target_class(kind)
            tcls.check(i.plan)
            i.plan.warnings.extend(tcls.warnings(i.plan))
        folder = req.template or req.configured_template
        files = template.load(items[0].ctx.directory, folder) if folder else None
        return items, files
    except BaseException:
        _release(items)
        raise


def _release(items: List[_Item]) -> None:
    for item in items:
        item.store.close()
        if os.path.isdir(item.ctx.directory):
            source.remove_tree(item.ctx.directory)


def _assert_clean(texts: Dict[str, str]) -> None:
    """No value of a secret of the environment is in any generated file (SEC-DEP-01)."""
    values = [v for v in source.environment_secrets() if len(v) >= 12]
    for name, text in texts.items():
        data = text.encode("utf-8", "replace")
        if any(v in data for v in values):
            raise DeployError(1, f"a secret of the environment would be written to {name}; nothing was written",
                              "this is a bug of the tool: do not use the output")


def _group(plans: List[Plan], files: Optional[List[Tuple[str, str]]], warnings: List[str]) -> Dict[str, str]:
    """The files of the whole deployment: the developer's template, or what the target writes."""
    if files is not None:
        rendered = template.render(files, plans)
        gaps = template.hardening_gaps(rendered)
        if gaps:
            warnings.append("the template does not mention " + ", ".join(gaps) + ": check them, the tool cannot")
        return rendered
    return type(targets.get_target(plans[0].target, plans[0])).group_files(plans)


def plan(req: Request, io: Optional[settings.Io] = None) -> Result:
    """Everything a build would do, checked; nothing is written and no engine is called."""
    items, files = _prepare(req, io or settings.Io(), None)
    try:
        plans = [i.plan for i in items]
        warnings: List[str] = []
        names_: List[str] = []
        texts: Dict[str, str] = {}
        for p in plans:
            per = targets.get_target(p.target, p).files()
            texts.update({f"{p.name}/{k}": v for k, v in per.items()})
            names_ += sorted(per)
        group = _group(plans, files, warnings)
        texts.update(group)
        texts[PLAN_FILE] = json.dumps([p.as_dict() for p in plans])
        _assert_clean(texts)
        for p in plans:
            p.warnings.extend(warnings)
        res = Result(plans)
        res.notes = sorted(set(names_) | set(group))
        return res
    finally:
        _release(items)


def _write(directory: str, name: str, text: str) -> None:
    path = os.path.join(directory, name)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o700 if name.endswith(".sh") else 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


def _out_dir(req: Request, plans: List[Plan]) -> str:
    stem = plans[0].name if len(plans) == 1 else "deployment"
    out = os.path.abspath(req.out or f"motif-deploy-{stem}-{plans[0].commit[:12]}")
    if os.path.exists(out):
        if not os.path.isdir(out) or os.listdir(out):
            raise DeployError(2, f"{out} exists and is not empty", "give --out a new folder")
    return out


def build(req: Request, io: Optional[settings.Io] = None) -> Result:
    """Write the context and the files of the target to ``--out``, then build (and push) the images."""
    io = io or settings.Io()
    out_parent = os.path.dirname(os.path.abspath(req.out)) if req.out else os.getcwd()
    if not os.path.isdir(out_parent):
        raise DeployError(2, f"{out_parent} is not a folder", "create it, or give --out inside an existing folder")
    items, tfiles = _prepare(req, io, out_parent)
    try:
        plans = [i.plan for i in items]
        multi = len(plans) > 1
        warnings: List[str] = []
        per_service: List[Dict[str, str]] = [targets.get_target(p.target, p).files() for p in plans]
        group = _group(plans, tfiles, warnings)
        for p in plans:
            p.warnings.extend(warnings)
        listings = ["".join(f"{path}\t{size}\t{digest}\n" for path, size, digest in i.ctx.files) for i in items]
        texts: Dict[str, str] = dict(group)
        for p, files, listing in zip(plans, per_service, listings):
            texts.update({f"{p.name}/{k}": v for k, v in files.items()})
            texts[f"{p.name}/context.txt"] = listing
            texts[f"{p.name}/{PLAN_FILE}"] = json.dumps(p.as_dict())
        _assert_clean(texts)
        out = _out_dir(req, plans)
        os.makedirs(out, mode=0o700, exist_ok=True)
        res = Result(plans, out=out)
        folders = [os.path.join(out, p.name) if multi else out for p in plans]
        for item, files, listing, folder in zip(items, per_service, listings, folders):
            os.makedirs(folder, mode=0o700, exist_ok=True)
            for name, text in files.items():
                _write(folder, name, text)
            _write(folder, PLAN_FILE, json.dumps(item.plan.as_dict(), indent=2, sort_keys=True) + "\n")
            if req.dry_run:
                _write(folder, "context.txt", listing)
        if multi:
            _write(out, PLAN_FILE, json.dumps({"services": [p.as_dict() for p in plans]}, indent=2, sort_keys=True) + "\n")
        if req.dry_run:
            for name, text in group.items():
                _write(out, name, text)
            res.status = "dry-run"
            return res
        for item, folder in zip(items, folders):
            os.rename(item.ctx.directory, os.path.join(folder, "app"))
            os.chmod(os.path.join(folder, "app"), 0o755)
        if not plans[0].runtime:
            for name, text in group.items():
                _write(out, name, text)
            res.notes.append("neither docker nor podman is on PATH: the folder is ready, build it where one is")
            return res
        for plan_, folder in zip(plans, folders):
            engine.build(plan_.runtime, folder, plan_.image)
        res.status = "built"
        if req.push:
            for plan_ in plans:
                plan_.image_digest = engine.push(plan_.runtime, plan_.image)
            res.status = "pushed"
            res.image_digest = plans[0].image_digest
        if any(p.image_digest for p in plans):                # the manifests name the images by what was pushed
            group = _group(plans, tfiles, [])
            _assert_clean(group)
        for name, text in group.items():
            _write(out, name, text)
        for item in items:
            p = item.plan
            res.deploy_ids.append(item.store.add_deployment({
                "ref": p.ref, "commit": p.commit, "run_id": p.run_id, "target": p.target, "workflow": p.workflow,
                "image": p.image, "image_digest": p.image_digest, "base_image": p.base_image, "plan": p.as_dict(),
                "status": res.status, "note": "template" if tfiles is not None else None}))
        return res
    finally:
        _release(items)
