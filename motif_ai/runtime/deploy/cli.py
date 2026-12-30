"""The ``motif-ai deploy`` commands: plan, build, list, show.  Handlers raise :class:`CliError` with the exit code the
spec gives (2 usage, 6 policy, 7 the run does not match the ref, 1 failure, 130 interrupted)."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from motif_ai.runtime.deploy.errors import DeployError


def add_parser(sub) -> None:
    dep = sub.add_parser("deploy", help="the code of a tested run as an image and the files to start it",
                         description="Deploys the commit a finished run ran: `plan` checks, `build` writes the build folder "
                                     "(Dockerfile, app/, run.sh or compose.yaml) and builds the image with docker or podman. "
                                     "Nothing is deployed from uncommitted code; no secret is written to any file. Exit "
                                     "codes: 0 ok, 2 usage, 6 refused by policy, 7 the run does not match the ref, 1 failure.")
    dep.set_defaults(deploy_parser=dep)
    dsub = dep.add_subparsers(dest="deploy_command", metavar="{plan,build,list,show,verify}")
    for name, text in (("plan", "check everything a build would do; changes nothing"),
                       ("build", "write the build folder and build the image")):
        p = dsub.add_parser(name, help=text)
        p.add_argument("path", metavar="PATH", nargs="?", help="the script of a single application, in the repository "
                       "(omit it to deploy the services of [deploy.services] with --all or --service)")
        p.add_argument("--all", action="store_true", help="every service of [deploy.services]")
        p.add_argument("--service", action="append", default=[], metavar="NAME", help="a service of [deploy.services] (repeatable)")
        p.add_argument("--workflow", metavar="ATTR", help="name defined by the script (as for `serve`), with PATH")
        p.add_argument("--template", metavar="DIR", help="a folder of the repository with your own manifests ({{ name }} placeholders)")
        p.add_argument("--ref", required=True, metavar="REF", help="branch, tag or commit to deploy")
        p.add_argument("--run", action="append", default=[], metavar="RUN|NAME=RUN",
                       help="the finished run that tested it (id or prefix); NAME=RUN for one service (repeatable)")
        p.add_argument("--name", metavar="LABEL", help="service name (default: the script's name)")
        p.add_argument("--target", default="local", metavar="T", help="local, compose, k8s, helm, cloudrun, containerapps or knative")
        p.add_argument("--base-image", metavar="NAME@sha256:DIGEST", help="the image to build on (no default; [deploy] base_image)")
        p.add_argument("--registry", metavar="PREFIX", help="registry prefix of the image ([deploy] registry)")
        p.add_argument("--image", metavar="NAME:TAG", help="the image name (default REGISTRY/NAME:COMMIT)")
        p.add_argument("--port", type=int, default=8000)
        p.add_argument("--cpu", metavar="N", help='CPUs of the service ("2", "500m"); default: estimated from the run')
        p.add_argument("--memory", metavar="SIZE", help='memory of the service ("1Gi"); default: none asked for')
        p.add_argument("--volume", metavar="NAME", help="the platform's volume for /data (cloud targets)")
        p.add_argument("--instances", type=int, default=1, metavar="N", help="instances (cloud targets, no volume)")
        p.add_argument("--azure-location", metavar="LOC", help="containerapps: Azure location ([deploy] azure_location)")
        p.add_argument("--azure-environment-id", metavar="ID", help="containerapps: the managed environment's id")
        p.add_argument("--azure-key-vault", metavar="URL", help="containerapps: https://NAME.vault.azure.net")
        p.add_argument("--env", action="append", default=[], metavar="NAME", help="pass this variable's name to the container (repeatable)")
        p.add_argument("--secret", action="append", default=[], metavar="NAME", help="same, and never written anywhere (repeatable)")
        p.add_argument("--allow-file", action="append", default=[], metavar="GLOB", help="ship this file though it looks secret")
        p.add_argument("--allow-dirty-run", action="store_true", help="accept a run of uncommitted changes that are still there")
        p.add_argument("--allow-unpinned", action="store_true", help="accept requirements that are not pinned with ==")
        p.add_argument("--repo", default=".", metavar="DIR", help="a directory inside the repository (default .)")
        p.add_argument("--runtime", choices=("docker", "podman"), help="the container engine (default: docker, then podman)")
        p.add_argument("--app", metavar="APPLICATION_ID", help="the store of this application id")
        p.add_argument("--config", metavar="FILE")
        p.add_argument("--json", action="store_true")
        if name == "build":
            p.add_argument("--out", metavar="DIR", help="the build folder (new; default motif-deploy-NAME-COMMIT)")
            p.add_argument("--dry-run", action="store_true", help="write the files, build nothing, record nothing")
            p.add_argument("--push", action="store_true", help="push the image; the tool never asks for a password")
            p.add_argument("--sign", action="store_true", help="after the push, run your signer ([deploy] sign_command; default cosign)")
    lst = dsub.add_parser("list", help="deployments recorded, newest first")
    lst.add_argument("--app", metavar="APPLICATION_ID")
    lst.add_argument("--limit", type=int, default=20)
    lst.add_argument("--json", action="store_true")
    ver = dsub.add_parser("verify", help="check the evidence of one deployment (SBOM, run, image label, signature)",
                          description="Exit 0 all checks that could run are ok, 7 one failed, 6 a signature is required and not proven.")
    ver.add_argument("deployment", metavar="ID", help="an id or a prefix of it")
    ver.add_argument("--app", metavar="APPLICATION_ID")
    ver.add_argument("--runtime", choices=("docker", "podman"))
    ver.add_argument("--config", metavar="FILE")
    ver.add_argument("--json", action="store_true")
    show = dsub.add_parser("show", help="one deployment")
    show.add_argument("--sbom", action="store_true", help="print the SBOM (CycloneDX JSON) of the deployment")
    show.add_argument("deployment", metavar="ID", help="an id or a prefix of it")
    show.add_argument("--app", metavar="APPLICATION_ID")
    show.add_argument("--json", action="store_true")


def _request(ns, build: bool):   # noqa: C901
    from motif_ai.runtime.deploy import service, source
    from motif_ai.runtime.config import ConfigError, load_config
    try:
        root = source.repo_root(os.path.abspath(ns.repo))
        cfg, _ = load_config(root, config_file=ns.config)
    except ConfigError as exc:
        raise DeployError(2, str(exc)) from None
    common = dict(
        ref=ns.ref, repo=root, target=ns.target, base_image=ns.base_image, registry=ns.registry, allow_files=ns.allow_file,
        allow_dirty_run=ns.allow_dirty_run, allow_unpinned=ns.allow_unpinned, application=ns.app, runtime=ns.runtime,
        dry_run=getattr(ns, "dry_run", False), push=getattr(ns, "push", False), sign=getattr(ns, "sign", False),
        configured_sign_command=cfg.deploy_sign_command, configured_sign_env=cfg.deploy_sign_env,
        configured_require_signature=cfg.deploy_require_signature, out=getattr(ns, "out", None),
        template=ns.template,
        cloud={k: v for k in ("azure_location", "azure_environment_id", "azure_key_vault") if (v := getattr(ns, k, None))},
        configured_cloud={k: v for k in ("azure_location", "azure_environment_id", "azure_key_vault")
                          if (v := getattr(cfg, "deploy_" + k))},
        configured_base_image=cfg.deploy_base_image, configured_registry=cfg.deploy_registry,
        configured_template=cfg.deploy_template, configured_allow_files=cfg.deploy_allow_files)
    runs = {r.partition("=")[0]: r.partition("=")[2] for r in ns.run if "=" in r}
    plain = [r for r in ns.run if "=" not in r]
    if len(plain) > 1:
        raise DeployError(2, "--run RUN is given more than once", "one RUN for all, or NAME=RUN for each service")
    if ns.path:
        if not ns.workflow or not plain:
            raise DeployError(2, "a single application needs --workflow ATTR and --run RUN")
        rel = os.path.relpath(os.path.realpath(os.path.abspath(ns.path)), os.path.realpath(root))
        if rel.startswith(".."):
            raise DeployError(2, f"{ns.path} is not inside the repository {root}")
        return service.Request(run=plain[0], path=rel.replace(os.sep, "/"), workflow=ns.workflow, name=ns.name, image=ns.image,
                               port=ns.port, env=ns.env, secrets=ns.secret, cpu=ns.cpu, memory=ns.memory, volume=ns.volume,
                               instances=ns.instances, **common)
    if not (ns.all or ns.service):
        raise DeployError(2, "name what to deploy: a PATH, or --all / --service NAME for [deploy.services]")
    if ns.env or ns.secret or ns.image or ns.name or ns.cpu or ns.memory or ns.volume or ns.instances != 1:
        raise DeployError(2, "--env, --secret, --image, --name, --cpu, --memory, --volume and --instances are for a single PATH", "set them per service in [deploy.services.NAME]")
    chosen = list(cfg.deploy_services) if ns.all else ns.service
    unknown = [n for n in chosen if n not in cfg.deploy_services]
    if unknown or not chosen:
        raise DeployError(2, "no such service in [deploy.services]: " + ", ".join(unknown or ["(none configured)"]))
    stray = sorted(set(runs) - set(chosen))
    if stray:
        raise DeployError(2, "--run names a service that is not deployed: " + ", ".join(stray))
    specs = []
    for name in chosen:
        e = cfg.deploy_services[name]
        peers = {}
        for callee, entry in dict(e.get("peers", {})).items():
            if set(entry) - {"url"} or not isinstance(entry.get("url"), str):
                raise DeployError(2, f"[deploy.services.{name}.peers.{callee}] takes url = \"...\" only")
            peers[callee] = entry["url"]
        try:
            specs.append(service.ServiceSpec(
                name=name, path=str(e.get("path", "")), workflow=str(e.get("workflow", "")),
                run=runs.get(name) or (plain[0] if plain else str(e.get("run", ""))), ref=e.get("ref"),
                port=e.get("port", 8000), env=list(e.get("env", [])), secrets=list(e.get("secrets", [])),
                calls=list(e.get("calls", [])), peers=peers, cpu=e.get("cpu"), memory=e.get("memory"),
                volume=e.get("volume"), instances=e.get("instances", 1)))
        except TypeError as exc:
            raise DeployError(2, f"[deploy.services.{name}]: {exc}") from None
    return service.Request(services=specs, **common)


def _show_plan(p: Dict[str, Any]) -> None:
    print(f"ref        {p['ref']} -> {p['commit'][:12]}")
    print(f"run        {p['run'][:12]}" + ("  (uncommitted changes; the image holds the commit)" if p["dirty_run"] else ""))
    print(f"service    {p['name']}  ({p['app']} --workflow {p['workflow']}, port {p['port']}, target {p['target']})")
    print(f"image      {p['image']}")
    print(f"base       {p['base_image']}")
    z = p.get("sizing")
    if z:
        mem = f", memory {z['memory']} ({z['memory_source']})" if z["memory"] else ", memory not asked for"
        print(f"size       cpu {z['cpu_limit']:g} ({z['cpu_source']})" + mem)
    print(f"context    {p['files']} files, {p['bytes']} bytes, {p['context_hash'][:16]}")
    names = [*p["env"], *p["secrets"]]
    print("passes     MOTIF_MCP_TOKEN" + "".join(f", {n}" for n in names) + "  (names only; values come from the environment at start)")
    for callee, peer in p.get("peers", {}).items():
        print(f"calls      {callee} at {peer['url']}" + ("" if not peer["default"] else "  (default address)"))
    for w in p["warnings"]:
        print(f"warning    {w}")


def run(ns) -> int:
    from motif_ai.cli.commands import CliError, _emit, _fmt_time
    cmd = ns.deploy_command
    from motif_ai.runtime.deploy import service
    if not cmd:
        ns.deploy_parser.print_help()
        return 2
    try:
        if cmd in ("plan", "build"):
            req = _request(ns, cmd == "build")
            res = service.build(req) if cmd == "build" else service.plan(req)
            data = {**res.plan.as_dict(), "status": res.status, "out": res.out, "deployment": res.deploy_id,
                    "deployments": res.deploy_ids, "image_digest": res.image_digest, "notes": res.notes,
                    "services": [p.as_dict() for p in res.plans]}
            if ns.json:
                _emit({"deploy": data})
                return 0
            for plan in res.plans:
                if len(res.plans) > 1:
                    print(f"--- {plan.name}")
                _show_plan(plan.as_dict())
            if cmd == "plan":
                print("files      " + ", ".join(res.notes) + ", plan.json")
                print("nothing was written")
            else:
                print(f"folder     {res.out}")
                print(f"status     {res.status}" + (f"  deployment {res.deploy_id}" if res.deploy_id else ""))
                for note in res.notes:
                    print(f"note       {note}")
            return 0
        from motif_ai.runtime.runstore import open_all
        if cmd == "verify":
            return _verify(ns)
        rows: List[Dict[str, Any]] = []
        for store in open_all(ns.app):
            try:
                if cmd == "list":
                    rows.extend(store.deployments(ns.limit))
                else:
                    found = store.deployment(ns.deployment)
                    if found:
                        rows.append(found)
            finally:
                store.close()
        rows.sort(key=lambda r: r["created_at"], reverse=True)
        if cmd == "show":
            if not rows:
                raise DeployError(2, f"no such deployment: {ns.deployment}", "motif-ai deploy list shows them")
            row = rows[0]
            row["plan"] = json.loads(row.pop("plan_json") or "{}")
            if ns.sbom:
                if not row.get("sbom_json"):
                    raise DeployError(2, "this deployment has no SBOM (it was made before M10f)")
                print(row["sbom_json"], end="")
                return 0
            row.pop("sbom_json", None)
            if ns.json:
                _emit({"deployment": row})
                return 0
            for key in ("deploy_id", "created_at", "status", "ref", "commit_id", "run_id", "target", "workflow", "image",
                        "image_digest", "base_image", "sbom_sha256", "signed", "signature_ref"):
                value = _fmt_time(row[key]) if key == "created_at" else row[key]
                print(f"{key:12} {value if value is not None else '-'}")
            return 0
        rows = rows[:ns.limit]
        if ns.json:
            for r in rows:
                r.pop("plan_json", None)
                r.pop("sbom_json", None)
            _emit({"deployments": rows})
            return 0
        if not rows:
            print("no deployments recorded")
        for r in rows:
            print(f"{r['deploy_id'][:12]}  {_fmt_time(r['created_at'])}  {r['status']:7}  {r['commit_id'][:12]}  "
                  f"run {r['run_id'][:8]}  {r['image'] or '-'}")
        return 0
    except DeployError as exc:
        raise CliError(str(exc), exc.code) from None


def _verify(ns) -> int:
    from motif_ai.cli.commands import CliError, _emit
    from motif_ai.runtime.config import ConfigError, load_config
    from motif_ai.runtime.deploy import service
    from motif_ai.runtime.runstore import open_all
    try:
        cfg, _ = load_config(os.getcwd(), config_file=ns.config)
    except ConfigError as exc:
        raise DeployError(2, str(exc)) from None
    found = None
    for store in open_all(ns.app):
        row = store.deployment(ns.deployment)
        if row:
            found = (store, row)
            break
        store.close()
    if not found:
        raise DeployError(2, f"no such deployment: {ns.deployment}", "motif-ai deploy list shows them")
    store, row = found
    try:
        require = cfg.deploy_require_signature == "on"
        checks = service.verify(row, store, cfg.deploy_verify_command, cfg.deploy_sign_env, require, ns.runtime)
    finally:
        store.close()
    failed = any(c["status"] == "fail" for c in checks)
    unproven = require and not any(c["check"] == "signature" and c["status"] == "ok" for c in checks)
    code = 7 if failed else 6 if unproven else 0
    if ns.json:
        _emit({"verify": {"deployment": row["deploy_id"], "checks": checks, "exit": code}})
    else:
        for c in checks:
            print(f"{c['status'].upper():8} {c['check']:12} {c['detail']}")
    if code and not ns.json:
        raise CliError("the evidence does not match" if failed else "[deploy] require_signature is on and no signature was proven", code)
    return code
