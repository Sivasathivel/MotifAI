"""What a build writes for a target: a base class, a derived class per target and a factory (design guideline).

Every target writes the same ``Dockerfile``; a target adds its own files.  Every value in a file passed a check in
:mod:`names` and is quoted again for the file's syntax; no file holds the value of a secret, only its name."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from motif_ai.runtime.deploy import sizing
from motif_ai.runtime.deploy.errors import DeployError
from motif_ai.runtime.deploy.names import sh, yaml_text

UID = 10001
DEFAULT_PORT = 8000
TOKEN_ENV = "MOTIF_MCP_TOKEN"
RESERVED_ENV = (TOKEN_ENV, "OTEL_SERVICE_NAME")


def peer_prefix(callee: str) -> str:
    """``MOTIF_PEER_BILLING`` for the service ``billing``: the variables ``..._URL`` and ``..._TOKEN`` of a caller."""
    return "MOTIF_PEER_" + callee.upper().replace("-", "_")


@dataclass
class Plan:
    """Everything a build needs, decided and checked before anything is written."""

    name: str
    ref: str
    commit: str
    run_id: str
    app: str                               # script path in the repository
    workflow: str
    port: int
    base_image: str
    image: str
    sdk: str
    install_sdk: bool                      # the SDK is not pinned in requirements.txt
    has_requirements: bool
    env: List[str] = field(default_factory=list)       # names passed to the container, no values
    secrets: List[str] = field(default_factory=list)   # names, passed the same way and named so in the plan
    dirty_run: bool = False
    target: str = "local"
    warnings: List[str] = field(default_factory=list)
    context_hash: str = ""
    files: int = 0
    total_bytes: int = 0
    runtime: Optional[str] = None          # docker | podman | None
    multi: bool = False                    # one of several services of a deployment
    calls: List[str] = field(default_factory=list)                 # services this one calls
    peers: Dict[str, Dict[str, object]] = field(default_factory=dict)   # callee -> {"url", "port", "token_var", "default"}
    callers: List[str] = field(default_factory=list)               # services that call this one
    image_digest: Optional[str] = None     # known after a push: manifests then name the image by digest
    sizing: Optional[Any] = None           # sizing.Sizing: CPU and memory asked for (None before it is made)
    instances: int = 1
    volume: Optional[str] = None           # the platform's name for the volume of /data (cloud targets)
    cloud: Dict[str, str] = field(default_factory=dict)    # settings a platform needs (Azure location, ...)
    commit_time: str = ""                  # the commit's own time (ISO 8601): what makes labels and the SBOM reproducible
    sbom: Optional[str] = None             # the CycloneDX text (sbom.py); not part of plan.json, which holds its hash
    sbom_sha256: Optional[str] = None

    @property
    def token_var(self) -> str:
        """The shell variable holding this service's access token (compose, ``run.sh``)."""
        return f"{self.name.upper().replace('-', '_')}_MCP_TOKEN" if self.multi else TOKEN_ENV

    @property
    def image_ref(self) -> str:
        """The image as a manifest names it: by digest once a push told it, else the tag."""
        if not self.image_digest:
            return self.image
        head, _, last = self.image.rpartition("/")
        return (head + "/" if head else "") + last.split(":")[0] + "@" + self.image_digest

    def labels(self) -> Dict[str, str]:
        out = {"ai.motif.commit": self.commit, "ai.motif.ref": self.ref, "ai.motif.run": self.run_id,
               "ai.motif.sdk": self.sdk, "ai.motif.context": self.context_hash,
               "org.opencontainers.image.revision": self.commit, "org.opencontainers.image.version": self.commit[:12],
               "org.opencontainers.image.title": self.name}
        if self.commit_time:
            out["org.opencontainers.image.created"] = self.commit_time
        if self.sbom_sha256:
            out["ai.motif.sbom"] = self.sbom_sha256
        if self.dirty_run:
            out["ai.motif.dirty_run"] = "true"
        return out

    def as_dict(self) -> dict:
        return {"name": self.name, "ref": self.ref, "commit": self.commit, "run": self.run_id, "app": self.app,
                "workflow": self.workflow, "port": self.port, "base_image": self.base_image, "image": self.image,
                "sdk": self.sdk, "target": self.target, "env": self.env, "secrets": self.secrets,
                "dirty_run": self.dirty_run, "warnings": self.warnings, "context_hash": self.context_hash,
                "files": self.files, "bytes": self.total_bytes, "calls": self.calls, "peers": self.peers,
                "callers": self.callers,
                "sizing": self.sizing.as_dict() if self.sizing is not None else None, "instances": self.instances,
                "volume": self.volume, "cloud": self.cloud, "sbom_sha256": self.sbom_sha256}


class Target:
    """The Dockerfile and what every target shares.  A derived class adds files in :meth:`extra`."""

    name = "local"
    needs_registry = False                 # the platform pulls the image from a registry

    def __init__(self, plan: Plan) -> None:
        self.plan = plan

    def files(self) -> Dict[str, str]:
        out = {"Dockerfile": self.dockerfile()}
        out.update(self.extra())
        return out

    def extra(self) -> Dict[str, str]:
        return {}

    @classmethod
    def group_files(cls, plans: List["Plan"]) -> Dict[str, str]:
        """The files of the whole deployment (all its services), written next to the services' folders."""
        return {}

    @classmethod
    def default_address(cls, plan: "Plan") -> Optional[str]:
        """Where other services reach this one when the developer sets no address; None: not known before it is deployed."""
        return f"http://{plan.name}:{plan.port}/sse"

    @classmethod
    def fit(cls, size: Any, plan: "Plan", cpu_set: bool) -> Any:
        """The sizing as this platform can express it (its steps and limits); notes say what had to change."""
        return size

    @classmethod
    def check(cls, plan: "Plan") -> None:
        """Refuse a plan this platform cannot run."""

    @classmethod
    def warnings(cls, plan: "Plan") -> List[str]:
        return []

    @classmethod
    def check_volume(cls, value: str) -> str:
        raise DeployError(2, f"volume is for the cloud targets (cloudrun, containerapps, knative), not {cls.name}",
                          "k8s and helm write a PersistentVolumeClaim, compose a named volume")

    @classmethod
    def settings_keys(cls) -> List[str]:
        """``[deploy]`` keys this platform needs (asked for in a terminal, named in CI)."""
        return []

    @classmethod
    def validators(cls) -> Dict[str, Any]:
        return {}

    def env_names(self) -> List[str]:
        names = [TOKEN_ENV]
        for name in [*self.plan.env, *self.plan.secrets]:
            if name not in names:
                names.append(name)
        return names

    def dockerfile(self) -> str:
        p = self.plan
        lines = [f"# generated by motif-ai deploy for {p.commit[:12]}; do not edit, build again", f"FROM {p.base_image}"]
        for key, value in p.labels().items():
            lines.append(f"LABEL {key}={json.dumps(value)}")
        lines.append("ENV MOTIF_AI_DATA_DIR=/data HOME=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 "
                     "PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1")
        lines.append("WORKDIR /app")
        if p.has_requirements:
            lines += ["COPY app/requirements.txt /app/requirements.txt", "RUN pip install --no-input -r /app/requirements.txt"]
        if p.install_sdk:
            lines.append(f"RUN pip install --no-input {json.dumps('motif-ai==' + p.sdk)}")
        lines += ["COPY app/ /app/",
                  f"RUN mkdir -p /data && chown {UID}:{UID} /data && chmod 0700 /data",
                  f"USER {UID}:{UID}", f"EXPOSE {p.port}",
                  "HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 CMD "
                  + json.dumps(["python", "-c", f"import socket; socket.create_connection(('127.0.0.1', {p.port}), 2).close()"]),
                  "ENTRYPOINT " + json.dumps(["motif-ai", "serve", p.app, "--workflow", p.workflow, "--transport", "sse",
                                               "--host", "0.0.0.0", "--port", str(p.port), "--token-env", TOKEN_ENV,
                                               "--ready-file", "/tmp/motif-ready"])]
        return "\n".join(lines) + "\n"


class LocalTarget(Target):
    """A Dockerfile and ``run.sh`` (a hardened ``docker run``/``podman run`` that passes names, never values)."""

    name = "local"

    def extra(self) -> Dict[str, str]:
        p = self.plan
        engine = p.runtime or "docker"
        parts = ["exec", engine, "run", "--rm", "--init", "--name", sh(p.name), "--read-only", "--tmpfs", "/tmp",
                 "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "-v", sh(f"{p.name}-data") + ":/data",
                 "-p", f"127.0.0.1:{p.port}:{p.port}"]
        if p.sizing is not None:                       # the runtime sizes its workers from the CPUs it finds
            parts += ["--cpus", sh(sizing.cpu_text(p.sizing.cpu_limit))]
            if p.sizing.memory:
                parts += ["--memory", sh(p.sizing.memory.replace("Gi", "g").replace("Mi", "m"))]
        for name in self.env_names():
            parts += ["-e", sh(name)]
        parts.append(sh(p.image))
        script = ["#!/bin/sh", f"# generated by motif-ai deploy for {p.commit[:12]}", "set -eu",
                  f': "${{{TOKEN_ENV}:?set {TOKEN_ENV}: the access token of the service}}"']
        for name in [*p.env, *p.secrets]:
            script.append(f': "${{{name}:?set {name}}}"')
        script.append(" ".join(parts))
        return {"run.sh": "\n".join(script) + "\n"}


class ComposeTarget(LocalTarget):
    """The local files (of a single service) and a ``compose.yaml`` of all the services."""

    name = "compose"

    def extra(self) -> Dict[str, str]:
        return {} if self.plan.multi else super().extra()

    @classmethod
    def group_files(cls, plans: List[Plan]) -> Dict[str, str]:
        y = yaml_text
        p0 = plans[0]
        lines = [f"# generated by motif-ai deploy for {p0.commit[:12]}" + (" and others" if p0.multi else ""), "services:"]
        for p in plans:
            lines += [f"  {p.name}:", f"    image: {y(p.image_ref)}", "    read_only: true", "    init: true",
                      "    restart: unless-stopped", "    cap_drop: [ALL]", "    security_opt: [\"no-new-privileges:true\"]",
                      "    tmpfs: [\"/tmp\"]", "    ports:", f"      - {y(f'127.0.0.1:{p.port}:{p.port}')}", "    environment:"]
            # a reference to a variable of the shell that runs compose, never a value
            lines.append(f"      {TOKEN_ENV}: {y('${' + p.token_var + ':?set ' + p.token_var + '}')}")
            for name in [*p.env, *p.secrets]:
                lines.append(f"      {name}: {y('${' + name + ':?set ' + name + '}')}")
            for callee, peer in p.peers.items():
                prefix = peer_prefix(callee)
                lines.append(f"      {prefix}_URL: {y(str(peer['url']))}")
                lines.append(f"      {prefix}_TOKEN: {y('${' + str(peer['token_var']) + ':?set ' + str(peer['token_var']) + '}')}")
            lines.append(f"      OTEL_SERVICE_NAME: {y(p.name)}")
            if p.sizing is not None:
                lines.append(f"    cpus: {y(sizing.cpu_text(p.sizing.cpu_limit))}")
                if p.sizing.memory:
                    lines.append(f"    mem_limit: {y(p.sizing.memory)}")
            lines += ["    volumes:", f"      - {y(f'{p.name}-data:/data')}"]
            if p.calls:
                lines += ["    depends_on:"] + [f"      - {y(c)}" for c in p.calls]
        lines += ["volumes:"] + [f"  {p.name}-data: {{}}" for p in plans]
        return {"compose.yaml": "\n".join(lines) + "\n"}


class K8sTarget(Target):
    """Dockerfile per service; plain manifests (deployment, service, pvc, network policy) and ``SECRETS.md``."""

    name = "k8s"

    @classmethod
    def group_files(cls, plans: List[Plan]) -> Dict[str, str]:
        from motif_ai.runtime.deploy import manifests
        out: Dict[str, str] = {}
        for p in plans:
            out.update(manifests.service_files(p))
        out["SECRETS.md"] = manifests.secrets_text(plans)
        return out


class HelmTarget(Target):
    """The same manifests as templates of a chart; image, port, storage and peer addresses are in ``values.yaml``."""

    name = "helm"

    @classmethod
    def group_files(cls, plans: List[Plan]) -> Dict[str, str]:
        from motif_ai.runtime.deploy import manifests
        y = yaml_text
        out: Dict[str, str] = {}
        for p in plans:
            for name, text in manifests.service_files(p, helm=True).items():
                out["templates/" + name] = text
        p0 = plans[0]
        out["Chart.yaml"] = "\n".join([f"# generated by motif-ai deploy for {p0.commit[:12]}", "apiVersion: v2",
                                       f"name: {y('motif-' + (p0.name if len(plans) == 1 else 'deployment'))}",
                                       "description: generated by motif-ai deploy", "type: application", 'version: "0.1.0"',
                                       f"appVersion: {y(p0.commit[:12])}"]) + "\n"
        values = ["# the values an operator may change; every other setting of the pods is in templates/", "services:"]
        for p in plans:
            values += [f"  {y(p.name)}:", f"    image: {y(p.image_ref)}", f"    port: {p.port}", '    storage: "1Gi"']
            if p.sizing is not None:
                values += [f"    cpuRequest: {y(sizing.millicores(p.sizing.cpu_request or p.sizing.cpu_limit))}",
                           f"    cpuLimit: {y(sizing.cpu_text(p.sizing.cpu_limit))}"]
                if p.sizing.memory:
                    values.append(f"    memory: {y(p.sizing.memory)}")
            if p.peers:
                values.append("    peers:")
                for callee, peer in p.peers.items():
                    values += [f"      {y(callee)}:", f"        url: {y(str(peer['url']))}"]
        out["values.yaml"] = "\n".join(values) + "\n"
        out["SECRETS.md"] = manifests.secrets_text(plans)
        return out


def _targets() -> Dict[str, Any]:
    from motif_ai.runtime.deploy import cloud
    return {t.name: t for t in (LocalTarget, ComposeTarget, K8sTarget, HelmTarget, *cloud.CLOUD_TARGETS)}


def names() -> List[str]:
    return sorted(_targets())


def target_class(name: str) -> Any:
    try:
        return _targets()[name]
    except KeyError:
        raise DeployError(2, f"unknown target {name!r}", "one of: " + ", ".join(names())) from None


def get_target(name: str, plan: Plan) -> Target:
    return target_class(name)(plan)
