"""Descriptors for serverless containers: Cloud Run, Azure Container Apps and Knative (MOTIF-DEPLOY-SPEC §7, M10c).

The tool writes files; it never calls ``gcloud``, ``az`` or ``kubectl`` and holds no cloud credential.  What each platform
cannot express is said in the plan, never implied.  A variable is always a reference to a secret store entry (Secret Manager,
Key Vault, a Kubernetes Secret): the names the developer lists as ``env`` are passed the same way, so no value is ever written."""
from __future__ import annotations

import math
from typing import Dict, List, Optional

from motif_ai.runtime.deploy import manifests, sizing
from motif_ai.runtime.deploy.errors import DeployError
from motif_ai.runtime.deploy.names import check_azure_environment, check_azure_location, check_azure_vault, check_nfs_volume
from motif_ai.runtime.deploy.names import yaml_text as y
from motif_ai.runtime.deploy.targets import TOKEN_ENV, UID, Plan, Target, peer_prefix

_RUN_CPUS = (1, 2, 4, 6, 8)
_RUN_MEMORY_MIB = {1: 512, 2: 1024, 4: 2048, 6: 4096, 8: 4096}        # the least memory Cloud Run takes for that many CPUs
MAX_SECRET_NAME = 100


def secret_name(service: str, var: str) -> str:
    """The secret store entry of a variable of a service: ``front-model-api-key``."""
    return f"{service}-{var.lower().replace('_', '-')}"


def variables(plan: Plan) -> List[str]:
    """The variables the container reads from a secret store: its token, what it lists as ``secret`` and as ``env``."""
    return list(dict.fromkeys([TOKEN_ENV, *plan.secrets, *plan.env]))


def _check_names(plan: Plan) -> None:
    for var in variables(plan):
        if len(secret_name(plan.name, var)) > MAX_SECRET_NAME:
            raise DeployError(2, f"the secret name for {var} of {plan.name} is longer than {MAX_SECRET_NAME} characters", "use a shorter name")


def _mib_text(mib: float) -> str:
    return f"{int(mib // 1024)}Gi" if mib % 1024 == 0 else f"{int(math.ceil(mib))}Mi"


class _Cloud(Target):
    """What the three platforms share: an image from a registry, one instance, references to secrets."""

    needs_registry = True
    gaps = ""
    default_port_address = False

    @classmethod
    def check(cls, plan: Plan) -> None:
        _check_names(plan)
        if plan.instances > 1 and plan.volume:
            raise DeployError(2, f"{plan.name}: instances = {plan.instances} with a volume: two writers on one SQLite file corrupt it",
                              "one instance per volume, or no volume (the run history is then not shared)")

    @classmethod
    def warnings(cls, plan: Plan) -> List[str]:
        out = [cls.gaps] if cls.gaps else []
        if not plan.volume:
            out.append(f"{plan.name} has no volume: the run history and memory on /data are lost when the instance restarts "
                       "(set volume = ... to keep them)")
        if plan.instances > 1:
            out.append(f"{plan.name} runs {plan.instances} instances: each has its own run history, a conversation is not shared between them")
        return out


class CloudRunTarget(_Cloud):
    name = "cloudrun"
    gaps = ("Cloud Run cannot set a read-only root file system, dropped capabilities or no-new-privileges: the sandbox is the "
            f"platform's, and the container runs as user {UID} from the image")

    @classmethod
    def default_address(cls, plan: Plan) -> Optional[str]:
        return None                                        # the address of a service is known after it is deployed

    @classmethod
    def fit(cls, size: sizing.Sizing, plan: Plan, cpu_set: bool) -> sizing.Sizing:
        want = size.cpu_limit
        if cpu_set and want not in _RUN_CPUS:
            raise DeployError(2, f"{plan.name}: Cloud Run takes cpu of {', '.join(map(str, _RUN_CPUS))}, not {sizing.cpu_text(want)}")
        steps = [c for c in _RUN_CPUS if c >= want]
        if not steps:
            size.notes.append(f"the estimate is {sizing.cpu_text(want)} CPUs, more than one Cloud Run instance has (8): split the "
                              "workflow into services (several [deploy.services])")
            steps = [_RUN_CPUS[-1]]
        size.cpu_limit, size.cpu_request = float(steps[0]), None
        least = _RUN_MEMORY_MIB[steps[0]]
        if size.memory:
            if sizing.parse_memory_mib(size.memory) < least:
                raise DeployError(2, f"{plan.name}: Cloud Run needs at least {_mib_text(least)} with {steps[0]} CPU")
        else:
            size.memory, size.memory_source = _mib_text(least), "platform"
        return size

    @classmethod
    def check_volume(cls, value: str) -> str:
        return check_nfs_volume(value)

    def extra(self) -> Dict[str, str]:
        return {}

    @classmethod
    def group_files(cls, plans: List[Plan]) -> Dict[str, str]:
        out = {f"service.{p.name}.yaml": cls._service(p) for p in plans}
        out["DEPLOY.md"] = cls._notes(plans)
        return out

    @classmethod
    def _service(cls, p: Plan) -> str:
        s = p.sizing
        env = [f"            - name: {y(v)}\n              valueFrom: {{secretKeyRef: {{name: {y(secret_name(p.name, v))}, key: latest}}}}"
               for v in variables(p)]
        for callee, peer in p.peers.items():
            prefix = peer_prefix(callee)
            env.append(f"            - name: {y(prefix + '_URL')}\n              value: {y(str(peer['url']))}")
            env.append(f"            - name: {y(prefix + '_TOKEN')}\n              valueFrom: {{secretKeyRef: "
                       f"{{name: {y(secret_name(callee, TOKEN_ENV))}, key: latest}}}}")
        env.append(f"            - name: OTEL_SERVICE_NAME\n              value: {y(p.name)}")
        ingress = "internal-and-cloud-load-balancing" if p.callers else "all"
        mounts = ["            - {name: tmp, mountPath: /tmp}"] + (["            - {name: data, mountPath: /data}"] if p.volume else [])
        volumes = ["        - name: tmp", "          emptyDir: {medium: Memory, sizeLimit: 64Mi}"]
        if p.volume:
            host, _, path = p.volume.partition(":")
            volumes += ["        - name: data", f"          nfs: {{server: {y(host)}, path: {y(path)}, readOnly: false}}"]
        lines = [f"# generated by motif-ai deploy for {p.commit[:12]} (run {p.run_id[:12]}): do not edit, build again",
                 "apiVersion: serving.knative.dev/v1", "kind: Service", "metadata:", f"  name: {y(p.name)}",
                 "  labels: {app.kubernetes.io/managed-by: motif-ai-deploy}", "  annotations:",
                 f"    run.googleapis.com/ingress: {y(ingress)}", f"    ai.motif.commit: {y(p.commit)}", f"    ai.motif.run: {y(p.run_id)}",
                 "spec:", "  template:", "    metadata:", "      annotations:",
                 f"        autoscaling.knative.dev/minScale: {y(str(p.instances))}",
                 f"        autoscaling.knative.dev/maxScale: {y(str(p.instances))}",
                 "        run.googleapis.com/cpu-throttling: \"false\"          # the run store writer works between requests",
                 "        run.googleapis.com/execution-environment: gen2",
                 "    spec:", "      containers:", f"        - name: {y(p.name)}", f"          image: {y(p.image_ref)}",
                 f"          ports: [{{containerPort: {p.port}}}]", "          env:", *env,
                 "          resources:", f"            limits: {{cpu: {y(sizing.cpu_text(s.cpu_limit))}, memory: {y(s.memory)}}}",
                 f"          startupProbe: {{tcpSocket: {{port: {p.port}}}, periodSeconds: 5, failureThreshold: 24}}",
                 f"          livenessProbe: {{tcpSocket: {{port: {p.port}}}, periodSeconds: 20}}",
                 "          volumeMounts:", *mounts, "      volumes:", *volumes]
        return "\n".join(lines) + "\n"

    @classmethod
    def _notes(cls, plans: List[Plan]) -> str:
        lines = ["# Deploying with Cloud Run", "", "The tool wrote descriptors only: it never calls gcloud and holds no credential.", "",
                 "## 1. Create the secrets (the values are yours)", ""]
        for p in plans:
            for v in variables(p):
                lines.append(f"printf %s '<value>' | gcloud secrets create {secret_name(p.name, v)} --data-file=-")
        lines += ["", "Give each service's runtime service account `roles/secretmanager.secretAccessor` on its secrets (and on the token "
                  "secret of every service it calls).", "", "## 2. Deploy", ""]
        lines += [f"gcloud run services replace service.{p.name}.yaml --region <REGION>" for p in plans]
        called = [p for p in plans if p.callers]
        if called:
            lines += ["", "## 3. Callers", "",
                      "A service that others call has ingress `internal-and-cloud-load-balancing`. Cloud Run then asks callers for an "
                      "IAM identity token in the `Authorization` header, which is also where the MCP token goes. Decide how the "
                      "callers are let in (for example `gcloud run services add-iam-policy-binding NAME --member=... "
                      "--role=roles/run.invoker`); until you do, calls fail with 403. The MCP token is the only check the application "
                      "makes itself.", "", "Set each caller's address of a callee in `peers.CALLEE.url` (the callee's URL "
                      "printed by `gcloud run services describe`); the tool does not know it before the first deploy."]
        for p in plans:
            for w in p.warnings:
                lines.append(f"\n- {w}")
        return "\n".join(lines) + "\n"


class ContainerAppsTarget(_Cloud):
    name = "containerapps"
    gaps = ("Container Apps cannot set a read-only root file system, dropped capabilities or the user: the container runs as "
            f"user {UID} from the image")

    @classmethod
    def default_address(cls, plan: Plan) -> Optional[str]:
        return f"http://{plan.name}/sse"                     # inside the environment a service answers on its name

    @classmethod
    def fit(cls, size: sizing.Sizing, plan: Plan, cpu_set: bool) -> sizing.Sizing:
        want = size.cpu_limit
        if cpu_set and ((want * 4) % 1 != 0 or want > 4):
            raise DeployError(2, f"{plan.name}: Container Apps takes cpu in steps of 0.25 up to 4, not {sizing.cpu_text(want)}")
        cpu = max(0.25, math.ceil(want * 4) / 4)
        if cpu > 4:
            size.notes.append(f"the estimate is {sizing.cpu_text(want)} CPUs, more than one Container Apps replica has (4): split the "
                              "workflow into services (several [deploy.services])")
            cpu = 4.0
        size.cpu_limit, size.cpu_request = cpu, None
        if not size.memory:
            size.memory, size.memory_source = f"{sizing.cpu_text(cpu * 2)}Gi", "platform"     # the consumption plan pairs 1 CPU with 2 Gi
        return size

    @classmethod
    def settings_keys(cls) -> List[str]:
        return ["azure_location", "azure_environment_id", "azure_key_vault"]

    @classmethod
    def validators(cls) -> Dict[str, object]:
        return {"azure_location": check_azure_location, "azure_environment_id": check_azure_environment,
                "azure_key_vault": check_azure_vault}

    @classmethod
    def group_files(cls, plans: List[Plan]) -> Dict[str, str]:
        out = {f"containerapp.{p.name}.yaml": cls._app(p) for p in plans}
        out["DEPLOY.md"] = cls._notes(plans)
        return out

    @classmethod
    def _app(cls, p: Plan) -> str:
        s = p.sizing
        vault = p.cloud["azure_key_vault"]
        used = [(secret_name(p.name, v), v) for v in variables(p)]
        used += [(secret_name(c, TOKEN_ENV), peer_prefix(c) + "_TOKEN") for c in p.peers]
        secrets = [f"      - {{name: {y(n)}, keyVaultUrl: {y(vault + '/secrets/' + n)}, identity: system}}" for n in dict.fromkeys(n for n, _ in used)]
        env = [f"          - {{name: {y(v)}, secretRef: {y(secret_name(p.name, v))}}}" for v in variables(p)]
        for callee, peer in p.peers.items():
            prefix = peer_prefix(callee)
            env.append(f"          - {{name: {y(prefix + '_URL')}, value: {y(str(peer['url']))}}}")
            env.append(f"          - {{name: {y(prefix + '_TOKEN')}, secretRef: {y(secret_name(callee, TOKEN_ENV))}}}")
        env.append(f"          - {{name: OTEL_SERVICE_NAME, value: {y(p.name)}}}")
        data = (f"        - {{name: data, storageType: AzureFile, storageName: {y(p.volume)}}}" if p.volume
                else "        - {name: data, storageType: EmptyDir}")
        lines = [f"# generated by motif-ai deploy for {p.commit[:12]} (run {p.run_id[:12]}): do not edit, build again",
                 f"name: {y(p.name)}", "type: Microsoft.App/containerApps", f"location: {y(p.cloud['azure_location'])}",
                 "identity: {type: SystemAssigned}", "tags: {managed-by: motif-ai-deploy, " f"commit: {y(p.commit[:12])}" "}",
                 "properties:", f"  managedEnvironmentId: {y(p.cloud['azure_environment_id'])}", "  configuration:",
                 "    activeRevisionsMode: Single",
                 f"    ingress: {{external: {'false' if p.callers else 'true'}, targetPort: {p.port}, transport: http, allowInsecure: false}}",
                 "    secrets:", *secrets, "  template:", "    containers:", f"      - name: {y(p.name)}", f"        image: {y(p.image_ref)}",
                 f"        resources: {{cpu: {sizing.cpu_text(s.cpu_limit)}, memory: {y(s.memory)}}}",
                 "        env:", *[e[2:] for e in env],
                 "        probes:", f"          - {{type: Startup, tcpSocket: {{port: {p.port}}}, periodSeconds: 5, failureThreshold: 24}}",
                 f"          - {{type: Liveness, tcpSocket: {{port: {p.port}}}, periodSeconds: 20}}",
                 "        volumeMounts:", "          - {volumeName: tmp, mountPath: /tmp}", "          - {volumeName: data, mountPath: /data}",
                 f"    scale: {{minReplicas: {p.instances}, maxReplicas: {p.instances}}}", "    volumes:",
                 "        - {name: tmp, storageType: EmptyDir}", data]
        return "\n".join(lines) + "\n"

    @classmethod
    def _notes(cls, plans: List[Plan]) -> str:
        vault = plans[0].cloud["azure_key_vault"]
        lines = ["# Deploying with Azure Container Apps", "", "The tool wrote descriptors only: it never calls az and holds no credential.", "",
                 "## 1. Create the secrets in Key Vault (the values are yours)", ""]
        for p in plans:
            for v in variables(p):
                lines.append(f"az keyvault secret set --vault-name <VAULT> --name {secret_name(p.name, v)} --value '<value>'")
        lines += ["", f"Each app's system-assigned identity needs the *Key Vault Secrets User* role on {vault} (the apps get an identity "
                  "when they are created; assign the role, then restart the revision).", "", "## 2. Create the apps", ""]
        lines += [f"az containerapp create --resource-group <GROUP> --name {p.name} --yaml containerapp.{p.name}.yaml" for p in plans]
        for p in plans:
            for w in p.warnings:
                lines.append(f"\n- {w}")
        return "\n".join(lines) + "\n"


class KnativeTarget(_Cloud):
    name = "knative"
    gaps = ""

    @classmethod
    def default_address(cls, plan: Plan) -> Optional[str]:
        return f"http://{plan.name}/sse"                     # a cluster-local Knative service answers on its name

    @classmethod
    def fit(cls, size: sizing.Sizing, plan: Plan, cpu_set: bool) -> sizing.Sizing:
        return size

    @classmethod
    def check_volume(cls, value: str) -> str:
        from motif_ai.runtime.deploy.names import check_label
        return check_label(value, "the claim name")

    @classmethod
    def group_files(cls, plans: List[Plan]) -> Dict[str, str]:
        out = {f"service.{p.name}.yaml": cls._service(p) for p in plans}
        out["DEPLOY.md"] = cls._notes(plans)
        return out

    @classmethod
    def _service(cls, p: Plan) -> str:
        s = p.sizing
        secret = f"{p.name}-secrets"
        env = [f"            - name: {y(v)}\n              valueFrom: {{secretKeyRef: {{name: {y(secret)}, key: {y(v)}}}}}" for v in variables(p)]
        for callee, peer in p.peers.items():
            prefix = peer_prefix(callee)
            env.append(f"            - name: {y(prefix + '_URL')}\n              value: {y(str(peer['url']))}")
            env.append(f"            - name: {y(prefix + '_TOKEN')}\n              valueFrom: {{secretKeyRef: "
                       f"{{name: {y(callee + '-secrets')}, key: {y(TOKEN_ENV)}}}}}")
        env.append(f"            - name: OTEL_SERVICE_NAME\n              value: {y(p.name)}")
        res = [f"            requests: {{cpu: {y(sizing.millicores(s.cpu_request or s.cpu_limit))}}}",
               f"            limits: {{cpu: {y(sizing.cpu_text(s.cpu_limit))}" + (f", memory: {y(s.memory)}" if s.memory else "") + "}"]
        data = (f"        - name: data\n          persistentVolumeClaim: {{claimName: {y(p.volume)}}}" if p.volume
                else "        - {name: data, emptyDir: {}}")
        lines = [f"# generated by motif-ai deploy for {p.commit[:12]} (run {p.run_id[:12]}): do not edit, build again",
                 "apiVersion: serving.knative.dev/v1", "kind: Service", "metadata:", f"  name: {y(p.name)}", "  labels:",
                 "    app.kubernetes.io/managed-by: motif-ai-deploy"] + (["    networking.knative.dev/visibility: cluster-local"] if p.callers else []) + [
                 "  annotations:", f"    ai.motif.commit: {y(p.commit)}", f"    ai.motif.run: {y(p.run_id)}",
                 "spec:", "  template:", "    metadata:", "      annotations:",
                 f"        autoscaling.knative.dev/min-scale: {y(str(p.instances))}",
                 f"        autoscaling.knative.dev/max-scale: {y(str(p.instances))}",
                 "    spec:", "      containers:", f"        - name: {y(p.name)}", f"          image: {y(p.image_ref)}",
                 f"          ports: [{{containerPort: {p.port}}}]",
                 "          securityContext:", "            allowPrivilegeEscalation: false", "            readOnlyRootFilesystem: true",
                 f"            runAsNonRoot: true", f"            runAsUser: {UID}", "            capabilities: {drop: [ALL]}",
                 "            seccompProfile: {type: RuntimeDefault}", "          env:", *env, "          resources:", *res,
                 "          volumeMounts:", "            - {name: data, mountPath: /data}", "            - {name: tmp, mountPath: /tmp}",
                 "      volumes:", data, "        - {name: tmp, emptyDir: {}}"]
        return "\n".join(lines) + "\n"

    @classmethod
    def _notes(cls, plans: List[Plan]) -> str:
        lines = ["# Deploying with Knative", "", "The tool wrote descriptors only: it never calls kubectl and holds no credential.", "",
                 "## 1. Create the secrets (the values are yours)", ""]
        plain = [_secrets_plan(p) for p in plans]
        lines += ["```", manifests.secrets_text(plain).rstrip(), "```", "", "## 2. Deploy", ""]
        lines += [f"kubectl apply -f service.{p.name}.yaml" for p in plans]
        if any(p.volume for p in plans):
            lines += ["", "A volume needs the Knative features `kubernetes.podspec-persistent-volume-claim` and "
                      "`kubernetes.podspec-persistent-volume-write` enabled in `config-features`."]
        for p in plans:
            for w in p.warnings:
                lines.append(f"\n- {w}")
        return "\n".join(lines) + "\n"


def _secrets_plan(p: Plan) -> Plan:
    """The plan as ``secrets_text`` reads it here: every variable the container takes from the Secret."""
    import copy
    q = copy.copy(p)
    q.secrets, q.env = list(dict.fromkeys([*p.secrets, *p.env])), []
    return q


CLOUD_TARGETS = (CloudRunTarget, ContainerAppsTarget, KnativeTarget)
