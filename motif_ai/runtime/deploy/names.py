"""The names the deploy tool puts into files and commands, checked first (MOTIF-DEPLOY-SPEC §11, SEC-DEP-04).

Every value that reaches a generated file or a subprocess argument passes one of these; a value that does not match is an
error, never quoted into shape.  :func:`yaml_text` and :func:`sh` quote what is left, so a name is safe in both ways."""
from __future__ import annotations

import json
import re
import shlex
from typing import Any

from motif_ai.runtime.deploy.errors import DeployError

_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/@^~+-]{0,199}")
_ATTR = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,99}")
_ENV = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_PATH_PART = re.compile(r"[A-Za-z0-9._-]+")
_REGISTRY = re.compile(r"[a-z0-9](?:[a-z0-9.-]{0,252})(?::[0-9]{1,5})?(?:/[a-z0-9](?:[a-z0-9._-]{0,100}))*")
_IMAGE = re.compile(r"[a-z0-9](?:[a-z0-9._-]{0,100})(?:/[a-z0-9](?:[a-z0-9._-]{0,100}))*(?::[A-Za-z0-9_][A-Za-z0-9._-]{0,127})?")
_BASE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}@sha256:[0-9a-f]{64}")


def check_ref(ref: str) -> str:
    """A branch, tag or commit: letters, digits and ``._/@^~+-``, not starting with ``-``, no ``..``."""
    if not (isinstance(ref, str) and _REF.fullmatch(ref)) or ".." in ref or "@{" in ref or ref.endswith(("/", ".lock")):
        raise DeployError(2, f"{ref!r} is not a usable git ref", "name a branch, a tag or a commit")
    return ref


def check_attr(attr: str) -> str:
    if not (isinstance(attr, str) and _ATTR.fullmatch(attr)):
        raise DeployError(2, f"--workflow {attr!r} is not a name defined by the script", "give the name of make(session) or the Workflow")
    return attr


def check_env_name(name: str) -> str:
    if not (isinstance(name, str) and _ENV.fullmatch(name)):
        raise DeployError(2, f"{name!r} is not an environment variable name", "letters, digits and '_' only, not starting with a digit")
    return name


def check_label(name: str, what: str = "name") -> str:
    """A DNS label (container and service names)."""
    if not (isinstance(name, str) and _LABEL.fullmatch(name)):
        raise DeployError(2, f"{what} {name!r} is not a DNS label", "lower-case letters, digits and '-', up to 63, not starting or ending with '-'")
    return name


def check_app_path(path: str) -> str:
    """The script of the application, relative to the repository root: a ``.py`` file, no ``..``, no absolute path."""
    parts = path.split("/") if isinstance(path, str) else []
    if (not parts or path.startswith("/") or "\\" in path or not path.endswith(".py")
            or any(p in ("", ".", "..") or not _PATH_PART.fullmatch(p) for p in parts)):
        raise DeployError(2, f"{path!r} is not a path of a .py file inside the repository",
                          "give the script relative to the repository root, e.g. agents/app.py")
    return path


def check_registry(prefix: str) -> str:
    if not (isinstance(prefix, str) and _REGISTRY.fullmatch(prefix)) or prefix.endswith(("/", ".")) or ".." in prefix:
        raise DeployError(2, f"{prefix!r} is not a registry prefix", "e.g. registry.example.com/team (lower case, no scheme)")
    return prefix


def check_image(name: str) -> str:
    if not (isinstance(name, str) and _IMAGE.fullmatch(name)) or ".." in name or "//" in name:
        raise DeployError(2, f"{name!r} is not an image name", "e.g. registry.example.com/team/app:1.2 (lower case)")
    return name


def check_base_image(ref: str) -> str:
    """A base image reference **with a digest**: a tag moves, a digest does not."""
    if not isinstance(ref, str) or not ref.strip():
        raise DeployError(2, "the base image is empty", "give it as NAME@sha256:DIGEST")
    if not _BASE.fullmatch(ref):
        if "@sha256:" not in ref:
            raise DeployError(6, f"the base image {ref!r} has no digest (a tag can move)",
                              "pin it: NAME@sha256:DIGEST (docker buildx imagetools inspect NAME, or `podman image inspect --format '{{.Digest}}' NAME`)")
        raise DeployError(2, f"{ref!r} is not a base image reference", "NAME@sha256:<64 hex digits>, lower or upper case name, no scheme")
    return ref


def check_port(port: Any) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise DeployError(2, f"--port {port!r} is not a port", "1 to 65535")
    return port


def yaml_text(value: str) -> str:
    """A string as a YAML scalar: a JSON string is a valid double-quoted YAML scalar, whatever it holds."""
    return json.dumps(value, ensure_ascii=True)


def sh(value: str) -> str:
    """A string as one shell word."""
    return shlex.quote(value)


def slug(text: str, fallback: str = "app") -> str:
    """A DNS label made from free text (a script's file name)."""
    out = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40].strip("-")
    return out or fallback


def check_peer_url(url: str) -> str:
    """The address a service calls another at, when the developer sets it: ``https``, or ``http`` for a host inside the
    platform (no dot, ``.svc``, ``.svc.cluster.local``); no user name, password, query or fragment (a token does not
    belong in an address)."""
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(url)
        host, _ = parts.hostname, parts.port
    except ValueError:
        raise DeployError(2, f"{url!r} is not an address", "e.g. https://billing.internal.example.com/sse") from None
    inside = bool(host) and ("." not in host or host.endswith((".svc", ".svc.cluster.local")))
    if (not isinstance(url, str) or not host or parts.scheme not in ("http", "https") or parts.username or parts.password
            or parts.query or parts.fragment or any(c.isspace() or ord(c) < 32 for c in url) or len(url) > 300):
        raise DeployError(2, f"{url!r} is not an address a service may call", "https://HOST[:PORT]/PATH, no user name, password or query")
    if parts.scheme == "http" and not inside:
        raise DeployError(6, f"{url!r} sends the token over plain http outside the platform", "use https, or a service name inside the platform")
    return url


def check_dir_path(path: str, what: str = "folder") -> str:
    """A folder of the repository, relative: no ``..``, no absolute path, no odd characters."""
    parts = path.split("/") if isinstance(path, str) else []
    if (not parts or path.startswith("/") or "\\" in path
            or any(p in ("", ".", "..") or not _PATH_PART.fullmatch(p) for p in parts)):
        raise DeployError(2, f"{path!r} is not a {what} inside the repository", "give it relative to the repository root, e.g. deploy/templates")
    return path


_NFS = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]{0,252}):/[A-Za-z0-9._/-]{0,200}")
_AZ_LOCATION = re.compile(r"[a-z0-9]{2,40}")
_AZ_ENV = re.compile(r"/subscriptions/[0-9A-Fa-f-]{36}/resourceGroups/[A-Za-z0-9._()-]{1,90}/providers/Microsoft\.App/managedEnvironments/[A-Za-z0-9-]{1,60}")
_AZ_VAULT = re.compile(r"https://[a-z0-9][a-z0-9-]{1,22}[a-z0-9]\.vault\.[a-z.]{4,40}")


def check_nfs_volume(value: str) -> str:
    """A Cloud Run volume: an NFS export ``HOST:/PATH`` (object-storage mounts have no file locking: not for SQLite)."""
    if not isinstance(value, str) or not _NFS.fullmatch(value) or ".." in value or "//" in value:
        raise DeployError(2, f"volume {value!r} is not an NFS export", "HOST:/PATH, e.g. 10.0.0.2:/motif-data")
    return value


def check_azure_location(value: str) -> str:
    if not isinstance(value, str) or not _AZ_LOCATION.fullmatch(value):
        raise DeployError(2, f"{value!r} is not an Azure location", "e.g. westeurope")
    return value


def check_azure_environment(value: str) -> str:
    if not isinstance(value, str) or not _AZ_ENV.fullmatch(value):
        raise DeployError(2, f"{value!r} is not the id of a Container Apps environment",
                          "/subscriptions/ID/resourceGroups/NAME/providers/Microsoft.App/managedEnvironments/NAME")
    return value


def check_azure_vault(value: str) -> str:
    if not isinstance(value, str) or not _AZ_VAULT.fullmatch(value):
        raise DeployError(2, f"{value!r} is not a Key Vault address", "https://NAME.vault.azure.net")
    return value
