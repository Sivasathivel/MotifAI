"""The software bill of materials of a service: CycloneDX 1.5 JSON, from facts the tool already holds (MOTIF-DEPLOY-SPEC §17).

It lists what the repository pins (``requirements.txt`` with its hashes), the SDK, the base image by digest and the commit.  It
needs no scanner and no network, and the same commit gives the same bytes (the time is the commit's, the serial number is
derived from the context hash).  It does not list the operating system packages of the base image: that list belongs to whoever
builds the base image, and the SBOM names the base by its digest."""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from motif_ai.runtime.deploy import deps
from motif_ai.runtime.deploy.targets import Plan

SPEC_VERSION = "1.5"


def _oci(base_image: str) -> Dict[str, str]:
    name, _, digest = base_image.partition("@")
    short = name.rsplit("/", 1)[-1].split(":")[0]
    return {"purl": f"pkg:oci/{quote(short)}@{quote(digest, safe='')}?repository_url={quote(name, safe='/:')}",
            "name": name, "digest": digest}


def build(plan: Plan, requirements: Optional[str]) -> str:
    """The SBOM as JSON text (sorted keys, two spaces): the hash of this text is what the image label and the store keep."""
    pins = deps.parse_pins(requirements)
    components: List[Dict[str, Any]] = []
    refs: List[str] = []
    for name, version, hashes in pins:
        ref = f"pkg:pypi/{name}@{version}"
        item: Dict[str, Any] = {"type": "library", "bom-ref": ref, "name": name, "version": version, "purl": ref, "scope": "required"}
        if hashes:
            item["hashes"] = [{"alg": "SHA-256", "content": h} for h in hashes]
        components.append(item)
        refs.append(ref)
    if plan.install_sdk:
        ref = f"pkg:pypi/motif-ai@{plan.sdk}"
        components.append({"type": "library", "bom-ref": ref, "name": "motif-ai", "version": plan.sdk, "purl": ref, "scope": "required"})
        refs.append(ref)
    base = _oci(plan.base_image)
    components.append({"type": "container", "bom-ref": "base-image", "name": base["name"], "version": base["digest"],
                       "purl": base["purl"], "hashes": [{"alg": "SHA-256", "content": base["digest"].split(":", 1)[-1]}]})
    refs.append("base-image")
    serial = uuid.uuid5(uuid.NAMESPACE_URL, f"motif-ai-deploy:{plan.commit}:{plan.context_hash}")
    props = [{"name": "ai.motif.commit", "value": plan.commit}, {"name": "ai.motif.run", "value": plan.run_id},
             {"name": "ai.motif.ref", "value": plan.ref}, {"name": "ai.motif.context", "value": plan.context_hash}]
    unpinned = [w for w in plan.warnings if "not pinned" in w]
    if unpinned:
        props.append({"name": "ai.motif.unpinned", "value": "true"})
    doc = {"bomFormat": "CycloneDX", "specVersion": SPEC_VERSION, "serialNumber": f"urn:uuid:{serial}", "version": 1,
           "metadata": {"timestamp": re.sub(r"\+00:00$", "Z", plan.commit_time) or None,
                        "tools": {"components": [{"type": "application", "name": "motif-ai", "version": plan.sdk}]},
                        "component": {"type": "application", "bom-ref": "app", "name": plan.name, "version": plan.commit[:12],
                                      "properties": props}},
           "components": components, "dependencies": [{"ref": "app", "dependsOn": refs}]}
    if doc["metadata"]["timestamp"] is None:
        del doc["metadata"]["timestamp"]
    return json.dumps(doc, indent=2, sort_keys=True) + "\n"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
