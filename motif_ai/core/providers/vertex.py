"""Google Vertex AI, ``LLM(provider="vertex")``: the Gemini format at another address with OAuth (M7b-5b-2).

Vertex AI serves the same ``generateContent`` request and reply as the Gemini Developer API, so this is a
:class:`~motif_ai.core.providers.gemini.Gemini` that changes only what differs (nothing of the format is copied):

* the address: ``POST {host}/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:generateContent``
  (streaming ``:streamGenerateContent?alt=sse``).  The host is ``https://{location}-aiplatform.googleapis.com``,
  and ``https://aiplatform.googleapis.com`` for the location ``global``; ``endpoint=`` replaces it;
* **project and location are required and never guessed**: ``Vertex(project=, location=)`` or the environment
  ``GOOGLE_CLOUD_PROJECT`` / ``GOOGLE_CLOUD_LOCATION``; the project may also come from a service account key;
* the key is an OAuth access token in ``Authorization: Bearer``: ``api_key=`` (a token you obtained yourself)
  or, when none is given, the token of Application Default Credentials (``googlecreds``), fetched when a request
  is made, cached until shortly before it expires and shared by threads.

*Unverified (Google's pages we could read do not state them; RG-1 live check):* the exact publisher model path
for ``google`` models, ``?alt=sse`` for streaming, the host for ``global``, and that Vertex accepts
``responseJsonSchema`` and ``parametersJsonSchema`` as the Developer API does (if not, Vertex's
``responseSchema`` is the fallback).
"""
from __future__ import annotations

import os
import re
import threading
from typing import Any, Dict, Mapping, Optional

from motif_ai.core.exceptions import LLMError
from motif_ai.core.providers.credentials import CredentialSource
from motif_ai.core.providers.gemini import Gemini
from motif_ai.core.providers.googlecreds import GoogleCredentialChain

DEFAULT_VERSION = "v1"
_PART = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")


class VertexGemini(Gemini):
    name = "vertex"

    def __init__(self, project: Optional[str] = None, location: Optional[str] = None,
                 source: Optional[CredentialSource] = None, api_version: str = DEFAULT_VERSION,
                 environ: Optional[Mapping[str, str]] = None) -> None:
        super().__init__(api_version)
        if source is not None and not isinstance(source, CredentialSource):
            raise TypeError("source must be a CredentialSource that returns an access token")
        self._environ = os.environ if environ is None else environ
        self.project = project or self._environ.get("GOOGLE_CLOUD_PROJECT") or self._environ.get("GCLOUD_PROJECT")
        self.location = location or self._environ.get("GOOGLE_CLOUD_LOCATION")
        self._source = source
        self._lock = threading.Lock()

    def _chain(self) -> CredentialSource:
        if self._source is None:
            with self._lock:
                if self._source is None:
                    self._source = GoogleCredentialChain.default(self._environ)
        return self._source

    def _project(self) -> str:
        project = self.project
        if not project:
            chain = self._chain()
            project = chain.project() if isinstance(chain, GoogleCredentialChain) else None
        if not (project and _PART.match(project)):
            raise LLMError("Vertex AI needs a project: pass project=, or set GOOGLE_CLOUD_PROJECT"
                           + (f" (the value {project!r} is not a project id)" if project else ""))
        return project

    def _location(self) -> str:
        if not (self.location and _PART.match(self.location)):
            raise LLMError("Vertex AI needs a location such as 'us-central1' or 'global': pass location=, "
                           "or set GOOGLE_CLOUD_LOCATION")
        return self.location

    def default_endpoint(self) -> Optional[str]:
        location = self._location()
        return "https://aiplatform.googleapis.com" if location == "global" \
            else f"https://{location}-aiplatform.googleapis.com"

    def _base(self, llm: Any, method: str) -> str:
        return (f"{self._host(llm)}/{self.api_version}/projects/{self._project()}/locations/{self._location()}"
                f"/publishers/google/models/{self._model_id(llm)}:{method}")

    def upload_file(self, llm: Any, source: Any, purpose: Optional[str] = None) -> Any:
        raise LLMError("Vertex AI has no Files API in this format: put the file in Cloud Storage and pass its "
                       "gs:// address (MediaPart.from_url)")

    def delete_file(self, llm: Any, file_ref: str) -> None:
        raise LLMError("Vertex AI has no Files API in this format")

    def auth_headers(self, llm: Any) -> Dict[str, str]:
        token = llm.api_key or self._chain().get()
        return {"Authorization": f"Bearer {token}"}
