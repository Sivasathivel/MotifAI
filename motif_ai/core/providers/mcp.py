"""The hosted ``mcp`` tool: a remote MCP server that the *provider* calls for the model (OpenAI Responses).

``ToolSchema.hosted("mcp", server_label="docs", server_url="https://mcp.example.com/sse", require_approval="never",
authorization_env="DOCS_MCP_TOKEN")``, or the same as a table in a configuration file.  What is checked, before
anything is sent:

* ``server_label`` is a short token; ``server_url`` is ``https`` with a host, no user name or password, and (when the
  configuration lists ``llm.mcp_allowed_hosts``) a host that is on the list;
* ``require_approval`` must be given: ``"never"``, ``"always"`` or the provider's table.  There is no default.  A reply
  that asks for approval raises ``LLMError`` (nothing is approved for you), so ``"never"`` for the tools you trust;
* a token is never an option: ``authorization_env`` names the environment variable that holds it, read when the
  request is built and sent in the request body only, so it is in no event, error, repr or record of the options;
* other options are the provider's (``allowed_tools``, ``server_description``...) and pass through; ``headers`` and
  ``authorization`` are refused (they would put a secret in the options).
"""
from __future__ import annotations

import os
import re
import threading
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.parse import urlsplit

from motif_ai.core.exceptions import LLMError

_LABEL = re.compile(r"[A-Za-z0-9_-]{1,64}")
_ENV = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
_REFUSED = ("authorization", "headers")
_lock = threading.Lock()
_hosts: Optional[Tuple[str, ...]] = None


def set_allowed_hosts(hosts: Optional[Tuple[str, ...]]) -> None:
    """The hosts an MCP server may be on (the runtime sets them from ``llm.mcp_allowed_hosts``; ``None`` or empty:
    any ``https`` host)."""
    global _hosts
    with _lock:
        _hosts = tuple(h.lower() for h in hosts) if hosts else None


def allowed_hosts() -> Optional[Tuple[str, ...]]:
    return _hosts


def mcp_wire(options: Mapping[str, Any]) -> Dict[str, Any]:
    """The wire entry of an ``mcp`` tool, checked (see the module's docstring)."""
    for key in _REFUSED:
        if key in options:
            raise LLMError(f"an mcp tool takes no {key!r} option (it would keep a secret in the options): put the "
                           "token in an environment variable and name it with authorization_env")
    label, url = options.get("server_label"), options.get("server_url")
    if not (isinstance(label, str) and _LABEL.fullmatch(label)):
        raise LLMError("an mcp tool needs a server_label of letters, digits, '_' or '-' (up to 64)")
    if not isinstance(url, str):
        raise LLMError("an mcp tool needs a server_url")
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or not host or parts.username or parts.password:
        raise LLMError(f"the server_url of mcp tool {label!r} must be an https address with a host and no "
                       "user name or password")
    allowed = _hosts
    if allowed is not None and host not in allowed:
        raise LLMError(f"the host {host!r} of mcp tool {label!r} is not in llm.mcp_allowed_hosts "
                       f"({', '.join(allowed)})")
    if "require_approval" not in options:
        raise LLMError(f"mcp tool {label!r} needs require_approval ('never', 'always' or the provider's table): "
                       "there is no default, and an approval request is not answered for you")
    wire: Dict[str, Any] = {"type": "mcp", **{k: v for k, v in options.items() if k != "authorization_env"}}
    env = options.get("authorization_env")
    if env is not None:
        if not (isinstance(env, str) and _ENV.fullmatch(env)):
            raise LLMError("authorization_env is the name of an environment variable")
        token = os.environ.get(env)
        if not token:
            raise LLMError(f"mcp tool {label!r}: the environment variable {env} is not set")
        wire["authorization"] = token
    return wire
