"""The hosted ``mcp`` tool: a remote MCP server that the *provider* calls for the model (OpenAI Responses).

``ToolSchema.hosted("mcp", server_label="docs", server_url="https://mcp.example.com/sse", require_approval="never",
authorization_env="DOCS_MCP_TOKEN")``, or the same as a table in a configuration file.  What is checked, before
anything is sent:

* ``server_label`` is a short token; ``server_url`` is ``https`` with a host, no user name or password, and (when the
  configuration lists ``llm.mcp_allowed_hosts``) a host that is on the list;
* ``require_approval`` must be given: ``"never"``, ``"always"`` or the provider's table.  There is no default.  A reply
  that asks for approval comes back as a tool call named ``mcp:<server_label>.<tool>`` (see "Approvals" below);
* a token is never an option: ``authorization_env`` names the environment variable that holds it, read when the
  request is built and sent in the request body only, so it is in no event, error, repr or record of the options;
* other options are the provider's (``allowed_tools``, ``server_description``...) and pass through; ``headers`` and
  ``authorization`` are refused (they would put a secret in the options).

Approvals.  When the provider asks to approve a tool of a server (``require_approval`` other than ``"never"``), the
request is a tool call of the agent's loop: its name is ``mcp:<label>.<tool>`` (a ``:`` is not allowed in a function
name, so no tool of yours can be taken for one), its id carries the provider's request id behind ``APPROVAL_ID`` and
its arguments are the tool's.  It passes what any tool call passes (policy ``deny_tools``, ``--approve`` points, the
tool guardrails, the person asked through the run's interrupt) and runs nothing: the answer is the exact text
``APPROVED`` or any other text (a refusal and its reason), which goes back as ``mcp_approval_response``.  Only
``APPROVED`` approves.  Nothing decides on the developer's behalf: a request is approved by ``llm.mcp_auto_approve``
(``label.tool`` patterns, ``*`` and ``?``; none by default), or by a person; with neither (a run nobody can be asked
in) it is refused.  A request for a server the agent does not have, or one that is malformed, is refused or fails the
call.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import threading
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple
from urllib.parse import urlsplit

from motif_ai.core.exceptions import LLMError

_LABEL = re.compile(r"[A-Za-z0-9_-]{1,64}")
_ENV = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
_REFUSED = ("authorization", "headers")
_TOOL = re.compile(r"[A-Za-z0-9_.\-]{1,128}")
_REQUEST = re.compile(r"[A-Za-z0-9_\-]{1,128}")
_PATTERN = re.compile(r"[A-Za-z0-9_\-*?]{1,64}\.[A-Za-z0-9_.\-*?]{1,128}")
#: the id of the tool call that stands for a request to approve (the provider's id follows)
APPROVAL_ID = "mcp-approval:"
#: the one answer that approves
APPROVED = "approved"
_lock = threading.Lock()
_hosts: Optional[Tuple[str, ...]] = None
_approve: Tuple[str, ...] = ()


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


def set_auto_approve(patterns: Optional[Iterable[str]]) -> None:
    """The ``label.tool`` patterns whose approval requests are approved without asking (the runtime sets them from
    ``llm.mcp_auto_approve``; none: nobody is approved for).  A bad pattern is refused."""
    global _approve
    kept = tuple(patterns or ())
    for pattern in kept:
        if not (isinstance(pattern, str) and _PATTERN.fullmatch(pattern)):
            raise LLMError(f"llm.mcp_auto_approve: {pattern!r} is not a pattern 'server_label.tool' "
                           "(letters, digits, '_', '-', '.', and '*' or '?' as wildcards)")
    with _lock:
        _approve = kept


def is_approval(tool_name: str) -> bool:
    """Whether a tool call's name is that of a request to approve a hosted MCP tool."""
    return isinstance(tool_name, str) and tool_name.startswith("mcp:")


def approval_label(tool_name: str) -> str:
    """The server label of an approval call's name (``mcp:docs.search`` -> ``docs``)."""
    return tool_name[4:].partition(".")[0]


def auto_approved(tool_name: str) -> bool:
    """Whether ``llm.mcp_auto_approve`` approves the approval call ``mcp:<label>.<tool>``."""
    shown = tool_name[4:]
    return any(fnmatch.fnmatchcase(shown, pattern) for pattern in _approve)


def asks_approval(options: Mapping[str, Any]) -> bool:
    """Whether an ``mcp`` tool may ask to approve a call (``require_approval`` is anything but ``"never"``)."""
    return options.get("require_approval") != "never"


def approval_call(item: Mapping[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    """``(call id, name, arguments)`` of a provider's ``mcp_approval_request``; ``LLMError`` when it is not well
    formed, so that nothing is asked about (or approved) from a request that cannot be read."""
    rid, label, name = item.get("id"), item.get("server_label"), item.get("name")
    if not (isinstance(rid, str) and _REQUEST.fullmatch(rid) and isinstance(label, str) and _LABEL.fullmatch(label)
            and isinstance(name, str) and _TOOL.fullmatch(name)):
        raise LLMError("the provider sent a request to approve an MCP tool that is not well formed; it is not answered")
    raw = item.get("arguments")
    try:
        arguments = json.loads(raw) if isinstance(raw, str) and raw else (raw or {})
    except ValueError:
        arguments = None
    if not isinstance(arguments, dict):
        raise LLMError(f"the arguments of the approval request for {label}.{name} are not a JSON object; "
                       "it is not answered")
    return APPROVAL_ID + rid, f"mcp:{label}.{name}", arguments
