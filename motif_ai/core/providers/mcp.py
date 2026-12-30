"""The hosted ``mcp`` tool: a remote MCP server (or a connector) that the *provider* calls for the model (OpenAI
Responses, Anthropic Messages, and any provider registered later).

``ToolSchema.hosted("mcp", server_label="docs", server_url="https://mcp.example.com/sse", require_approval="never",
authorization_env="DOCS_MCP_TOKEN")``, or the same as a table in a configuration file.  :func:`mcp_server` checks
the options once, whatever the provider, and gives a provider-neutral description (no secret in it) and the
credential; each provider turns that into its own wire form (:func:`mcp_wire` is OpenAI's; Anthropic's is in
``anthropic.py``; a provider of yours calls ``mcp_server`` from its ``hosted_wire``, so the checks cannot be skipped).
What is checked, before anything is sent:

* ``server_label`` is a short token; exactly one of ``server_url`` and ``connector_id`` is given.  A ``server_url`` is
  ``https`` with a host, no user name or password, and (when the configuration lists ``llm.mcp_allowed_hosts``) a host
  on the list.  A ``connector_id`` is ``connector_...`` and (when ``llm.mcp_allowed_connectors`` lists some) on the
  list; a connector needs a credential (OpenAI deprecates connector ids for models released after 2026-09-01);
* ``require_approval`` must be given: ``"never"``, ``"always"`` or the provider's table.  There is no default.  A reply
  that asks for approval comes back as a tool call named ``mcp:<server_label>.<tool>`` (see "Approvals" below).
  Anthropic cannot ask: there ``"never"`` is the one value (an acknowledgement; ``allowed_tools`` narrows the server);
* a credential is never an option.  ``authorization_env`` names the environment variable that holds it, or
  ``authorization_source`` names a source added with :func:`register_mcp_auth` (a vault, AgentOS, a workload identity;
  ``authorization_ref`` says which secret, never the secret).  It is read when the request is built, sent in the
  request body only, and is in no event, error, repr or record of the options;
* other options are the provider's (``allowed_tools``, ``server_description``...) and pass through; ``headers`` and
  ``authorization`` are refused (they would put a secret in the options).

Approvals.  When the provider asks to approve a tool of a server (``require_approval`` other than ``"never"``), the
request is a tool call of the agent's loop: its name is ``mcp:<label>.<tool>`` (a ``:`` is not allowed in a function
name, so no tool of yours can be taken for one), its id carries the provider's request id behind ``APPROVAL_ID`` and
its arguments are the tool's.  It passes what any tool call passes (policy ``deny_tools``, ``--approve`` points, the
tool guardrails, the person asked through the run's interrupt) and runs nothing: the answer is the exact text
``APPROVED`` or any other text (a refusal and its reason), which goes back as ``mcp_approval_response``.  Only
``APPROVED`` approves.  Nothing decides on the developer's behalf: a request is approved by ``llm.mcp_auto_approve``
(``label.tool`` patterns, ``*`` and ``?``; none by default), by the approver set with :func:`set_mcp_approver` (for
a policy that AgentOS or the enterprise enforces; it may also refuse), or by a person; with none of them (a run
nobody can be asked in) it is refused.  A request for a server the agent does not have, or one that is malformed, is refused or fails the
call.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import threading
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple
from urllib.parse import urlsplit

from motif_ai.core.exceptions import LLMError

_LABEL = re.compile(r"[A-Za-z0-9_-]{1,64}")
_ENV = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
_REFUSED = ("authorization", "headers")
_OWN = ("authorization_env", "authorization_source", "authorization_ref")
_CONNECTOR = re.compile(r"connector_[a-z0-9_]{1,64}")
_REF = re.compile(r"[A-Za-z0-9_.:/\-]{1,128}")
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
_connectors: Optional[Tuple[str, ...]] = None
_sources: Dict[str, Callable[[Mapping[str, Any]], Any]] = {}
_approver: Optional[Callable[[Mapping[str, Any]], Optional[bool]]] = None


def set_allowed_hosts(hosts: Optional[Tuple[str, ...]]) -> None:
    """The hosts an MCP server may be on (the runtime sets them from ``llm.mcp_allowed_hosts``; ``None`` or empty:
    any ``https`` host)."""
    global _hosts
    with _lock:
        _hosts = tuple(h.lower() for h in hosts) if hosts else None


def allowed_hosts() -> Optional[Tuple[str, ...]]:
    return _hosts


def set_allowed_connectors(connectors: Optional[Iterable[str]]) -> None:
    """The connector ids an ``mcp`` tool may name (the runtime sets them from ``llm.mcp_allowed_connectors``; ``None``
    or empty: any)."""
    global _connectors
    kept = tuple(connectors or ())
    for name in kept:
        if not (isinstance(name, str) and _CONNECTOR.fullmatch(name)):
            raise LLMError(f"llm.mcp_allowed_connectors: {name!r} is not a connector id (connector_ and letters, digits, '_')")
    with _lock:
        _connectors = kept or None


def register_mcp_auth(name: str, resolver: Callable[[Mapping[str, Any]], Any], *, replace: bool = False) -> None:
    """Add a source of the credential of an ``mcp`` tool, chosen with ``authorization_source="<name>"`` (and, when the
    source needs to be told which, ``authorization_ref="<reference>"``: a name, never a secret).  ``resolver(server)`` is
    called each time a request is built with the checked description of the server (see :func:`mcp_server`: label, url,
    connector_id, ref) and returns the credential: a token text for the built-in providers, anything a provider of yours
    understands.  It is used for that request only and is in no option, event, error, repr or record; a resolver that
    fails or returns nothing fails the request, and the error names the source, never what the resolver said.  A
    source of the same name is not replaced unless ``replace=True``.  ``"env"`` is the built-in
    (``authorization_env``)."""
    if not (isinstance(name, str) and _LABEL.fullmatch(name)) or name == "env" or not callable(resolver):
        raise ValueError("register_mcp_auth(name, resolver): a name of letters, digits, '_' or '-' (not 'env') and a function")
    with _lock:
        if name in _sources and not replace:
            raise ValueError(f"an mcp credential source named {name!r} exists (replace=True to change it)")
        _sources[name] = resolver


def set_mcp_approver(approver: Optional[Callable[[Mapping[str, Any]], Optional[bool]]]) -> None:
    """A function that decides requests to approve an MCP tool (``None`` removes it).  ``approver(request)`` gets
    ``{"server": label, "tool": name, "arguments": {...}, "agent": name}`` and returns ``True`` (approve), ``False``
    (refuse) or ``None`` (go on: ``llm.mcp_auto_approve``, then a person).  It runs after the policy and the check that
    the agent has the server, so it cannot approve what they refuse; the guardrails still run.  One that raises refuses."""
    global _approver
    if approver is not None and not callable(approver):
        raise ValueError("set_mcp_approver takes a function or None")
    with _lock:
        _approver = approver


def approver_says(server: str, tool: str, arguments: Mapping[str, Any], agent: str) -> Optional[bool]:
    """What the approver set by :func:`set_mcp_approver` says (``None`` without one, or when it does not decide)."""
    approver = _approver
    if approver is None:
        return None
    try:
        verdict = approver({"server": server, "tool": tool, "arguments": dict(arguments), "agent": agent})
    except Exception:                                    # nothing is approved by an approver that cannot answer
        return False
    return verdict if isinstance(verdict, bool) else None


def credential_text(credential: Any, label: str) -> str:
    """The credential as the token text the built-in providers send."""
    if not isinstance(credential, str):
        raise LLMError(f"mcp tool {label!r}: this provider takes a token text as the credential")
    return credential


def _credential(label: str, options: Mapping[str, Any], server: Mapping[str, Any]) -> Any:
    env, source, ref = options.get("authorization_env"), options.get("authorization_source"), options.get("authorization_ref")
    if env is not None and source is not None:
        raise LLMError(f"mcp tool {label!r}: give authorization_env or authorization_source, not both")
    if ref is not None and not (source is not None and isinstance(ref, str) and _REF.fullmatch(ref)):
        raise LLMError("authorization_ref names what an authorization_source needs (letters, digits and '_-.:/'); "
                       "it is not for a secret")
    if env is not None:
        if not (isinstance(env, str) and _ENV.fullmatch(env)):
            raise LLMError("authorization_env is the name of an environment variable")
        token = os.environ.get(env)
        if not token:
            raise LLMError(f"mcp tool {label!r}: the environment variable {env} is not set")
        return token
    if source is None:
        return None
    resolver = _sources.get(source) if isinstance(source, str) else None
    if resolver is None:
        raise LLMError(f"mcp tool {label!r}: no credential source {source!r} is registered (register_mcp_auth)")
    try:
        credential = resolver({**server, "ref": ref})
    except Exception:
        raise LLMError(f"mcp tool {label!r}: the credential source {source!r} failed") from None
    if credential is None or credential == "":
        raise LLMError(f"mcp tool {label!r}: the credential source {source!r} gave no credential")
    return credential


def mcp_server(options: Mapping[str, Any]) -> Tuple[Dict[str, Any], Any]:
    """The checked, provider-neutral description of an ``mcp`` tool and its credential (see the module's docstring),
    for a provider to put in its own wire form.  The description holds no secret: ``label``, ``url`` (https, on the
    allowed hosts) or ``connector_id`` (on the allowed connectors), ``require_approval``, ``allowed_tools`` (the names, when
    the option is a list or ``{"tool_names": [...]}``) and ``options`` (the provider's own others).  The credential is
    separate (``None`` when the tool has none); a connector needs one."""
    for key in _REFUSED:
        if key in options:
            raise LLMError(f"an mcp tool takes no {key!r} option (it would keep a secret in the options): put the "
                           "token in an environment variable and name it with authorization_env, or give an "
                           "authorization_source")
    label, url, connector = options.get("server_label"), options.get("server_url"), options.get("connector_id")
    if not (isinstance(label, str) and _LABEL.fullmatch(label)):
        raise LLMError("an mcp tool needs a server_label of letters, digits, '_' or '-' (up to 64)")
    if (url is None) == (connector is None):
        raise LLMError(f"mcp tool {label!r} needs exactly one of server_url or connector_id")
    if url is not None:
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
    else:
        if not (isinstance(connector, str) and _CONNECTOR.fullmatch(connector)):
            raise LLMError(f"the connector_id of mcp tool {label!r} is 'connector_' and letters, digits or '_'")
        connectors = _connectors
        if connectors is not None and connector not in connectors:
            raise LLMError(f"the connector {connector!r} of mcp tool {label!r} is not in llm.mcp_allowed_connectors "
                           f"({', '.join(connectors)})")
    if "require_approval" not in options:
        raise LLMError(f"mcp tool {label!r} needs require_approval ('never', 'always' or the provider's table): "
                       "there is no default, and an approval request is not answered for you")
    tools = options.get("allowed_tools")
    if isinstance(tools, Mapping):
        tools = tools.get("tool_names")
    names = list(tools) if isinstance(tools, (list, tuple)) and all(isinstance(t, str) for t in tools) else None
    taken = ("server_label", "server_url", "connector_id", "require_approval", "allowed_tools",
             "authorization_env", "authorization_source", "authorization_ref")
    server = {"label": label, "url": url, "connector_id": connector, "require_approval": options["require_approval"],
              "allowed_tools": names, "options": {k: v for k, v in options.items() if k not in taken}}
    credential = _credential(label, options, server)
    if connector is not None and credential is None:
        raise LLMError(f"mcp tool {label!r}: a connector needs a credential (authorization_env or an "
                       "authorization_source)")
    return server, credential


def mcp_wire(options: Mapping[str, Any]) -> Dict[str, Any]:
    """The wire entry of an ``mcp`` tool for OpenAI's Responses API, checked (see the module's docstring)."""
    _, credential = mcp_server(options)
    wire: Dict[str, Any] = {"type": "mcp", **{k: v for k, v in options.items() if k not in _OWN}}
    if credential is not None:
        wire["authorization"] = credential_text(credential, options["server_label"])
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
