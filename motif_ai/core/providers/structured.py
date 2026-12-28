"""Structured output (FR-PRV-02): ``send(..., schema=Model)`` returns a validated object.

``schema`` is a Pydantic v2 model class or a JSON Schema ``dict``.  The model is asked for the
object natively where the provider has a JSON-schema mode (``response_format`` for OpenAI Chat, ``text.format`` for
Responses), and the reply is always validated here: a native mode is a request, not a guarantee.

With memory on, the agent's state block cannot trail a JSON reply, so the schema gets one more
optional property, ``_motif_state`` (the same object the ``<motif_state>`` block holds).  The LLM layer
moves it into a block before the memory reads the reply, and the object the caller gets has no such key.

Validation: a Pydantic model validates with Pydantic; a ``dict`` with ``jsonschema`` when it is
installed, and without it an error says so -- a schema is never silently unchecked.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Set, Tuple

from motif_ai.core.exceptions import LLMError, StructuredOutputError
from motif_ai.core.providers.base import STATE_KEY, StructuredRequest

_FENCE = re.compile(r"\A\s*```[A-Za-z]*\s*(.*?)\s*```\s*\Z", re.DOTALL)


@dataclass
class Compiled:
    """A schema ready to use: what to ask for, and how to check and build the answer."""

    name: str
    schema: Dict[str, Any]
    validate: Callable[[Any], Any]            # object -> the value for ``Message.parsed``; raises ValueError

    def request(self, with_state: bool) -> StructuredRequest:
        schema = self.schema
        if with_state:
            schema = json.loads(json.dumps(schema))
            props = schema.setdefault("properties", {})
            props.setdefault(STATE_KEY, {"type": "object", "description":
                                         "your state block (what you would put in <motif_state>)"})
        return StructuredRequest(self.name, schema, with_state)


def compile_schema(schema: Any) -> Compiled:
    if hasattr(schema, "model_json_schema") and hasattr(schema, "model_validate"):    # Pydantic v2
        def check_model(obj: Any) -> Any:
            try:
                return schema.model_validate(obj)
            except Exception as exc:                                       # noqa: BLE001
                raise ValueError(str(exc)) from None
        return Compiled(_name(schema.__name__), schema.model_json_schema(), check_model)
    if isinstance(schema, dict):
        try:
            import jsonschema
        except ImportError:
            raise StructuredOutputError(
                "a JSON Schema dict needs the 'jsonschema' package to be checked (pip install "
                "jsonschema), or pass a Pydantic model; a schema is never left unchecked") from None
        try:
            jsonschema.Draft202012Validator.check_schema(schema)
        except jsonschema.SchemaError as exc:
            raise StructuredOutputError(f"the schema is not a valid JSON Schema: {exc.message}") from exc
        validator = jsonschema.Draft202012Validator(schema)

        def check_dict(obj: Any) -> Any:
            errors = sorted(validator.iter_errors(obj), key=lambda e: list(e.path))
            if errors:
                raise ValueError("; ".join(
                    f"{'/'.join(str(p) for p in e.path) or '(root)'}: {e.message}" for e in errors[:5]))
            return obj
        return Compiled(_name(str(schema.get("title") or "reply")), schema, check_dict)
    raise StructuredOutputError(
        f"schema must be a Pydantic model class or a JSON Schema dict, got {type(schema).__name__}")


def _name(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", raw)[:64] or "reply"


def load_object(text: str) -> Any:
    """The JSON value in a reply: the whole text, a fenced block, or the first object in it."""
    body = (text or "").strip()
    fenced = _FENCE.match(body)
    if fenced:
        body = fenced.group(1)
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        start = body.find("{")
        if start < 0:
            raise
        value, _ = json.JSONDecoder().raw_decode(body[start:])
        return value


def move_state_to_block(text: str) -> str:
    """``{"a": 1, "_motif_state": {...}}`` -> ``{"a": 1}<motif_state>{...}</motif_state>``.  A reply
    that is not an object with that key is returned as it is (the memory then finds no block and
    stores a provisional note, as for any reply without one)."""
    try:
        obj = load_object(text)
    except (json.JSONDecodeError, ValueError):
        return text
    if not isinstance(obj, dict) or STATE_KEY not in obj:
        return text
    state = obj.pop(STATE_KEY)
    from motif_ai.core.state_protocol import CLOSE_TAG, OPEN_TAG
    return json.dumps(obj) + OPEN_TAG + json.dumps(state) + CLOSE_TAG


def parse_reply(compiled: Compiled, text: str) -> Tuple[Optional[Any], str]:
    """``(value, "")`` for a good reply, ``(None, what was wrong)`` otherwise."""
    try:
        obj = load_object(text)
    except (json.JSONDecodeError, ValueError) as exc:
        return None, f"the reply is not valid JSON ({exc})"
    if isinstance(obj, dict):
        obj.pop(STATE_KEY, None)
    try:
        return compiled.validate(obj), ""
    except ValueError as exc:
        return None, f"the object does not match the schema: {exc}"


# -- helpers shared by the adapters that send a schema in a native structured mode -----------------

def has_ref_cycle(defs: Mapping[str, Any]) -> bool:
    """``True`` when the ``$defs`` refer to each other in a loop (a recursive schema)."""
    def refs(node: Any) -> Set[str]:
        found: Set[str] = set()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                found.add(ref.rsplit("/", 1)[-1])
            for value in node.values():
                found |= refs(value)
        elif isinstance(node, list):
            for value in node:
                found |= refs(value)
        return found
    graph = {name: refs(body) for name, body in defs.items()}
    state: Dict[str, int] = {}

    def visit(name: str) -> bool:
        if state.get(name) == 1:
            return True
        if state.get(name) == 2 or name not in graph:
            return False
        state[name] = 1
        if any(visit(n) for n in graph[name]):
            return True
        state[name] = 2
        return False
    return any(visit(n) for n in graph)


def state_as_text(schema: Mapping[str, Any]) -> Dict[str, Any]:
    """The schema with the memory-state property (a free-form object, which the native mode cannot say)
    asked for as JSON text."""
    out = copy.deepcopy(dict(schema))
    props = out.get("properties")
    if isinstance(props, dict) and STATE_KEY in props:
        props[STATE_KEY] = {"type": "string", "description":
                            "the agent's state object, written as JSON text"}
    return out


def state_as_object(text: str) -> str:
    """The reply text with a ``_motif_state`` that arrived as JSON text turned back into an object."""
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and isinstance(obj.get(STATE_KEY), str):
            obj[STATE_KEY] = json.loads(obj[STATE_KEY])
            return json.dumps(obj)
    except ValueError:
        pass
    return text


def inline_refs(schema: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """A copy of ``schema`` with every local ``$ref`` (``#/$defs/X``, ``#/definitions/X``) replaced by
    the definition it names and the definitions dropped, or ``None`` when that is impossible (a
    recursive schema, a reference that is not local or not found)."""
    root = copy.deepcopy(dict(schema))
    defs = {**(root.pop("definitions", None) or {}), **(root.pop("$defs", None) or {})}
    if has_ref_cycle(defs):
        return None

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str):
            name = ref.rsplit("/", 1)[-1]
            if not ref.startswith(("#/$defs/", "#/definitions/")) or name not in defs:
                raise KeyError(ref)
            rest = {k: walk(v) for k, v in node.items() if k != "$ref"}
            return {**walk(defs[name]), **rest}
        return {k: walk(v) for k, v in node.items()}
    try:
        return walk(root)
    except KeyError:
        return None


# keywords the native structured mode rejects; validation here is authoritative, so dropping them
# from the copy that is sent loses nothing
_DROP = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "not",
         "nullable", "$schema", "examples", "uniqueItems", "maxItems", "contains"}


class _Inexpressible(Exception):
    """The schema cannot be sent to the native structured mode."""


def native_schema(schema: Mapping[str, Any], also_drop: Iterable[str] = ()) -> Optional[Dict[str, Any]]:
    """A copy of ``schema`` that a strict native structured mode accepts (Anthropic, Bedrock): every object
    closed with ``additionalProperties: false``, keywords the mode rejects removed (``also_drop`` adds to
    them), ``oneOf`` as ``anyOf``; ``None`` when it cannot be expressed there (open objects such as maps,
    recursive references).  The reply is validated against the original, so nothing is lost."""
    drop = _DROP | set(also_drop)
    root = copy.deepcopy(dict(schema))
    defs = {**(root.get("$defs") or {}), **(root.get("definitions") or {})}
    if has_ref_cycle(defs):
        return None

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        out = {k: walk(v) for k, v in node.items()
               if k not in drop and not (k == "minItems" and v not in (0, 1))}
        if "oneOf" in out:
            out["anyOf"] = out.get("anyOf", []) + out.pop("oneOf")
        is_object = out.get("type") == "object" or "properties" in out
        if is_object:
            extra = out.get("additionalProperties", None)
            if extra not in (None, False):
                raise _Inexpressible                       # a map: cannot be said with ``false``
            if extra is None and not out.get("properties"):
                raise _Inexpressible                       # a free-form object
            out["additionalProperties"] = False
        return out
    try:
        return walk(root)
    except _Inexpressible:
        return None


def strict_form(schema: Mapping[str, Any]) -> Dict[str, Any]:
    """The schema as OpenAI's ``strict`` mode takes it (``LLM(strict_schema=True)``): what :func:`native_schema`
    makes (objects closed, rejected keywords left out) with every property required.  A schema that cannot be
    said that way raises ``LLMError`` naming what to change: a property that is optional (strict mode has no
    optional property; make it required, or let it be ``null``), or an open object (a map, a free-form object) or a
    recursive reference.  The memory-state property the SDK adds is made required and asked for as JSON text."""
    sent = native_schema(state_as_text(schema))
    if sent is None:
        raise LLMError("strict_schema=True needs a schema whose objects are all closed: it has an open object "
                       "(a dict / free-form object) or a recursive reference. Describe the keys, or leave "
                       "strict_schema off for this schema")

    def close(node: Any, where: str) -> None:
        if isinstance(node, list):
            for item in node:
                close(item, where)
            return
        if not isinstance(node, dict):
            return
        props = node.get("properties")
        if isinstance(props, dict):
            required = set(node.get("required") or ())
            for name in props:
                if name not in required and name != STATE_KEY:
                    raise LLMError(f"strict_schema=True needs every property required, and {where}{name!r} is "
                                   "optional: make it required (for a value that may be missing, allow null: "
                                   "Optional[X] with no default), or leave strict_schema off")
            node["required"] = list(props)
            for name, sub in props.items():
                close(sub, f"{where}{name}.")
        for key in ("items", "anyOf", "allOf"):
            close(node.get(key), where)
        for key in ("$defs", "definitions"):
            for name, sub in (node.get(key) or {}).items():
                close(sub, f"{name}.")

    close(sent, "")
    return sent
