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

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from motif_ai.core.exceptions import StructuredOutputError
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
