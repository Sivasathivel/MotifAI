"""Structured output, ``send(..., schema=)`` (M7b-1, FR-PRV-02): validated objects, one repair, and the
state block of an agent with memory carried in ``_motif_state``."""
from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from pydantic import BaseModel

from motif_ai import AgentNode, CustomLLM, StructuredOutputError, Workflow
from motif_ai.core.llm import LLM
from motif_ai.core.providers import structured
from test_workflow_memory import Script, block, make  # noqa: F401  (fixtures of that module)
from test_workflow_memory import fake_default_embedder  # noqa: F401


class Person(BaseModel):
    name: str
    age: int


DICT_SCHEMA = {"title": "Person", "type": "object", "required": ["name", "age"],
               "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}}


def plain(replies):
    """A workflow without memory whose model answers from ``replies`` in turn; returns it and the
    list of what the model was sent."""
    seen, queue = [], list(replies)

    def answer(prompt, context=None, **kw):
        seen.append([m.content for m in context])
        return queue.pop(0)
    wf = Workflow("w", memory=None)
    AgentNode(wf, "A", role="r", llm=CustomLLM(answer))
    return wf, seen


def test_a_pydantic_model_gives_a_validated_object():
    wf, _ = plain(['{"name": "Ada", "age": 36}'])
    reply = wf.send("A", "who?", schema=Person)
    assert reply.parsed == Person(name="Ada", age=36)
    assert reply.content == '{"name": "Ada", "age": 36}'


def test_a_json_schema_dict_is_checked_with_jsonschema():
    wf, _ = plain(['```json\n{"name": "Ada", "age": 36}\n```'])      # a fenced reply is still accepted
    assert wf.send("A", "who?", schema=DICT_SCHEMA).parsed == {"name": "Ada", "age": 36}


def test_one_repair_then_success_and_the_repair_is_a_second_turn():
    wf, seen = plain(['{"name": "Ada"}', '{"name": "Ada", "age": 36}'])
    reply = wf.send("A", "who?", schema=Person)
    assert reply.parsed.age == 36
    assert len(seen) == 2
    assert "not accepted" in seen[1][-1] and "age" in seen[1][-1]    # what was wrong is told to the model


def test_a_second_failure_raises_with_the_reply_and_the_problem():
    wf, seen = plain(["not json at all", '{"name": 3, "age": "x"}'])
    with pytest.raises(StructuredOutputError) as info:
        wf.send("A", "who?", schema=Person)
    assert len(seen) == 2                                              # exactly one repair attempt
    assert info.value.reply == '{"name": 3, "age": "x"}'
    assert "schema" in info.value.errors


def test_no_schema_is_the_unchanged_path():
    wf, _ = plain(["hello"])
    reply = wf.send("A", "hi")
    assert reply.content == "hello" and reply.parsed is None


def test_a_schema_that_is_neither_a_model_nor_a_dict_is_an_error():
    wf, _ = plain(["{}"])
    with pytest.raises(StructuredOutputError, match="Pydantic model class or a JSON Schema dict"):
        wf.send("A", "x", schema=42)


def test_a_bad_json_schema_is_an_error_not_a_pass():
    wf, _ = plain(["{}"])
    with pytest.raises(StructuredOutputError, match="not a valid JSON Schema"):
        wf.send("A", "x", schema={"type": "nonsense"})


def test_send_async_takes_a_schema_too():
    wf, _ = plain(['{"name": "Ada", "age": 36}'])
    reply = asyncio.run(wf.send_async("A", "who?", schema=Person))
    assert reply.parsed.name == "Ada"


def test_the_object_of_an_agent_with_memory_has_no_state_key_and_the_state_is_stored():
    script = Script(lambda n, messages: '{"name": "Ada", "age": 36}' + block(topic="people", summary="Ada is 36"))
    wf, _ = make(script)
    reply = wf.send("A", "who?", schema=Person)
    assert reply.parsed == Person(name="Ada", age=36)
    assert "_motif_state" not in reply.content and "motif_state" not in reply.content


def test_move_state_to_block_rewrites_the_reserved_key_and_leaves_other_replies():
    text = structured.move_state_to_block('{"a": 1, "_motif_state": {"topic": "t"}}')
    assert text == '{"a": 1}<motif_state>{"topic": "t"}</motif_state>'
    assert structured.move_state_to_block('{"a": 1}') == '{"a": 1}'
    assert structured.move_state_to_block("plain words") == "plain words"


def test_the_request_adds_the_state_key_only_for_an_agent_with_memory():
    compiled = structured.compile_schema(Person)
    assert "_motif_state" not in compiled.request(False).schema["properties"]
    assert "_motif_state" in compiled.request(True).schema["properties"]
    assert "_motif_state" not in compiled.schema["properties"]         # the caller's schema is not changed


# -- over HTTP: the native mode is asked for, the state key is moved, meta is recorded ---------------

@pytest.fixture
def server():
    state = {"replies": [], "bodies": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state["bodies"].append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            content = state["replies"].pop(0)
            body = json.dumps({"id": "chatcmpl-1", "model": "gpt-test-2026-01-01",
                               "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                               "usage": {"prompt_tokens": 3, "completion_tokens": 4}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("x-request-id", "req-abc")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{srv.server_port}"
    yield state
    srv.shutdown()


def http_workflow(server, memory=None):
    wf = Workflow("w", memory=memory)
    AgentNode(wf, "A", role="r", llm=LLM(endpoint=server["url"], model="gpt-test"))
    return wf


def test_openai_chat_gets_a_json_schema_response_format_and_the_reply_carries_meta(server):
    server["replies"] = ['{"name": "Ada", "age": 36}']
    reply = http_workflow(server).send("A", "who?", schema=Person)
    sent = server["bodies"][0]["response_format"]
    assert sent["type"] == "json_schema" and sent["json_schema"]["name"] == "Person"
    assert sent["json_schema"]["schema"]["properties"]["age"]["type"] == "integer"
    assert reply.parsed.age == 36
    assert reply.meta == {"provider": "openai", "model": "gpt-test-2026-01-01", "id": "chatcmpl-1",
                          "request_id": "req-abc"}


def test_without_a_schema_no_response_format_is_sent(server):
    server["replies"] = ["hi"]
    reply = http_workflow(server).send("A", "hello")
    assert "response_format" not in server["bodies"][0]
    assert reply.meta["model"] == "gpt-test-2026-01-01"                # meta is there for every reply


def test_the_state_of_an_agent_with_memory_travels_in_the_reserved_key(server):
    import dataclasses
    from motif_ai import MaintenanceConfig, MemoryConfig
    server["replies"] = ['{"name": "Ada", "age": 36, "_motif_state": {"topic": "people", "summary": "Ada is 36"}}']
    config = dataclasses.replace(MemoryConfig(), durable=False,
                                 maintenance=MaintenanceConfig(enabled=False))
    wf = http_workflow(server, memory=config)
    reply = wf.send("A", "who?", schema=Person)
    assert "_motif_state" in server["bodies"][0]["response_format"]["json_schema"]["schema"]["properties"]
    assert reply.parsed == Person(name="Ada", age=36)
    assert "_motif_state" not in reply.content


def test_send_async_over_http_reaches_the_model_thread_with_the_request(server):
    server["replies"] = ['{"name": "Ada", "age": 36}']
    reply = asyncio.run(http_workflow(server).send_async("A", "who?", schema=Person))
    assert reply.parsed.age == 36
    assert server["bodies"][0]["response_format"]["json_schema"]["name"] == "Person"
