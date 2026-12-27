"""Provider adapters (M7b-1, FR-PRV-01, T-PRV-01): the contract of each adapter against its fixtures, the
shared loop under every adapter, custom providers and backends, and what a reply records."""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from motif_ai import AgentNode, CustomLLM, IncompleteReplyError, Workflow
from motif_ai.core import permits
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message, ToolCallMessage, ToolSchema
from motif_ai.core.nodes import _decode_reply, _encode_reply
from motif_ai.core.permits import configure_provider_limits, provider_state
from motif_ai.core.providers import (LLMBackend, Provider, Reply, check_meta,
                                     get_provider, provider_names, register_provider)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "providers")
STATUS = json.load(open(os.path.join(FIXTURES, "STATUS.json")))


def fixture(name):
    return open(os.path.join(FIXTURES, name), "rb").read()


@pytest.fixture
def server():
    """Serves what the test puts in ``state["answers"]`` as ``(status, headers, body)``."""
    state = {"answers": [], "bodies": [], "paths": [], "headers": [], "raw": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state["paths"].append(self.path)
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            state["raw"].append(raw)
            state["headers"].append(dict(self.headers))
            state["bodies"].append(json.loads(raw))
            status, headers, body = state["answers"].pop(0)
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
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


JSON = {"Content-Type": "application/json"}
SSE = {"Content-Type": "text/event-stream"}


def output_text(name):
    """The reply text inside a recorded Responses body (so the tests follow the fixtures)."""
    body = json.loads(fixture(name))
    return "".join(c["text"] for i in body["output"] if i["type"] == "message" for c in i["content"]
                   if c["type"] == "output_text")


def responses_llm(server, **kw):
    return LLM(endpoint=server["url"], model="gpt-4.1-mini", provider="openai-responses",
               max_retries=kw.pop("max_retries", 1), retry_base_delay=0.01, **kw)


def test_the_fixtures_say_which_are_only_documented():
    documented = sorted(n for n, s in STATUS.items() if s == "documented")
    assert set(STATUS) == {n for n in os.listdir(FIXTURES) if n.endswith((".json", ".sse", ".bin")) and n != "STATUS.json"}
    print("fixtures still only documented, not recorded:", documented)     # shown with -s


# -- OpenAI Responses ----------------------------------------------------------------------------

def test_responses_chat_sends_input_and_reads_the_output(server):
    server["answers"] = [(200, {**JSON, "x-request-id": "req-1"}, fixture("openai_responses_text.json"))]
    reply = responses_llm(server).chat([Message("system", "Be brief."), Message("user", "hi")],
                                       max_tokens=50)
    assert reply.content == output_text("openai_responses_text.json")
    sent = server["bodies"][0]
    assert server["paths"] == ["/v1/responses"]
    assert sent["input"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]
    assert sent["max_output_tokens"] == 50 and "max_tokens" not in sent
    assert sent["store"] is False
    recorded = json.loads(fixture("openai_responses_text.json"))
    assert reply.meta == {"provider": "openai-responses", "model": recorded["model"],
                          "id": recorded["id"], "request_id": "req-1"}


def test_responses_tool_calls_and_results_use_their_own_items(server):
    server["answers"] = [(200, JSON, fixture("openai_responses_tools.json")),
                         (200, JSON, fixture("openai_responses_text.json"))]
    llm = responses_llm(server)
    tool = ToolSchema("lookup", "find a city", {"type": "object", "properties": {"city": {"type": "string"}}})
    asked = llm.chat([Message("user", "weather in Oslo?")], tools=[tool])
    assert isinstance(asked, ToolCallMessage)
    call = asked.tool_calls[0]
    cid = next(i["call_id"] for i in json.loads(fixture("openai_responses_tools.json"))["output"]
               if i["type"] == "function_call")
    assert (call.tool_call_id, call.tool_name, call.arguments) == (cid, "lookup", {"city": "Oslo"})
    assert server["bodies"][0]["tools"] == [{"type": "function", "name": "lookup", "description": "find a city",
                                             "parameters": tool.input_schema}]
    llm.chat([Message("user", "weather in Oslo?"),
              Message("assistant", "", tool_calls=[call]),
              Message("tool", "rain", tool_call_id=cid)], tools=[tool])
    items = server["bodies"][1]["input"]
    assert items[1] == {"type": "function_call", "call_id": cid, "name": "lookup",
                        "arguments": "{\"city\": \"Oslo\"}"}
    assert items[2] == {"type": "function_call_output", "call_id": cid, "output": "rain"}


def test_responses_incomplete_is_an_incomplete_reply_error(server):
    server["answers"] = [(200, JSON, fixture("openai_responses_incomplete.json"))]
    with pytest.raises(IncompleteReplyError) as info:
        responses_llm(server).chat([Message("user", "story")])
    assert info.value.partial == output_text("openai_responses_incomplete.json") and info.value.reason == "length"


def test_responses_stream_yields_deltas_and_counts_usage(server):
    server["answers"] = [(200, SSE, fixture("openai_responses_stream.sse"))]
    assert "".join(responses_llm(server).stream_chat([Message("user", "hi")])) == output_text("openai_responses_text.json")
    assert server["bodies"][0]["stream"] is True


def test_responses_stream_that_is_cut_raises(server):
    server["answers"] = [(200, SSE, fixture("openai_responses_stream_incomplete.sse"))]
    got = []
    with pytest.raises(IncompleteReplyError, match="cut the reply short"):
        for chunk in responses_llm(server).stream_chat([Message("user", "hi")]):
            got.append(chunk)
    deltas = [json.loads(l[5:])["delta"] for l in fixture("openai_responses_stream_incomplete.sse").decode().splitlines()
              if l.startswith("data:") and '"response.output_text.delta"' in l]
    assert got and got == deltas


def test_a_failed_response_is_an_error_not_an_empty_reply(server):
    body = json.dumps({"id": "r", "status": "failed", "error": {"message": "overloaded"}}).encode()
    server["answers"] = [(200, JSON, body)]
    with pytest.raises(LLMError, match="overloaded"):
        responses_llm(server).chat([Message("user", "hi")])


def test_the_shared_loop_retries_and_feeds_adaptive_limits_for_every_provider(server):
    url = server["url"]
    configure_provider_limits({url: 4}, [url])
    try:
        server["answers"] = [(429, {**JSON, "Retry-After": "0"}, b'{"error": {"message": "slow"}}'),
                             (200, JSON, fixture("openai_responses_text.json"))]
        assert responses_llm(server).chat([Message("user", "hi")]).content == output_text("openai_responses_text.json")
        assert provider_state()[url]["limit"] == 2
    finally:
        configure_provider_limits(None)


# -- bringing your own --------------------------------------------------------------------------

class Echo(Provider):
    """A made-up HTTP provider: ``POST /echo`` with ``{"q": ...}`` answers ``{"a": ..., "n": ...}``."""

    name = "echo"

    def url(self, llm):
        return f"{llm.endpoint}/echo"

    def build_request(self, llm, messages, tools, kwargs, stream=False):
        return {"q": messages[-1]["content"]}

    def parse_reply(self, llm, body, headers):
        return Reply(text=body["a"], finish_reason="stop", prompt_tokens=body["n"],
                     meta={"provider": "echo", "model_version": "ckpt-42", "attestation": "sig:abc"})


def test_a_custom_provider_gets_the_shared_loop_and_its_meta_is_kept(server):
    register_provider("echo-test", Echo, replace=True)
    server["answers"] = [(200, JSON, b'{"a": "pong", "n": 3}')]
    reply = LLM(endpoint=server["url"], model="m", provider="echo-test").chat([Message("user", "ping")])
    assert reply.content == "pong"
    assert reply.meta == {"provider": "echo", "model_version": "ckpt-42", "attestation": "sig:abc"}
    assert server["paths"] == ["/echo"]


def test_registration_is_explicit_and_not_silent_twice():
    register_provider("once-test", Echo, replace=True)
    with pytest.raises(ValueError, match="already registered"):
        register_provider("once-test", Echo)
    with pytest.raises(ValueError, match="unknown provider"):
        LLM(endpoint="http://x", provider="nobody-registered-this")
    with pytest.raises(TypeError):
        register_provider("bad-test", object)             # not a Provider
    assert {"openai", "openai-responses"} <= set(provider_names())
    assert get_provider("openai").name == "openai"


def test_a_backend_that_is_not_http_needs_only_the_surface():
    class Local:
        supports_streaming = False

        def chat(self, messages, tools=None, **kw):
            return Message("assistant", "from a local model", meta={"model_version": "v7"})

        async def chat_async(self, messages, tools=None, **kw):
            return self.chat(messages, tools, **kw)

        def generate(self, prompt, context=None, **kw):
            return "from a local model"

        def stream(self, prompt, context=None, **kw):
            yield self.generate(prompt)

        def stream_chat(self, messages, **kw):
            yield "from a local model"
    assert isinstance(Local(), LLMBackend)
    assert isinstance(CustomLLM(lambda p, context=None, **k: "x"), LLMBackend)
    wf = Workflow("w", memory=None)
    AgentNode(wf, "A", role="r", llm=Local())
    reply = wf.send("A", "hi")
    assert reply.content == "from a local model"


# -- what a reply records ------------------------------------------------------------------------

def test_meta_is_recorded_with_the_reply_and_comes_back_on_replay():
    reply = Message("assistant", "hi", meta={"provider": "p", "model_version": "ckpt-42"})
    data = _encode_reply(reply)
    assert data["meta"] == {"provider": "p", "model_version": "ckpt-42"}
    assert _decode_reply(data).meta == {"provider": "p", "model_version": "ckpt-42"}
    assert "meta" not in _encode_reply(Message("assistant", "hi"))         # nothing added when there is none
    assert _decode_reply(_encode_reply(Message("assistant", "hi"))).meta is None


def test_meta_equality_is_unchanged():
    assert Message("assistant", "x", meta={"a": 1}) == Message("assistant", "x")


def test_meta_over_the_limit_or_not_json_is_an_error_naming_the_key():
    with pytest.raises(LLMError, match="'weights'"):
        check_meta({"weights": "x" * (70 * 1024)})
    with pytest.raises(LLMError, match="'obj'"):
        check_meta({"obj": object()})
    with pytest.raises(LLMError, match="'weights'"):
        _encode_reply(Message("assistant", "hi", meta={"weights": "x" * (70 * 1024)}))
    assert check_meta(None) == {} and check_meta({"a": 1}) == {"a": 1}


def test_every_registered_provider_is_a_provider_and_a_class_is_a_factory():
    from motif_ai.core.providers import Provider
    assert all(isinstance(get_provider(n), Provider) for n in provider_names())
    assert {"openai", "openai-responses", "anthropic", "gemini", "azure-openai",
            "azure-openai-responses"} <= set(provider_names())
    # registered as a class: every LLM gets a provider of its own, so changing one reaches no other
    assert get_provider("gemini") is not get_provider("gemini")
    get_provider("gemini").extend(stop_map={"X": "stop"})
    assert "X" not in get_provider("gemini").stop_map
    # registered as an instance: shared, as the owner of the instance intends
    shared = Echo()
    register_provider("shared-test", shared, replace=True)
    assert get_provider("shared-test") is shared and LLM(provider="shared-test").provider is shared
    register_provider("factory-test", lambda: Echo(), replace=True)
    assert get_provider("factory-test") is not get_provider("factory-test")
    with pytest.raises(TypeError):
        register_provider("bad-factory", lambda: object(), replace=True)
