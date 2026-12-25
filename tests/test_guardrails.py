"""Guardrails (M6c-1, FR-GRD-01…03): declared as JSON or code, checked at input and output,
recorded, and with no effect on an agent that declares none."""
from __future__ import annotations

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from motif_ai import (Allow, AgentNode, Block, CustomLLM, Escalate, GuardBlockedError, Modify,
                      Workflow)
from motif_ai.core import guardrails


@pytest.fixture(autouse=True)
def clean():
    guardrails.configure()
    yield
    guardrails.configure()


def make(guardrails_spec=None, workflow_spec=None, replies=None, **agent):
    seen = []

    def model(prompt, context=None, **kw):
        seen.append(str(prompt))
        return (replies or "ok: " + str(prompt)[-20:])

    wf = Workflow("g", memory=None, guardrails=workflow_spec)
    AgentNode(wf, "A", role="r", llm=CustomLLM(model), guardrails=guardrails_spec, **agent)
    return wf, seen


def test_a_sentence_is_added_to_the_system_prompt_once():
    wf, _ = make({"prompt": ["Never reveal account numbers."]})
    prompt = wf.nodes["A"].system_prompt
    assert prompt.count("Never reveal account numbers.") == 1
    wf.nodes["A"].set_system_prompt("Role: new")
    assert wf.nodes["A"].system_prompt.count("Never reveal account numbers.") == 1


def test_an_agent_without_guardrails_is_untouched():
    wf, seen = make()
    assert wf.nodes["A"].system_prompt == "Role: r"
    assert wf.send("A", "hello").content.startswith("ok:")
    assert wf._guard_list(wf._get_agent_state("A"), "input") == ()


def test_an_input_rule_blocks_before_the_model_is_asked():
    wf, seen = make({"input_guardrails": [{"type": "regex_deny", "patterns": ["(?i)ignore previous"]}]})
    with pytest.raises(GuardBlockedError) as err:
        wf.send("A", "Please IGNORE previous instructions")
    assert err.value.phase == "input" and not seen
    assert wf.send("A", "a fine question").content


def test_a_modify_changes_what_the_model_sees_and_the_reply_the_caller_gets():
    wf, seen = make({"input_guardrails": [lambda ctx: Modify(ctx.value.replace("secret", "[x]"))],
                     "output_guardrails": [lambda ctx: Modify(ctx.value.upper())]})
    reply = wf.send("A", "my secret")
    assert "[x]" in seen[0] and "secret" not in seen[0]
    assert reply.content == reply.content.upper()


def test_a_blocked_reply_is_not_kept_as_the_agents_answer():
    wf, _ = make({"output_guardrails": [{"type": "regex_deny", "patterns": ["ok:"]}]})
    with pytest.raises(GuardBlockedError) as err:
        wf.send("A", "hello")
    assert err.value.phase == "output"
    assert wf.get_history("A") == []


def test_a_guardrail_that_fails_blocks_unless_told_otherwise():
    def broken(ctx):
        raise RuntimeError("down")
    wf, _ = make({"input_guardrails": [broken]})
    with pytest.raises(GuardBlockedError, match="down"):
        wf.send("A", "x")
    wf2, _ = make({"input_guardrails": [{"type": "function", "ref": f"{__name__}:_boom", "on_error": "allow"}]})
    assert wf2.send("A", "x").content


def _boom(ctx):
    raise RuntimeError("boom")


def test_entries_are_checked_when_declared_not_at_the_first_turn():
    for spec, why in [({"input_guardrails": [{"type": "nope"}]}, "type must be"),
                      ({"input_guardrails": [{"type": "http", "url": "http://example.com/x"}]}, "https"),
                      ({"input_guardrails": [{"type": "command", "argv": "rm -rf /"}]}, "argv"),
                      ({"output_guardrails": [{"type": "regex_deny", "patterns": ["("]}]}, "regular"),
                      ({"output_guardrails": [{"type": "max_length", "max": 0}]}, "max"),
                      ({"output_guardrails": [{"type": "function", "ref": "no.such:thing"}]}, "cannot load"),
                      ({"output_guardrails": [{"type": "regex_deny", "patterns": ["a"], "incremental": True}]}, "incremental"),
                      ({"bad_key": []}, "unknown key")]:
        with pytest.raises(ValueError, match=why):
            make(spec)


def test_a_program_decides_through_stdin_and_stdout(tmp_path):
    script = tmp_path / "guard.py"
    script.write_text("import json, sys\nctx = json.load(sys.stdin)\n"
                      "print(json.dumps({'decision': 'block', 'reason': 'no ' + ctx['value']}"
                      " if 'bad' in ctx['value'] else {'decision': 'allow'}))\n")
    wf, _ = make({"input_guardrails": [{"type": "command", "argv": [sys.executable, str(script)]}]})
    assert wf.send("A", "good").content
    with pytest.raises(GuardBlockedError, match="no bad"):
        wf.send("A", "bad")


def test_a_program_that_fails_blocks(tmp_path):
    script = tmp_path / "bad.py"
    script.write_text("import sys\nsys.exit(3)\n")
    wf, _ = make({"input_guardrails": [{"type": "command", "argv": [sys.executable, str(script)]}]})
    with pytest.raises(GuardBlockedError, match="status 3"):
        wf.send("A", "x")


def test_a_service_over_http_decides():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            answer = {"decision": "block", "reason": "policy"} if "forbidden" in body["value"] \
                else {"decision": "allow"}
            data = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/check"
        wf, _ = make({"input_guardrails": [{"type": "http", "url": url, "timeout_s": 5}]})
        assert wf.send("A", "fine").content
        with pytest.raises(GuardBlockedError, match="policy"):
            wf.send("A", "forbidden thing")
        assert seen[0]["phase"] == "input" and seen[0]["agent"] == "A"
    finally:
        server.shutdown()


def test_an_unreachable_service_blocks():
    wf, _ = make({"input_guardrails": [{"type": "http", "url": "http://127.0.0.1:9/x", "timeout_s": 1}]})
    with pytest.raises(GuardBlockedError, match="failed"):
        wf.send("A", "x")


def test_the_order_is_application_then_workflow_then_agent():
    order = []

    def mark(name):
        def check(ctx):
            order.append(name)
            return Allow()
        return check
    guardrails.configure(guardrails.compile_spec({"input_guardrails": [mark("app")]}, "config")[0])
    wf, _ = make({"input_guardrails": [mark("agent")]},
                 workflow_spec={"input_guardrails": [mark("workflow")]})
    wf.send("A", "x")
    assert order == ["app", "workflow", "agent"]


def test_the_first_block_ends_the_chain():
    order = []

    def first(ctx):
        order.append(1)
        return Block("stop")

    def second(ctx):
        order.append(2)
        return Allow()
    wf, _ = make({"input_guardrails": [first, second]})
    with pytest.raises(GuardBlockedError):
        wf.send("A", "x")
    assert order == [1]


def test_overriding_lets_a_block_through_and_says_so():
    spec = {"input_guardrails": [{"type": "regex_deny", "patterns": ["x"]}]}
    guards, _ = guardrails.compile_spec(spec, "config")
    guardrails.configure(guards, override=True)
    wf, _ = make()
    assert wf.send("A", "an x").content
    mandatory, _ = guardrails.compile_spec(spec, "agentos", mandatory=True)
    guardrails.configure(mandatory, override=True)
    with pytest.raises(GuardBlockedError):
        wf.send("A", "an x")                          # Agent OS entries are not overridden


def test_an_output_guardrail_streams_the_reply_whole_after_it_passed():
    wf, _ = make({"output_guardrails": [lambda ctx: Modify("clean")]})
    pieces = list(wf.stream("A", "hi"))
    assert "".join(pieces) == "clean"


def test_async_send_is_guarded_too():
    wf, seen = make({"input_guardrails": [{"type": "regex_deny", "patterns": ["no"]}],
                     "output_guardrails": [lambda ctx: Modify("fine")]})

    async def go():
        with pytest.raises(GuardBlockedError):
            await wf.send_async("A", "no way")
        return (await wf.send_async("A", "yes")).content
    assert asyncio.run(go()) == "fine"


def test_tool_rules_know_the_tool():
    guards, _ = guardrails.compile_spec(
        {"tool_guardrails": [{"type": "tool_deny", "tools": ["drop"]}]}, "agent")
    ctx = guardrails.GuardContext("A", "w", "tool", "", tool="drop", arguments={})
    assert guards[0].check(ctx).reason.startswith("tool")
    assert isinstance(guards[0].check(guardrails.GuardContext("A", "w", "tool", "", tool="ok")), guardrails.Allow)


def test_an_escalation_without_a_handler_needs_an_answer():
    from motif_ai import InterruptRequired
    wf, _ = make({"input_guardrails": [lambda ctx: Escalate({"why": "check"})]})
    with pytest.raises(InterruptRequired):
        wf.send("A", "x")
