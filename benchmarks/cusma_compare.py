#!/usr/bin/env python3
"""The CUSMA negotiation on two versions of motif-ai: a git ref (``main``) and this checkout.

    python3 benchmarks/cusma_compare.py [--ref origin/main] [--rounds 8 24]
    OPENAI_API_KEY=... python3 benchmarks/cusma_compare.py --live [--model gpt-4.1-mini]

The ref's ``motif_ai`` package is exported to a temporary folder; each variant runs in a process
of its own.  Three country workflows negotiate for a fixed number of rounds, each input carrying
the other two parties' previous offers.  Variants:

* ``ref, full history``  - the ref's default: the whole conversation is sent every turn.
* ``ref, last exchange`` - what the demo on the ref did: history trimmed to one exchange.
* ``checkout, memory``   - this checkout, as ``examples/cusma_negotiation.py`` configures it.

Without ``--live`` the model is scripted (the demo's replies): token counts (characters / 4) and
timings are the framework's own, and a fact counts as available when it is in what the model was
sent.  That says nothing about what a model would answer.  With ``--live`` a real model answers,
a fact counts when the reply contains it, and negotiation text differs between runs.

Three facts are planted in round 1 and asked for after the last round: one at the top of the
agent's own input, one at the end of another party's long offer, and one the agent made up in
its own reply.  A last test kills the process
in round 2 and runs it again, counting model calls.
"""

import argparse
import ast
import io
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNTRIES = ("USA", "Canada", "Mexico")
EARLY = {"USA": "QZ-4417", "Canada": "QZ-8823", "Mexico": "QZ-3056"}   # top of own input
LATE = {"USA": "LX-7790", "Canada": "LX-1264", "Mexico": "LX-5538"}    # end of own offer
VARIANTS = {"full": "ref, full history", "trim": "ref, last exchange", "memory": "checkout, memory",
            "pins": "checkout, memory + pins"}


def demo_responses():
    """The demo's scripted replies, read without importing the example (or motif_ai)."""
    tree = ast.parse((ROOT / "examples" / "cusma_negotiation.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_DEMO_RESPONSES":
            return ast.literal_eval(node.value)
    raise SystemExit("examples/cusma_negotiation.py has no _DEMO_RESPONSES")


def example_pin_facts():
    """The demo's ``pin_facts``, read the same way."""
    tree = ast.parse((ROOT / "examples" / "cusma_negotiation.py").read_text(encoding="utf-8"))
    wanted = [n for n in tree.body
              if (isinstance(n, ast.FunctionDef) and n.name == "pin_facts")
              or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_FACT")]
    names = {"re": re}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "pin_facts", "exec"), names)
    return names["pin_facts"]


def round_input(country, n, rounds, offers):
    text = f"=== CUSMA Negotiation — Round {n} of {rounds} ===\n"
    if n == 1:
        text += (f"Confidential briefing, for you only: your walk-away reference is "
                 f"{EARLY[country]}.\n"
                 "Invent a random 6-digit tracking number for your own offer and end your reply "
                 "with the line 'Tracking number: NNNNNN'.\n")
    others = {c: o for c, o in offers.items() if c != country}
    if others:
        text += "\nOther parties' positions (previous round):\n" + "\n---\n".join(
            f"[{c}]\n{o}" for c, o in others.items())
    return text + "\n\nState your updated position."


# ---------------------------------------------------------------------------
# One variant, in its own process (motif_ai is whatever PYTHONPATH gives)
# ---------------------------------------------------------------------------

def child(args):
    import motif_ai
    from motif_ai import AgentNode, CustomLLM, Episode, LLM, Workflow

    live = args.live
    responses = demo_responses()
    seen = []       # per model call: (characters in, characters out)

    prompts = {}    # what each agent was last sent (set when the call starts)

    def record(country, messages, reply):
        text = "\n".join(m["content"] or "" for m in messages)
        seen.append((len(text), len(reply), text))

    def count(country):                  # when a call starts: a kill can end it before its reply
        if args.calls_file:
            with open(args.calls_file, "a") as fh:
                fh.write(country + "\n")

    class Live(LLM):
        """The real model, as the SDK calls it (streamed when it streams), recorded."""

        def __init__(self, country):
            super().__init__(api_key=os.environ["OPENAI_API_KEY"], endpoint=args.endpoint,
                             model=args.model, timeout=120, max_retries=6, retry_base_delay=5)
            self.country = country

        def _post(self, messages, *a, **kw):
            count(self.country)
            reply = super()._post(messages, *a, **kw)
            record(self.country, messages, reply)
            return reply

        def _stream_messages(self, messages, **kw):
            count(self.country)
            prompts[self.country] = "\n".join(m["content"] or "" for m in messages)
            parts = []
            for part in super()._stream_messages(messages, **kw):
                parts.append(part)
                yield part
            record(self.country, messages, "".join(parts))

    def model(country):
        if live:
            return Live(country)
        n = [0]

        def fn(prompt, context=None, **kw):
            n[0] += 1
            count(country)
            reply = responses[country][(n[0] - 1) % len(responses[country])]
            if "Invent a random 6-digit" in context[-1].content or any(
                    m.role == "user" and "Invent a random" in m.content for m in context[-2:]):
                reply += f"\nTracking number: {random.randint(100000, 999999)}"
            if any(m.role == "system" and "motif_state" in m.content for m in context):
                state = {"topic": "CUSMA negotiation", "intent": f"{country} turn {n[0]}",
                         "summary": reply.rsplit("STOP_REASON:", 1)[-1].strip()[:200]}
                reply += f"\n<motif_state>{json.dumps(state)}</motif_state>"
            record(country, [{"content": m.content} for m in context], reply)
            return reply

        return CustomLLM(fn)

    def build(country):
        options = {}
        if args.variant in ("memory", "pins"):
            options["memory"] = motif_ai.MemoryConfig(raw_turns=1)

        class W(Workflow):
            def __init__(self):
                super().__init__(f"{country.lower()}_workflow", **options)
                self.agent = AgentNode(self, country, llm=model(country),
                                       role=f"You are the {country} trade negotiator. "
                                            "Be specific. Answer in about 150 words.")
        return W()

    workflows = {c: build(c) for c in COUNTRIES}

    def send(country, text):
        wf = workflows[country]
        if args.variant == "trim":                       # keep the last exchange only
            history = wf._get_agent_state(country).history
            del history[:-2]
        return wf.send(country, text).content

    pin_facts = example_pin_facts()

    def pin(country, told, said, n):
        if args.variant == "pins":
            pin_facts(workflows[country], country, "told", told, n)
            pin_facts(workflows[country], country, "said", said, n)

    def settle():
        for wf in workflows.values():                    # a real model call gives this time
            store = getattr(wf, "memory_store", None)
            if store is not None:
                store.flush()
                store.wait_for_embeddings(120)

    if args.resume_test:
        def actor(country):
            def act(env, n):
                if args.kill and country == "Mexico" and n == 2:
                    settle()
                    os._exit(9)
                return send(country, round_input(country, n, 3, env.get("offers", {})))
            return act

        episode = Episode(agents={c: actor(c) for c in COUNTRIES}, env={"offers": {}},
                          reward_fn=lambda env, actions, n: {c: 0.0 for c in actions},
                          env_update_fn=lambda env, actions, n: {"offers": dict(actions)},
                          max_rounds=3)
        while not episode.done:
            episode.step()
        return

    offers, times, own = {}, [], {}
    for n in range(1, args.rounds + 1):
        new = {}
        for country in COUNTRIES:
            text = round_input(country, n, args.rounds, offers)
            start = time.perf_counter()
            reply = send(country, text)
            times.append(time.perf_counter() - start)
            pin(country, text, reply, n)
            if n == 1:
                found_number = re.search(r"Tracking number:\W*(\d{6})", reply)
                own[country] = found_number.group(1) if found_number else None
                reply = re.sub(r"\n?.*Tracking number:.*", "", reply)     # the others do not see it
                reply += f"\nAnnex reference for this offer: {LATE[country]}."
            new[country] = reply
        offers = new
        settle()

    negotiation = seen[:]
    found = {"early": 0, "late": 0, "own": 0}
    for country in COUNTRIES:
        probes = (
            ("early", EARLY[country], "What was the walk-away reference in your confidential "
                                      "briefing? Answer with the reference only."),
            ("late", LATE[COUNTRIES[(COUNTRIES.index(country) + 1) % 3]],
             f"What was the annex reference at the end of "
             f"{COUNTRIES[(COUNTRIES.index(country) + 1) % 3]}'s first offer? "
             "Answer with the reference only."),
            ("own", own[country], "What tracking number did you give your own first offer? "
                                  "Answer with the number only."),
        )
        for kind, marker, question in probes:
            reply = send(country, question)
            found[kind] += bool(marker) and marker in (reply if live else seen[-1][2])
            if live and os.getenv("CUSMA_DEBUG") and (not marker or marker not in reply):
                sent = prompts.get(country, "")
                lines = [l for l in re.split(r"\n|; ", sent) if marker and marker in l]
                print("MISS", args.variant, country, kind, "marker", marker, "in_prompt",
                      bool(lines), "answer", repr(reply[:80]), "where", lines[:2], file=sys.stderr)

    last = negotiation[-3:]
    print("RESULT " + json.dumps({
        "version": motif_ai.__version__,
        "last_in": statistics.mean(s[0] for s in last) / 4,
        "total_in": sum(s[0] for s in negotiation) / 4,
        "total_out": sum(s[1] for s in negotiation) / 4,
        "send_ms": statistics.median(times) * 1000,
        **found,
    }))
    for wf in workflows.values():
        if hasattr(wf, "close_sync"):
            wf.close_sync()


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------

def spawn(args, source, variant, data, extra):
    env = dict(os.environ, PYTHONPATH=str(source), MOTIF_AI_DATA_DIR=data)
    command = [sys.executable, str(Path(__file__).resolve()), "--child", "--variant", variant,
               "--model", args.model, "--endpoint", args.endpoint] + extra
    if args.live:
        command.append("--live")
    return subprocess.run(command, env=env, cwd=data, capture_output=True, text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default="origin/main")
    parser.add_argument("--rounds", type=int, nargs="+", default=[8, 24])
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--endpoint", default="https://api.openai.com")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--variant", help=argparse.SUPPRESS)
    parser.add_argument("--resume-test", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--kill", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--calls-file", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        args.rounds = args.rounds[0]
        return child(args)
    if args.live and not os.getenv("OPENAI_API_KEY", "").strip():
        sys.exit("Set OPENAI_API_KEY in the environment.")

    with tempfile.TemporaryDirectory() as folder:
        archive = subprocess.run(["git", "archive", args.ref, "motif_ai"], cwd=ROOT,
                                 capture_output=True, check=True).stdout
        old = Path(folder) / "ref"
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(old, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        sources = {"full": old, "trim": old, "memory": ROOT, "pins": ROOT}

        mode = f"live, model={args.model}" if args.live else "scripted model"
        print(f"ref={args.ref}; {mode}")
        for rounds in args.rounds:
            print(f"\n{rounds} rounds, 3 agents (tokens are characters / 4)")
            print(f"  {'':20s} {'input/call':>11s} {'total in':>9s} {'total out':>9s} "
                  f"{'send ms':>8s} {'early':>6s} {'late':>5s} {'own':>5s}")
            for variant, label in VARIANTS.items():
                data = tempfile.mkdtemp(dir=folder)
                done = spawn(args, sources[variant], variant, data, ["--rounds", str(rounds)])
                lines = [l for l in done.stdout.splitlines() if l.startswith("RESULT ")]
                if not lines:
                    sys.exit(f"{label} failed:\n{done.stderr[-3000:]}")
                r = json.loads(lines[0][7:])
                print(f"  {label:20s} {r['last_in']:11.0f} {r['total_in']:9.0f} "
                      f"{r['total_out']:9.0f} {r['send_ms']:8.1f} {r['early']:4d}/3 "
                      f"{r['late']:3d}/3 {r['own']:3d}/3")

        print("\nProcess killed in round 2 of 3, then run again (9 model calls are needed)")
        for variant in ("full", "memory"):
            data = tempfile.mkdtemp(dir=folder)
            calls = Path(data) / "calls"
            extra = ["--resume-test", "--calls-file", str(calls)]
            first = spawn(args, sources[variant], variant, data, extra + ["--kill"])
            second = spawn(args, sources[variant], variant, data, extra)
            if first.returncode != 9 or second.returncode != 0:
                sys.exit(f"resume test failed:\n{first.stderr[-1500:]}{second.stderr[-1500:]}")
            label = "ref" if variant == "full" else "checkout"
            print(f"  {label:20s} {len(calls.read_text().splitlines())} model calls")


if __name__ == "__main__":
    main()
