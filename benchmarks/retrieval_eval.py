#!/usr/bin/env python3
"""Retrieval quality and latency of agent memory with the real embedding model.

Each fact is stored as one conversation turn, mixed with filler turns.  Every
question is worded differently from its fact.  Nodes carry no topic or summary,
so this is the worst case: only the raw messages can be searched.

    python benchmarks/retrieval_eval.py
    python benchmarks/retrieval_eval.py --model-dir DIR   # compare another build

The question set is small and hand-written.  Treat the numbers as a smoke test
for regressions, not as a general measure of retrieval quality.
"""

import argparse
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motif_ai import FastEmbedEmbedder, MemoryStore, MessageRecord, StateNode  # noqa: E402

# (fact told to the agent, differently worded question)
CASES = [
    ("The steel duty is fixed at ten percent.", "What tariff rate applies to metal imports?"),
    ("My daughter is allergic to peanuts.", "Which foods are unsafe for my child?"),
    ("We have to ship the release before the end of March.", "When is the launch deadline?"),
    ("I would rather be contacted by text than by phone.", "What is the best way to reach me?"),
    ("Our monthly cloud budget cannot exceed 4,000 dollars.", "How much can we spend on hosting?"),
    ("The client's headquarters moved to Lisbon.", "In which city is the customer now based?"),
    ("My account number is 88213-A.", "What identifier is on my bank profile?"),
    ("I am vegetarian and I do not drink alcohol.", "Any dietary restrictions for the dinner?"),
    ("The production database runs PostgreSQL 15.", "Which version of our SQL server is live?"),
    ("Priya approves all purchases above 500 euros.", "Who has to sign off on expensive orders?"),
    ("Canada will not negotiate on supply management for dairy.",
     "What is Ottawa's red line on milk producers?"),
    ("My flight lands at 6:40 in the evening.", "What time do I arrive?"),
    ("The warranty on the pump expires in June 2027.", "Until when is the equipment covered?"),
    ("I work night shifts on weekends.", "When is my schedule busiest overnight?"),
    ("The API key rotates every ninety days.", "How often are credentials replaced?"),
    ("Our main competitor lowered prices by 12 percent last week.",
     "Did a rival recently make their product cheaper?"),
    ("The patient stopped taking aspirin after the surgery.",
     "Is the blood thinner still being used?"),
    ("I learned to code in Fortran and still prefer typed languages.",
     "What kind of programming style do I like?"),
    ("The meeting room on the fourth floor has no projector.",
     "Where can't we show slides?"),
    ("Mexico insists wage floors be set sector by sector.",
     "How does the Mexican side want minimum pay to be determined?"),
    ("My car is a 2019 electric hatchback.", "What vehicle do I drive?"),
    ("Refunds are only allowed within 30 days of delivery.",
     "How long do buyers have to get their money back?"),
    ("The nightly backup job failed twice this week because the disk was full.",
     "Why did our data copies not complete?"),
    ("I am relocating to Toronto in September.", "Where will I be living this autumn?"),
]

FILLER = [
    "Can you summarise where we are?", "Thanks, that is helpful.",
    "Let's move on to the next item.", "Please rephrase that more politely.",
    "What would you suggest we do first?", "That sounds reasonable to me.",
    "Give me a short bulleted version.", "I need a moment to think about it.",
    "Could you draft an introduction?", "Check the spelling in my last note.",
]


def build(store, filler_per_fact=4):
    """Store every fact among filler turns; return {fact index: node id}."""
    expected, turn = {}, 0

    def add(text):
        nonlocal turn
        node = StateNode("wf", "a", conversation_id="c", turn_start=turn, turn_end=turn)
        store.commit(nodes=[node], messages=[
            MessageRecord("wf", "a", "c", turn, "user", text),
            MessageRecord("wf", "a", "c", turn, "assistant", "Understood."),
        ])
        turn += 1
        return node.node_id

    for index, (fact, _) in enumerate(CASES):
        expected[index] = add(fact)
        for offset in range(filler_per_fact):
            add(FILLER[(index * filler_per_fact + offset) % len(FILLER)])
    return expected


def identifier_recall(store, embedder):
    """Near-identical records that differ only in a reference code."""
    codes = [f"INV-{4000 + 37 * i}" for i in range(60)]
    nodes = []
    for turn, code in enumerate(codes):
        node = StateNode("wf", "ids", conversation_id="c", turn_start=turn, turn_end=turn)
        store.commit(nodes=[node], messages=[MessageRecord(
            "wf", "ids", "c", turn, "user", f"Invoice {code} is waiting for approval.")])
        nodes.append(node.node_id)
    store.wait_for_embeddings(120)

    def score():
        top1 = sum(
            [h.node.node_id for h in store.search("wf", "ids", f"What about {code}?", 1)]
            == [node_id] for code, node_id in zip(codes, nodes))
        return f"recall@1 {top1 / len(codes):5.0%}"

    def vector_score():
        top1 = 0
        for code, node_id in zip(codes, nodes):
            found = store.backend.vector_search(
                "wf", "ids", embedder.embed_query(f"What about {code}?"), 1)
            top1 += store.backend.node_id_for_turn(
                "wf", "ids", "c", found[0].turn) == node_id
        return f"recall@1 {top1 / len(codes):5.0%}"

    print(f"\n{len(codes)} look-alike records, asked for by reference code")
    store._embedder = None
    print("  keyword only             " + score())
    store._embedder = embedder
    print("  vector only              " + vector_score())
    print("  combined                 " + score())


def recall(find, expected):
    """Share of questions whose node is in the top 1 and the top 3."""
    top1 = top3 = 0
    for index, (_, question) in enumerate(CASES):
        found = find(question)
        top1 += expected[index] in found[:1]
        top3 += expected[index] in found[:3]
    return f"recall@1 {top1 / len(CASES):5.0%}   recall@3 {top3 / len(CASES):5.0%}"


def percentiles(samples):
    ordered = sorted(samples)
    return (f"median {statistics.median(ordered) * 1000:6.1f} ms   "
            f"p95 {ordered[int(len(ordered) * 0.95)] * 1000:6.1f} ms")


def timed(function, arguments):
    samples = []
    for argument in arguments:
        start = time.perf_counter()
        function(argument)
        samples.append(time.perf_counter() - start)
    return samples


def cross_agent(embedder, agents=("a", "b", "c"), filler_per_fact=4):
    """The same facts spread over several agents; an agent that heard none of them searches
    across the graph (``also_agents``).  Shows what the wider search finds, and what it costs."""
    with tempfile.TemporaryDirectory() as directory:
        with MemoryStore(f"{directory}/graph.db", embedder=embedder, vector_timeout=None) as store:
            turns = {agent: 0 for agent in agents}
            expected = {}

            def add(agent, text):
                node = StateNode("wf", agent, conversation_id=f"c-{agent}",
                                 turn_start=turns[agent], turn_end=turns[agent])
                store.commit(nodes=[node], messages=[
                    MessageRecord("wf", agent, f"c-{agent}", turns[agent], "user", text),
                    MessageRecord("wf", agent, f"c-{agent}", turns[agent], "assistant", "Noted.")])
                turns[agent] += 1
                return node.node_id

            for index, (fact, _) in enumerate(CASES):
                agent = agents[index % len(agents)]
                expected[index] = add(agent, fact)
                for offset in range(filler_per_fact):
                    add(agent, FILLER[(index * filler_per_fact + offset) % len(FILLER)])
            store.wait_for_embeddings(120)

            def asked(who, also):
                return lambda q: [h.node.node_id for h in store.search(
                    "wf", who, q, limit=3, also_agents=also)]

            print(f"\n{len(CASES)} questions, the facts spread over {len(agents)} agents")
            print("  the asker's own notes    " + recall(asked("a", ()), expected)
                  + "   (agent a: its third of the facts)")
            print("  whole graph, new asker   " + recall(asked("q", agents), expected))
            print("  whole graph, agent a     " + recall(asked("a", agents[1:]), expected))
            questions = [q for _, q in CASES] * 3
            print("  search cost by agents searched")
            for count in range(len(agents) + 1):
                also = agents[:count]
                print(f"    {count + 1} agent(s)            " + percentiles(timed(
                    lambda q: store.search("wf", "q", q, limit=3, also_agents=also),
                    [q + " please" for q in questions])))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", help="model directory (default: bundled model)")
    args = parser.parse_args()

    start = time.perf_counter()
    embedder = FastEmbedEmbedder(model_dir=args.model_dir)
    print(f"model load                 {time.perf_counter() - start:.2f} s")

    with tempfile.TemporaryDirectory() as directory:
        with MemoryStore(f"{directory}/eval.db", embedder=embedder,
                         vector_timeout=None) as store:
            expected = build(store)
            store.wait_for_embeddings(120)
            print(f"\n{len(CASES)} reworded questions over {len(CASES) * 5} turns")

            def vector_only(question):
                found = store.backend.vector_search(
                    "wf", "a", embedder.embed_query(question), 12)
                return list(dict.fromkeys(
                    store.backend.node_id_for_turn("wf", "a", m.conversation_id, m.turn)
                    for m in found))

            def combined(question):
                return [h.node.node_id for h in store.search("wf", "a", question, limit=3)]

            store._embedder = None  # keyword channel on its own
            print("  keyword only             " + recall(combined, expected))
            store._embedder = embedder
            print("  vector only              " + recall(vector_only, expected))
            print("  combined                 " + recall(combined, expected))
            for index, (fact, question) in enumerate(CASES):
                if expected[index] not in combined(question):
                    print(f"    missed: {question!r} -> {fact!r}")

            identifier_recall(store, embedder)
            cross_agent(embedder)

            questions = [q for _, q in CASES] * 5
            print("\nlatency")
            print("  embed one question       "
                  + percentiles(timed(embedder.embed_query, questions)))
            print(f"  search, {len(CASES) * 5} turns         "
                  + percentiles(timed(combined, [q + " please" for q in questions])))

    with tempfile.TemporaryDirectory() as directory:
        with MemoryStore(f"{directory}/large.db", embedder=embedder,
                         vector_timeout=None) as store:
            start = time.perf_counter()
            build(store, filler_per_fact=82)
            store.wait_for_embeddings(600)
            turns = len(CASES) * 83
            print(f"  index {turns} turns         "
                  f"{time.perf_counter() - start:6.1f} s (background)")
            questions = [q for _, q in CASES] * 5
            print(f"  search, {turns} turns       " + percentiles(timed(
                lambda q: store.search("wf", "a", q), questions)))

            build_more = [f"Note {i}: the shipment schedule changed again." * 20
                          for i in range(400)]
            store.commit(messages=[
                MessageRecord("wf", "a", "busy", i, "user", text)
                for i, text in enumerate(build_more)])
            store.flush()
            print("  search while indexing    " + percentiles(timed(
                lambda q: store.search("wf", "a", q + " now"), questions[:40])))


if __name__ == "__main__":
    main()
