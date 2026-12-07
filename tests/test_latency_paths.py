"""send_async keeps the event loop free during retrieval; a repeated search question is embedded once."""

import asyncio
import json
import time

from motif_ai import AgentNode, CustomLLM, MaintenanceConfig, MemoryConfig, MemoryStore, MessageRecord, StateNode, Workflow
from motif_ai.core import memory
from test_memory import FakeEmbedder


class CountingEmbedder(FakeEmbedder):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)
        return super().embed_query(text)


def test_a_repeated_search_question_is_embedded_once(tmp_path):
    emb = CountingEmbedder()
    with MemoryStore(str(tmp_path / "m.db"), embedder=emb, vector_timeout=None) as store:
        node = StateNode("wf", "a", conversation_id="c", turn_start=0, turn_end=0)
        store.commit(nodes=[node], messages=[MessageRecord("wf", "a", "c", 0, "user", "the vault code is 4711")])
        store.wait_for_embeddings(30)
        first = [h.node.node_id for h in store.search("wf", "a", "vault code?", limit=3)]
        again = [h.node.node_id for h in store.search("wf", "a", "vault code?", limit=3)]
        assert first == again and first
        assert emb.queries.count("vault code?") == 1


def test_retrieval_does_not_block_the_event_loop(monkeypatch):
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)

    def reply(prompt, context=None, **kw):
        return "Ok. <motif_state>" + json.dumps({"topic": "t", "summary": "s"}) + "</motif_state>"

    class W(Workflow):
        def __init__(self):
            super().__init__("loop-wf", memory=MemoryConfig(
                durable=False, maintenance=MaintenanceConfig(enabled=False)))
            self.a = AgentNode(self, "A", role="r", llm=CustomLLM(reply))

    wf = W()
    original = wf.agent_states["A"].memory.prepare

    def slow(*a, **k):
        time.sleep(0.3)
        return original(*a, **k)

    wf.agent_states["A"].memory.prepare = slow

    async def main():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        task = asyncio.create_task(ticker())
        await wf.send_async("A", "hello")
        task.cancel()
        return ticks

    assert asyncio.run(main()) >= 15      # a blocked loop would tick about once
    wf.close_sync()


def test_batched_turn_lookup_gives_the_same_nodes_as_one_at_a_time(tmp_path):
    import random
    rng = random.Random(7)
    with MemoryStore(str(tmp_path / "t.db"), embedder=None) as store:
        for agent in ("a", "b"):
            for conversation in ("c1", "c2"):
                for _ in range(25):
                    start = rng.randint(0, 40)
                    node = StateNode("wf", agent, conversation_id=conversation,
                                     turn_start=start, turn_end=start + rng.randint(0, 6))
                    store.commit(nodes=[node])
        store.flush()
        keys = [(a, c, t) for a in ("a", "b") for c in ("c1", "c2", "c3") for t in range(-1, 50)]
        batched = store.backend.node_ids_for_turns("wf", keys + keys[:20])
        for agent, conversation, turn in keys:
            assert batched[(agent, conversation, turn)] == store.backend.node_id_for_turn(
                "wf", agent, conversation, turn)
