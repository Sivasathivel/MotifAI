"""Forking memory held by an AgentOS state service (MEMCHG-5, contract: Capabilities.forks)."""
from __future__ import annotations

import grpc
import pytest

from motif_ai import MemoryStore, MessageRecord, SQLiteBackend, StateNode
from motif_ai.agentos import GrpcMemoryBackend
from motif_ai.agentos.v1 import memory_pb2 as pb
from motif_ai.core.exceptions import ForkUnavailableError

from test_agentos import (StateService, agentos, clean_environment,  # noqa: F401  (fixtures)
                          plaintext)


class ForkingService(StateService):
    """A fake AgentOS that can fork: each fork is a new backend served on a port of its own."""

    def __init__(self, start, **kwargs):
        super().__init__(**kwargs)
        self.start, self.forks = start, {}

    def Describe(self, request, context):
        self._record("Describe")
        return pb.Capabilities(api_version="v1", vectors=self.vectors, forks=True)

    def Fork(self, request, context):
        self._record("Fork")
        if request.branch_id in self.forks:
            context.abort(grpc.StatusCode.ALREADY_EXISTS, "branch exists")
        fork = StateService(vectors=False)
        with fork.backend._write_lock, fork.backend._writer:
            self.backend.copy_as_of(fork.backend._writer, request.up_to_seq,
                                    list(request.workflow_ids) or None)
        port, _ = self.start(state=fork)
        self.forks[request.branch_id] = fork
        return pb.ForkResponse(url=f"grpc://127.0.0.1:{port}")

    def DropFork(self, request, context):
        self._record("DropFork")
        self.forks.pop(request.branch_id, None)
        return pb.DropForkResponse()


def msg(turn, text, role="user"):
    return MessageRecord("wf", "a", "c1", turn, role, text)


def test_a_state_service_that_forks_gives_a_separate_store(agentos, plaintext, monkeypatch):
    service = ForkingService(agentos)
    port, _ = agentos(state=service)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    with MemoryStore(require_vectors=False, vectors=False) as store:
        assert isinstance(store.backend, GrpcMemoryBackend) and store.backend.supports_forks
        store.commit(messages=[msg(0, "before"), msg(0, "reply", "assistant")],
                     nodes=[StateNode(workflow_id="wf", agent_id="a", conversation_id="c1",
                                      topic="t", summary="s")])
        store.flush()
        cut = store.current_seq
        store.commit(messages=[msg(1, "after"), msg(1, "reply", "assistant")])
        store.flush()
        fork = store.fork(cut, "branch-1")
        try:
            assert [m.content for m in fork.get_messages("wf", "a")] == ["before", "reply"]
            fork.commit(messages=[msg(5, "only in the fork")])
            fork.flush()
        finally:
            fork.close()
        assert [m.content for m in store.get_messages("wf", "a")] == [
            "before", "reply", "after", "reply"]
        assert "Fork" in service.calls
        with pytest.raises(ForkUnavailableError, match="could not fork"):
            store.fork(cut, "branch-1")                       # the service refuses a repeat
        store.drop_fork("branch-1")
        assert "branch-1" not in service.forks and "DropFork" in service.calls


def test_a_state_service_without_forks_says_so(agentos, plaintext, monkeypatch):
    service = StateService()                                  # forks=False (the v1 default)
    port, _ = agentos(state=service)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    with MemoryStore(require_vectors=False, vectors=False) as store:
        assert not store.backend.supports_forks
        with pytest.raises(ForkUnavailableError, match="does not offer forks"):
            store.fork(0, "x")
        with pytest.raises(ForkUnavailableError, match="does not offer forks"):
            store.drop_fork("x")


def test_a_fork_answer_without_a_url_is_refused(agentos, plaintext, monkeypatch):
    class Silent(ForkingService):
        def Fork(self, request, context):
            return pb.ForkResponse()

    port, _ = agentos(state=Silent(agentos))
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    with MemoryStore(require_vectors=False, vectors=False) as store:
        with pytest.raises(ForkUnavailableError, match="without the url"):
            store.fork(0, "x")


def test_dropping_a_file_fork_removes_its_files(tmp_path):
    with MemoryStore(str(tmp_path / "m.db"), require_vectors=False, vectors=False) as store:
        store.commit(messages=[msg(0, "x")])
        store.flush()
        store.fork(store.current_seq, "gone").close()
        import os
        files = [n for n in os.listdir(tmp_path) if "~fork~gone" in n]
        assert files
        store.drop_fork("gone")
        assert not [n for n in os.listdir(tmp_path) if "~fork~gone" in n]
        store.drop_fork("gone")                               # already gone: not an error
        store.fork(store.current_seq, "gone").close()         # and the id is free again
