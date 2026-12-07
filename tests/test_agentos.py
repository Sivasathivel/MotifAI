"""Tests for motif_ai.agentos: using AgentOS services instead of the local defaults.

A fake AgentOS runs in-process as real gRPC servers.  Its state service keeps the
data in a SQLiteBackend, so the whole MemoryStore can run against it.
"""

import datetime
import ipaddress
import logging
import threading
import time
from concurrent import futures

import grpc
import pytest

from motif_ai import MemoryStore, MemoryStoreError, MessageRecord, SQLiteBackend, StateNode
from motif_ai.agentos import (
    API_KEY_HEADER,
    AgentOSSettings,
    GrpcEmbedder,
    GrpcMemoryBackend,
    backend_from_env,
)
from motif_ai.agentos.memory_client import (
    message_from_proto,
    message_to_proto,
    node_from_proto,
    node_to_proto,
)
from motif_ai.agentos.v1 import embedder_pb2 as epb
from motif_ai.agentos.v1 import embedder_pb2_grpc as epb_grpc
from motif_ai.agentos.v1 import memory_pb2 as pb
from motif_ai.agentos.v1 import memory_pb2_grpc as pb_grpc
from motif_ai.core import memory
from test_memory import FakeEmbedder

ENV = (
    "MOTIF_AGENTOS_STATE_DB_BACKEND", "MOTIF_AGENTOS_EMBEDDER_BACKEND",
    "MOTIF_AGENTOS_API_KEY", "MOTIF_AGENTOS_CA_FILE",
    "MOTIF_AGENTOS_ALLOW_INSECURE", "MOTIF_AGENTOS_TIMEOUT",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(memory, "default_embedder", FakeEmbedder)


# ---------------------------------------------------------------------------
# A fake AgentOS
# ---------------------------------------------------------------------------

class StateService(pb_grpc.MemoryServiceServicer):
    def __init__(self, vectors=True, api_version="v1"):
        self.backend = SQLiteBackend(":memory:")
        self.vectors, self.api_version = vectors, api_version
        self.calls = []

    def _record(self, name):
        self.calls.append(name)

    def Describe(self, request, context):
        self._record("Describe")
        return pb.Capabilities(api_version=self.api_version, vectors=self.vectors)

    def Write(self, request, context):
        self._record("Write")
        self.backend.write([node_from_proto(n) for n in request.nodes],
                           [message_from_proto(m) for m in request.messages])
        return pb.WriteResponse()

    def MaxSeq(self, request, context):
        return pb.MaxSeqResponse(seq=self.backend.max_seq())

    def LatestVersions(self, request, context):
        return pb.LatestVersionsResponse(versions=[
            pb.NodeVersion(workflow_id=w, node_id=n, version=v)
            for (w, n), v in self.backend.latest_versions().items()])

    def GetNode(self, request, context):
        node = self.backend.get_node(request.workflow_id, request.node_id)
        return pb.GetNodeResponse(node=node_to_proto(node) if node else None)

    def _nodes(self, method, request):
        found = method(
            request.workflow_id,
            request.agent_id if request.HasField("agent_id") else None,
            request.up_to_seq if request.HasField("up_to_seq") else None)
        return pb.NodesResponse(nodes=[node_to_proto(n) for n in found])

    def NodeRows(self, request, context):
        return self._nodes(self.backend.node_rows, request)

    def LatestNodes(self, request, context):
        return self._nodes(self.backend.latest_nodes, request)

    def CurrentState(self, request, context):
        import json

        state = self.backend.current_state(
            request.workflow_id, request.agent_id,
            request.up_to_seq if request.HasField("up_to_seq") else None)
        return pb.CurrentStateResponse(state_json=json.dumps(state))

    def NodeIdForTurn(self, request, context):
        found = self.backend.node_id_for_turn(
            request.workflow_id, request.agent_id, request.conversation_id, request.turn)
        return pb.NodeIdForTurnResponse(node_id=found)

    def GetMessages(self, request, context):
        found = self.backend.get_messages(
            request.workflow_id, request.agent_id,
            request.conversation_id if request.HasField("conversation_id") else None,
            request.turn_start if request.HasField("turn_start") else None,
            request.turn_end if request.HasField("turn_end") else None)
        return pb.MessagesResponse(messages=[message_to_proto(m) for m in found])

    def SearchNodes(self, request, context):
        found = self.backend.search_nodes(
            request.workflow_id, request.agent_id, request.query, request.limit)
        return pb.NodesResponse(nodes=[node_to_proto(n) for n in found])

    def SearchMessages(self, request, context):
        found = self.backend.search_messages(
            request.workflow_id, request.agent_id, request.query, request.limit)
        return pb.MessagesResponse(messages=[message_to_proto(m) for m in found])

    def EnableVectors(self, request, context):
        self.backend.enable_vectors(request.model_id, request.model_version, request.dimension)
        return pb.EnableVectorsResponse()

    def UnembeddedMessages(self, request, context):
        return pb.MessagesResponse(
            messages=[message_to_proto(m) for m in self.backend.unembedded_messages()])

    def AddEmbeddings(self, request, context):
        self.backend.add_embeddings(
            message_from_proto(request.message), [list(v.values) for v in request.vectors])
        return pb.AddEmbeddingsResponse()

    def VectorSearch(self, request, context):
        found = self.backend.vector_search(
            request.workflow_id, request.agent_id, list(request.vector.values), request.limit)
        return pb.MessagesResponse(messages=[message_to_proto(m) for m in found])


class EmbedderService(epb_grpc.EmbedderServiceServicer):
    def __init__(self, delay=0.0, dimension=None):
        self.model = FakeEmbedder()
        self.delay, self.dimension = delay, dimension or self.model.dimension
        self.calls = []

    def Describe(self, request, context):
        self.calls.append("Describe")
        return epb.EmbedderInfo(
            model_id=self.model.model_id, model_version=self.model.model_version,
            dimension=self.dimension, max_tokens=self.model.max_tokens,
            symmetric=self.model.symmetric)

    def Chunk(self, request, context):
        return epb.ChunkResponse(chunks=self.model.chunk(request.text))

    def EmbedDocuments(self, request, context):
        self.calls.append("EmbedDocuments")
        return epb.EmbedDocumentsResponse(vectors=[
            pb.Vector(values=v) for v in self.model.embed_documents(list(request.texts))])

    def EmbedQuery(self, request, context):
        self.calls.append("EmbedQuery")
        time.sleep(self.delay)
        return epb.EmbedQueryResponse(vector=pb.Vector(values=self.model.embed_query(request.text)))


class RequireKey(grpc.ServerInterceptor):
    def __init__(self, key):
        self.key, self.seen = key, []

    def intercept_service(self, continuation, details):
        sent = dict(details.invocation_metadata).get(API_KEY_HEADER)
        self.seen.append(sent)
        if sent != self.key:
            def deny(request, context):
                context.abort(grpc.StatusCode.UNAUTHENTICATED, "invalid API key")
            return grpc.unary_unary_rpc_method_handler(deny)
        return continuation(details)


def _serve(servicers, key=None, tls=None):
    """Start a server; returns (server, port, interceptor)."""
    interceptor = RequireKey(key) if key else None
    server = grpc.server(
        futures.ThreadPoolExecutor(8), interceptors=[interceptor] if interceptor else [])
    state, embedder = servicers
    if state is not None:
        pb_grpc.add_MemoryServiceServicer_to_server(state, server)
    if embedder is not None:
        epb_grpc.add_EmbedderServiceServicer_to_server(embedder, server)
    if tls:
        port = server.add_secure_port(
            "localhost:0", grpc.ssl_server_credentials([(tls["key"], tls["cert"])]))
    else:
        port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, port, interceptor


@pytest.fixture
def agentos():
    """Start fake AgentOS servers; stopped at the end of the test."""
    servers = []

    def start(state=None, embedder=None, key=None, tls=None):
        server, port, interceptor = _serve((state, embedder), key, tls)
        servers.append(server)
        return port, interceptor

    yield start
    for server in servers:
        server.stop(0)


@pytest.fixture
def plaintext(monkeypatch):
    monkeypatch.setenv("MOTIF_AGENTOS_ALLOW_INSECURE", "1")
    monkeypatch.setenv("MOTIF_AGENTOS_TIMEOUT", "5")


def _certificate(tmp_path):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([
            x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    key_pem = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption())
    path = tmp_path / "ca.pem"
    path.write_bytes(cert_pem)
    return {"cert": cert_pem, "key": key_pem, "ca_file": str(path)}


def _node(**kwargs):
    return StateNode(**{"workflow_id": "wf", "agent_id": "a", **kwargs})


def _msg(turn, content, role="user"):
    return MessageRecord("wf", "a", "c1", turn, role, content)


# ---------------------------------------------------------------------------
# Choosing the services
# ---------------------------------------------------------------------------

def test_without_agentos_the_defaults_are_used():
    with MemoryStore() as store:
        assert isinstance(store.backend, SQLiteBackend)
        assert isinstance(store._embedder, FakeEmbedder)


def test_state_service_is_used_when_the_variable_is_set(agentos, plaintext, monkeypatch):
    service = StateService()
    port, _ = agentos(state=service)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    with MemoryStore(db_path="/nonexistent/ignored.db", vector_timeout=5) as store:
        assert isinstance(store.backend, GrpcMemoryBackend)
        node = _node(conversation_id="c1", turn_start=0, turn_end=0, topic="tariffs")
        node.set_state("rate", 0.1, pinned=True)
        store.commit(nodes=[node], messages=[_msg(0, "The steel tariff is ten percent.")])
        store.flush()
        store.wait_for_embeddings(10)
        assert [m.content for m in store.get_messages("wf", "a")] == [
            "The steel tariff is ten percent."]
        assert store.get_node("wf", node.node_id).state_variables["rate"]["value"] == 0.1
        assert store.current_state("wf", "a")["state_variables"]["rate"]["value"] == 0.1
        assert store.search("wf", "a", "steel")[0].node.node_id == node.node_id
        # a reworded question is found by vector search through the service
        assert store.search("wf", "a", "which duty applies to metal")[0].sources == ("vector",)
    # the data is in AgentOS, not in a local file
    assert service.backend.get_node("wf", node.node_id) is not None


def test_restarting_continues_the_sequence_from_agentos(agentos, plaintext, monkeypatch):
    service = StateService()
    port, _ = agentos(state=service)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    with MemoryStore() as store:
        first = _node(conversation_id="c1")
        store.commit(nodes=[first], messages=[_msg(0, "one")])
    with MemoryStore() as store:
        second = _node(conversation_id="c1", turn_start=1, turn_end=1)
        store.commit(nodes=[second], messages=[_msg(1, "two")])
        store.flush()
        assert second.seq > first.seq
        assert list(store.replay("wf", "a")) == [first.node_id, second.node_id]


def test_embedder_alone_leaves_the_local_database(agentos, plaintext, monkeypatch):
    embedder = EmbedderService()
    port, _ = agentos(embedder=embedder)
    monkeypatch.setenv("MOTIF_AGENTOS_EMBEDDER_BACKEND", f"grpc://127.0.0.1:{port}")
    with MemoryStore(vector_timeout=5) as store:
        assert isinstance(store.backend, SQLiteBackend)
        assert isinstance(store._embedder, GrpcEmbedder)
        assert store._embedder.model_id == "fake" and store._embedder.dimension == 64
        node = _node(conversation_id="c1")
        store.commit(nodes=[node], messages=[_msg(0, "The steel tariff is ten percent.")])
        store.wait_for_embeddings(10)
        assert store.search("wf", "a", "which levy applies")[0].sources == ("vector",)
    assert "EmbedDocuments" in embedder.calls and "EmbedQuery" in embedder.calls


def test_explicit_arguments_win(agentos, plaintext, monkeypatch):
    state, embedder = StateService(), EmbedderService()
    state_port, _ = agentos(state=state)
    embedder_port, _ = agentos(embedder=embedder)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{state_port}")
    monkeypatch.setenv("MOTIF_AGENTOS_EMBEDDER_BACKEND", f"grpc://127.0.0.1:{embedder_port}")
    mine = SQLiteBackend(":memory:")
    with MemoryStore(backend=mine, embedder=FakeEmbedder()) as store:
        assert store.backend is mine
        assert isinstance(store._embedder, FakeEmbedder)
    assert state.calls == [] and embedder.calls == []


# ---------------------------------------------------------------------------
# AgentOS that cannot be used: no silent fallback
# ---------------------------------------------------------------------------

def _closed_port():
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.parametrize("variable", [
    "MOTIF_AGENTOS_STATE_DB_BACKEND", "MOTIF_AGENTOS_EMBEDDER_BACKEND"])
@pytest.mark.parametrize("require_vectors", [True, False])
def test_unreachable_service_raises(monkeypatch, variable, require_vectors):
    monkeypatch.setenv("MOTIF_AGENTOS_ALLOW_INSECURE", "1")
    monkeypatch.setenv("MOTIF_AGENTOS_TIMEOUT", "1")
    monkeypatch.setenv(variable, f"grpc://127.0.0.1:{_closed_port()}")
    with pytest.raises(MemoryStoreError, match="failed"):
        MemoryStore(require_vectors=require_vectors)


def test_a_failed_start_does_not_leave_a_connection_open(agentos, plaintext, monkeypatch):
    state = StateService()
    state_port, _ = agentos(state=state)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{state_port}")
    monkeypatch.setenv("MOTIF_AGENTOS_TIMEOUT", "1")
    monkeypatch.setenv("MOTIF_AGENTOS_EMBEDDER_BACKEND", f"grpc://127.0.0.1:{_closed_port()}")
    with pytest.raises(MemoryStoreError):
        MemoryStore()
    assert not [t for t in threading.enumerate() if t.name.startswith("motif-memory")]


def test_state_service_without_vectors(agentos, plaintext, monkeypatch, caplog):
    port, _ = agentos(state=StateService(vectors=False))
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    with pytest.raises(MemoryStoreError, match="does not support vector search"):
        MemoryStore()
    with caplog.at_level(logging.WARNING):
        with MemoryStore(require_vectors=False) as store:
            assert not store.vectors_enabled
            node = _node(conversation_id="c1")
            store.commit(nodes=[node], messages=[_msg(0, "steel tariff")])
            store.flush()
            assert store.search("wf", "a", "steel")[0].node.node_id == node.node_id


def test_other_api_version_is_refused(agentos, plaintext, monkeypatch):
    port, _ = agentos(state=StateService(api_version="v2"))
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpc://127.0.0.1:{port}")
    with pytest.raises(MemoryStoreError, match="needs 'v1'"):
        MemoryStore()


def test_incomplete_embedder_description_is_refused(agentos, plaintext, monkeypatch):
    port, _ = agentos(embedder=EmbedderService(dimension=-1))
    monkeypatch.setenv("MOTIF_AGENTOS_EMBEDDER_BACKEND", f"grpc://127.0.0.1:{port}")
    with pytest.raises(MemoryStoreError, match="incomplete"):
        MemoryStore()


def test_slow_embedder_never_breaks_a_search(agentos, plaintext, monkeypatch):
    service = EmbedderService()
    port, _ = agentos(embedder=service)
    monkeypatch.setenv("MOTIF_AGENTOS_EMBEDDER_BACKEND", f"grpc://127.0.0.1:{port}")
    monkeypatch.setenv("MOTIF_AGENTOS_TIMEOUT", "0.3")
    with MemoryStore(vector_timeout=0.2) as store:
        service.delay = 1.0  # slow only after the start-up check
        node = _node(conversation_id="c1")
        store.commit(nodes=[node], messages=[_msg(0, "steel tariff")])
        store.flush()
        start = time.monotonic()
        hits = store.search("wf", "a", "steel")
        assert hits[0].node.node_id == node.node_id and hits[0].sources == ("keyword",)
        assert time.monotonic() - start < 0.9


# ---------------------------------------------------------------------------
# Channel and call credentials
# ---------------------------------------------------------------------------

def test_plaintext_needs_an_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", "grpc://127.0.0.1:1")
    with pytest.raises(MemoryStoreError, match="ALLOW_INSECURE"):
        MemoryStore()


def test_api_key_is_never_sent_over_plaintext(monkeypatch):
    monkeypatch.setenv("MOTIF_AGENTOS_ALLOW_INSECURE", "1")
    monkeypatch.setenv("MOTIF_AGENTOS_API_KEY", "secret-key-123")
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", "grpc://127.0.0.1:1")
    with pytest.raises(MemoryStoreError, match="refusing to send") as caught:
        MemoryStore()
    assert "secret-key-123" not in str(caught.value)


def test_unknown_scheme_is_rejected(monkeypatch):
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", "http://example.com")
    with pytest.raises(MemoryStoreError, match="grpcs://"):
        MemoryStore()


@pytest.mark.parametrize("value", ["abc", "0", "-3"])
def test_bad_timeout_is_rejected(monkeypatch, value):
    monkeypatch.setenv("MOTIF_AGENTOS_TIMEOUT", value)
    with pytest.raises(MemoryStoreError, match="MOTIF_AGENTOS_TIMEOUT"):
        AgentOSSettings.from_env()


def test_tls_with_a_ca_file_and_api_key(agentos, tmp_path, monkeypatch):
    material = _certificate(tmp_path)
    service = StateService()
    port, interceptor = agentos(state=service, key="secret-key-123", tls=material)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpcs://localhost:{port}")
    monkeypatch.setenv("MOTIF_AGENTOS_CA_FILE", material["ca_file"])
    monkeypatch.setenv("MOTIF_AGENTOS_API_KEY", "secret-key-123")
    monkeypatch.setenv("MOTIF_AGENTOS_TIMEOUT", "5")
    with MemoryStore(vector_timeout=5) as store:
        node = _node(conversation_id="c1")
        store.commit(nodes=[node], messages=[_msg(0, "steel tariff")])
        store.flush()
        assert store.get_node("wf", node.node_id) is not None
    assert interceptor.seen and set(interceptor.seen) == {"secret-key-123"}


def test_wrong_api_key_is_refused_without_leaking_it(agentos, tmp_path, monkeypatch):
    material = _certificate(tmp_path)
    port, _ = agentos(state=StateService(), key="right-key", tls=material)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpcs://localhost:{port}")
    monkeypatch.setenv("MOTIF_AGENTOS_CA_FILE", material["ca_file"])
    monkeypatch.setenv("MOTIF_AGENTOS_API_KEY", "wrong-key-999")
    monkeypatch.setenv("MOTIF_AGENTOS_TIMEOUT", "5")
    with pytest.raises(MemoryStoreError, match="UNAUTHENTICATED") as caught:
        MemoryStore()
    assert "wrong-key-999" not in str(caught.value)
    assert "wrong-key-999" not in repr(AgentOSSettings.from_env())


def test_an_untrusted_certificate_is_refused(agentos, tmp_path, monkeypatch):
    material = _certificate(tmp_path)
    port, _ = agentos(state=StateService(), tls=material)
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", f"grpcs://localhost:{port}")
    monkeypatch.setenv("MOTIF_AGENTOS_TIMEOUT", "2")  # no CA file: system trust only
    with pytest.raises(MemoryStoreError):
        MemoryStore()


def test_missing_ca_file_is_reported(monkeypatch):
    monkeypatch.setenv("MOTIF_AGENTOS_STATE_DB_BACKEND", "grpcs://localhost:1")
    monkeypatch.setenv("MOTIF_AGENTOS_CA_FILE", "/nonexistent/ca.pem")
    with pytest.raises(MemoryStoreError, match="MOTIF_AGENTOS_CA_FILE"):
        MemoryStore()


# ---------------------------------------------------------------------------
# Records survive the trip
# ---------------------------------------------------------------------------

def test_node_and_message_round_trip():
    node = _node(conversation_id="c1", turn_start=2, turn_end=4, topic="t", intent="i",
                 summary="s", parent_node_ids=["p"], refs=[{"agent_id": "b", "node_id": "n"}],
                 status="merged", merged_into="m", version=3, seq=9)
    node.set_state("k", {"nested": [1, 2]}, pinned=True)
    node.set_belief("b", "v", confidence=0.5, decay=0.8)
    node.set_agent_belief("other", "x", "y")
    assert node_from_proto(node_to_proto(node)) == node
    proto = node_to_proto(node)
    assert proto.topic == "t" and proto.intent == "i" and "k" in proto.state_text

    full = MessageRecord("wf", "a", "c", 1, "tool", "text", "call", "tcall", 12.5, 4)
    empty = MessageRecord("wf", "a", "c", 1, "assistant", None)
    assert message_from_proto(message_to_proto(full)) == full
    assert message_from_proto(message_to_proto(empty)) == empty
    assert message_from_proto(message_to_proto(
        MessageRecord("wf", "a", "c", 1, "user", ""))).content == ""


def test_backend_from_env_is_none_without_agentos():
    assert backend_from_env() is None
