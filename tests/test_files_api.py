"""M8g-1: Files APIs (``LLM.upload`` / ``delete_file``): OpenAI, Azure, Anthropic, Gemini; the checks before
anything is sent, streaming from the file, retries, credentials, and the refusal where a format has no such API.
Every wire shape is from documentation (no live check: RG-1)."""
from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from motif_ai import events
from motif_ai.core.exceptions import LLMError
from motif_ai.core.llm import LLM, Message
from motif_ai.core.providers import files as files_mod
from motif_ai.core.providers.azure import AzureOpenAIChat
from motif_ai.core.providers.files import FileSource, MultipartBody, StreamBody, safe_name
from motif_ai.core.providers.media import DocumentPart, ImagePart, MediaLimits

PDF = b"%PDF-1.4\n" + b"x" * 5000
JSON = {"Content-Type": "application/json"}


@pytest.fixture
def server():
    """Serves ``state['answers']`` as ``(status, headers, body)`` for POST, GET and DELETE; records every request."""
    state = {"answers": [], "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def _go(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            state["requests"].append({"method": self.command, "path": self.path, "headers": dict(self.headers), "raw": raw})
            status, headers, body = state["answers"].pop(0)
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET = do_DELETE = _go

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{srv.server_port}"
    yield state
    srv.shutdown()


def llm_for(server, provider, **kw):
    return LLM(endpoint=server["url"], model="m", api_key="sk-secret-key", provider=provider,
               max_retries=kw.pop("max_retries", 1), retry_base_delay=0.01, **kw)


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(PDF)
    return path


# -- OpenAI and Azure ---------------------------------------------------------------------------------

@pytest.mark.parametrize("provider", ["openai", "openai-responses"])
def test_openai_upload_sends_a_multipart_form_and_returns_a_part_with_the_id(server, pdf, provider):
    server["answers"] = [(200, JSON, {"id": "file-abc123", "object": "file"})]
    part = llm_for(server, provider).upload(pdf)
    sent = server["requests"][0]
    assert sent["method"] == "POST" and sent["path"] == "/v1/files"
    assert sent["headers"]["Authorization"] == "Bearer sk-secret-key"
    assert sent["headers"]["Content-Type"].startswith("multipart/form-data; boundary=")
    assert int(sent["headers"]["Content-Length"]) == len(sent["raw"]) and "Transfer-Encoding" not in sent["headers"]
    assert b'name="purpose"\r\n\r\nuser_data' in sent["raw"]
    assert b'name="file"; filename="report.pdf"\r\nContent-Type: application/pdf' in sent["raw"] and PDF in sent["raw"]
    assert isinstance(part, DocumentPart) and part.file_id == "file-abc123" and part.name == "report.pdf"


def test_the_purpose_is_a_form_field_and_a_part_made_by_upload_is_sent_by_id(server, pdf):
    server["answers"] = [(200, JSON, {"id": "file-1"}), (200, JSON, {"id": "resp_1", "output": [], "status": "completed"})]
    llm = llm_for(server, "openai-responses")
    part = llm.upload(pdf, purpose="assistants")
    assert b"assistants" in server["requests"][0]["raw"]
    try:
        llm.chat([Message("user", "read it", parts=[part])])
    except Exception:                                         # noqa: BLE001  (the stand-in reply is not a real one)
        pass
    sent = json.loads(server["requests"][1]["raw"])
    assert {"type": "input_file", "file_id": "file-1"} in sent["input"][0]["content"]


def test_delete_file_sends_a_delete_for_the_id(server):
    server["answers"] = [(200, JSON, {"id": "file-abc", "deleted": True})]
    llm = llm_for(server, "openai")
    llm.delete_file(llm_part("file-abc"))
    assert (server["requests"][0]["method"], server["requests"][0]["path"]) == ("DELETE", "/v1/files/file-abc")


def llm_part(file_id):
    from motif_ai.core.providers.media import MediaPart
    return MediaPart.from_file_id(file_id, "application/pdf")


@pytest.mark.parametrize("bad", ["../x", "a b", "", "file/../../etc", "x" * 400, "a?b=c"])
def test_an_id_that_could_change_the_address_is_refused(server, bad):
    with pytest.raises(LLMError):
        llm_for(server, "openai").delete_file(bad)
    assert server["requests"] == []


def test_a_reply_without_a_usable_id_is_an_error(server, pdf):
    server["answers"] = [(200, JSON, {"id": "../../x"})]
    with pytest.raises(LLMError, match="usable file id"):
        llm_for(server, "openai").upload(pdf)


def test_a_transient_failure_is_retried_and_a_permanent_one_names_the_server_message_not_the_key(server, pdf):
    server["answers"] = [(503, {"Retry-After": "0"}, {"error": {"message": "busy"}}), (200, JSON, {"id": "file-2"})]
    assert llm_for(server, "openai").upload(pdf).file_id == "file-2"
    assert len(server["requests"]) == 2 and server["requests"][0]["raw"] == server["requests"][1]["raw"].replace(
        server["requests"][1]["raw"].split(b"\r\n")[0], server["requests"][0]["raw"].split(b"\r\n")[0])
    server["answers"] = [(400, JSON, {"error": {"message": "bad purpose"}})]
    with pytest.raises(requests.HTTPError) as caught:
        llm_for(server, "openai").upload(pdf)
    assert "bad purpose" in str(caught.value) and "sk-secret-key" not in str(caught.value)


def test_azure_files_address_follows_the_route(server):
    chat = AzureOpenAIChat()
    llm = LLM(endpoint="https://res.openai.azure.com/openai/v1", model="d", api_key="k", provider=chat)
    assert chat.files_url(llm) == "https://res.openai.azure.com/openai/v1/files"
    assert chat.files_url(llm, "/file-1") == "https://res.openai.azure.com/openai/v1/files/file-1"
    classic = AzureOpenAIChat(api_version="2024-10-21")
    llm = LLM(endpoint="https://res.openai.azure.com", model="d", api_key="k", provider=classic)
    assert classic.files_url(llm) == "https://res.openai.azure.com/openai/files?api-version=2024-10-21"


def test_azure_uploads_with_its_own_key_header(server, pdf):
    server["answers"] = [(200, JSON, {"id": "assistant-9"})]
    llm = LLM(endpoint=server["url"], model="d", api_key="azure-key", provider=AzureOpenAIChat(), max_retries=0)
    assert llm.upload(pdf).file_id == "assistant-9"
    sent = server["requests"][0]
    assert sent["path"] == "/openai/v1/files" and sent["headers"]["api-key"] == "azure-key"


# -- Anthropic ----------------------------------------------------------------------------------------

def test_anthropic_upload_uses_the_beta_header_and_a_message_with_the_file_sends_it_too(server, pdf):
    server["answers"] = [(200, JSON, {"id": "file_011CNha", "type": "file", "filename": "report.pdf"}),
                         (200, JSON, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                                      "usage": {"input_tokens": 1, "output_tokens": 1}, "model": "m"})]
    llm = llm_for(server, "anthropic")
    part = llm.upload(pdf)
    up = server["requests"][0]
    assert up["path"] == "/v1/files" and up["headers"]["anthropic-beta"] == "files-api-2025-04-14"
    assert up["headers"]["x-api-key"] == "sk-secret-key" and "Authorization" not in up["headers"]
    reply = llm.chat([Message("user", "read it", parts=[part])])
    msg = server["requests"][1]
    assert reply.content == "ok" and msg["headers"]["anthropic-beta"] == "files-api-2025-04-14"
    block = json.loads(msg["raw"])["messages"][0]["content"][1]
    assert block["type"] == "document" and block["source"] == {"type": "file", "file_id": "file_011CNha"}


def test_anthropic_messages_without_a_file_do_not_ask_for_the_beta(server):
    server["answers"] = [(200, JSON, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                                      "usage": {"input_tokens": 1, "output_tokens": 1}, "model": "m"})]
    llm_for(server, "anthropic").chat([Message("user", "hi")])
    assert "anthropic-beta" not in server["requests"][0]["headers"]


def test_anthropic_image_file_and_delete(server, tmp_path):
    png = tmp_path / "a.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    server["answers"] = [(200, JSON, {"id": "file_img"}), (200, JSON, {"id": "file_img", "type": "file_deleted"})]
    llm = llm_for(server, "anthropic")
    part = llm.upload(png)
    assert isinstance(part, ImagePart)
    llm.delete_file(part)
    assert (server["requests"][1]["method"], server["requests"][1]["path"]) == ("DELETE", "/v1/files/file_img")
    assert server["requests"][1]["headers"]["anthropic-beta"] == "files-api-2025-04-14"


def test_purpose_is_refused_where_the_provider_has_none(server, pdf):
    with pytest.raises(LLMError, match="purpose"):
        llm_for(server, "anthropic").upload(pdf, purpose="x")
    assert server["requests"] == []


# -- Gemini -------------------------------------------------------------------------------------------

def gemini_answers(server, session_host=None, states=("ACTIVE",)):
    uri = f"{server['url']}/v1beta/files/abc-123"
    session = f"{session_host or server['url']}/upload/session/1"
    answers = [(200, {"x-goog-upload-url": session, **JSON}, {})]
    first, *rest = states
    answers.append((200, JSON, {"file": {"name": "files/abc-123", "uri": uri, "mimeType": "application/pdf",
                                         "state": first}}))
    for state in rest:
        answers.append((200, JSON, {"name": "files/abc-123", "uri": uri, "state": state}))
    server["answers"] = answers
    return uri


def test_gemini_upload_is_resumable_and_the_part_is_the_files_address(server, pdf):
    uri = gemini_answers(server)
    part = llm_for(server, "gemini").upload(pdf)
    start, send = server["requests"]
    assert start["path"] == "/upload/v1beta/files" and start["headers"]["x-goog-api-key"] == "sk-secret-key"
    assert start["headers"]["X-Goog-Upload-Command"] == "start"
    assert start["headers"]["X-Goog-Upload-Header-Content-Length"] == str(len(PDF))
    assert json.loads(start["raw"]) == {"file": {"display_name": "report.pdf"}}
    assert send["path"] == "/upload/session/1" and send["raw"] == PDF
    assert send["headers"]["X-Goog-Upload-Command"] == "upload, finalize"
    assert "x-goog-api-key" not in {k.lower() for k in send["headers"]}          # the key goes only to the API
    assert part.url == uri and part.mime_type == "application/pdf" and part.file_id is None


def test_gemini_polls_a_file_that_is_still_processing(server, pdf, monkeypatch):
    monkeypatch.setattr("motif_ai.core.providers.gemini.time.sleep", lambda s: None)
    gemini_answers(server, states=("PROCESSING", "PROCESSING", "ACTIVE"))
    llm_for(server, "gemini").upload(pdf)
    assert [r["method"] for r in server["requests"]] == ["POST", "POST", "GET", "GET"]
    assert server["requests"][2]["path"] == "/v1beta/files/abc-123"


def test_gemini_file_that_fails_processing_is_an_error(server, pdf, monkeypatch):
    monkeypatch.setattr("motif_ai.core.providers.gemini.time.sleep", lambda s: None)
    gemini_answers(server, states=("PROCESSING", "FAILED"))
    with pytest.raises(LLMError, match="could not process"):
        llm_for(server, "gemini").upload(pdf)


def test_gemini_upload_address_on_another_host_is_not_followed(server, pdf):
    gemini_answers(server, session_host="http://evil.example")
    with pytest.raises(LLMError, match="upload address of its own"):
        llm_for(server, "gemini").upload(pdf)
    assert len(server["requests"]) == 1


def test_gemini_delete_takes_the_address(server):
    server["answers"] = [(200, JSON, {})]
    llm = llm_for(server, "gemini")
    llm.delete_file(f"{server['url']}/v1beta/files/abc-123")
    assert (server["requests"][0]["method"], server["requests"][0]["path"]) == ("DELETE", "/v1beta/files/abc-123")
    with pytest.raises(LLMError):
        llm.delete_file("files/../../x")


def test_a_gemini_file_part_is_sent_as_filedata(server, pdf):
    uri = gemini_answers(server)
    llm = llm_for(server, "gemini")
    part = llm.upload(pdf)
    wire = llm.provider.encode_media(part, "user")
    assert wire == {"fileData": {"mimeType": "application/pdf", "fileUri": uri}}


# -- formats with no Files API --------------------------------------------------------------------------

@pytest.mark.parametrize("provider", ["vertex", "bedrock"])
def test_a_format_without_a_files_api_says_so(provider, pdf):
    from motif_ai.core.providers import get_provider
    from motif_ai.core.providers.vertex import VertexGemini
    chosen = VertexGemini(project="p", location="global") if provider == "vertex" else get_provider(provider)
    llm = LLM(endpoint="http://127.0.0.1:9", model="m", api_key="k", provider=chosen)
    with pytest.raises(LLMError, match="Files API"):
        llm.upload(pdf)


# -- what is checked before anything is sent -----------------------------------------------------------

def test_checks_before_sending(server, tmp_path):
    llm = llm_for(server, "openai")
    empty = tmp_path / "e.pdf"
    empty.write_bytes(b"")
    with pytest.raises(LLMError, match="empty"):
        llm.upload(empty)
    big = tmp_path / "b.pdf"
    big.write_bytes(PDF)
    with pytest.raises(LLMError, match="max_upload_bytes"):
        llm.upload(big, limits=MediaLimits(max_upload_bytes=100))
    with pytest.raises(LLMError, match="pass mime_type"):
        llm.upload(b"abc", name="noextension")
    with pytest.raises(LLMError, match="first bytes say"):
        llm.upload(PDF, mime_type="image/png", name="x.png")
    with pytest.raises(LLMError, match="MIME|mime|allowed"):
        llm.upload(b"abc", mime_type="application/x-sh", name="x.sh")
    with pytest.raises(LLMError, match="cannot read"):
        llm.upload(tmp_path / "missing.pdf")
    with pytest.raises(LLMError, match="takes a path"):
        llm.upload(42)
    from motif_ai.core.providers.media import MediaPart
    with pytest.raises(LLMError, match="holds bytes|address or a file id"):
        llm.upload(MediaPart.from_url("https://x.example/a.pdf"))
    assert server["requests"] == []


def test_names_cannot_break_the_form_or_leave_a_folder():
    assert safe_name('../../a"b\r\nX: y.pdf') == "a_b__X: y.pdf"
    assert safe_name("") == "file" and safe_name("..") == "file" and safe_name(None) == "file"
    source = FileSource.of(PDF, "application/pdf", 'x"\r\nContent-Type: evil.pdf')
    body = b"".join(MultipartBody(source))
    assert body.count(b"\r\nContent-Type:") == 1 and b'filename="x___Content-Type: evil.pdf"' in body


def test_a_media_part_with_bytes_can_be_uploaded(server):
    server["answers"] = [(200, JSON, {"id": "file-m"})]
    from motif_ai.core.providers.media import MediaPart
    part = llm_for(server, "openai").upload(MediaPart.from_bytes(PDF, "application/pdf", name="m.pdf"))
    assert part.file_id == "file-m" and part.name == "m.pdf"


# -- reading in blocks --------------------------------------------------------------------------------

def test_the_body_is_read_in_blocks_with_its_length_known(tmp_path, monkeypatch):
    monkeypatch.setattr(files_mod, "BLOCK", 1000)
    path = tmp_path / "f.pdf"
    path.write_bytes(PDF)
    source = FileSource.of(path)
    body = MultipartBody(source, "file", {"purpose": "user_data"})
    chunks = list(body)
    assert len(body) == sum(len(c) for c in chunks)
    assert max(len(c) for c in chunks[1:-1]) <= 1000 and len(chunks) > 5
    assert body.sha256 and PDF in b"".join(chunks)


def test_a_file_that_changes_while_it_is_sent_is_an_error(tmp_path):
    path = tmp_path / "f.pdf"
    path.write_bytes(PDF)
    source = FileSource.of(path)
    path.write_bytes(PDF + b"more")
    with pytest.raises(LLMError, match="grew"):
        list(StreamBody(source))
    path.write_bytes(PDF[:-10])
    with pytest.raises(LLMError, match="changed size"):
        list(StreamBody(source))


# -- events and async ----------------------------------------------------------------------------------

def test_an_upload_emits_an_event_without_bytes_or_credentials(server, pdf):
    server["answers"] = [(200, JSON, {"id": "file-ev"})]
    seen = []
    sub = events.subscribe(seen.append, kinds=["custom"])
    try:
        llm_for(server, "openai").upload(pdf)
        sub.flush()
    finally:
        sub.close()
    data = [e["data"] for e in seen if e["data"].get("name") == "llm.file_uploaded"]
    assert data == [{"name": "llm.file_uploaded", "provider": "openai", "file_name": "report.pdf",
                     "mime_type": "application/pdf", "size": len(PDF), "file": "file-ev"}]
    assert "sk-secret-key" not in json.dumps(seen)


def test_the_async_variants_do_the_same(server, pdf):
    server["answers"] = [(200, JSON, {"id": "file-as"}), (200, JSON, {})]
    llm = llm_for(server, "openai")

    async def go():
        part = await llm.upload_async(pdf)
        await llm.delete_file_async(part)
        return part
    assert asyncio.run(go()).file_id == "file-as"
    assert [r["method"] for r in server["requests"]] == ["POST", "DELETE"]
