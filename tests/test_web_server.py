from unittest.mock import AsyncMock, Mock, patch

import pytest

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

import web_server
from research_assistant.config import Settings


@pytest.fixture
def client():
    with TestClient(web_server.app) as instance:
        yield instance


def test_web_home_and_assets(client):
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/api/health").json() == {"status": "ok"}


def test_web_upload_ask_and_clear(client, make_pdf):
    store = Mock()
    store.aadd_documents = AsyncMock(return_value=["one"])
    store.asimilarity_search = AsyncMock(return_value=[Document(
        page_content="Solar uses sunlight.", metadata={"source": "paper.pdf", "page": 1},
    )])
    model = Mock()
    model.ainvoke = AsyncMock(return_value=AIMessage(content="Sunlight [1]."))
    settings = Settings(_env_file=None, GROQ_API_KEY="synthetic-key")
    with patch.object(web_server, "Chroma", return_value=store), patch.object(web_server, "create_embeddings"), patch.object(web_server, "create_chat_model", return_value=model), patch.object(web_server, "Settings", return_value=settings):
        upload = client.post("/api/documents", files={"file": ("paper.pdf", make_pdf(["Solar uses sunlight."]), "application/pdf")})
        assert upload.status_code == 200
        document_id = upload.json()["id"]
        answer = client.post("/api/questions", json={"document_id": document_id, "question": "How does solar work?"})
        assert answer.status_code == 200
        assert answer.json()["answer"] == "Sunlight [1]."
        assert answer.json()["sources"][0]["page"] == 1
        store.asimilarity_search.return_value = [Document(
            page_content="Solar panels convert sunlight to electricity.",
            metadata={"source": "paper.pdf", "page": 2},
        )]
        model.ainvoke.side_effect = [
            AIMessage(content="What energy source does solar power use?"),
            AIMessage(content="Solar panels use sunlight [1]."),
        ]
        follow_up = client.post("/api/questions", json={
            "document_id": document_id,
            "question": "What do they use?",
            "history": [{"question": "How does solar work?", "answer": answer.json()["answer"]}],
        })
        assert follow_up.status_code == 200
        assert follow_up.json()["question"] == "What do they use?"
        assert follow_up.json()["sources"][0]["page"] == 2
        assert store.asimilarity_search.await_args.kwargs["query"] == "What energy source does solar power use?"
        rewrite = model.ainvoke.await_args_list[-2].args[0].to_messages()[-1].content
        generation = model.ainvoke.await_args.args[0].to_messages()[-1].content
        assert "Sunlight [1]." in rewrite
        assert "Sunlight [1]." not in generation
        assert "[1]\nSolar panels convert sunlight to electricity." in generation
        assert client.delete(f"/api/documents/{document_id}").status_code == 200
        store.delete_collection.assert_called_once()
        assert client.post("/api/questions", json={"document_id": document_id, "question": "Question"}).status_code == 404


def test_web_rejects_invalid_documents_and_questions(client):
    assert client.post("/api/documents", files={"file": ("empty.txt", b" ")}).status_code == 400
    assert client.post("/api/documents", files={"file": ("bad.pdf", b"not a pdf")}).status_code == 400
    assert client.post("/api/documents", files={"file": ("large.txt", b"a" * (web_server.MAX_BYTES + 1))}).status_code == 413
    assert client.post("/api/questions", json={"document_id": "missing", "question": "   "}).status_code == 400
    assert client.post("/api/questions", json={"document_id": "missing", "question": "x" * 2001}).status_code == 422
    assert client.post("/api/questions", json={
        "document_id": "missing",
        "question": "Follow-up",
        "history": [{"question": "Earlier question", "answer": "An answer"}] * 4,
    }).status_code == 422


def test_web_does_not_expose_provider_exception_details(client):
    store = Mock()
    store.aadd_documents = AsyncMock(side_effect=RuntimeError("synthetic-secret"))
    with patch.object(web_server, "Chroma", return_value=store), patch.object(web_server, "create_embeddings"):
        result = client.post("/api/documents", files={"file": ("notes.txt", b"Evidence")})
        assert result.status_code == 502
        assert "synthetic-secret" not in result.text
        store.delete_collection.assert_called_once()


def test_document_status_restores_only_requested_existing_indexes(client):
    first = {"id": "first", "filename": "first.pdf", "chunks": 4, "readable_pages": 2, "total_pages": 2, "bytes": 100}
    web_server.documents["first"] = web_server.IndexedDocument(Mock(), "first.pdf", info=first)
    web_server.documents["private"] = web_server.IndexedDocument(Mock(), "private.pdf", info={"id": "private"})
    result = client.post("/api/documents/status", json={"document_ids": ["first", "expired"]})
    assert result.status_code == 200
    assert result.json() == {"documents": [first], "missing": ["expired"]}
    assert "private" not in result.text


def test_document_clear_retains_reference_if_cleanup_fails(client):
    store = Mock()
    store.delete_collection.side_effect = RuntimeError("cleanup failed")
    web_server.documents["first"] = web_server.IndexedDocument(store, "first.pdf", info={"id": "first"})
    with TestClient(web_server.app, raise_server_exceptions=False) as safe_client:
        assert safe_client.delete("/api/documents/first").status_code == 500
        assert "first" in web_server.documents
        store.delete_collection.side_effect = None
        assert safe_client.delete("/api/documents/first").status_code == 200


def test_provider_failures_give_safe_actionable_messages():
    from types import SimpleNamespace
    assert "quota" in web_server.failure_message(SimpleNamespace(status_code=429), "generation")
    assert "GROQ_API_KEY" in web_server.failure_message(SimpleNamespace(status_code=401), "generation")
    assert "synthetic-secret" not in web_server.failure_message(RuntimeError("synthetic-secret"), "generation")


def test_service_status_checks_model_without_exposing_keys(client):
    settings = Settings(_env_file=None, GROQ_API_KEY="synthetic-secret")
    response = Mock()
    response.json.return_value = {"models": [{"name": "bge-m3:latest"}]}
    connection = AsyncMock()
    connection.get.return_value = response
    with patch.object(web_server, "Settings", return_value=settings), patch.object(web_server.httpx, "AsyncClient") as constructor:
        constructor.return_value.__aenter__.return_value = connection
        result = client.get("/api/status")
        assert result.status_code == 200
        assert result.json()["ollama"] == "ready"
        assert result.json()["groq_key_configured"] is True
        assert "synthetic-secret" not in result.text
