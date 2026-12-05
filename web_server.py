"""Local HTML frontend backend. Run: python -m uvicorn web_server:app --host 127.0.0.1."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_chroma import Chroma
from pydantic import BaseModel, Field

from research_assistant.config import Settings
from research_assistant.embeddings import create_embeddings
from research_assistant.engine import ResearchEngine
from research_assistant.ingestion import ingest_documents
from research_assistant.loaders import load_uploaded_document
from research_assistant.models import create_chat_model
from research_assistant.state import HISTORY_ANSWER_LIMIT, HISTORY_LIMIT

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 5 * 1024 * 1024


@dataclass
class IndexedDocument:
    store: Chroma
    filename: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    info: dict = field(default_factory=dict)


documents: dict[str, IndexedDocument] = {}
index_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app):
    yield
    for item in list(documents.values()):
        try:
            await asyncio.to_thread(item.store.delete_collection)
        except Exception:
            pass
    documents.clear()


app = FastAPI(title="Research Assistant", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.get("/")
def home():
    return FileResponse(ROOT / "web/index.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/status")
async def service_status():
    settings = Settings(_env_file=ROOT / ".env")
    key = settings.groq_api_key.get_secret_value().strip() if settings.groq_api_key else ""
    ollama_status = "unavailable"
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(settings.ollama_base_url.rstrip("/") + "/api/tags")
            response.raise_for_status()
            installed = [item["name"] for item in response.json().get("models", [])]
            expected = settings.embedding_model
            ollama_status = "ready" if any(name == expected or name == expected + ":latest" for name in installed) else "model_missing"
    except Exception:
        pass
    return {"ollama": ollama_status, "embedding_model": settings.embedding_model, "groq_key_configured": bool(key) and key != "replace_with_your_groq_api_key", "chat_model": settings.chat_model}


class DocumentLookup(BaseModel):
    document_ids: list[str] = Field(default_factory=list, max_length=5)


@app.post("/api/documents/status")
def document_status(body: DocumentLookup):
    return {"documents": [documents[key].info for key in body.document_ids if key in documents], "missing": [key for key in body.document_ids if key not in documents]}


def failure_message(error: Exception, stage: str) -> str:
    """Actionable provider errors without exposing request bodies or keys."""
    status = getattr(error, "status_code", None)
    name = type(error).__name__
    if status == 429:
        return "Groq's request or token quota was reached. Wait for its limit to reset, then retry."
    if status in (401, 403):
        return "Groq rejected access. Check GROQ_API_KEY, model permissions, and account access."
    if "Timeout" in name:
        return "The request timed out. Try again later or try a shorter question."
    if "Connection" in name or "Connect" in name:
        return "A service connection failed. Keep Ollama running and check internet access to Groq."
    if stage == "indexing":
        return "Indexing failed. Start Ollama and download the configured embedding model, then retry."
    if isinstance(error, ValueError):
        return "The model response could not be validated. Check the Groq key and try again."
    return "Generation failed. Check Groq model access, service availability, and your local Ollama service."


@app.get("/api/sample")
def sample():
    return FileResponse(ROOT / "examples/documents/research_notes.txt", media_type="text/plain")


@app.post("/api/documents")
async def upload_document(file: UploadFile):
    try:
        content = await file.read(MAX_BYTES + 1)
    finally:
        await file.close()
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "Choose a file no larger than 5 MB.")
    filename = Path((file.filename or "document.txt").replace("\\", "/")).name
    try:
        extracted = await asyncio.to_thread(load_uploaded_document, content, filename)
    except UnicodeDecodeError:
        raise HTTPException(400, "Save your text file as UTF-8 and try again.") from None
    except ValueError as error:
        raise HTTPException(400, str(error)) from None
    except Exception:
        raise HTTPException(400, "The document could not be read. Try another PDF or text file.") from None
    async with index_lock:
        if len(documents) >= 8:
            raise HTTPException(503, "The local workspace is full. Clear an index or restart the server.")
        store = None
        try:
            settings = Settings(_env_file=ROOT / ".env")
            store = Chroma(collection_name=f"web_{uuid4().hex}", embedding_function=create_embeddings(settings))
            count = await ingest_documents(extracted, store)
        except Exception as error:
            if store is not None:
                try:
                    await asyncio.to_thread(store.delete_collection)
                except Exception:
                    pass
            raise HTTPException(502, failure_message(error, "indexing")) from None
        document_id = uuid4().hex
        info = {
        "id": document_id, "filename": filename, "chunks": count,
        "readable_pages": len(extracted), "total_pages": extracted[0].metadata.get("total_pages", 1),
        "bytes": len(content),
        }
        documents[document_id] = IndexedDocument(store, filename, info=info)
    return info


class QuestionHistoryTurn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=HISTORY_ANSWER_LIMIT)


class Question(BaseModel):
    document_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=2000)
    history: list[QuestionHistoryTurn] = Field(default_factory=list, max_length=HISTORY_LIMIT)


@app.post("/api/questions")
async def ask(body: Question):
    if not body.question.strip():
        raise HTTPException(400, "Enter a question first.")
    item = documents.get(body.document_id)
    if item is None:
        raise HTTPException(404, "Your index has expired. Upload and index the document again.")
    async with item.lock:
        if body.document_id not in documents:
            raise HTTPException(404, "Your index was cleared. Index your document again.")
        started = perf_counter()
        try:
            settings = Settings(_env_file=ROOT / ".env")
            engine = ResearchEngine(settings, item.store, create_chat_model(settings))
            result = await engine.ask(
                body.question,
                history=[{"question": turn.question, "answer": turn.answer} for turn in body.history],
            )
        except Exception as error:
            raise HTTPException(502, failure_message(error, "generation")) from None
    return {
        "answer": result["answer"], "question": result["question"],
        "seconds": round(perf_counter() - started, 1),
        "sources": [{"label": n, "text": doc.page_content, "source": doc.metadata.get("source", item.filename), "page": doc.metadata.get("page")} for n, doc in enumerate(result["documents"], 1)],
    }


@app.delete("/api/documents/{document_id}")
async def clear(document_id: str):
    item = documents.get(document_id)
    if item is not None:
        async with item.lock:
            if document_id in documents:
                await asyncio.to_thread(item.store.delete_collection)
                documents.pop(document_id, None)
    return {"cleared": True}
