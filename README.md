# Research Assistant

A local document research application built with FastAPI, HTML/CSS/JavaScript,
Bootstrap, LangChain and LangGraph. Upload papers, ask evidence-grounded questions,
and inspect the retrieved sources behind each answer.

Embeddings run locally through **Ollama / BGE-M3**. **Groq** generates answers using a fixed RAG workflow.

## Quick start

Use Python 3.11+ in your intended Conda environment. From the project root:

```bash
python -m pip install -e ".[dev]"
```

Copy `.env.example` to `.env` and enter your Groq API key. Keep `.env` out of Git.
Install and start Ollama, then download the embedding model:

```bash
ollama pull bge-m3
python -m uvicorn web_server:app --host 127.0.0.1 --port 8000
```

Open [Research Assistant](http://127.0.0.1:8000).
API documentation is at [localhost:8000/docs](http://127.0.0.1:8000/docs).
Stop the server with Ctrl+C. Keep one Uvicorn worker because indexes live in memory.

In Git Bash on this machine, replace `python` with
`/c/Users/Asus/anaconda3/python.exe` if the command points to the Windows Store
shortcut. If Ollama is not on PATH, use
`"$LOCALAPPDATA/Programs/Ollama/ollama.exe" pull bge-m3`.

Only Groq credentials are needed. The Services panel checks Ollama's installed
model and whether a Groq key is configured; it does not prove API access or quota.
The Bootstrap stylesheet loads from a CDN; custom CSS supplies the main layout
and controls without a frontend build step.

On mobile, **Papers** opens the document drawer. Paper names select that paper for
Q&A. Ctrl/Cmd+Enter submits a question; **Copy answer** copies its text. Reduced-motion preferences are
respected for loading indicators and automatic scrolling.

## Use the application

1. Add up to **five PDF/TXT papers**, together or individually, up to 5 MB each.
2. Click **Index papers**. Each paper gets its own Chroma collection.
3. Select a paper and ask a question. Open the source passages to verify the answer.
4. Ask a follow-up in the same paper. Select a question in **Conversation history**
   to revisit its answer and sources, or use **New chat** to reset that paper's conversation.

PDF extraction supports selectable text and retains page numbers, up to 200 pages.
Password-protected PDFs and image-only scans are unsupported; run OCR separately.
Pages with no readable text are skipped. Tables, columns, and formulas may extract
imperfectly. TXT files must use UTF-8; a byte-order mark is supported.

New files are added without replacing existing papers. Remove papers individually
or clear the workspace. Failed indexing retains successful indexes.

## Project layout

```text
web_server.py                 FastAPI entry point and application endpoints
web/                          HTML, CSS, and browser JavaScript
src/research_assistant/
    config.py                 Environment settings and validation
    models.py                 Groq chat-client factory
    embeddings.py             Local Ollama embedding-client factory
    loaders.py                TXT and PDF text extraction
    ingestion.py              Chunking and batched indexing
    retrieval.py              Bounded similarity search
    state.py                  Workflow dictionary contract
    prompts.py                Evidence-grounded answer instructions
    nodes.py                  Retrieval and generation steps
    graph.py                  LangGraph workflow construction
    engine.py                 ingest() and ask() interface
tests/                        Offline processing, workflow, and API tests
examples/run_research.py       Small command-line example
examples/documents/            Public sample notes
docs/                         Learning guide and evaluation checklist
```

The engine modules remain separate because each has a distinct responsibility.
There is one web interface and one supported provider setup.

## Architecture

```mermaid
flowchart LR
    A[PDF or TXT] --> B[Extract text and page metadata]
    B --> C[Split into overlapping passages]
    C --> D[Local BGE-M3 embeddings]
    D --> E[Separate Chroma index per paper]
    Q[Question] --> R[Retrieve evidence]
    E --> R
    R --> S[Bound and label evidence]
    S --> G[Groq generation]
    G --> O[Answer with references]
```

The Q&A graph retrieves passages and then generates an answer. With conversation
history, it first rewrites the question so references from previous turns can be
searched. Answer generation uses the freshly retrieved passages. Clients are injected into
its nodes so tests can replace external services.

Documents do not train the chat model. Changing the embedding model requires fresh
indexes. Default ingestion chunks are 1,000 characters with 150-character target
overlap and batches of 32. Retrieval returns up to five passages per search; the
default formatted evidence budget is 12,000 characters.

## Tests and evaluation

```bash
python -m pytest tests -q
python examples/run_research.py
python examples/run_research.py --file examples/documents/research_notes.txt --question "Does indexing train the chat model?"
```

Tests do not call hosted models. They exercise the real graph and engine with
controlled embeddings and model outputs, document extraction, batching, safe
errors, and API/session behavior.

The CLI example accepts TXT files and creates/deletes a fresh in-memory collection.
Its live calls use your Groq API quota. The test suite can emit an upstream LangGraph
serialization deprecation warning; it is not a test failure.

## Scope and limitations

- This is a localhost tool with no authentication, durable index storage, or
  measured multi-user throughput. Do not expose it as a public service.
- The browser supports five papers; the server caps resident indexes at eight.
  Abandoned indexes are released on server shutdown. Refresh checks saved index
  references; server restarts require re-uploading before generating new results.
- The browser tab stores the latest eight answers and their sources per paper.
  Follow-ups use up to three recent turns. Raw uploads and unindexed files are kept only until refresh.
- Embeddings are local. Questions, recent turns and selected passages go to Groq. Provider terms, network
  availability, model access and quotas apply.
- Retrieval may miss relevant evidence or return irrelevant passages. Verify the answer against the passages and the original document.
- Context limits count characters, not tokens. There is no global admission control,
  end-to-end deadline, durable ingestion job, or deduplication/recovery guarantee.
  API questions are limited to 2,000 characters; direct engine callers are unbounded.
- Files are parsed in memory. Batching limits write size, not arbitrary document
  memory use. The app has no web search or agent planning.

For the file-by-file walkthrough, read [the learning guide](docs/LEARNING_GUIDE.md).
For a reproducible quality check, use [the evaluation checklist](docs/EVALUATION.md).
Expected behaviors in that checklist are not fabricated benchmark results.
