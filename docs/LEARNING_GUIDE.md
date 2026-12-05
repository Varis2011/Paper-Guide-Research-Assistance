# Understand and explain the engine

This guide is the next stage after implementation. Read one section, inspect the
named code, and explain it in your own words before moving on.

## 1. Entry point: examples/run_research.py

The script is the composition root: it parses arguments, constructs clients,
creates a fresh collection, and passes dependencies into ResearchEngine. Importing
the modules defines behavior; executing the example runs it. asyncio.run starts
the event loop. await suspends a coroutine while it waits; it does not automatically
parallelize every operation.

Exercise: run --help. Predict what happens without --file, then run the sample.
Find the two calls that distinguish ingestion from answering.

## 2. Configuration and factories

config.py reads typed settings from environment variables and .env. Environment
variables override .env, which overrides defaults. GROQ_API_KEY
uses an explicit alias; ordinary settings use the RESEARCH_ prefix. SecretStr masks
normal representations, but does not encrypt credentials.

models.py constructs the Groq chat client. embeddings.py constructs the local Ollama
embedding client for BGE-M3. Google credentials are not needed for the engine.
The engine receives these objects instead of creating them.
This dependency injection allows tests to replace external services.

Exercise: explain why changing the chat model does not require rebuilding the index,
but changing the embedding model does. Do not print credential values.

## 3. Loading and ingestion

loaders.py yields a Document containing text and source metadata. The generator
executes when consumed. It reads a whole file, so it is not a streaming parser.
ingestion.py splits documents, preserves metadata, and writes bounded sequential
batches. aadd_documents uses the vector store's embedding client to compute vectors.
No chat model is called during ingestion.

Exercise: explain the final `if batch` and predict writes for 10 chunks with a batch
size of 4. Explain why retrying a partially completed ingestion can create duplicates.

## 4. Retrieval and state

engine.ask validates the question and invokes the compiled graph. state.py describes
its shared dictionary. TypedDict helps type checking, not runtime validation.
retrieval.py embeds the question and searches for nearby passage vectors. The top-k
result is a ranking, not proof that any result answers the question.

Exercise: ask a question unsupported by the sample notes. Inspect returned evidence;
do not assume the no-evidence branch will run when a database has unrelated passages.

## 5. Generation and citations

nodes.py labels evidence, bounds its character count, formats RESEARCH_PROMPT, and
calls the chat model. Prompt invocation formats messages locally; model invocation
sends a request. response.text supports text blocks as well as plain string content.
Returned documents are the evidence actually supplied, including any final truncation.

Exercise: explain why a citation label does not establish factual correctness. Explain
why character budgeting is not equivalent to fitting a model's token context window.

## 6. Why LangGraph?

graph.py sends first questions straight to retrieval. A question with conversation
history goes through resolve_follow_up() first. The rewritten question guides
retrieval and answer generation. The original question appears in the response.
The browser keeps recent turns per paper for the current tab. The graph follows
fixed routes and has no autonomous planning or research tools.

## 7. What the tests prove

Graph tests verify evidence flow, budgeting, fallback behavior, and error propagation.
Engine tests use controlled embeddings and a real in-memory vector store to exercise
ingestion through answering. Provider output remains fake. Loader and ingestion tests
check local processing. All tests avoid hosted model calls.

Exercise: explain the difference between a workflow regression test, a live API smoke
test, and an answer-quality evaluation. Use [EVALUATION.md](EVALUATION.md) for the last category.

## Portfolio explanation

Start with the problem, then trace ingestion and answering. Demonstrate a supported
question and an unsupported question. Show tests and explain what they do not prove.
Discuss one tradeoff you would change under a concrete requirement, such as many
concurrent users, large files, or private documents. Do not claim production scalability
without measurements or describe this fixed RAG workflow as an autonomous agent.
