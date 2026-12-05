# Research Assistant code walkthrough

Keep this guide beside the source in your editor. The line numbers match the workspace at the time of writing. Consecutive lines that form one statement or operation share an explanation. Imports, blank lines, closing delimiters, and repeated markup are grouped so you can follow the code in order.

## The complete loop

```text
Open app    Browser GET / → FastAPI → HTML → CSS and JavaScript
Index       Browser file → upload endpoint → text extraction → chunks
            → Ollama embeddings → Chroma collection → document ID
Ask         Browser question + document ID + recent turns → question endpoint
            → engine → optional follow-up rewrite → retrieval → generation
            → answer and source passages → browser
Continue    Browser saves the turn under that paper's ID
```

Use one example throughout. Upload the bundled research notes and ask “Does indexing train the chat model?” Then ask “Why doesn’t it?” Follow the first request without history and the second with one previous turn.

## 1. Installation and settings

### `pyproject.toml`

| Lines | What the code does |
| --- | --- |
| 1–3 | Tells Python packaging tools to build the project with setuptools. |
| 5–10 | Defines the package name, version, description, and minimum Python version. The dependency list starts on line 10. |
| 11–16 | Installs LangChain interfaces, LangGraph, Chroma, the Ollama and Groq clients, and the text splitter. |
| 17–22 | Installs settings validation, PDF parsing, FastAPI, Uvicorn, and multipart handling for file uploads. |
| 24–30 | Adds pytest under the optional `dev` group and points setuptools at the `src` directory. |

`src/research_assistant/__init__.py` contains a package docstring on line 1. Importing the package itself starts no server or model call.

### `config.py` and `.env.example`

| File and lines | What the code does |
| --- | --- |
| `config.py` 1–11 | Defines `Settings` using Pydantic. It reads UTF-8 `.env` values and environment variables. Most settings use the `RESEARCH_` prefix. Extra dotenv keys are ignored. |
| `config.py` 13–19 | Sets retrieval to five passages by default and the formatted evidence budget to 12,000 characters. `ge` and `le` specify inclusive minimum and maximum values. |
| `config.py` 21–24 | Reads `GROQ_API_KEY` using an explicit alias. `SecretStr` masks the key in normal representations. |
| `config.py` 26–39 | Sets the default Groq model, embedding model, and local Ollama address. |
| `config.py` 41–50 | Sets the provider-client timeout to 60 seconds and Groq's output limit to 1,024 tokens by default. |
| `.env.example` 1–9 | Lists the supported settings to copy into a local `.env`. The example API key field is empty. |

Environment variables take priority over the dotenv file. The web server passes an explicit project-root dotenv path. The CLI uses the settings default.

### `embeddings.py` and `models.py`

- `embeddings.py` **1–9** imports and declares the Ollama client factory. **10–14** configures the model name, server address, and timeout. Creating the client prepares it for use. Chroma calls it when writing or searching vectors.
- `models.py` **1–6** imports and declares the Groq client factory. **7–18** rejects a missing key, a blank key, and the known placeholder. **20–29** builds the client with the configured model, output limit, timeout, retry setting, and user-agent header.

An embedding is a numerical representation used for search. The chat model receives a question and passage text and produces answer text.

## 2. Starting the web app

### `web_server.py`

| Lines | What the code does |
| --- | --- |
| 1–24 | Imports the web framework, Chroma, and the app's own functions. The module docstring shows the Uvicorn command. In `web_server:app`, the part before the colon is the Python module and the part after it is the object Uvicorn serves. |
| 26–27 | Resolves the project directory from the script's path and computes the 5 MiB upload cap in bytes. |
| 30–35 | Defines one indexed-paper record. It contains a Chroma collection, a filename, a per-paper asynchronous lock, and the metadata returned to the browser. The default factories create a separate lock and dictionary for each record. |
| 38–39 | Creates the process-wide lookup by document ID and a lock for coordinating new indexes. |
| 42–50 | Defines server lifespan. The app serves requests while the function is paused at `yield`. On shutdown it attempts to delete each collection in a worker thread, then clears the registry. |
| 53–59 | Creates FastAPI, mounts `web/` under `/static`, and serves `index.html` for `GET /`. |
| 62–64 | Returns a simple health response when FastAPI can answer HTTP. |
| 67–81 | Reads settings, checks Ollama's installed models through `/api/tags`, compares names with the configured model, and reports whether a Groq key is configured. It reports a boolean for the key and makes no Groq test call. |
| 84–90 | Accepts up to five saved document IDs and returns metadata for those still indexed, plus the missing IDs. The browser calls this after refresh. |
| 93–109 | Maps provider exceptions to short messages. It checks status codes and exception types and uses different fallback text for indexing and answering. The response excludes raw provider exception details. |
| 112–114 | Serves the bundled text file when the user clicks **Try the sample**. |

### `web/index.html`

| Lines | What the markup provides |
| --- | --- |
| 1–10 | Declares HTML, English, UTF-8, mobile sizing, and the title. Loads Bootstrap and the local stylesheet. `defer` runs the JavaScript after the HTML has been parsed. |
| 11–23 | Builds the keyboard skip link, paper sidebar, file picker, and placeholders for upload counts and the paper list. `multiple` permits selecting several files. |
| 24–28 | Adds indexing, sample, clearing, service status, and storage information controls. |
| 29–36 | Builds the toolbar, mobile paper button, notification area, welcome panel, and indexing totals. |
| 37–42 | Creates the paper selector and conversation history. JavaScript fills the ordered list with previous questions and handles **New chat**. |
| 43–45 | Defines the question form, 2,000-character textarea, submit button, and sample questions. |
| 46–49 | Creates the initially hidden answer and source panels, their copy and download controls, and the footer. |
| 50–52 | Provides a native mobile dialog. JavaScript moves the same sidebar into it when needed. |

The IDs connect markup to behavior. For example, `id="question-form"` is the element referenced by `$('question-form')` in JavaScript.

### `web/styles.css`

- **1–11** establish colors, type, sizing, disabled states, and the rule that hides any element carrying `hidden`.
- **12–31** style the sidebar, dropzone, buttons, and service information. **32–53** handle the main area, welcome card, question form, and suggested questions.
- **54–67** style file status, notices, and indexed counts. **68–87** style the answer and source columns, history controls, evidence details, and footer.
- **88–100** define focus and visually hidden styles, add responsive rules, and style the paper list and selector. **102–110** add review styles, warnings, and an activity spinner with a reduced-motion rule.
- **112–153** adjust reading spacing, sticky header, selected paper, buttons, answer text, source scrolling, and the keyboard skip link. Later rules can override earlier rules for the same element.
- **154–187** style the native dialog and mobile layout, apply reduced-motion preferences, and give answers and source passages room to scroll below the header.

## 3. Uploading and indexing a paper

### `web/app.js` sends the file

- **170–185** convert the selected files into a list, check filename extensions and file sizes, reject duplicates by filename, enforce the five-paper browser limit, and queue accepted files.
- **186–194** connect the picker, keyboard, drag-and-drop, and sample button to that same queue. The sample route is wrapped as a browser `File`.
- **202–207** guard against a second indexing action and take a snapshot of pending files.
- **208–214** send each file as multipart `FormData` under the field name `file`. After each successful response, move that paper from the pending queue to the indexed list and save the browser workspace.
- **215–220** report successful indexing or a failure. Earlier successful uploads stay available if a later upload fails.

### `web_server.py` accepts the upload

| Lines | What the code does |
| --- | --- |
| 117–124 | Registers `POST /api/documents`, reads at most one byte past the limit, always closes the uploaded file, and returns HTTP 413 for an oversized upload. |
| 125–133 | Reduces the filename to a basename and runs text extraction in a worker thread. Invalid text and PDF inputs become HTTP 400 responses. |
| 134–141 | Acquires the indexing lock, enforces the server's eight-index capacity, creates a uniquely named Chroma collection with an Ollama embedding client, and awaits ingestion. |
| 142–148 | Attempts to delete a collection if ingestion fails and returns an HTTP 502 with a user-facing message. |
| 149–156 | Creates a separate public document ID, records the filename and page, chunk, and byte counts, stores the record, and returns its metadata. |

The browser keeps that document ID. It sends the ID with each question so the server can find the right collection.

### `loaders.py` converts bytes into text

| Lines | What the code does |
| --- | --- |
| 1–13 | Imports filesystem, bytes, LangChain document, and PDF tools. `load_uploaded_document()` examines the basename and lowercased extension. |
| 14–20 | Decodes TXT as UTF-8 with optional BOM handling, rejects blank text, and returns one `Document` with the filename. Rejects unsupported extensions. |
| 22–28 | Opens the PDF from bytes, checks for encryption, and rejects files over 200 pages. |
| 29–36 | Reads every page's text. Each readable page becomes a separate `Document` with its original page number, filename, and total page count. |
| 37–42 | Converts PDF read errors to a message and rejects a PDF with no extractable text. |
| 45–64 | Implements the CLI's TXT loader. It resolves and checks the path, reads and validates the text, then yields a single `Document`. The generator executes when the caller consumes it. |

### `ingestion.py` creates and saves chunks

| Lines | What the code does |
| --- | --- |
| 1–15 | Imports the splitter and declares asynchronous ingestion. The `*` makes the chunk and batch settings keyword-only. Defaults are 1,000 characters per chunk, 150 characters of target overlap, and 32 chunks per write. |
| 16–25 | Validates that chunk and batch sizes are positive and that overlap is at least zero and smaller than the chunk size. |
| 27–31 | Creates the recursive splitter. `add_start_index=True` records where each chunk begins in its input text. |
| 33–43 | Tracks the pending batch and confirmed count. Splits one input document at a time, skips blank chunks, and appends usable chunks. PDF pages arrive as separate input documents. |
| 45–48 | Writes a full batch and waits for the result before increasing the count and resetting the batch. Chroma uses the configured Ollama client to embed the chunks. |
| 50–54 | Writes the final partial batch if present and returns the number of stored passages. |

Imagine the splitter produces 35 chunks. The loop writes the first 32, then the final `if batch` writes the remaining three. Each chunk keeps the passage text and its source metadata alongside its search vector.

## 4. Asking a question and following up

### `web/app.js` prepares the question

- **253–256** capture the form submission, stop normal page navigation, trim the question, and require an indexed paper.
- **258–263** read history for the selected paper's ID, then take the last three turns. Each transmitted turn contains the question and up to 2,000 characters of the previous answer. The previous turn's source list stays in the browser.
- **264** sends JSON containing `document_id`, `question`, and `history` to `POST /api/questions`.
- **265–271** retain the latest eight successful results for that paper, clear the input, show the newest answer, and restore the controls. A failed request leaves the existing conversation available.

### `web_server.py` chooses the index and calls the engine

| Lines | What the code does |
| --- | --- |
| 159–167 | Defines Pydantic models for the request. The document ID and question are required. History defaults to an empty list, and the API validates turn count and text lengths. |
| 170–176 | Handles `POST /api/questions`, rejects whitespace-only questions, and looks up the document ID. An expired or unknown ID yields HTTP 404. |
| 177–180 | Takes the paper's lock, checks whether a deletion already removed the index, and starts the timer. |
| 181–187 | Creates settings and a chat client, constructs `ResearchEngine` with the selected paper's collection, converts validated history into dictionaries, and awaits `engine.ask()`. |
| 188–194 | Returns a safe HTTP 502 on failure. For success, returns the original question, answer, duration, and numbered passages. `enumerate(..., 1)` makes the first source label `1`. |
| 197–205 | Handles paper deletion. It takes the same paper lock, deletes its collection, then removes its registry entry. A missing ID is already clear. |

### `engine.py` defines the public interface

- **1–11** import types and the implementations used by the engine.
- **14–28** store the vector store, create `ResearchNodes` with the supplied settings and clients, and compile the graph.
- **30–39** accept the question and optional keyword-only history, enforce a string, trim whitespace, and reject an empty question.
- **41–50** start the graph state with the original question. If history exists, copy up to three recent turns with bounded text. `await self._graph.ainvoke(state)` runs the graph and waits for its result.
- **52–56** expose question, passages, and answer to the caller. Intermediate fields stay inside the graph run.
- **58–72** delegate the public `ingest()` method to the same ingestion helper used by the web upload route. The CLI uses this method directly.

### `state.py` and `graph.py` define what moves between nodes

- `state.py` **1–7** imports the typing tools and sets history limits. **10–12** defines a turn as a question and answer. **15–20** defines the state keys. Only `question` is required at the start. Later nodes add the other keys. A `TypedDict` describes a dictionary's shape for code readers and type checkers.
- `graph.py` **1–9** imports LangGraph and creates a state graph. **11–13** register three named functions. **15–19** choose a starting node by checking whether history exists. **20–22** specify the next steps. **24** compiles the builder into an executable graph.

```text
First question    START → retrieve → generate → END
With history      START → resolve_follow_up → retrieve → generate → END
```

The branch is decided by Python checking for history. The model can rewrite the query. The code fixes which steps run after that.

### `nodes.py` and `retrieval.py` resolve and search

| File and lines | What the code does |
| --- | --- |
| `nodes.py` 1–21 | Imports prompt templates and the retrieval helper. `ResearchNodes` stores settings and the two supplied clients. |
| `nodes.py` 23–29 | Packages the recent turns and current question as JSON and fills the rewrite template. This formatting happens locally. |
| `nodes.py` 30–31 | Calls Groq for a standalone question. If it returns blank text, use the original question. |
| `nodes.py` 33–43 | Searches with the standalone question when present, otherwise the original one. Returns the original question and retrieved documents as a state update. |
| `retrieval.py` 1–15 | Imports interfaces, declares the asynchronous helper, strips the search text, and rejects an empty query. |
| `retrieval.py` 17–20 | Awaits similarity search with the configured `k`. Chroma embeds the query through its Ollama client and returns the top passages as `Document` objects. |

For the follow-up “Why doesn’t it?”, a possible rewrite is “Why doesn’t indexing documents train the chat model?” Inspect `state["question"]` and `state["standalone_question"]` to see the two values separately.

### `nodes.py` and `prompts.py` generate the answer

| File and lines | What the code does |
| --- | --- |
| `nodes.py` 45–55 | Gets the retrieved documents. If the list is empty, returns an explanation and skips the answer-generation call. |
| `nodes.py` 57–72 | Initializes the list of passages and running character count. Skips blank text, builds the next citation label, and subtracts the label and separator from the remaining budget. |
| `nodes.py` 74–79 | Stops when no characters fit. Slices the current passage to the available space and checks that the slice contains usable text. |
| `nodes.py` 81–92 | Copies the document with the exact passage text sent to the model, preserves metadata, records the numbered text, updates the character count, and stops after truncation. |
| `nodes.py` 94–102 | Returns a separate explanation if none of the retrieved text fits the context budget. |
| `nodes.py` 104–111 | Joins the numbered passages with blank lines. Formats the answer prompt using the standalone question if available and those passages as context. |
| `nodes.py` 113–124 | Awaits Groq, extracts the answer text, rejects a blank response, and returns the original question, answer, and the documents actually supplied to Groq. |
| `prompts.py` 1–18 | Builds the rewrite template. Its instructions ask for a standalone question in the user's language and use history to resolve references. |
| `prompts.py` 21–46 | Builds the answer template. Its system message asks for evidence-based answers and numbered citations. Its human message inserts the question and retrieved context. |

`PROMPT.invoke(...)` fills a template locally. `chat_model.ainvoke(...)` sends those messages to Groq. Conversation turns go into the rewrite prompt. The answer prompt receives the resolved question and the freshly retrieved evidence.

## 5. Rendering, switching papers, and refreshing

### `web/app.js`, in source order

| Lines | What the code does |
| --- | --- |
| 1–16 | Defines the element lookup helper, storage keys, conversation limits, reduced-motion scrolling, and UI state variables. `conversations` maps paper ID to successful turns. |
| 18–36 | Renders notices and serializes paper references, the active document ID, and conversations into browser `sessionStorage`. A storage error is shown once. |
| 37–65 | Hides or displays the latest answer and rebuilds the question list for the active paper. Clicking a past question restores that answer and its sources. |
| 66–93 | Updates the activity timer and controls. A busy or restoring workspace disables actions that would interfere with the current operation. |
| 94–102 | Wraps `fetch()`, reads JSON, and reports network, response parsing, or API errors. |
| 103–148 | Keeps the selected paper valid, rebuilds the sidebar and selector, updates counts, and refreshes the controls. |
| 149–169 | Switches papers and restores that paper's conversation. Removing an indexed paper calls the delete endpoint and drops its browser history. Removing a pending file only edits the local queue. |
| 170–194 | Handles file selection, drag-and-drop, and the sample, as described in the upload flow. |
| 195–201 | Connects the paper selector and **New chat**. Resetting the chat deletes the selected paper's conversation and puts focus back in the question field. Its index remains usable. |
| 202–220 | Uploads the selected files, one at a time. |
| 221–235 | Clears the workspace after confirmation. Sends deletion requests for indexed papers and removes the corresponding histories. |
| 236–248 | Builds expandable source entries and renders the answer, question, time, and passage count. Uses `textContent` to display provider and document text as text. |
| 249–252 | Creates a temporary browser download URL and releases it after starting a text download. |
| 253–271 | Handles the question request and stores the result under the active paper's ID. |
| 272–285 | Connects download and suggested-question controls, and displays the status returned by `/api/status`. |
| 287–314 | Moves the sidebar into the mobile dialog, restores it on close, and handles resizing and clicks outside the dialog. |
| 315–323 | Supports Ctrl/Cmd+Enter to submit and copies the displayed answer to the clipboard. |
| 324–343 | Reads the saved browser state, checks which IDs still exist on the server, restores their histories or a legacy single answer, and saves the refreshed state. |
| 344–349 | Registers the navigation warning for pending files or active work, initializes controls, restores the workspace, and checks services. |

There are two places to inspect when data appears to disappear. Chroma indexes live in the server process. Conversation turns live in the browser tab and are restored for indexes the server still recognizes. A browser refresh can restore both references and conversations while the server stays up. A server restart requires indexing the paper again.

## 6. The alternative entry point

### `examples/run_research.py`

- **1–12** import the standard library, Chroma, and the same engine and client factories the web app uses.
- **15–23** define `main()`, parse `--file` and `--question`, reject a blank question, optionally load text, and read settings.
- **25–31** create both clients and a temporary Chroma collection.
- **33–51** construct the engine and choose either the loaded file or an inline sample `Document`.
- **53–56** index the documents and ask a question without history.
- **58–67** print the answer and number its source files starting from 1.
- **68–73** delete the collection in `finally` and start the event loop through `asyncio.run(main())` when executed directly.

`examples/documents/research_notes.txt` is the separate file served by the web sample route. **1–10** introduce retrieval and indexing. **12–20** cover limitations and citations. **22–29** discuss batching and evaluation, and state that the notes include no measured benchmark.

## 7. Tests and project support files

Each test sets up inputs, runs one operation, and checks its output or side effects. `Mock` replaces a normal dependency. `AsyncMock` replaces something the code awaits.

| File | What to read in order |
| --- | --- |
| `tests/conftest.py` | **1–13** temporarily remove relevant environment variables from tests. **16–45** build in-memory PDFs with real text streams, optional encryption, and blank pages on demand. |
| `tests/test_embeddings.py` | **7–16** check that the Ollama factory uses the defaults and needs no Groq credential. **19–24** check that model and URL can be overridden. |
| `tests/test_loaders.py` | **6–12** verify TXT text and metadata. **15–24** check invalid text inputs. **26–32** verify PDF page numbering across a blank page. **35–48** check invalid PDFs and UTF-8 upload behavior. |
| `tests/test_ingestion.py` | **11–28** turn the alphabet into three chunks, verify writes of sizes two and one, and check each source offset. **31–39** simulate a failed batch write. **42–46** confirm an empty input produces no writes. |
| `tests/test_engine.py` | **14–21** define predictable topic embeddings. **24–49** index solar and wind passages in a real in-memory vector store, answer with a mock model, and assert that only the solar passage is used. **52–62** check that invalid questions never reach the providers. |
| `tests/test_graph.py` | **16–59** verify retrieval, the evidence supplied to generation, and the final sources. **62–82** verify the empty-retrieval path. **85–126** check truncation and source alignment. **130–168** test unusable context. **169 onward** checks that a provider failure propagates. |
| `tests/test_web_server.py` | **14–24** start a test client and check assets and health. **26–67** upload a mock-indexed PDF, ask an initial and follow-up question, confirm fresh evidence, then clear the index. **70 onward** tests input validation, safe errors, index restoration, cleanup failure, and service status. |
| `.gitignore` | **1–7** exclude secrets while keeping the example configuration. **8 onward** excludes environments, caches, local data, and editor-generated files. |
| `README.md` | Explains setup, normal use, architecture, the offline test command, and the project's operating limits. |
| `docs/LEARNING_GUIDE.md` | Short exercises for the CLI, ingestion, retrieval, citations, and graph. |
| `docs/EVALUATION.md` | **7–17** give a sample command and questions with expected behavior. **19–30** tell you how to record observations and assess the evidence. |

## Study the flow in three debugger passes

1. **Index a file.** Start at `web_server.py:127`. Inspect `extracted` at line 141. Step into `ingestion.py` and inspect the first chunk's `page_content`, `metadata`, and `start_index`. Follow `info["id"]` back to the browser.
2. **Ask a first question.** Break at `web_server.py:184`, then `nodes.py:34` and `nodes.py:113`. Check the question, the retrieved documents, and the formatted prompt. Look at the HTTP response in DevTools and match `[1]` to the entry with `"label": 1`.
3. **Ask the follow-up.** Break at `nodes.py:24` and inspect the history. After line 30, compare the rewrite to the original question. Then follow the rewrite into retrieval and check that the sources come from that search.

To trace the server without making live Ollama or Groq calls, use the upload-and-follow-up test as your debugger entry point:

```powershell
python -m pytest tests/test_web_server.py::test_web_upload_ask_and_clear -q
```
