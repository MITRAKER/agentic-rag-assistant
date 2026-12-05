# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Steps 3 to 5 of [LEARNING.md](LEARNING.md): the agentic layer, a web chat and
Docker, then evaluation and an offline demo.

### Added

- `rag evaluate --baseline FILE` compares a run with a saved report and fails
  only when something got worse: a case that passed now fails, or a measure
  counts more failures than before (a wrong answer, a missed source,
  citations other than the expected ones, a quote not found in its source, an
  answer where the documents have none). It counts
  failures rather than comparing rates, because the number of quotes changes
  with the answers. Known failures don't fail it. A run that is only better
  suggests saving it as the new baseline; one that is also worse asks you to
  fix that first. A new CI job runs the suite offline against the committed
  baseline on every pull request, puts the output on the run page (with the
  reason when the run is refused, or a note when it didn't run) and keeps the
  report as an artifact.
- `rag evaluate` refuses everything it can before the first case runs, so a
  mistake costs nothing even with a paid backend (exit status 2): a baseline
  that isn't a complete report (a missing measure, a repeated case ID,
  impossible counts), a baseline from other cases, documents, backend or
  settings, and an `--output` that is a folder, the baseline itself, or can't
  be written. Missing
  folders for `--output` are created first. If saving the report fails after
  the run, the summary is still printed, then the error (exit status 2).
- `rag evaluate` prints a summary a person can read: each measure as a
  fraction, then every failed case with its question and what came back.
- Step 5 of LEARNING.md: why and how the answers are measured, what the two
  known failures teach, and how a baseline guards the main branch.
- A README written for someone with thirty seconds: what it does, a real
  screenshot in light and dark, the evaluation's results, and how it was built.
- An isolated fictional chat workspace (`rag serve --demo`) that needs no API
  key or model download. The Docker Compose `demo` profile starts the same
  workspace on port 8001 without a persistent database.
- A versioned fictional evaluation suite (`rag evaluate`) with per-case
  scoring for answers, expected sources, exact citations, quote support, and
  abstention. Reports identify their inputs with hashes.
- A web chat (`rag serve`, then open http://localhost:8000). It streams each
  answer as server-sent events: the agent's steps as it takes them, then the
  answer with numbered sources. Selecting a citation shows the exact quote and
  highlights its source. The page is plain HTML, CSS and JavaScript with no
  build step, in light and dark themes. It needs the optional `web` extra:
  `pip install "rag-assistant[web]"`.
- Defences for a server that every web page you open can reach: it answers
  only the host names in `RAG_WEB_ALLOWED_HOSTS`, plus `localhost` and
  `127.0.0.1` (against DNS rebinding), takes questions only as JSON from its
  own page (against cross-site requests), refuses a request body over 64 KB
  before reading it (HTTP 413), and sends a strict Content-Security-Policy
  with every response, error pages included; the page shows every text as
  text, never as HTML. At most `RAG_WEB_MAX_ACTIVE` questions run at once
  (the next one gets HTTP 429), and the page waits `RAG_WEB_TIMEOUT` seconds
  for each. When it stops waiting, or the browser leaves, the agent stops
  before its next request to the API and gives its place back.
- A Docker image (`Dockerfile`): built in two stages, installed from
  wheels only, run as an ordinary user, with a health check. `compose.yaml`
  runs it next to a Qdrant server: `docker compose up --build --wait`. The
  chat is published on 127.0.0.1 only, Qdrant isn't published at all, and
  the app runs with a read-only filesystem and no Linux capabilities.
  `make serve` and `make docker` start the chat locally or in Docker.
- CI builds the image and tests it offline on every pull request: hadolint,
  the stack started with compose, the sample documents ingested, a question
  asked over HTTP. Dependabot now also updates the Docker images, and CodeQL
  also scans the page's JavaScript and the workflows.
- `ClaudeAgent.answer()` takes an `on_step` callback that hears about each
  step as the agent takes it (`StepLog`), and a `should_stop` callback that
  it asks before each request to the API: once it returns True, the agent
  raises `AnswerStoppedError`. `get_answerer()` can reuse a client.
- An agent (`rag ask --agent`). Claude chooses where to look for each
  question, in a loop with hard limits: the user's documents
  (`search_documents`), live package data from the PyPI JSON API
  (`lookup_python_package`), and web search and web fetch, which run on
  Anthropic's servers. Every tool result is citable, so each quote in the
  answer comes from something a tool really returned. `rag ask --agent -v`
  prints the steps the agent took.
- A self-check. A second, smaller model reads each statement of the answer
  next to the passages it cites and returns a verdict in a fixed JSON shape.
  When the answer isn't supported, the agent revises the statements it
  flagged. A check that can't run is reported, and the answer is kept.
- Reranking. Vector search fetches more candidates than it needs
  (`RAG_RERANK_CANDIDATES`, 20 by default) and a reranker keeps the best
  `RAG_TOP_K`: a local cross-encoder (ms-marco-MiniLM-L-6-v2 through
  fastembed, an 80 MB download on first use) or, offline, a lexical reranker
  that fuses the vector order with keyword overlap. `rag search` prints both
  scores, and `--no-rerank` shows the vector order alone.
- Settings for all of this, each validated at start-up: `RAG_RERANKER`,
  `RAG_RERANK_MODEL`, `RAG_RERANK_CANDIDATES`, `RAG_AGENT_MAX_TURNS`,
  `RAG_AGENT_TOOL_BUDGET`, `RAG_AGENT_WEB`, `RAG_AGENT_PYPI`,
  `RAG_AGENT_SELF_CHECK`, `RAG_AGENT_CHECK_MODEL` and `RAG_AGENT_RETRIES`.
  See [.env.example](.env.example).
- Safety limits for the agent: caps on replies and on uses of each tool for
  each attempt, and on revisions; a fixed host, name check, timeout and 5 MB
  reply cap for PyPI; and web fetch limited to links from the user's messages
  and web search results, never links in documents or fetched pages. The
  revision request quotes only the agent's own statements, with every word
  that could be part of a link left out, so a planted link can't become
  fetchable that way either.

### Changed

- `rag ask` and `rag search` rerank by default (`RAG_RERANKER=auto`). Set
  `RAG_RERANKER=none` for the previous behaviour.
- `answer_question()` takes a retriever (any function from a query to a list
  of sources) instead of a vector store, `top_k` and `min_score`, and
  `rag_assistant.answering.retrieve()` is replaced by
  `rag_assistant.retrieval.Retriever`.
- `rag evaluate` writes the JSON report only with `--output`, and prints the
  summary instead. `python -m rag_assistant.evaluate`, which repeated
  `rag evaluate` with slightly different options, is removed: it now exits
  with status 1 and says to use `rag evaluate`.
- Dependabot no longer proposes a new Python minor version for the Docker
  image (it proposed 3.15, which onnxruntime doesn't support yet); patch
  releases still come automatically.

### Fixed

- Privacy: onnxruntime, which runs the local models, has usage telemetry on
  by default (version 1.32 at least): importing it writes a device ID under
  `~/.cache/Microsoft`, and the library can send usage events to Microsoft.
  Every `rag` command imported it, through qdrant-client, even `rag --help`.
  The package now sets `ORT_DISABLE_TELEMETRY=1` unless you've set it
  yourself, and `compose.yaml` turns off the Qdrant server's telemetry.
- An answer cut off because the model's context window filled up
  (`model_context_window_exceeded`) is reported as cut off, with a hint of
  its own. It used to be shown as if it were complete.
- A connection that breaks off in the middle of a streamed answer is
  explained in one line. It used to end `rag ask` with a traceback, because
  the SDK passes that failure on as the HTTP library's error, not its own.
- `rag evaluate` reads the case manifest and the baseline with a hard 1 MB
  bound. It used to check the file's size first, which a pipe or a device
  gets past. A corpus document must be a regular file, whose size can be
  checked.
- The evaluation fixtures (`src/rag_assistant/evaluation_data/`) stay byte
  for byte the same, with LF line endings, on every operating system
  (`.gitattributes`). The questions and documents are hashed into each report,
  so a Windows checkout with `core.autocrlf=true` changed the hashes and made
  the committed baseline look like a different experiment.
- The README says what the evaluation scores (the offline pipeline, not
  bge-small, the cross-encoder or Claude), that the agent and the self-check
  need Claude, what the demo and the screenshot show, how to run the quick
  start from top to bottom, and the models' download sizes as fastembed lists
  them (about 70 MB and 80 MB; also fixed in `.env.example`, the Dockerfile and
  LEARNING.md).

## [0.2.0] - 2026-11-17

The first release. It contains steps 1 and 2 of [LEARNING.md](LEARNING.md) and
the engineering standards every later step follows. It needs Python 3.11 or
newer (Python 3.10 reached end of life in October 2026).

### Added

- Ingestion of PDF, Markdown, text and HTML files: recursive chunking with
  sentence-aligned overlap, local embeddings (BAAI/bge-small-en-v1.5 through
  fastembed), and idempotent storage in Qdrant (`rag ingest`, `rag search`,
  `rag stats`).
- Answers with citations from Claude (`rag ask`), using native `search_result`
  blocks so every quote is copied from your documents. Refusals, truncated
  answers and model fallbacks (sticky-routed ones included) are reported.
  Requests are streamed, so `RAG_LLM_MAX_TOKENS` can go up to 128,000. An
  offline extractive answerer works without an API key (`RAG_LLM=extractive`).
- Settings are validated when the program starts (for example
  `RAG_TOP_K=0` is rejected with a clear message). API errors and timeouts,
  broken credential settings and a failed embedding-model download are each
  explained in one line instead of a traceback.
- The offline hashing embedder and the extractive answerer match words in any
  script, not only English letters.
- Ingestion limits: at most 10,000 files per run and 100 MB per file.
- CI on every pull request: ruff, mypy (strict), the NASA/JPL Power of Ten
  checks, tests on Python 3.11 to 3.14 with at least 90% branch coverage,
  Bandit, pip-audit, a package build and an offline smoke test of the built
  wheel.
- CodeQL code scanning, Dependabot updates, pre-commit hooks, and a release
  workflow that publishes a GitHub release when a version tag is pushed.
- CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, issue forms, a pull request
  template and CODEOWNERS.

[Unreleased]: https://github.com/MITRAKER/agentic-rag-assistant/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/MITRAKER/agentic-rag-assistant/releases/tag/v0.2.0
