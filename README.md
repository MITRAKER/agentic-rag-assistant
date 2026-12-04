# Agentic RAG Knowledge Assistant

[![CI](https://github.com/MITRAKER/agentic-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/MITRAKER/agentic-rag-assistant/actions/workflows/ci.yml)
[![CodeQL](https://github.com/MITRAKER/agentic-rag-assistant/actions/workflows/codeql.yml/badge.svg)](https://github.com/MITRAKER/agentic-rag-assistant/actions/workflows/codeql.yml)
[![Python 3.11 to 3.14](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](pyproject.toml)
[![Coverage at least 90%](https://img.shields.io/badge/coverage-%E2%89%A590%25-brightgreen)](pyproject.toml)
[![mypy strict](https://img.shields.io/badge/mypy-strict-blue)](https://mypy.readthedocs.io/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](.pre-commit-config.yaml)
[![NASA/JPL Power of Ten](https://img.shields.io/badge/NASA%2FJPL-Power%20of%20Ten-orange)](LEARNING.md#engineering-standards)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An assistant that answers questions from your own documents, decides where to
search (documents, web or APIs), checks that its answer is supported, and cites
its sources.

> 📚 **Learning this?** [`LEARNING.md`](LEARNING.md) explains every step: what
> was built, why, and the concepts behind it, with exercises.

## Status

- [x] **Step 1: Ingestion.** Load PDF, Markdown, text and HTML; recursive chunking with sentence-aligned overlap; local embeddings; Qdrant storage; idempotent re-ingest
- [x] **Step 2: Answers with citations.** Claude with native `search_result` citations (sentence-level quotes), refusal and fallback handling, an offline extractive baseline, `rag ask`
- [x] **Engineering standards.** CI/CD on GitHub Actions, the NASA/JPL Power of Ten rules adapted to Python, strict typing, security scanning, release automation
- [x] **Step 3: Agentic layer.** `rag ask --agent`: Claude chooses its sources (your documents, the web, the PyPI API) in a bounded tool loop; a cross-encoder reranks retrieved chunks; a second model checks the answer against its citations and asks for a revision when it isn't supported
- [x] **Step 4: Chat UI and Docker.** `rag serve`: a web chat that streams the agent's steps as it works and shows the exact quote behind each citation, defended against cross-site requests, DNS rebinding, XSS and oversized requests, and it stops an agent no one is waiting for; a two-stage, non-root Docker image and a compose file that runs it next to a Qdrant server, both smoke-tested in CI
- [x] **Step 5: Evaluation.** Score a versioned fictional corpus against independently written expected answers, citations, and abstentions.

## Quick start

Needs Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

rag ingest data/sample                 # first run downloads the embedding model (~130 MB)
rag search "what is cosine similarity?"  # reranked (~80 MB model, once); --no-rerank to compare

export ANTHROPIC_API_KEY=sk-ant-...    # or put it in .env
rag ask "How does Qdrant find similar vectors quickly?" -v
rag ask --agent "Which Qdrant index do my notes describe, and what is the latest qdrant-client?" -v
RAG_LLM=extractive rag ask "..."       # offline, no API key needed
rag serve                              # the web chat, on http://localhost:8000

rag stats
pytest                                 # runs offline in a few seconds
```

Settings are environment variables; see [`.env.example`](.env.example). An
invalid value (for example `RAG_TOP_K=0`) stops the program with a message
naming the variable.

### Try the offline demo

`rag serve --demo` opens the fictional Quillwood workspace at
http://127.0.0.1:8000. It loads two packaged documents into a fresh in-memory
index and uses hashing embeddings, lexical reranking, and extractive answers.
Try the suggested returns and cancellation questions, then open a citation
to inspect its exact quote. The demo runs without API keys or model downloads.

The embedded database (`RAG_QDRANT_PATH`) can be opened by one program at a
time, so ingest before you start `rag serve`, or stop it first. With a Qdrant
server (`RAG_QDRANT_URL`, or Docker below) both can run at once.

## Run it with Docker

Needs Docker with Compose 2.24 or newer.

```bash
cp .env.example .env                   # add your ANTHROPIC_API_KEY (or set RAG_LLM=extractive)
docker compose up --build --wait       # the chat and a Qdrant server, each in its own container
docker compose run --rm app rag ingest /data/sample   # ingest anything you put in ./data
# then open http://localhost:8000
docker compose down                    # stop; the documents and models stay in volumes
```

The first start downloads the embedding and reranking models (about 210 MB)
into a volume, so it takes a minute or two. The chat is published on
127.0.0.1 only, Qdrant isn't published at all, and the app runs as an
ordinary user with a read-only filesystem.

Run `docker compose --profile demo up --build --wait demo` to open the same
offline workspace at http://127.0.0.1:8001. The demo uses the existing image
and starts without the persistent Qdrant service.

## Evaluation

```bash
rag evaluate --output evaluation.json
```

The bundled fictional cases score expected sentences, source recall, citation
coverage, quote support, and abstention. The report records case and corpus
hashes. An exit code of 1 indicates at least one failed case, and 2 indicates an
invalid run. The published baseline includes near-topic failures.

For an optional Claude comparison on the same fixtures, use
`rag evaluate --backend claude --allow-network` or
`rag evaluate --backend agent --allow-network`. These modes use the configured
Anthropic account and can incur usage charges. The evaluation agent uses
document search only. See the [fixture guide](src/rag_assistant/evaluation_data/v1/README.md).

## What leaves your machine

- With `RAG_LLM=claude`, your question and the passages retrieved for it go to
  the Claude API. With `RAG_LLM=extractive`, nothing does.
- The agent can search and fetch web pages (Anthropic's servers do that; turn
  it off with `RAG_AGENT_WEB=false`) and look packages up on PyPI
  (`RAG_AGENT_PYPI=false`).
- The first run downloads the embedding and reranking models from Hugging Face.
- The usage telemetry that onnxruntime and the Qdrant server switch on by
  default is off.

## Architecture (so far)

```
INDEXING   files ─► loaders ─► recursive chunker ─► embedder (bge-small) ─► Qdrant
                                                                              │
RETRIEVAL  query ─► embed ─► vector search, 20 candidates ◄───────────────────┘
                 ─► cross-encoder reranker ─► the best top-k chunks

PIPELINE   rag ask "question" ─► retrieval ─► Claude, citations on ─► answer + [n]

WEB        browser ─► rag serve (FastAPI) ─► the pipeline or the agent, on a worker thread
                   ◄─ server-sent events: each step as it happens, then the answer and sources

AGENT      rag ask --agent "question"
                │
                ▼
             Claude ◄──────────── tool results ─────────────┐
                │                                           │
                ├─ asks for a tool ─► search_documents ─────┤  (the retrieval above)
                │                     lookup_python_package ┤  (the PyPI API)
                │                     web_search, web_fetch ┘  (Anthropic runs these)
                │
                ▼ answers, with citations
             self-check: a second model reads each statement next to its passages
                ├─ supported ─► done
                └─ not supported ─► the flagged statements go back to Claude, which revises

           Limits per attempt: RAG_AGENT_MAX_TURNS replies, RAG_AGENT_TOOL_BUDGET uses of each tool
```

The pipeline always retrieves once and answers. The agent decides for itself
where to look, and how often, within hard limits.

## Quality and engineering standards

Every pull request runs the same checks, on GitHub and (through pre-commit)
on your machine before each commit:

| Area | What runs |
|------|-----------|
| Style and bugs | ruff (pycodestyle, pyflakes, bugbear, bandit rules, complexity limits and more) |
| Formatting | ruff format, including the Python examples in Markdown |
| Types | mypy in strict mode |
| Safety rules | [NASA/JPL Power of Ten](LEARNING.md#engineering-standards), adapted to Python and checked by [`tools/power_of_ten.py`](tools/power_of_ten.py) |
| Tests | pytest on Python 3.11, 3.12, 3.13 and 3.14; at least 90% branch coverage; any warning fails the run |
| Security | Bandit and CodeQL (Python, JavaScript and the workflows) for the code, pip-audit and Dependabot for the dependencies and images |
| Packaging | the wheel is built, installed in a clean environment and used offline |
| Container | hadolint; the image is built, started next to Qdrant with compose, and asked a question over HTTP, offline; it must run as an ordinary user on a read-only filesystem |
| Releases | pushing a `vX.Y.Z` tag publishes a GitHub release with notes from [CHANGELOG.md](CHANGELOG.md) |

`make check` runs everything locally. [CONTRIBUTING.md](CONTRIBUTING.md) has
the details.

## Project layout

```
src/rag_assistant/     the package: ingestion/, retrieval.py, answering/, agent/, web/, cli.py, ...
tests/                 pytest suite (offline: in-memory Qdrant, a scripted Claude API)
tools/                 power_of_ten.py (rule checker), release_notes.py
data/sample/           three small Markdown documents to try things on
.github/               CI, CodeQL and release workflows, Dependabot, templates
Dockerfile             the image: two stages, runs as an ordinary user
compose.yaml           the chat next to a Qdrant server
```

## Tech stack

Python · Claude API (Claude Opus 5.5 with native citations, tool runner, message threads, web search and fetch; Claude Haiku 5.5 with structured outputs for the self-check) · Qdrant · fastembed (BAAI/bge-small-en-v1.5 embeddings, ms-marco-MiniLM cross-encoder) · httpx2 · pypdf · BeautifulSoup · Typer · pydantic-settings · FastAPI · Uvicorn · server-sent events · Docker · Docker Compose · pytest · ruff · mypy · hadolint · GitHub Actions · CodeQL

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and the
[code of conduct](CODE_OF_CONDUCT.md).

## License

[MIT](LICENSE)
