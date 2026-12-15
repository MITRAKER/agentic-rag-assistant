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

**Ask questions about your own documents and get answers that quote the exact
sentence they rely on.** An agent decides where to look (your documents, the
web or the PyPI API), a second model checks each statement against the
passages it cites, and a web chat shows every step as it happens. It runs on
your own machine: offline without an API key (the answers are then sentences
copied from your documents), or with Claude, which the agent and the
self-check need.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/chat-dark.png">
  <img src="docs/images/chat-light.png" width="880" alt="The chat answering 'How does Qdrant find similar vectors quickly?' in three sentences, each with a citation number. The third citation is open and shows the exact sentence it quotes from vector-databases.md, which is listed below as the source.">
</picture>

<sub>A real screenshot of `rag serve` on the sample documents, fully offline:
`RAG_EMBEDDER=hashing RAG_RERANKER=lexical RAG_LLM=extractive` (hashing
embeddings, the lexical reranker, and answers made of sentences taken from the
retrieved passages), so no API key and no model download. `RAG_LLM=extractive`
alone keeps the real embedding model and the cross-encoder.</sub>

> 📚 **Learning this?** [`LEARNING.md`](LEARNING.md) explains how every part was
> built, step by step: what, why, the concepts behind it, and exercises.

> **Why it's built this way:** [the story behind the build](#the-story-behind-the-build)
> covers the thinking, the tools I chose and the ones I passed on, and what I learned.

## Highlights

- **Answers you can check.** The retrieved passages go to Claude with native
  citations turned on, so each statement points to the exact sentence it came
  from. Select a number in the chat to read that quote.
- **An agent with hard limits.** In agent mode, Claude chooses where to look
  for each question: your documents, live package data on PyPI, or the web.
  Every loop has a bound (8 replies and 4 uses of each tool per attempt, one
  revision), following NASA/JPL's Power of Ten rule 2.
- **A self-check.** In agent mode, a second, smaller model reads each
  statement next to the passages it cites. A statement they don't support goes
  back to Claude for one revision.
- **Two-stage retrieval.** Local embeddings (bge-small) fetch 20 candidates
  from Qdrant, and a cross-encoder reads each one next to the question to keep
  the best 5.
- **Measured, and guarded in CI.** `rag evaluate` scores the offline pipeline
  (hashing embeddings, the lexical reranker and extractive answers) on 12
  questions whose answers were written by hand. Every pull request is
  compared with the saved baseline, and one that makes these answers worse
  fails.
- **A chat that defends itself.** Any web page you open can reach a server on
  your machine, so the chat refuses cross-site requests, DNS rebinding and
  oversized bodies, shows all text as text under a strict Content-Security-
  Policy, and stops an agent once no one is waiting for its answer.
- **Built like production code.** 371 tests run offline in about 20 seconds
  with 98% branch coverage. Strict typing, linting, security scanning, a
  Power of Ten rule checker, and a non-root, read-only Docker image that CI
  builds and starts on every pull request.

## How it works

```mermaid
flowchart LR
    subgraph once ["Ingest, once"]
        files["PDF, Markdown,<br/>text, HTML"] --> chunks["Chunks of about<br/>800 characters"]
        chunks --> embed["Local embeddings<br/>(bge-small)"] --> qdrant[("Qdrant")]
    end
    subgraph each ["Every question"]
        question["Question"] --> search["Vector search:<br/>20 candidates"]
        search --> rerank["Cross-encoder:<br/>the best 5"] --> claude["Claude,<br/>citations on"]
        claude --> answer["Answer with<br/>exact quotes"]
    end
    qdrant --> search
```

In agent mode (`rag ask --agent`, or the Agent box in the chat), Claude runs
the search itself, as often as it needs to, within the limits above:

```mermaid
flowchart LR
    question["Question"] --> claude{"Claude decides<br/>where to look"}
    claude -- search_documents --> docs["Your documents"]
    claude -- lookup_python_package --> pypi["PyPI API"]
    claude -- "web_search, web_fetch" --> web["The web"]
    docs & pypi & web --> claude
    claude -- "answer with citations" --> check{"Self-check by<br/>a second model"}
    check -- supported --> done["Answer"]
    check -- "statements not supported" --> claude
```

Tool results reach Claude framed as data, not instructions, and web fetch may
open only links that came from you or from a web search, never links planted
in a document.

## Evaluation

```text
$ rag evaluate --baseline src/rag_assistant/evaluation_data/v1/baseline-results.json
Evaluation synthetic-v1: 12 cases, extractive answers, hashing-384 embeddings, lexical reranker

  Measure                       Now   Baseline
  Cases passed                10/12      10/12
  Exact answers                 8/8        8/8
  Expected sources found        8/8        8/8
  Expected citations            8/8        8/8
  Quotes found in source      14/14      14/14
  Correct abstentions           2/4        2/4

Failed cases:
  u02-near-topic (failing in the baseline too): What is the Quillwood returns restocking fee?
      answered: The Quillwood returns window is 21 calendar days.
  u03-missing-attribute (failing in the baseline too): What is the support desk telephone number?
      answered: The support desk opens at 09:00 UTC. The priority support channel is email.

No regressions against the baseline.
```

The suite has six two-sentence documents about a fictional company and 12
questions. For each of the eight answerable questions, the expected sentence
and the file it's in were written by hand, never taken from the system's
output. Of the other four, three ask for something the documents don't say
and one runs against an empty collection: the right reply is to say so and
cite nothing.

| Measure | What it checks |
|---------|----------------|
| Cases passed | An answerable case needs the exact answer, the expected citations, every quote found in its source and the expected source retrieved; an unanswerable one needs a correct abstention. A case that ends in an error fails |
| Exact answers | The answer is exactly the expected sentences (order and spacing aside) |
| Expected sources found | The file that holds the answer was retrieved |
| Expected citations | The answer cites exactly the expected sentences, in the expected file |
| Quotes found in source | Each quote appears word for word in the passage it cites |
| Correct abstentions | When the documents don't say, the answer says so and cites nothing |

Each document fits in one chunk, and a search returns five of the six
(`top_k` is 5). So here, "Expected sources found" can only miss when the right
file ranks last of six, and the extractive answerer copies its quotes straight
from the retrieved passages. Those two measures matter for a larger suite,
and the quotes also for Claude, whose citations come from the API; on this
one, the telling measures are the exact answers, the citations and the
abstentions.

The two failures are kept on purpose, because they show a real limit. Asked
for a restocking fee or a phone number that the documents never mention, the
offline answerer quotes the closest related sentence instead of saying it
doesn't know: matching words can't tell a related fact from an answer. Making
it pass these two questions would only teach it these two questions, so it's
left as it is and measured. [Step 5 of LEARNING.md](LEARNING.md#step-5-evaluation-and-an-offline-demo)
explains this and the rest of the design.

In CI, the suite runs offline on every pull request and is compared with the
committed baseline: a case that passed and now fails, or a measure that counts
more failures than before, fails the check. That run scores the offline
pipeline only. `rag evaluate` always retrieves with hashing embeddings and the
lexical reranker, whatever the backend, so bge-small and the cross-encoder are
never part of a scored run, and CI has no API key, so Claude isn't either.
Unit tests check the code that calls Claude and the cross-encoder, with
stand-ins (a scripted API, a pretend model), and that a failed bge-small
download is explained.

`rag evaluate --backend claude --allow-network` (or
`--backend agent --allow-network`) runs the same questions through Claude, on
the same offline retrieval, which makes paid API calls; no Claude run is
recorded in the repository yet.
The [fixture guide](src/rag_assistant/evaluation_data/v1/README.md) has the
details. This is a small development suite, not a benchmark.

## Quick start

Needs Python 3.11 or newer.

```bash
git clone https://github.com/MITRAKER/agentic-rag-assistant
cd agentic-rag-assistant
python -m venv .venv && source .venv/bin/activate
pip install -e ".[web]"
```

**Try it in a minute, offline:** `rag serve --demo` starts a separate, simpler
demo page (not the chat in the screenshot) on two short documents about a
fictional company, and prints the address to open, http://127.0.0.1:8000. It
needs no API key and downloads nothing. Ask the two suggested questions, one
the documents answer with a citation and one they can't answer, and open a
citation to see its quote.

**With the real models, on the sample documents (or a folder of your own):**

```bash
rag ingest data/sample                   # first run downloads the embedding model (~70 MB)
rag stats                                # how many chunks are stored
rag search "what is cosine similarity?"  # reranked (~80 MB model, once); --no-rerank to compare
RAG_LLM=extractive rag ask "How does Qdrant find similar vectors quickly?"   # offline, no API key

export ANTHROPIC_API_KEY=sk-ant-...      # or put it in .env
rag ask "How does Qdrant find similar vectors quickly?" -v
rag ask --agent "Which Qdrant index do my notes describe, and what is the latest qdrant-client?" -v
rag serve                                # the chat, on http://localhost:8000 (Ctrl+C stops it)
```

**To work on it:** `pip install -e ".[dev]"` and `pre-commit install` (or
`make install` for both), then `pytest` (offline) or `make check` for the
pre-commit hooks, the tests and the security scans.

Settings are environment variables; see [`.env.example`](.env.example). An
invalid value (for example `RAG_TOP_K=0`) stops the program with a message
naming the variable. The embedded database (`RAG_QDRANT_PATH`) can be opened by
one program at a time, so ingest before you start `rag serve`, or stop it
first. With a Qdrant server (`RAG_QDRANT_URL`, or Docker below) both can run
at once.

## Run it with Docker

Needs Docker with Compose 2.24 or newer.

```bash
cp .env.example .env                   # add your ANTHROPIC_API_KEY (or set RAG_LLM=extractive)
docker compose up --build --wait       # the chat and a Qdrant server, each in its own container
docker compose run --rm app rag ingest /data/sample   # ingest anything you put in ./data
# then open http://localhost:8000
docker compose down                    # stop; the documents and models stay in volumes
```

The first start downloads the embedding and reranking models (about 150 MB)
into a volume, so it takes a minute or two. The chat is published on
127.0.0.1 only, Qdrant isn't published at all, and the app runs as an
ordinary user with a read-only filesystem.

`docker compose --profile demo up --build --wait demo` starts the offline demo
instead, at http://127.0.0.1:8001, without Qdrant.

## What leaves your machine

- With `RAG_LLM=claude`, your question and the passages retrieved for it go to
  the Claude API. With `RAG_LLM=extractive`, nothing does.
- The agent can search and fetch web pages (Anthropic's servers do that; turn
  it off with `RAG_AGENT_WEB=false`) and look packages up on PyPI
  (`RAG_AGENT_PYPI=false`).
- The first run downloads the embedding and reranking models from Hugging Face.
- The usage telemetry that onnxruntime and the Qdrant server switch on by
  default is off.

## Quality and engineering standards

Every pull request runs these checks on GitHub (Dependabot and the release
workflow run on their own). The first four rows also run on your machine
before each commit, through pre-commit, and `make check` adds the tests (which
include the comparison with the baseline) and the security scans with Bandit
and pip-audit:

| Area | What runs |
|------|-----------|
| Style and bugs | ruff (pycodestyle, pyflakes, bugbear, bandit rules, complexity limits and more) |
| Formatting | ruff format, including the Python examples in Markdown |
| Types | mypy in strict mode |
| Safety rules | [NASA/JPL Power of Ten](LEARNING.md#engineering-standards), adapted to Python and checked by [`tools/power_of_ten.py`](tools/power_of_ten.py) |
| Tests | pytest on Python 3.11, 3.12, 3.13 and 3.14; at least 90% branch coverage; any warning fails the run |
| Answers | the evaluation suite, offline, compared with the committed baseline: answers that get worse fail the run |
| Security | Bandit and CodeQL (Python, JavaScript and the workflows) for the code, pip-audit and Dependabot for the dependencies and images |
| Packaging | the wheel is built, installed in a clean environment and used offline |
| Container | hadolint; the image is built, started next to Qdrant with compose, and asked a question over HTTP, offline; it must run as an ordinary user on a read-only filesystem |
| Releases | pushing a `vX.Y.Z` tag publishes a GitHub release with notes from [CHANGELOG.md](CHANGELOG.md) |

[CONTRIBUTING.md](CONTRIBUTING.md) has the details.

## How it was built

The project was built in five steps, and [LEARNING.md](LEARNING.md) has a
lesson for each: what was built, why it was designed that way, and exercises.

| Step | What it adds |
|------|--------------|
| [1. Ingestion](LEARNING.md#step-1-ingestion) | Loaders for PDF, Markdown, text and HTML; recursive chunking with sentence-aligned overlap; local embeddings; Qdrant; re-ingesting without duplicates |
| [2. Answers with citations](LEARNING.md#step-2-answering-with-citations) | Claude with native `search_result` citations, refusal and fallback handling, the offline extractive answerer, `rag ask` |
| [Engineering standards](LEARNING.md#engineering-standards) | CI/CD on GitHub Actions, the Power of Ten rules adapted to Python, strict typing, security scanning, release automation |
| [3. The agentic layer](LEARNING.md#step-3-the-agentic-layer) | The bounded tool loop (documents, web, PyPI), the cross-encoder reranker, the self-check and its revision |
| [4. A chat page and Docker](LEARNING.md#step-4-a-chat-page-and-docker) | `rag serve`: streamed steps, quotes behind citations, web security; a two-stage, non-root image and a compose file, both tested in CI |
| [5. Evaluation and an offline demo](LEARNING.md#step-5-evaluation-and-an-offline-demo) | `rag evaluate`, its baseline and its CI check; `rag serve --demo` |

## Project layout

```
src/rag_assistant/
  ingestion/           loaders, the recursive chunker, the ingest pipeline
  retrieval.py         vector search and the rerankers
  answering/           Claude with citations, and the offline extractive answerer
  agent/               the tool loop, the tools and the self-check
  web/                 the chat: the FastAPI server, the stream, and the page (static/)
  evaluate.py          the evaluation, with evaluation_data/ (questions, documents, baseline)
  demo_web.py          the offline demo (rag serve --demo), with web_assets/ and demo_data/
  cli.py               the rag command
tests/                 pytest suite (offline: in-memory Qdrant, a scripted Claude API)
tools/                 power_of_ten.py (rule checker), release_notes.py
data/sample/           three small Markdown documents to try things on
docs/images/           the screenshots in this README
.github/               CI, CodeQL and release workflows, Dependabot, templates
Dockerfile             the image: two stages, runs as an ordinary user
compose.yaml           the chat next to a Qdrant server, and the demo
```

## Tech stack

Python · Claude API (Claude Opus 5.5 with native citations, tool runner, message threads, web search and fetch; Claude Haiku 5.5 with structured outputs for the self-check) · Qdrant · fastembed (BAAI/bge-small-en-v1.5 embeddings, ms-marco-MiniLM cross-encoder) · httpx2 · pypdf · BeautifulSoup · Typer · pydantic-settings · FastAPI · Uvicorn · server-sent events · Docker · Docker Compose · pytest · ruff · mypy · hadolint · GitHub Actions · CodeQL

## The story behind the build

### Why I built it

A language model answers from memory, and memory is frozen at training time,
knows nothing about your documents, and sometimes invents things with full
confidence. I wanted an assistant whose every statement I could check: it
should quote the exact sentence it relied on, say when my documents don't
answer, and run on my own machine without sending my documents anywhere I
didn't choose.

### How I thought about it

I built it in five steps, each with a lesson in [LEARNING.md](LEARNING.md):
ingestion, answers with citations, the engineering standards, the agent
layer, the chat page and Docker, and finally evaluation and an offline demo.

Three ideas guided it. **Start with a workflow, add an agent only where it
earns its place**: `rag ask` retrieves and answers in one predictable request;
the agent mode, where Claude chooses where to look, is for questions that need
it. **Limits the model can't argue with**: the prompt asks for restraint, the
code enforces it. **Measure before you claim**: twelve hand-written questions
with known answers guard every pull request.

### The tools I chose, and the ones I didn't

| Need | I chose | I passed on | Why |
|---|---|---|---|
| Citations | Claude's native citations (`search_result` blocks, one sentence per text block) | Asking the model to write `[2]` after each claim | Prompt-based citations can point at the wrong chunk or "quote" a sentence that isn't there. Native citations point to the exact sentence it came from |
| Embeddings | `bge-small-en-v1.5` through fastembed, on the CPU | Hosted embedding APIs | Free, no API key, ranks well for its size, and the documents never leave the machine. An `Embedder` protocol makes swapping in another model one new class |
| Vector store | Qdrant, embedded by default, server mode in Docker | | The same Python API in both modes, so it works right after `pip install` and scales to a real server with one setting |
| Retrieval | Two stages: vector search for 20 candidates, a local cross-encoder keeps the best 5 | Vector search alone | A bi-encoder scales but never sees the question and the passage together. A cross-encoder does, and is too slow to run on everything, so it reranks a short list |
| Agent loop | The Claude SDK's tool runner with hard budgets (8 replies, 4 uses per tool, 1 revision) | A loop with no bound | A model-controlled loop still has to end (Power of Ten rule 2). An exhausted budget returns an error the model can read and recover from |
| Checking answers | A second, smaller model (Claude Haiku) with structured outputs, statement by statement | Trusting citations alone | A citation proves the passage exists, not that it says what the answer claims. A model that didn't write the answer has no stake in defending it |
| No API key? | An extractive answerer and hashing embeddings, offline | Requiring a key | Anyone can run the whole thing, and every test runs offline in about 20 seconds |
| The chat | FastAPI with Server-Sent Events, and a page of one HTML file, one script and one stylesheet | A frontend framework and a build step | Every step streams as it happens, and a server on localhost still has to defend against any web page you open |

### Trade-offs I accepted

- **The offline answerer fails two of twelve questions, and I left it that
  way.** It picks sentences that share keywords with the question, so it can
  cite a real sentence that answers a different question. A rule like "say I
  don't know unless every important word appears" would fix those two and
  break cases that pass today. The baseline records the failures honestly.
- **Agent mode costs more and varies more.** That is why plain retrieval is
  the default and the agent is opt-in.
- **Paid evaluations run only when I ask.** CI checks the offline pipeline
  against its saved baseline on every pull request, for free.

### What I learned

- **You are responsible for what your dependencies do.** Running the image on
  a read-only filesystem surfaced a warning nobody asked for: onnxruntime was
  writing a telemetry device ID on every command, even `rag --help`. One line
  now turns it off, and the Qdrant server's telemetry is off in `compose.yaml`.
  A read-only filesystem turns writes nobody knew about into errors you can
  see.
- **Tools turn prompt injection into actions.** Tool results reach Claude
  framed as data, and web fetch may open only links that came from me or a
  web search, never links planted in a document.
- **Sometimes the best model call is no call.** When nothing is retrieved,
  the answer is "I couldn't find anything", without asking the model.

### Skills this project shows

**Hard skills:** retrieval-augmented generation end to end (loading,
chunking, embeddings, HNSW vector search, cross-encoder reranking), the
Claude API (citations, tool use, structured outputs, web search and fetch),
agent design with enforced budgets, LLM evaluation with a CI baseline, Qdrant,
FastAPI and Server-Sent Events, web security for local servers (CSRF, DNS
rebinding, CSP), Docker and Compose, Python with mypy `--strict`, 98% branch
coverage, CodeQL and Bandit.

**Soft skills:** privacy by default, choosing the boring option (a workflow)
before the exciting one (an agent), honest reporting of known failures, and
following a stray warning until I understood it.

I built this with Claude Code as a pair programmer. I set the direction, made
the design calls, reviewed every change and held it to the checks above.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and the
[code of conduct](CODE_OF_CONDUCT.md).

## License

[MIT](LICENSE)
