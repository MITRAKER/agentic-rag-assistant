"""Command line interface.

rag ingest data/sample          # load, chunk, embed and store documents
rag search "what is RAG?"       # search and rerank, prints the best chunks
rag ask "what is RAG?"          # answer with citations
rag ask --agent "what is RAG?"  # let Claude choose its sources and check its answer
rag serve                       # the web chat, on http://localhost:8000
rag serve --demo                # open the isolated fictional demo
rag evaluate                    # run the versioned offline evaluation
rag stats                       # how many chunks are stored
"""

from __future__ import annotations

import ipaddress
import json
import os
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn, cast

import typer
from pydantic import ValidationError

from rag_assistant.answering import Answer, CheckResult, Source, answer_question, get_answerer
from rag_assistant.config import Settings, get_settings
from rag_assistant.embeddings import EmbeddingModelError, get_embedder
from rag_assistant.ingestion import IngestionError, ingest_path
from rag_assistant.retrieval import RerankerModelError, Retriever, make_retriever
from rag_assistant.vectorstore import VectorStore, make_client

if TYPE_CHECKING:
    from pydantic_core import ErrorDetails

    from rag_assistant.evaluate import EvaluationReport, Experiment
    from rag_assistant.evaluation_backends import Backend
    from rag_assistant.evaluation_summary import Baseline

app = typer.Typer(help="Agentic RAG knowledge assistant", no_args_is_help=True)
# The demo container publishes its port on the host's loopback interface.
CONTAINER_BIND = "0.0.0.0"  # noqa: S104  # nosec B104


def _host_for_browser(host: str) -> str:
    """HOST as it goes in an address to open in a browser on this machine."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:  # a name, such as localhost or myserver.lan
        return host
    if address.is_unspecified or address.is_loopback:  # 0.0.0.0 and :: include this machine
        return "localhost"
    return f"[{host}]" if isinstance(address, ipaddress.IPv6Address) else host  # [::5]:8000


def _load_settings() -> Settings:
    """Read the settings; on a bad value, name the variable instead of showing a traceback."""
    try:
        return get_settings()
    except ValidationError as e:
        _fail("Invalid settings: " + "; ".join(_describe(err) for err in e.errors()))


def _describe(error: ErrorDetails) -> str:
    """'RAG_TOP_K: Input should be greater than or equal to 1'."""
    field = str(error["loc"][0]) if error["loc"] else ""
    if not field:  # a check across several settings, e.g. overlap vs. chunk size
        return error["msg"].removeprefix("Value error, ")
    variable = field if field.isupper() else f"RAG_{field.upper()}"
    return f"{variable}: {error['msg']}"


@contextmanager
def _open_store(settings: Settings) -> Iterator[VectorStore]:
    try:
        embedder = get_embedder(settings)
    except EmbeddingModelError as e:  # e.g. no internet for the first download
        _fail(str(e))
    client = make_client(settings)
    try:
        yield VectorStore(client, settings.collection, embedder)
    finally:
        client.close()  # embedded Qdrant locks its folder until the client closes


@contextmanager
def _open_retriever(
    settings: Settings, top_k: int | None = None, rerank: bool = True
) -> Iterator[Retriever]:
    with _open_store(settings) as store:
        try:
            retriever = make_retriever(settings, store, top_k, rerank)
        except RerankerModelError as e:  # e.g. no internet for the first download
            _fail(str(e))
        yield retriever


@app.command()
def ingest(path: str = typer.Argument(..., help="File or folder to ingest")) -> None:
    """Load, chunk, embed and store documents."""
    settings = _load_settings()
    try:
        with _open_store(settings) as store:
            report = ingest_path(path, store, settings.chunk_size, settings.chunk_overlap)
    except FileNotFoundError:
        _fail(f"No such file or folder: {path}")
    except IngestionError as e:  # unsupported file type, or over a size or count limit
        _fail(str(e))
    typer.echo(
        f"Ingested {report.files} file(s), {report.documents} document(s), "
        f"{report.chunks} chunk(s)."
    )


@app.command()
def search(
    query: str,
    top_k: int = typer.Option(5, "--top-k", "-k"),
    rerank: bool = typer.Option(
        True, "--rerank/--no-rerank", help="Rerank the vector search results (RAG_RERANKER)"
    ),
) -> None:
    """Show the chunks that best match QUERY, with their similarity and rerank scores."""
    with _open_retriever(_load_settings(), top_k, rerank) as retrieve:
        sources = retrieve(query)
    for i, src in enumerate(sources, start=1):
        where = src.source + (f", page {src.metadata['page']}" if "page" in src.metadata else "")
        reranked = "" if src.rerank_score is None else f"  rerank {src.rerank_score:.3f}"
        preview = src.text[:200].replace("\n", " ")
        typer.echo(f"[{i}] {src.score:.3f}{reranked}  {where}\n    {preview}...\n")


@app.command()
def ask(
    question: str,
    top_k: int = typer.Option(None, "--top-k", "-k", help="Chunks to retrieve (default RAG_TOP_K)"),
    agent: bool = typer.Option(
        False, "--agent", "-a", help="Let Claude choose its sources, then check its answer"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Show model, tokens, sources and the agent's steps"
    ),
) -> None:
    """Answer QUESTION from your documents, with citations."""
    import anthropic  # imported here, not at the top: it takes most of a second to load
    import httpx2

    from rag_assistant.answering.claude import MissingCredentialsError, explain_failure

    settings = _load_settings()
    if agent and settings.llm != "claude":
        _fail("The agent needs Claude: set RAG_LLM=claude and ANTHROPIC_API_KEY.")
    try:
        answer = _answer(settings, question, top_k, agent)
    except (MissingCredentialsError, anthropic.AnthropicError, httpx2.RequestError) as e:
        _fail(explain_failure(e, settings.llm_model) or str(e))

    _print_answer(answer, verbose)


def _answer(settings: Settings, question: str, top_k: int | None, agent: bool) -> Answer:
    # The client comes first, so missing credentials fail before any model loads.
    if agent:
        from rag_assistant.agent import get_agent
        from rag_assistant.answering.claude import client_from_settings

        client = client_from_settings(settings)
        with _open_retriever(settings, top_k) as retriever:
            return get_agent(settings, retriever, client).answer(question)
    answerer = get_answerer(settings)
    with _open_retriever(settings, top_k) as retriever:
        return answer_question(question, retriever, answerer)


def _fail(message: str) -> NoReturn:
    typer.secho(message, fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


def _print_answer(answer: Answer, verbose: bool) -> None:
    rendered = answer.render()
    if rendered:  # an agent that ran out of turns has no answer, only a warning
        typer.echo(rendered)
    _print_warnings(answer)
    cited = answer.cited_source_indices()
    if cited:
        typer.echo("\nSources:")
        for n, idx in enumerate(cited, start=1):
            typer.echo(f"[{n}] {_describe_source(answer.sources[idx])}")
            if verbose:  # the exact passages the answer relied on
                _print_quotes(answer, idx)
    if not verbose:
        return
    uncited = [s for i, s in enumerate(answer.sources) if i not in cited]
    if uncited:
        typer.echo("\nRetrieved but not cited:")
        for src in uncited:
            typer.echo(f"  - {_describe_source(src)}")
    if answer.steps:
        typer.echo("\nSteps:")
        for n, step in enumerate(answer.steps, start=1):
            typer.echo(f'  {n}. {step.tool} "{step.input}" -> {step.outcome}')
    typer.echo(
        f"\nModel: {answer.model or 'none'} | tokens in/out: "
        f"{answer.input_tokens}/{answer.output_tokens} | "
        f"cited: {answer.coverage:.0%} of the answer"
    )


def _print_warnings(answer: Answer) -> None:
    if answer.stop_reason == "max_tokens":
        typer.secho("\n(The answer was cut off: raise RAG_LLM_MAX_TOKENS.)", fg="yellow")
    if answer.stop_reason == "model_context_window_exceeded":
        typer.secho(
            "\n(The answer was cut off: what the model read filled its context window. "
            "Ask a narrower question, or retrieve fewer chunks with --top-k.)",
            fg="yellow",
        )
    if answer.stop_reason in ("tool_use", "pause_turn"):
        typer.secho(
            "\n(The agent used all RAG_AGENT_MAX_TURNS replies before it could answer.)",
            fg="yellow",
        )
    if answer.fallback_from:
        typer.secho(
            f"\n({answer.fallback_from} declined; answered by {answer.model}.)", fg="yellow"
        )
    if answer.check:
        _print_check(answer.check, answer.complete)


def _print_check(check: CheckResult, complete: bool) -> None:
    if check.verdict == "skipped":
        if complete:  # an unfinished answer already has a warning of its own
            typer.secho(f"\n(Not self-checked: {check.feedback})", fg="yellow")
        return
    if not check.passed:
        typer.secho(f"\n(Self-check: {check.verdict.replace('_', ' ')}.", fg="yellow")
        for claim in check.unsupported_claims:
            typer.secho(f"  Not supported by its sources: {claim}", fg="yellow")
        typer.secho(f"  {check.feedback})" if check.feedback else ")", fg="yellow")


def _describe_source(src: Source) -> str:
    """'vector-databases.md  (Vector Databases, similarity 0.83)' or a URL and its kind."""
    if src.kind == "document":
        return f"{src.label}  ({src.title}, similarity {src.score:.2f})"
    return f"{src.label}  ({src.title}, {'web' if src.kind == 'web' else 'API'})"


def _print_quotes(answer: Answer, idx: int) -> None:
    quotes = (
        c.cited_text for seg in answer.segments for c in seg.citations if c.source_index == idx
    )
    for q in dict.fromkeys(quotes):  # unique, keeps order
        typer.echo(textwrap.indent(textwrap.fill(f'"{q}"', 88), "    "))


@app.command()
def serve(
    host: str = typer.Option(
        "127.0.0.1", help="Address to listen on. 0.0.0.0 accepts other machines (Docker needs it)."
    ),
    port: int = typer.Option(8000, min=1, max=65535, help="Port to listen on"),
    demo: Annotated[bool, typer.Option(help="Use an isolated fictional index offline")] = False,
) -> None:
    """Start the web chat at http://HOST:PORT. Configured chat needs the optional "web" extra."""
    if demo:
        _serve_demo(host, port)
        return
    # The help screen reads square brackets as formatting, so the install command
    # is in the message below, shown when the extra is missing, and in the README.
    try:
        import uvicorn

        from rag_assistant.web import create_app, open_assistant
    except ImportError:
        _fail('The web chat needs the "web" extra: pip install "rag-assistant[web]"')
    from rag_assistant.answering.claude import MissingCredentialsError

    settings = _load_settings()
    try:
        with open_assistant(settings) as assistant:
            shown = _host_for_browser(host)
            typer.echo(f"The web chat is at http://{shown}:{port} (Ctrl+C stops it).")
            uvicorn.run(create_app(assistant, settings), host=host, port=port)
    except (MissingCredentialsError, EmbeddingModelError, RerankerModelError) as e:
        _fail(str(e))


def _serve_demo(host: str, port: int) -> None:
    from rag_assistant.demo_web import Chat, demo_settings, seed_demo, serve_chat

    if host not in ("127.0.0.1", "localhost", CONTAINER_BIND):
        _fail("Use 127.0.0.1 for local chat, or 0.0.0.0 inside a container.")
    settings = demo_settings()
    try:
        with _open_retriever(settings) as retrieve:
            documents = seed_demo(settings, retrieve)
            typer.echo(f"Open http://127.0.0.1:{port} in your browser.")
            serve_chat(Chat(settings, retrieve, documents), host, port)
    except OSError as error:
        _fail(f"Could not open the chat workspace: {error}")
    except KeyboardInterrupt:
        typer.echo("\nChat server stopped.")


@app.command()
def evaluate(
    cases: Annotated[Path | None, typer.Option(help="Path to an evaluation case manifest")] = None,
    corpus: Annotated[Path | None, typer.Option(help="Directory of evaluation documents")] = None,
    output: Annotated[Path | None, typer.Option(help="Write the full JSON report here")] = None,
    baseline: Annotated[
        Path | None, typer.Option(help="A saved report to compare with: fail only if worse")
    ] = None,
    backend: Annotated[str, typer.Option(help="extractive, claude, or agent")] = "extractive",
    allow_network: Annotated[bool, typer.Option(help="Allow requests to Claude")] = False,
) -> None:
    """Score the answers on a versioned set of questions whose answers were written in advance.

    Exit status: 0 when every case passes (with --baseline: when nothing got worse),
    1 when answers fall short, 2 when the run couldn't be done or its report saved.
    """
    from rag_assistant.evaluate import evaluate as run_evaluation
    from rag_assistant.evaluation_summary import load_baseline, summarize

    try:
        if backend not in ("extractive", "claude", "agent"):
            raise ValueError("Choose extractive, claude, or agent for --backend.")
        # Whatever can be refused is refused before the first case runs, so a wrong
        # baseline or path costs nothing, even with a paid backend.
        saved = load_baseline(baseline) if baseline is not None else None
        if output is not None:
            _check_output(output, baseline)
        report = run_evaluation(
            cases,
            corpus,
            cast("Backend", backend),
            allow_network=allow_network,
            before_run=partial(_before_first_case, saved=saved, output=output),
        )
    except (OSError, ValueError) as error:
        typer.secho(f"Could not run evaluation: {error}", fg="red", err=True)
        raise typer.Exit(2) from error
    not_saved = _save_report(report, output) if output is not None else None
    summary = summarize(report, saved)
    typer.echo("\n".join(summary.lines))
    if not_saved is not None:  # after the summary, so the run's result is still shown
        typer.secho(f"Could not save the report: {not_saved}", fg="red", err=True)
        raise typer.Exit(2)
    if not summary.ok:
        raise typer.Exit(1)


def _same_file(path: Path, other: Path) -> bool:
    """Whether two paths name one file: spelled differently, through a link, or hard-linked."""
    # os.path.realpath, unlike Path.resolve before Python 3.13, doesn't raise on a link loop.
    if os.path.realpath(path) == os.path.realpath(other):
        return True
    return path.exists() and other.exists() and path.samefile(other)


def _check_output(output: Path, baseline: Path | None) -> None:
    """Refuse an --output the report can't or mustn't be saved to."""
    if baseline is not None and _same_file(output, baseline):
        # Overwriting the baseline with a worse run would hide the regression next time.
        raise ValueError(
            "--output would overwrite the baseline it is compared with. Save the run to "
            "another file, or leave out --baseline to save a new baseline."
        )
    if output.is_dir():
        raise ValueError(f"--output must be a file, not a folder: {output}")


def _before_first_case(experiment: Experiment, saved: Baseline | None, output: Path | None) -> None:
    """The last checks, once the experiment is known; then the report's folder."""
    from rag_assistant.evaluation_summary import check_same_experiment

    if saved is not None:
        check_same_experiment(experiment, saved)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        unwritable = output.exists() and not os.access(output, os.W_OK)
        if unwritable or not os.access(output.parent, os.W_OK):
            raise ValueError(f"--output can't be written: {output}")


def _save_report(report: EvaluationReport, output: Path) -> OSError | None:
    """Write the full JSON report; return the error instead of raising it."""
    report_json = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    try:
        output.write_text(report_json + "\n", encoding="utf-8")
    except OSError as error:
        return error
    return None


@app.command()
def stats() -> None:
    """Print how many chunks are stored."""
    settings = _load_settings()
    with _open_store(settings) as store:
        n = store.count()
    typer.echo(f"{n} chunk(s) in collection '{settings.collection}'.")


if __name__ == "__main__":
    app()
