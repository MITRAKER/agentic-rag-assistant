"""Reproducible synthetic evaluation; offline by default, with explicit provider opt-in.

Run ``rag evaluate --output evaluation.json``. A report can contain genuine
failures: lexical extraction is not semantic answerability.
evaluation_summary.py prints the result and compares it with a saved baseline.
"""

from __future__ import annotations

import hashlib
import platform
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

import anthropic
import httpx2
from pydantic import BaseModel, ConfigDict, Field, model_validator
from qdrant_client import QdrantClient

from rag_assistant.answering import NO_RESULTS, Answer
from rag_assistant.answering.extractive import NOT_FOUND
from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.evaluation_backends import Backend, EvaluationBackend, create_backend
from rag_assistant.ingestion import ingest_path
from rag_assistant.retrieval import LexicalReranker, Retriever
from rag_assistant.vectorstore import VectorStore

MAX_INPUT_BYTES = 1_000_000
MAX_CORPUS_FILES = 100
MAX_CASES = 100
MAX_PROVIDER_CASES = 12


class ExpectedEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(pattern=r"^[A-Za-z0-9_-]+\.md$")
    sentence: str = Field(min_length=1, max_length=10_000)


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9-]+$", max_length=100)
    question: str = Field(min_length=1, max_length=5_000)
    answerable: bool
    expected: tuple[ExpectedEvidence, ...] = ()
    empty_store: bool = False

    @model_validator(mode="after")
    def coherent_expectations(self) -> EvaluationCase:
        if self.answerable != bool(self.expected):
            raise ValueError("Answerable cases need evidence; unanswerable cases must omit it.")
        if self.answerable and self.empty_store:
            raise ValueError("An empty collection cannot answer a question.")
        return self


class EvaluationSuite(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal["synthetic-v1"]
    cases: tuple[EvaluationCase, ...] = Field(min_length=1, max_length=MAX_CASES)

    @model_validator(mode="after")
    def unique_ids(self) -> EvaluationSuite:
        if len({case.id for case in self.cases}) != len(self.cases):
            raise ValueError("Case IDs must be unique.")
        return self


@dataclass(frozen=True)
class ObservedCitation:
    source: str | None
    quote: str
    valid: bool


@dataclass(frozen=True)
class CaseResult:
    id: str
    question: str
    answerable: bool
    answer: str
    retrieved_sources: tuple[str, ...]
    citations: tuple[ObservedCitation, ...]
    answer_exact_match: bool | None
    expected_sources_found: int
    expected_sources_total: int
    citation_support_match: bool
    abstention_correct: bool | None
    model: str | None = None
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    checker_verdict: str | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        if self.error is not None:
            return False
        valid = all(citation.valid for citation in self.citations)
        if not self.answerable:
            return bool(self.abstention_correct) and valid
        retrieved = self.expected_sources_found == self.expected_sources_total
        return bool(self.answer_exact_match) and self.citation_support_match and valid and retrieved


@dataclass(frozen=True)
class Metric:
    numerator: int
    denominator: int

    @property
    def rate(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None

    def to_dict(self) -> dict[str, int | float | None]:
        return {**asdict(self), "rate": self.rate}


@dataclass(frozen=True)
class Experiment:
    """What identifies a run, all known before its first case: runs compare only if it matches."""

    suite_version: str
    cases_sha256: str
    corpus_sha256: dict[str, str]
    backend: str
    config: dict[str, Any]
    case_ids: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationReport:
    suite_version: str
    cases_sha256: str
    corpus_sha256: dict[str, str]
    implementation_sha256: dict[str, str]
    environment: dict[str, str]
    cases: tuple[CaseResult, ...]
    backend: Backend
    backend_config: dict[str, Any]

    @property
    def passed(self) -> bool:
        return all(case.passed for case in self.cases)

    @property
    def experiment(self) -> Experiment:
        return Experiment(
            self.suite_version,
            self.cases_sha256,
            self.corpus_sha256,
            self.backend,
            self.backend_config,
            tuple(case.id for case in self.cases),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["schema_version"] = "rag-offline-evaluation-v1"
        data["mode"] = "offline pipeline baseline" if self.backend == "extractive" else "provider"
        data["manual_review_required"] = self.backend != "extractive"
        data["config"] = data.pop("backend_config")
        data["passed"] = self.passed
        data["cases"] = [dict(asdict(case), passed=case.passed) for case in self.cases]
        data["metrics"] = {name: metric.to_dict() for name, metric in metrics(self.cases).items()}
        data["limitations"] = [
            "Selected fictional development cases; no held-out or live provider claim.",
            "Hashing and lexical extraction do not measure semantic model quality.",
            "Sentence match ignores whitespace and sentence order, but rejects extra facts.",
            "Citation validity checks provenance, not semantic entailment.",
            "Scripted agent contract tests are separate from these pipeline measurements.",
            "Exact matching can reject correct provider paraphrases; manual review is required.",
            "Reported agent tokens exclude checker tokens; no cost estimate is computed.",
            "Provider errors retain unknown usage; SDK timeout is not a hard wall-clock limit.",
        ]
        return data


def metrics(cases: tuple[CaseResult, ...]) -> dict[str, Metric]:
    supported = [case for case in cases if case.answerable]
    missing = [case for case in cases if not case.answerable]
    citations = [citation for case in cases for citation in case.citations]
    return {
        "end_to_end": Metric(sum(case.passed for case in cases), len(cases)),
        "answer_exact_match": Metric(
            sum(bool(c.answer_exact_match) for c in supported), len(supported)
        ),
        "retrieval_source_recall": Metric(
            sum(c.expected_sources_found for c in supported),
            sum(c.expected_sources_total for c in supported),
        ),
        "citation_support_match": Metric(
            sum(c.citation_support_match for c in supported), len(supported)
        ),
        "citation_validity": Metric(sum(c.valid for c in citations), len(citations)),
        "abstention": Metric(sum(bool(c.abstention_correct) for c in missing), len(missing)),
    }


def _normal(text: str) -> str:
    return " ".join(text.split())


def _answer_sentences(text: str) -> tuple[str, ...]:
    # Independent of the application's candidate sentence splitter.
    return tuple(sorted(_normal(s) for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s))


def _citations(answer: Answer) -> tuple[ObservedCitation, ...]:
    found: list[ObservedCitation] = []
    for segment in answer.segments:
        for citation in segment.citations:
            index = citation.source_index
            if not 0 <= index < len(answer.sources):
                found.append(ObservedCitation(None, citation.cited_text, False))
                continue
            source = answer.sources[index]
            valid = bool(citation.cited_text.strip()) and citation.cited_text in source.text
            found.append(ObservedCitation(Path(source.source).name, citation.cited_text, valid))
    return tuple(found)


def score_answer(case: EvaluationCase, answer: Answer) -> CaseResult:
    """Compare observed output to independently authored sentence/source expectations."""
    cited = _citations(answer)
    expected_sentences = tuple(sorted(_normal(e.sentence) for e in case.expected))
    expected_pairs = {(e.source, e.sentence) for e in case.expected}
    observed_pairs = {(c.source, c.quote) for c in cited}
    expected_sources = {e.source for e in case.expected}
    retrieved = tuple(Path(source.source).name for source in answer.sources)
    abstained = _normal(answer.text) in {_normal(NOT_FOUND), _normal(NO_RESULTS)} and not cited
    return CaseResult(
        id=case.id,
        question=case.question,
        answerable=case.answerable,
        answer=answer.text,
        retrieved_sources=retrieved,
        citations=cited,
        answer_exact_match=(_answer_sentences(answer.text) == expected_sentences)
        if case.answerable
        else None,
        expected_sources_found=len(expected_sources.intersection(retrieved)),
        expected_sources_total=len(expected_sources),
        citation_support_match=observed_pairs == expected_pairs,
        abstention_correct=abstained if not case.answerable else None,
        model=answer.model,
        input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens,
        checker_verdict=answer.check.verdict if answer.check is not None else None,
    )


def read_limited(path: Path, name: str) -> bytes:
    """Read a file of at most MAX_INPUT_BYTES.

    The read itself is bounded: a pipe or a device has no size for stat() to report,
    so checking the size first wouldn't stop one.
    """
    with path.open("rb") as handle:
        data = handle.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError(f"{name} exceeds the size limit.")
    return data


def _corpus_files(path: Path) -> list[Path]:
    files = sorted(path.rglob("*.md"))
    if not files or len(files) > MAX_CORPUS_FILES:
        raise ValueError("Corpus must contain between 1 and 100 Markdown files.")
    if len({file.name for file in files}) != len(files):
        raise ValueError("Corpus Markdown basenames must be unique.")
    if not all(file.is_file() for file in files):  # a pipe or a device has no size to check
        raise ValueError("Corpus documents must be regular files.")
    if any(file.stat().st_size > MAX_INPUT_BYTES for file in files):
        raise ValueError("A corpus file exceeds the size limit.")
    return files


def _validate_gold(suite: EvaluationSuite, files: list[Path]) -> None:
    documents = {file.name: file.read_text(encoding="utf-8") for file in files}
    for case in suite.cases:
        for expected in case.expected:
            if expected.sentence not in documents.get(expected.source, ""):
                raise ValueError(f"Expected sentence for {case.id} is absent from its source.")


def _run_case(case: EvaluationCase, files: list[Path], backend: EvaluationBackend) -> CaseResult:
    client = QdrantClient(location=":memory:")
    try:
        store = VectorStore(client, "offline_evaluation", HashingEmbedder(dim=384))
        if not case.empty_store:
            for file in files:
                ingest_path(file, store, chunk_size=800, overlap=120)
        retrieve = Retriever(
            store, top_k=5, min_score=0.0, reranker=LexicalReranker(), candidates=20
        )
        answer = backend.answer(case.question, retrieve)
        return score_answer(case, answer)
    except (anthropic.APIError, httpx2.RequestError) as error:
        result = score_answer(case, Answer(case.question, [], []))
        return replace(result, error=type(error).__name__, input_tokens=None, output_tokens=None)
    finally:
        client.close()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(
    cases_path: Path | None = None,
    corpus_path: Path | None = None,
    backend: Backend = "extractive",
    *,
    allow_network: bool = False,
    before_run: Callable[[Experiment], None] | None = None,
) -> EvaluationReport:
    """Evaluate local fixtures; only explicit provider mode reads credentials/settings.

    before_run sees the experiment before the first case runs, and can refuse it by
    raising: a run whose result couldn't be used then never starts, or costs anything.
    """
    package = Path(__file__).resolve().parent
    fixtures = package / "evaluation_data" / "v1"
    manifest = cases_path if cases_path is not None else fixtures / "cases.json"
    corpus = corpus_path if corpus_path is not None else fixtures / "corpus"
    manifest_bytes = read_limited(manifest, "Evaluation manifest")  # parsed and hashed once
    suite = EvaluationSuite.model_validate_json(manifest_bytes)
    files = _corpus_files(corpus)
    _validate_gold(suite, files)
    if backend != "extractive" and len(suite.cases) > MAX_PROVIDER_CASES:
        raise ValueError("Provider evaluation is limited to 12 cases per invocation.")
    runner = create_backend(backend, allow_network)
    try:
        experiment = Experiment(
            suite.version,
            hashlib.sha256(manifest_bytes).hexdigest(),
            {file.name: _sha256(file) for file in files},
            backend,
            runner.configuration(),
            tuple(case.id for case in suite.cases),
        )
        if before_run is not None:
            before_run(experiment)
        results = tuple(_run_case(case, files, runner) for case in suite.cases)
    finally:
        runner.close()
    implementation = {
        str(file.relative_to(package)).replace("\\", "/"): _sha256(file)
        for file in sorted(package.rglob("*.py"))
    }
    environment = {
        "python": platform.python_version(),
        "qdrant-client": version("qdrant-client"),
        "pydantic": version("pydantic"),
    }
    return EvaluationReport(
        experiment.suite_version,
        experiment.cases_sha256,
        experiment.corpus_sha256,
        implementation,
        environment,
        results,
        backend,
        experiment.config,
    )


if __name__ == "__main__":  # the entry point this module had until `rag evaluate` replaced it
    raise SystemExit("python -m rag_assistant.evaluate was removed: use rag evaluate instead.")
