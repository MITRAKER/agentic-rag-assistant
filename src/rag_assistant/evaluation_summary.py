"""A readable summary of an evaluation run, and its comparison with a saved baseline.

`rag evaluate` prints this summary. With --baseline it compares the run with a
report saved earlier (the project's own is evaluation_data/v1/baseline-results.json)
and fails only when the answers got worse:

* a case that passed in the baseline fails now, or
* a measure's rate went down, even inside a case that was failing already.

Failures the baseline already had don't fail the run. That is what lets CI run
the evaluation on every pull request while known weaknesses are still open: it
stops a change that makes things worse, not one that leaves them as they were.

A baseline compares only with a run of the same cases, documents, backend and
settings. Anything else is a different experiment, so the comparison refuses it
instead of reporting a difference the code didn't cause.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from rag_assistant.evaluate import MAX_INPUT_BYTES, CaseResult, EvaluationReport, Metric, metrics

# The measures in the order the summary lists them, with the words it uses.
MEASURES = (
    ("end_to_end", "Cases passed"),
    ("answer_exact_match", "Exact answers"),
    ("retrieval_source_recall", "Expected sources found"),
    ("citation_support_match", "Expected citations"),
    ("citation_validity", "Quotes found in source"),
    ("abstention", "Correct abstentions"),
)
# What has to match for a baseline to describe the same experiment as a run.
SAME_EXPERIMENT = ("suite_version", "cases_sha256", "corpus_sha256", "backend", "config")
LABEL_WIDTH = 24
COLUMN_WIDTH = 9
MAX_SHOWN_CHARS = 90  # of a failed case's question or answer


class SavedMetric(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    numerator: int
    denominator: int


class SavedCase(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    id: str
    passed: bool


class Baseline(BaseModel):
    """The parts of a saved report (`rag evaluate --output`) that a comparison needs."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    suite_version: str
    cases_sha256: str
    corpus_sha256: dict[str, str]
    backend: str
    config: dict[str, Any]
    cases: tuple[SavedCase, ...]
    metrics: dict[str, SavedMetric]


@dataclass(frozen=True)
class Summary:
    lines: tuple[str, ...]
    ok: bool  # no regressions with a baseline; every case passed without one


def load_baseline(path: Path) -> Baseline:
    """Read a report saved with `rag evaluate --output`, to compare a new run with."""
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError("The baseline report exceeds the size limit.")
    try:
        return Baseline.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise ValueError(f"{path.name} is not a report saved by rag evaluate.") from error


def summarize(report: EvaluationReport, baseline: Baseline | None = None) -> Summary:
    """The run's measures and failed cases, and, with a baseline, what got better or worse.

    Raises ValueError when the baseline describes a different experiment.
    """
    now = metrics(report.cases)
    if baseline is not None:
        _check_same_experiment(report, baseline)
    before = _saved_rates(baseline)
    lines = [_headline(report), "", *_table(now, before), ""]
    failed = [case for case in report.cases if not case.passed]
    if failed:
        lines.append("Failed cases:")
        for case in failed:
            lines.extend(_describe_failure(case, baseline))
        lines.append("")
    if report.backend != "extractive":
        lines.append(
            "Claude can answer correctly in other words than the expected sentences, "
            "so review the failed cases by hand."
        )
    if baseline is None:
        verdict = f"{len(failed)} of {len(report.cases)} cases failed." if failed else ""
        lines.append(verdict or "Every case passed.")
        return Summary(tuple(lines), ok=not failed)
    worse, better = _changes(report, baseline, now, before)
    lines.extend(_verdict(worse, better))
    return Summary(tuple(lines), ok=not worse)


def _check_same_experiment(report: EvaluationReport, baseline: Baseline) -> None:
    # A JSON round trip turns the run's values into what a saved report holds.
    current = json.loads(json.dumps(report.to_dict()))
    saved = baseline.model_dump()
    differ = [name for name in SAME_EXPERIMENT if current[name] != saved[name]]
    if not differ and {case.id for case in baseline.cases} != {c.id for c in report.cases}:
        differ.append("case IDs")
    if differ:
        raise ValueError(
            "The baseline comes from a different experiment (its "
            + ", ".join(differ)
            + " differ), so the runs can't be compared. Save a new baseline with --output."
        )


def _saved_rates(baseline: Baseline | None) -> dict[str, Metric]:
    if baseline is None:
        return {}
    saved = baseline.metrics
    return {name: Metric(saved[name].numerator, saved[name].denominator) for name in saved}


def _headline(report: EvaluationReport) -> str:
    config = report.backend_config
    return (
        f"Evaluation {report.suite_version}: {len(report.cases)} cases, "
        f"{report.backend} answers, {config.get('embedder')} embeddings, "
        f"{config.get('reranker')} reranker"
    )


def _fraction(metric: Metric | None) -> str:
    if metric is None or not metric.denominator:
        return "n/a"
    return f"{metric.numerator}/{metric.denominator}"


def _table(now: dict[str, Metric], before: dict[str, Metric]) -> list[str]:
    header = f"  {'Measure':<{LABEL_WIDTH}}{'Now':>{COLUMN_WIDTH}}"
    rows = [header + (f"{'Baseline':>{COLUMN_WIDTH + 2}}" if before else "")]
    for name, label in MEASURES:
        row = f"  {label:<{LABEL_WIDTH}}{_fraction(now[name]):>{COLUMN_WIDTH}}"
        rows.append(row + (f"{_fraction(before.get(name)):>{COLUMN_WIDTH + 2}}" if before else ""))
    return rows


def _describe_failure(case: CaseResult, baseline: Baseline | None) -> tuple[str, str]:
    """The case's question, then what came back, so a reader sees why it failed."""
    known = baseline is not None and any(
        saved.id == case.id and not saved.passed for saved in baseline.cases
    )
    reply = f"error: {case.error}" if case.error else f"answered: {_shorten(case.answer)}"
    note = " (failing in the baseline too)" if known else ""
    return f"  {case.id}{note}: {_shorten(case.question)}", f"      {reply}"


def _shorten(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= MAX_SHOWN_CHARS else flat[: MAX_SHOWN_CHARS - 1] + "…"


def _changes(
    report: EvaluationReport,
    baseline: Baseline,
    now: dict[str, Metric],
    before: dict[str, Metric],
) -> tuple[list[str], list[str]]:
    """What got worse and what got better than the baseline, as phrases for the reader."""
    passed_before = {saved.id: saved.passed for saved in baseline.cases}
    worse = [f"{c.id} fails now" for c in report.cases if passed_before[c.id] and not c.passed]
    better = [f"{c.id} passes now" for c in report.cases if c.passed and not passed_before[c.id]]
    for name, label in MEASURES:
        old, new = before.get(name), now[name]
        if old is None or old.rate is None or new.rate is None or new.rate == old.rate:
            continue
        change = f"{label.lower()}: {_fraction(old)} to {_fraction(new)}"
        (worse if new.rate < old.rate else better).append(change)
    return worse, better


def _verdict(worse: list[str], better: list[str]) -> list[str]:
    lines = []
    if worse:
        lines.append("Worse than the baseline: " + "; ".join(worse) + ".")
    else:
        lines.append("No regressions against the baseline.")
    if better:
        lines.append("Better than the baseline: " + "; ".join(better) + ".")
        lines.append(
            "To keep the gain, save this run as the new baseline (--output) and commit it."
        )
    return lines
