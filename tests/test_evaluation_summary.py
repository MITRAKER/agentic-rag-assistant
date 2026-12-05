import json
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

import rag_assistant
import rag_assistant.evaluate
from rag_assistant import evaluation_summary
from rag_assistant.cli import app
from rag_assistant.evaluate import evaluate
from rag_assistant.evaluation_summary import Baseline, load_baseline, summarize

BASELINE = Path(rag_assistant.__file__).parent / "evaluation_data/v1/baseline-results.json"
KNOWN_FAILURES = {"u02-near-topic", "u03-missing-attribute"}


@pytest.fixture(scope="module")
def report():
    return evaluate()  # the bundled suite, offline: about a second


def saved_data():
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def baseline_from(data):
    return Baseline.model_validate(data)


def mark(data, case_id, passed):
    for case in data["cases"]:
        if case["id"] == case_id:
            case["passed"] = passed
    return data


def test_the_committed_baseline_still_describes_a_fresh_run(report):
    summary = summarize(report, load_baseline(BASELINE))
    assert summary.ok
    assert summary.lines[-1] == "No regressions against the baseline."
    saved = load_baseline(BASELINE)
    assert {case.id: case.passed for case in saved.cases} == {
        case.id: case.passed for case in report.cases
    }
    assert {case.id for case in report.cases if not case.passed} == KNOWN_FAILURES
    assert "  Cases passed                10/12      10/12" in summary.lines
    assert any("(failing in the baseline too)" in line for line in summary.lines)


def test_a_case_that_passed_before_and_fails_now_is_a_regression(report):
    summary = summarize(report, baseline_from(mark(saved_data(), "u02-near-topic", True)))
    assert not summary.ok
    assert "u02-near-topic fails now" in summary.lines[-1]


def test_a_measure_that_drops_is_a_regression_even_when_no_case_changes(report):
    # Inside cases that fail anyway, things can still get worse: that counts too.
    data = saved_data()
    data["metrics"]["abstention"]["numerator"] = 3
    summary = summarize(report, baseline_from(data))
    assert not summary.ok
    assert summary.lines[-1] == "Worse than the baseline: correct abstentions: 3/4 to 2/4."


def test_an_improvement_passes_and_asks_for_a_new_baseline(report):
    data = mark(saved_data(), "a03-invoice-terms", False)
    data["metrics"]["end_to_end"]["numerator"] = 9
    summary = summarize(report, baseline_from(data))
    assert summary.ok
    assert "No regressions against the baseline." in summary.lines
    assert "a03-invoice-terms passes now" in summary.lines[-2]
    assert "cases passed: 9/12 to 10/12" in summary.lines[-2]
    assert "new baseline" in summary.lines[-1]


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda d: d.update(cases_sha256="0" * 64), "cases_sha256"),
        (lambda d: d["corpus_sha256"].update({"returns.md": "0" * 64}), "corpus_sha256"),
        (lambda d: d.update(backend="claude"), "backend"),
        (lambda d: d["config"].update(chunk_size=1000), "config"),
        (lambda d: d.update(suite_version="synthetic-v2"), "suite_version"),
        (lambda d: d["cases"][0].update(id="renamed"), "case IDs"),
    ],
)
def test_a_baseline_from_a_different_experiment_is_refused(report, change, named):
    data = saved_data()
    change(data)
    with pytest.raises(ValueError, match=f"different experiment \\(its {named} differ"):
        summarize(report, baseline_from(data))


def test_a_file_that_is_not_a_saved_report_is_refused(tmp_path, monkeypatch):
    other = tmp_path / "other.json"
    other.write_text('{"passed": true}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"other\.json is not a report saved by rag evaluate"):
        load_baseline(other)
    monkeypatch.setattr(evaluation_summary, "MAX_INPUT_BYTES", 10)
    with pytest.raises(ValueError, match="size limit"):
        load_baseline(other)


def test_without_a_baseline_every_case_must_pass(report):
    summary = summarize(report)
    assert not summary.ok
    assert summary.lines[-1] == "2 of 12 cases failed."
    assert "Baseline" not in summary.lines[2]
    answerable = replace(report, cases=tuple(c for c in report.cases if c.answerable))
    summary = summarize(answerable)
    assert summary.ok
    assert summary.lines[-1] == "Every case passed."
    abstentions = next(line for line in summary.lines if "Correct abstentions" in line)
    assert abstentions.split() == ["Correct", "abstentions", "n/a"]  # no case to measure


def test_a_provider_run_shows_errors_and_asks_for_a_human_review(report):
    broken = replace(report.cases[0], error="APIConnectionError", answer="")
    long = replace(report.cases[9], answer="x" * 500)  # u02-near-topic, which fails
    run = replace(report, backend="claude", cases=(broken, long, *report.cases[10:]))
    lines = summarize(run).lines
    assert "      error: APIConnectionError" in lines
    assert "      answered: " + "x" * 89 + "…" in lines
    assert any(line.startswith("Claude can answer correctly in other words") for line in lines)


def test_the_command_compares_with_a_baseline(tmp_path):
    result = CliRunner().invoke(app, ["evaluate", "--baseline", str(BASELINE)])
    assert result.exit_code == 0, result.output
    assert result.stdout.rstrip().endswith("No regressions against the baseline.")
    regressed = tmp_path / "regressed.json"
    regressed.write_text(json.dumps(mark(saved_data(), "u02-near-topic", True)), encoding="utf-8")
    result = CliRunner().invoke(app, ["evaluate", "--baseline", str(regressed)])
    assert result.exit_code == 1
    assert "Worse than the baseline: u02-near-topic fails now." in result.stdout


def test_a_refused_baseline_still_keeps_the_report(tmp_path):
    # A paid run must not be lost because the baseline turned out to be the wrong one.
    other = tmp_path / "other.json"
    other.write_text(json.dumps(saved_data() | {"cases_sha256": "0" * 64}), encoding="utf-8")
    output = tmp_path / "report.json"
    args = ["evaluate", "--baseline", str(other), "--output", str(output)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "different experiment" in result.stderr
    assert json.loads(output.read_text(encoding="utf-8"))["suite_version"] == "synthetic-v1"


def test_a_broken_baseline_stops_the_command_before_the_run(tmp_path, monkeypatch):
    def no_run(*args, **kwargs):
        raise AssertionError("the evaluation ran although its baseline is unreadable")

    monkeypatch.setattr(rag_assistant.evaluate, "evaluate", no_run)
    broken = tmp_path / "broken.json"
    broken.write_text("not json", encoding="utf-8")
    result = CliRunner().invoke(app, ["evaluate", "--baseline", str(broken)])
    assert result.exit_code == 2
    assert "broken.json is not a report saved by rag evaluate" in result.stderr
