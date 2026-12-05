import json
import os
import shutil
import subprocess
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag_assistant import evaluation_summary
from rag_assistant.cli import app
from rag_assistant.evaluate import evaluate
from rag_assistant.evaluation_backends import EvaluationBackend
from rag_assistant.evaluation_summary import Baseline, load_baseline, summarize

BASELINE = Path(evaluation_summary.__file__).parent / "evaluation_data/v1/baseline-results.json"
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


def with_a_bad_quote(report):
    """The run with one quote of u03, a case that fails anyway, not found in its source."""
    cases = list(report.cases)
    index = next(i for i, case in enumerate(cases) if case.id == "u03-missing-attribute")
    first, *rest = cases[index].citations
    cases[index] = replace(cases[index], citations=(replace(first, valid=False), *rest))
    return replace(report, cases=tuple(cases))


def no_case(*args, **kwargs):
    raise AssertionError("a case ran, although the command should have stopped before it")


def feed(pipe, size):
    """Write `size` bytes into a named pipe, as another program would."""
    try:
        with pipe.open("wb") as end:
            end.write(b" " * size)
    except BrokenPipeError:
        pass  # the reader stopped at its limit, as it should


def link_or_skip(link, target):
    try:
        link.symlink_to(target)
    except OSError:  # Windows allows symbolic links only with a privilege
        pytest.skip("can't create a symbolic link here")
    return link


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
    # Only the case that was failing before is marked as a known failure.
    assert "  u02-near-topic: What is the Quillwood returns restocking fee?" in summary.lines
    assert any(
        line.startswith("  u03-missing-attribute (failing in the baseline too):")
        for line in summary.lines
    )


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
    assert summary.lines[-1] == (
        "To keep the gain, save this run as the new baseline "
        "(rag evaluate --output, without --baseline) and commit it."
    )
    row = next(line for line in summary.lines if line.startswith("  Cases passed"))
    assert row.split() == ["Cases", "passed", "10/12", "9/12"]  # now, then the baseline


def test_a_run_both_better_and_worse_fails_and_is_not_offered_as_a_baseline(report):
    data = mark(mark(saved_data(), "u02-near-topic", True), "a03-invoice-terms", False)
    summary = summarize(report, baseline_from(data))
    assert not summary.ok
    assert summary.lines[-3:] == (
        "Worse than the baseline: u02-near-topic fails now.",
        "Better than the baseline: a03-invoice-terms passes now.",
        "Fix what got worse before you save a new baseline.",
    )


@pytest.mark.parametrize(
    ("bad_quote", "saved", "verdict"),
    [
        # More quotes, all found: the rate is the same and so is the number of failures.
        (False, (12, 12), "No regressions against the baseline."),
        # One case abstains now, so there are fewer quotes; the one bad quote is still one.
        (True, (14, 15), "No regressions against the baseline."),
        (True, (14, 14), "Worse than the baseline: quotes found in source: 14/14 to 13/14."),
        (True, (13, 16), "Better than the baseline: quotes found in source: 13/16 to 13/14."),
    ],
)
def test_a_measure_is_compared_by_its_failures_not_its_rate(report, bad_quote, saved, verdict):
    run = with_a_bad_quote(report) if bad_quote else report  # 13/14 or 14/14 quotes found
    data = saved_data()
    data["metrics"]["citation_validity"] = {"numerator": saved[0], "denominator": saved[1]}
    summary = summarize(run, baseline_from(data))
    assert verdict in summary.lines
    assert summary.ok == (not verdict.startswith("Worse"))
    if verdict.startswith("No regressions"):
        assert summary.lines[-1] == verdict  # nothing reported as better either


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
    monkeypatch.setattr("rag_assistant.evaluate.MAX_INPUT_BYTES", 10)
    with pytest.raises(ValueError, match="size limit"):
        load_baseline(other)


@pytest.mark.parametrize(
    "change",
    [
        # Without a measure, the comparison would silently skip that half of the guard.
        lambda d: d["metrics"].pop("citation_validity"),
        lambda d: d.update(metrics={}),
        lambda d: d["cases"].append(dict(d["cases"][9], passed=True)),  # u02 listed twice
        lambda d: d.update(cases=[]),
        lambda d: d["metrics"]["abstention"].update(numerator=-1),
        lambda d: d["metrics"]["abstention"].update(numerator=5),  # of 4
        lambda d: d["metrics"]["abstention"].update(numerator=10**400, denominator=10**400),
    ],
    ids=[
        "a measure missing",
        "no measures",
        "a case twice",
        "no cases",
        "negative",
        "more than its total",
        "out of range",
    ],
)
def test_a_baseline_rag_evaluate_could_not_have_saved_is_refused(tmp_path, change):
    data = saved_data()
    change(data)
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=r"edited\.json is not a report saved by rag evaluate"):
        load_baseline(edited)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_the_size_limit_holds_for_a_pipe_whose_size_stat_cannot_tell(tmp_path, monkeypatch):
    # A pipe reports a size of 0, so checking the size first can't stop it: only a
    # bounded read can.
    monkeypatch.setattr("rag_assistant.evaluate.MAX_INPUT_BYTES", 1_000)
    for read, name in [(load_baseline, "The baseline report"), (evaluate, "Evaluation manifest")]:
        pipe = tmp_path / f"{name}.json"
        os.mkfifo(pipe)
        writer = threading.Thread(target=feed, args=(pipe, 10_000), daemon=True)
        writer.start()
        with pytest.raises(ValueError, match=f"{name} exceeds the size limit"):
            read(pipe)
        writer.join(timeout=10)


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


def test_a_baseline_from_another_experiment_is_refused_before_any_case_runs(tmp_path, monkeypatch):
    monkeypatch.setattr("rag_assistant.evaluate._run_case", no_case)
    other = tmp_path / "other.json"
    other.write_text(json.dumps(saved_data() | {"cases_sha256": "0" * 64}), encoding="utf-8")
    output = tmp_path / "new" / "report.json"
    args = ["evaluate", "--baseline", str(other), "--output", str(output)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "different experiment (its cases_sha256 differ)" in result.stderr
    assert not output.parent.exists()  # a refused run leaves nothing behind


def test_a_paid_run_against_the_offline_baseline_never_starts(tmp_path, monkeypatch):
    # No key and no network here: a Claude backend without a client, and no case may run.
    monkeypatch.setattr(
        "rag_assistant.evaluate.create_backend", lambda kind, allow: EvaluationBackend(kind)
    )
    monkeypatch.setattr("rag_assistant.evaluate._run_case", no_case)
    args = ["evaluate", "--backend", "claude", "--allow-network", "--baseline", str(BASELINE)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "different experiment (its backend, config differ)" in result.stderr


def test_an_output_the_report_cannot_be_saved_to_is_refused_before_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr("rag_assistant.evaluate._run_case", no_case)
    saved = tmp_path / "baseline.json"
    saved.write_bytes(BASELINE.read_bytes())
    a_file = tmp_path / "a-file"
    a_file.write_text("", encoding="utf-8")
    hard_link = tmp_path / "hard-link.json"
    os.link(saved, hard_link)
    read_only = tmp_path / "read-only"
    read_only.mkdir()
    access = os.access
    monkeypatch.setattr(os, "access", lambda path, mode: path != read_only and access(path, mode))
    refused = [
        (saved, "would overwrite the baseline"),
        (tmp_path / "missing" / ".." / "baseline.json", "would overwrite the baseline"),
        (hard_link, "would overwrite the baseline"),
        (link_or_skip(tmp_path / "link.json", saved), "would overwrite the baseline"),
        (tmp_path, "must be a file, not a folder"),
        (a_file / "report.json", "Could not run evaluation"),  # its folder is a file
        (read_only / "report.json", "--output can't be written"),
    ]
    for output, reason in refused:
        args = ["evaluate", "--baseline", str(saved), "--output", str(output)]
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 2, output
        assert reason in result.stderr
    assert saved.read_bytes() == BASELINE.read_bytes()


def test_an_output_that_is_a_link_loop_ends_with_the_summary_not_a_crash(tmp_path):
    # Path.resolve() raised RuntimeError on a loop before Python 3.13: exit 1, a traceback.
    loop = link_or_skip(tmp_path / "loop.json", tmp_path / "loop.json")
    args = ["evaluate", "--baseline", str(BASELINE), "--output", str(loop)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert result.stdout.rstrip().endswith("No regressions against the baseline.")
    assert "Could not save the report" in result.stderr


def test_a_report_that_cannot_be_saved_still_shows_the_run(tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    write_text = Path.write_text

    def read_only_disk(path, *args, **kwargs):
        if path == output:
            raise PermissionError("read-only disk")
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", read_only_disk)
    args = ["evaluate", "--baseline", str(BASELINE), "--output", str(output)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert result.stdout.rstrip().endswith("No regressions against the baseline.")
    assert "Could not save the report: read-only disk" in result.stderr


def test_git_keeps_the_hashed_files_byte_for_byte():
    # Their bytes are part of the experiment's identity: a checkout that turned LF into
    # CRLF (Git for Windows with core.autocrlf) would make the baseline look foreign.
    root = Path(__file__).resolve().parents[1]
    git = shutil.which("git")
    if git is None or not (root / ".git").exists():
        pytest.skip("needs a Git checkout")
    hashed = sorted(str(p.relative_to(root)) for p in BASELINE.parent.rglob("*") if p.is_file())
    attributes = subprocess.run(  # noqa: S603  # git, with paths from this repository
        [git, "check-attr", "text", "eol", "--", *hashed],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert len(attributes) == 2 * len(hashed)
    assert all(line.endswith((": text: set", ": eol: lf")) for line in attributes)


def test_a_broken_baseline_stops_the_command_before_the_run(tmp_path, monkeypatch):
    def no_run(*args, **kwargs):
        raise AssertionError("the evaluation ran although its baseline is unreadable")

    monkeypatch.setattr("rag_assistant.evaluate.evaluate", no_run)
    broken = tmp_path / "broken.json"
    broken.write_text("not json", encoding="utf-8")
    result = CliRunner().invoke(app, ["evaluate", "--baseline", str(broken)])
    assert result.exit_code == 2
    assert "broken.json is not a report saved by rag evaluate" in result.stderr
