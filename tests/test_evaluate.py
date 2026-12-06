import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import anthropic
import pytest
from typer.testing import CliRunner

from rag_assistant.answering import Answer, Citation, Segment, Source
from rag_assistant.answering.extractive import NOT_FOUND
from rag_assistant.cli import app
from rag_assistant.evaluate import (
    EvaluationCase,
    EvaluationSuite,
    Metric,
    evaluate,
    score_answer,
)
from rag_assistant.evaluation_backends import EvaluationBackend, create_backend

SENTENCE = "The Quillwood returns window is 21 calendar days."


def supported_case():
    return EvaluationCase.model_validate(
        {
            "id": "test-return",
            "question": "What is the returns window?",
            "answerable": True,
            "expected": [{"source": "returns.md", "sentence": SENTENCE}],
        }
    )


def supported_answer(text=SENTENCE, quote=SENTENCE, index=0):
    return Answer(
        "What is the returns window?",
        [Segment(text, [Citation(index, quote)])],
        [Source(SENTENCE, "returns.md", "Fictional", 1.0)],
    )


def test_full_pipeline_is_reproducible_offline_and_keeps_real_abstention_failures(monkeypatch):
    def forbid_network(*args, **kwargs):
        raise AssertionError("offline evaluation attempted a network or provider call")

    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    monkeypatch.setattr(anthropic, "Anthropic", forbid_network)
    monkeypatch.setenv("RAG_QDRANT_URL", "https://unavailable.invalid")
    monkeypatch.setenv("RAG_EMBEDDER", "fastembed")
    monkeypatch.setenv("RAG_LLM", "claude")
    first, second = evaluate(), evaluate()
    assert first.to_dict() == second.to_dict()
    data = first.to_dict()
    assert data["config"]["external_model_calls"] == 0
    assert data["metrics"]["answer_exact_match"]["rate"] == 1.0
    assert data["metrics"]["abstention"]["rate"] == 0.5
    assert data["metrics"]["end_to_end"] == {"numerator": 10, "denominator": 12, "rate": 10 / 12}
    failed = {case.id for case in first.cases if not case.passed}
    assert failed == {"u02-near-topic", "u03-missing-attribute"}
    assert not first.passed


@pytest.mark.parametrize(
    ("text", "quote", "index"),
    [
        ("The Quillwood returns window is 30 calendar days.", SENTENCE, 0),
        (SENTENCE, "The Quillwood returns window is 30 calendar days.", 0),
        (SENTENCE, SENTENCE, 10),
        (SENTENCE, SENTENCE, -1),
        (SENTENCE + " International returns are accepted.", SENTENCE, 0),
        (SENTENCE, "", 0),
    ],
)
def test_correct_source_or_citation_cannot_rescue_a_bad_answer(text, quote, index):
    result = score_answer(supported_case(), supported_answer(text, quote, index))
    assert not result.passed


def test_correct_answer_needs_the_expected_source_and_verbatim_quote():
    answer = supported_answer()
    assert score_answer(supported_case(), answer).passed
    answer.sources[0].source = "wrong.md"
    result = score_answer(supported_case(), answer)
    assert result.answer_exact_match
    assert result.citations[0].valid
    assert not result.citation_support_match
    assert not result.passed


def test_whitespace_and_sentence_order_are_ignored_but_extra_sentences_are_not():
    case = EvaluationCase.model_validate(
        {
            "id": "two-facts",
            "question": "What are the rules?",
            "answerable": True,
            "expected": [
                {"source": "returns.md", "sentence": s} for s in ("First rule.", "Next rule.")
            ],
        }
    )
    answer = Answer(
        "q",
        [
            Segment(
                "Next  rule.\n First rule.", [Citation(0, "First rule."), Citation(0, "Next rule.")]
            )
        ],
        [Source("First rule. Next rule.", "returns.md", "Rules", 1.0)],
    )
    assert score_answer(case, answer).passed
    answer.segments.append(Segment("Extra rule."))
    assert not score_answer(case, answer).passed


def test_abstention_needs_the_no_support_response_without_any_citation():
    case = EvaluationCase(id="missing", question="Missing?", answerable=False)
    answer = Answer("Missing?", [Segment(NOT_FOUND)], [])
    assert score_answer(case, answer).passed
    answer.segments[0].citations.append(Citation(0, "irrelevant"))
    assert not score_answer(case, answer).passed
    assert Metric(0, 0).to_dict()["rate"] is None


def tiny_suite(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "returns.md").write_text(SENTENCE, encoding="utf-8")
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {
                "version": "synthetic-v1",
                "cases": [supported_case().model_dump(mode="json")],
            }
        ),
        encoding="utf-8",
    )
    return path, corpus


def test_command_writes_the_full_report_and_returns_quality_exit_codes(tmp_path):
    cases, corpus = tiny_suite(tmp_path)
    output = tmp_path / "results" / "report.json"  # its folder doesn't exist yet
    args = ["evaluate", "--cases", str(cases), "--corpus", str(corpus), "--output", str(output)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text(encoding="utf-8"))["passed"]
    assert "Every case passed." in result.stdout
    result = CliRunner().invoke(app, ["evaluate"])  # the bundled suite has two known failures
    assert result.exit_code == 1
    assert "2 of 12 cases failed." in result.stdout
    assert "u02-near-topic: What is the Quillwood returns restocking fee?" in result.stdout
    result = CliRunner().invoke(app, ["evaluate", "--cases", str(tmp_path / "missing.json")])
    assert result.exit_code == 2
    assert "Could not run evaluation" in result.stderr
    result = CliRunner().invoke(app, ["evaluate", "--backend", "gpt"])
    assert result.exit_code == 2
    assert "Choose extractive, claude, or agent" in result.stderr


def test_the_experiment_is_known_before_the_first_case_runs():
    # What before_run sees is exactly what the finished report describes, so a check
    # made before the run (rag evaluate --baseline) is the same check made after it.
    seen = []
    report = evaluate(before_run=seen.append)
    assert seen == [report.experiment]


def test_the_removed_module_entry_point_fails_with_a_pointer():
    src = Path(__file__).resolve().parents[1] / "src"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]),
    }
    result = subprocess.run(
        [sys.executable, "-m", "rag_assistant.evaluate", "--output", "report.json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=120,
    )
    assert result.returncode == 1
    assert "use rag evaluate instead" in result.stderr


def test_gold_is_validated_independently_before_any_execution(tmp_path):
    cases, corpus = tiny_suite(tmp_path)
    (corpus / "returns.md").write_text("A different policy.", encoding="utf-8")
    with pytest.raises(ValueError, match="absent from its source"):
        evaluate(cases, corpus)


@pytest.mark.parametrize(
    "data",
    [
        {"id": "bad", "question": "q", "answerable": True},
        {
            "id": "bad",
            "question": "q",
            "answerable": True,
            "empty_store": True,
            "expected": [{"source": "returns.md", "sentence": "fact"}],
        },
        {
            "id": "bad",
            "question": "q",
            "answerable": False,
            "expected": [{"source": "returns.md", "sentence": "fact"}],
        },
    ],
)
def test_incoherent_gold_is_rejected(data):
    with pytest.raises(ValueError, match=r"Answerable cases|empty collection"):
        EvaluationCase.model_validate(data)


def test_duplicate_ids_empty_corpus_and_ambiguous_basenames_are_rejected(tmp_path):
    case = supported_case()
    with pytest.raises(ValueError, match="unique"):
        EvaluationSuite(version="synthetic-v1", cases=(case, case))
    cases, corpus = tiny_suite(tmp_path)
    (corpus / "returns.md").unlink()
    with pytest.raises(ValueError, match="between 1 and 100"):
        evaluate(cases, corpus)
    (corpus / "returns.md").write_text(SENTENCE, encoding="utf-8")
    nested = corpus / "nested"
    nested.mkdir()
    (nested / "returns.md").write_text(SENTENCE, encoding="utf-8")
    with pytest.raises(ValueError, match="basenames"):
        evaluate(cases, corpus)


def test_corpus_documents_must_be_regular_files(tmp_path):
    # A pipe or a device reports no size, so the size limit couldn't stop one; a folder
    # named like a document is refused by the same check.
    cases, corpus = tiny_suite(tmp_path)
    (corpus / "folder.md").mkdir()
    with pytest.raises(ValueError, match="regular files"):
        evaluate(cases, corpus)


def test_manifest_and_document_size_limits(tmp_path, monkeypatch):
    import rag_assistant.evaluate as module

    cases, corpus = tiny_suite(tmp_path)
    monkeypatch.setattr(module, "MAX_INPUT_BYTES", 10)
    with pytest.raises(ValueError, match="manifest exceeds"):
        evaluate(cases, corpus)
    monkeypatch.setattr(module, "MAX_INPUT_BYTES", cases.stat().st_size)
    (corpus / "returns.md").write_text("x" * (cases.stat().st_size + 1), encoding="utf-8")
    with pytest.raises(ValueError, match="corpus file exceeds"):
        evaluate(cases, corpus)


@pytest.mark.parametrize("backend", ["claude", "agent"])
def test_provider_modes_require_opt_in_before_reading_settings_or_calling_sdk(backend, monkeypatch):
    def forbidden_settings():
        raise AssertionError("settings were read before consent")

    monkeypatch.setattr("rag_assistant.evaluation_backends.Settings", forbidden_settings)
    with pytest.raises(ValueError, match="allow-network"):
        evaluate(backend=backend)


def test_provider_key_preflight_and_backend_input_validation():
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        create_backend("claude", True)
    with pytest.raises(ValueError, match="Unknown evaluation backend"):
        create_backend("unknown", True)
    with pytest.raises(ValueError, match="initialized client"):
        EvaluationBackend("agent").answer("q", None)


def test_optional_claude_path_uses_real_pipeline_with_scripted_transport(tmp_path, monkeypatch):
    from fakes import ScriptedAPI, search_citation, sse_reply, text

    api = ScriptedAPI(
        sse_reply("msg_eval", [text(SENTENCE, search_citation("returns.md", SENTENCE))])
    )
    monkeypatch.setattr(
        "rag_assistant.evaluation_backends._provider_client", lambda _: api.client()
    )
    cases, corpus = tiny_suite(tmp_path)
    result = evaluate(cases, corpus, "claude", allow_network=True)
    assert result.passed
    assert len(api.requests) == 1
    assert api.requests[0]["max_tokens"] == 2048
    assert "fallbacks" not in api.requests[0]
    assert str(tmp_path) not in json.dumps(api.requests)
    assert result.to_dict()["manual_review_required"]
    assert result.cases[0].input_tokens == 1000


def test_optional_agent_runs_documents_only_and_checks_answer_with_scripted_api(
    tmp_path, monkeypatch
):
    from fakes import ScriptedAPI, search_citation, sse_reply, text, tool_call

    def cite_result(body):
        source = body["messages"][-1]["content"][0]["content"][0]["source"]
        return sse_reply("msg_answer", [text(SENTENCE, search_citation(source, SENTENCE))])

    check = {"verdict": "supported", "unsupported_claims": [], "feedback": ""}
    api = ScriptedAPI(
        sse_reply(
            "msg_search", [tool_call("search_documents", {"query": "returns window"})], "tool_use"
        ),
        cite_result,
        sse_reply("msg_check", [text(json.dumps(check))]),
    )
    monkeypatch.setattr(
        "rag_assistant.evaluation_backends._provider_client", lambda _: api.client()
    )
    cases, corpus = tiny_suite(tmp_path)
    result = evaluate(cases, corpus, "agent", allow_network=True)
    assert result.passed
    assert [tool["name"] for tool in api.requests[0]["tools"]] == ["search_documents"]
    assert "fallbacks" not in api.requests[0]
    assert len(api.requests) == 3
    assert result.cases[0].checker_verdict == "supported"
    assert result.to_dict()["config"]["max_provider_model_requests_per_case"] == 10


def test_provider_error_is_a_retained_failed_case_with_unknown_usage(tmp_path, monkeypatch):
    from fakes import ScriptedAPI, api_error

    api = ScriptedAPI(api_error(503, "api_error", "private response body"))
    monkeypatch.setattr(
        "rag_assistant.evaluation_backends._provider_client", lambda _: api.client()
    )
    cases, corpus = tiny_suite(tmp_path)
    result = evaluate(cases, corpus, "claude", allow_network=True)
    assert not result.passed
    assert result.cases[0].error == "ServiceUnavailableError"
    assert result.cases[0].input_tokens is None
    assert result.cases[0].output_tokens is None
    assert "private response body" not in json.dumps(result.to_dict())


def test_provider_case_limit_is_checked_before_any_client_is_created(tmp_path, monkeypatch):
    cases, corpus = tiny_suite(tmp_path)
    monkeypatch.setattr("rag_assistant.evaluate.MAX_PROVIDER_CASES", 0)
    with pytest.raises(ValueError, match="limited to 12"):
        evaluate(cases, corpus, "claude", allow_network=True)


def test_native_client_factory_pins_timeout_retries_and_endpoint_without_network(monkeypatch):
    from rag_assistant.config import Settings
    from rag_assistant.evaluation_backends import _provider_client

    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(anthropic, "Anthropic", fake_client)
    _provider_client(Settings(anthropic_api_key="evaluation-fixture"))
    assert captured["timeout"] == 30.0
    assert captured["max_retries"] == 0
    assert captured["base_url"] == "https://api.anthropic.com"
