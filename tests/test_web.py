"""The web chat, through FastAPI's test client: no server, no browser, no network."""

import json
import logging
import threading
import time
from pathlib import Path

import anthropic
import pytest
from fastapi.testclient import TestClient

from fakes import ScriptedAPI, search_citation, sse_reply, text, tool_call
from rag_assistant.agent import AgentConfig, ClaudeAgent, SelfChecker
from rag_assistant.answering import (
    Answer,
    AnswerStoppedError,
    CheckResult,
    Citation,
    Segment,
    Source,
    Step,
)
from rag_assistant.answering.claude import MissingCredentialsError
from rag_assistant.answering.extractive import ExtractiveAnswerer
from rag_assistant.config import Settings
from rag_assistant.ingestion import ingest_path
from rag_assistant.retrieval import LexicalReranker, Retriever
from rag_assistant.web import Assistant, create_app, open_assistant
from rag_assistant.web import stream as stream_module
from rag_assistant.web.app import MAX_BODY_BYTES, MAX_QUESTION_CHARS
from rag_assistant.web.assistant import AgentUnavailableError
from rag_assistant.web.stream import AnswerStream
from rag_assistant.web.views import answer_json, is_web_link, notes, source_json

SAMPLE = Path(__file__).parent.parent / "data" / "sample"
QUESTION = {"question": "How does Qdrant find similar vectors quickly?"}
OFFLINE = Settings(llm="extractive", embedder="hashing", qdrant_path=":memory:")


def events(body: str) -> list[tuple[str, dict]]:
    """The (name, data) of each server-sent event in `body`; comments are left out."""
    found = []
    for frame in body.split("\n\n"):
        lines = [line for line in frame.split("\n") if line and not line.startswith(":")]
        if lines:
            name = lines[0].removeprefix("event: ")
            found.append((name, json.loads(lines[1].removeprefix("data: "))))
    return found


@pytest.fixture
def assistant(store) -> Assistant:
    ingest_path(SAMPLE, store)
    return Assistant(
        Retriever(store, top_k=3, reranker=LexicalReranker()), ExtractiveAnswerer(), store
    )


def client_for(assistant, settings: Settings = OFFLINE) -> TestClient:
    return TestClient(create_app(assistant, settings), base_url="http://localhost")


# ---- the page --------------------------------------------------------------------------


def test_the_page_and_its_files_are_served_with_security_headers(assistant):
    client = client_for(assistant)
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert '<script src="/static/app.js" defer></script>' in page.text
    csp = page.headers["content-security-policy"]
    assert "default-src 'none'" in csp
    assert "script-src 'self'" in csp  # no inline scripts, no other sites
    assert "frame-ancestors 'none'" in csp
    assert page.headers["x-content-type-options"] == "nosniff"
    assert page.headers["x-frame-options"] == "DENY"
    for path, kind in [("/static/app.js", "javascript"), ("/static/style.css", "text/css")]:
        response = client.get(path)
        assert response.status_code == 200
        assert kind in response.headers["content-type"]
        assert "content-security-policy" in response.headers


class BrokenAssistant:
    """Fails where nothing expects it to, so the server answers with HTTP 500."""

    model = "extractive"
    agent = None

    def chunks(self) -> int:
        raise RuntimeError("the database went away")


def test_every_response_has_the_security_headers_error_pages_too(assistant):
    client = client_for(assistant)
    refused = [
        client.get("/", headers={"host": "attacker.example"}),  # 400 from the host check
        client.get("/no-such-page"),  # 404
        client.post("/api/ask", json={"question": ""}),  # 422
        client.post("/api/ask", content=b"x" * (MAX_BODY_BYTES + 1)),  # 413
        TestClient(
            create_app(BrokenAssistant(), OFFLINE),  # type: ignore[arg-type]
            base_url="http://localhost",
            raise_server_exceptions=False,
        ).get("/api/info"),  # 500
    ]
    assert [r.status_code for r in refused] == [400, 404, 422, 413, 500]
    for response in refused:
        assert "default-src 'none'" in response.headers["content-security-policy"]
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "no-referrer"


def test_the_page_builds_answers_without_innerhtml():
    script = (Path(__file__).parent.parent / "src/rag_assistant/web/static/app.js").read_text(
        encoding="utf-8"
    )
    assert "innerHTML" not in script.replace("never innerHTML", "")
    assert "insertAdjacentHTML" not in script
    assert "eval(" not in script


def test_health_and_info(assistant, store):
    client = client_for(assistant)
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/api/info").json() == {
        "chunks": store.count(),
        "collection": "documents",
        "model": "extractive",
        "agent": False,
        "max_question_chars": MAX_QUESTION_CHARS,
    }


def test_only_the_allowed_host_names_are_answered(assistant):
    """DNS rebinding: a page that points its own domain at this server gets nothing."""
    client = client_for(assistant)
    assert client.get("/api/info", headers={"host": "attacker.example"}).status_code == 400
    assert client.get("/api/info", headers={"host": "127.0.0.1:8000"}).status_code == 200
    lan = Settings(llm="extractive", web_allowed_hosts="assistant.lan")
    shared = client_for(assistant, lan)
    assert shared.get("/healthz", headers={"host": "assistant.lan"}).is_success
    # Docker's health check asks this way, so it must work when the chat is shared.
    assert shared.get("/healthz", headers={"host": "127.0.0.1:8000"}).is_success
    assert shared.get("/healthz", headers={"host": "attacker.example"}).status_code == 400


# ---- asking ----------------------------------------------------------------------------


def test_ask_streams_the_answer_with_numbered_sources_and_quotes(assistant):
    response = client_for(assistant).post("/api/ask", json=QUESTION)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    [(name, answer)] = events(response.text)
    assert name == "answer"
    assert "HNSW" in "".join(piece["text"] for piece in answer["pieces"])
    [source] = answer["sources"]
    assert (source["n"], source["label"], source["kind"]) == (1, "vector-databases.md", "document")
    assert source["url"] is None
    assert any("HNSW" in quote for quote in source["quotes"])
    cited = [piece for piece in answer["pieces"] if piece["cites"]]
    assert all(piece["cites"] == [1] for piece in cited)
    assert all(quote["n"] == 1 for piece in cited for quote in piece["quotes"])
    assert answer["uncited"]
    assert answer["uncited"][0]["n"] is None
    assert (answer["model"], answer["complete"], answer["check"]) == ("extractive", True, None)
    assert (answer["steps"], answer["notes"]) == ([], [])
    assert answer["coverage"] == 1.0


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "   \n "},
        {"question": "x" * (MAX_QUESTION_CHARS + 1)},
        {"question": "fine", "top_k": 50},  # unknown fields are refused, not ignored
        {"agent": True},
    ],
)
def test_bad_questions_are_refused(assistant, body):
    response = client_for(assistant).post("/api/ask", json=body)
    assert response.status_code == 422
    for problem in response.json()["detail"]:
        assert set(problem) == {"loc", "msg"}  # what is wrong, not a copy of what was sent


def test_a_refused_question_is_not_sent_back():
    """FastAPI's own 422 copies the input; that echoed a big question, and failed with 500
    on text it couldn't encode, such as a lone surrogate."""
    client = TestClient(
        create_app(SlowAssistant(), OFFLINE),  # type: ignore[arg-type]
        base_url="http://localhost",
        raise_server_exceptions=False,
    )
    too_long = client.post("/api/ask", json={"question": "Qdrant? " * 1000})
    assert too_long.status_code == 422
    assert "Qdrant?" not in too_long.text
    for body in (b'{"question": "Qdrant \\ud800"}', b'{"question": "Qdrant", "\\ud800": 1}'):
        odd = client.post("/api/ask", content=body, headers={"content-type": "application/json"})
        assert odd.status_code == 422, body


def test_a_question_at_the_limit_is_fine(assistant):
    body = {"question": "Qdrant " * (MAX_QUESTION_CHARS // 7)}
    assert client_for(assistant).post("/api/ask", json=body).status_code == 200


def test_a_body_too_big_is_refused_before_it_is_read(assistant):
    """Any page can send a huge text/plain body: it's refused unread, not read and then 415."""
    client = client_for(assistant)
    huge = client.post(
        "/api/ask", content=b"x" * 20_000_000, headers={"content-type": "text/plain"}
    )
    assert huge.status_code == 413
    chunked = client.post(  # no Content-Length: counted as it arrives
        "/api/ask",
        content=iter([b"x" * MAX_BODY_BYTES, b"x"]),
        headers={"content-type": "application/json"},
    )
    assert chunked.status_code == 413
    biggest_question = {"question": "\u00e9" * MAX_QUESTION_CHARS}  # 6 bytes a character
    assert len(json.dumps(biggest_question)) < MAX_BODY_BYTES
    assert client.post("/api/ask", json=biggest_question).status_code == 200


def test_only_json_from_this_page_is_accepted(assistant):
    """Another site can make your browser send a form or text, but not JSON (CSRF)."""
    client = client_for(assistant)
    as_text = client.post(
        "/api/ask", content=json.dumps(QUESTION), headers={"content-type": "text/plain"}
    )
    assert as_text.status_code == 415
    other_site = client.post("/api/ask", json=QUESTION, headers={"origin": "https://evil.example"})
    assert other_site.status_code == 403
    assert "another site" in other_site.json()["detail"]
    sandboxed = client.post("/api/ask", json=QUESTION, headers={"origin": "null"})
    assert sandboxed.status_code == 403
    for broken in ("http://[", "http://[::1", "http://a]b"):  # urlsplit raises on these
        assert client.post("/api/ask", json=QUESTION, headers={"origin": broken}).status_code == 403
    this_page = client.post("/api/ask", json=QUESTION, headers={"origin": "http://localhost"})
    assert this_page.status_code == 200


def test_the_agent_needs_claude(assistant):
    response = client_for(assistant).post("/api/ask", json={**QUESTION, "agent": True})
    assert response.status_code == 400
    assert "RAG_LLM=claude" in response.json()["detail"]


def test_the_agent_streams_each_step_then_its_checked_answer(assistant):
    def answer_citing_first_result(body):
        [tool_result] = body["messages"][-1]["content"]
        first = tool_result["content"][0]
        quote = first["content"][0]["text"]
        cited = text("Qdrant uses HNSW.", search_citation(first["source"], quote))
        return sse_reply("msg_2", [cited])

    verdict = {"verdict": "supported", "unsupported_claims": [], "feedback": ""}
    api = ScriptedAPI(
        sse_reply("msg_1", [tool_call("search_documents", {"query": "HNSW"})], "tool_use"),
        answer_citing_first_result,
        sse_reply("msg_c", [text(json.dumps(verdict))], model="claude-haiku-5-5"),
    )
    client = api.client()
    checker = SelfChecker(client, "claude-haiku-5-5")
    config = AgentConfig(web=False, pypi=False)
    assistant.agent = ClaudeAgent(client, assistant.search, config, checker)
    assistant.model = "claude-opus-5-5"

    response = client_for(assistant).post("/api/ask", json={**QUESTION, "agent": True})
    found = events(response.text)
    assert [name for name, _ in found] == ["step", "step", "answer"]
    assert found[0][1] == {"tool": "search_documents", "input": "HNSW", "outcome": "3 passage(s)"}
    assert found[1][1]["tool"] == "self_check"
    answer = found[2][1]
    assert answer["pieces"] == [
        {"text": "Qdrant uses HNSW.", "cites": [1], "quotes": [answer["pieces"][0]["quotes"][0]]}
    ]
    assert answer["check"] == {
        "verdict": "supported",
        "passed": True,
        "unsupported_claims": [],
        "feedback": "",
    }
    assert [step["tool"] for step in answer["steps"]] == ["search_documents", "self_check"]
    assert answer["tokens"] == {"input": 2000, "output": 100}  # the agent's two replies
    assert client_for(assistant).get("/api/info").json()["agent"] is True


class SlowAssistant:
    """Answers only when told to, so a test can hold a question open."""

    model = "extractive"
    agent = None

    def __init__(self, error: Exception | None = None) -> None:
        self.go = threading.Event()
        self.error = error

    def chunks(self) -> int:
        return 0

    def ask(self, question, use_agent, on_step, should_stop=None):
        on_step(Step("search_documents", question, "1 passage(s)"))
        self.go.wait(timeout=5)
        if self.error:
            raise self.error
        return Answer(question, [Segment("Done.")], [])


def test_a_busy_server_says_so_and_frees_the_slot_when_done():
    slow = SlowAssistant()
    client = client_for(slow, Settings(llm="extractive", web_max_active=1))
    with client.stream("POST", "/api/ask", json=QUESTION) as first:
        second = client.post("/api/ask", json=QUESTION)
        assert second.status_code == 429
        assert second.headers["retry-after"] == "5"
        assert "busy" in second.json()["detail"]
        slow.go.set()
        assert [name for name, _ in events(first.read().decode())] == ["step", "answer"]
    for _ in range(50):  # the worker frees its slot right after it sends the answer
        if client.post("/api/ask", json=QUESTION).status_code == 200:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the slot was never freed")


def test_a_worker_that_cannot_start_gives_its_slot_back(assistant, monkeypatch):
    def no_threads(self):
        raise RuntimeError("can't start new thread")

    client = client_for(assistant, Settings(llm="extractive", web_max_active=1))
    monkeypatch.setattr(AnswerStream, "start", no_threads)
    with pytest.raises(RuntimeError, match="new thread"):
        client.post("/api/ask", json=QUESTION)
    monkeypatch.undo()
    assert client.post("/api/ask", json=QUESTION).status_code == 200


def test_the_assistant_refuses_an_agent_it_does_not_have(assistant):
    with pytest.raises(AgentUnavailableError, match="RAG_LLM=claude"):
        assistant.ask("What is Qdrant?", use_agent=True, on_step=print)


def test_a_failed_request_to_claude_is_explained(caplog):
    error = anthropic.RateLimitError("slow down", response=_Response(429), body=None)
    slow = SlowAssistant(error)
    slow.go.set()
    with caplog.at_level(logging.ERROR, logger="rag_assistant.web.stream"):
        response = client_for(slow).post("/api/ask", json=QUESTION)
    assert events(response.text)[-1] == (
        "error",
        {"message": "Rate limited by the Anthropic API. Wait a moment and try again."},
    )
    assert "Answering a question failed" in caplog.text


def test_an_unexpected_error_keeps_its_details_in_the_log(caplog):
    slow = SlowAssistant(ValueError("secret internal detail"))
    slow.go.set()
    with caplog.at_level(logging.ERROR, logger="rag_assistant.web.stream"):
        response = client_for(slow).post("/api/ask", json=QUESTION)
    name, data = events(response.text)[-1]
    assert name == "error"
    assert "ValueError" in data["message"]
    assert "secret internal detail" not in data["message"]
    assert "secret internal detail" in caplog.text


class _Response:
    """Just enough of an HTTP response for the SDK's error classes."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.request = object()
        self.headers: dict[str, str] = {}


# ---- the stream ------------------------------------------------------------------------


def stream_of(work, timeout=5.0, keepalive=5.0) -> tuple[AnswerStream, list[bool]]:
    released: list[bool] = []
    stream = AnswerStream(
        work, lambda: released.append(True), lambda e: f"failed: {e}", timeout, keepalive
    )
    stream.start()
    return stream, released


def test_an_idle_stream_sends_comments_then_gives_up_at_the_timeout():
    finish = threading.Event()
    told_to_stop = []

    def slow(on_step, should_stop):
        finish.wait(timeout=5)
        told_to_stop.append(should_stop())
        return Answer("q", [Segment("late")], [])

    stream, released = stream_of(slow, timeout=0.3, keepalive=0.05)
    frames = list(stream.events())
    assert ": still working\n\n" in frames
    [(name, data)] = events("".join(frames))
    assert name == "error"
    assert "RAG_WEB_TIMEOUT" in data["message"]
    assert released == []  # the work is still running, so its slot is still taken
    finish.set()
    stream._thread.join(timeout=5)
    assert released == [True]
    assert told_to_stop == [True]


def patient_work(log: list[int], steps: int = 100):
    """Work that takes `steps` steps, 20 ms each, and stops when it's told to."""

    def work(on_step, should_stop):
        for n in range(steps):
            if should_stop():
                raise AnswerStoppedError
            log.append(n)
            on_step(Step("search_documents", f"query {n}", "1 passage(s)"))
            time.sleep(0.02)
        return Answer("q", [Segment("done")], [])

    return work


def test_work_no_one_waits_for_stops_at_its_next_step(caplog):
    """After the deadline the work stops too, and gives its slot back, instead of running on."""
    taken: list[int] = []
    stream, released = stream_of(patient_work(taken), timeout=0.2, keepalive=0.05)
    with caplog.at_level(logging.INFO, logger="rag_assistant.web.stream"):
        assert "RAG_WEB_TIMEOUT" in events("".join(stream.events()))[-1][1]["message"]
        at_the_deadline = len(taken)
        stream._thread.join(timeout=5)
    assert released == [True]
    assert len(taken) <= at_the_deadline + 1  # at most the step it was taking
    assert "no one was waiting" in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]  # not a failure


def test_work_stops_when_the_browser_leaves(monkeypatch):
    """Closing the tab must stop the work, even when Starlette doesn't close events()."""
    kept = []  # holds each events() generator, as a reference cycle can in a real server
    events_of = AnswerStream.events

    def kept_events(self):
        kept.append(events_of(self))
        return kept[-1]

    monkeypatch.setattr(AnswerStream, "events", kept_events)
    taken: list[int] = []
    asked: list[str] = []

    def ask(question, use_agent, on_step, should_stop):
        asked.append(question)
        if len(asked) > 1:  # the questions that check for a free slot are answered at once
            return Answer(question, [Segment("Done.")], [])
        return patient_work(taken)(on_step, should_stop)

    patient = SlowAssistant()
    patient.ask = ask  # type: ignore[method-assign]
    client = client_for(patient, Settings(llm="extractive", web_max_active=1))
    with client.stream("POST", "/api/ask", json=QUESTION) as response:
        for line in response.iter_lines():
            if line.startswith("event: step"):
                break  # the browser reads one step, then the tab is closed
    for _ in range(100):  # the slot comes back once the work has stopped
        if client.post("/api/ask", json=QUESTION).status_code != 429:
            break
        time.sleep(0.02)
    else:
        pytest.fail("the work went on after the browser left")
    assert len(taken) < 100


def test_system_exit_in_the_work_is_reported_at_once(caplog):
    """Not only Exception: SystemExit from a library must not leave the page waiting."""

    def exits(on_step, should_stop):
        raise SystemExit("a library called sys.exit()")

    started = time.monotonic()
    with caplog.at_level(logging.ERROR, logger="rag_assistant.web.stream"):
        stream, released = stream_of(exits, timeout=5.0, keepalive=0.05)
        found = events("".join(stream.events()))
        stream._thread.join(timeout=5)
    assert time.monotonic() - started < 2
    assert found == [("error", {"message": "failed: a library called sys.exit()"})]
    assert released == [True]
    assert "Answering a question failed" in caplog.text


def test_a_stream_has_a_bound_on_its_events(monkeypatch):
    monkeypatch.setattr(stream_module, "MAX_EVENTS", 3)

    def chatty(on_step, should_stop):
        for n in range(5):
            on_step(Step("search_documents", f"query {n}", "1 passage(s)"))
        return Answer("q", [Segment("done")], [])

    stream, _ = stream_of(chatty)
    found = events("".join(stream.events()))
    assert [name for name, _ in found] == ["step", "step", "step", "error"]
    assert "more events than expected" in found[-1][1]["message"]


# ---- what the page is sent ---------------------------------------------------------------


def test_the_pieces_read_like_the_cli_answer():
    answer = Answer(
        "q",
        [
            Segment("\n\n"),
            Segment("Qdrant uses HNSW.\n\n", [Citation(1, "Qdrant uses HNSW.")]),
            Segment(
                "It is fast. ", [Citation(0, "fast"), Citation(1, "HNSW"), Citation(0, "fast")]
            ),
            Segment("That's all.\n"),
        ],
        [Source("a", "a.md", "A", 0.5), Source("b", "b.md", "B", 0.4), Source("c", "c.md", "C", 0)],
    )
    data = answer_json(answer)
    rebuilt = "".join(
        piece["text"] + (" " + "".join(f"[{n}]" for n in piece["cites"]) if piece["cites"] else "")
        for piece in data["pieces"]
    )
    assert rebuilt == answer.render() == "Qdrant uses HNSW. [1]\n\nIt is fast. [1][2] That's all."
    assert data["pieces"][2]["quotes"] == [{"n": 2, "text": "fast"}, {"n": 1, "text": "HNSW"}]
    assert [(s["n"], s["label"], s["quotes"]) for s in data["sources"]] == [
        (1, "b.md", ["Qdrant uses HNSW.", "HNSW"]),
        (2, "a.md", ["fast"]),
    ]
    assert [s["label"] for s in data["uncited"]] == ["c.md"]


def test_an_answer_of_whitespace_has_no_pieces():
    assert answer_json(Answer("q", [Segment(" \n ")], []))["pieces"] == []


def test_only_web_addresses_become_links():
    web = Source("t", "https://example.com/page", "Example", 0.0, kind="web")
    assert source_json(web, 1)["url"] == "https://example.com/page"
    assert source_json(web)["similarity"] is None
    for address in ("javascript:alert(1)", "data:text/html,<b>x</b>", "file:///etc/passwd", "/a"):
        assert not is_web_link(address)
        assert source_json(Source("t", address, "x", 0.0, kind="web"))["url"] is None
    page = Source("t", "data/sample/a.md", "A", 0.81234, {"page": 2})
    assert source_json(page)["url"] is None
    assert source_json(page)["label"] == "a.md, page 2"
    assert source_json(page)["similarity"] == 0.812


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"stop_reason": "max_tokens"}, "output limit (RAG_LLM_MAX_TOKENS)"),
        ({"stop_reason": "model_context_window_exceeded"}, "filled its context window"),
        ({"stop_reason": "tool_use"}, "RAG_AGENT_MAX_TURNS"),
        ({"stop_reason": "pause_turn"}, "RAG_AGENT_MAX_TURNS"),
        (
            {"fallback_from": "claude-opus-5-5", "model": "other"},
            "claude-opus-5-5 declined, so other",
        ),
    ],
)
def test_notes_explain_unusual_answers(changes, expected):
    answer = Answer("q", [Segment("text")], [], **changes)
    [note] = notes(answer)
    assert expected in note


def test_a_failed_check_is_sent_with_its_claims():
    check = CheckResult("partly_supported", ["It is the fastest."], "Overstated.")
    data = answer_json(Answer("q", [Segment("It is the fastest.")], [], check=check))
    assert data["check"] == {
        "verdict": "partly_supported",
        "passed": False,
        "unsupported_claims": ["It is the fastest."],
        "feedback": "Overstated.",
    }


# ---- building the assistant from settings ----------------------------------------------


def test_open_assistant_answers_offline_without_the_agent(tmp_path):
    settings = Settings(llm="extractive", embedder="hashing", qdrant_path=str(tmp_path / "db"))
    with open_assistant(settings) as assistant:
        assert (assistant.agent, assistant.model, assistant.chunks()) == (None, "extractive", 0)
        answer = assistant.ask("anything", use_agent=False, on_step=lambda step: None)
        assert answer.sources == []  # nothing ingested: the pipeline says so, without a model


def test_open_assistant_with_claude_has_the_agent():
    settings = Settings(
        llm="claude", embedder="hashing", qdrant_path=":memory:", ANTHROPIC_API_KEY="sk-test"
    )
    with open_assistant(settings) as assistant:
        assert assistant.agent is not None
        assert assistant.model == "claude-opus-5-5"


def test_open_assistant_checks_credentials_before_loading_models(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))  # no `ant auth login` profile from the real home

    def no_models(settings):
        raise AssertionError("loaded a model before checking the credentials")

    monkeypatch.setattr("rag_assistant.web.assistant.get_embedder", no_models)
    with pytest.raises(MissingCredentialsError), open_assistant(Settings(llm="claude")):
        pass
