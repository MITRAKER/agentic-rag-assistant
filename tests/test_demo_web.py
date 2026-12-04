import json
from collections.abc import Iterator
from http import HTTPStatus
from http.client import HTTPConnection
from threading import Thread

import pytest
from typer.testing import CliRunner

from rag_assistant.cli import app
from rag_assistant.demo_web import Chat, ChatServer, demo_settings, local_host, seed_demo
from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.retrieval import make_retriever
from rag_assistant.vectorstore import VectorStore, make_client


@pytest.fixture
def browser_client() -> Iterator[HTTPConnection]:
    settings = demo_settings()
    client = make_client(settings)
    store = VectorStore(client, settings.collection, HashingEmbedder())
    retrieve = make_retriever(settings, store)
    try:
        chat = Chat(settings, retrieve, seed_demo(settings, retrieve))
        with ChatServer(("127.0.0.1", 0), chat) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            try:
                yield connection
            finally:
                connection.close()
                server.shutdown()
                thread.join(timeout=3)
    finally:
        client.close()


def test_browser_serves_packaged_assets_and_real_demo_status(
    browser_client: HTTPConnection,
) -> None:
    for path in ("/", "/app.css", "/app.js"):
        browser_client.request("GET", path)
        response = browser_client.getresponse()
        assert response.status == HTTPStatus.OK
        assert response.getheader("X-Content-Type-Options") == "nosniff"
        assert "connect-src 'self'" in (response.getheader("Content-Security-Policy") or "")
        assert response.read()

    browser_client.request("GET", "/api/status")
    response = browser_client.getresponse()
    assert response.status == HTTPStatus.OK
    assert json.loads(response.read()) == {
        "model": "extractive",
        "agent_available": False,
        "demo": True,
        "documents": 2,
        "chunks": 2,
    }


def test_browser_answers_with_exact_source_and_abstains_without_evidence(
    browser_client: HTTPConnection,
) -> None:
    first = ask(browser_client, "What is the Quillwood returns window?")
    assert first["text"] == "The Quillwood returns window is 21 calendar days. [1]"
    assert first["evidence_missing"] is False
    assert first["sources"] == [
        {
            "number": 1,
            "title": "Quillwood returns",
            "location": "returns.md",
            "quotes": ["The Quillwood returns window is 21 calendar days."],
        }
    ]
    second = ask(browser_client, "What is the cancellation notice period?")
    assert second["text"] == "The retrieved passages don't seem to answer this question."
    assert second["sources"] == []
    assert second["evidence_missing"] is True


def ask(connection: HTTPConnection, question: str) -> dict[str, object]:
    connection.request(
        "POST",
        "/api/ask",
        json.dumps({"question": question}),
        {"Content-Type": "application/json"},
    )
    response = connection.getresponse()
    assert response.status == HTTPStatus.OK
    payload: dict[str, object] = json.loads(response.read())
    return payload


@pytest.mark.parametrize(
    ("path", "body", "headers", "expected"),
    [
        ("/unknown", "{}", {}, HTTPStatus.NOT_FOUND),
        ("/api/ask", "untyped", {}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE),
        (
            "/api/ask",
            '{"question": " "}',
            {"Content-Type": "application/json"},
            HTTPStatus.BAD_REQUEST,
        ),
        (
            "/api/ask",
            '{"question": "A question", "mode": "agent"}',
            {"Content-Type": "application/json"},
            HTTPStatus.BAD_REQUEST,
        ),
        (
            "/api/ask",
            "{}",
            {"Content-Type": "application/json", "Content-Length": "40000"},
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        ),
        ("/api/ask", "{}", {"Host": "example.com"}, HTTPStatus.FORBIDDEN),
    ],
)
def test_browser_rejects_invalid_requests(
    browser_client: HTTPConnection,
    path: str,
    body: str,
    headers: dict[str, str],
    expected: HTTPStatus,
) -> None:
    browser_client.request("POST", path, body, headers)
    response = browser_client.getresponse()
    assert response.status == expected
    assert json.loads(response.read())["error"]


def test_local_only_hosts() -> None:
    assert local_host("localhost:8000")
    assert local_host("[::1]:8000")
    assert not local_host("localhost.example.com")
    assert not local_host("user@localhost")
    assert not local_host("[")


def test_demo_command_stays_offline_with_provider_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_QDRANT_URL", "https://example.com")
    monkeypatch.setenv("RAG_LLM", "claude")
    monkeypatch.setenv("RAG_TOP_K", "0")

    def check_chat(chat: Chat, host: str, port: int) -> None:
        assert chat.settings.qdrant_url is None
        assert chat.settings.llm == "extractive"
        assert chat.status()["chunks"] == 2
        assert host == "127.0.0.1"
        assert port == 8143

    monkeypatch.setattr("rag_assistant.demo_web.serve_chat", check_chat)
    result = CliRunner().invoke(app, ["serve", "--demo", "--port", "8143"])
    assert result.exit_code == 0, result.output
    assert "http://127.0.0.1:8143" in result.output
