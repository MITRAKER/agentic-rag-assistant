"""Local, same-origin HTTP entry point for the existing RAG pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Annotated, Literal, cast
from urllib.parse import urlsplit

import anthropic
import httpx2
from pydantic import BaseModel, StringConstraints, ValidationError

from rag_assistant.agent import get_agent
from rag_assistant.answering import Answer, answer_question, get_answerer
from rag_assistant.answering.claude import MissingCredentialsError, client_from_settings
from rag_assistant.answering.extractive import NOT_FOUND
from rag_assistant.answering.pipeline import NO_RESULTS
from rag_assistant.config import Settings
from rag_assistant.ingestion import ingest_path
from rag_assistant.retrieval import Retriever

ASSETS = Path(__file__).with_name("web_assets")
DEMO_CORPUS = Path(__file__).with_name("demo_data")
MAX_BODY_BYTES = 32_768
MAX_LENGTH_HEADER_DIGITS = 10
MAX_QUESTION_CHARS = 4000
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
CONTENT_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)
STATIC_ROUTES = (
    ("/", "index.html", "text/html; charset=utf-8"),
    ("/app.css", "app.css", "text/css; charset=utf-8"),
    ("/app.js", "app.js", "text/javascript; charset=utf-8"),
)


class Query(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
    ]
    mode: Literal["pipeline", "agent"] = "pipeline"


@dataclass(frozen=True)
class Chat:
    settings: Settings
    retrieve: Retriever
    demo_documents: int | None = None

    def status(self) -> dict[str, object]:
        return {
            "model": "extractive" if self.settings.llm == "extractive" else self.settings.llm_model,
            "agent_available": self.settings.llm == "claude",
            "demo": self.demo_documents is not None,
            "documents": self.demo_documents,
            "chunks": self.retrieve.store.count(),
        }

    def ask(self, query: Query) -> Answer:
        if query.mode == "agent":
            if self.settings.llm != "claude":
                raise RequestError(HTTPStatus.BAD_REQUEST, "Agent mode requires Claude.")
            client = client_from_settings(self.settings)
            return get_agent(self.settings, self.retrieve, client).answer(query.question)
        return answer_question(query.question, self.retrieve, get_answerer(self.settings))


def demo_settings() -> Settings:
    """Use a fresh, isolated offline index, even if the shell has provider settings."""
    return Settings.model_construct(
        qdrant_url=None,
        qdrant_path=":memory:",
        collection="quillwood-demo",
        embedder="hashing",
        reranker="lexical",
        llm="extractive",
        agent_web=False,
        agent_pypi=False,
        anthropic_api_key=None,
        chunk_size=800,
        chunk_overlap=120,
        top_k=5,
        min_score=0,
        rerank_candidates=20,
    )


def serve_chat(chat: Chat, host: str, port: int) -> None:
    with ChatServer((host, port), chat) as server:
        server.serve_forever()


def seed_demo(settings: Settings, retrieve: Retriever) -> int:
    return ingest_path(
        DEMO_CORPUS, retrieve.store, settings.chunk_size, settings.chunk_overlap
    ).documents


def answer_payload(answer: Answer) -> dict[str, object]:
    check = answer.check
    return {
        "text": answer.render(),
        "model": answer.model,
        "sources": [
            source_payload(answer, number, index)
            for number, index in enumerate(answer.cited_source_indices(), start=1)
        ],
        "check": {"verdict": check.verdict, "reason": check.feedback} if check else None,
        "refused": answer.refused,
        "evidence_missing": answer.text in (NOT_FOUND, NO_RESULTS),
        "complete": answer.complete,
        "steps": [{"tool": step.tool, "summary": step.outcome} for step in answer.steps],
    }


def source_payload(answer: Answer, number: int, index: int) -> dict[str, object]:
    source = answer.sources[index]
    quotes = (
        item.cited_text
        for segment in answer.segments
        for item in segment.citations
        if item.source_index == index and item.cited_text
    )
    return {
        "number": number,
        "title": source.title,
        "location": source.label,
        "quotes": list(dict.fromkeys(quotes)),
    }


class RequestError(ValueError):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


def local_host(header: str) -> bool:
    try:
        parsed = urlsplit(f"//{header}")
        return (
            parsed.hostname in LOCAL_HOSTS
            and parsed.username is None
            and not (parsed.path or parsed.query or parsed.fragment)
        )
    except ValueError:
        return False


def request_length(header: str | None) -> int:
    if (
        header is None
        or not header.isascii()
        or not header.isdecimal()
        or len(header) > MAX_LENGTH_HEADER_DIGITS
    ):
        raise RequestError(HTTPStatus.BAD_REQUEST, "Send a valid JSON request body.")
    length = int(header)
    if not 0 < length <= MAX_BODY_BYTES:
        raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "The request body is too large.")
    return length


class ChatServer(HTTPServer):
    def __init__(self, address: tuple[str, int], chat: Chat) -> None:
        self.chat = chat
        super().__init__(address, ChatHandler)


class ChatHandler(BaseHTTPRequestHandler):
    @property
    def chat(self) -> Chat:
        return cast("ChatServer", self.server).chat

    def setup(self) -> None:
        self.request.settimeout(15)
        super().setup()

    def do_GET(self) -> None:
        if not self._allow_local_host():
            return
        if self.path == "/api/status":
            self._json(HTTPStatus.OK, self.chat.status())
            return
        for route, file, content_type in STATIC_ROUTES:
            if self.path == route:
                self._respond(HTTPStatus.OK, content_type, (ASSETS / file).read_bytes())
                return
        self._json(HTTPStatus.NOT_FOUND, {"error": "This page does not exist."})

    def do_POST(self) -> None:
        if not self._allow_local_host():
            return
        if self.path != "/api/ask":
            self._json(HTTPStatus.NOT_FOUND, {"error": "This endpoint does not exist."})
            return
        try:
            answer = self.chat.ask(self._query())
        except RequestError as error:
            self._json(error.status, {"error": str(error)})
        except MissingCredentialsError:
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Configure an Anthropic API key."})
        except (anthropic.AnthropicError, httpx2.RequestError):
            self._json(HTTPStatus.BAD_GATEWAY, {"error": "Claude could not answer. Try again."})
        else:
            self._json(HTTPStatus.OK, answer_payload(answer))

    def _allow_local_host(self) -> bool:
        if local_host(self.headers.get("Host", "")):
            return True
        self._json(HTTPStatus.FORBIDDEN, {"error": "Use the local address shown by rag serve."})
        return False

    def _query(self) -> Query:
        length = request_length(self.headers.get("Content-Length"))
        # A small rejected request still needs to be consumed before closing
        # the socket, or the operating system can reset it before the 415 arrives.
        body = self.rfile.read(length)
        if self.headers.get_content_type() != "application/json":
            raise RequestError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send application/json.")
        try:
            return Query.model_validate_json(body)
        except ValidationError as error:
            message = "Enter a question up to 4,000 characters and choose a valid answer mode."
            raise RequestError(HTTPStatus.BAD_REQUEST, message) from error

    def _json(self, status: HTTPStatus, body: dict[str, object]) -> None:
        self._respond(status, "application/json; charset=utf-8", json.dumps(body).encode())

    def _respond(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CONTENT_POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The local tab can close or cancel while a request is in flight.
            return
