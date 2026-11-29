"""The web chat: a small FastAPI app in front of the same answerers the CLI uses.

    GET  /           the chat page: static HTML, CSS and JavaScript, with no build step
    GET  /healthz    "the server is up", for Docker's health check
    GET  /api/info   what's loaded: how many chunks, which model, whether the agent can run
    POST /api/ask    {"question": "...", "agent": true} -> a stream of server-sent events

A server on your own machine can be reached by every page you open in your
browser, so it defends itself:

* It answers only to the host names in RAG_WEB_ALLOWED_HOSTS. Otherwise a page
  could point its own domain at 127.0.0.1 (DNS rebinding) and read the answers.
* POST /api/ask accepts only JSON, and only from a page of this same origin.
  Another site can't make your browser ask questions and spend your API credits.
* The page shows every answer, quote and title as text, never as HTML, and the
  Content-Security-Policy allows only this server's own script and styles.
* At most RAG_WEB_MAX_ACTIVE questions run at once. Another one gets HTTP 429.
"""

from __future__ import annotations

import logging
import threading
from functools import partial
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.datastructures import MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rag_assistant import __version__
from rag_assistant.answering.claude import explain_failure
from rag_assistant.config import Settings
from rag_assistant.web.assistant import AGENT_NEEDS_CLAUDE, Assistant
from rag_assistant.web.stream import AnswerStream

logger = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
MAX_QUESTION_CHARS = 2_000
BUSY = "The assistant is busy with other questions. Try again in a moment."
SECURITY_HEADERS = (
    (
        "Content-Security-Policy",
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    ),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("X-Frame-Options", "DENY"),
)


class AskRequest(BaseModel):
    """The body of POST /api/ask. Unknown fields are refused, not ignored."""

    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
    ]
    agent: bool = False


class SecurityHeaders:
    """Adds SECURITY_HEADERS to every response. Plain ASGI, so a stream isn't held back."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS:
                    headers.setdefault(name, value)
            await send(message)

        await self.app(scope, receive, send_with_headers)


def same_origin_json(request: Request) -> None:
    """Refuse a question that another site's page could have sent through your browser.

    A cross-site page can send a form or plain text without asking, but not JSON:
    for that the browser first asks this server, which never says yes. Browsers
    also name the page that sent a request (Origin), and it must be this one.
    """
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(415, "Send the question as JSON (Content-Type: application/json).")
    origin = request.headers.get("origin")
    if origin is not None and urlsplit(origin).netloc != request.headers.get("host"):
        raise HTTPException(403, "Questions must come from this page, not from another site.")


def create_app(assistant: Assistant, settings: Settings) -> FastAPI:
    """The web chat for `assistant`. `rag serve` runs it; tests call it with offline parts."""
    app = FastAPI(
        title="Agentic RAG assistant",
        version=__version__,
        docs_url=None,  # the docs pages load scripts from a CDN, which the CSP forbids
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.add_middleware(SecurityHeaders)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    app.include_router(_api(assistant, settings))
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


def _api(assistant: Assistant, settings: Settings) -> APIRouter:
    router = APIRouter()
    slots = threading.BoundedSemaphore(settings.web_max_active)

    @router.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.get("/api/info")
    def info() -> dict[str, Any]:
        return {
            "chunks": assistant.chunks(),
            "collection": settings.collection,
            "model": assistant.model,
            "agent": assistant.agent is not None,
            "max_question_chars": MAX_QUESTION_CHARS,
        }

    @router.post("/api/ask", dependencies=[Depends(same_origin_json)])
    def ask(body: AskRequest) -> StreamingResponse:
        if body.agent and assistant.agent is None:
            raise HTTPException(400, AGENT_NEEDS_CLAUDE)
        if not slots.acquire(blocking=False):
            raise HTTPException(429, BUSY, headers={"Retry-After": "5"})
        stream = AnswerStream(
            partial(assistant.ask, body.question, body.agent),
            release=slots.release,
            describe=partial(_describe, model=settings.llm_model),
            timeout=settings.web_timeout,
        )
        try:
            stream.start()
        except RuntimeError:  # no thread could be started: give the slot back
            slots.release()
            raise
        return StreamingResponse(
            stream.events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return router


def _describe(error: Exception, model: str) -> str:
    """What went wrong, for the reader. An unexpected error's details stay in the log."""
    return explain_failure(error, model) or (
        f"Something went wrong while answering ({type(error).__name__}). "
        "The server's log has the details."
    )
