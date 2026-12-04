"""Server-sent events: how an answer reaches the browser while it's being worked out.

An agent can take a minute: a few searches, an answer, a check, maybe a revision.
Rather than show a spinner all that time, the page shows each step as it happens.
The question runs on a worker thread, which reports each step through a queue.
The request's own thread reads the queue and sends each item as an event:

    event: step
    data: {"tool": "search_documents", "input": "HNSW index", "outcome": "5 passage(s)"}

    event: answer
    data: {"pieces": [...], "sources": [...], ...}

That is the format the Anthropic API streams its replies in (tests/fakes.py
writes it too): a name, one line of JSON, and a blank line. A line that starts
with ":" is a comment. We send one when nothing has happened for a while, so
proxies and browsers don't give up on a connection that looks idle.

When the page stops waiting (the deadline passed, or the browser went away),
the stream tells the work to stop. The agent asks before each request to the
API, so it ends after the reply it's reading instead of running on for no one.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from rag_assistant.answering import Answer, AnswerStoppedError, Step
from rag_assistant.web.views import answer_json, step_json

logger = logging.getLogger(__name__)

KEEPALIVE_SECONDS = 15.0
# Power of Ten rule 2: even this loop needs a bound. An agent's steps are capped by its
# budgets (a few dozen at most), so this is far above any real stream.
MAX_EVENTS = 1_000

# Runs the question. It tells the first function about each step, and asks the second
# whether to stop (see ClaudeAgent.answer).
Work = Callable[[Callable[[Step], None], Callable[[], bool]], Answer]


def sse(event: str, data: object) -> str:
    """One server-sent event. json.dumps writes no line breaks, so the data is one line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class AnswerStream:
    """Runs one question on a worker thread and turns what it reports into events."""

    def __init__(
        self,
        work: Work,
        release: Callable[[], None],
        describe: Callable[[BaseException], str],
        timeout: float,
        keepalive: float = KEEPALIVE_SECONDS,
    ) -> None:
        self._work = work
        self._release = release  # frees the slot this question holds (see app.py)
        self._describe = describe  # turns an exception into a message for the reader
        self._timeout = timeout
        self._keepalive = keepalive
        # Unbounded, but whoever writes to it is bounded: the agent's budgets cap its steps.
        self._events: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self._stop = threading.Event()  # set once no one reads the events any more
        self._thread = threading.Thread(target=self._run, name="rag-answer", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Ask the work to stop at its next step, because no one will read what it finds."""
        self._stop.set()

    def _run(self) -> None:
        try:
            answer = self._work(lambda step: self._events.put(("step", step)), self._stop.is_set)
        except AnswerStoppedError:  # it stopped because no one is reading: no one to tell
            logger.info("Stopped answering a question that no one was waiting for any more.")
        except (Exception, SystemExit) as error:  # the worker must report back, whatever went wrong
            # SystemExit too: a library that calls sys.exit() raises it, and a thread drops it
            # without a word. (KeyboardInterrupt only ever reaches the main thread.)
            logger.exception("Answering a question failed")
            self._events.put(("error", error))
        else:
            self._events.put(("answer", answer))
        finally:
            # The slot is freed when the work ends, not when the page stops waiting: Python
            # can't stop a thread from outside, so the question counts until it's done.
            self._release()

    def events(self) -> Iterator[str]:
        """The stream for the browser: each step, then the answer or what went wrong.

        However the stream ends, it tells the work to stop. After an answer, that
        changes nothing; after the deadline, it saves what the rest would cost.
        """
        deadline = time.monotonic() + self._timeout
        try:
            for _ in range(MAX_EVENTS):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    yield sse("error", {"message": self._too_slow()})
                    return
                try:
                    kind, payload = self._events.get(timeout=min(remaining, self._keepalive))
                except queue.Empty:
                    yield ": still working\n\n"
                    continue
                if kind == "step":
                    yield sse("step", step_json(payload))
                    continue
                if kind == "answer":
                    yield sse("answer", answer_json(payload))
                else:
                    yield sse("error", {"message": self._describe(payload)})
                return
            yield sse("error", {"message": "The answer sent more events than expected."})
        finally:
            self.stop()

    def _too_slow(self) -> str:
        return (
            f"No answer after {self._timeout:.0f} seconds (RAG_WEB_TIMEOUT), so the page "
            "stopped waiting. Try again, or ask a narrower question."
        )


class EventStreamResponse(StreamingResponse):
    """Sends an AnswerStream's events, and tells it to stop when the response ends.

    events() stops the work when it ends, but only when it gets to end. Starlette
    reads a generator like it on a worker thread, and when the browser goes away, it
    just stops reading: the generator isn't closed, so its `finally` would run only
    when the garbage collector got to it. So the response tells the stream itself,
    as soon as it has sent everything or the browser has gone.
    """

    def __init__(self, stream: AnswerStream) -> None:
        super().__init__(
            stream.events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )
        self.stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.stream.stop()
