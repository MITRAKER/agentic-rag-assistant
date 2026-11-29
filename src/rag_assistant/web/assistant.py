"""What the web chat answers with: the retriever, the answerer and the agent, built once.

The CLI builds these for each command and throws them away. A server keeps them
for as long as it runs, which brings two rules of its own:

* Several questions can run at once, each on its own thread, but they share one
  retriever. Embedded Qdrant and the local models weren't written to be used by
  several threads at the same time, so searches take turns. A search takes
  milliseconds; the time goes on Claude's replies, and those still overlap.
* Credentials are checked at start-up, as `rag ask` does, so a missing API key
  stops the server with a clear message instead of failing on the first question.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rag_assistant.answering import Answer, Answerer, Source, Step, answer_question, get_answerer
from rag_assistant.embeddings import get_embedder
from rag_assistant.retrieval import make_retriever
from rag_assistant.vectorstore import VectorStore, make_client

if TYPE_CHECKING:
    from rag_assistant.agent import ClaudeAgent
    from rag_assistant.config import Settings

AGENT_NEEDS_CLAUDE = "The agent needs Claude: set RAG_LLM=claude and ANTHROPIC_API_KEY."


class AgentUnavailableError(RuntimeError):
    """Raised when a question asks for the agent, but the assistant answers offline."""


@dataclass
class Assistant:
    """Answers the web chat's questions: with the pipeline, or with the agent when asked."""

    retriever: Callable[[str], list[Source]]
    answerer: Answerer
    store: VectorStore
    model: str = "extractive"  # who writes the answers, shown in the page's header
    agent: ClaudeAgent | None = None  # None when answering offline (RAG_LLM=extractive)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def search(self, query: str) -> list[Source]:
        """The retriever, one search at a time (see the module's docstring)."""
        with self._lock:
            return self.retriever(query)

    def chunks(self) -> int:
        """How many chunks the collection holds."""
        with self._lock:
            return self.store.count()

    def ask(
        self,
        question: str,
        use_agent: bool,
        on_step: Callable[[Step], None],
        should_stop: Callable[[], bool] | None = None,
    ) -> Answer:
        """Answer `question`. The agent tells `on_step` about each step as it takes it.

        The agent also asks `should_stop` before each request to the API, and stops
        (AnswerStoppedError) once it says so. Without the agent, a question is one
        search and at most one request, so it runs to the end.
        """
        if not use_agent:
            return answer_question(question, self.search, self.answerer)
        if self.agent is None:
            raise AgentUnavailableError(AGENT_NEEDS_CLAUDE)
        return self.agent.answer(question, on_step=on_step, should_stop=should_stop)


@contextmanager
def open_assistant(settings: Settings) -> Iterator[Assistant]:
    """Build the assistant the settings describe, and close its database connection after.

    The Claude client comes first, so missing credentials fail before any model loads.
    Raises MissingCredentialsError, EmbeddingModelError or RerankerModelError, which
    `rag serve` reports in one line.
    """
    client = None
    if settings.llm == "claude":
        from rag_assistant.answering.claude import client_from_settings

        client = client_from_settings(settings)
    embedder = get_embedder(settings)
    qdrant = make_client(settings)
    try:
        store = VectorStore(qdrant, settings.collection, embedder)
        assistant = Assistant(
            make_retriever(settings, store),
            get_answerer(settings, client),
            store,
            model=settings.llm_model if client else "extractive",
        )
        if client is not None:
            from rag_assistant.agent import get_agent

            assistant.agent = get_agent(settings, assistant.search, client)
        yield assistant
    finally:
        qdrant.close()  # embedded Qdrant locks its folder until the client closes
