"""Explicitly opted-in provider adapters for the synthetic evaluation only."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rag_assistant.answering import Answer, Source, answer_question
from rag_assistant.answering.extractive import ExtractiveAnswerer
from rag_assistant.config import Settings

if TYPE_CHECKING:
    from anthropic import Anthropic

Backend = Literal["extractive", "claude", "agent"]
PROVIDER_TIMEOUT = 30.0
PROVIDER_MAX_TOKENS = 2048
AGENT_MAX_TURNS = 4
AGENT_TOOL_BUDGET = 2
AGENT_REVISIONS = 1


class EvaluationBackend:
    def __init__(
        self,
        kind: Backend,
        client: Anthropic | None = None,
        model: str | None = None,
        checker_model: str | None = None,
    ) -> None:
        self.kind, self.client = kind, client
        self.model, self.checker_model = model, checker_model

    def answer(self, question: str, retrieve: Callable[[str], list[Source]]) -> Answer:
        def portable_sources(query: str) -> list[Source]:
            return [replace(s, source=Path(s.source).name) for s in retrieve(query)]

        if self.kind == "extractive":
            return answer_question(question, portable_sources, ExtractiveAnswerer(max_sentences=3))
        if self.client is None or self.model is None or self.checker_model is None:
            raise ValueError("Provider evaluation needs an initialized client and models.")
        if self.kind == "claude":
            from rag_assistant.answering.claude import ClaudeAnswerer

            answerer = ClaudeAnswerer(self.client, self.model, "low", PROVIDER_MAX_TOKENS, False)
            return answer_question(question, portable_sources, answerer)
        from rag_assistant.agent import AgentConfig, ClaudeAgent, SelfChecker

        config = AgentConfig(
            model=self.model,
            effort="low",
            max_tokens=PROVIDER_MAX_TOKENS,
            fallbacks=False,
            max_turns=AGENT_MAX_TURNS,
            tool_budget=AGENT_TOOL_BUDGET,
            web=False,
            pypi=False,
            retries=AGENT_REVISIONS,
        )
        checker = SelfChecker(self.client, self.checker_model, max_tokens=1024)
        return ClaudeAgent(self.client, portable_sources, config, checker).answer(question)

    def close(self) -> None:
        if self.client is not None:
            self.client.close()

    def configuration(self) -> dict[str, Any]:
        return {
            "embedder": "hashing-384",
            "reranker": "lexical",
            "answerer": self.kind,
            "top_k": 5,
            "candidates": 20,
            "min_score": 0.0,
            "max_sentences": 3 if self.kind == "extractive" else None,
            "chunk_size": 800,
            "chunk_overlap": 120,
            "store": "fresh in-memory per case",
            "external_model_calls": 0 if self.kind == "extractive" else None,
            "requested_model": self.model,
            "checker_model": self.checker_model,
            "provider_timeout_seconds": PROVIDER_TIMEOUT if self.client is not None else None,
            "provider_max_retries": 0,
            "provider_max_output_tokens": PROVIDER_MAX_TOKENS,
            "agent_max_turns_per_attempt": AGENT_MAX_TURNS,
            "agent_tool_budget_per_tool_per_attempt": AGENT_TOOL_BUDGET,
            "agent_max_revisions": AGENT_REVISIONS,
            "web": False,
            "pypi": False,
            "fallbacks": False,
            "max_provider_model_requests_per_case": 0
            if self.kind == "extractive"
            else (1 if self.kind == "claude" else 10),
            "hard_wall_clock_deadline": False,
        }


def _provider_client(settings: Settings) -> Anthropic:
    from anthropic import Anthropic

    if settings.anthropic_api_key is None or not settings.anthropic_api_key.get_secret_value():
        raise ValueError("Provider evaluation requires an explicit ANTHROPIC_API_KEY.")
    return Anthropic(
        api_key=settings.anthropic_api_key.get_secret_value(),
        base_url="https://api.anthropic.com",
        timeout=PROVIDER_TIMEOUT,
        max_retries=0,
    )


def create_backend(kind: Backend, allow_network: bool) -> EvaluationBackend:
    if kind == "extractive":
        return EvaluationBackend(kind)
    if kind not in ("claude", "agent"):
        raise ValueError("Unknown evaluation backend.")
    if not allow_network:
        raise ValueError("Provider evaluation requires explicit --allow-network.")
    settings = Settings()
    client = _provider_client(settings)
    return EvaluationBackend(kind, client, settings.llm_model, settings.agent_check_model)
