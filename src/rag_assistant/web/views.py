"""The answer as JSON for the browser: what the CLI prints, in a shape a page can draw.

The page builds everything from this with textContent, never innerHTML, so text
from a document, a web page or the model is always shown as text. A planted
`<script>` tag arrives as the characters "<script>", and nothing runs.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from rag_assistant.answering import Answer, CheckResult, Source, Step

# A run of the answer's text: {"text": "...", "cites": [1, 2], "quotes": [{"n": 1, "text": "..."}]}
Piece = dict[str, Any]


def answer_json(answer: Answer) -> dict[str, Any]:
    """Everything the page shows about an answer. Sources are numbered as in Answer.render()."""
    number = {idx: n for n, idx in enumerate(answer.cited_source_indices(), start=1)}
    return {
        "pieces": pieces(answer, number),
        "sources": [
            source_json(answer.sources[idx], n, quotes(answer, idx)) for idx, n in number.items()
        ],
        "uncited": [source_json(s) for i, s in enumerate(answer.sources) if i not in number],
        "steps": [step_json(step) for step in answer.steps],
        "check": check_json(answer.check),
        "notes": notes(answer),
        "model": answer.model,
        "complete": answer.complete,
        "coverage": round(answer.coverage, 3),
        "tokens": {"input": answer.input_tokens, "output": answer.output_tokens},
    }


def pieces(answer: Answer, number: dict[int, int]) -> list[Piece]:
    """The answer's text in order, each piece with the sources it cites and their quotes.

    Like Answer.render(), a citation's marker goes before the whitespace that ends
    its piece ("...claim. [1]\\n\\n"), and the answer as a whole is trimmed. Each
    piece keeps the exact passages behind its own claim, so the page can show them.
    """
    out: list[Piece] = []
    for segment in answer.segments:
        cites = sorted({number[c.source_index] for c in segment.citations})
        cited = dict.fromkeys((number[c.source_index], c.cited_text) for c in segment.citations)
        body = segment.text.rstrip() if cites else segment.text
        quoted = [{"n": n, "text": text} for n, text in cited]
        out.append({"text": body, "cites": cites, "quotes": quoted})
        if len(body) < len(segment.text):
            out.append({"text": segment.text[len(body) :], "cites": [], "quotes": []})
    for piece in out:  # trim the start, up to the first piece that shows something
        piece["text"] = piece["text"].lstrip()
        if piece["text"] or piece["cites"]:
            break
    for piece in reversed(out):  # and the end, back to the last one
        piece["text"] = piece["text"].rstrip()
        if piece["text"] or piece["cites"]:
            break
    return [piece for piece in out if piece["text"] or piece["cites"]]


def quotes(answer: Answer, idx: int) -> list[str]:
    """The passages of source `idx` that the answer quotes, each once, in order."""
    cited = (c.cited_text for s in answer.segments for c in s.citations if c.source_index == idx)
    return list(dict.fromkeys(cited))


def source_json(
    src: Source, n: int | None = None, cited: list[str] | None = None
) -> dict[str, Any]:
    """A source as the page lists it. Only an http(s) address becomes a link."""
    is_document = src.kind == "document"
    return {
        "n": n,
        "kind": src.kind,
        "label": src.label,
        "title": src.title,
        "url": None if is_document or not is_web_link(src.source) else src.source,
        "similarity": round(src.score, 3) if is_document else None,
        "quotes": cited or [],
    }


def is_web_link(address: str) -> bool:
    """True for http and https addresses. A javascript: or data: address is never a link."""
    parts = urlsplit(address)
    return parts.scheme in ("http", "https") and bool(parts.netloc)


def step_json(step: Step) -> dict[str, str]:
    return {"tool": step.tool, "input": step.input, "outcome": step.outcome}


def check_json(check: CheckResult | None) -> dict[str, Any] | None:
    if check is None:
        return None
    return {
        "verdict": check.verdict,
        "passed": check.passed,
        "unsupported_claims": check.unsupported_claims,
        "feedback": check.feedback,
    }


def notes(answer: Answer) -> list[str]:
    """Warnings to show under the answer, like the yellow lines `rag ask` prints."""
    found: list[str] = []
    if answer.stop_reason == "max_tokens":
        found.append("The answer was cut off at the output limit (RAG_LLM_MAX_TOKENS).")
    if answer.stop_reason == "model_context_window_exceeded":
        found.append(
            "The answer was cut off: what the model read filled its context window. "
            "Ask a narrower question, or retrieve fewer chunks (RAG_TOP_K)."
        )
    if answer.stop_reason in ("tool_use", "pause_turn"):
        found.append("The agent used all its replies (RAG_AGENT_MAX_TURNS) before it could answer.")
    if answer.fallback_from:
        found.append(f"{answer.fallback_from} declined, so {answer.model} answered instead.")
    return found
