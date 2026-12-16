"""Grounded answering.

The offline default is extractive: it selects the retrieved sentences that
best cover the question and returns them verbatim, each with its citation.
It cannot hallucinate wording, and it refuses when nothing retrieved covers
the question well enough. The optional LLM path generates prose instead,
but its citations go through exactly the same verification gate, and an
answer whose evidence does not check out is refused, not repaired quietly.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

from .citations import all_valid, verify_citations
from .models import Answer, Citation, ScoredChunk
from .tokenize import tokenize

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")

REFUSAL_TEXT = "I could not find support for an answer in the indexed documents."


def split_sentences(text: str) -> list[str]:
    flat = " ".join(text.split())
    return [s.strip() for s in _SENTENCE_RE.findall(flat) if s.strip()]


class ExtractiveAnswerer:
    def __init__(
        self, *, max_sentences: int = 3, min_coverage: float = 0.30
    ) -> None:
        if max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        if not 0.0 < min_coverage <= 1.0:
            raise ValueError("min_coverage must be in (0, 1]")
        self.max_sentences = max_sentences
        self.min_coverage = min_coverage

    def answer(self, question: str, retrieved: list[ScoredChunk]) -> Answer:
        query_terms = set(tokenize(question))
        if not query_terms:
            return Answer(REFUSAL_TEXT, refused=True, reason="question has no content terms")
        if not retrieved:
            return Answer(REFUSAL_TEXT, refused=True, reason="nothing was retrieved")

        # Best sentence per chunk first, so one long chunk cannot crowd out
        # corroborating evidence from other documents.
        candidates: list[tuple[float, int, str, ScoredChunk]] = []
        for rank, item in enumerate(retrieved):
            best: tuple[float, str] | None = None
            for sentence in split_sentences(item.chunk.text):
                coverage = len(query_terms & set(tokenize(sentence))) / len(query_terms)
                if best is None or coverage > best[0]:
                    best = (coverage, sentence)
            if best and best[0] > 0:
                candidates.append((best[0], rank, best[1], item))

        candidates.sort(key=lambda c: (-c[0], c[1]))
        if not candidates or candidates[0][0] < self.min_coverage:
            best_coverage = candidates[0][0] if candidates else 0.0
            return Answer(
                REFUSAL_TEXT,
                refused=True,
                reason=(
                    f"best retrieved sentence covers {best_coverage:.0%} of the "
                    f"question terms, below the {self.min_coverage:.0%} threshold"
                ),
            )

        chosen = [c for c in candidates if c[0] >= self.min_coverage][
            : self.max_sentences
        ]
        citations = tuple(
            Citation(
                chunk_id=item.chunk.chunk_id,
                source=item.chunk.source,
                quote=sentence,
                heading_path=item.chunk.heading_path,
            )
            for _, _, sentence, item in chosen
        )
        checks = verify_citations(citations, [item.chunk for item in retrieved])
        if not all_valid(checks):  # defensive: extractive quotes should always pass
            problems = "; ".join(c.problem for c in checks if not c.valid)
            return Answer(REFUSAL_TEXT, refused=True, reason=f"citation check failed: {problems}")

        text = " ".join(
            f"{sentence} [{i}]"
            for i, (_, _, sentence, _) in enumerate(chosen, start=1)
        )
        return Answer(text=text, citations=citations)


class ChatClient(Protocol):
    def complete(self, system: str, user: str) -> str:
        ...


_SYSTEM_PROMPT = (
    "Answer only from the numbered chunks provided. Reply with JSON only: "
    '{"answer": "...", "citations": [{"chunk_id": "...", "quote": "..."}]}. '
    "Every quote must be copied verbatim from its chunk. If the chunks do "
    'not support an answer, reply {"answer": "", "citations": []}.'
)


class LLMAnswerer:
    """Optional generated answers, held to the same citation gate."""

    def __init__(self, client: ChatClient) -> None:
        self.client = client

    def answer(self, question: str, retrieved: list[ScoredChunk]) -> Answer:
        if not retrieved:
            return Answer(REFUSAL_TEXT, refused=True, reason="nothing was retrieved")
        context = "\n\n".join(
            f"chunk_id: {item.chunk.chunk_id}\nsource: {item.chunk.source}\n{item.chunk.text}"
            for item in retrieved
        )
        raw = self.client.complete(
            _SYSTEM_PROMPT, f"Question: {question}\n\nChunks:\n{context}"
        )
        try:
            payload = json.loads(raw)
            text = str(payload["answer"]).strip()
            raw_citations = payload["citations"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return Answer(
                REFUSAL_TEXT, refused=True, reason="model did not return the required JSON"
            )
        if not text or not raw_citations:
            return Answer(
                REFUSAL_TEXT, refused=True, reason="model reported no supported answer"
            )

        by_id = {item.chunk.chunk_id: item.chunk for item in retrieved}
        citations: list[Citation] = []
        for entry in raw_citations:
            chunk_id = str(entry.get("chunk_id", "")) if isinstance(entry, dict) else ""
            quote = str(entry.get("quote", "")) if isinstance(entry, dict) else ""
            chunk = by_id.get(chunk_id)
            citations.append(
                Citation(
                    chunk_id=chunk_id,
                    # Source comes from the chunk itself, never from the model.
                    source=chunk.source if chunk else "",
                    quote=quote,
                    heading_path=chunk.heading_path if chunk else (),
                )
            )
        checks = verify_citations(citations, [item.chunk for item in retrieved])
        if not all_valid(checks):
            problems = "; ".join(c.problem for c in checks if not c.valid)
            return Answer(
                REFUSAL_TEXT,
                refused=True,
                reason=f"generated answer failed citation verification: {problems}",
            )
        return Answer(text=text, citations=tuple(citations))
