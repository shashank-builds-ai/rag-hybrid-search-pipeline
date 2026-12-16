"""BM25 sparse retrieval, implemented from scratch.

Standard Okapi BM25 with the Robertson/Sparck-Jones IDF, floored through
the ``log(1 + ...)`` form so a term appearing in most chunks still gets a
small positive weight instead of a negative one.
"""

from __future__ import annotations

import math
from collections import Counter

from .models import Chunk, ScoredChunk
from .tokenize import tokenize


class BM25Index:
    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._term_counts: list[Counter[str]] = [
            Counter(tokenize(chunk.searchable_text)) for chunk in self.chunks
        ]
        self._lengths = [sum(counts.values()) for counts in self._term_counts]
        self._average_length = (
            sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        )
        document_frequency: Counter[str] = Counter()
        for counts in self._term_counts:
            document_frequency.update(counts.keys())
        total = len(self.chunks)
        self._idf = {
            term: math.log(1.0 + (total - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }

    def idf(self, term: str) -> float:
        return self._idf.get(term, 0.0)

    def score(self, query_terms: list[str], index: int) -> float:
        counts = self._term_counts[index]
        length = self._lengths[index]
        if not length or not self._average_length:
            return 0.0
        length_norm = 1.0 - self.b + self.b * (length / self._average_length)
        total = 0.0
        for term in query_terms:
            frequency = counts.get(term, 0)
            if frequency:
                total += self._idf.get(term, 0.0) * (
                    frequency * (self.k1 + 1.0)
                ) / (frequency + self.k1 * length_norm)
        return total

    def search(self, query: str, *, top_k: int = 10) -> list[ScoredChunk]:
        """Chunks with a positive BM25 score, best first, ties broken by ID."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        terms = tokenize(query)
        if not terms or not self.chunks:
            return []
        scored = [
            ScoredChunk(chunk=chunk, score=value, component_scores={"bm25": value})
            for chunk, value in (
                (chunk, self.score(terms, i)) for i, chunk in enumerate(self.chunks)
            )
            if value > 0.0
        ]
        scored.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return scored[:top_k]
