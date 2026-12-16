"""A transparent lexical reranker, implemented from scratch.

Fusion knows ranks but not *why* a chunk ranked. This stage re-scores the
small fused candidate pool with signals the retrievers blur together: how
much of the query the chunk actually covers, whether the headings match,
and whether the query appears as an exact phrase. Every weight is visible
and every component score is returned, so a surprising ranking can be
explained instead of guessed at. A cross-encoder would be stronger; it
would also need a model download, which the offline default avoids.
"""

from __future__ import annotations

from .models import ScoredChunk
from .tokenize import normalize_whitespace, tokenize


class LexicalReranker:
    def __init__(
        self,
        *,
        fused_weight: float = 0.55,
        coverage_weight: float = 0.25,
        heading_weight: float = 0.10,
        phrase_weight: float = 0.10,
    ) -> None:
        weights = (fused_weight, coverage_weight, heading_weight, phrase_weight)
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("reranker weights must be non-negative and not all zero")
        total = sum(weights)
        self.fused_weight = fused_weight / total
        self.coverage_weight = coverage_weight / total
        self.heading_weight = heading_weight / total
        self.phrase_weight = phrase_weight / total

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        if not candidates:
            return []
        query_terms = set(tokenize(query))
        phrase = normalize_whitespace(query.lower()).strip(" ?.")
        best_fused = max(item.score for item in candidates) or 1.0

        reranked: list[ScoredChunk] = []
        for item in candidates:
            chunk = item.chunk
            body_terms = set(tokenize(chunk.text))
            heading_terms = set(tokenize(" ".join(chunk.heading_path)))
            coverage = (
                len(query_terms & (body_terms | heading_terms)) / len(query_terms)
                if query_terms
                else 0.0
            )
            heading = (
                len(query_terms & heading_terms) / len(query_terms) if query_terms else 0.0
            )
            exact_phrase = (
                1.0
                if phrase and phrase in normalize_whitespace(chunk.searchable_text.lower())
                else 0.0
            )
            fused = item.score / best_fused
            final = (
                self.fused_weight * fused
                + self.coverage_weight * coverage
                + self.heading_weight * heading
                + self.phrase_weight * exact_phrase
            )
            reranked.append(
                ScoredChunk(
                    chunk=chunk,
                    score=final,
                    component_scores={
                        **item.component_scores,
                        "coverage": coverage,
                        "heading_match": heading,
                        "exact_phrase": exact_phrase,
                        "reranked": final,
                    },
                )
            )
        reranked.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return reranked
