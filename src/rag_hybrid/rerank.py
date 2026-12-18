"""A transparent lexical reranker, implemented from scratch.

Fusion knows ranks but not *why* a chunk ranked. This stage re-scores the
small fused candidate pool with signals the retrievers blur together: how
much of the query the chunk actually covers, whether the headings match,
and whether the query appears as an exact phrase. Every weight is visible
and every component score is returned, so a surprising ranking can be
explained instead of guessed at. A cross-encoder would be stronger; it
would also need a model download, which the offline default avoids.

``MMRReranker`` is the optional stage after that: maximal marginal
relevance diversification, for when the top of the list is five
near-duplicates of the same passage and the answer needs breadth.
"""

from __future__ import annotations

from .dense import Embedder, HashingEmbedder, cosine, l2_normalize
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


class MMRReranker:
    """Maximal marginal relevance diversification over scored candidates.

    Greedily builds the result list: at each step pick the candidate
    maximising ::

        lambda_ * relevance - (1 - lambda_) * max_similarity_to_selected

    where relevance is the candidate's incoming score normalised by the
    pool's best score, and similarity is cosine over chunk embeddings
    (the same embedder the dense index uses, by default the offline
    hashing embedder -- so "similar" means lexically similar unless a
    semantic embedder is injected).

    ``lambda_=1`` is pure relevance (the incoming order, re-scored);
    ``lambda_=0`` is pure diversity after the first, most relevant pick;
    0.5-0.7 is the useful middle. Each returned chunk's ``score`` is its
    MMR value at selection time, with ``mmr``, ``mmr_relevance``,
    ``mmr_max_similarity``, and ``pre_mmr_score`` in
    ``component_scores`` so the trade-off stays explainable.
    """

    def __init__(
        self, *, lambda_: float = 0.5, embedder: Embedder | None = None
    ) -> None:
        if not 0.0 <= lambda_ <= 1.0:
            raise ValueError("lambda_ must be in [0, 1]")
        self.lambda_ = lambda_
        self.embedder: Embedder = embedder or HashingEmbedder()

    def rerank(
        self, candidates: list[ScoredChunk], *, top_k: int | None = None
    ) -> list[ScoredChunk]:
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        if not candidates:
            return []
        limit = len(candidates) if top_k is None else min(top_k, len(candidates))
        best = max(item.score for item in candidates)
        relevance = [
            item.score / best if best > 0 else 0.0 for item in candidates
        ]
        vectors = [
            l2_normalize(vector)
            for vector in self.embedder.embed(
                [item.chunk.searchable_text for item in candidates]
            )
        ]
        if len(vectors) != len(candidates):
            raise ValueError("embedder returned the wrong number of vectors")

        selected: list[int] = []
        remaining = set(range(len(candidates)))
        results: list[ScoredChunk] = []
        while remaining and len(results) < limit:
            best_index: int | None = None
            best_key: tuple[float, float] | None = None
            best_mmr = 0.0
            best_similarity = 0.0
            # Chunk-id order + strict comparison makes ties deterministic:
            # MMR, then relevance, then smallest chunk_id.
            for index in sorted(remaining, key=lambda i: candidates[i].chunk.chunk_id):
                max_similarity = max(
                    (cosine(vectors[index], vectors[chosen]) for chosen in selected),
                    default=0.0,
                )
                mmr = (
                    self.lambda_ * relevance[index]
                    - (1.0 - self.lambda_) * max_similarity
                )
                key = (mmr, relevance[index])
                if best_key is None or key > best_key:
                    best_key = key
                    best_index = index
                    best_mmr = mmr
                    best_similarity = max_similarity
            assert best_index is not None
            item = candidates[best_index]
            results.append(
                ScoredChunk(
                    chunk=item.chunk,
                    score=best_mmr,
                    component_scores={
                        **item.component_scores,
                        "pre_mmr_score": item.score,
                        "mmr_relevance": relevance[best_index],
                        "mmr_max_similarity": best_similarity,
                        "mmr": best_mmr,
                    },
                )
            )
            selected.append(best_index)
            remaining.discard(best_index)
        return results


def mmr_rerank(
    candidates: list[ScoredChunk],
    *,
    lambda_: float = 0.5,
    top_k: int | None = None,
    embedder: Embedder | None = None,
) -> list[ScoredChunk]:
    """One-shot MMR diversification; see :class:`MMRReranker`."""
    return MMRReranker(lambda_=lambda_, embedder=embedder).rerank(
        candidates, top_k=top_k
    )
