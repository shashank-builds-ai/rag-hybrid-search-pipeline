"""Reciprocal-rank fusion of independently scored rankings.

BM25 scores and cosine similarities live on incomparable scales, so fusion
uses ranks only: each ranking contributes ``weight / (k + rank)``. A chunk
found by both retrievers beats a chunk ranked slightly higher by only one.
"""

from __future__ import annotations

import math

from .models import ScoredChunk


def reciprocal_rank_fusion(
    rankings: dict[str, list[ScoredChunk]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[ScoredChunk]:
    if not math.isfinite(k) or k <= 0:
        raise ValueError("k must be positive")
    weights = weights or {}
    # A negative weight would silently invert a ranking's contribution and a
    # NaN/inf weight poisons every fused score (and the sort), so reject
    # them up front. Zero is allowed: it disables that retriever.
    for name, weight in weights.items():
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(
                f"weight for {name!r} must be non-negative and finite"
            )
    fused: dict[str, ScoredChunk] = {}
    totals: dict[str, float] = {}
    components: dict[str, dict[str, float]] = {}

    for name, ranking in rankings.items():
        weight = weights.get(name, 1.0)
        for rank, item in enumerate(ranking, start=1):
            chunk_id = item.chunk.chunk_id
            totals[chunk_id] = totals.get(chunk_id, 0.0) + weight / (k + rank)
            components.setdefault(chunk_id, {}).update(item.component_scores)
            fused.setdefault(chunk_id, item)

    results = [
        ScoredChunk(
            chunk=item.chunk,
            score=totals[chunk_id],
            component_scores={**components[chunk_id], "rrf": totals[chunk_id]},
        )
        for chunk_id, item in fused.items()
    ]
    results.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
    return results
