"""The hybrid retriever: BM25 + dense, fused by rank, then reranked."""

from __future__ import annotations

from .bm25 import BM25Index
from .dense import DenseIndex, Embedder
from .fusion import reciprocal_rank_fusion
from .models import Chunk, ScoredChunk
from .rerank import LexicalReranker


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        *,
        embedder: Embedder | None = None,
        candidate_pool: int = 20,
        reranker: LexicalReranker | None = None,
    ) -> None:
        if candidate_pool <= 0:
            raise ValueError("candidate_pool must be positive")
        self.chunks = list(chunks)
        self.candidate_pool = candidate_pool
        self.bm25 = BM25Index(self.chunks)
        self.dense = DenseIndex(self.chunks, embedder=embedder)
        self.reranker = reranker or LexicalReranker()

    def search(self, query: str, *, top_k: int = 5) -> list[ScoredChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not query.strip() or not self.chunks:
            return []
        pool = max(self.candidate_pool, top_k)
        fused = reciprocal_rank_fusion(
            {
                "bm25": self.bm25.search(query, top_k=pool),
                "dense": self.dense.search(query, top_k=pool),
            }
        )
        return self.reranker.rerank(query, fused)[:top_k]
