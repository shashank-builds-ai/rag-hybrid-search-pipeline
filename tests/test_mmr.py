from __future__ import annotations

import pytest

from rag_hybrid import HybridRetriever, MMRReranker, mmr_rerank
from rag_hybrid.models import Chunk, ScoredChunk

RETENTION = "Customers cancel after the trial ends. Retention offers extend the trial."
BILLING = "Invoices are issued monthly. Refunds return to the original payment method."


def scored(chunk_id: str, text: str, score: float) -> ScoredChunk:
    return ScoredChunk(
        chunk=Chunk(chunk_id=chunk_id, source="doc.md", text=text),
        score=score,
        component_scores={"fused": score},
    )


@pytest.fixture
def candidates():
    # a2 is a near-duplicate of a1; b is relevant but about something else.
    return [
        scored("a1", RETENTION, 1.0),
        scored("a2", RETENTION, 0.95),
        scored("b1", BILLING, 0.80),
    ]


def ids(results):
    return [r.chunk.chunk_id for r in results]


def test_lambda_one_is_pure_relevance(candidates):
    assert ids(mmr_rerank(candidates, lambda_=1.0)) == ["a1", "a2", "b1"]


def test_mmr_promotes_diverse_candidate_over_duplicate(candidates):
    results = mmr_rerank(candidates, lambda_=0.5)
    assert ids(results) == ["a1", "b1", "a2"]


def test_lambda_zero_picks_most_relevant_then_most_diverse(candidates):
    results = mmr_rerank(candidates, lambda_=0.0)
    assert ids(results) == ["a1", "b1", "a2"]
    assert results[0].component_scores["mmr_max_similarity"] == 0.0


def test_component_scores_explain_the_tradeoff(candidates):
    results = mmr_rerank(candidates, lambda_=0.5)
    duplicate = results[-1]
    assert duplicate.component_scores["pre_mmr_score"] == 0.95
    assert duplicate.component_scores["mmr_relevance"] == pytest.approx(0.95)
    assert duplicate.component_scores["mmr_max_similarity"] == pytest.approx(1.0, abs=0.01)
    assert duplicate.score == duplicate.component_scores["mmr"]
    assert duplicate.component_scores["fused"] == 0.95  # earlier stages preserved


def test_top_k_and_empty_and_validation(candidates):
    assert ids(mmr_rerank(candidates, lambda_=0.5, top_k=2)) == ["a1", "b1"]
    assert mmr_rerank([], lambda_=0.5) == []
    with pytest.raises(ValueError, match="lambda_"):
        MMRReranker(lambda_=1.5)
    with pytest.raises(ValueError, match="top_k"):
        mmr_rerank(candidates, top_k=0)


def test_ties_break_deterministically_by_chunk_id():
    tied = [scored("z9", BILLING, 0.5), scored("a0", RETENTION, 0.5)]
    assert ids(mmr_rerank(tied, lambda_=1.0)) == ["a0", "z9"]
    assert ids(mmr_rerank(list(reversed(tied)), lambda_=1.0)) == ["a0", "z9"]


def test_injected_embedder_controls_similarity(candidates):
    class ConstantEmbedder:
        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]  # everything identical

    results = mmr_rerank(candidates, lambda_=0.5, embedder=ConstantEmbedder())
    # Uniform similarity penalty: relevance order survives.
    assert ids(results) == ["a1", "a2", "b1"]


def test_hybrid_retriever_mmr_stage_diversifies():
    retention = (
        "Customers cancel after the trial ends. Retention offers extend "
        "the trial period for another month."
    )
    chunks = [
        Chunk(chunk_id="a1", source="a.md", text=retention),
        Chunk(chunk_id="a2", source="a.md", text=retention),
        Chunk(
            chunk_id="b1",
            source="b.md",
            text=(
                "Billing: invoices, refunds, payment methods, receipts, "
                "taxes, and a note that trial retention is handled by support."
            ),
        ),
    ]
    query = "trial retention offers"
    plain = HybridRetriever(chunks).search(query, top_k=3)
    diversified = HybridRetriever(chunks, mmr_lambda=0.3).search(query, top_k=3)
    assert ids(plain)[:2] == ["a1", "a2"]  # duplicates head the plain list
    assert ids(diversified)[1] == "b1"  # MMR pulls the distinct chunk up
    assert "mmr" in diversified[0].component_scores
    with pytest.raises(ValueError, match="lambda_"):
        HybridRetriever(chunks, mmr_lambda=2.0)
