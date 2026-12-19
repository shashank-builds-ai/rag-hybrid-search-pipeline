import math

import pytest

from rag_hybrid.bm25 import BM25Index
from rag_hybrid.dense import DenseIndex, HashingEmbedder, cosine
from rag_hybrid.fusion import reciprocal_rank_fusion
from rag_hybrid.models import Chunk, ScoredChunk
from rag_hybrid.rerank import LexicalReranker


def chunk(cid, text, heading=()):
    return Chunk(chunk_id=cid, source=f"{cid}.md", text=text, heading_path=heading)


CORPUS = [
    chunk("logs", "Audit logs are retained for 400 days in append-only storage.", ("Audit logs",)),
    chunk("cats", "The office cat sleeps on the warm router every afternoon."),
    chunk("deploy", "Deploying a service restores the previous container image on rollback."),
]


def test_bm25_ranks_exact_term_match_first_and_drops_non_matches():
    results = BM25Index(CORPUS).search("audit logs retained")
    assert results[0].chunk.chunk_id == "logs"
    assert all(r.score > 0 for r in results)
    assert "cats" not in {r.chunk.chunk_id for r in results}


def test_bm25_rare_terms_outweigh_common_terms():
    corpus = [
        chunk("a", "storage storage storage retention"),
        chunk("b", "storage retention audit"),
        chunk("c", "storage storage"),
    ]
    index = BM25Index(corpus)
    assert index.idf("audit") > index.idf("storage")


def test_bm25_empty_query_and_empty_index():
    assert BM25Index(CORPUS).search("the and of") == []
    assert BM25Index([]).search("audit") == []


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder(dimension=128)
    first = embedder.embed_one("audit logs retained")
    assert first == embedder.embed_one("audit logs retained")
    assert len(first) == 128
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0)


def test_dense_similarity_prefers_overlapping_text():
    embedder = HashingEmbedder()
    query = embedder.embed_one("audit logs retained days")
    near = embedder.embed_one("Audit logs are retained for 400 days.")
    far = embedder.embed_one("The office cat sleeps on the router.")
    assert cosine(query, near) > cosine(query, far)


def test_dense_index_floors_collision_noise():
    results = DenseIndex(CORPUS).search("audit logs retained")
    assert results and results[0].chunk.chunk_id == "logs"
    assert all(r.score > 0.05 for r in results)


def test_rrf_rewards_chunks_found_by_both_retrievers():
    a, b, c = CORPUS
    fused = reciprocal_rank_fusion(
        {
            "bm25": [ScoredChunk(a, 9.0, {"bm25": 9.0}), ScoredChunk(b, 8.0, {"bm25": 8.0})],
            "dense": [ScoredChunk(c, 0.9, {"dense": 0.9}), ScoredChunk(b, 0.8, {"dense": 0.8})],
        }
    )
    # b is second in both lists, which beats being first in only one.
    assert fused[0].chunk.chunk_id == "cats"
    assert set(fused[0].component_scores) == {"bm25", "dense", "rrf"}


def test_rrf_rejects_non_positive_k():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({}, k=0)


@pytest.mark.parametrize("bad_k", [math.nan, math.inf])
def test_rrf_rejects_non_finite_k(bad_k):
    with pytest.raises(ValueError, match="k must be positive"):
        reciprocal_rank_fusion({}, k=bad_k)


@pytest.mark.parametrize("bad_weight", [-1.0, math.nan, math.inf])
def test_rrf_rejects_negative_or_non_finite_weights(bad_weight):
    a, b, _ = CORPUS
    rankings = {"bm25": [ScoredChunk(a, 9.0), ScoredChunk(b, 8.0)]}
    with pytest.raises(ValueError, match="weight for 'bm25'"):
        reciprocal_rank_fusion(rankings, weights={"bm25": bad_weight})


def test_rrf_zero_weight_disables_a_retriever():
    a, b, c = CORPUS
    fused = reciprocal_rank_fusion(
        {
            "bm25": [ScoredChunk(a, 9.0), ScoredChunk(b, 8.0)],
            "dense": [ScoredChunk(c, 0.9), ScoredChunk(b, 0.8)],
        },
        weights={"bm25": 0.0},
    )
    # Only the dense ranking contributes, so its order is preserved.
    assert [r.chunk.chunk_id for r in fused] == ["deploy", "cats", "logs"]
    assert fused[-1].score == 0.0


def test_reranker_exposes_components_and_boosts_heading_match():
    plain = chunk("plain", "Logs are kept for a while in storage.")
    headed = chunk("headed", "Logs are kept for a while in storage.", ("Audit logs",))
    candidates = [ScoredChunk(plain, 0.02, {"rrf": 0.02}), ScoredChunk(headed, 0.02, {"rrf": 0.02})]
    reranked = LexicalReranker().rerank("audit logs", candidates)
    assert reranked[0].chunk.chunk_id == "headed"
    assert reranked[0].component_scores["heading_match"] == 1.0
    assert "coverage" in reranked[0].component_scores


def test_hybrid_retriever_on_sample_corpus(retriever):
    results = retriever.search("How long are audit logs retained?", top_k=3)
    assert results[0].chunk.source == "data-retention.md"
    assert "400 days" in results[0].chunk.text


def test_hybrid_retriever_empty_query(retriever):
    assert retriever.search("   ") == []
    with pytest.raises(ValueError):
        retriever.search("audit", top_k=0)
