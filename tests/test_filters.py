"""Metadata-filtered search: source globs, heading filter, pool widening."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag_hybrid import HybridRetriever, SearchFilters
from rag_hybrid.api import create_app
from rag_hybrid.cli import main
from rag_hybrid.models import Chunk
from rag_hybrid.store import save_chunks


def chunk(cid, source, text, heading=()):
    return Chunk(chunk_id=cid, source=source, text=text, heading_path=heading)


CORPUS = [
    chunk("sec1", "security-access.md",
          "Production access requires manager approval and audit logging.",
          ("Security and Access", "Production access")),
    chunk("sec2", "security-access.md",
          "Audit logs of production access are reviewed weekly.",
          ("Security and Access", "Audit logs")),
    chunk("ret1", "data-retention.md",
          "Audit logs are retained for 400 days in append-only storage.",
          ("Data Retention", "Audit logs")),
    chunk("trav1", "travel-expenses.txt",
          "Travel receipts must be submitted within 30 days for audit.",
          ()),
]


def sources(results):
    return [r.chunk.source for r in results]


def test_source_glob_restricts_results():
    retriever = HybridRetriever(CORPUS)
    results = retriever.search(
        "audit logs", top_k=5, filters=SearchFilters(sources="security-*.md")
    )
    assert results
    assert set(sources(results)) == {"security-access.md"}


def test_exclude_wins_over_include():
    retriever = HybridRetriever(CORPUS)
    results = retriever.search(
        "audit logs",
        top_k=5,
        filters=SearchFilters(
            sources=("*.md",), exclude_sources=("security-access.md",)
        ),
    )
    assert "security-access.md" not in sources(results)
    assert "data-retention.md" in sources(results)


def test_heading_filter_is_case_insensitive_substring_of_path():
    retriever = HybridRetriever(CORPUS)
    results = retriever.search(
        "audit", top_k=5, filters=SearchFilters(heading_contains="AUDIT LOGS")
    )
    assert {r.chunk.chunk_id for r in results} == {"sec2", "ret1"}
    # Chunks without a heading never match a heading filter.
    assert "trav1" not in {r.chunk.chunk_id for r in results}


def test_filters_compose_with_and():
    retriever = HybridRetriever(CORPUS)
    results = retriever.search(
        "audit logs",
        top_k=5,
        filters=SearchFilters(
            sources="*.md", heading_contains="retention"
        ),
    )
    assert [r.chunk.chunk_id for r in results] == ["ret1"]


def test_filter_matching_nothing_returns_empty_not_unfiltered():
    retriever = HybridRetriever(CORPUS)
    assert retriever.search(
        "audit logs", filters=SearchFilters(sources="nonexistent-*.md")
    ) == []


def test_empty_filter_is_identical_to_no_filter():
    retriever = HybridRetriever(CORPUS)
    plain = retriever.search("audit logs", top_k=3)
    filtered = retriever.search(
        "audit logs", top_k=3, filters=SearchFilters()
    )
    assert [r.chunk.chunk_id for r in filtered] == [
        r.chunk.chunk_id for r in plain
    ]
    assert SearchFilters().is_empty
    assert not SearchFilters(sources="a.md").is_empty


def test_filtered_search_fills_top_k_beyond_candidate_pool():
    # Six strong chunks from noise.md would fill a small candidate pool
    # entirely; the three weaker target.md chunks sit below it. Pool
    # widening must still return a full top_k of target chunks.
    noise = [
        chunk(f"n{i}", "noise.md",
              "audit logs audit logs audit logs retention retention")
        for i in range(6)
    ]
    target = [
        chunk(f"t{i}", "target.md", f"audit note number {i} about retention")
        for i in range(3)
    ]
    retriever = HybridRetriever(noise + target, candidate_pool=2)
    unfiltered = retriever.search("audit logs retention", top_k=3)
    assert set(sources(unfiltered)) == {"noise.md"}  # pool really is noise-only
    results = retriever.search(
        "audit logs retention",
        top_k=3,
        filters=SearchFilters(sources="target.md"),
    )
    assert len(results) == 3
    assert set(sources(results)) == {"target.md"}


def test_filter_composes_with_mmr():
    retriever = HybridRetriever(CORPUS, mmr_lambda=0.5)
    results = retriever.search(
        "audit logs", top_k=2, filters=SearchFilters(sources="*.md")
    )
    assert results
    assert all(r.chunk.source.endswith(".md") for r in results)
    assert "mmr" in results[0].component_scores


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sources": ""},
        {"sources": ("ok.md", "  ")},
        {"exclude_sources": ("",)},
        {"heading_contains": "   "},
        {"heading_contains": 42},
    ],
)
def test_invalid_filters_raise(kwargs):
    with pytest.raises(ValueError):
        SearchFilters(**kwargs)


def test_bare_string_source_is_one_pattern_not_characters():
    filters = SearchFilters(sources="security-access.md")
    assert filters.sources == ("security-access.md",)
    assert filters.matches(CORPUS[0])
    assert not filters.matches(CORPUS[2])
    assert filters.to_dict() == {
        "sources": ["security-access.md"],
        "exclude_sources": [],
        "heading_contains": None,
    }


def test_cli_search_and_query_accept_filters(tmp_path, capsys):
    index = tmp_path / "index.json"
    save_chunks(CORPUS, index)
    assert main([
        "search", "audit logs", "--index", str(index),
        "--source", "data-retention.md",
    ]) == 0
    out = capsys.readouterr().out
    assert "data-retention.md" in out
    assert "security-access.md" not in out

    assert main([
        "query", "How long are audit logs retained?", "--index", str(index),
        "--exclude-source", "data-retention.md",
    ]) == 0
    out = capsys.readouterr().out
    assert "400 days" not in out  # the only chunk stating it is excluded

    # A blank filter value is a clean CLI error (exit 2), not a traceback.
    assert main([
        "search", "audit", "--index", str(index), "--heading", "  ",
    ]) == 2


def test_api_search_and_answer_accept_filters():
    client = TestClient(create_app(CORPUS))
    search = client.post("/search", json={
        "query": "audit logs", "top_k": 5, "sources": ["security-*.md"],
    })
    assert search.status_code == 200
    body = search.json()
    assert body["filters"]["sources"] == ["security-*.md"]
    assert {r["source"] for r in body["results"]} == {"security-access.md"}

    answer = client.post("/answer", json={
        "query": "How long are audit logs retained?",
        "sources": ["data-retention.md"],
    }).json()
    assert answer["refused"] is False
    assert "400 days" in answer["answer"]
    assert answer["citations"][0]["source"] == "data-retention.md"

    # Blank patterns are rejected, not silently treated as match-all.
    bad = client.post("/search", json={"query": "audit", "sources": [""]})
    assert bad.status_code == 422
