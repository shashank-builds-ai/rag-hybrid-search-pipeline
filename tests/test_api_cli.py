from pathlib import Path

from fastapi.testclient import TestClient

from rag_hybrid.api import create_app
from rag_hybrid.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_api_end_to_end(sample_chunks):
    client = TestClient(create_app(sample_chunks))
    assert client.get("/health").json() == {"status": "ok"}
    stats = client.get("/stats").json()
    assert stats["documents"] == 8 and stats["chunks"] == len(sample_chunks)

    search = client.post(
        "/search", json={"query": "audit logs retained", "top_k": 3}
    ).json()
    assert search["results"][0]["source"] == "data-retention.md"
    assert "bm25" in search["results"][0]["component_scores"]

    answer = client.post(
        "/answer", json={"query": "How long are audit logs retained?"}
    ).json()
    assert answer["refused"] is False
    assert "400 days" in answer["answer"]
    assert answer["citations"][0]["source"] == "data-retention.md"


def test_api_refusal_and_empty_index():
    client = TestClient(create_app([]))
    assert client.post("/answer", json={"query": "anything"}).status_code == 409
    added = client.post(
        "/documents",
        json={"documents": [{"source": "a.md", "text": "# A\n\nBackups run every six hours."}]},
    )
    assert added.status_code == 200
    refused = client.post(
        "/answer", json={"query": "What is the parental leave allowance?"}
    ).json()
    assert refused["refused"] is True and refused["citations"] == []


def test_api_reposting_a_source_replaces_it():
    client = TestClient(create_app([]))
    client.post("/documents", json={"documents": [{"source": "a.md", "text": "# A\n\nOld policy text."}]})
    client.post("/documents", json={"documents": [{"source": "a.md", "text": "# A\n\nNew policy text."}]})
    assert client.get("/stats").json() == {"documents": 1, "chunks": 1}
    results = client.post("/search", json={"query": "policy text"}).json()["results"]
    assert "New" in results[0]["text"]


def test_api_validation():
    client = TestClient(create_app([]))
    assert client.post("/search", json={"query": ""}).status_code == 422
    assert client.post("/search", json={"query": "x", "top_k": 0}).status_code == 422


def test_cli_ingest_query_eval(tmp_path, capsys):
    index = tmp_path / "index.json"
    assert main(["ingest", str(ROOT / "sample_corpus"), "--index", str(index)]) == 0
    assert "8 documents" in capsys.readouterr().out

    assert main(["query", "How long are audit logs retained?", "--index", str(index)]) == 0
    out = capsys.readouterr().out
    assert "400 days" in out and "Citations:" in out

    assert main(["query", "What is the parental leave allowance?", "--index", str(index)]) == 0
    assert "Refused:" in capsys.readouterr().out

    assert main(["search", "audit logs", "--index", str(index), "--top-k", "2"]) == 0
    assert "data-retention.md" in capsys.readouterr().out

    assert main([
        "eval", "--corpus", str(ROOT / "sample_corpus"),
        "--questions", str(ROOT / "eval" / "questions.json"), "--k", "5",
    ]) == 0
    out = capsys.readouterr().out
    assert "recall@5:" in out and "MRR:" in out


def test_cli_missing_index_is_a_clean_error(tmp_path, capsys):
    assert main(["query", "x", "--index", str(tmp_path / "missing.json")]) == 2
    assert "error:" in capsys.readouterr().err
