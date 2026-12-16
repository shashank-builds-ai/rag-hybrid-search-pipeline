import json
from pathlib import Path

import pytest

from rag_hybrid.evaluation import EvalQuestion, evaluate, load_questions
from rag_hybrid.store import load_chunks, save_chunks

ROOT = Path(__file__).resolve().parents[1]


def test_index_round_trip_preserves_chunks(tmp_path, sample_chunks):
    path = save_chunks(sample_chunks, tmp_path / "nested" / "index.json")
    assert load_chunks(path) == sample_chunks


def test_index_version_is_checked(tmp_path):
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"version": 99, "chunks": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        load_chunks(path)
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "missing.json")


def test_evaluation_math_on_known_ranking(retriever):
    questions = [
        EvalQuestion("How long are audit logs retained?", ("data-retention.md",)),
        EvalQuestion("audit logs retained", ("travel-expenses.txt",)),
    ]
    report = evaluate(retriever, questions, k=3)
    assert report.results[0].recall_at_k == 1.0
    assert report.results[0].reciprocal_rank == 1.0
    assert 0.0 <= report.mean_recall_at_k <= 1.0
    assert report.questions == 2 and report.k == 3


def test_sample_question_set_loads_and_scores(retriever):
    questions = load_questions(ROOT / "eval" / "questions.json")
    report = evaluate(retriever, questions, k=5)
    # A floor, not the measured number: the README records the actual run,
    # and this only guards against a retrieval regression collapsing it.
    assert report.mean_recall_at_k >= 0.8
    assert report.mrr >= 0.7


def test_evaluation_rejects_unlabelled_questions(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(json.dumps([{"question": "q", "relevant_sources": []}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(path)
