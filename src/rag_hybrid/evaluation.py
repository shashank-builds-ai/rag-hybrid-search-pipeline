"""Retrieval evaluation: recall@k and MRR against labelled questions.

Labels name relevant *source documents*, not chunk IDs, so the question
set stays valid when chunking parameters change. Recall@k is the fraction
of a question's relevant sources present among the top-k chunks; MRR uses
the rank of the first chunk from any relevant source.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .retrieval import HybridRetriever


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    relevant_sources: tuple[str, ...]


@dataclass(frozen=True)
class QuestionResult:
    question: str
    relevant_sources: tuple[str, ...]
    retrieved_sources: tuple[str, ...]
    recall_at_k: float
    reciprocal_rank: float


@dataclass(frozen=True)
class EvalReport:
    k: int
    questions: int
    mean_recall_at_k: float
    mrr: float
    results: tuple[QuestionResult, ...]


def load_questions(path: str | Path) -> list[EvalQuestion]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = []
    for item in raw:
        relevant = tuple(item["relevant_sources"])
        if not relevant:
            raise ValueError(f"question has no relevant sources: {item['question']!r}")
        questions.append(EvalQuestion(str(item["question"]), relevant))
    if not questions:
        raise ValueError("evaluation file contains no questions")
    return questions


def evaluate(
    retriever: HybridRetriever, questions: list[EvalQuestion], *, k: int = 5
) -> EvalReport:
    if k <= 0:
        raise ValueError("k must be positive")
    results: list[QuestionResult] = []
    for item in questions:
        retrieved = retriever.search(item.question, top_k=k)
        sources = tuple(result.chunk.source for result in retrieved)
        relevant = set(item.relevant_sources)
        recall = len(relevant & set(sources)) / len(relevant)
        reciprocal = 0.0
        for rank, source in enumerate(sources, start=1):
            if source in relevant:
                reciprocal = 1.0 / rank
                break
        results.append(
            QuestionResult(item.question, item.relevant_sources, sources, recall, reciprocal)
        )
    count = len(results)
    return EvalReport(
        k=k,
        questions=count,
        mean_recall_at_k=sum(r.recall_at_k for r in results) / count if count else 0.0,
        mrr=sum(r.reciprocal_rank for r in results) / count if count else 0.0,
        results=tuple(results),
    )
