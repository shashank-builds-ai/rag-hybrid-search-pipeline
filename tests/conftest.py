from pathlib import Path

import pytest

from rag_hybrid.chunking import chunk_documents
from rag_hybrid.ingestion import load_documents
from rag_hybrid.retrieval import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def sample_chunks():
    return chunk_documents(load_documents(ROOT / "sample_corpus"))


@pytest.fixture(scope="session")
def retriever(sample_chunks):
    return HybridRetriever(sample_chunks)
