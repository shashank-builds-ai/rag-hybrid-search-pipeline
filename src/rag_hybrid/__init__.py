"""Hybrid-search RAG with verified citations, runnable fully offline."""

from .answering import ExtractiveAnswerer, LLMAnswerer
from .chunking import chunk_document, chunk_documents
from .filters import SearchFilters
from .citations import verify_citations
from .ingestion import load_documents
from .models import Answer, Chunk, Citation, Document, ScoredChunk
from .rerank import MMRReranker, mmr_rerank
from .retrieval import HybridRetriever

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "Chunk",
    "Citation",
    "Document",
    "ExtractiveAnswerer",
    "HybridRetriever",
    "LLMAnswerer",
    "MMRReranker",
    "ScoredChunk",
    "SearchFilters",
    "__version__",
    "chunk_document",
    "chunk_documents",
    "load_documents",
    "mmr_rerank",
    "verify_citations",
]
