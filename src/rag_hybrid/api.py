"""FastAPI service over an in-memory hybrid index.

State is deliberately simple: one index per process, rebuilt whenever
documents are posted. ``RAG_INDEX_PATH`` may point at a JSON index written
by ``rag-hybrid ingest`` to preload a corpus at startup.
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .answering import ExtractiveAnswerer
from .chunking import chunk_documents
from .filters import SearchFilters
from .models import Chunk, Document
from .retrieval import HybridRetriever
from .store import load_chunks


class DocumentIn(BaseModel):
    source: str = Field(min_length=1)
    text: str = Field(min_length=1)


class DocumentsIn(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1)


class QueryIn(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    # Optional metadata filters (see rag_hybrid.filters): source globs
    # to include/exclude and a heading-path substring.
    sources: list[str] = Field(default_factory=list)
    exclude_sources: list[str] = Field(default_factory=list)
    heading_contains: str | None = None

    def filters(self) -> SearchFilters:
        try:
            return SearchFilters(
                sources=tuple(self.sources),
                exclude_sources=tuple(self.exclude_sources),
                heading_contains=self.heading_contains,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc


def create_app(chunks: list[Chunk] | None = None) -> FastAPI:
    app = FastAPI(title="RAG Hybrid Search", version="0.1.0")
    state: dict[str, object] = {}

    def rebuild(all_chunks: list[Chunk]) -> None:
        state["chunks"] = all_chunks
        state["retriever"] = HybridRetriever(all_chunks)

    rebuild(list(chunks or []))
    answerer = ExtractiveAnswerer()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    def stats() -> dict[str, int]:
        current: list[Chunk] = state["chunks"]  # type: ignore[assignment]
        return {
            "documents": len({c.source for c in current}),
            "chunks": len(current),
        }

    @app.post("/documents")
    def add_documents(payload: DocumentsIn) -> dict[str, int]:
        """Add documents, replacing any existing chunks from the same source."""
        incoming = chunk_documents(
            [Document(d.source, d.text) for d in payload.documents]
        )
        replaced = {d.source for d in payload.documents}
        current: list[Chunk] = state["chunks"]  # type: ignore[assignment]
        kept = [c for c in current if c.source not in replaced]
        rebuild(kept + incoming)
        return {"ingested_documents": len(payload.documents), "chunks": len(kept + incoming)}

    def retriever_or_409() -> HybridRetriever:
        if not state["chunks"]:
            raise HTTPException(status_code=409, detail="index is empty; POST /documents first")
        return state["retriever"]  # type: ignore[return-value]

    @app.post("/search")
    def search(payload: QueryIn) -> dict[str, object]:
        filters = payload.filters()
        results = retriever_or_409().search(
            payload.query, top_k=payload.top_k, filters=filters
        )
        return {
            "query": payload.query,
            "filters": filters.to_dict(),
            "results": [
                {
                    "chunk_id": r.chunk.chunk_id,
                    "source": r.chunk.source,
                    "heading_path": list(r.chunk.heading_path),
                    "text": r.chunk.text,
                    "score": round(r.score, 6),
                    "component_scores": {
                        k: round(v, 6) for k, v in r.component_scores.items()
                    },
                }
                for r in results
            ],
        }

    @app.post("/answer")
    def answer(payload: QueryIn) -> dict[str, object]:
        retrieved = retriever_or_409().search(
            payload.query, top_k=payload.top_k, filters=payload.filters()
        )
        result = answerer.answer(payload.query, retrieved)
        return {
            "query": payload.query,
            "answer": result.text,
            "refused": result.refused,
            "reason": result.reason,
            "citations": [
                {
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "heading_path": list(c.heading_path),
                    "quote": c.quote,
                }
                for c in result.citations
            ],
        }

    return app


def _startup_chunks() -> list[Chunk]:
    path = os.environ.get("RAG_INDEX_PATH", "").strip()
    return load_chunks(path) if path else []


app = create_app(_startup_chunks())
