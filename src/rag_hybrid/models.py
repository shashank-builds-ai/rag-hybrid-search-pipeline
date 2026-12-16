"""Core data types shared by ingestion, retrieval, and answering."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """One source document before chunking.

    ``source`` is a stable, human-readable identifier such as a relative
    file path. It is carried through every chunk so citations can always
    point back to where text came from.
    """

    source: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """A searchable piece of a document with its provenance."""

    chunk_id: str
    source: str
    text: str
    heading_path: tuple[str, ...] = ()
    ordinal: int = 0
    start_char: int = 0
    end_char: int = 0

    @property
    def searchable_text(self) -> str:
        """Text used for indexing: headings first, then the body.

        Headings often carry the vocabulary a question uses ("retention",
        "escalation") even when the body uses pronouns, so they are indexed
        alongside the body. Citations, however, are always checked against
        ``text`` alone.
        """
        if self.heading_path:
            return " ".join(self.heading_path) + "\n" + self.text
        return self.text

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "text": self.text,
            "heading_path": list(self.heading_path),
            "ordinal": self.ordinal,
            "start_char": self.start_char,
            "end_char": self.end_char,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Chunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            source=str(data["source"]),
            text=str(data["text"]),
            heading_path=tuple(str(h) for h in data.get("heading_path", [])),  # type: ignore[union-attr]
            ordinal=int(data.get("ordinal", 0)),  # type: ignore[arg-type]
            start_char=int(data.get("start_char", 0)),  # type: ignore[arg-type]
            end_char=int(data.get("end_char", 0)),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk plus the score that ranked it, and the scores behind it."""

    chunk: Chunk
    score: float
    component_scores: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Citation:
    """A claim's evidence: an exact quote from one identified chunk."""

    chunk_id: str
    source: str
    quote: str
    heading_path: tuple[str, ...] = ()


@dataclass(frozen=True)
class Answer:
    """A grounded answer, or an explicit refusal.

    ``refused`` answers carry a ``reason`` and no citations. Non-refused
    answers always carry at least one citation that has already passed
    verification against the retrieved chunks.
    """

    text: str
    citations: tuple[Citation, ...] = ()
    refused: bool = False
    reason: str = ""
