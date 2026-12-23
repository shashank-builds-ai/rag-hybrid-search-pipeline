"""Metadata filters for retrieval: restrict search to part of the corpus.

Real corpora are not one flat pile of text -- a question about the
security handbook should not be answered from travel expenses, however
well the words match. ``SearchFilters`` restricts candidates by source
(glob patterns, include and exclude) and by heading text, and
:class:`~rag_hybrid.retrieval.HybridRetriever` applies it *before*
the top-k cut (widening the candidate pool to the whole index when a
filter is active), so a filtered search still fills ``top_k`` with
the best matching chunks instead of returning whatever survived an
unfiltered top-k.

Semantics, deliberately simple and predictable:

- ``sources``: a chunk passes if its source matches ANY glob pattern
  (``fnmatch`` syntax, case-sensitive: ``"security-*.md"``).
- ``exclude_sources``: a chunk matching ANY exclude pattern is out,
  even if it also matches an include pattern (exclude wins).
- ``heading_contains``: case-insensitive substring of the joined
  heading path (``"Data Retention > Audit logs"``); chunks with no
  heading never match a heading filter.
- All three compose with AND. An all-empty filter matches everything
  and costs nothing (the retriever skips pool widening for it).
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase

from .models import Chunk


def _normalise_patterns(value: tuple[str, ...] | str, field: str) -> tuple[str, ...]:
    # A bare string is one pattern, not an iterable of characters --
    # SearchFilters(sources="security.md") is the natural way to write it.
    patterns = (value,) if isinstance(value, str) else tuple(value)
    cleaned = []
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError(f"{field} patterns must be non-empty strings")
        cleaned.append(pattern.strip())
    return tuple(cleaned)


@dataclass(frozen=True)
class SearchFilters:
    """Include/exclude source globs plus a heading substring filter."""

    sources: tuple[str, ...] | str = ()
    exclude_sources: tuple[str, ...] | str = ()
    heading_contains: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", _normalise_patterns(self.sources, "sources"))
        object.__setattr__(
            self,
            "exclude_sources",
            _normalise_patterns(self.exclude_sources, "exclude_sources"),
        )
        if self.heading_contains is not None:
            if not isinstance(self.heading_contains, str) or not self.heading_contains.strip():
                raise ValueError("heading_contains must be a non-empty string or None")
            object.__setattr__(self, "heading_contains", self.heading_contains.strip())

    @property
    def is_empty(self) -> bool:
        return not (self.sources or self.exclude_sources or self.heading_contains)

    def matches(self, chunk: Chunk) -> bool:
        if self.sources and not any(
            fnmatchcase(chunk.source, pattern) for pattern in self.sources
        ):
            return False
        if any(fnmatchcase(chunk.source, pattern) for pattern in self.exclude_sources):
            return False
        if self.heading_contains is not None:
            heading = " > ".join(chunk.heading_path).lower()
            if self.heading_contains.lower() not in heading:
                return False
        return True

    def to_dict(self) -> dict[str, object]:
        return {
            "sources": list(self.sources),
            "exclude_sources": list(self.exclude_sources),
            "heading_contains": self.heading_contains,
        }
