"""Dense retrieval: a local hashing embedder plus a cosine index.

The default embedder needs no model download and no API key. It hashes
word unigrams and bigrams into a fixed-width signed vector with sublinear
term-frequency weighting, then L2-normalises. Be clear about what that is:
it captures lexical overlap (including word order, via bigrams), not
learned semantics -- "car" and "automobile" stay unrelated. The optional
external embedding adapter in ``providers`` is the route to real semantic
vectors, and it plugs into this same index.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol

from .models import Chunk, ScoredChunk
from .tokenize import tokenize


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return list(vector)
    return [value / norm for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimension")
    return sum(a * b for a, b in zip(left, right))


class HashingEmbedder:
    """Deterministic signed feature hashing over unigrams and bigrams."""

    def __init__(self, *, dimension: int = 512, bigram_weight: float = 0.6) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.bigram_weight = bigram_weight

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % self.dimension
        # A separate byte decides the sign, so collisions between unrelated
        # features cancel on average instead of always adding up.
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        return index, sign

    def embed_one(self, text: str) -> list[float]:
        tokens = tokenize(text)
        features: Counter[str] = Counter(tokens)
        bigrams: Counter[str] = Counter(
            f"{a} {b}" for a, b in zip(tokens, tokens[1:])
        )
        vector = [0.0] * self.dimension
        for counter, weight in ((features, 1.0), (bigrams, self.bigram_weight)):
            for feature, count in counter.items():
                index, sign = self._bucket(feature)
                vector[index] += sign * weight * (1.0 + math.log(count))
        return l2_normalize(vector)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]


class DenseIndex:
    """Brute-force cosine search; exact, and fast enough for local corpora.

    A vector database only earns its place once a corpus outgrows memory or
    needs concurrent writers -- see the README's limitations section.
    """

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None) -> None:
        self.chunks = list(chunks)
        self.embedder: Embedder = embedder or HashingEmbedder()
        vectors = self.embedder.embed([c.searchable_text for c in self.chunks])
        if len(vectors) != len(self.chunks):
            raise ValueError("embedder returned the wrong number of vectors")
        self._vectors = [l2_normalize(v) for v in vectors]

    def search(
        self, query: str, *, top_k: int = 10, min_score: float = 0.05
    ) -> list[ScoredChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.chunks or not tokenize(query):
            return []
        query_vector = l2_normalize(self.embedder.embed([query])[0])
        scored = []
        for chunk, vector in zip(self.chunks, self._vectors):
            value = cosine(query_vector, vector)
            # Hashing collisions give unrelated chunks tiny positive scores;
            # the floor keeps that noise out of the candidate pool.
            if value > min_score:
                scored.append(
                    ScoredChunk(chunk=chunk, score=value, component_scores={"dense": value})
                )
        scored.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return scored[:top_k]
