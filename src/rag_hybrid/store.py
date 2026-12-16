"""A plain-JSON index file: chunks in, chunks out, nothing hidden.

Indexes (BM25 statistics, vectors) are rebuilt from the chunks on load.
That keeps the on-disk format inspectable and impossible to desynchronise
from the text it claims to represent, at the cost of a rebuild that only
matters for corpora far larger than this project targets.
"""

from __future__ import annotations

import json
from pathlib import Path

from .models import Chunk

FORMAT_VERSION = 1


def save_chunks(chunks: list[Chunk], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": FORMAT_VERSION, "chunks": [c.to_dict() for c in chunks]}
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def load_chunks(path: str | Path) -> list[Chunk]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"index file not found: {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("version") != FORMAT_VERSION:
        raise ValueError(f"unsupported index version: {payload.get('version')!r}")
    return [Chunk.from_dict(item) for item in payload["chunks"]]
