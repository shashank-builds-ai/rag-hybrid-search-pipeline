"""Heading-aware chunking with overlap and stable chunk IDs.

Markdown headings define sections first, so a chunk never straddles two
topics. Only sections longer than ``max_chars`` are split further, on
sentence or word boundaries where possible, with a configurable character
overlap so a fact sitting on a boundary survives in at least one chunk
with its surrounding context.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .models import Chunk, Document

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


@dataclass
class _Section:
    heading_path: tuple[str, ...]
    text: str
    offset: int  # character offset of ``text`` in the original document


def _sections(document: Document) -> list[_Section]:
    sections: list[_Section] = []
    heading_stack: list[tuple[int, str]] = []
    body_lines: list[str] = []
    body_offset = 0
    offset = 0

    def flush() -> None:
        raw = "".join(body_lines)
        text = raw.strip()
        if text:
            leading = len(raw) - len(raw.lstrip())
            sections.append(
                _Section(
                    heading_path=tuple(title for _, title in heading_stack),
                    text=text,
                    offset=body_offset + leading,
                )
            )

    for line in document.text.splitlines(keepends=True):
        match = _HEADING_RE.match(line.rstrip("\n"))
        if match:
            flush()
            body_lines = []
            level = len(match.group(1))
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, match.group(2).strip()))
            body_offset = offset + len(line)
        else:
            if not body_lines:
                body_offset = offset
            body_lines.append(line)
        offset += len(line)
    flush()
    return sections


def _split_windows(text: str, max_chars: int, overlap: int) -> list[tuple[int, int]]:
    """(start, end) windows over ``text``, preferring clean boundaries."""
    if len(text) <= max_chars:
        return [(0, len(text))]
    windows: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            # Prefer the last sentence end, then the last word boundary,
            # but never shrink the window below half its target size.
            floor = start + max_chars // 2
            sentence = text.rfind(". ", floor, end)
            if sentence != -1:
                end = sentence + 1
            else:
                space = text.rfind(" ", floor, end)
                if space != -1:
                    end = space
        windows.append((start, end))
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        # Move to the start of a word so overlap never begins mid-word.
        while next_start < end and not text[next_start - 1].isspace():
            next_start += 1
        start = next_start
    return windows


def _chunk_id(source: str, heading_path: tuple[str, ...], ordinal: int, text: str) -> str:
    digest = hashlib.sha256(
        "\0".join([source, " > ".join(heading_path), str(ordinal), text]).encode("utf-8")
    ).hexdigest()
    return f"chunk-{digest[:16]}"


def chunk_document(
    document: Document, *, max_chars: int = 900, overlap: int = 150
) -> list[Chunk]:
    """Split one document into heading-aware, overlapping chunks.

    Chunk IDs are a hash of source, heading path, position, and text, so
    re-ingesting unchanged input reproduces identical IDs, while edited
    text gets a new ID instead of silently reusing an old citation target.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be >= 0 and smaller than max_chars")

    chunks: list[Chunk] = []
    for section in _sections(document):
        for start, end in _split_windows(section.text, max_chars, overlap):
            text = section.text[start:end].strip()
            if not text:
                continue
            ordinal = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(document.source, section.heading_path, ordinal, text),
                    source=document.source,
                    text=text,
                    heading_path=section.heading_path,
                    ordinal=ordinal,
                    start_char=section.offset + start,
                    end_char=section.offset + end,
                )
            )
    return chunks


def chunk_documents(
    documents: list[Document], *, max_chars: int = 900, overlap: int = 150
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, max_chars=max_chars, overlap=overlap))
    return chunks
