"""Loading documents from a folder of Markdown / plain-text files."""

from __future__ import annotations

from pathlib import Path

from .models import Document

SUPPORTED_SUFFIXES = (".md", ".markdown", ".txt")


def load_documents(folder: str | Path) -> list[Document]:
    """Recursively load supported files, sorted for deterministic order.

    Sources are paths relative to ``folder`` using forward slashes, so the
    same corpus produces the same chunk IDs on any operating system.
    Unreadable or non-UTF-8 files raise rather than being silently skipped:
    a corpus that quietly loses a document is worse than a loud failure.
    Empty files are skipped because they can never produce a chunk.
    """
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"corpus folder not found: {root}")
    documents: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8")
            if text.strip():
                documents.append(
                    Document(source=path.relative_to(root).as_posix(), text=text)
                )
    return documents
