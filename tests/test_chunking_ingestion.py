import pytest

from rag_hybrid.chunking import chunk_document
from rag_hybrid.ingestion import load_documents
from rag_hybrid.models import Document


def test_heading_path_is_tracked_and_sections_never_merge():
    doc = Document(
        "a.md",
        "# Guide\n\nIntro text.\n\n## Backups\n\nBackup text.\n\n## Access\n\nAccess text.\n",
    )
    chunks = chunk_document(doc)
    assert [c.heading_path for c in chunks] == [
        ("Guide",),
        ("Guide", "Backups"),
        ("Guide", "Access"),
    ]
    assert all("Backup" not in c.text or c.heading_path[-1] == "Backups" for c in chunks)


def test_chunk_ids_are_stable_for_unchanged_text_and_change_with_edits():
    doc = Document("a.md", "# T\n\nAudit logs are kept for 400 days.\n")
    first = chunk_document(doc)[0].chunk_id
    assert chunk_document(doc)[0].chunk_id == first
    edited = Document("a.md", "# T\n\nAudit logs are kept for 90 days.\n")
    assert chunk_document(edited)[0].chunk_id != first


def test_long_section_splits_with_overlap():
    body = " ".join(f"Sentence number {i} describes the storage policy clearly." for i in range(40))
    chunks = chunk_document(Document("a.md", f"# T\n\n{body}\n"), max_chars=300, overlap=80)
    assert len(chunks) > 2
    assert all(len(c.text) <= 300 for c in chunks)
    # The start of each later chunk repeats text from the previous chunk.
    for previous, current in zip(chunks, chunks[1:]):
        assert current.text[:40] in previous.text


def test_invalid_chunking_parameters_raise():
    doc = Document("a.md", "text")
    with pytest.raises(ValueError):
        chunk_document(doc, max_chars=0)
    with pytest.raises(ValueError):
        chunk_document(doc, max_chars=100, overlap=100)


def test_plain_text_without_headings_still_chunks():
    chunks = chunk_document(Document("notes.txt", "Just a paragraph of notes."))
    assert len(chunks) == 1
    assert chunks[0].heading_path == ()


def test_load_documents_is_recursive_sorted_and_skips_empty(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.md").write_text("# B\n\nBee.", encoding="utf-8")
    (tmp_path / "sub" / "a.txt").write_text("Ay.", encoding="utf-8")
    (tmp_path / "empty.md").write_text("   \n", encoding="utf-8")
    (tmp_path / "ignored.pdf").write_bytes(b"%PDF-fake")
    docs = load_documents(tmp_path)
    assert [d.source for d in docs] == ["b.md", "sub/a.txt"]


def test_load_documents_missing_folder_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        load_documents(tmp_path / "nope")
