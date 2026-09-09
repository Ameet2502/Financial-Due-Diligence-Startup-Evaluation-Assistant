"""Unit tests for PDF loading and parent/child chunking."""

from app.ingestion.chunking import ParentChildChunker
from app.ingestion.loaders import load_pdf
from app.ingestion.parent_store import ParentDocumentStore
from app.models.domain import ContentType


def test_load_pdf_detects_narrative_and_table_blocks(sample_pdf_path: str) -> None:
    blocks = load_pdf(sample_pdf_path, source_name="acme_memo.pdf")

    assert any(b.content_type == ContentType.NARRATIVE for b in blocks)
    assert any(b.content_type == ContentType.TABLE for b in blocks)
    assert all(b.source == "acme_memo.pdf" for b in blocks)
    assert all(b.page_number >= 1 for b in blocks)


def test_table_blocks_are_never_split(sample_pdf_path: str) -> None:
    blocks = load_pdf(sample_pdf_path, source_name="acme_memo.pdf")
    chunker = ParentChildChunker(parent_chunk_size=500, child_chunk_size=50, child_chunk_overlap=10)
    _parents, children = chunker.split(blocks)

    table_blocks = [b for b in blocks if b.content_type == ContentType.TABLE]
    table_children = [c for c in children if c.content_type == ContentType.TABLE]

    # One child chunk per detected table, verbatim, regardless of how small
    # `child_chunk_size` is - the whole point of carving tables out upstream.
    assert len(table_children) == len(table_blocks)
    for original, child in zip(table_blocks, table_children, strict=True):
        assert child.text == original.text


def test_every_child_chunk_has_a_resolvable_parent(sample_pdf_path: str, tmp_path) -> None:
    blocks = load_pdf(sample_pdf_path, source_name="acme_memo.pdf")
    chunker = ParentChildChunker(parent_chunk_size=500, child_chunk_size=100, child_chunk_overlap=20)
    parents, children = chunker.split(blocks)

    parent_store = ParentDocumentStore(storage_dir=str(tmp_path / "parent_store"))
    parent_store.save_many(parents)

    assert children, "expected at least one child chunk from the sample PDF"
    for child in children:
        parent = parent_store.get(child.parent_id)
        assert parent is not None, f"child {child.chunk_id} points at a missing parent"
        assert child.text in parent.text or child.content_type == ContentType.TABLE


def test_narrative_chunks_respect_child_chunk_size_budget(sample_pdf_path: str) -> None:
    blocks = load_pdf(sample_pdf_path, source_name="acme_memo.pdf")
    chunker = ParentChildChunker(parent_chunk_size=2000, child_chunk_size=30, child_chunk_overlap=5)
    _parents, children = chunker.split(blocks)

    narrative_children = [c for c in children if c.content_type == ContentType.NARRATIVE]
    assert len(narrative_children) > 1, "small child_chunk_size should force multiple narrative chunks"
