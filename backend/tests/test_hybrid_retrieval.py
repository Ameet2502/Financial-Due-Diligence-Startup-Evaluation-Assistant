"""Unit tests for hybrid dense+sparse retrieval, fusion, and reranking."""

from app.ingestion.chunking import ParentChildChunker
from app.ingestion.loaders import load_pdf
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.sparse_retriever import BM25Index
from app.vectorstore.qdrant_store import QdrantStore


def _index_sample_document(sample_pdf_path: str, store: QdrantStore, embeddings, tmp_path) -> tuple:
    blocks = load_pdf(sample_pdf_path, source_name="acme_memo.pdf")
    chunker = ParentChildChunker(parent_chunk_size=500, child_chunk_size=150, child_chunk_overlap=20)
    parents, children = chunker.split(blocks)

    store.ensure_collection(embeddings.dimension)
    vectors = embeddings.embed_documents([c.text for c in children])
    store.upsert_chunks(children, vectors)

    bm25 = BM25Index(index_dir=str(tmp_path / "bm25_index"))
    bm25.add_chunks(children)

    return parents, children, bm25


def test_dense_retriever_returns_indexed_chunks(
    sample_pdf_path, embedded_qdrant_store, stub_embedding_client, tmp_path
) -> None:
    _parents, children, _bm25 = _index_sample_document(
        sample_pdf_path, embedded_qdrant_store, stub_embedding_client, tmp_path
    )

    dense_retriever = DenseRetriever(stub_embedding_client, embedded_qdrant_store)
    results = dense_retriever.search("What was total revenue?", top_k=5)

    assert results
    assert {r.chunk.chunk_id for r in results} <= {c.chunk_id for c in children}


def test_bm25_finds_keyword_matches(sample_pdf_path, embedded_qdrant_store, stub_embedding_client, tmp_path) -> None:
    _parents, _children, bm25 = _index_sample_document(
        sample_pdf_path, embedded_qdrant_store, stub_embedding_client, tmp_path
    )

    results = bm25.search("burn rate runway", top_k=5)
    assert results
    assert any("burn" in r.chunk.text.lower() for r in results)


def test_hybrid_fusion_combines_and_ranks_both_signals(
    sample_pdf_path, embedded_qdrant_store, stub_embedding_client, tmp_path
) -> None:
    _parents, children, bm25 = _index_sample_document(
        sample_pdf_path, embedded_qdrant_store, stub_embedding_client, tmp_path
    )

    dense_retriever = DenseRetriever(stub_embedding_client, embedded_qdrant_store)
    hybrid = HybridRetriever(dense_retriever, bm25, dense_weight=0.6, sparse_weight=0.4)

    results = hybrid.retrieve("What was the FY2025 total revenue and gross margin?", top_k=5)

    assert results
    assert len(results) <= len(children)
    # Fused scores must be sorted descending.
    scores = [r.fused_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_bm25_index_persists_across_instances(tmp_path, sample_pdf_path) -> None:
    blocks = load_pdf(sample_pdf_path, source_name="acme_memo.pdf")
    _parents, children = ParentChildChunker(500, 150, 20).split(blocks)

    index_dir = str(tmp_path / "bm25_persist")
    first = BM25Index(index_dir=index_dir)
    first.add_chunks(children)

    second = BM25Index(index_dir=index_dir)
    results = second.search("revenue", top_k=5)
    assert results, "a freshly-loaded BM25Index should see chunks persisted by a prior instance"
