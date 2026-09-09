"""Shared pytest fixtures.

Tests run entirely offline: no live Ollama or Qdrant server required. Dense
retrieval is exercised against Qdrant's embedded (`:memory:`) mode, and
embeddings are produced by a deterministic hash-based stub rather than a
real model - these tests verify the pipeline's *logic* (chunking, fusion,
parent-context expansion, request/response contracts), not model quality.
"""

import hashlib
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from app.vectorstore.qdrant_store import QdrantStore

FIXTURES_DIR = Path(__file__).parent / "fixtures"
_STUB_EMBEDDING_DIM = 64


@pytest.fixture
def sample_pdf_path() -> str:
    """A small PDF with narrative text and a ruled financial table,
    committed under tests/fixtures/ so tests don't need a PDF-generation
    dependency at test time.
    """
    return str(FIXTURES_DIR / "sample_filing.pdf")


class StubEmbeddingClient:
    """Deterministic hash-based embedding - no real semantics, just enough
    to exercise upsert/search/dimension code paths without a live Ollama
    server. Duck-types the same interface as `app.llm.embeddings.EmbeddingClient`.
    """

    @property
    def dimension(self) -> int:
        return _STUB_EMBEDDING_DIM

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        repeats = (_STUB_EMBEDDING_DIM // len(digest)) + 1
        return [b / 255.0 for b in (digest * repeats)[:_STUB_EMBEDDING_DIM]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def stub_embedding_client() -> StubEmbeddingClient:
    return StubEmbeddingClient()


@pytest.fixture
def embedded_qdrant_store() -> QdrantStore:
    """A QdrantStore backed by an in-memory Qdrant instance instead of a
    real server - bypasses `QdrantStore.__init__`, which always opens a
    network client, via `__new__`.
    """
    store = QdrantStore.__new__(QdrantStore)
    store._client = QdrantClient(location=":memory:")
    store._collection_name = "test_collection"
    return store
