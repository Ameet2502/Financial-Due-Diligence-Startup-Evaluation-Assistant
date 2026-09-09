"""Qdrant collection management and dense-vector upsert/search.

Stores only the dense embedding per child chunk; sparse (BM25) scoring is
handled separately in `retrieval/sparse_retriever.py` and fused at query
time - see `docs/architecture.md` for why (matches the "Dense + BM25"
requirement literally rather than reimplementing BM25 as a Qdrant-native
sparse vector).
"""

import logging

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from qdrant_client.http.exceptions import UnexpectedResponse

from app.core.exceptions import VectorStoreError
from app.models.domain import ChildChunk

logger = logging.getLogger(__name__)


class QdrantStore:
    def __init__(self, url: str, collection_name: str) -> None:
        self._client = QdrantClient(url=url)
        self._collection_name = collection_name

    def ensure_collection(self, vector_size: int) -> None:
        """Create the collection if it doesn't exist yet. Idempotent, safe
        to call on every startup.
        """
        try:
            existing = {c.name for c in self._client.get_collections().collections}
            if self._collection_name in existing:
                logger.info("Qdrant collection '%s' already exists.", self._collection_name)
                return
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=qmodels.VectorParams(
                    size=vector_size, distance=qmodels.Distance.COSINE
                ),
            )
            logger.info(
                "Created Qdrant collection '%s' (dim=%d).", self._collection_name, vector_size
            )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Failed to ensure Qdrant collection: {exc}") from exc

    def upsert_chunks(self, chunks: list[ChildChunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise VectorStoreError("chunks and vectors length mismatch during upsert.")
        if not chunks:
            return
        points = [
            qmodels.PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload={
                    "parent_id": chunk.parent_id,
                    "source": chunk.source,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "content_type": chunk.content_type.value,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        try:
            self._client.upsert(collection_name=self._collection_name, points=points)
            logger.info("Upserted %d chunks into '%s'.", len(points), self._collection_name)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Qdrant upsert failed: {exc}") from exc

    def search(self, query_vector: list[float], top_k: int) -> list[qmodels.ScoredPoint]:
        try:
            result = self._client.query_points(
                collection_name=self._collection_name,
                query=query_vector,
                limit=top_k,
            )
            return result.points
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Qdrant search failed: {exc}") from exc

    def is_reachable(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except (UnexpectedResponse, Exception):  # noqa: BLE001
            return False
