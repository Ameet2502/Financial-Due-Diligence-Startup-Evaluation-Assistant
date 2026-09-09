"""Dense vector similarity search against Qdrant."""

import logging

from app.llm.embeddings import EmbeddingClient
from app.models.domain import ChildChunk, ContentType, RetrievedChunk
from app.vectorstore.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)


class DenseRetriever:
    def __init__(self, embedding_client: EmbeddingClient, vector_store: QdrantStore) -> None:
        self._embeddings = embedding_client
        self._store = vector_store

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        query_vector = self._embeddings.embed_query(query)
        scored_points = self._store.search(query_vector, top_k)

        results: list[RetrievedChunk] = []
        for point in scored_points:
            payload = point.payload or {}
            chunk = ChildChunk(
                chunk_id=str(point.id),
                parent_id=payload.get("parent_id", ""),
                source=payload.get("source", "unknown"),
                page_number=payload.get("page_number", 0),
                text=payload.get("text", ""),
                content_type=ContentType(payload.get("content_type", ContentType.NARRATIVE.value)),
            )
            results.append(RetrievedChunk(chunk=chunk, dense_score=point.score))

        logger.debug("Dense retrieval returned %d candidates for query %r.", len(results), query)
        return results
