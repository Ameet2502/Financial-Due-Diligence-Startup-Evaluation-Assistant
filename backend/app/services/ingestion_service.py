"""Orchestrates load -> chunk -> embed -> index for uploaded documents."""

import logging

from app.core.exceptions import DocumentProcessingError
from app.ingestion.chunking import ParentChildChunker
from app.ingestion.loaders import load_pdf
from app.ingestion.parent_store import ParentDocumentStore
from app.llm.embeddings import EmbeddingClient
from app.models.domain import ContentType, IngestionResult
from app.retrieval.sparse_retriever import BM25Index
from app.vectorstore.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(
        self,
        embedding_client: EmbeddingClient,
        vector_store: QdrantStore,
        bm25_index: BM25Index,
        parent_store: ParentDocumentStore,
        chunker: ParentChildChunker,
    ) -> None:
        self._embeddings = embedding_client
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._parent_store = parent_store
        self._chunker = chunker

    def ingest_file(self, file_path: str, display_name: str) -> IngestionResult:
        errors: list[str] = []
        try:
            blocks = load_pdf(file_path, source_name=display_name)
        except DocumentProcessingError as exc:
            logger.error("Ingestion failed for %s: %s", display_name, exc)
            return IngestionResult(
                source=display_name,
                num_parent_chunks=0,
                num_child_chunks=0,
                num_tables_detected=0,
                errors=[str(exc)],
            )

        parents, children = self._chunker.split(blocks)
        num_tables = sum(1 for p in parents if p.content_type == ContentType.TABLE)

        if not children:
            errors.append("No extractable text or tables found in this document.")
            return IngestionResult(
                source=display_name,
                num_parent_chunks=0,
                num_child_chunks=0,
                num_tables_detected=0,
                errors=errors,
            )

        self._parent_store.save_many(parents)

        vectors = self._embeddings.embed_documents([child.text for child in children])
        self._vector_store.upsert_chunks(children, vectors)
        self._bm25_index.add_chunks(children)

        logger.info(
            "Ingested %s: %d parents, %d children, %d tables.",
            display_name,
            len(parents),
            len(children),
            num_tables,
        )
        return IngestionResult(
            source=display_name,
            num_parent_chunks=len(parents),
            num_child_chunks=len(children),
            num_tables_detected=num_tables,
            errors=errors,
        )
