"""FastAPI application entrypoint.

Builds every heavy client (embeddings, Qdrant, BM25 index, cross-encoder
reranker, generation client) exactly once during startup via the `lifespan`
context manager and stores them on `app.state`, so a request never pays the
cost of re-instantiating a model.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging_config import setup_logging
from app.core.observability import init_observability
from app.ingestion.chunking import ParentChildChunker
from app.ingestion.parent_store import ParentDocumentStore
from app.llm.embeddings import EmbeddingClient
from app.llm.generation import GenerationClient
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.sparse_retriever import BM25Index
from app.services.ingestion_service import IngestionService
from app.services.query_service import QueryService
from app.vectorstore.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)


@retry(stop=stop_after_attempt(6), wait=wait_exponential(multiplier=1, min=2, max=30))
def _ensure_collection_with_retry(
    vector_store: QdrantStore, embedding_client: EmbeddingClient
) -> None:
    """`docker-compose.yml` already waits for Qdrant's healthcheck and for
    the Ollama model pull to complete before starting this container, so
    this should normally succeed on the first try. The retry is
    defense-in-depth for the case where either is a little slower than its
    healthcheck suggests - roughly a minute of backoff before giving up,
    rather than one silent attempt.
    """
    vector_store.ensure_collection(embedding_client.dimension)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    init_observability(settings)

    logger.info("Initializing embedding client (%s)...", settings.embedding_model)
    embedding_client = EmbeddingClient(
        model=settings.embedding_model, base_url=settings.ollama_base_url
    )

    logger.info("Initializing Qdrant store (%s)...", settings.qdrant_url)
    vector_store = QdrantStore(
        url=settings.qdrant_url, collection_name=settings.qdrant_collection_name
    )
    try:
        _ensure_collection_with_retry(vector_store, embedding_client)
    except Exception:
        # Deliberately not swallowed as a mere warning: with no collection,
        # every ingest/query request will fail outright, and there is no
        # other retry path in this codebase - restarting the container
        # (docker-compose's `restart: unless-stopped`) is the actual
        # recovery mechanism once Qdrant/Ollama are reachable.
        logger.error(
            "Could not create/confirm the Qdrant collection after retrying. "
            "Ingestion and query requests will fail until this is resolved "
            "and the backend container restarts.",
            exc_info=True,
        )
        raise

    bm25_index = BM25Index(index_dir=settings.bm25_index_dir)
    parent_store = ParentDocumentStore(storage_dir=settings.parent_store_dir)
    chunker = ParentChildChunker(
        parent_chunk_size=settings.parent_chunk_size,
        child_chunk_size=settings.chunk_size,
        child_chunk_overlap=settings.chunk_overlap,
    )

    logger.info("Loading cross-encoder reranker (%s)...", settings.reranker_model)
    reranker = CrossEncoderReranker(model_name=settings.reranker_model)

    generation_client = GenerationClient(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
    )

    dense_retriever = DenseRetriever(embedding_client, vector_store)
    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_index=bm25_index,
        dense_weight=settings.hybrid_dense_weight,
        sparse_weight=settings.hybrid_sparse_weight,
    )

    app.state.settings = settings
    app.state.embedding_client = embedding_client
    app.state.vector_store = vector_store
    app.state.ingestion_service = IngestionService(
        embedding_client=embedding_client,
        vector_store=vector_store,
        bm25_index=bm25_index,
        parent_store=parent_store,
        chunker=chunker,
    )
    app.state.query_service = QueryService(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        parent_store=parent_store,
        generation_client=generation_client,
        top_k_retrieval=settings.top_k_retrieval,
        top_k_reranked=settings.top_k_reranked,
    )

    logger.info("Startup complete.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Financial Due Diligence & Startup Evaluation Assistant",
    description="Hybrid RAG API for SEC filings, financial memos, and pitch decks.",
    version="0.1.0",
    lifespan=lifespan,
)

register_exception_handlers(app)
app.include_router(api_router, prefix="/api/v1")
