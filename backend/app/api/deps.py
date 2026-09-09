"""FastAPI dependency providers.

Heavy clients (embedding client, Qdrant client, cross-encoder model,
BM25 index) are constructed once at application startup and stored on
`app.state` - these thin functions just hand them to endpoints, so nothing
gets re-instantiated per request.
"""

from fastapi import Request

from app.core.config import Settings
from app.llm.embeddings import EmbeddingClient
from app.services.ingestion_service import IngestionService
from app.services.query_service import QueryService
from app.vectorstore.qdrant_store import QdrantStore


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_embedding_client(request: Request) -> EmbeddingClient:
    return request.app.state.embedding_client


def get_vector_store(request: Request) -> QdrantStore:
    return request.app.state.vector_store


def get_ingestion_service(request: Request) -> IngestionService:
    return request.app.state.ingestion_service


def get_query_service(request: Request) -> QueryService:
    return request.app.state.query_service
