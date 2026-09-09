"""Application configuration loaded from environment variables (.env).

All other modules import `get_settings()` rather than reading os.environ
directly, so configuration has one source of truth and is easy to override
in tests via `Settings(**overrides)`.
"""

import logging
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Typed application settings. Field names match .env.example keys
    (case-insensitive) so no manual mapping is required.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM / Embeddings (Ollama) ---
    ollama_base_url: str = Field(default="http://localhost:11434")
    embedding_model: str = Field(default="nomic-embed-text")
    llm_model: str = Field(default="llama3")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)

    # --- Vector store (Qdrant) ---
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_collection_name: str = Field(default="financial_dd_documents")

    # --- Hybrid retrieval ---
    hybrid_dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    hybrid_sparse_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    reranker_model: str = Field(default="BAAI/bge-reranker-base")
    top_k_retrieval: int = Field(default=20, gt=0)
    top_k_reranked: int = Field(default=5, gt=0)

    # --- Chunking (parent-document retrieval) ---
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    parent_chunk_size: int = Field(default=4000, gt=0)

    # --- Observability ---
    phoenix_collector_endpoint: str = Field(default="http://localhost:4317")
    enable_tracing: bool = Field(default=True)

    # --- API ---
    backend_api_url: str = Field(default="http://localhost:8000")
    log_level: str = Field(default="INFO")

    # --- Storage paths ---
    upload_dir: str = Field(default="./data/raw_pdfs")
    parent_store_dir: str = Field(default="./data/parent_store")
    bm25_index_dir: str = Field(default="./data/bm25_index")


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton. `lru_cache` ensures the .env file is
    parsed exactly once per process.
    """
    settings = Settings()
    logger.debug("Loaded settings: %s", settings.model_dump(exclude_none=True))
    return settings
