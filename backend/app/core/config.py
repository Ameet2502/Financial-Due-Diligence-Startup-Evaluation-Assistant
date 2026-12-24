"""All configuration, read from environment variables (or a .env file).

One typed source of truth. Every secret and tunable lives here, and the
app refuses to start with a clear message when something required for the
chosen providers is missing (fail fast, never half-working).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal
from urllib.parse import quote, unquote

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def normalize_database_url(url: str) -> str:
    """Percent-encode the user name and password of a Postgres URL.

    Database passwords often contain characters such as @ : / # ? that break
    URL parsing when pasted raw (an @ in the password makes the driver read
    the rest of the password as the host name). The host part never contains
    an @, so everything before the LAST @ is the user:password part. Values
    that are already encoded are decoded first, so encoding happens once.
    """
    scheme, sep, rest = url.partition("://")
    if not sep or not scheme.startswith("postgres") or "@" not in rest:
        return url
    userinfo, _, hostpart = rest.rpartition("@")
    user, colon, password = userinfo.partition(":")

    def enc(value: str) -> str:
        return quote(unquote(value), safe="")

    return f"{scheme}://{enc(user)}{colon}{enc(password)}@{hostpart}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    # --- App ---------------------------------------------------------------
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    cors_allowed_origins: str = Field(
        default="http://localhost:8501",
        description="Comma-separated list of frontend origins allowed to call the API.",
    )

    # --- Database (Supabase Postgres) ---------------------------------------
    database_url: SecretStr = Field(
        default=SecretStr("postgresql://postgres:postgres@localhost:5432/postgres"),
        description="Use Supabase's Session pooler connection string in production.",
    )
    db_pool_min_size: int = 1
    db_pool_max_size: int = 5

    # --- Supabase Auth + Storage ---------------------------------------------
    supabase_url: str = Field(default="", description="https://<project-ref>.supabase.co")
    supabase_secret_key: SecretStr = Field(
        default=SecretStr(""),
        description="sb_secret_... (or legacy service_role JWT). Backend only, never the frontend.",
    )
    supabase_jwt_secret: SecretStr = Field(
        default=SecretStr(""),
        description="Only for projects still on the legacy HS256 JWT secret. New projects use JWKS.",
    )
    storage_backend: Literal["supabase", "local"] = "supabase"
    storage_bucket: str = "documents"
    local_storage_dir: str = "./data/uploads"
    auth_disabled: bool = Field(
        default=False,
        description="Development/test only: treat every request as a fixed demo user.",
    )

    # --- LLM (any OpenAI-compatible API: Gemini, OpenAI, Groq, OpenRouter, Ollama) ---
    llm_provider: Literal["openai_compatible", "fake"] = "openai_compatible"
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gemini-3.5-flash-lite"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_max_output_tokens: int = 1024
    llm_timeout_seconds: float = 30.0  # per attempt, and between streamed tokens

    # --- Embeddings ------------------------------------------------------------
    embedding_provider: Literal["gemini", "openai_compatible", "fake"] = "gemini"
    embedding_api_key: SecretStr = Field(
        default=SecretStr(""), description="Defaults to LLM_API_KEY when empty."
    )
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    embedding_batch_size: int = 64

    # --- Reranker ------------------------------------------------------------
    reranker_provider: Literal["local", "cohere", "none", "fake"] = "local"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_cache_dir: str = "./data/models"
    reranker_max_wait_seconds: float = Field(
        default=8.0,
        description="Local reranking runs one question at a time (it is CPU-bound). A question that would "
        "wait longer than this keeps the hybrid search order instead.",
    )
    cohere_api_key: SecretStr = SecretStr("")
    cohere_rerank_model: str = "rerank-v3.5"

    # --- Web search (optional) ---------------------------------------------------
    web_search_provider: Literal["tavily", "none", "fake"] = "none"
    tavily_api_key: SecretStr = SecretStr("")
    web_search_max_results: int = 3

    # --- Retrieval / generation tuning ---------------------------------------
    child_chunk_tokens: int = 350  # fits the 512-token reranker window with the question
    child_chunk_overlap: int = 60
    parent_chunk_tokens: int = 1500
    retrieval_candidates: int = 20
    rerank_top_k: int = 5
    max_context_tokens: int = 6000
    min_relevance_score: float | None = Field(
        default=-8.0,
        description="If even the best chunk scores below this, answer 'not found' without calling the LLM. "
        "Calibrated for the default ms-marco reranker (see evaluation/); applies to RERANKER_PROVIDER=local only.",
    )
    semantic_weight: float = 0.6
    keyword_weight: float = 0.4
    rrf_k: int = 60
    max_history_turns: int = 6

    # --- Uploads -----------------------------------------------------------------
    max_upload_mb: int = 25
    max_pdf_pages: int = 300
    max_files_per_request: int = 10

    # --- Background worker ---------------------------------------------------
    worker_enabled: bool = Field(
        default=True, description="Run the ingestion worker inside the API process."
    )
    worker_poll_seconds: float = 2.0
    worker_lease_minutes: int = 3  # renewed every 30 s while a job runs
    worker_max_attempts: int = 5
    worker_retry_backoff_seconds: float = 30.0  # 30s, 60s, 120s, 240s between attempts

    # --- Overload protection (per process) ------------------------------------
    request_threads: int = Field(default=100, ge=10)  # waiting on the LLM/DB, so mostly idle
    max_concurrent_queries: int = Field(default=60, ge=1)  # the rest get "busy, try again"
    max_concurrent_uploads: int = Field(default=1, ge=1)  # each holds a whole file in memory

    # --- Rate limiting (per user, per process) --------------------------------
    rate_limit_queries_per_minute: int = 20
    rate_limit_uploads_per_hour: int = 30

    # --- Observability ---------------------------------------------------------
    sentry_dsn: SecretStr = SecretStr("")

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]

    @property
    def effective_embedding_key(self) -> str:
        key = self.embedding_api_key.get_secret_value()
        return key or self.llm_api_key.get_secret_value()

    @field_validator("database_url", mode="after")
    @classmethod
    def _encode_database_credentials(cls, value: SecretStr) -> SecretStr:
        return SecretStr(normalize_database_url(value.get_secret_value()))

    @model_validator(mode="after")
    def _validate_required(self) -> Settings:
        problems: list[str] = []
        prod = self.environment == "production"

        if prod and self.auth_disabled:
            problems.append("AUTH_DISABLED must be false in production.")
        if not self.auth_disabled and not self.supabase_url:
            problems.append("SUPABASE_URL is required when auth is enabled.")
        if self.storage_backend == "supabase" and (
            not self.supabase_url or not self.supabase_secret_key.get_secret_value()
        ):
            problems.append("SUPABASE_URL and SUPABASE_SECRET_KEY are required for Supabase Storage.")
        if self.llm_provider == "openai_compatible" and not self.llm_api_key.get_secret_value():
            problems.append("LLM_API_KEY is required (e.g. a Google AI Studio key for Gemini).")
        if self.embedding_provider in ("gemini", "openai_compatible") and not self.effective_embedding_key:
            problems.append("EMBEDDING_API_KEY (or LLM_API_KEY) is required for embeddings.")
        if self.reranker_provider == "cohere" and not self.cohere_api_key.get_secret_value():
            problems.append("COHERE_API_KEY is required when RERANKER_PROVIDER=cohere.")
        if self.web_search_provider == "tavily" and not self.tavily_api_key.get_secret_value():
            problems.append("TAVILY_API_KEY is required when WEB_SEARCH_PROVIDER=tavily.")
        if prod and "fake" in (
            self.llm_provider, self.embedding_provider, self.reranker_provider, self.web_search_provider
        ):
            problems.append("Fake providers are for tests only and are not allowed in production.")
        if self.child_chunk_overlap >= self.child_chunk_tokens:
            problems.append("CHILD_CHUNK_OVERLAP must be smaller than CHILD_CHUNK_TOKENS.")
        if self.rerank_top_k > self.retrieval_candidates:
            problems.append("RERANK_TOP_K cannot exceed RETRIEVAL_CANDIDATES.")

        if problems:
            raise ValueError("Invalid configuration:\n  - " + "\n  - ".join(problems))
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
