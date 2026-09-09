"""Pydantic request/response models for the REST API (the public contract)."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    qdrant_reachable: bool
    ollama_reachable: bool


class IngestedFileSummary(BaseModel):
    filename: str
    num_parent_chunks: int
    num_child_chunks: int
    num_tables_detected: int
    errors: list[str] = Field(default_factory=list)


class IngestionResponse(BaseModel):
    files: list[IngestedFileSummary]
    total_child_chunks_indexed: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k_reranked: int | None = Field(
        default=None, gt=0, le=20, description="Override the server-configured final top-k."
    )


class SourceCitation(BaseModel):
    source: str
    page_number: int
    rerank_score: float | None
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]
