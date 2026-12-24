"""Public API contract (request/response models)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, Field

from app.core.text import clean_text


class DocumentOut(BaseModel):
    id: UUID
    filename: str
    status: Literal["pending", "processing", "ready", "failed"]
    error: str | None = None
    size_bytes: int
    page_count: int | None = None
    num_chunks: int = 0
    num_tables: int = 0
    attempts: int = 0
    created_at: datetime
    updated_at: datetime


class UploadItem(BaseModel):
    filename: str
    document: DocumentOut | None = None
    duplicate: bool = False
    error: str | None = None


class UploadResponse(BaseModel):
    items: list[UploadItem]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    # empty turns are dropped server-side
    content: Annotated[str, AfterValidator(clean_text)] = Field(..., max_length=8000)


def _clean_question(value: str) -> str:
    value = clean_text(value).strip()
    if len(value) < 2:
        raise ValueError("Please type a question.")
    return value


class QueryRequest(BaseModel):
    question: Annotated[str, AfterValidator(_clean_question)] = Field(..., max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=40)
    document_ids: list[UUID] | None = Field(default=None, max_length=100)
    use_web: bool = False
    top_k: int | None = Field(default=None, ge=1, le=10)


class SourceOut(BaseModel):
    number: int
    kind: Literal["document", "web"]
    title: str
    document_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    url: str | None = None
    score: float | None = None
    snippet: str


class CalculationOut(BaseModel):
    expression: str
    result: str
    inputs_verified: bool


class ChecksOut(BaseModel):
    """Code-based checks on the finished answer (see app/answering/verify.py)."""

    status: Literal["verified", "review", "not_found", "no_figures"]
    unverified_numbers: list[str] = []
    invalid_citations: list[int] = []
    uncited: bool = False
    calculations: list[CalculationOut] = []


class QueryResponse(BaseModel):
    answer: str
    checks: ChecksOut
    sources: list[SourceOut]
    rewritten_question: str | None = None
    timings_ms: dict[str, float]
    model: str
    reranker: str
