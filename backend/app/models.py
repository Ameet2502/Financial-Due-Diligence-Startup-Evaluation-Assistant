"""Internal domain objects passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from uuid import UUID


class ContentType(StrEnum):
    NARRATIVE = "narrative"
    TABLE = "table"


@dataclass
class PageBlock:
    """One extracted unit: a page's narrative text or one detected table."""

    page_number: int
    text: str
    content_type: ContentType
    caption: str = ""  # tables: the heading / units line printed just above


@dataclass
class ParentChunk:
    id: UUID
    content: str
    content_type: ContentType
    page_start: int
    page_end: int
    token_count: int


@dataclass
class ChildChunk:
    id: UUID
    parent_id: UUID
    content: str
    content_type: ContentType
    page_start: int
    page_end: int
    token_count: int
    embedding: list[float] | None = None


@dataclass
class SearchHit:
    chunk_id: UUID
    parent_id: UUID
    document_id: UUID
    filename: str
    content: str
    content_type: str
    page_start: int
    page_end: int
    dense_rank: int | None
    keyword_rank: int | None
    rrf_score: float
    rerank_score: float | None = None


@dataclass
class ContextSource:
    """A numbered source shown to the LLM and returned to the user."""

    number: int
    kind: str  # "document" | "web"
    title: str
    content: str
    page_start: int | None = None
    page_end: int | None = None
    url: str | None = None
    document_id: UUID | None = None
    score: float | None = None
    chunk_ids: list[UUID] = field(default_factory=list)

    def label(self) -> str:
        if self.kind == "web":
            return f"[{self.number}] {self.title} ({self.url})"
        pages = (
            f"p.{self.page_start}"
            if self.page_start == self.page_end
            else f"pp.{self.page_start}-{self.page_end}"
        )
        return f"[{self.number}] {self.title}, {pages}"
