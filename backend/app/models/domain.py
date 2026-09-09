"""Internal domain models — used across ingestion/retrieval/services.

Kept separate from `models/schemas.py` (the API-facing Pydantic models) so
the wire format of the REST API can evolve independently of internal data
structures.
"""

from dataclasses import dataclass, field
from enum import StrEnum


class ContentType(StrEnum):
    """What kind of content a chunk represents — tables are never split
    mid-structure, unlike narrative text.
    """

    NARRATIVE = "narrative"
    TABLE = "table"


@dataclass
class ParentChunk:
    """A large, section/page-scale chunk used only as generation context.
    Never embedded or indexed directly — retrieved by id once its child
    chunk wins retrieval (Parent-Document Retrieval pattern).
    """

    parent_id: str
    source: str
    page_number: int
    text: str
    content_type: ContentType = ContentType.NARRATIVE


@dataclass
class ChildChunk:
    """A small chunk that gets embedded and indexed. Carries a pointer back
    to its parent so the query pipeline can swap it for full context before
    generation.
    """

    chunk_id: str
    parent_id: str
    source: str
    page_number: int
    text: str
    content_type: ContentType = ContentType.NARRATIVE


@dataclass
class RetrievedChunk:
    """A candidate chunk plus the scores that produced it, threaded through
    dense retrieval -> hybrid fusion -> reranking so each stage's
    contribution stays inspectable (and traceable in Phoenix).
    """

    chunk: ChildChunk
    dense_score: float = 0.0
    sparse_score: float = 0.0
    fused_score: float = 0.0
    rerank_score: float | None = None


@dataclass
class IngestionResult:
    """Summary returned to the API/UI after a batch of files is ingested."""

    source: str
    num_parent_chunks: int
    num_child_chunks: int
    num_tables_detected: int
    errors: list[str] = field(default_factory=list)
