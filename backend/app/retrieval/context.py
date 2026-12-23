"""Turns reranked search hits into the numbered sources the LLM reads.

* Parent expansion: each winning child is replaced by its larger parent.
* Deduplication: several children of the same parent become ONE source.
* Token budget: sources are added in rank order until MAX_CONTEXT_TOKENS;
  the last one is trimmed, so the prompt can never overflow the model.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from app.llm.tokens import count_tokens, truncate_tokens
from app.models import ContextSource, SearchHit

_MIN_USEFUL_TOKENS = 80


def build_document_sources(
    hits: list[SearchHit],
    parents: dict[UUID, dict[str, Any]],
    *,
    max_tokens: int,
    start_number: int = 1,
) -> list[ContextSource]:
    sources: list[ContextSource] = []
    by_parent: dict[UUID, ContextSource] = {}
    used = 0
    for hit in hits:
        if hit.parent_id in by_parent:
            by_parent[hit.parent_id].chunk_ids.append(hit.chunk_id)
            continue
        parent = parents.get(hit.parent_id)
        text = parent["content"] if parent else hit.content
        page_start = parent["page_start"] if parent else hit.page_start
        page_end = parent["page_end"] if parent else hit.page_end
        remaining = max_tokens - used
        if remaining < _MIN_USEFUL_TOKENS:
            break
        tokens = count_tokens(text)
        if tokens > remaining:
            text = truncate_tokens(text, remaining) + " [...]"
            tokens = remaining
        source = ContextSource(
            number=start_number + len(sources),
            kind="document",
            title=hit.filename,
            content=text,
            page_start=page_start,
            page_end=page_end,
            document_id=hit.document_id,
            score=hit.rerank_score if hit.rerank_score is not None else hit.rrf_score,
            chunk_ids=[hit.chunk_id],
        )
        sources.append(source)
        by_parent[hit.parent_id] = source
        used += tokens
    return sources
