"""Hybrid-RAG question answering endpoint."""

import logging

from fastapi import APIRouter, Depends

from app.api.deps import get_query_service
from app.models.schemas import QueryRequest, QueryResponse, SourceCitation
from app.services.query_service import QueryService

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    query_service: QueryService = Depends(get_query_service),
) -> QueryResponse:
    answer_text, reranked_chunks = query_service.answer(
        request.question, top_k_reranked=request.top_k_reranked
    )

    sources = [
        SourceCitation(
            source=result.chunk.source,
            page_number=result.chunk.page_number,
            rerank_score=result.rerank_score,
            # Deliberately generous (not a UI-truncated preview): the
            # evaluation/ragas_eval.py script reuses this field as the
            # "retrieved context" for Context Precision/Recall/Faithfulness,
            # which need the substance of what was retrieved, not a stub.
            snippet=result.chunk.text[:1500],
        )
        for result in reranked_chunks
    ]
    return QueryResponse(answer=answer_text, sources=sources)
