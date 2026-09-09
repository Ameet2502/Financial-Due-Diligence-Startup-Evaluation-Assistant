"""Orchestrates hybrid retrieval -> reranking -> parent-context expansion ->
generation for a single user question.
"""

import logging

from app.ingestion.parent_store import ParentDocumentStore
from app.llm.generation import GenerationClient
from app.models.domain import RetrievedChunk
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class QueryService:
    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        parent_store: ParentDocumentStore,
        generation_client: GenerationClient,
        top_k_retrieval: int,
        top_k_reranked: int,
    ) -> None:
        self._hybrid_retriever = hybrid_retriever
        self._reranker = reranker
        self._parent_store = parent_store
        self._generation = generation_client
        self._top_k_retrieval = top_k_retrieval
        self._top_k_reranked = top_k_reranked

    def _expand_to_parent_text(self, result: RetrievedChunk) -> str:
        """Swap a winning child chunk for its parent's full text so
        generation sees complete context, not just the retrieval-sized
        fragment that happened to match.
        """
        parent = self._parent_store.get(result.chunk.parent_id)
        return parent.text if parent is not None else result.chunk.text

    def answer(
        self, question: str, top_k_reranked: int | None = None
    ) -> tuple[str, list[RetrievedChunk]]:
        final_k = top_k_reranked or self._top_k_reranked

        candidates = self._hybrid_retriever.retrieve(question, self._top_k_retrieval)
        reranked = self._reranker.rerank(question, candidates, final_k)

        context_chunks = [
            (result.chunk.source, result.chunk.page_number, self._expand_to_parent_text(result))
            for result in reranked
        ]
        answer_text = self._generation.generate(question, context_chunks)

        logger.info(
            "Answered question %r using %d reranked chunks.", question, len(reranked)
        )
        return answer_text, reranked
