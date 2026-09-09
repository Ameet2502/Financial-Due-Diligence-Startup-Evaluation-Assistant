"""Fuses dense (Qdrant) and sparse (BM25) results via weighted Reciprocal
Rank Fusion (RRF) ahead of cross-encoder reranking.

RRF is used instead of naively summing raw scores because cosine
similarity and BM25 scores live on incompatible scales; RRF only needs
each result's *rank* within its own list, which sidesteps that entirely
and is the standard, well-tested approach for hybrid search fusion.
"""

import logging

from app.models.domain import RetrievedChunk
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.sparse_retriever import BM25Index

logger = logging.getLogger(__name__)

_RRF_K = 60  # standard smoothing constant from the RRF literature


class HybridRetriever:
    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_index: BM25Index,
        dense_weight: float,
        sparse_weight: float,
    ) -> None:
        self._dense = dense_retriever
        self._sparse = sparse_index
        self._dense_weight = dense_weight
        self._sparse_weight = sparse_weight

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        dense_results = self._dense.search(query, top_k)
        sparse_results = self._sparse.search(query, top_k)

        fused: dict[str, RetrievedChunk] = {}

        for rank, result in enumerate(dense_results):
            key = result.chunk.chunk_id
            fused[key] = result
            fused[key].fused_score += self._dense_weight * (1.0 / (_RRF_K + rank + 1))

        for rank, result in enumerate(sparse_results):
            key = result.chunk.chunk_id
            if key in fused:
                fused[key].sparse_score = result.sparse_score
            else:
                fused[key] = result
            fused[key].fused_score += self._sparse_weight * (1.0 / (_RRF_K + rank + 1))

        ranked = sorted(fused.values(), key=lambda r: r.fused_score, reverse=True)[:top_k]
        logger.info(
            "Hybrid retrieval fused %d dense + %d sparse candidates into %d results for query %r.",
            len(dense_results),
            len(sparse_results),
            len(ranked),
            query,
        )
        return ranked
