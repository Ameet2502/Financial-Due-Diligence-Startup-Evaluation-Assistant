"""Cross-encoder re-ranking (bge-reranker) to select the final top-k chunks.

A cross-encoder scores (query, chunk) pairs jointly rather than comparing
independently-computed embeddings, which is why it reliably outperforms
the hybrid dense+sparse fusion score for the final cut - at the cost of
being too slow to run over the whole corpus, hence "hybrid retrieve top-N,
then rerank" rather than "rerank everything".
"""

import logging

from sentence_transformers import CrossEncoder

from app.models.domain import RetrievedChunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        self._model = CrossEncoder(model_name)

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        pairs = [(query, candidate.chunk.text) for candidate in candidates]
        scores = self._model.predict(pairs)

        for candidate, score in zip(candidates, scores, strict=True):
            candidate.rerank_score = float(score)

        ranked = sorted(candidates, key=lambda c: c.rerank_score, reverse=True)[:top_k]
        logger.info(
            "Reranked %d candidates down to top %d for query %r.",
            len(candidates),
            len(ranked),
            query,
        )
        return ranked
