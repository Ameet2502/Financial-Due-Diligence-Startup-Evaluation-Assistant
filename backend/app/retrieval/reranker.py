"""Second-stage reranking of the hybrid-search shortlist.

A cross-encoder reads (question, chunk) together, which is far more accurate
than comparing separate embeddings but too slow to run on everything, so it
only scores the top candidates.

* local: ONNX cross-encoder via fastembed (no PyTorch, small memory footprint;
  default ms-marco-MiniLM-L-6-v2, 512-token window).
* cohere: Cohere Rerank API.
* none: keep the hybrid (RRF) order.
If the local model cannot load, the service degrades to `none` and reports
it on /readyz instead of crashing.
"""

from __future__ import annotations

import logging
import re
import threading
from abc import ABC, abstractmethod
from dataclasses import replace

import httpx

from app.core.config import Settings
from app.core.errors import UpstreamError
from app.models import SearchHit

logger = logging.getLogger(__name__)


class Reranker(ABC):
    name = "base"
    calibrated = False  # True only if MIN_RELEVANCE_SCORE was calibrated for its score scale

    @abstractmethod
    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]: ...


class NoReranker(Reranker):
    name = "none"

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        return hits[:top_k]


class LocalCrossEncoder(Reranker):
    name = "local"

    def __init__(self, model: str, cache_dir: str, max_wait_seconds: float = 8.0) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model, cache_dir=cache_dir)
        self.name = f"local:{model}"
        self._slot = threading.Lock()
        self._max_wait = max_wait_seconds
        self.calibrated = model == "Xenova/ms-marco-MiniLM-L-6-v2"

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        # One at a time: on a small CPU parallel reranks only slow each other
        # down. When the queue is long, a slightly less precise order now beats
        # a perfect one minutes later (unscored hits also skip the cut-off).
        if not self._slot.acquire(timeout=self._max_wait):
            logger.warning("reranker busy; keeping the hybrid search order")
            return hits[:top_k]
        try:
            scores = list(self._model.rerank(query, [h.content for h in hits]))
        finally:
            self._slot.release()
        scored = [replace(h, rerank_score=float(s)) for h, s in zip(hits, scores, strict=True)]
        return sorted(scored, key=lambda h: h.rerank_score or 0.0, reverse=True)[:top_k]


class CohereReranker(Reranker):
    name = "cohere"

    def __init__(self, api_key: str, model: str) -> None:
        self._model = model
        self._client = httpx.Client(
            base_url="https://api.cohere.com/v2",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30.0,
        )

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        try:
            resp = self._client.post(
                "/rerank",
                json={"model": self._model, "query": query,
                      "documents": [h.content for h in hits], "top_n": top_k},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise UpstreamError("Rerank API request failed.") from exc
        return [replace(hits[r["index"]], rerank_score=float(r["relevance_score"]))
                for r in resp.json()["results"]]


class FakeReranker(Reranker):
    """Word-overlap scoring, for tests."""

    name = "fake"
    _word = re.compile(r"[a-z0-9]+")

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        q = set(self._word.findall(query.lower()))
        scored = [
            replace(h, rerank_score=float(len(q & set(self._word.findall(h.content.lower())))))
            for h in hits
        ]
        return sorted(scored, key=lambda h: h.rerank_score or 0.0, reverse=True)[:top_k]


def build_reranker(settings: Settings) -> Reranker:
    provider = settings.reranker_provider
    if provider == "none":
        return NoReranker()
    if provider == "fake":
        return FakeReranker()
    if provider == "cohere":
        return CohereReranker(settings.cohere_api_key.get_secret_value(), settings.cohere_rerank_model)
    try:
        return LocalCrossEncoder(settings.reranker_model, settings.reranker_cache_dir,
                                 settings.reranker_max_wait_seconds)
    except Exception:  # noqa: BLE001 - degrade, never crash the API over reranking
        logger.error("local reranker failed to load; continuing without reranking", exc_info=True)
        return NoReranker()
