"""Embedding providers.

* gemini: Google's native REST API (`batchEmbedContents`) with task types
  (RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY) and a fixed output size.
* openai_compatible: any OpenAI-style /embeddings endpoint (OpenAI, Together,
  Ollama...), passing `dimensions` so the vector size matches the database.
* fake: deterministic bag-of-words hashing, for tests only.

Every provider is checked at startup: the returned vector size must equal
EMBEDDING_DIM (the database column size), or the app refuses to start.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from abc import ABC, abstractmethod

import httpx
from tenacity import retry, retry_if_exception, wait_exponential

from app.core.config import Settings
from app.core.errors import AI_LIMIT_DETAIL, UpstreamError

logger = logging.getLogger(__name__)

QUERY_TIMEOUT = 15.0  # a user is waiting
BATCH_TIMEOUT = 60.0  # background work


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


_retry = retry(
    retry=retry_if_exception(_is_retryable),
    # documents wait in the background; a user is waiting for a question
    stop=lambda state: state.attempt_number >= (2 if state.kwargs.get("is_query") else 5),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    reraise=True,
)


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class EmbeddingProvider(ABC):
    def __init__(self, dim: int, batch_size: int) -> None:
        self.dim = dim
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            out.extend(self._safe_embed(texts[start : start + self.batch_size], is_query=False))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._safe_embed([text], is_query=True)[0]

    def check_dimension(self) -> None:
        got = len(self.embed_query("dimension check"))
        if got != self.dim:
            raise RuntimeError(
                f"Embedding model returned {got} dimensions but EMBEDDING_DIM / the database use "
                f"{self.dim}. Fix the model settings or migrate the vector column."
            )

    def _safe_embed(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        """Call the provider, turning transport/HTTP failures into UpstreamError."""
        try:
            vectors = self._embed(texts, is_query=is_query)
        except httpx.HTTPStatusError as exc:
            logger.error("embedding api error", extra={"status": exc.response.status_code})
            if exc.response.status_code == 429:
                raise UpstreamError(AI_LIMIT_DETAIL) from exc
            raise UpstreamError(f"Embedding API returned {exc.response.status_code}.") from exc
        except httpx.TransportError as exc:
            raise UpstreamError("Embedding API unreachable.") from exc
        if len(vectors) != len(texts):
            raise UpstreamError("Embedding API returned the wrong number of vectors.")
        return vectors

    @abstractmethod
    def _embed(self, texts: list[str], *, is_query: bool) -> list[list[float]]: ...


class GeminiEmbeddings(EmbeddingProvider):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings.embedding_dim, min(settings.embedding_batch_size, 100))
        self._model = settings.embedding_model
        self._client = httpx.Client(
            base_url="https://generativelanguage.googleapis.com/v1beta",
            headers={"x-goog-api-key": settings.effective_embedding_key},
            timeout=BATCH_TIMEOUT,
        )

    @_retry
    def _embed(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        task = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
        body = {
            "requests": [
                {
                    "model": f"models/{self._model}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task,
                    "outputDimensionality": self.dim,
                }
                for t in texts
            ]
        }
        resp = self._client.post(f"/models/{self._model}:batchEmbedContents", json=body,
                                 timeout=QUERY_TIMEOUT if is_query else BATCH_TIMEOUT)
        resp.raise_for_status()
        # Gemini only normalises full-size (3072) vectors; normalise smaller ones.
        return [_normalize(e["values"]) for e in resp.json()["embeddings"]]


class OpenAICompatibleEmbeddings(EmbeddingProvider):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings.embedding_dim, settings.embedding_batch_size)
        self._model = settings.embedding_model
        self._client = httpx.Client(
            base_url=settings.embedding_base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {settings.effective_embedding_key}"},
            timeout=BATCH_TIMEOUT,
        )

    @_retry
    def _embed(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        resp = self._client.post(
            "/embeddings", json={"model": self._model, "input": texts, "dimensions": self.dim},
            timeout=QUERY_TIMEOUT if is_query else BATCH_TIMEOUT,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [_normalize(d["embedding"]) for d in data]


class FakeEmbeddings(EmbeddingProvider):
    """Deterministic hashed bag-of-words vectors: texts sharing words are
    close, so retrieval tests behave meaningfully without any API."""

    _word = re.compile(r"[a-z0-9]+")

    def _embed(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for word in self._word.findall(text.lower()):
                h = int(hashlib.md5(word.encode(), usedforsecurity=False).hexdigest(), 16)
                vec[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
            if not any(vec):
                vec[0] = 1.0
            out.append(_normalize(vec))
        return out


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "gemini":
        return GeminiEmbeddings(settings)
    if settings.embedding_provider == "openai_compatible":
        return OpenAICompatibleEmbeddings(settings)
    return FakeEmbeddings(settings.embedding_dim, settings.embedding_batch_size)
