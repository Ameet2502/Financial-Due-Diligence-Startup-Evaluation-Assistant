"""Ollama embedding client wrapper (nomic-embed-text by default).

Thin wrapper rather than using `langchain_ollama.OllamaEmbeddings` directly
everywhere so the rest of the codebase depends on a small interface
(`embed_documents` / `embed_query` / `dimension`) instead of a specific
LangChain class - swapping embedding backends later touches one file.
"""

import logging

from langchain_ollama import OllamaEmbeddings
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.exceptions import VectorStoreError

logger = logging.getLogger(__name__)


class EmbeddingClient:
    def __init__(self, model: str, base_url: str) -> None:
        self._model_name = model
        self._client = OllamaEmbeddings(model=model, base_url=base_url)
        self._dimension: int | None = None

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            return self._client.embed_documents(texts)
        except Exception as exc:  # noqa: BLE001
            logger.error("Embedding %d documents failed: %s", len(texts), exc)
            raise

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def embed_query(self, text: str) -> list[float]:
        try:
            return self._client.embed_query(text)
        except Exception as exc:  # noqa: BLE001
            logger.error("Embedding query failed: %s", exc)
            raise

    @property
    def dimension(self) -> int:
        """Embedding vector size, probed lazily from the live model so the
        Qdrant collection is always created with the correct size even if
        `EMBEDDING_MODEL` changes.
        """
        if self._dimension is None:
            try:
                probe = self.embed_query("dimension probe")
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(
                    f"Could not determine embedding dimension for '{self._model_name}': {exc}"
                ) from exc
            self._dimension = len(probe)
            logger.info("Detected embedding dimension %d for %s", self._dimension, self._model_name)
        return self._dimension
