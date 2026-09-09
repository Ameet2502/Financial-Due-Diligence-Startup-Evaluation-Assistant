"""Thin HTTP client wrapping calls to the FastAPI backend.

The Streamlit frontend never imports langchain/qdrant/torch - it only
speaks REST to `backend`, which keeps the two services independently
deployable and the frontend image lightweight.
"""

import logging
import os

import requests

logger = logging.getLogger(__name__)

BACKEND_API_URL = os.environ.get("BACKEND_API_URL", "http://localhost:8000")
# CPU-only `llama3` generation (no GPU acceleration) can comfortably exceed
# two minutes, especially on the very first call after the backend starts,
# when Ollama still has to load the ~4.7GB model from disk into RAM before
# it can generate a single token. 300s gives real headroom for that cold
# start; ingestion (parsing + embedding, no LLM generation) is normally much
# faster than this but shares the same budget for simplicity.
_TIMEOUT_SECONDS = 300


class ApiClient:
    def __init__(self, base_url: str = BACKEND_API_URL) -> None:
        self._base_url = base_url.rstrip("/")

    def health(self) -> dict:
        try:
            response = requests.get(f"{self._base_url}/api/v1/health", timeout=5)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            logger.warning("Health check failed: %s", exc)
            return {"status": "unreachable", "qdrant_reachable": False, "ollama_reachable": False}

    def ingest(self, files: list[tuple[str, bytes]]) -> dict:
        """`files` is a list of (filename, content_bytes) tuples."""
        multipart = [("files", (name, content, "application/pdf")) for name, content in files]
        response = requests.post(
            f"{self._base_url}/api/v1/ingest", files=multipart, timeout=_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        return response.json()

    def query(self, question: str, top_k_reranked: int | None = None) -> dict:
        payload = {"question": question}
        if top_k_reranked is not None:
            payload["top_k_reranked"] = top_k_reranked
        response = requests.post(
            f"{self._base_url}/api/v1/query", json=payload, timeout=_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        return response.json()
