"""Liveness/readiness endpoint used by the Docker healthcheck and the
frontend to decide whether to enable the chat input.
"""

import logging

import httpx
from fastapi import APIRouter, Depends

from app.api.deps import get_settings_dep, get_vector_store
from app.core.config import Settings
from app.models.schemas import HealthResponse
from app.vectorstore.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)
router = APIRouter()


def _ollama_reachable(base_url: str) -> bool:
    try:
        response = httpx.get(base_url, timeout=3.0)
        return response.status_code < 500
    except httpx.HTTPError:
        return False


@router.get("", response_model=HealthResponse)
async def health(
    settings: Settings = Depends(get_settings_dep),
    vector_store: QdrantStore = Depends(get_vector_store),
) -> HealthResponse:
    qdrant_ok = vector_store.is_reachable()
    ollama_ok = _ollama_reachable(settings.ollama_base_url)
    return HealthResponse(
        status="ok" if (qdrant_ok and ollama_ok) else "degraded",
        qdrant_reachable=qdrant_ok,
        ollama_reachable=ollama_ok,
    )
