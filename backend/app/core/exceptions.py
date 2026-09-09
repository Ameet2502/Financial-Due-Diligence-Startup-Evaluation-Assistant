"""Custom exception types and FastAPI exception handlers.

Keeping domain exceptions distinct from generic `Exception` lets endpoints
return precise HTTP status codes without every service function knowing
about FastAPI/HTTP at all.
"""

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class RagServiceError(Exception):
    """Base class for all domain errors raised by this service."""


class DocumentProcessingError(RagServiceError):
    """Raised when a document cannot be loaded, parsed, or chunked."""


class VectorStoreError(RagServiceError):
    """Raised when Qdrant is unreachable or a collection operation fails."""


class RetrievalError(RagServiceError):
    """Raised when hybrid retrieval or reranking fails."""


class GenerationError(RagServiceError):
    """Raised when the LLM fails to produce an answer."""


_STATUS_BY_EXCEPTION: dict[type[RagServiceError], int] = {
    DocumentProcessingError: status.HTTP_422_UNPROCESSABLE_ENTITY,
    VectorStoreError: status.HTTP_503_SERVICE_UNAVAILABLE,
    RetrievalError: status.HTTP_503_SERVICE_UNAVAILABLE,
    GenerationError: status.HTTP_502_BAD_GATEWAY,
}


def register_exception_handlers(app: FastAPI) -> None:
    """Wire domain exceptions to consistent JSON error responses."""

    @app.exception_handler(RagServiceError)
    async def handle_rag_service_error(request: Request, exc: RagServiceError) -> JSONResponse:
        status_code = _STATUS_BY_EXCEPTION.get(type(exc), status.HTTP_500_INTERNAL_SERVER_ERROR)
        logger.error("%s on %s: %s", type(exc).__name__, request.url.path, exc, exc_info=True)
        return JSONResponse(
            status_code=status_code,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s", request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "InternalServerError", "detail": "An unexpected error occurred."},
        )
