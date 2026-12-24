"""Domain errors and their HTTP mapping.

Services raise these and never know about HTTP. One handler turns them into
consistent JSON (`{"error": ..., "detail": ..., "request_id": ...}`), and
unexpected exceptions never leak internals to the client.
"""

from __future__ import annotations

import logging

import psycopg
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import request_id_var

logger = logging.getLogger(__name__)


class AppError(Exception):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    code = "internal_error"

    def __init__(self, detail: str = "") -> None:
        super().__init__(detail)
        self.detail = detail or self.__class__.__name__


class BadRequestError(AppError):
    status_code = status.HTTP_400_BAD_REQUEST
    code = "bad_request"


class UnauthorizedError(AppError):
    status_code = status.HTTP_401_UNAUTHORIZED
    code = "unauthorized"


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    code = "not_found"


class PayloadTooLargeError(AppError):
    status_code = status.HTTP_413_CONTENT_TOO_LARGE
    code = "payload_too_large"


class UnsupportedFileError(AppError):
    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    code = "unsupported_file"


class RateLimitedError(AppError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    code = "rate_limited"

    def __init__(self, detail: str, retry_after: int) -> None:
        super().__init__(detail)
        self.retry_after = retry_after


class DocumentProcessingError(AppError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "document_processing_failed"


class UpstreamError(AppError):
    """An external dependency (LLM, embeddings, storage, search) failed."""

    status_code = status.HTTP_502_BAD_GATEWAY
    code = "upstream_error"


AI_LIMIT_DETAIL = "The AI provider's usage limit was reached. Please wait a minute and try again."


class ServiceUnavailableError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "service_unavailable"


def _body(code: str, detail: str) -> dict[str, str]:
    return {"error": code, "detail": detail, "request_id": request_id_var.get()}


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        log = logger.warning if exc.status_code < 500 else logger.error
        log("request failed", extra={"error": exc.code, "detail": exc.detail, "path": request.url.path})
        headers = {}
        if isinstance(exc, RateLimitedError):
            headers["Retry-After"] = str(exc.retry_after)
        return JSONResponse(status_code=exc.status_code, content=_body(exc.code, exc.detail), headers=headers)

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Never echo the input back: it can be large, or contain characters
        # that cannot be encoded (which would turn a 422 into a 500).
        detail = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg'].removeprefix('Value error, ')}".lstrip(": ")
            for e in exc.errors()[:5]
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_body("invalid_request", detail.encode("utf-8", "replace").decode()),
        )

    @app.exception_handler(psycopg.OperationalError)  # includes PoolTimeout
    async def handle_database_down(request: Request, exc: psycopg.OperationalError) -> JSONResponse:
        logger.error("database unavailable", extra={"path": request.url.path, "error": type(exc).__name__})
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=_body("service_unavailable", "The database is busy or unreachable. Please try again shortly."),
            headers={"Retry-After": "5"},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled exception", extra={"path": request.url.path})
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_body("internal_error", "An unexpected error occurred."),
        )
