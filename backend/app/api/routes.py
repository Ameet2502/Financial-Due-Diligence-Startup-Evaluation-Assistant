"""HTTP routes. Endpoints are plain `def` on purpose: they do blocking I/O
(database, model APIs), so FastAPI runs them in a thread pool and the event
loop stays free to serve other users concurrently."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from uuid import UUID

from fastapi import APIRouter, Depends, File, Response, UploadFile, status
from fastapi.responses import StreamingResponse

from app.api.deps import Services, get_services
from app.api.schemas import DocumentOut, QueryRequest, QueryResponse, UploadItem, UploadResponse
from app.core.auth import CurrentUser, get_current_user
from app.core.errors import (
    AppError,
    BadRequestError,
    NotFoundError,
    PayloadTooLargeError,
    RateLimitedError,
    ServiceUnavailableError,
    UpstreamError,
)
from app.core.ratelimit import rate_limiter
from app.db import pool
from app.db import repository as repo
from app.services.query import QueryInput

logger = logging.getLogger(__name__)

health_router = APIRouter(tags=["health"])
api_router = APIRouter(prefix="/api/v1")


# --------------------------------------------------------------------------- health


@health_router.get("/healthz")
async def liveness() -> dict[str, str]:
    """Process is up. Used by the platform to restart a dead container.

    `async` on purpose: it runs on the event loop, so it still answers when
    every request thread is waiting on a slow model API. As a plain `def` it
    would time out then, and the platform would restart a healthy server."""
    return {"status": "ok"}


@health_router.get("/readyz")
def readiness(response: Response, services: Services = Depends(get_services)) -> dict[str, object]:
    """Dependencies are reachable. Reports degraded features honestly."""
    db_ok = pool.ping()
    response.status_code = status.HTTP_200_OK if db_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ok" if db_ok else "unavailable",
        "database": db_ok,
        "reranker": services.reranker.name,
        "web_search": services.web.enabled,
        "llm_model": services.chat.model,
        "llm_reachable": getattr(services, "llm_ok", None),
        "worker": services.worker is not None,
    }


# --------------------------------------------------------------------------- documents


@api_router.post("/documents", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED,
                 tags=["documents"])
def upload_documents(
    files: list[UploadFile] = File(...),
    user: CurrentUser = Depends(get_current_user),
    services: Services = Depends(get_services),
) -> UploadResponse:
    s = services.settings
    if len(files) > s.max_files_per_request:
        raise BadRequestError(f"Upload at most {s.max_files_per_request} files at a time.")
    max_bytes = s.max_upload_mb * 1024 * 1024
    for _ in files:  # check the limit for the whole batch before storing anything
        rate_limiter.check(f"upload:{user.id}", s.rate_limit_uploads_per_hour, 3600)
    items: list[UploadItem] = []
    for upload in files:
        name = upload.filename or "document.pdf"
        slot = services.upload_slots
        if not slot.acquire(timeout=60):  # one file in memory at a time; the rest wait on disk
            raise ServiceUnavailableError("The server is busy with other uploads. Please try again in a minute.")
        try:
            content = upload.file.read(max_bytes + 1)
            if len(content) > max_bytes:
                raise PayloadTooLargeError(f"File is larger than the {s.max_upload_mb} MB limit.")
            result = services.ingestion.accept_upload(user.id, name, content)
            del content
            items.append(UploadItem(filename=name, document=DocumentOut(**result.document),
                                    duplicate=not result.created))
        except (UpstreamError, RateLimitedError):
            raise  # infrastructure problem or limit: fail the whole request
        except AppError as exc:
            items.append(UploadItem(filename=name, error=exc.detail))  # bad file: report per item
        finally:
            slot.release()
            upload.file.close()
    return UploadResponse(items=items)


@api_router.get("/documents", response_model=list[DocumentOut], tags=["documents"])
def list_documents(user: CurrentUser = Depends(get_current_user)) -> list[DocumentOut]:
    with pool.connection() as conn:
        return [DocumentOut(**row) for row in repo.list_documents(conn, user.id)]


@api_router.get("/documents/{document_id}", response_model=DocumentOut, tags=["documents"])
def get_document(document_id: UUID, user: CurrentUser = Depends(get_current_user)) -> DocumentOut:
    with pool.connection() as conn:
        row = repo.get_document(conn, user.id, document_id)
    if row is None:
        raise NotFoundError("Document not found.")
    return DocumentOut(**row)


@api_router.post("/documents/{document_id}/retry", response_model=DocumentOut, tags=["documents"])
def retry_document(document_id: UUID, user: CurrentUser = Depends(get_current_user)) -> DocumentOut:
    with pool.connection() as conn:
        row = repo.retry_document(conn, user.id, document_id)
    if row is None:
        raise NotFoundError("No failed document with that id.")
    return DocumentOut(**row)


@api_router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["documents"])
def delete_document(
    document_id: UUID,
    user: CurrentUser = Depends(get_current_user),
    services: Services = Depends(get_services),
) -> Response:
    with pool.connection() as conn:
        storage_path = repo.delete_document(conn, user.id, document_id)
    if storage_path is None:
        raise NotFoundError("Document not found.")
    services.storage.delete(storage_path)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------------- query


def _to_input(body: QueryRequest, user: CurrentUser) -> QueryInput:
    return QueryInput(
        user_id=user.id,
        question=body.question,
        history=[m.model_dump() for m in body.history],
        document_ids=body.document_ids,
        use_web=body.use_web,
        top_k=body.top_k,
    )


@api_router.post("/query", response_model=QueryResponse, tags=["query"])
def query(
    body: QueryRequest,
    user: CurrentUser = Depends(get_current_user),
    services: Services = Depends(get_services),
) -> QueryResponse:
    rate_limiter.check(f"query:{user.id}", services.settings.rate_limit_queries_per_minute, 60)
    return QueryResponse(**services.query.answer(_to_input(body, user)))


@api_router.post("/query/stream", tags=["query"])
def query_stream(
    body: QueryRequest,
    user: CurrentUser = Depends(get_current_user),
    services: Services = Depends(get_services),
) -> StreamingResponse:
    """Server-Sent Events: `meta`, `sources`, many `token`, then `done` or `error`."""
    rate_limiter.check(f"query:{user.id}", services.settings.rate_limit_queries_per_minute, 60)
    events = services.query.stream(_to_input(body, user))

    def sse() -> Iterator[str]:
        for event in events:
            yield f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(
        sse(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
