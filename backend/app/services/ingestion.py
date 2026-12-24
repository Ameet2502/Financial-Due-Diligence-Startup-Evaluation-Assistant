"""Upload handling (fast, in the request) and document processing (slow,
in the background worker).

Upload: validate -> hash -> store file -> insert `pending` row -> return 202.
Process: download -> extract text/tables -> chunk -> embed (batched) ->
save parents + children in one transaction -> mark `ready`.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from app.core.config import Settings
from app.core.errors import AppError, DocumentProcessingError, UnsupportedFileError
from app.db import repository as repo
from app.db.pool import connection
from app.ingestion.chunking import ParentChildChunker
from app.ingestion.pdf import extract_blocks, sanitize_filename, validate_pdf
from app.llm.embeddings import EmbeddingProvider
from app.services.storage import FileStorage

logger = logging.getLogger(__name__)

PERMANENT_ERRORS = (DocumentProcessingError, UnsupportedFileError)


@dataclass
class UploadResult:
    document: dict[str, Any]
    created: bool


class IngestionService:
    def __init__(self, settings: Settings, storage: FileStorage, embeddings: EmbeddingProvider) -> None:
        self._settings = settings
        self._storage = storage
        self._embeddings = embeddings
        self._chunker = ParentChildChunker(
            child_tokens=settings.child_chunk_tokens,
            child_overlap=settings.child_chunk_overlap,
            parent_tokens=settings.parent_chunk_tokens,
        )

    # ------------------------------------------------------------------ upload

    def accept_upload(self, user_id: UUID, filename: str | None, content: bytes) -> UploadResult:
        validate_pdf(
            content,
            max_bytes=self._settings.max_upload_mb * 1024 * 1024,
            max_pages=self._settings.max_pdf_pages,
        )
        sha256 = hashlib.sha256(content).hexdigest()
        display_name = sanitize_filename(filename)

        with connection() as conn:
            existing = conn.execute(
                f"select {repo.DOCUMENT_COLUMNS} from public.documents where user_id = %s and sha256 = %s",
                (user_id, sha256),
            ).fetchone()
        if existing:
            return UploadResult(existing, created=False)

        document_id = uuid.uuid4()
        storage_path = f"{user_id}/{document_id}.pdf"
        self._storage.put(storage_path, content)
        with connection() as conn:
            row, created = repo.insert_document(
                conn,
                document_id=document_id,
                user_id=user_id,
                filename=display_name,
                storage_path=storage_path,
                sha256=sha256,
                size_bytes=len(content),
            )
        if not created:  # lost a race with an identical concurrent upload
            self._storage.delete(storage_path)
        logger.info("document accepted", extra={"document_id": str(row["id"]), "new_document": created})
        return UploadResult(row, created)

    # ------------------------------------------------------------------ processing

    def _heartbeat(self, document_id: UUID, attempt: int) -> None:
        with connection() as conn:
            repo.touch_job(conn, document_id, attempt)

    @contextmanager
    def _keep_lease(self, document_id: UUID, attempt: int) -> Iterator[None]:
        """Renew the lease in the background for as long as the job runs, so
        the lease can be short and a crashed job is retried within minutes."""
        done = threading.Event()

        def beat() -> None:
            while not done.wait(30):
                try:
                    self._heartbeat(document_id, attempt)
                except repo.LeaseLostError:
                    return  # save_chunks makes the final ownership check
                except Exception:  # noqa: BLE001 - a DB blip; try again on the next beat
                    logger.warning("lease heartbeat failed", exc_info=True)

        thread = threading.Thread(target=beat, name="lease-heartbeat", daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join(timeout=5)

    def process(self, job: dict[str, Any]) -> None:
        with self._keep_lease(job["id"], job["attempts"]):
            self._process(job)

    def _process(self, job: dict[str, Any]) -> None:
        """Process one claimed job. Records success or failure itself."""
        document_id: UUID = job["id"]
        user_id: UUID = job["user_id"]
        attempt: int = job["attempts"]
        started = time.perf_counter()
        try:
            content = self._storage.get(job["storage_path"])
            blocks, page_count = extract_blocks(content)
            del content
            parents, children = self._chunker.split(blocks)
            if not children:
                raise DocumentProcessingError("No searchable text was found in this document.")
            self._heartbeat(document_id, attempt)
            # Embed in slices, extending the lease between them so a long
            # document is never re-claimed by another worker mid-way.
            step = self._embeddings.batch_size * 4
            for start in range(0, len(children), step):
                batch = children[start : start + step]
                vectors = self._embeddings.embed_documents([c.content for c in batch])
                for child, vector in zip(batch, vectors, strict=True):
                    child.embedding = vector
                self._heartbeat(document_id, attempt)
            with connection() as conn:
                repo.save_chunks(
                    conn, document_id=document_id, user_id=user_id, attempt=attempt,
                    parents=parents, children=children, page_count=page_count,
                )
            logger.info(
                "document ready",
                extra={
                    "document_id": str(document_id),
                    "pages": page_count,
                    "parents": len(parents),
                    "chunks": len(children),
                    "seconds": round(time.perf_counter() - started, 2),
                },
            )
        except repo.LeaseLostError:
            logger.warning("job lease lost; another worker owns it now", extra={"document_id": str(document_id)})
        except Exception as exc:  # noqa: BLE001 - every failure must be recorded on the job
            permanent = isinstance(exc, PERMANENT_ERRORS)
            detail = exc.detail if isinstance(exc, AppError) else "Unexpected processing error"
            logger.error(
                "document processing failed",
                extra={"document_id": str(document_id), "permanent": permanent, "attempt": attempt},
                exc_info=not permanent,
            )
            with connection() as conn:
                repo.mark_failed(
                    conn, document_id,
                    attempt=attempt,
                    max_attempts=self._settings.worker_max_attempts,
                    retryable=not permanent,
                    error=detail if permanent else f"{detail}. Retrying automatically.",
                    final_error=f"{detail}. Gave up after {attempt} attempts; press Retry to try again.",
                    backoff_seconds=self._settings.worker_retry_backoff_seconds,
                )
