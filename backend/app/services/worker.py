"""Background ingestion worker.

A Postgres-backed job queue: the `documents` table itself is the queue and
jobs are claimed with `FOR UPDATE SKIP LOCKED`, so no Redis/Celery is
needed and several workers can run safely side by side. Jobs survive
restarts (a free-tier host sleeping, a deploy): anything left `pending`,
or `processing` past its lease, is picked up again.

Runs as a thread inside the API process by default (WORKER_ENABLED=true),
or standalone with `python -m app.services.worker` for a separate worker
service.
"""

from __future__ import annotations

import logging
import signal
import threading

from app.core.config import Settings, get_settings
from app.core.logging import setup_logging
from app.db import repository as repo
from app.db.pool import connection, init_pool
from app.services.ingestion import IngestionService

logger = logging.getLogger(__name__)


class IngestionWorker:
    def __init__(self, settings: Settings, service: IngestionService) -> None:
        self._settings = settings
        self._service = service
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def run_once(self) -> bool:
        """Claim and process at most one job. Returns True if a job was found."""
        with connection() as conn:
            job = repo.claim_next_job(
                conn,
                lease_minutes=self._settings.worker_lease_minutes,
                max_attempts=self._settings.worker_max_attempts,
            )
        if job is None:
            return False
        logger.info("job claimed", extra={"document_id": str(job["id"]), "attempt": job["attempts"]})
        self._service.process(job)
        return True

    def run_forever(self) -> None:
        logger.info("ingestion worker started")
        while not self._stop.is_set():
            try:
                found = self.run_once()
            except Exception:  # noqa: BLE001 - keep the loop alive (e.g. DB blip)
                logger.exception("worker loop error")
                found = False
            if not found:
                self._stop.wait(self._settings.worker_poll_seconds)
        logger.info("ingestion worker stopped")

    def start(self) -> None:
        self._thread = threading.Thread(target=self.run_forever, name="ingestion-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 30.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)


def main() -> None:  # pragma: no cover - process entrypoint
    from app.llm.embeddings import build_embedding_provider
    from app.services.storage import build_storage

    settings = get_settings()
    setup_logging(settings.log_level)
    init_pool(settings)
    embeddings = build_embedding_provider(settings)
    embeddings.check_dimension()
    worker = IngestionWorker(settings, IngestionService(settings, build_storage(settings), embeddings))
    signal.signal(signal.SIGTERM, lambda *_: worker._stop.set())
    worker.run_forever()


if __name__ == "__main__":  # pragma: no cover
    main()
