"""Document upload + ingestion-pipeline triggering."""

import logging

from fastapi import APIRouter, Depends, UploadFile

from app.api.deps import get_ingestion_service, get_settings_dep
from app.core.config import Settings
from app.models.schemas import IngestedFileSummary, IngestionResponse
from app.services.ingestion_service import IngestionService
from app.utils.file_utils import save_upload

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("", response_model=IngestionResponse)
async def ingest_documents(
    files: list[UploadFile],
    settings: Settings = Depends(get_settings_dep),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> IngestionResponse:
    summaries: list[IngestedFileSummary] = []
    total_indexed = 0

    for upload in files:
        content = await upload.read()
        try:
            saved_path = save_upload(content, upload.filename or "upload.pdf", settings.upload_dir)
        except ValueError as exc:
            summaries.append(
                IngestedFileSummary(
                    filename=upload.filename or "unknown",
                    num_parent_chunks=0,
                    num_child_chunks=0,
                    num_tables_detected=0,
                    errors=[str(exc)],
                )
            )
            continue

        result = ingestion_service.ingest_file(saved_path, upload.filename or "upload.pdf")
        summaries.append(
            IngestedFileSummary(
                filename=result.source,
                num_parent_chunks=result.num_parent_chunks,
                num_child_chunks=result.num_child_chunks,
                num_tables_detected=result.num_tables_detected,
                errors=result.errors,
            )
        )
        total_indexed += result.num_child_chunks

    logger.info(
        "Ingestion request processed %d files, %d chunks indexed.", len(files), total_indexed
    )
    return IngestionResponse(files=summaries, total_child_chunks_indexed=total_indexed)
