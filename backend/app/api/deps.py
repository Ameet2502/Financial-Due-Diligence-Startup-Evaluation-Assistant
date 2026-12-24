"""Shared service container, built once at startup (no request ever reloads
a model or reopens a client)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from fastapi import Request

from app.core.config import Settings
from app.llm.chat import ChatModel
from app.llm.embeddings import EmbeddingProvider
from app.retrieval.reranker import Reranker
from app.services.ingestion import IngestionService
from app.services.query import QueryService
from app.services.storage import FileStorage
from app.services.websearch import WebSearch
from app.services.worker import IngestionWorker


@dataclass
class Services:
    settings: Settings
    storage: FileStorage
    embeddings: EmbeddingProvider
    reranker: Reranker
    chat: ChatModel
    web: WebSearch
    ingestion: IngestionService
    query: QueryService
    worker: IngestionWorker | None = None
    llm_ok: bool | None = None  # result of the startup probe of the chat model
    upload_slots: threading.BoundedSemaphore = field(init=False)

    def __post_init__(self) -> None:
        self.upload_slots = threading.BoundedSemaphore(self.settings.max_concurrent_uploads)


def get_services(request: Request) -> Services:
    return request.app.state.services
