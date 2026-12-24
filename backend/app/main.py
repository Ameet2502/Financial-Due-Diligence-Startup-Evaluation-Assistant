"""FastAPI application: wiring, middleware and lifecycle.

Startup order: config validated -> logging -> DB pool -> providers built and
checked (embedding size must match the DB) -> background worker started.
Shutdown stops the worker cleanly and closes the pool.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anyio.to_thread
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.deps import Services
from app.api.routes import api_router, health_router
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import request_id_var, setup_logging, user_id_var
from app.db.pool import close_pool, init_pool
from app.llm.chat import build_chat_model
from app.llm.embeddings import build_embedding_provider
from app.retrieval.reranker import build_reranker
from app.services.ingestion import IngestionService
from app.services.query import QueryService
from app.services.storage import build_storage
from app.services.websearch import build_web_search
from app.services.worker import IngestionWorker

logger = logging.getLogger(__name__)


def build_services(settings: Settings) -> Services:
    storage = build_storage(settings)
    embeddings = build_embedding_provider(settings)
    embeddings.check_dimension()
    reranker = build_reranker(settings)
    chat = build_chat_model(settings)
    web = build_web_search(settings)
    ingestion = IngestionService(settings, storage, embeddings)
    query = QueryService(settings, embeddings, reranker, chat, web)
    services = Services(settings, storage, embeddings, reranker, chat, web, ingestion, query)
    services.llm_ok = _probe_llm(chat)
    return services


def _probe_llm(chat) -> bool:  # type: ignore[no-untyped-def]
    """One tiny call at startup so a wrong model name or key shows up in the
    logs and on /readyz immediately, instead of on the first user question.
    Does not stop startup (a provider blip should not crash-loop the API)."""
    try:
        chat.complete([{"role": "user", "content": "Reply with OK."}], max_tokens=5)
        return True
    except Exception:  # noqa: BLE001
        logger.error("LLM startup check failed: check LLM_MODEL, LLM_BASE_URL and LLM_API_KEY", exc_info=True)
        return False


def _init_sentry(settings: Settings) -> None:
    dsn = settings.sentry_dsn.get_secret_value()
    if dsn:
        import sentry_sdk

        sentry_sdk.init(dsn=dsn, environment=settings.environment, traces_sample_rate=0.1,
                        send_default_pii=False)


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)
    _init_sentry(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        anyio.to_thread.current_default_thread_limiter().total_tokens = settings.request_threads
        init_pool(settings)
        svc = services or build_services(settings)
        if settings.worker_enabled and svc.worker is None:
            svc.worker = IngestionWorker(settings, svc.ingestion)
            svc.worker.start()
        app.state.services = svc
        logger.info("startup complete", extra={"environment": settings.environment,
                                                "reranker": svc.reranker.name, "llm": svc.chat.model})
        yield
        if svc.worker is not None:
            svc.worker.stop()
        close_pool()
        logger.info("shutdown complete")

    app = FastAPI(
        title="FinanceRAG API",
        description="Financial due-diligence Q&A over your documents, with cited answers.",
        version="2.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    register_exception_handlers(app)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request_id_var.set(rid[:64])
        user_id_var.set("-")
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id_var.get()
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path not in ("/healthz", "/readyz"):
            logger.info("request", extra={"method": request.method, "path": request.url.path,
                                           "status": response.status_code,
                                           "ms": round((time.perf_counter() - started) * 1000, 1)})
        return response

    app.include_router(health_router)
    app.include_router(api_router)
    return app


def app_factory() -> FastAPI:  # used by uvicorn --factory
    return create_app()
