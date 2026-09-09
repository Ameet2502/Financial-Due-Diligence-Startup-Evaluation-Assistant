"""Arize Phoenix / OpenTelemetry tracing setup.

Instruments LangChain (and therefore the Ollama + retrieval calls made
through it) so every LLM call and retrieval step shows up in Phoenix with
latency, token counts, and inputs/outputs.
"""

import logging

from app.core.config import Settings

logger = logging.getLogger(__name__)


def init_observability(settings: Settings) -> None:
    """Register the OTLP exporter pointed at the Phoenix collector and
    instrument LangChain. No-ops (with a log line) if tracing is disabled
    or the dependencies aren't installed, so the app never fails to start
    because observability is unavailable.
    """
    if not settings.enable_tracing:
        logger.info("Tracing disabled (ENABLE_TRACING=false); skipping Phoenix setup.")
        return

    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor
        from phoenix.otel import register

        tracer_provider = register(
            project_name="financial-dd-rag",
            endpoint=settings.phoenix_collector_endpoint,
        )
        LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
        logger.info(
            "Phoenix tracing initialized (endpoint=%s).",
            settings.phoenix_collector_endpoint,
        )
    except Exception:  # noqa: BLE001 - tracing must never block startup
        logger.warning(
            "Failed to initialize Phoenix tracing; continuing without it.",
            exc_info=True,
        )
