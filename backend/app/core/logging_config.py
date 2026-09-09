"""Central logging configuration.

Every module obtains its logger via `logging.getLogger(__name__)`; this
module owns the one call to `dictConfig` that decides format/level/handlers,
so nothing else in the codebase touches `print()`.
"""

import logging
import logging.config

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(log_level: str = "INFO") -> None:
    """Configure root + third-party loggers. Call once at process startup
    (FastAPI app startup, Streamlit app import, or evaluation script entry).
    """
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {"format": _LOG_FORMAT},
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                    "level": log_level,
                },
            },
            "root": {
                "handlers": ["console"],
                "level": log_level,
            },
            "loggers": {
                # Quiet noisy third-party libraries below WARNING unless the
                # app itself is running in DEBUG.
                "httpx": {"level": "WARNING"},
                "sentence_transformers": {"level": "WARNING"},
                "unstructured": {"level": "WARNING"},
            },
        }
    )
    logging.getLogger(__name__).info("Logging configured at level %s", log_level)
