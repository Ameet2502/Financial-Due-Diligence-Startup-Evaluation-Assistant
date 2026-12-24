"""Text hygiene shared by uploads and questions."""

from __future__ import annotations


def clean_text(value: str) -> str:
    """Drop characters Postgres and UTF-8 cannot store: NUL and lone surrogates."""
    return value.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")
