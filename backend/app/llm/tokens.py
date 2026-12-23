"""Token counting and splitting.

Uses tiktoken's cl100k_base as a model-agnostic approximation (exact counts
differ slightly per model; all limits here keep a safety margin). The
Docker image pre-downloads the vocabulary so production never needs network
for it; without it, a 4-characters-per-token estimate is used.
"""

from __future__ import annotations

import logging
from functools import lru_cache

logger = logging.getLogger(__name__)
_CHARS_PER_TOKEN = 4


@lru_cache(maxsize=1)
def _encoder():  # type: ignore[no-untyped-def]
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # noqa: BLE001
        logger.warning("tiktoken vocabulary unavailable; using character estimate")
        return None


def count_tokens(text: str) -> int:
    enc = _encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return max(1, len(text) // _CHARS_PER_TOKEN) if text else 0


def split_tokens(text: str, max_tokens: int, overlap: int) -> list[str]:
    """Sliding-window split into pieces of at most max_tokens."""
    if not text.strip():
        return []
    step = max(max_tokens - overlap, 1)
    enc = _encoder()
    if enc is None:
        size, stride = max_tokens * _CHARS_PER_TOKEN, step * _CHARS_PER_TOKEN
        pieces = []
        for start in range(0, len(text), stride):
            pieces.append(text[start : start + size])
            if start + size >= len(text):
                break
        return [p for p in pieces if p.strip()]
    tokens = enc.encode(text, disallowed_special=())
    pieces = []
    for start in range(0, len(tokens), step):
        pieces.append(enc.decode(tokens[start : start + max_tokens]))
        if start + max_tokens >= len(tokens):
            break
    return [p for p in pieces if p.strip()]


def truncate_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    enc = _encoder()
    if enc is None:
        return text[: max_tokens * _CHARS_PER_TOKEN]
    tokens = enc.encode(text, disallowed_special=())
    return text if len(tokens) <= max_tokens else enc.decode(tokens[:max_tokens])
