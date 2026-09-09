"""Parent-Document chunking: large parents for context, small children for
retrieval, tables always kept intact.

Rationale: a financial table split mid-row is useless to an LLM, and a
retrieval-sized chunk (~1000 chars) is often too little context to answer a
due-diligence question accurately. So we index small child chunks (good
recall/precision trade-off for embedding similarity) but hand the *parent*
section back to the LLM once a child wins retrieval.
"""

import logging
import uuid
from functools import lru_cache

import tiktoken

from app.ingestion.loaders import PageBlock
from app.models.domain import ChildChunk, ContentType, ParentChunk

logger = logging.getLogger(__name__)

# Chars-per-token used only if the tiktoken vocab can't be loaded (see
# `_get_tokenizer`) - a well-known rough average for English prose, good
# enough for a sizing heuristic even though it's not token-exact.
_FALLBACK_CHARS_PER_TOKEN = 4


@lru_cache(maxsize=1)
def _get_tokenizer() -> tiktoken.Encoding | None:
    """Loads the cl100k_base vocab lazily (not at import time) so a single
    slow/blocked network call can't take down the whole process. The
    Dockerfile pre-fetches this into TIKTOKEN_CACHE_DIR at build time so
    the container never needs network access for it at runtime; this
    fallback only matters when running outside that image (e.g. locally
    without the cache warmed).
    """
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # noqa: BLE001
        logger.warning(
            "Could not load the tiktoken vocab (no network + no local cache?); "
            "falling back to a character-count length heuristic for chunk sizing.",
            exc_info=True,
        )
        return None


def _token_length(text: str) -> int:
    tokenizer = _get_tokenizer()
    if tokenizer is not None:
        return len(tokenizer.encode(text))
    return len(text) // _FALLBACK_CHARS_PER_TOKEN


def _split_by_tokens(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Token-aware sliding-window split when the tokenizer is available;
    falls back to an equivalent character-based window otherwise. Simpler
    than a recursive character splitter and good enough once tables (which
    must never be split) are already carved out as their own blocks
    upstream.
    """
    tokenizer = _get_tokenizer()
    if tokenizer is None:
        char_chunk_size = chunk_size * _FALLBACK_CHARS_PER_TOKEN
        char_overlap = chunk_overlap * _FALLBACK_CHARS_PER_TOKEN
        step = max(char_chunk_size - char_overlap, 1)
        return [text[start : start + char_chunk_size] for start in range(0, len(text), step)]

    tokens = tokenizer.encode(text)
    if not tokens:
        return []

    step = max(chunk_size - chunk_overlap, 1)
    pieces: list[str] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        pieces.append(tokenizer.decode(window))
        if start + chunk_size >= len(tokens):
            break
    return pieces


class ParentChildChunker:
    """Groups consecutive page blocks into parent-sized windows, then splits
    each parent's narrative text into child chunks. Table blocks become a
    single child chunk each (never split) attached to the parent covering
    the page they were found on.
    """

    def __init__(
        self,
        parent_chunk_size: int = 4000,
        child_chunk_size: int = 1000,
        child_chunk_overlap: int = 150,
    ) -> None:
        self._parent_chunk_size = parent_chunk_size
        self._child_chunk_size = child_chunk_size
        self._child_chunk_overlap = child_chunk_overlap

    def split(self, blocks: list[PageBlock]) -> tuple[list[ParentChunk], list[ChildChunk]]:
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []

        narrative_buffer: list[PageBlock] = []
        buffered_tokens = 0

        def flush_narrative_buffer() -> None:
            if not narrative_buffer:
                return
            parent_id = str(uuid.uuid4())
            combined_text = "\n\n".join(b.text for b in narrative_buffer)
            first_block = narrative_buffer[0]
            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    source=first_block.source,
                    page_number=first_block.page_number,
                    text=combined_text,
                    content_type=ContentType.NARRATIVE,
                )
            )
            for piece in _split_by_tokens(
                combined_text, self._child_chunk_size, self._child_chunk_overlap
            ):
                children.append(
                    ChildChunk(
                        chunk_id=str(uuid.uuid4()),
                        parent_id=parent_id,
                        source=first_block.source,
                        page_number=first_block.page_number,
                        text=piece,
                        content_type=ContentType.NARRATIVE,
                    )
                )
            narrative_buffer.clear()

        for block in blocks:
            if block.content_type == ContentType.TABLE:
                # Tables get their own parent (== the table itself) so the
                # full table is always what's returned as context, and
                # their own un-split child chunk for embedding.
                flush_narrative_buffer()
                parent_id = str(uuid.uuid4())
                parents.append(
                    ParentChunk(
                        parent_id=parent_id,
                        source=block.source,
                        page_number=block.page_number,
                        text=block.text,
                        content_type=ContentType.TABLE,
                    )
                )
                children.append(
                    ChildChunk(
                        chunk_id=str(uuid.uuid4()),
                        parent_id=parent_id,
                        source=block.source,
                        page_number=block.page_number,
                        text=block.text,
                        content_type=ContentType.TABLE,
                    )
                )
                continue

            block_tokens = _token_length(block.text)
            if buffered_tokens + block_tokens > self._parent_chunk_size and narrative_buffer:
                flush_narrative_buffer()
                buffered_tokens = 0

            narrative_buffer.append(block)
            buffered_tokens += block_tokens

        flush_narrative_buffer()

        logger.info(
            "Chunked %d page blocks into %d parent chunks / %d child chunks.",
            len(blocks),
            len(parents),
            len(children),
        )
        return parents, children
