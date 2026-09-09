"""PDF loading with table-aware extraction for financial documents.

Uses PyMuPDF (`fitz`) rather than a hi-res `unstructured` pipeline: it needs
no extra model downloads, runs fast on CPU, and its `Page.find_tables()`
API is reliable on the ruled/gridded tables typical of SEC filings and
financial memos. Narrative text and detected tables are emitted as
separate blocks per page so the chunker (see `chunking.py`) can keep every
table intact instead of splitting it mid-row.
"""

import logging
from dataclasses import dataclass

import fitz  # PyMuPDF

from app.core.exceptions import DocumentProcessingError
from app.models.domain import ContentType

logger = logging.getLogger(__name__)


@dataclass
class PageBlock:
    """One unit of extracted content: either the narrative text of a page
    or a single detected table, always tagged with its page number so
    citations can point back to an exact location in the source PDF.
    """

    source: str
    page_number: int
    text: str
    content_type: ContentType


def _table_to_text(table_data: list[list[str | None]]) -> str:
    """Render a PyMuPDF table extraction as pipe-delimited rows so it reads
    naturally to an LLM while staying visually distinguishable from prose.
    """
    lines = []
    for row in table_data:
        cells = [cell.strip() if cell else "" for cell in row]
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def load_pdf(file_path: str, source_name: str | None = None) -> list[PageBlock]:
    """Load a single PDF into page-level narrative + table blocks.

    Args:
        file_path: Path to the PDF on disk.
        source_name: Human-readable name to store in metadata/citations
            (defaults to the file path's basename).

    Returns:
        Ordered list of PageBlock, tables interleaved after the narrative
        text of the page they were found on.

    Raises:
        DocumentProcessingError: if the file cannot be opened or parsed.
    """
    display_name = source_name or file_path.rsplit("/", maxsplit=1)[-1]
    blocks: list[PageBlock] = []

    try:
        document = fitz.open(file_path)
    except Exception as exc:  # noqa: BLE001
        raise DocumentProcessingError(f"Could not open PDF '{display_name}': {exc}") from exc

    try:
        for page_index, page in enumerate(document, start=1):
            narrative_text = page.get_text("text").strip()
            if narrative_text:
                blocks.append(
                    PageBlock(
                        source=display_name,
                        page_number=page_index,
                        text=narrative_text,
                        content_type=ContentType.NARRATIVE,
                    )
                )

            try:
                tables = page.find_tables()
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Table detection failed on %s page %d; continuing with text only.",
                    display_name,
                    page_index,
                    exc_info=True,
                )
                tables = []

            for table in tables:
                try:
                    table_text = _table_to_text(table.extract())
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "Failed to extract a detected table on %s page %d.",
                        display_name,
                        page_index,
                        exc_info=True,
                    )
                    continue
                if table_text.strip():
                    blocks.append(
                        PageBlock(
                            source=display_name,
                            page_number=page_index,
                            text=table_text,
                            content_type=ContentType.TABLE,
                        )
                    )
    finally:
        document.close()

    logger.info(
        "Loaded %s: %d page blocks (%d tables) from %d pages.",
        display_name,
        len(blocks),
        sum(1 for b in blocks if b.content_type == ContentType.TABLE),
        page_index if "page_index" in locals() else 0,
    )
    return blocks
