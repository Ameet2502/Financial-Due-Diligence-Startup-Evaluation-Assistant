"""PDF validation and table-aware text extraction (PyMuPDF).

Validation happens at upload time, before anything is stored:
  * real PDF content (magic bytes), not just a .pdf extension
  * size and page limits
  * not encrypted / password protected
Extraction emits one narrative block per page plus one block per detected
table, each tagged with its page number so answers can cite exact pages.
"""

from __future__ import annotations

import logging
import re

import pymupdf

from app.core.errors import DocumentProcessingError, PayloadTooLargeError, UnsupportedFileError
from app.models import ContentType, PageBlock

logger = logging.getLogger(__name__)

_PDF_MAGIC = b"%PDF-"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ ()-]+")


def sanitize_filename(name: str | None) -> str:
    """Display name only (never used as a storage path)."""
    base = (name or "document.pdf").replace("\\", "/").rsplit("/", 1)[-1]
    base = _SAFE_NAME.sub("_", base).strip(" .") or "document.pdf"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base[:200]


def validate_pdf(content: bytes, *, max_bytes: int, max_pages: int) -> int:
    """Raise a clear error if the bytes are not an acceptable PDF. Returns page count."""
    if len(content) == 0:
        raise UnsupportedFileError("The file is empty.")
    if len(content) > max_bytes:
        raise PayloadTooLargeError(f"File is larger than the {max_bytes // (1024 * 1024)} MB limit.")
    # Some generators prepend a few bytes before the header; the spec allows 1 KB.
    if _PDF_MAGIC not in content[:1024]:
        raise UnsupportedFileError("Only PDF files are supported (file content is not a PDF).")
    try:
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            if doc.needs_pass or doc.is_encrypted:
                raise UnsupportedFileError("Password-protected PDFs are not supported.")
            pages = doc.page_count
    except UnsupportedFileError:
        raise
    except Exception as exc:  # noqa: BLE001 - any parser failure means unusable file
        raise UnsupportedFileError("The PDF could not be opened (corrupt or unsupported).") from exc
    if pages == 0:
        raise UnsupportedFileError("The PDF has no pages.")
    if pages > max_pages:
        raise PayloadTooLargeError(f"The PDF has {pages} pages; the limit is {max_pages}.")
    return pages


def _table_to_text(rows: list[list[str | None]]) -> str:
    lines = []
    for row in rows:
        cells = [" ".join((cell or "").split()) for cell in row]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def extract_blocks(content: bytes) -> tuple[list[PageBlock], int]:
    """Extract narrative and table blocks. Returns (blocks, page_count)."""
    blocks: list[PageBlock] = []
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise DocumentProcessingError(f"Could not open PDF: {exc}") from exc

    with doc:
        page_count = doc.page_count
        for index, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                blocks.append(PageBlock(index, text, ContentType.NARRATIVE))
            try:
                tables = page.find_tables().tables
            except Exception:  # noqa: BLE001 - table detection is best effort
                logger.warning("table detection failed", extra={"page": index}, exc_info=True)
                tables = []
            for table in tables:
                try:
                    table_text = _table_to_text(table.extract())
                except Exception:  # noqa: BLE001
                    logger.warning("table extraction failed", extra={"page": index}, exc_info=True)
                    continue
                if table_text.strip():
                    blocks.append(PageBlock(index, table_text, ContentType.TABLE))

    if not blocks:
        raise DocumentProcessingError(
            "No text found. The PDF may be scanned images; OCR is not supported yet."
        )
    return blocks, page_count
