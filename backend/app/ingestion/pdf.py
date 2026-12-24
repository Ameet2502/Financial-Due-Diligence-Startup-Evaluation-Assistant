"""PDF validation and table-aware text extraction (PyMuPDF).

Validation happens at upload time, before anything is stored:
  * real PDF content (magic bytes), not just a .pdf extension
  * size and page limits
  * not encrypted / password protected
Extraction emits one narrative block per page plus one block per detected
table (ruled, or borderless with aligned columns), each tagged with its page
number so answers can cite exact pages. Tables keep the heading and units line
printed above them.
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
_NUMERIC_CELL = re.compile(
    r"^[$\u20ac\u00a3\u20b9(+\u2212-]*\s*\d[\d,.]*\s*(?:%|x|bps|m|bn|k)?\)?$|^[-\u2013\u2014]$", re.I)
_NUMERIC_TOKEN = re.compile(r"\d[\d,.]*")
_CAPTION_GAP = 60.0  # points between a table and the heading above it
_CAPTION_CHARS = 240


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


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _caption(text_blocks: list[tuple], bbox: tuple[float, float, float, float]) -> str:
    """The heading and units line printed just above a table, e.g.
    'Consolidated income statement ($ in thousands)'. Without it, a table chunk
    is only bare labels and figures, which is hard to find and easy to misread."""
    above = [b for b in text_blocks if b[3] <= bbox[1] + 3 and bbox[1] - b[3] < _CAPTION_GAP]
    lines = [" ".join(line.split()) for b in above[-2:] for line in b[4].splitlines() if line.strip()]
    return " ".join(lines)[-_CAPTION_CHARS:].strip()


def _is_financial_grid(rows: list[list[str | None]]) -> bool:
    """Guards the borderless-table detector, which also fires on ordinary prose."""
    cells = [[(c or "").strip() for c in row] for row in rows]
    if len(cells) < 3 or max(len(r) for r in cells) < 2:
        return False
    body = [c for row in cells[1:] for c in row[1:] if c]
    numeric = sum(bool(_NUMERIC_CELL.match(c)) for c in body)
    labelled = sum(bool(re.search(r"[A-Za-z]{3}", row[0])) for row in cells[1:])
    return len(body) >= 4 and numeric / len(body) >= 0.7 and labelled / (len(cells) - 1) >= 0.7


def _find_tables(page: pymupdf.Page) -> list[tuple[list[list[str | None]], tuple[float, ...], bool]]:
    """(rows, bbox, ruled). Ruled tables first; most filings print borderless
    statements, so fall back to column alignment when a page has no ruled one."""
    found = [(t.extract(), tuple(t.bbox), True) for t in page.find_tables().tables]
    if found:
        return found
    if len(_NUMERIC_TOKEN.findall(page.get_text("text"))) < 8:
        return []
    return [(rows, tuple(t.bbox), False)
            for t in page.find_tables(vertical_strategy="text", horizontal_strategy="text").tables
            if _is_financial_grid(rows := t.extract())]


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
            try:
                tables = _find_tables(page)
            except Exception:  # noqa: BLE001 - table detection is best effort
                logger.warning("table detection failed", extra={"page": index}, exc_info=True)
                tables = []
            text_blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
            page_tables: list[PageBlock] = []
            in_table: set[int] = set()
            for rows, bbox, ruled in tables:
                table_text = _table_to_text(rows)
                if not table_text.strip():
                    continue
                page_tables.append(PageBlock(index, table_text, ContentType.TABLE, _caption(text_blocks, bbox)))
                if not ruled:
                    continue  # alignment guesses can miss text, so the page keeps its own copy
                # Plain text extraction prints a table as a jumble of cells. Drop those
                # blocks, but only when every word is safely inside the table's own chunk.
                table_words = set(_words(table_text))
                for i, b in enumerate(text_blocks):
                    inside = b[1] >= bbox[1] - 3 and b[3] <= bbox[3] + 3 and b[0] >= bbox[0] - 3
                    if inside and set(_words(b[4])) <= table_words:
                        in_table.add(i)
            text = "\n".join(b[4].strip() for i, b in enumerate(text_blocks) if i not in in_table).strip()
            if text:
                blocks.append(PageBlock(index, text, ContentType.NARRATIVE))
            blocks.extend(page_tables)

    if not blocks:
        raise DocumentProcessingError(
            "No text found. The PDF may be scanned images; OCR is not supported yet."
        )
    return blocks, page_count
