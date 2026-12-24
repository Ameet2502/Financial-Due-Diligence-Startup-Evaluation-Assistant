"""Fast unit tests: no database, no network."""

from __future__ import annotations

import uuid

import pymupdf
import pytest

from app.core.config import Settings, normalize_database_url
from app.core.errors import PayloadTooLargeError, RateLimitedError, UnsupportedFileError
from app.core.ratelimit import RateLimiter
from app.ingestion.chunking import ParentChildChunker
from app.ingestion.pdf import extract_blocks, sanitize_filename, validate_pdf
from app.llm.tokens import count_tokens
from app.models import ContentType, PageBlock, SearchHit
from app.retrieval.context import build_document_sources
from app.retrieval.keyword import build_keyword_query

# ----------------------------------------------------------------------------- config


def test_production_rejects_unsafe_settings() -> None:
    with pytest.raises(ValueError, match="AUTH_DISABLED must be false"):
        Settings(_env_file=None, environment="production", auth_disabled=True, storage_backend="local",
                 llm_api_key="k")
    with pytest.raises(ValueError, match="Fake providers"):
        Settings(_env_file=None, environment="production", supabase_url="https://x.supabase.co",
                 supabase_secret_key="s", llm_provider="fake", embedding_provider="fake")


def test_missing_llm_key_is_reported() -> None:
    with pytest.raises(ValueError, match="LLM_API_KEY is required"):
        Settings(_env_file=None, auth_disabled=True, storage_backend="local", llm_api_key="")


# ----------------------------------------------------------------------------- pdf validation


def _pdf(pages: int = 1, text: str = "Revenue was $8.4 million.") -> bytes:
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page().insert_text((72, 72), text)
    return doc.tobytes()


def test_validate_pdf_accepts_real_pdf() -> None:
    assert validate_pdf(_pdf(3), max_bytes=10_000_000, max_pages=10) == 3


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (b"", UnsupportedFileError),
        (b"MZ\x90\x00 not a pdf at all" * 10, UnsupportedFileError),
        (b"%PDF-1.7 garbage that is not a real document", UnsupportedFileError),
    ],
)
def test_validate_pdf_rejects_bad_content(content: bytes, error: type[Exception]) -> None:
    with pytest.raises(error):
        validate_pdf(content, max_bytes=10_000_000, max_pages=10)


def test_validate_pdf_limits() -> None:
    with pytest.raises(PayloadTooLargeError):
        validate_pdf(_pdf(1), max_bytes=100, max_pages=10)
    with pytest.raises(PayloadTooLargeError, match="pages"):
        validate_pdf(_pdf(5), max_bytes=10_000_000, max_pages=2)


def test_validate_pdf_rejects_encrypted() -> None:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret")
    encrypted = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    with pytest.raises(UnsupportedFileError, match="Password"):
        validate_pdf(encrypted, max_bytes=10_000_000, max_pages=10)


def test_extract_text_and_tables_from_fixture(memo_pdf: bytes) -> None:
    blocks, pages = extract_blocks(memo_pdf)
    assert pages == 2
    tables = [b for b in blocks if b.content_type == ContentType.TABLE]
    assert tables and "Founders (combined) | 42%" in tables[0].text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("../../etc/passwd", "passwd.pdf"), ("C:\\x\\report.PDF", "report.PDF"), (None, "document.pdf"),
     ("deal<script>.pdf", "deal_script_.pdf")],
)
def test_sanitize_filename(raw: str | None, expected: str) -> None:
    assert sanitize_filename(raw) == expected


# ----------------------------------------------------------------------------- chunking


def test_children_respect_limits_and_single_page() -> None:
    long_text = " ".join(f"word{i}" for i in range(3000))
    blocks = [PageBlock(1, long_text, ContentType.NARRATIVE), PageBlock(2, "Short page two.", ContentType.NARRATIVE)]
    chunker = ParentChildChunker(child_tokens=120, child_overlap=20, parent_tokens=500)
    parents, children = chunker.split(blocks)
    assert all(c.token_count <= 120 for c in children)
    assert all(c.page_start == c.page_end for c in children)
    assert all(p.token_count <= 520 for p in parents)
    parent_ids = {p.id for p in parents}
    assert all(c.parent_id in parent_ids for c in children)
    assert parents[-1].page_end == 2


def test_tables_split_by_rows_with_header_repeated() -> None:
    rows = ["Metric | FY2024 | FY2025"] + [f"Line item {i} | {i * 10} | {i * 12}" for i in range(200)]
    block = PageBlock(4, "\n".join(rows), ContentType.TABLE)
    parents, children = ParentChildChunker(child_tokens=100, child_overlap=10, parent_tokens=400).split([block])
    assert len(children) > 1
    for chunk in parents + children:
        assert chunk.content.startswith("Metric | FY2024 | FY2025")
        assert chunk.content_type == ContentType.TABLE
        assert chunk.page_start == 4
    body_rows = [r for c in children for r in c.content.split("\n")[1:]]
    assert len(body_rows) == 200  # every row kept exactly once, none cut


def test_chunker_rejects_bad_config() -> None:
    with pytest.raises(ValueError):
        ParentChildChunker(child_tokens=100, child_overlap=100, parent_tokens=400)


# ----------------------------------------------------------------------------- keyword query


def test_keyword_query_is_or_of_safe_terms() -> None:
    assert build_keyword_query("What is the monthly cash burn rate?") == "monthly | cash | burn | rate"


def test_keyword_query_strips_tsquery_syntax() -> None:
    q = build_keyword_query("revenue' & !(drop) | :* <-> 2025")
    assert set(q.split(" | ")) == {"revenue", "drop", "2025"}
    assert build_keyword_query("?!") == ""


# ----------------------------------------------------------------------------- context building


def _hit(parent: uuid.UUID, text: str = "child", score: float = 1.0) -> SearchHit:
    return SearchHit(uuid.uuid4(), parent, uuid.uuid4(), "memo.pdf", text, "narrative", 1, 1, 1, 1, 0.01, score)


def test_context_dedupes_parents_and_numbers_sources() -> None:
    p1, p2 = uuid.uuid4(), uuid.uuid4()
    parents = {
        p1: {"content": "Parent one text.", "page_start": 1, "page_end": 2},
        p2: {"content": "Parent two text.", "page_start": 3, "page_end": 3},
    }
    sources = build_document_sources([_hit(p1), _hit(p1), _hit(p2)], parents, max_tokens=1000)
    assert [s.number for s in sources] == [1, 2]
    assert len(sources[0].chunk_ids) == 2
    assert sources[0].label() == "[1] memo.pdf, pp.1-2"
    assert sources[1].label() == "[2] memo.pdf, p.3"


def test_context_respects_token_budget() -> None:
    p1, p2 = uuid.uuid4(), uuid.uuid4()
    big = "number " * 3000
    parents = {p1: {"content": big, "page_start": 1, "page_end": 1},
               p2: {"content": big, "page_start": 2, "page_end": 2}}
    sources = build_document_sources([_hit(p1), _hit(p2)], parents, max_tokens=500)
    assert len(sources) == 1
    assert count_tokens(sources[0].content) <= 510


# ----------------------------------------------------------------------------- rate limiting


def test_rate_limiter_blocks_then_reports_retry_after() -> None:
    limiter = RateLimiter()
    for _ in range(3):
        limiter.check("u", 3, 60)
    with pytest.raises(RateLimitedError) as exc:
        limiter.check("u", 3, 60)
    assert 0 < exc.value.retry_after <= 60
    limiter.check("other-user", 3, 60)  # limits are per key


# ----------------------------------------------------------------------------- providers + storage


def test_embedding_dimension_mismatch_fails_fast() -> None:
    from app.llm.embeddings import FakeEmbeddings

    provider = FakeEmbeddings(dim=64, batch_size=8)
    provider.dim = 768  # pretend the model returns 64 while the DB expects 768
    provider._embed = lambda texts, is_query: [[0.1] * 64 for _ in texts]  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="768"):
        provider.check_dimension()


def test_local_storage_blocks_path_traversal(tmp_path) -> None:  # noqa: ANN001
    from app.services.storage import LocalStorage

    store = LocalStorage(str(tmp_path / "root"))
    store.put("user/doc.pdf", b"%PDF-1.4")
    assert store.get("user/doc.pdf") == b"%PDF-1.4"
    with pytest.raises(ValueError):
        store.put("../escape.pdf", b"x")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # @ and other URL characters inside the password are encoded once
        (
            "postgresql://postgres.ref:p@ss/w#rd?x@aws-0-ap-south-1.pooler.supabase.com:5432/postgres",
            "postgresql://postgres.ref:p%40ss%2Fw%23rd%3Fx@aws-0-ap-south-1.pooler.supabase.com:5432/postgres",
        ),
        # already-encoded passwords are left as they are
        (
            "postgresql://postgres.ref:p%40ss@host:5432/postgres",
            "postgresql://postgres.ref:p%40ss@host:5432/postgres",
        ),
        # plain passwords and URLs without credentials are unchanged
        ("postgresql://postgres:postgres@localhost:5432/postgres", "postgresql://postgres:postgres@localhost:5432/postgres"),
        ("postgresql:///postgres?host=/tmp", "postgresql:///postgres?host=/tmp"),
    ],
)
def test_database_url_credentials_are_encoded(raw: str, expected: str, tmp_path) -> None:
    from tests.conftest import make_settings

    assert normalize_database_url(raw) == expected
    assert make_settings(raw, tmp_path).database_url.get_secret_value() == expected
