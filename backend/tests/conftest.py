"""Test fixtures.

Integration tests run against a REAL Postgres + pgvector database (the same
SQL that runs on Supabase), with fake LLM/embedding/reranker providers so no
API keys or network are needed. Set TEST_DATABASE_URL to an admin
connection string; a fresh database is created for the session.
CI provides one via a `pgvector/pgvector` service container.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import make_conninfo

from app.core.config import Settings
from app.core.ratelimit import rate_limiter
from app.db import pool as db_pool

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
ADMIN_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres@localhost:5433/postgres")

USER_A = uuid.UUID("00000000-0000-0000-0000-00000000000a")
USER_B = uuid.UUID("00000000-0000-0000-0000-00000000000b")


def _db_available() -> bool:
    try:
        with psycopg.connect(ADMIN_URL, connect_timeout=3):
            return True
    except psycopg.Error:
        return False


requires_db = pytest.mark.skipif(not _db_available(), reason="TEST_DATABASE_URL not reachable")


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    if not _db_available():
        pytest.skip("TEST_DATABASE_URL not reachable")
    name = f"financerag_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(f'create database "{name}"')
    url = make_conninfo(ADMIN_URL, dbname=name)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute((ROOT / "scripts" / "local_auth_shim.sql").read_text())
        for migration in sorted((ROOT / "supabase" / "migrations").glob("*.sql")):
            conn.execute(migration.read_text())
        conn.execute("insert into auth.users (id, email) values (%s, 'a@test'), (%s, 'b@test')",
                     (USER_A, USER_B))
    yield url
    db_pool.close_pool()
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(f'drop database if exists "{name}" with (force)')


def make_settings(database_url: str, tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "environment": "test",
        "database_url": database_url,
        "auth_disabled": True,
        "storage_backend": "local",
        "local_storage_dir": str(tmp_path / "storage"),
        "llm_provider": "fake",
        "embedding_provider": "fake",
        "reranker_provider": "fake",
        "web_search_provider": "fake",
        "worker_enabled": False,
        "worker_retry_backoff_seconds": 0,
        "supabase_url": "",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


@pytest.fixture
def clean_db(database_url: str) -> Iterator[str]:
    yield database_url
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("truncate public.documents, public.query_log cascade")
    rate_limiter.reset()


@pytest.fixture
def settings(clean_db: str, tmp_path: Path) -> Settings:
    return make_settings(clean_db, tmp_path)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    from app.main import create_app

    db_pool.close_pool()
    with TestClient(create_app(settings)) as c:
        yield c
    db_pool.close_pool()


@pytest.fixture
def memo_pdf() -> bytes:
    return (FIXTURES / "sample_startup_memo.pdf").read_bytes()


def run_worker(client: TestClient) -> int:
    """Process every queued job synchronously; returns how many ran."""
    from app.services.worker import IngestionWorker

    services = client.app.state.services
    worker = services.worker or IngestionWorker(services.settings, services.ingestion)
    count = 0
    while worker.run_once():
        count += 1
    return count
