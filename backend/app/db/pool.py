"""Postgres connection pool.

Notes for Supabase:
  * Use the Session pooler connection string (IPv4-friendly, works from
    Render and most hosts). The direct `db.<ref>.supabase.co` host is IPv6-only.
  * `prepare_threshold=None` disables server-side prepared statements so the
    same code also works through the Transaction pooler (port 6543).
  * `search_path` includes `extensions`, where Supabase installs pgvector
    (set per connection in `_configure`).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.config import Settings

logger = logging.getLogger(__name__)

_pool: ConnectionPool | None = None


def _configure(conn: psycopg.Connection) -> None:
    """Per-connection session settings, set with SQL rather than the
    `options` startup parameter (which some connection poolers reject)."""
    conn.execute("set search_path = public, extensions")
    conn.execute("set statement_timeout = '30s'")
    conn.commit()


def init_pool(settings: Settings) -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            conninfo=settings.database_url.get_secret_value(),
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
            timeout=10,  # fail fast (503) instead of holding a request thread for 30 s
            kwargs={"row_factory": dict_row, "prepare_threshold": None, "connect_timeout": 10},
            configure=_configure,
            check=ConnectionPool.check_connection,
            open=False,
            name="financerag",
        )
        _pool.open(wait=True, timeout=30)
        logger.info("database pool opened", extra={"max_size": settings.db_pool_max_size})
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def get_pool() -> ConnectionPool:
    if _pool is None:
        raise RuntimeError("Database pool is not initialised.")
    return _pool


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    """A pooled connection; commits on success, rolls back on error."""
    with get_pool().connection() as conn:
        yield conn


def ping() -> bool:
    try:
        with get_pool().connection(timeout=3) as conn:
            conn.execute("select 1")
        return True
    except Exception:  # noqa: BLE001 - health checks report, never raise
        logger.warning("database ping failed", exc_info=True)
        return False
