"""All SQL lives here. Every query that touches user data is scoped by
user_id, even though RLS also exists, so one user can never read another's
documents through the backend.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

import psycopg
from psycopg import errors

from app.models import ChildChunk, ParentChunk, SearchHit

DOCUMENT_COLUMNS = (
    "id, filename, sha256, size_bytes, page_count, status, error, attempts, "
    "num_parents, num_chunks, num_tables, created_at, updated_at, storage_path"
)


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{v:.7g}" for v in values) + "]"


# --------------------------------------------------------------------------- documents


def insert_document(
    conn: psycopg.Connection,
    *,
    document_id: UUID,
    user_id: UUID,
    filename: str,
    storage_path: str,
    sha256: str,
    size_bytes: int,
) -> tuple[dict[str, Any], bool]:
    """Insert a document. Returns (row, created). If this user already
    uploaded the same file (same SHA-256), returns the existing row instead."""
    try:
        with conn.transaction():
            row = conn.execute(
                f"""insert into public.documents
                        (id, user_id, filename, storage_path, sha256, size_bytes)
                    values (%s, %s, %s, %s, %s, %s)
                    returning {DOCUMENT_COLUMNS}""",
                (document_id, user_id, filename, storage_path, sha256, size_bytes),
            ).fetchone()
        return row, True
    except errors.UniqueViolation:
        existing = conn.execute(
            f"select {DOCUMENT_COLUMNS} from public.documents where user_id = %s and sha256 = %s",
            (user_id, sha256),
        ).fetchone()
        return existing, False


def list_documents(conn: psycopg.Connection, user_id: UUID) -> list[dict[str, Any]]:
    return conn.execute(
        f"select {DOCUMENT_COLUMNS} from public.documents where user_id = %s order by created_at desc",
        (user_id,),
    ).fetchall()


def get_document(conn: psycopg.Connection, user_id: UUID, document_id: UUID) -> dict[str, Any] | None:
    return conn.execute(
        f"select {DOCUMENT_COLUMNS} from public.documents where user_id = %s and id = %s",
        (user_id, document_id),
    ).fetchone()


def delete_document(conn: psycopg.Connection, user_id: UUID, document_id: UUID) -> str | None:
    """Delete a document and (by cascade) all its chunks. Returns its storage path."""
    row = conn.execute(
        "delete from public.documents where user_id = %s and id = %s returning storage_path",
        (user_id, document_id),
    ).fetchone()
    return row["storage_path"] if row else None


def count_ready_documents(conn: psycopg.Connection, user_id: UUID) -> int:
    row = conn.execute(
        "select count(*) as n from public.documents where user_id = %s and status = 'ready'",
        (user_id,),
    ).fetchone()
    return int(row["n"])


def retry_document(conn: psycopg.Connection, user_id: UUID, document_id: UUID) -> dict[str, Any] | None:
    return conn.execute(
        f"""update public.documents
               set status = 'pending', error = null, attempts = 0, locked_at = null, available_at = now()
             where user_id = %s and id = %s and status = 'failed'
         returning {DOCUMENT_COLUMNS}""",
        (user_id, document_id),
    ).fetchone()


# --------------------------------------------------------------------------- job queue


def claim_next_job(
    conn: psycopg.Connection, *, lease_minutes: int, max_attempts: int
) -> dict[str, Any] | None:
    """Atomically claim one document to process.

    `FOR UPDATE SKIP LOCKED` lets many workers poll the same table safely:
    each row is handed to exactly one worker. A job whose worker died
    (lease expired) is picked up again, up to max_attempts times.
    """
    with conn.transaction():
        conn.execute(
            """update public.documents
                  set status = 'failed',
                      error = coalesce(error, 'Gave up after repeated processing failures.'),
                      locked_at = null
                where status = 'processing'
                  and locked_at < now() - make_interval(mins => %s)
                  and attempts >= %s""",
            (lease_minutes, max_attempts),
        )
        return conn.execute(
            f"""update public.documents d
                   set status = 'processing', locked_at = now(), attempts = d.attempts + 1
                 where d.id = (
                       select id from public.documents
                        where ((status = 'pending' and available_at <= now())
                               or (status = 'processing'
                                   and locked_at < now() - make_interval(mins => %s)))
                          and attempts < %s
                        order by created_at
                        limit 1
                        for update skip locked)
             returning d.user_id, {", ".join("d." + c.strip() for c in DOCUMENT_COLUMNS.split(","))}""",
            (lease_minutes, max_attempts),
        ).fetchone()


class LeaseLostError(Exception):
    """This worker no longer owns the job (its lease expired and another
    worker re-claimed it, or the document was deleted)."""


def touch_job(conn: psycopg.Connection, document_id: UUID, attempt: int) -> None:
    """Heartbeat: extend the lease while a long job is still running."""
    cur = conn.execute(
        """update public.documents set locked_at = now()
            where id = %s and status = 'processing' and attempts = %s""",
        (document_id, attempt),
    )
    if cur.rowcount == 0:
        raise LeaseLostError(str(document_id))


def save_chunks(
    conn: psycopg.Connection,
    *,
    document_id: UUID,
    user_id: UUID,
    attempt: int,
    parents: list[ParentChunk],
    children: list[ChildChunk],
    page_count: int,
) -> None:
    """Replace a document's chunks in one transaction (safe to retry).
    Only commits if this worker still owns the job (same attempt number)."""
    with conn.transaction():
        owned = conn.execute(
            """select 1 from public.documents
                where id = %s and status = 'processing' and attempts = %s for update""",
            (document_id, attempt),
        ).fetchone()
        if owned is None:
            raise LeaseLostError(str(document_id))
        conn.execute("delete from public.parent_chunks where document_id = %s", (document_id,))
        with conn.cursor() as cur:
            cur.executemany(
                """insert into public.parent_chunks
                       (id, document_id, user_id, content, content_type, page_start, page_end, token_count)
                   values (%s, %s, %s, %s, %s, %s, %s, %s)""",
                [
                    (p.id, document_id, user_id, p.content, p.content_type.value,
                     p.page_start, p.page_end, p.token_count)
                    for p in parents
                ],
            )
            cur.executemany(
                """insert into public.chunks
                       (id, document_id, parent_id, user_id, content, content_type,
                        page_start, page_end, token_count, embedding)
                   values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::extensions.vector)""",
                [
                    (c.id, document_id, c.parent_id, user_id, c.content, c.content_type.value,
                     c.page_start, c.page_end, c.token_count, vector_literal(c.embedding or []))
                    for c in children
                ],
            )
        conn.execute(
            """update public.documents
                  set status = 'ready', error = null, locked_at = null, page_count = %s,
                      num_parents = %s, num_chunks = %s,
                      num_tables = %s
                where id = %s""",
            (
                page_count,
                len(parents),
                len(children),
                sum(1 for p in parents if p.content_type.value == "table"),
                document_id,
            ),
        )


def mark_failed(
    conn: psycopg.Connection,
    document_id: UUID,
    *,
    attempt: int,
    max_attempts: int,
    retryable: bool,
    error: str,
    final_error: str,
    backoff_seconds: float,
) -> None:
    """Record a failure, only if this worker still owns the job.

    Retryable errors go back to the queue after an exponential backoff
    (base * 2^(attempt-1)), so a rate-limited API gets time to recover;
    after max_attempts, or for permanent errors (bad PDF), the document is
    marked failed with a readable reason."""
    give_up = (not retryable) or attempt >= max_attempts
    conn.execute(
        """update public.documents
              set status = case when %s then 'failed' else 'pending' end,
                  error = %s,
                  locked_at = null,
                  available_at = now() + make_interval(secs => %s)
            where id = %s and status = 'processing' and attempts = %s""",
        (
            give_up,
            (final_error if give_up and retryable else error)[:1000],
            0 if give_up else backoff_seconds * (2 ** (attempt - 1)),
            document_id,
            attempt,
        ),
    )


# --------------------------------------------------------------------------- retrieval


def hybrid_search(
    conn: psycopg.Connection,
    *,
    user_id: UUID,
    query_embedding: list[float],
    keyword_query: str,
    match_count: int,
    document_ids: list[UUID] | None,
    semantic_weight: float,
    keyword_weight: float,
    rrf_k: int,
) -> list[SearchHit]:
    rows = conn.execute(
        """select * from public.hybrid_search(
               %s, %s::extensions.vector, %s, %s, %s::uuid[], %s, %s, %s)""",
        (
            user_id,
            vector_literal(query_embedding),
            keyword_query or None,
            match_count,
            document_ids or None,
            semantic_weight,
            keyword_weight,
            rrf_k,
        ),
    ).fetchall()
    return [
        SearchHit(
            chunk_id=r["chunk_id"],
            parent_id=r["parent_id"],
            document_id=r["document_id"],
            filename=r["filename"],
            content=r["content"],
            content_type=r["content_type"],
            page_start=r["page_start"],
            page_end=r["page_end"],
            dense_rank=r["dense_rank"],
            keyword_rank=r["keyword_rank"],
            rrf_score=float(r["rrf_score"]),
        )
        for r in rows
    ]


def get_parents(conn: psycopg.Connection, user_id: UUID, parent_ids: list[UUID]) -> dict[UUID, dict[str, Any]]:
    if not parent_ids:
        return {}
    rows = conn.execute(
        """select id, content, content_type, page_start, page_end, token_count
             from public.parent_chunks
            where user_id = %s and id = any(%s::uuid[])""",
        (user_id, parent_ids),
    ).fetchall()
    return {r["id"]: r for r in rows}


def log_query(
    conn: psycopg.Connection,
    *,
    user_id: UUID,
    question: str,
    rewritten: str | None,
    answer: str | None,
    sources: list[dict[str, Any]],
    timings_ms: dict[str, float],
    used_web: bool,
    model: str,
    status: str,
) -> None:
    conn.execute(
        """insert into public.query_log
               (user_id, question, rewritten, answer, sources, timings_ms, used_web, model, status)
           values (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s)""",
        (
            user_id,
            question,
            rewritten,
            answer,
            json.dumps(sources, default=str),
            json.dumps(timings_ms),
            used_web,
            model,
            status,
        ),
    )
