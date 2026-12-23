"""End-to-end tests against real Postgres + pgvector, with fake model providers.

Covers: upload -> background processing -> hybrid search -> rerank ->
cited answer, streaming, follow-ups, dedup, user isolation, deletion,
failure handling and retries, the job queue, and database security.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.core import auth
from app.db import pool as db_pool
from app.db import repository as repo
from app.main import create_app
from tests.conftest import USER_A, USER_B, make_settings, run_worker


def _upload(client: TestClient, name: str, content: bytes) -> dict:
    resp = client.post("/api/v1/documents", files=[("files", (name, content, "application/pdf"))])
    assert resp.status_code == 202, resp.text
    return resp.json()["items"][0]


def _ready_memo(client: TestClient, memo_pdf: bytes) -> str:
    item = _upload(client, "nimbus_memo.pdf", memo_pdf)
    assert item["document"]["status"] == "pending"
    assert run_worker(client) == 1
    doc = client.get(f"/api/v1/documents/{item['document']['id']}").json()
    assert doc["status"] == "ready", doc
    return doc["id"]


# ----------------------------------------------------------------------------- happy path


def test_upload_process_and_answer_with_citations(client: TestClient, memo_pdf: bytes) -> None:
    doc_id = _ready_memo(client, memo_pdf)
    doc = client.get(f"/api/v1/documents/{doc_id}").json()
    assert doc["page_count"] == 2 and doc["num_chunks"] > 0 and doc["num_tables"] == 1

    resp = client.post("/api/v1/query", json={"question": "What is the monthly cash burn rate and runway?"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["sources"], "expected retrieved sources"
    top = body["sources"][0]
    assert top["kind"] == "document" and top["title"] == "nimbus_memo.pdf"
    assert top["page_start"] >= 1 and "burn" in top["snippet"].lower()
    assert "[1]" in body["answer"]
    assert {"embed", "search", "rerank", "generate", "total"} <= set(body["timings_ms"])


def test_table_question_retrieves_cap_table(client: TestClient, memo_pdf: bytes) -> None:
    _ready_memo(client, memo_pdf)
    body = client.post("/api/v1/query", json={"question": "Shareholder ownership percentages cap table"}).json()
    snippets = " ".join(s["snippet"] for s in body["sources"])
    assert "Founders (combined) | 42%" in snippets


def test_streaming_emits_events_in_order(client: TestClient, memo_pdf: bytes) -> None:
    _ready_memo(client, memo_pdf)
    with client.stream("POST", "/api/v1/query/stream", json={"question": "What was FY2025 revenue?"}) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]
    types = [e["type"] for e in events]
    assert types[0] == "meta" and types[1] == "sources" and types[-1] == "done"
    assert types.count("token") > 1
    assert events[-1]["answer"].startswith("According to the documents")


def test_follow_up_question_uses_history(client: TestClient, memo_pdf: bytes) -> None:
    _ready_memo(client, memo_pdf)
    body = client.post("/api/v1/query", json={
        "question": "And the gross margin?",
        "history": [{"role": "user", "content": "What was revenue?"},
                    {"role": "assistant", "content": "Revenue was $8.4 million [1]."}],
    }).json()
    assert body["rewritten_question"] == "And the gross margin?"  # fake rewriter echoes
    assert "rewrite" in body["timings_ms"]


def test_web_search_adds_numbered_web_source(client: TestClient, memo_pdf: bytes) -> None:
    _ready_memo(client, memo_pdf)
    body = client.post("/api/v1/query", json={"question": "Warehouse robotics market growth", "use_web": True}).json()
    web = [s for s in body["sources"] if s["kind"] == "web"]
    assert web and web[0]["url"] == "https://example.com/note"
    assert web[0]["number"] == len(body["sources"])


def test_no_documents_gives_clear_answer_without_llm(client: TestClient) -> None:
    body = client.post("/api/v1/query", json={"question": "What is the burn rate?"}).json()
    assert body["sources"] == []
    assert "couldn't find anything relevant" in body["answer"]
    assert "generate" not in body["timings_ms"]


def test_queries_are_audited(client: TestClient, memo_pdf: bytes, clean_db: str) -> None:
    _ready_memo(client, memo_pdf)
    client.post("/api/v1/query", json={"question": "What is the runway?"})
    with psycopg.connect(clean_db) as conn:
        row = conn.execute("select status, sources, timings_ms from public.query_log").fetchone()
    assert row[0] == "ok" and row[1] and "total" in row[2]


# ----------------------------------------------------------------------------- documents


def test_duplicate_upload_is_detected(client: TestClient, memo_pdf: bytes) -> None:
    first = _upload(client, "memo.pdf", memo_pdf)
    second = _upload(client, "memo-copy.pdf", memo_pdf)
    assert second["duplicate"] is True
    assert second["document"]["id"] == first["document"]["id"]
    assert len(client.get("/api/v1/documents").json()) == 1


def test_bad_files_are_reported_per_item(client: TestClient, memo_pdf: bytes) -> None:
    resp = client.post("/api/v1/documents", files=[
        ("files", ("notes.pdf", b"this is plain text", "application/pdf")),
        ("files", ("memo.pdf", memo_pdf, "application/pdf")),
    ])
    items = resp.json()["items"]
    assert "not a PDF" in items[0]["error"]
    assert items[1]["document"]["status"] == "pending"


def test_delete_removes_document_chunks_and_file(client: TestClient, memo_pdf: bytes, clean_db: str,
                                                  settings) -> None:
    doc_id = _ready_memo(client, memo_pdf)
    stored = list(Path(settings.local_storage_dir).rglob("*.pdf"))
    assert len(stored) == 1
    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 204
    with psycopg.connect(clean_db) as conn:
        assert conn.execute("select count(*) from public.chunks").fetchone()[0] == 0
        assert conn.execute("select count(*) from public.parent_chunks").fetchone()[0] == 0
    assert not list(Path(settings.local_storage_dir).rglob("*.pdf"))
    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 404


def test_scanned_pdf_fails_permanently_with_reason(client: TestClient) -> None:
    doc = pymupdf.open()
    doc.new_page()  # a page with no text layer, like a scanned image
    item = _upload(client, "scan.pdf", doc.tobytes())
    run_worker(client)
    result = client.get(f"/api/v1/documents/{item['document']['id']}").json()
    assert result["status"] == "failed" and "OCR" in result["error"]
    assert result["attempts"] == 1  # permanent errors are not retried


def test_transient_failures_retry_then_give_up(client: TestClient, memo_pdf: bytes) -> None:
    from app.core.errors import UpstreamError

    services = client.app.state.services
    calls = {"n": 0}

    def flaky(texts):  # noqa: ANN001
        calls["n"] += 1
        raise UpstreamError("embedding API down")

    original = services.embeddings.embed_documents
    services.embeddings.embed_documents = flaky
    try:
        item = _upload(client, "memo.pdf", memo_pdf)
        run_worker(client)
    finally:
        services.embeddings.embed_documents = original
    doc = client.get(f"/api/v1/documents/{item['document']['id']}").json()
    assert calls["n"] == services.settings.worker_max_attempts
    assert doc["status"] == "failed" and doc["attempts"] == services.settings.worker_max_attempts

    assert client.post(f"/api/v1/documents/{doc['id']}/retry").json()["status"] == "pending"
    run_worker(client)
    assert client.get(f"/api/v1/documents/{doc['id']}").json()["status"] == "ready"


# ----------------------------------------------------------------------------- isolation + security


def test_users_cannot_see_or_search_each_others_documents(clean_db: str, tmp_path: Path, memo_pdf: bytes) -> None:
    secret = "test-jwt-secret-with-enough-length-for-hs256!!"
    settings = make_settings(clean_db, tmp_path, auth_disabled=False,
                             supabase_url="https://proj.supabase.co", supabase_jwt_secret=secret)

    def token(user) -> dict[str, str]:  # noqa: ANN001
        import jwt

        claims = {"sub": str(user), "role": "authenticated", "aud": "authenticated",
                  "iss": "https://proj.supabase.co/auth/v1", "exp": int(time.time()) + 600}
        return {"Authorization": f"Bearer {jwt.encode(claims, secret, algorithm='HS256')}"}

    db_pool.close_pool()
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/v1/documents").status_code == 401
        resp = client.post("/api/v1/documents", headers=token(USER_A),
                           files=[("files", ("a.pdf", memo_pdf, "application/pdf"))])
        doc_id = resp.json()["items"][0]["document"]["id"]
        run_worker(client)

        assert len(client.get("/api/v1/documents", headers=token(USER_A)).json()) == 1
        assert client.get("/api/v1/documents", headers=token(USER_B)).json() == []
        assert client.get(f"/api/v1/documents/{doc_id}", headers=token(USER_B)).status_code == 404
        assert client.delete(f"/api/v1/documents/{doc_id}", headers=token(USER_B)).status_code == 404
        b_answer = client.post("/api/v1/query", headers=token(USER_B),
                               json={"question": "What is the burn rate?"}).json()
        assert b_answer["sources"] == []
        a_answer = client.post("/api/v1/query", headers=token(USER_A),
                               json={"question": "What is the burn rate?"}).json()
        assert a_answer["sources"]
    db_pool.close_pool()


def test_rls_and_function_permissions(client: TestClient, memo_pdf: bytes, clean_db: str) -> None:
    """Through Supabase's public Data API a user could only read their own
    rows, and could never call hybrid_search (which trusts its user id)."""
    _ready_memo(client, memo_pdf)  # owned by the demo user
    with psycopg.connect(clean_db) as conn:
        conn.execute("set role authenticated")
        conn.execute("select set_config('request.jwt.claim.sub', %s, true)", (str(USER_B),))
        assert conn.execute("select count(*) from public.chunks").fetchone()[0] == 0
        conn.execute("select set_config('request.jwt.claim.sub', %s, true)", (str(auth.DEMO_USER_ID),))
        assert conn.execute("select count(*) from public.chunks").fetchone()[0] > 0  # owner can read
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("insert into public.query_log (user_id, question) values (%s, 'x')",
                         (str(auth.DEMO_USER_ID),))  # but clients can never write
    with psycopg.connect(clean_db) as conn:
        conn.execute("set role authenticated")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select * from public.hybrid_search(%s, null, 'burn', 5)", (str(USER_B),))


def test_auth_rejects_bad_tokens(clean_db: str, tmp_path: Path) -> None:
    import jwt

    secret = "another-test-secret-long-enough-for-hs256!!"
    settings = make_settings(clean_db, tmp_path, auth_disabled=False,
                             supabase_url="https://proj.supabase.co", supabase_jwt_secret=secret)
    good = {"sub": str(USER_A), "role": "authenticated", "aud": "authenticated",
            "iss": "https://proj.supabase.co/auth/v1", "exp": int(time.time()) + 600}
    cases = {
        "expired": ({**good, "exp": int(time.time()) - 3600}, secret),
        "wrong secret": (good, "x" * 40),
        "wrong audience": ({**good, "aud": "other"}, secret),
        "anon role": ({**good, "role": "anon"}, secret),
        "wrong issuer": ({**good, "iss": "https://evil.example/auth/v1"}, secret),
    }
    db_pool.close_pool()
    with TestClient(create_app(settings)) as client:
        for name, (claims, key) in cases.items():
            hdr = {"Authorization": f"Bearer {jwt.encode(claims, key, algorithm='HS256')}"}
            resp = client.get("/api/v1/documents", headers=hdr)
            assert resp.status_code == 401, name
            assert resp.json()["error"] == "unauthorized"
        ok = {"Authorization": f"Bearer {jwt.encode(good, secret, algorithm='HS256')}"}
        assert client.get("/api/v1/documents", headers=ok).status_code == 200
    db_pool.close_pool()


def test_asymmetric_tokens_verified_with_jwks(clean_db: str, tmp_path: Path, monkeypatch) -> None:
    import jwt
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    settings = make_settings(clean_db, tmp_path, auth_disabled=False, supabase_url="https://proj.supabase.co")
    verifier = auth.TokenVerifier(settings)

    class FakeJwk:
        def __init__(self, k) -> None:  # noqa: ANN001
            self.key = k

    monkeypatch.setattr(verifier._jwks, "get_signing_key_from_jwt", lambda t: FakeJwk(key.public_key()))
    claims = {"sub": str(USER_A), "role": "authenticated", "aud": "authenticated",
              "iss": "https://proj.supabase.co/auth/v1", "exp": int(time.time()) + 600, "email": "a@test"}
    user = verifier.verify(jwt.encode(claims, key, algorithm="ES256", headers={"kid": "k1"}))
    assert user.id == USER_A and user.email == "a@test"


def test_request_validation_and_rate_limit(client: TestClient) -> None:
    assert client.post("/api/v1/query", json={"question": "x"}).status_code == 422
    assert client.post("/api/v1/query", json={"question": "ok?", "top_k": 50}).status_code == 422
    limit = client.app.state.services.settings.rate_limit_queries_per_minute
    codes = [client.post("/api/v1/query", json={"question": "burn rate?"}).status_code for _ in range(limit + 1)]
    assert codes[-1] == 429 and set(codes[:-1]) == {200}


def test_health_endpoints(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    ready = client.get("/readyz").json()
    assert ready["database"] is True and ready["reranker"] == "fake"
    assert client.get("/healthz").headers["X-Request-ID"]


# ----------------------------------------------------------------------------- job queue


def test_job_claiming_is_exclusive_under_concurrency(clean_db: str, client: TestClient) -> None:
    """Many workers polling at once: each job is claimed exactly once."""
    with psycopg.connect(clean_db, autocommit=True) as conn:
        for i in range(8):
            conn.execute(
                """insert into public.documents (user_id, filename, storage_path, sha256, size_bytes)
                   values (%s, %s, 'x', %s, 1)""",
                (USER_A, f"d{i}.pdf", f"{i:064d}"),
            )

    def claim() -> list[str]:
        got = []
        while True:
            with db_pool.connection() as conn:
                job = repo.claim_next_job(conn, lease_minutes=15, max_attempts=3)
            if job is None:
                return got
            got.append(str(job["id"]))

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [f.result() for f in [pool.submit(claim) for _ in range(4)]]
    claimed = [j for r in results for j in r]
    assert len(claimed) == 8 and len(set(claimed)) == 8


def test_stale_processing_jobs_are_reclaimed(clean_db: str, client: TestClient) -> None:
    with psycopg.connect(clean_db, autocommit=True) as conn:
        conn.execute(
            """insert into public.documents
                   (user_id, filename, storage_path, sha256, size_bytes, status, attempts, locked_at)
               values (%s, 'stuck.pdf', 'x', %s, 1, 'processing', 1, now() - interval '1 hour')""",
            (USER_A, "f" * 64),
        )
    with db_pool.connection() as conn:
        job = repo.claim_next_job(conn, lease_minutes=15, max_attempts=3)
    assert job is not None and job["attempts"] == 2


def test_retry_backoff_delays_next_attempt(clean_db: str, tmp_path: Path, memo_pdf: bytes) -> None:
    from app.core.errors import UpstreamError

    settings = make_settings(clean_db, tmp_path, worker_retry_backoff_seconds=60)
    db_pool.close_pool()
    with TestClient(create_app(settings)) as client:
        services = client.app.state.services
        services.embeddings.embed_documents = lambda texts: (_ for _ in ()).throw(UpstreamError("429"))
        item = _upload(client, "memo.pdf", memo_pdf)
        assert run_worker(client) == 1  # failed once, then not claimable during backoff
        doc = client.get(f"/api/v1/documents/{item['document']['id']}").json()
        assert doc["status"] == "pending" and doc["attempts"] == 1
        assert "Retrying automatically" in doc["error"]
    with psycopg.connect(clean_db) as conn:
        wait = conn.execute("select extract(epoch from available_at - now()) from public.documents").fetchone()[0]
    assert 50 < wait <= 60
    db_pool.close_pool()


def test_stale_worker_cannot_overwrite_reclaimed_job(client: TestClient, memo_pdf: bytes, clean_db: str) -> None:
    """If a slow worker's lease expired and another worker re-claimed the job,
    the slow worker's late result must be discarded, not saved."""
    item = _upload(client, "memo.pdf", memo_pdf)
    with db_pool.connection() as conn:
        job = repo.claim_next_job(conn, lease_minutes=15, max_attempts=5)
    with psycopg.connect(clean_db, autocommit=True) as conn:  # simulate re-claim by another worker
        conn.execute("update public.documents set attempts = attempts + 1, locked_at = now()")
    client.app.state.services.ingestion.process(job)  # stale worker finishes late
    doc = client.get(f"/api/v1/documents/{item['document']['id']}").json()
    assert doc["status"] == "processing" and doc["num_chunks"] == 0


def test_empty_model_answer_does_not_break_the_chat(client: TestClient, memo_pdf: bytes) -> None:
    _ready_memo(client, memo_pdf)
    chat = client.app.state.services.chat
    original = chat.stream
    chat.stream = lambda messages: iter(())  # provider returned nothing (e.g. safety block)
    try:
        body = client.post("/api/v1/query", json={"question": "What is the runway?"}).json()
    finally:
        chat.stream = original
    assert body["answer"].startswith("The model returned an empty answer")
    # an empty turn in the history (from an older client) is tolerated, not a 422
    resp = client.post("/api/v1/query", json={"question": "And the burn?", "history": [
        {"role": "user", "content": "What is the runway?"}, {"role": "assistant", "content": ""}]})
    assert resp.status_code == 200
    assert client.get("/readyz").json()["llm_reachable"] is True
