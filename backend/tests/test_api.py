"""Integration tests for the FastAPI endpoint contracts.

Deliberately does *not* boot the real `app.main.app` lifespan (that loads a
live cross-encoder model and expects reachable Qdrant/Ollama servers).
Instead it mounts the same `api_router` on a bare FastAPI app and swaps in
fakes via `dependency_overrides` - this tests the request/response
contracts (status codes, schema shape) independent of model availability.
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import deps
from app.api.v1.router import api_router
from app.core.config import Settings
from app.models.domain import ChildChunk, ContentType, RetrievedChunk


class _FakeVectorStore:
    def is_reachable(self) -> bool:
        return True


class _FakeIngestionService:
    def ingest_file(self, file_path: str, display_name: str):
        from app.models.domain import IngestionResult

        return IngestionResult(
            source=display_name, num_parent_chunks=1, num_child_chunks=2, num_tables_detected=0
        )


class _FakeQueryService:
    def answer(self, question: str, top_k_reranked=None):
        chunk = ChildChunk(
            chunk_id="c1",
            parent_id="p1",
            source="acme_memo.pdf",
            page_number=1,
            text="Acme reported $42.3 million in FY2025 revenue.",
            content_type=ContentType.NARRATIVE,
        )
        result = RetrievedChunk(chunk=chunk, dense_score=0.9, sparse_score=0.5, rerank_score=0.8)
        return f"Based on the memo, revenue was $42.3 million. Question was: {question}", [result]


def build_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    app.dependency_overrides[deps.get_settings_dep] = lambda: Settings(
        ollama_base_url="http://127.0.0.1:59999"  # unused port: fails fast, no timeout wait
    )
    app.dependency_overrides[deps.get_vector_store] = lambda: _FakeVectorStore()
    app.dependency_overrides[deps.get_ingestion_service] = lambda: _FakeIngestionService()
    app.dependency_overrides[deps.get_query_service] = lambda: _FakeQueryService()
    return app


def test_health_endpoint_reports_qdrant_up_ollama_down() -> None:
    client = TestClient(build_test_app())
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["qdrant_reachable"] is True
    assert body["ollama_reachable"] is False
    assert body["status"] == "degraded"


def test_query_endpoint_returns_answer_and_sources() -> None:
    client = TestClient(build_test_app())
    response = client.post("/api/v1/query", json={"question": "What was FY2025 revenue?"})

    assert response.status_code == 200
    body = response.json()
    assert "42.3 million" in body["answer"]
    assert len(body["sources"]) == 1
    assert body["sources"][0]["source"] == "acme_memo.pdf"
    assert body["sources"][0]["rerank_score"] == 0.8


def test_query_endpoint_rejects_empty_question() -> None:
    client = TestClient(build_test_app())
    response = client.post("/api/v1/query", json={"question": ""})

    assert response.status_code == 422


def test_ingest_endpoint_rejects_non_pdf_upload() -> None:
    client = TestClient(build_test_app())
    response = client.post(
        "/api/v1/ingest",
        files={"files": ("notes.txt", b"not a pdf", "text/plain")},
    )

    assert response.status_code == 200  # per-file errors, not a hard failure
    body = response.json()
    assert body["files"][0]["errors"]
    assert body["total_child_chunks_indexed"] == 0
