"""Thin HTTP client for the FinanceRAG backend (the frontend never touches
the database, models or storage directly)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000").rstrip("/")


class ApiError(Exception):
    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


def _raise_for(resp: httpx.Response) -> None:
    if resp.status_code < 400:
        return
    try:
        body = resp.json()
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, list):  # FastAPI validation errors
            detail = "; ".join(str(d.get("msg", "")) for d in detail if isinstance(d, dict))
    except ValueError:
        detail = resp.text[:200]
    raise ApiError(detail or f"Request failed ({resp.status_code}).", resp.status_code)


def _guard(fn):  # noqa: ANN001, ANN202
    """Turn network failures into ApiError so the UI shows a message, not a traceback."""
    def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        try:
            return fn(*args, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError("The server is unreachable or waking up. Please try again in a minute.") from exc
    return wrapper


class ApiClient:
    def __init__(self, token: str | None) -> None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._client = httpx.Client(base_url=BACKEND_URL, headers=headers, timeout=httpx.Timeout(30.0, read=180.0))

    def ready(self) -> dict[str, Any]:
        try:
            resp = self._client.get("/readyz", timeout=60.0)  # a sleeping free host can take ~1 min to wake
            return resp.json()
        except (httpx.HTTPError, ValueError):
            return {"status": "unreachable"}

    @_guard
    def list_documents(self) -> list[dict[str, Any]]:
        resp = self._client.get("/api/v1/documents")
        _raise_for(resp)
        return resp.json()

    @_guard
    def upload(self, files: list[tuple[str, bytes]]) -> list[dict[str, Any]]:
        resp = self._client.post(
            "/api/v1/documents",
            files=[("files", (name, data, "application/pdf")) for name, data in files],
            timeout=httpx.Timeout(30.0, read=300.0, write=300.0),
        )
        _raise_for(resp)
        return resp.json()["items"]

    @_guard
    def delete(self, document_id: str) -> None:
        _raise_for(self._client.delete(f"/api/v1/documents/{document_id}"))

    @_guard
    def retry(self, document_id: str) -> None:
        _raise_for(self._client.post(f"/api/v1/documents/{document_id}/retry"))

    @_guard
    def ask(self, question: str, document_ids: list[str]) -> dict[str, Any]:
        """One complete (non-streamed) answer, used by the quality check."""
        resp = self._client.post("/api/v1/query", json={"question": question, "document_ids": document_ids})
        _raise_for(resp)
        return resp.json()

    def stream_answer(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Yields parsed Server-Sent Events from /query/stream."""
        try:
            with self._client.stream("POST", "/api/v1/query/stream", json=payload) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    _raise_for(resp)
                for line in resp.iter_lines():
                    if line.startswith("data: "):
                        yield json.loads(line[6:])
        except httpx.HTTPError as exc:
            raise ApiError("Lost connection to the server while answering. Please try again.") from exc
