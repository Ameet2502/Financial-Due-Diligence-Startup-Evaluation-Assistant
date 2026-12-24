"""Regression tests for problems found by stress testing."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from types import SimpleNamespace

import httpx
import httpx2  # the HTTP library the openai SDK uses
import openai
import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import liveness
from app.api.schemas import QueryRequest
from app.core.errors import AI_LIMIT_DETAIL, ServiceUnavailableError, UpstreamError, register_exception_handlers
from app.core.text import clean_text
from app.llm.chat import CUT_OFF_NOTE, OpenAICompatibleChat
from app.llm.embeddings import OpenAICompatibleEmbeddings
from app.services.query import QueryInput, QueryService
from tests.conftest import FIXTURES, USER_A, make_settings


def test_liveness_does_not_need_a_request_thread() -> None:
    assert inspect.iscoroutinefunction(liveness)


def test_table_extraction_does_not_load_the_layout_model() -> None:
    """The layout model costs ~300 MB, which a 512 MB server does not have."""
    code = (
        "import sys, pathlib, resource\n"
        "from app.ingestion.pdf import extract_blocks\n"
        "before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "blocks, _ = extract_blocks(pathlib.Path(sys.argv[1]).read_bytes())\n"
        "assert any(b.content_type.value == 'table' for b in blocks)\n"
        "print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) // 1024)\n"
    )
    out = subprocess.run([sys.executable, "-c", code, str(FIXTURES / "sample_startup_memo.pdf")],
                         capture_output=True, text=True, check=True)
    assert int(out.stdout.split()[-1]) < 100


def test_text_that_postgres_cannot_store_is_cleaned() -> None:
    assert clean_text("a\x00b\ud800c ₹") == "abc ₹"
    assert QueryRequest(question="  net\x00 burn? ").question == "net burn?"
    with pytest.raises(ValueError):
        QueryRequest(question="     ")


def _app() -> TestClient:
    app = FastAPI()
    register_exception_handlers(app)

    @app.post("/q")
    def q(body: QueryRequest) -> str:
        raise psycopg.OperationalError("connection refused")

    return TestClient(app, raise_server_exceptions=False)


def test_bad_characters_are_a_422_not_a_500() -> None:
    resp = _app().post("/q", content=b'{"question":"a \\ud800 b"}', headers={"content-type": "application/json"})
    assert resp.status_code == 422 and isinstance(resp.json()["detail"], str)


def test_database_outage_is_a_503() -> None:
    resp = _app().post("/q", json={"question": "net burn?"})
    assert resp.status_code == 503 and resp.headers["retry-after"]
    assert "refused" not in resp.text


def _chat(tmp_path, handler) -> OpenAICompatibleChat:
    chat = OpenAICompatibleChat(make_settings("postgresql:///x", tmp_path, llm_api_key="k"))
    chat._client = openai.OpenAI(api_key="k", base_url="http://llm/v1", max_retries=0,
                                 http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    return chat


@pytest.mark.parametrize(("finish", "cut"), [("stop", False), ("length", True), (None, True)])
def test_incomplete_answers_say_so(tmp_path, finish, cut) -> None:
    chunk = {"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m",
             "choices": [{"index": 0, "delta": {"content": "Burn is"}, "finish_reason": finish}]}
    chat = _chat(tmp_path, lambda r: httpx2.Response(
        200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n", headers={"content-type": "text/event-stream"}))
    assert "".join(chat.stream([{"role": "user", "content": "q"}])) == "Burn is" + (CUT_OFF_NOTE if cut else "")


def test_rate_limited_provider_gives_a_clear_message(tmp_path) -> None:
    body = {"error": {"message": "quota"}}
    with pytest.raises(UpstreamError, match=AI_LIMIT_DETAIL):
        list(_chat(tmp_path, lambda r: httpx2.Response(429, json=body)).stream([{"role": "user", "content": "q"}]))
    emb = OpenAICompatibleEmbeddings(make_settings("postgresql:///x", tmp_path, embedding_api_key="k"))
    calls: list[int] = []
    emb._client = httpx.Client(base_url="http://e", transport=httpx.MockTransport(
        lambda r: calls.append(1) or httpx.Response(429, json=body)))
    with pytest.raises(UpstreamError, match=AI_LIMIT_DETAIL):
        emb.embed_query("q")
    assert len(calls) == 2  # a waiting user gets an answer quickly


def test_overload_is_shed_and_the_slot_is_returned(tmp_path) -> None:
    svc = QueryService(make_settings("postgresql:///x", tmp_path, max_concurrent_queries=1),
                       SimpleNamespace(), SimpleNamespace(), SimpleNamespace(model="m"), SimpleNamespace())
    svc._pipeline = lambda q: iter([{"type": "done"}])  # type: ignore[method-assign]
    q = QueryInput(USER_A, "q")
    first = svc._run(q)
    next(first)
    with pytest.raises(ServiceUnavailableError):
        next(svc._run(q))
    first.close()  # e.g. the browser tab was closed mid-answer
    assert next(svc._run(q)) == {"type": "done"}
