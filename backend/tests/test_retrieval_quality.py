"""Retrieval quality with the REAL reranker on the full question set.

Runs where the reranker model is available (CI sets RETRIEVAL_EVAL=1). The
embeddings are the keyless word-hash stand-in, so real results with Gemini
embeddings should be at least this good. It also prints the scores used to
calibrate MIN_RELEVANCE_SCORE.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db import pool as db_pool
from app.main import create_app
from tests.conftest import ROOT, make_settings, run_worker

pytestmark = pytest.mark.skipif(os.environ.get("RETRIEVAL_EVAL") != "1", reason="set RETRIEVAL_EVAL=1")
DATA = ROOT / "frontend" / "sample_data"


def test_retrieval_and_relevance_cutoff(clean_db: str, tmp_path: Path) -> None:
    data = json.loads((DATA / "golden_dataset.json").read_text())
    settings = make_settings(clean_db, tmp_path, reranker_provider="local", rate_limit_queries_per_minute=1000,
                             reranker_cache_dir=os.environ.get("RERANKER_CACHE_DIR", str(tmp_path / "models")))
    cutoff = settings.min_relevance_score
    settings.min_relevance_score = None  # measure every score first, then apply the cut-off by hand
    db_pool.close_pool()
    rows = []
    with TestClient(create_app(settings)) as client:
        assert client.app.state.services.reranker.calibrated, "the local reranker did not load"
        files = [("files", (n, (DATA / n).read_bytes(), "application/pdf")) for n in data["documents"]]
        client.post("/api/v1/documents", files=files)
        assert run_worker(client) == len(files)
        for item in data["questions"]:
            sources = client.post("/api/v1/query", json={"question": item["question"]}).json()["sources"]
            text = "\n".join(s["snippet"] for s in sources)
            found = all(f in text for f in item.get("source", []))
            rows.append((item, max(s["score"] for s in sources), found))
    db_pool.close_pool()

    for item, best, found in sorted(rows, key=lambda r: r[1]):
        kind = item["type"] if item["type"] != "not_found" else item["scope"]
        print(f"{best:8.2f}  {kind:<12} {'found ' if found else 'MISSED'} {item['question'][:80]}")
    answerable = [r for r in rows if r[0]["type"] != "not_found"]
    off_topic = [r for r in rows if r[0].get("scope") == "off_topic"]
    recall = sum(f for _, _, f in answerable) / len(answerable)
    print(f"\nretrieval recall@{settings.rerank_top_k}: {recall:.0%} of {len(answerable)} answerable questions")
    print(f"cut-off {cutoff}: blocks {sum(b < cutoff for _, b, _ in off_topic)}/{len(off_topic)} off-topic, "
          f"{sum(b < cutoff for _, b, _ in answerable)}/{len(answerable)} answerable")
    assert recall >= 0.9
    assert all(b >= cutoff for _, b, _ in answerable), "the cut-off would hide an answerable question"
    assert sum(b < cutoff for _, b, _ in off_topic) >= len(off_topic) - 1
