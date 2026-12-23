"""Deterministic regression check against a running FinanceRAG API.

For each golden question it checks (1) retrieval: every expected fact (an
exact figure or term from the source document) is inside the retrieved
sources, (2) generation: every expected fact appears in the answer, that the
answer cites at least one source like [1], and records latency. No judge
model is involved, so the score is reproducible and cheap to run on every
change.

Usage (after uploading evaluation/sample_startup_memo.pdf in the app):
    python evaluation/fact_recall_eval.py --api https://your-api.onrender.com \
        --supabase-url https://<ref>.supabase.co --publishable-key sb_publishable_... \
        --email you@example.com --password '...'
    python evaluation/fact_recall_eval.py --api http://localhost:8000          # local, auth disabled
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

import httpx


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--token", default="", help="Supabase access token (or use --email/--password)")
    parser.add_argument("--supabase-url", default="")
    parser.add_argument("--publishable-key", default="")
    parser.add_argument("--email", default="")
    parser.add_argument("--password", default="")
    parser.add_argument("--dataset", default=str(Path(__file__).with_name("golden_dataset.json")))
    parser.add_argument("--min-recall", type=float, default=0.9)
    args = parser.parse_args()

    token = args.token
    if not token and args.email:
        resp = httpx.post(
            f"{args.supabase_url.rstrip('/')}/auth/v1/token",
            params={"grant_type": "password"},
            headers={"apikey": args.publishable_key},
            json={"email": args.email, "password": args.password},
            timeout=30,
        )
        resp.raise_for_status()
        token = resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    golden = json.loads(Path(args.dataset).read_text())
    rows, latencies, found_total, expected_total, retrieved_total = [], [], 0, 0, 0

    with httpx.Client(base_url=args.api.rstrip("/"), headers=headers, timeout=180) as client:
        for item in golden:
            started = time.perf_counter()
            resp = client.post("/api/v1/query", json={"question": item["question"]})
            latencies.append(time.perf_counter() - started)
            resp.raise_for_status()
            body = resp.json()
            answer = body["answer"]
            context = " ".join(s["snippet"] for s in body["sources"]).lower()
            retrieved_total += sum(f.lower() in context for f in item["expected_facts"])
            normalised = answer.replace("\u2011", "-").replace("\u2013", "-")
            hits = [f for f in item["expected_facts"] if f.lower() in normalised.lower()]
            cited = bool(re.search(r"\[\d+\]", answer))
            found_total += len(hits)
            expected_total += len(item["expected_facts"])
            rows.append((item["question"][:60], f"{len(hits)}/{len(item['expected_facts'])}", cited))

    recall = found_total / expected_total
    for question, score, cited in rows:
        print(f"{score:>6}  cited={'yes' if cited else 'NO '}  {question}")
    print(f"\nRetrieval recall (facts inside retrieved sources): {retrieved_total / expected_total:.0%}")
    print(f"Answer fact recall: {recall:.0%} ({found_total}/{expected_total})")
    print(f"Citations present: {sum(r[2] for r in rows)}/{len(rows)}")
    print(f"Latency: median {statistics.median(latencies):.1f}s, max {max(latencies):.1f}s")
    return 0 if recall >= args.min_recall and all(r[2] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
