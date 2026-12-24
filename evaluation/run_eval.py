"""Runs the quality test set against a live FinanceRAG API.

The same check is in the web app (Quality check). This version is for a
terminal or a scheduled job. Upload the three PDFs in frontend/sample_data/
first (the app's Quality check page has a button for it).

    pip install httpx
    python evaluation/run_eval.py --api http://localhost:8000          # local, auth disabled
    python evaluation/run_eval.py --api https://<your-api>.onrender.com \\
        --supabase-url https://<ref>.supabase.co --publishable-key sb_publishable_... --email you@example.com

The password is asked for, never passed on the command line.
"""

from __future__ import annotations

import argparse
import getpass
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))
import quality  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--supabase-url", default="")
    parser.add_argument("--publishable-key", default="")
    parser.add_argument("--email", default="")
    parser.add_argument("--pause", type=float, default=4.0, help="seconds between questions (free-tier rate limits)")
    parser.add_argument("--min-pass", type=float, default=0.85)
    parser.add_argument("--out", default="", help="write every answer to this JSON file")
    args = parser.parse_args()

    headers = {}
    if args.email:
        resp = httpx.post(f"{args.supabase_url.rstrip('/')}/auth/v1/token", params={"grant_type": "password"},
                          headers={"apikey": args.publishable_key}, timeout=30,
                          json={"email": args.email, "password": getpass.getpass("Password: ")})
        resp.raise_for_status()
        headers = {"Authorization": f"Bearer {resp.json()['access_token']}"}

    data = quality.load_dataset()
    with httpx.Client(base_url=args.api.rstrip("/"), headers=headers, timeout=180) as client:
        ready = {d["filename"]: d["id"] for d in client.get("/api/v1/documents").raise_for_status().json()
                 if d["status"] == "ready"}
        missing = [n for n in data["documents"] if n not in ready]
        if missing:
            print(f"Upload these first and wait until they are ready: {', '.join(missing)}")
            return 2
        ids = [ready[n] for n in data["documents"]]

        def ask(question: str) -> tuple[dict, float]:
            time.sleep(args.pause)
            started = time.perf_counter()
            resp = client.post("/api/v1/query", json={"question": question, "document_ids": ids})
            resp.raise_for_status()
            return resp.json(), time.perf_counter() - started

        results = []
        for r in quality.run(ask, data["questions"]):
            results.append(r)
            print(f"{'PASS' if r.passed else 'FAIL'}  {r.type:<12} {r.question[:70]:<70} {'' if r.passed else r.reason}")

    print()
    for row in quality.summary(results):
        print(f"{row['Question type']:<24} {row['Passed']}/{row['Asked']}")
    rate = sum(r.passed for r in results) / len(results)
    times = [r.seconds for r in results if r.seconds]
    print(f"Overall {rate:.0%}. Median answer time {statistics.median(times or [0]):.1f}s")
    if args.out:
        Path(args.out).write_text(json.dumps([r.to_dict() for r in results], indent=2), encoding="utf-8")
    return 0 if rate >= args.min_pass else 1


if __name__ == "__main__":
    sys.exit(main())
