# Architecture and design decisions

## Components

| Component | Where it runs | Responsibility |
|---|---|---|
| Web app (`frontend/`) | Render (Docker) | Login via Supabase Auth, uploads, document status, streaming chat. Pure HTTP client: never touches the database, storage or models |
| API (`backend/`) | Render (Docker) | Verifies JWTs, validates uploads, runs the query pipeline, hosts the ingestion worker thread |
| Postgres (Supabase) | Managed | Documents, chunks with vectors and full-text indexes, job queue, audit log, the `hybrid_search()` function, Row Level Security |
| Storage (Supabase) | Managed | Private bucket for original PDFs |
| Auth (Supabase) | Managed | Sign-up and login; issues signed JWTs |
| Gemini API | Google | Embeddings (`gemini-embedding-001`, 768-d) and answers (`gemini-3.5-flash-lite`) |
| Reranker | Inside the API image | ONNX cross-encoder, no network at runtime |

## Request flows

### Upload (synchronous part, fast)

1. The JWT is verified (JWKS, cached) and the upload rate limit is checked.
2. The file is read up to the size cap, then validated: `%PDF-` magic bytes, opens cleanly, not encrypted, page limit.
3. A SHA-256 hash is computed. If this user already uploaded the same file, the existing document is returned (`duplicate: true`).
4. The file is saved to Storage at `<user_id>/<document_id>.pdf`; the user's filename is display-only.
5. A row is inserted with `status = 'pending'` and the API answers **202 Accepted**.

### Ingestion (background worker)

1. `claim_next_job` atomically takes one `pending` document whose backoff has passed, or one stuck in `processing` past its 3-minute lease, using `FOR UPDATE SKIP LOCKED`.
2. Download, then extract per-page narrative and tables (PyMuPDF), then parent-child chunking, then batched embeddings.
3. The worker renews its lease (heartbeat) every 30 seconds while a job runs. Parents and children are written in **one transaction**, replacing any partial earlier attempt, and the document is marked `ready`. Every write checks that this worker still owns the job (same attempt number), so a slow worker whose lease expired can never overwrite a newer attempt.
4. Failures:
   - A bad PDF (no text, corrupt) is marked `failed` immediately, with a readable reason.
   - A transient failure (API down, rate limited) goes back to `pending` after an exponential backoff (30 s, 60 s, 120 s, 240 s), and is marked `failed` after 5 attempts. The user can click **Retry**.

### Question

1. **Rewrite:** if there is chat history, the LLM turns the follow-up into a standalone question.
2. **Embed** the question with the `RETRIEVAL_QUERY` task type.
3. **`hybrid_search()`** runs inside Postgres:
   - the top 40 by cosine distance (HNSW),
   - the top 40 by full-text rank on an OR-query of the question's terms,
   - weighted RRF `0.6/(60+dense_rank) + 0.4/(60+keyword_rank)`, keeping the top 20.
   - Everything is filtered by `user_id` and optionally by selected documents.
4. **Rerank** the 20 with the cross-encoder and keep the top 5.
5. **Build the context:** expand to parents, deduplicate parents, add sources until `MAX_CONTEXT_TOKENS` (6,000), and trim the last one.
6. **Web** (optional): Tavily results are appended as further numbered sources marked WEB.
7. **Relevance cut-off.** If even the best chunk scores below `MIN_RELEVANCE_SCORE` (or nothing matches), the answer is a fixed "couldn't find anything relevant" message and the LLM is not called. The cut-off is set low on purpose: it only stops clearly off-topic questions. On-topic questions with no answer in the documents still reach the model, which is told to decline.
8. **Generate** with a grounded, cite-everything system prompt and stream the tokens over SSE. Calculation markers (`{{calc: ...}}`) are replaced with exact results as they stream.
9. **Check** the finished answer with code: every figure must be in a source or computed from figures that are, and every citation must exist. The result (`verified`, `review`, `not_found`, `no_figures`) goes to the UI.
10. **Audit:** write the question, the rewritten question, the answer, the sources (without text), per-stage timings, the model and the status to `query_log`.

## Design decisions (and the alternatives considered)

**Supabase Postgres + pgvector instead of a separate vector DB (v1 used Qdrant).**
One managed service holds vectors, keyword indexes, metadata, the job queue and the audit log, so there is a single source of truth, transactional writes and one bill. pgvector's HNSW index serves this scale (thousands to low millions of chunks per tenant) comfortably. A dedicated vector DB becomes worth it at much larger scale, or when you need features like built-in multi-vector search.

**Hybrid search inside SQL instead of an in-process BM25 index.**
v1 kept BM25 in a pickle file in the API's memory. That breaks with more than one replica, and it has to be rebuilt on every upload. Postgres full-text search is indexed (GIN), shared and transactional. RRF in SQL avoids moving 40 candidates to Python just to fuse them. Trade-off: `ts_rank_cd` lacks BM25's corpus-level IDF. A BM25 extension, or reranking, compensates.

**Keyword query as OR of terms.**
`websearch_to_tsquery` ANDs every word, so a natural question rarely matches anything. ORing the terms lets partial matches rank by how many terms they contain. Only `[a-z0-9]` terms are kept, which makes tsquery injection impossible.

**Child chunks of about 350 tokens that never cross pages.**
This fixes two v1 bugs. The reranker's 512-token window used to truncate 1,000-token children; now the question plus the chunk fits. And citations used to be approximate; now every hit has an exact page. Parents of about 1,500 tokens carry page ranges.

**A calculator marker instead of tool calling.**
Tool calling needs a second model round trip and behaves differently across providers. A marker inside the answer costs nothing extra, streams, and works with any model. The evaluator parses a syntax tree that allows only numbers and `+ - * / **`, so nothing is executed. Trade-off: the model must choose the right formula, which is why the expression and its inputs are shown to the user.

**Checking figures with code instead of a second "judge" model.**
A judge costs a call per answer and can share the first model's mistake. The expensive error in due diligence is a wrong number, and that can be checked exactly, including rounding ("$412.6 million" against 412,600 in thousands). It does not prove that the sentence around a number is right, so the pages are always shown.

**The `documents` table as the job queue (`SKIP LOCKED`) instead of Celery/Redis.**
There is no extra infrastructure, jobs survive restarts and free-tier sleeps, and multiple workers are safe. At high throughput, a dedicated queue would add priorities, fan-out and backpressure.

**Worker thread inside the API process.**
Free hosting allows one service per app tier. The same code runs standalone (`python -m app.services.worker`) as a separate Render background worker, so ingestion can scale independently.

**Hosted LLM through the OpenAI-compatible protocol.**
Moving from local Ollama removes the GPU requirement and the multi-minute CPU generation. One client works with Gemini, OpenAI, Groq, OpenRouter or self-hosted Ollama. Trade-off: document text is sent to the model provider, so use a provider tier that does not train on API data, and tell users.

**ONNX reranker baked into the image.**
There is no PyTorch (smaller image, about 150 MB extra RAM instead of about 2 GB) and no runtime download. If it fails to load, the API degrades to RRF order and reports that on `/readyz` instead of crashing.

**JWT verification via JWKS.**
Tokens are verified offline against Supabase's public keys, with no network call per request. Legacy HS256 projects are also supported. Issuer, audience, expiry and `role = authenticated` are all checked.

**Endpoints are sync `def`.**
They do blocking I/O, so FastAPI runs them in its thread pool. v1 declared `async def` and blocked the event loop, which meant one user at a time.

## Data model

```
auth.users 1 ── * documents 1 ── * parent_chunks 1 ── * chunks (embedding vector(768), fts tsvector)
auth.users 1 ── * query_log
```

Deleting a document cascades to its chunks, and the API also deletes the stored file. Deleting a user in Supabase cascades to everything they own.

## What changed from v1

| v1 (local prototype) | v2 (deployable) |
|---|---|
| Single user, no login | Supabase Auth; per-user isolation in the API and by RLS |
| Ollama llama3 on local CPU (minutes per answer) | Hosted Gemini via the OpenAI-compatible API (seconds) |
| Qdrant + BM25 pickle in memory | Postgres: pgvector + full-text + RRF in one SQL function |
| Ingestion blocked the upload request | 202 + background worker with retries, leases and status |
| 1,000-token children, truncated by the 512-token reranker | 350-token, page-exact children |
| Up to 20k tokens of context could overflow the model | Deduplicated parents under a 6k-token budget |
| No follow-ups | History plus question rewriting |
| `async` endpoints blocking the event loop | Thread-pool endpoints, streaming SSE |
| Extension-only upload check, no size limit | Magic bytes, size, page and encryption checks; dedup by hash |
| Duplicate uploads re-indexed | SHA-256 dedup per user |
| Phoenix tracing half-working | JSON logs with request ids, audit table with stage timings, Sentry hook |
| 12 tests, in-memory Qdrant | 112 tests, CI on real Postgres + pgvector, 44-question evaluation |

## How quality is measured

`frontend/sample_data/golden_dataset.json` holds 44 questions about three fictional documents: facts in text, figures in tables, calculations, and questions the documents cannot answer (6 on topic, 4 off topic).

- **CI (`retrieval-quality` job):** real reranker, stand-in embeddings. Fails if fewer than 90% of answerable questions retrieve their source text, or if the cut-off would hide any of them. The scores are printed on the run page and are what `MIN_RELEVANCE_SCORE` was calibrated from.
- **Live (`Quality check` page or `evaluation/run_eval.py`):** the full system with the real model. Scoring is text matching, so it is repeatable.

The documents are short and invented, so the score shows that nothing is broken. It does not predict accuracy on long real filings.

## Stress test (24 Dec 2026)

Run on a copy limited to Render's free plan (0.1 CPU, 512 MB) with real Postgres, real JWT logins for many users and a mock model API with realistic delays. The live site was not load-tested. The table uses a free stand-in for the reranker, so it measures everything except ranking; see below.

| Test | Before | After |
|---|---|---|
| 50-page PDF with tables | at the 512 MB limit: killed in one run, 140 s in another | 30 s, 153 MB peak |
| 6 uploads of 24 MB at once | server killed | all accepted (20 at once too) |
| Model API hangs, 45 users waiting | `/healthz` stops answering, so the host would restart the app | `/healthz` always answers |
| Model API over its quota | error after 32 s | clear message after about 4 s |
| Database down | 500 after 30 s | 503 after 10 s, recovers by itself |
| Worker killed mid-document | retried after 15 min | retried after 3 min |
| 40 questions at once | all answered | all answered, p95 about 10 s; past 60 at once, "busy, try again" |

**Ranking is the real limit on the free plan.** On the live site the local reranker takes about 7 s of a typical 9 s answer (median of 45 questions, 0.15 CPU), so questions asked at the same moment used to queue behind each other. The second run used a stand-in that burns the same CPU time:

| Questions at once | Before | After |
|---|---|---|
| 1 | 7 s | 8 s |
| 10 | 64 s | 12 s (p95 17 s) |
| 30 | not run | 18 s (p95 18 s) |

Now one question is ranked at a time, and a question that would wait more than 8 s keeps the hybrid search order. It is a little less precise, and skips the "not found" cut-off, but it is not minutes late. A paid CPU or `RERANKER_PROVIDER=cohere` removes the limit.

How: table detection without PyMuPDF's ML layout model (`ingestion/borderless.py` finds unruled statements from word positions), one uploaded file in memory at a time, an async health check, a limit on concurrent questions, shorter timeouts and a lease renewed every 30 seconds. Across all runs no user ever received another user's text.

## Known limitations and next steps

1. **OCR** for scanned PDFs, for example a vision model on page images.
2. **Real filings in the test set:** long 10-Ks and Indian DRHPs, with answers checked by a person.
3. **A shared rate limiter** (Redis) and a separate worker service once there is more than one API replica.
4. **Due-diligence scorecard:** run a standard question set per document and flag red flags such as runway under 12 months or customer concentration above 40%.
5. **Tenancy for teams:** organisations and shared deal rooms, so far only per-user ownership.
6. **Rate-limit-aware embedding:** honour `Retry-After` and pace batches for very large filings on free API tiers.
7. **Figure checks do not read meaning:** a real number attached to the wrong label ("net income" for "operating income") passes the check.
